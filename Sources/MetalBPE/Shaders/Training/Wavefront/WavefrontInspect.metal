/* ============================================================
 * WAVEFRONT INSPECT
 * ============================================================ */

/*
 * Wave step 3 (indirect grid = `ceil(inspect_total / 256)`):
 *   - Filters stale list entries without mutating `word_syms`.
 *   - Claims active words via `(wave_id << 8) | (255 - j)` `atomic_fetch_max`,
 *     setting `conflict[]` wait-free and deduplicating `META_STAMP != 0` duplicates.
 *   - Schedule-invariant prefix-conflict early exit skips DRAM & atomic work for
 *     ranks `j >= first_conflict` without altering certified prefix `B`.
 *   - Accumulates exact overlapping neighbor counts into the 256-bucket monotone sketch
 *     and counts exact `append_log` record requirements per candidate (`cand_records`).
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_wave_inspect(
    uint gid [[thread_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const ushort *word_syms [[buffer(0)]],
    device const uint *word_meta [[buffer(1)]],
    device const uint *list_arena [[buffer(5)]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device const IterState &state [[buffer(11)]],
    device atomic_uint *word_claim [[buffer(16)]],
    device uint *wave_scratch [[buffer(17)]]
) {
    threadgroup WaveCand tg_cands[WAVE_MAX_K];
    threadgroup uint tg_conflict_flags[WAVE_MAX_K];
    threadgroup WaveInspectBroadcast tg;

    device const WaveState &ws = *(device const WaveState *)wave_scratch;
    device const WaveCand *cands = (device const WaveCand *)(wave_scratch + WS_CANDS_OFFSET);
    device atomic_uint *conflict = (device atomic_uint *)(wave_scratch + WS_CONFLICT_OFFSET);

    if (local_id == 0u) {
        tg.cand_count = ws.cand_count;
        tg.wave_id = ws.wave_id;
        tg.inspect_total = ws.inspect_total;
        tg.base_tok = state.next_token_id;
    }

    if (local_id < WAVE_MAX_K) {
        tg_cands[local_id] = cands[local_id];
        tg_conflict_flags[local_id] = atomic_load_explicit(&conflict[local_id], memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint k0 = (lane_id > 0u && lane_id < tg.cand_count && tg_conflict_flags[lane_id] != 0u)
            ? lane_id : tg.cand_count;
        uint k1 = (lane_id + 32u < tg.cand_count && tg_conflict_flags[lane_id + 32u] != 0u)
            ? (lane_id + 32u) : tg.cand_count;
        uint min_k = simd_min_u32(min(k0, k1));

        if (lane_id == 0u) {
            tg.first_conflict = min_k;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg.cand_count == 0u || gid >= tg.inspect_total) {
        return;
    }

    if (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE) {
        return;
    }

    uint lo = 0u;
    uint hi = tg.cand_count;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (gid < tg_cands[mid].work_end) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }

    const uint j = lo;
    if (j >= tg.first_conflict) {
        return;
    }

    const WaveCand cand = tg_cands[j];
    const uint word_id = list_arena[cand.list_base + (gid - cand.work_start)];
    const uint meta_base = word_id * WORD_META_STRIDE;

    uint length = word_meta[meta_base + META_LENGTH];
    if (length < 2u) {
        return;
    }

    uint offset = word_meta[meta_base + META_OFFSET];
    uint left_sym = unpack_first(cand.pair);
    uint right_sym = unpack_second(cand.pair);

    uint first_hit = length;
    for (uint pos = 0u; pos + 1u < length; pos++) {
        if (uint(word_syms[offset + pos]) == left_sym && uint(word_syms[offset + pos + 1u]) == right_sym) {
            first_hit = pos;
            break;
        }
    }

    if (first_hit == length) {
        return;
    }

    uint my_claim = (tg.wave_id << 8u) | (0xFFu - j);
    uint prev = atomic_fetch_max_explicit(&word_claim[word_id], my_claim, memory_order_relaxed);

    if ((prev >> 8u) == tg.wave_id) {
        uint prev_j = 0xFFu - (prev & 0xFFu);
        if (prev_j < j) {
            atomic_store_explicit(&conflict[j], 1u, memory_order_relaxed);
            return;
        } else if (prev_j > j) {
            atomic_store_explicit(&conflict[prev_j], 1u, memory_order_relaxed);
        } else {
            return; /* duplicate entry of `word_id` in candidate `j`'s list */
        }
    }

    if (j > 0u && atomic_load_explicit(&conflict[j], memory_order_relaxed) != 0u) {
        return;
    }

    device atomic_uint *cand_records = (device atomic_uint *)(wave_scratch + WS_RECORDS_OFFSET);
    device atomic_uint *left_cnt     = (device atomic_uint *)(wave_scratch + WS_LEFT_CNT_OFFSET + j * WAVE_SKETCH_BUCKETS);
    device atomic_uint *left_min_x   = (device atomic_uint *)(wave_scratch + WS_LEFT_MINX_OFFSET + j * WAVE_SKETCH_BUCKETS);
    device atomic_uint *right_cnt    = (device atomic_uint *)(wave_scratch + WS_RIGHT_CNT_OFFSET + j * WAVE_SKETCH_BUCKETS);

    uint weight = word_meta[meta_base + META_WEIGHT];
    uint ph_sym = tg.base_tok + j;
    uint seen[SEEN_PAIRS_CAP];
    uint seen_count = 0u;
    uint my_records = 0u;
    uint read_pos = first_hit;
    uint last_out = (first_hit > 0u) ? uint(word_syms[offset + first_hit - 1u]) : 0u;

    while (read_pos < length) {
        uint cur_sym = uint(word_syms[offset + read_pos]);
        bool is_merge = cur_sym == left_sym
            && read_pos + 1u < length
            && uint(word_syms[offset + read_pos + 1u]) == right_sym;

        if (is_merge) {
            if (read_pos > 0u) {
                uint new_p = pack_pair(last_out, ph_sym);
                if (new_p != INVALID_TOKEN && seen_insert(new_p, seen, seen_count)) {
                    my_records += 1u;
                }

                if (last_out == ph_sym) {
                    atomic_fetch_add_explicit(&right_cnt[0], weight, memory_order_relaxed);
                } else {
                    uint b = hash_avalanche32(last_out) & (WAVE_SKETCH_BUCKETS - 1u);
                    atomic_fetch_add_explicit(&left_cnt[b], weight, memory_order_relaxed);
                    atomic_fetch_min_explicit(&left_min_x[b], last_out, memory_order_relaxed);
                }
            }

            if (read_pos + 2u < length) {
                uint next_sym = uint(word_syms[offset + read_pos + 2u]);
                bool next_is_merge = next_sym == left_sym
                    && read_pos + 3u < length
                    && uint(word_syms[offset + read_pos + 3u]) == right_sym;

                if (!next_is_merge) {
                    uint new_p = pack_pair(ph_sym, next_sym);
                    if (new_p != INVALID_TOKEN && seen_insert(new_p, seen, seen_count)) {
                        my_records += 1u;
                    }

                    uint b = 1u + (hash_avalanche32(next_sym) % (WAVE_SKETCH_BUCKETS - 1u));
                    atomic_fetch_add_explicit(&right_cnt[b], weight, memory_order_relaxed);
                }
            }

            last_out = ph_sym;
            read_pos += 2u;
        } else {
            last_out = cur_sym;
            read_pos += 1u;
        }
    }

    if (my_records > 0u) {
        atomic_fetch_add_explicit(&cand_records[j], my_records, memory_order_relaxed);
    }
}
