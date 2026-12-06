/* ============================================================
 * WAVEFRONT APPLY
 * ============================================================ */

/*
 * Wave step 5 (indirect grid = `ceil(apply_total / 256)`):
 *   - Enforces the `word_claim` ownership gate BEFORE reading `word_meta` or `word_syms`,
 *     eliminating stale-read vs active-write races.
 *   - Rewrites all `B` certified merges' disjoint active word sets in parallel.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_wave_apply(
    uint gid [[thread_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    device ushort *word_syms [[buffer(0)]],
    device atomic_uint *word_meta [[buffer(1)]],
    device atomic_uint *pair_counts [[buffer(2)]],
    device atomic_uint *pair_ids [[buffer(3)]],
    device atomic_uint *list_info [[buffer(4)]],
    device const uint *list_arena [[buffer(5)]],
    device uint *append_log [[buffer(6)]],
    device uint *new_lists [[buffer(7)]],
    BPEBlockMaxPtr block_max [[buffer(8)]],
    device const ulong *block_max_snap [[buffer(9)]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device atomic_uint *indirect [[buffer(13)]],
    constant StepParams &params [[buffer(14)]],
    device uint *dirty_blocks [[buffer(15)]],
    device const uint *word_claim [[buffer(16)]],
    device const uint *wave_scratch [[buffer(17)]]
) {
    threadgroup WaveCand tg_cands[WAVE_MAX_K];
    threadgroup WaveApplyBroadcast tg;

    device const WaveState &ws = *(device const WaveState *)wave_scratch;
    device const WaveCand *cands = (device const WaveCand *)(wave_scratch + WS_CANDS_OFFSET);

    if (local_id == 0u) {
        tg.b = ws.certified_count;
        tg.wave_id = ws.wave_id;
        tg.base_tok = ws.base_token_id;
        tg.apply_total = ws.apply_total;
    }

    if (local_id < WAVE_MAX_K) {
        tg_cands[local_id] = cands[local_id];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg.b == 0u || gid >= tg.apply_total) {
        return;
    }

    if (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE) {
        return;
    }

    uint lo = 0u;
    uint hi = tg.b;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (gid < tg_cands[mid].work_end) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }

    const uint j = lo;
    const WaveCand cand = tg_cands[j];
    const uint word_id = list_arena[cand.list_base + (gid - cand.work_start)];

    /* Ownership gate: rejects stale entries and non-winning ranks without touching `word_syms`. */
    uint expected_claim = (tg.wave_id << 8u) | (0xFFu - j);
    if (word_claim[word_id] != expected_claim) {
        return;
    }

    const uint meta_base = word_id * WORD_META_STRIDE;
    const uint new_sym = tg.base_tok + j;

    uint stamp_state = atomic_load_explicit(&word_meta[meta_base + META_STAMP], memory_order_relaxed);
    if (stamp_state != 0u) {
        if (stamp_state == new_sym) {
            return;
        }

        uint prev_stamp = atomic_exchange_explicit(&word_meta[meta_base + META_STAMP], new_sym, memory_order_relaxed);
        if (prev_stamp == new_sym) {
            return;
        }
    }

    uint length = atomic_load_explicit(&word_meta[meta_base + META_LENGTH], memory_order_relaxed);
    if (length < 2u) {
        return;
    }

    uint offset = atomic_load_explicit(&word_meta[meta_base + META_OFFSET], memory_order_relaxed);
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

    const uint table_mask = params.table_mask;
    const uint slots_per_block = params.slots_per_block;
    const uint log_cap = params.log_cap;
    uint weight = atomic_load_explicit(&word_meta[meta_base + META_WEIGHT], memory_order_relaxed);
    device atomic_uint *refresh_indirect = &indirect[INDIRECT_REFRESH_BASE];

    uint seen[SEEN_PAIRS_CAP];
    uint seen_count = 0u;
    uint read_pos = first_hit;
    uint write_pos = first_hit;
    uint prev_orig = (first_hit > 0u) ? uint(word_syms[offset + first_hit - 1u]) : 0u;
    uint last_out = prev_orig;
    uint winner_sub = 0u;

    while (read_pos < length) {
        uint cur_sym = uint(word_syms[offset + read_pos]);
        bool is_merge = cur_sym == left_sym
            && read_pos + 1u < length
            && uint(word_syms[offset + read_pos + 1u]) == right_sym;

        if (is_merge) {
            winner_sub += weight;

            if (read_pos > 0u) {
                replace_neighbor_pair(
                    pack_pair(prev_orig, left_sym), pack_pair(last_out, new_sym), weight, word_id, meta_base,
                    stamp_state, seen, seen_count, word_meta, pair_ids, pair_counts, list_info,
                    append_log, new_lists, block_max, block_max_snap, global_atomics,
                    dirty_blocks, refresh_indirect, table_mask, slots_per_block, log_cap
                );
            }

            if (read_pos + 2u < length) {
                uint next_sym = uint(word_syms[offset + read_pos + 2u]);
                bool next_is_merge = next_sym == left_sym
                    && read_pos + 3u < length
                    && uint(word_syms[offset + read_pos + 3u]) == right_sym;

                if (!next_is_merge) {
                    replace_neighbor_pair(
                        pack_pair(right_sym, next_sym), pack_pair(new_sym, next_sym), weight, word_id, meta_base,
                        stamp_state, seen, seen_count, word_meta, pair_ids, pair_counts, list_info,
                        append_log, new_lists, block_max, block_max_snap, global_atomics,
                        dirty_blocks, refresh_indirect, table_mask, slots_per_block, log_cap
                    );
                }
            }

            word_syms[offset + write_pos] = ushort(new_sym);
            prev_orig = right_sym;
            last_out = new_sym;
            read_pos += 2u;
            write_pos += 1u;
        } else {
            word_syms[offset + write_pos] = ushort(cur_sym);
            prev_orig = cur_sym;
            last_out = cur_sym;
            read_pos += 1u;
            write_pos += 1u;
        }
    }

    atomic_store_explicit(&word_meta[meta_base + META_LENGTH], write_pos, memory_order_relaxed);

    uint first_slot = simd_broadcast_first(cand.slot);
    if (simd_all(cand.slot == first_slot)) {
        uint group_sub = simd_sum(winner_sub);
        if (simd_is_first() && group_sub != 0u) {
            atomic_fetch_sub_explicit(&pair_counts[first_slot], group_sub, memory_order_relaxed);
        }
    } else if (winner_sub != 0u) {
        atomic_fetch_sub_explicit(&pair_counts[cand.slot], winner_sub, memory_order_relaxed);
    }
}
