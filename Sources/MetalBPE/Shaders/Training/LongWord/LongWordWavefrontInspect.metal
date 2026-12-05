/* ============================================================
 * LONG-WORD WAVEFRONT INSPECT
 * ============================================================ */

/*
 * Exact Wavefront Step 3 (`bpe_long_wave_inspect`):
 *   - Enforces word-level conflict (`word_claim[word_id]`) across both short and long words.
 *   - For long-word position entries (`bit 31 == 1`), computes the exact neighbor sketch
 *     (`left_cnt`, `left_min_x`, `right_cnt`) and exact `cand_records` in `O(1)` (`a != b`)
 *     or `O(run)` on run-head (`a == b`, `O(1)` exit on non-head).
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_long_wave_inspect(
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
    device uint *wave_scratch [[buffer(17)]],
    device const ushort *long_sym [[buffer(19)]],
    device const int *long_prv [[buffer(20)]],
    device const int *long_nxt [[buffer(21)]],
    device const uint *long_word [[buffer(22)]]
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
    const uint raw = list_arena[cand.list_base + (gid - cand.work_start)];
    const uint left_sym = unpack_first(cand.pair);
    const uint right_sym = unpack_second(cand.pair);

    device atomic_uint *cand_records = (device atomic_uint *)(wave_scratch + WS_RECORDS_OFFSET);
    device atomic_uint *left_cnt     = (device atomic_uint *)(wave_scratch + WS_LEFT_CNT_OFFSET + j * WAVE_SKETCH_BUCKETS);
    device atomic_uint *left_min_x   = (device atomic_uint *)(wave_scratch + WS_LEFT_MINX_OFFSET + j * WAVE_SKETCH_BUCKETS);
    device atomic_uint *right_cnt    = (device atomic_uint *)(wave_scratch + WS_RIGHT_CNT_OFFSET + j * WAVE_SKETCH_BUCKETS);
    const uint ph_sym = tg.base_tok + j;

    if ((raw & LONG_WORD_TAG) != 0u) {
        uint p = raw & LONG_WORD_MASK;
        if (long_prv[p] == -2 || uint(long_sym[p]) != left_sym) {
            return;
        }

        int q = long_nxt[p];
        if (q < 0 || uint(long_sym[q]) != right_sym) {
            return;
        }

        if (left_sym == right_sym) {
            int l0 = long_prv[p];
            if (l0 >= 0 && uint(long_sym[l0]) == left_sym) {
                return;
            }
        }

        uint word_id = long_word[p];
        uint my_claim = (tg.wave_id << 8u) | (0xFFu - j);
        uint prev = atomic_fetch_max_explicit(&word_claim[word_id], my_claim, memory_order_relaxed);

        if ((prev >> 8u) == tg.wave_id) {
            uint prev_j = 0xFFu - (prev & 0xFFu);
            if (prev_j < j) {
                atomic_store_explicit(&conflict[j], 1u, memory_order_relaxed);
                return;
            } else if (prev_j > j) {
                atomic_store_explicit(&conflict[prev_j], 1u, memory_order_relaxed);
            }
            /* `prev_j == j` is a sibling position of the same `(j, word_id)` and must continue. */
        }

        if (j > 0u && atomic_load_explicit(&conflict[j], memory_order_relaxed) != 0u) {
            return;
        }

        uint weight = word_meta[word_id * WORD_META_STRIDE + META_WEIGHT];
        uint my_records = 0u;

        if (left_sym != right_sym) {
            int l = long_prv[p];
            if (l >= 0) {
                int lp = long_prv[l];
                bool prev_was_merge = (lp >= 0)
                    && (uint(long_sym[lp]) == left_sym)
                    && (uint(long_sym[l]) == right_sym);
                uint last_out = prev_was_merge ? ph_sym : uint(long_sym[l]);

                if (pack_pair(last_out, ph_sym) != INVALID_TOKEN) {
                    my_records += 1u;
                }

                if (prev_was_merge) {
                    atomic_fetch_add_explicit(&right_cnt[0], weight, memory_order_relaxed);
                } else {
                    uint b = hash_avalanche32(last_out) & (WAVE_SKETCH_BUCKETS - 1u);
                    atomic_fetch_add_explicit(&left_cnt[b], weight, memory_order_relaxed);
                    atomic_fetch_min_explicit(&left_min_x[b], last_out, memory_order_relaxed);
                }
            }

            int r = long_nxt[q];
            if (r >= 0) {
                int rq = long_nxt[r];
                bool next_is_merge = (uint(long_sym[r]) == left_sym)
                    && (rq >= 0)
                    && (uint(long_sym[rq]) == right_sym);

                if (!next_is_merge) {
                    uint next_sym = uint(long_sym[r]);
                    if (pack_pair(ph_sym, next_sym) != INVALID_TOKEN) {
                        my_records += 1u;
                    }
                    uint b = 1u + (hash_avalanche32(next_sym) % (WAVE_SKETCH_BUCKETS - 1u));
                    atomic_fetch_add_explicit(&right_cnt[b], weight, memory_order_relaxed);
                }
            }
        } else {
            int l0 = long_prv[p];
            if (l0 >= 0) {
                uint last_out = uint(long_sym[l0]);
                if (pack_pair(last_out, ph_sym) != INVALID_TOKEN) {
                    my_records += 1u;
                }
                uint b = hash_avalanche32(last_out) & (WAVE_SKETCH_BUCKETS - 1u);
                atomic_fetch_add_explicit(&left_cnt[b], weight, memory_order_relaxed);
                atomic_fetch_min_explicit(&left_min_x[b], last_out, memory_order_relaxed);
            }

            uint pairs_in_run = 0u;
            int tail_r = -1;
            int cur = int(p);
            while (cur >= 0 && uint(long_sym[cur]) == left_sym) {
                int cq = long_nxt[cur];
                if (cq < 0 || uint(long_sym[cq]) != left_sym) {
                    break;
                }
                pairs_in_run += 1u;
                tail_r = long_nxt[cq];
                cur = tail_r;
            }

            if (pairs_in_run > 1u) {
                uint adj_self = pairs_in_run - 1u;
                atomic_fetch_add_explicit(&right_cnt[0], adj_self * weight, memory_order_relaxed);
                if (pack_pair(ph_sym, ph_sym) != INVALID_TOKEN) {
                    my_records += adj_self;
                }
            }

            if (tail_r >= 0) {
                uint next_sym = uint(long_sym[tail_r]);
                if (pack_pair(ph_sym, next_sym) != INVALID_TOKEN) {
                    my_records += 1u;
                }
                uint b = 1u + (hash_avalanche32(next_sym) % (WAVE_SKETCH_BUCKETS - 1u));
                atomic_fetch_add_explicit(&right_cnt[b], weight, memory_order_relaxed);
            }
        }

        if (my_records > 0u) {
            atomic_fetch_add_explicit(&cand_records[j], my_records, memory_order_relaxed);
        }
        return;
    }

    const uint word_id = raw;
    const uint meta_base = word_id * WORD_META_STRIDE;

    uint length = word_meta[meta_base + META_LENGTH];
    if (length < 2u) {
        return;
    }

    uint offset = word_meta[meta_base + META_OFFSET];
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
            return;
        }
    }

    if (j > 0u && atomic_load_explicit(&conflict[j], memory_order_relaxed) != 0u) {
        return;
    }

    uint weight = word_meta[meta_base + META_WEIGHT];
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
