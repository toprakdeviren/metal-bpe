/* ============================================================
 * WAVEFRONT TOP-K
 * ============================================================ */

struct WaveTopKBlocksBroadcast {
    uint abort;
    uint any_extra;
    uint valid_blocks;
};

/*
 * Wave step 2a (`WAVE_SCATTER_GROUPS` threadgroups):
 *   - All 16 threadgroups (4,096 threads) scatter the previous wave's `append_log`.
 *   - Threadgroup 0 verifies zero-count invariants on all previously committed winners,
 *     scans `block_max` via `ulong4` loads (with split-fold `second_v > thresh` recovery),
 *     and stages `INDIRECT_TOPK_PAIRS_BASE = (num_top_blocks, 1, 1)`.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_wave_topk_blocks(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uint *pair_counts [[buffer(2)]],
    device const uint *pair_ids [[buffer(3)]],
    device const atomic_uint *list_info [[buffer(4)]],
    device uint *list_arena [[buffer(5)]],
    device const uint *append_log [[buffer(6)]],
    device const ulong *block_max [[buffer(8)]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device IterState &state [[buffer(11)]],
    device uint *indirect [[buffer(13)]],
    constant StepParams &params [[buffer(14)]],
    device uint *wave_scratch [[buffer(17)]],
    constant WaveParams &wave_params [[buffer(18)]]
) {
    uint log_count = state.log_count;
    bool ok = atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) == ERR_NONE;

    if (log_count > 0u && ok) {
        const uint log_cap = params.log_cap;
        device const uint *log_slot = append_log;
        device const uint *log_pos  = append_log + log_cap;
        device const uint *log_word = append_log + log_cap * 2u;
        device const uint2 *info2   = (device const uint2 *)list_info;
        const uint stride = WAVE_SCATTER_GROUPS * WORKGROUP_SIZE;

        for (uint record = group_id * WORKGROUP_SIZE + local_id; record < log_count; record += stride) {
            uint slot = log_slot[record];
            uint pos = log_pos[record];
            uint word_id = log_word[record];
            uint2 info = info2[slot];
            list_arena[info.x - info.y + pos] = word_id;
        }
    }

    if (group_id != 0u) {
        return;
    }

    for (uint word = local_id; word < DIRTY_WORDS; word += WORKGROUP_SIZE) {
        atomic_store_explicit(&global_atomics.dirty[word], 0u, memory_order_relaxed);
    }

    device WaveState &ws = *(device WaveState *)wave_scratch;
    device const uint *prev_pairs = wave_scratch + WS_PREV_PAIRS_OFFSET;
    device const uint *prev_slots = wave_scratch + WS_PREV_SLOTS_OFFSET;
    device uint *batch_done = wave_scratch + WS_BATCH_DONE_OFFSET;
    const uint batch_slot = wave_params.batch_slot & 7u;

    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];
    threadgroup ulong s_val[WORKGROUP_SIZE];
    threadgroup uint s_idx[WORKGROUP_SIZE];
    threadgroup WaveTopKBlocksBroadcast tg;

    if (local_id == 0u) {
        uint abort_flag = 0u;

        if (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE) {
            abort_flag = 1u;
        } else {
            if (state.winner_slot != INVALID_TOKEN) {
                if (pair_ids[state.winner_slot] == state.winner_pair && pair_counts[state.winner_slot] != 0u) {
                    atomic_store_explicit(&global_atomics.error_flag, ERR_STALE_WINNER_COUNT, memory_order_relaxed);
                    abort_flag = 1u;
                }
                state.winner_slot = INVALID_TOKEN;
            }

            uint prev_b = ws.prev_certified_count;
            for (uint r = 0u; r < prev_b; r++) {
                uint p_slot = prev_slots[r];
                if (pair_ids[p_slot] == prev_pairs[r] && pair_counts[p_slot] != 0u) {
                    atomic_store_explicit(&global_atomics.error_flag, ERR_STALE_WINNER_COUNT, memory_order_relaxed);
                    abort_flag = 1u;
                    break;
                }
            }
            ws.prev_certified_count = 0u;

            if (abort_flag == 0u && state.merges_done >= state.max_merges) {
                abort_flag = 1u;
            }

            if (abort_flag == 0u && state.next_token_id > TOKEN_MASK) {
                atomic_store_explicit(&global_atomics.error_flag, ERR_NO_MORE_PAIRS, memory_order_relaxed);
                abort_flag = 1u;
            }
        }

        if (abort_flag != 0u) {
            stage_empty_wave(ws, indirect, batch_done, batch_slot, state.merges_done);
        }

        tg.abort = abort_flag;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg.abort != 0u) {
        return;
    }

    const uint K = min(WAVE_MAX_K, max(1u, params.wave_k));
    const uint keep_blocks = K + 1u;
    const uint vec_count = params.block_count >> 2u;
    device const ulong4 *block_max4 = (device const ulong4 *)block_max;

    ulong best_v = 0ULL;
    uint best_idx = 0u;
    ulong second_v = 0ULL;

    for (uint vec_i = local_id; vec_i < vec_count; vec_i += WORKGROUP_SIZE) {
        ulong4 q = block_max4[vec_i];
        uint base_b = vec_i << 2u;
        ulong vals[4] = { q.x, q.y, q.z, q.w };

        for (uint c = 0u; c < 4u; c++) {
            ulong v = vals[c];
            if (v > best_v) {
                second_v = best_v;
                best_v = v;
                best_idx = base_b + c;
            } else if (v > second_v) {
                second_v = v;
            }
        }
    }

    if ((params.block_count & 3u) != 0u && (vec_count & (WORKGROUP_SIZE - 1u)) == local_id) {
        uint base_b = vec_count << 2u;
        for (uint c = 0u; base_b + c < params.block_count; c++) {
            ulong v = block_max[base_b + c];
            if (v > best_v) {
                second_v = best_v;
                best_v = v;
                best_idx = base_b + c;
            } else if (v > second_v) {
                second_v = v;
            }
        }
    }

    s_val[local_id] = best_v;
    s_idx[local_id] = best_idx;
    bitonic_sort_desc_256(local_id, s_val, s_idx);

    ulong thresh = s_val[keep_blocks - 1u];
    uint extra_sum = threadgroup_sum_256((second_v > thresh) ? 1u : 0u, local_id, simd_id, shared_sums);

    if (local_id == 0u) {
        tg.any_extra = extra_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg.any_extra != 0u) {
        uint cur_n = keep_blocks;
        const uint quad_iters = (params.block_count + (WORKGROUP_SIZE * 4u) - 1u) / (WORKGROUP_SIZE * 4u);
        const uint total_iters = quad_iters << 2u;

        for (uint iter = 0u; iter < total_iters; iter++) {
            uint vec_i = (iter >> 2u) * WORKGROUP_SIZE + local_id;
            uint b = (vec_i << 2u) + (iter & 3u);
            bool in_range = (b < params.block_count) && (b != best_idx);
            ulong v = in_range ? block_max[b] : 0ULL;
            bool pass = in_range && (v > thresh);
            uint added = 0u;
            uint off = threadgroup_exclusive_scan_256(pass ? 1u : 0u, simd_id, lane_id, shared_sums, added);

            if (added == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            if (cur_n + added <= WORKGROUP_SIZE) {
                if (pass) {
                    s_val[cur_n + off] = v;
                    s_idx[cur_n + off] = b;
                }

                cur_n += added;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (local_id >= cur_n) {
                    s_val[local_id] = 0ULL;
                    s_idx[local_id] = 0u;
                }

                bitonic_sort_desc_256(local_id, s_val, s_idx);
                cur_n = keep_blocks;
                thresh = s_val[keep_blocks - 1u];
            } else {
                uint cap1 = WORKGROUP_SIZE - cur_n;

                if (pass && off < cap1) {
                    s_val[cur_n + off] = v;
                    s_idx[cur_n + off] = b;
                }

                bitonic_sort_desc_256(local_id, s_val, s_idx);

                uint rem_added = added - cap1;

                if (local_id >= keep_blocks + rem_added) {
                    s_val[local_id] = 0ULL;
                    s_idx[local_id] = 0u;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (pass && off >= cap1) {
                    uint r = off - cap1;
                    s_val[keep_blocks + r] = v;
                    s_idx[keep_blocks + r] = b;
                }

                bitonic_sort_desc_256(local_id, s_val, s_idx);
                cur_n = keep_blocks;
                thresh = s_val[keep_blocks - 1u];
            }
        }
    }

    uint valid_sum = threadgroup_sum_256(
        (local_id < keep_blocks && s_val[local_id] > 0ULL) ? 1u : 0u,
        local_id, simd_id, shared_sums
    );

    if (local_id == 0u) {
        tg.valid_blocks = valid_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint valid_blocks = tg.valid_blocks;
    uint num_top_blocks = min(valid_blocks, K);
    ulong floor_score = (valid_blocks > K) ? s_val[K] : 0ULL;
    ulong best_block_score = (num_top_blocks > 0u) ? s_val[0] : 0ULL;

    if (num_top_blocks == 0u || unpack_block_count(best_block_score) < MIN_MERGE_COUNT) {
        if (local_id == 0u) {
            atomic_store_explicit(&global_atomics.error_flag, ERR_NO_MORE_PAIRS, memory_order_relaxed);
            stage_empty_wave(ws, indirect, batch_done, batch_slot, state.merges_done);
        }

        return;
    }

    device uint *out_top_blocks = wave_scratch + WS_TOP_BLOCKS_OFFSET;
    device atomic_uint *pool_cnt = (device atomic_uint *)(wave_scratch + WS_POOL_CNT_OFFSET);

    if (local_id < num_top_blocks) {
        out_top_blocks[local_id] = s_idx[local_id];
    }

    if (local_id == 0u) {
        ws.num_top_blocks = num_top_blocks;
        ws.floor_lo = uint(floor_score & 0xFFFFFFFFULL);
        ws.floor_hi = uint(floor_score >> 32u);
        atomic_store_explicit(pool_cnt, 0u, memory_order_relaxed);
        set_indirect_grid_1d(&indirect[INDIRECT_TOPK_PAIRS_BASE], num_top_blocks);
    }
}


struct WaveTopKPairsBroadcast {
    ulong floor;
    uint block_id;
    uint num_blocks;
    uint pool_base;
};

/*
 * Wave step 2b (indirect grid = `num_top_blocks` parallel threadgroups):
 *   - One 256-thread threadgroup per candidate block scans `slots_per_block` coalesced
 *     across GPU cores simultaneously, skipping `pair_ids` loads when `cnt < floor_cnt`
 *     and using two-stage split-fold whenever `cur_n + added > WORKGROUP_SIZE`.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_wave_topk_pairs(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uint *pair_counts [[buffer(2)]],
    device const uint *pair_ids [[buffer(3)]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    constant StepParams &params [[buffer(14)]],
    device uint *wave_scratch [[buffer(17)]]
) {
    device const WaveState &ws = *(device const WaveState *)wave_scratch;
    device const uint *top_blocks = wave_scratch + WS_TOP_BLOCKS_OFFSET;
    device atomic_uint *pool_cnt = (device atomic_uint *)(wave_scratch + WS_POOL_CNT_OFFSET);
    device ulong *pool_vals = (device ulong *)(wave_scratch + WS_POOL_VALS_OFFSET);
    device uint *pool_slots = wave_scratch + WS_POOL_SLOTS_OFFSET;

    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];
    threadgroup ulong s_val[WORKGROUP_SIZE];
    threadgroup uint s_idx[WORKGROUP_SIZE];
    threadgroup WaveTopKPairsBroadcast tg;

    if (local_id == 0u) {
        uint nb = ws.num_top_blocks;
        bool ok = atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) == ERR_NONE;
        tg.num_blocks = ok ? nb : 0u;
        tg.block_id = (group_id < nb) ? top_blocks[group_id] : 0u;
        tg.floor = (ulong(ws.floor_hi) << 32u) | ulong(ws.floor_lo);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (group_id >= tg.num_blocks) {
        return;
    }

    const uint K = min(WAVE_MAX_K, max(1u, params.wave_k));
    const uint block_start = tg.block_id * params.slots_per_block;
    ulong local_thresh = tg.floor;
    uint cur_n = 0u;

    for (uint sub = 0u; sub < params.slots_per_block; sub += WORKGROUP_SIZE) {
        uint offset = sub + local_id;
        bool in_range = offset < params.slots_per_block;
        uint slot = block_start + offset;
        ulong v = 0ULL;
        uint min_cnt = max(MIN_MERGE_COUNT, uint(local_thresh >> 32u));

        if (in_range) {
            uint cnt = pair_counts[slot];
            if (cnt >= min_cnt) {
                v = pack_block_max(cnt, pair_ids[slot]);
            }
        }

        bool pass = in_range && (v > local_thresh);
        uint added = 0u;
        uint off = threadgroup_exclusive_scan_256(pass ? 1u : 0u, simd_id, lane_id, shared_sums, added);

        if (added == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        if (cur_n + added <= WORKGROUP_SIZE) {
            if (pass) {
                s_val[cur_n + off] = v;
                s_idx[cur_n + off] = slot;
            }

            cur_n += added;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (cur_n > K) {
                if (local_id >= cur_n) {
                    s_val[local_id] = 0ULL;
                    s_idx[local_id] = 0u;
                }

                bitonic_sort_desc_256(local_id, s_val, s_idx);
                cur_n = K;
                local_thresh = s_val[K - 1u];
            }
        } else {
            uint cap1 = WORKGROUP_SIZE - cur_n;

            if (pass && off < cap1) {
                s_val[cur_n + off] = v;
                s_idx[cur_n + off] = slot;
            }

            bitonic_sort_desc_256(local_id, s_val, s_idx);

            uint rem_added = added - cap1;

            if (local_id >= K + rem_added) {
                s_val[local_id] = 0ULL;
                s_idx[local_id] = 0u;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (pass && off >= cap1) {
                uint r = off - cap1;
                s_val[K + r] = v;
                s_idx[K + r] = slot;
            }

            cur_n = K + rem_added;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (cur_n > K) {
                bitonic_sort_desc_256(local_id, s_val, s_idx);
                cur_n = K;
                local_thresh = s_val[K - 1u];
            }
        }
    }

    if (cur_n == 0u) {
        return;
    }

    if (local_id == 0u) {
        tg.pool_base = atomic_fetch_add_explicit(pool_cnt, cur_n, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dst = tg.pool_base + local_id;
    if (local_id < cur_n && dst < WAVE_POOL_CAP) {
        pool_vals[dst] = s_val[local_id];
        pool_slots[dst] = s_idx[local_id];
    }
}


struct WaveTopKFinalizeBroadcast {
    uint pool_n;
    uint skip;
};

/*
 * Wave step 2c (1 threadgroup of 256 threads):
 *   - Sorts `pool_vals[0..<pool_n]` in shared memory (folding chunks when `pool_n > 256`)
 *     and stages `WaveCand[0..<cand_count]` + `INDIRECT_INSPECT_BASE`.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_wave_topk_finalize(
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uint *pair_counts [[buffer(2)]],
    device const uint *pair_ids [[buffer(3)]],
    device const atomic_uint *list_info [[buffer(4)]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device IterState &state [[buffer(11)]],
    device uint *indirect [[buffer(13)]],
    constant StepParams &params [[buffer(14)]],
    device uint *wave_scratch [[buffer(17)]],
    constant WaveParams &wave_params [[buffer(18)]]
) {
    device WaveState &ws = *(device WaveState *)wave_scratch;
    device WaveCand *cands = (device WaveCand *)(wave_scratch + WS_CANDS_OFFSET);
    device uint *batch_done = wave_scratch + WS_BATCH_DONE_OFFSET;
    device atomic_uint *pool_cnt = (device atomic_uint *)(wave_scratch + WS_POOL_CNT_OFFSET);
    device const ulong *pool_vals = (device const ulong *)(wave_scratch + WS_POOL_VALS_OFFSET);
    device const uint *pool_slots = wave_scratch + WS_POOL_SLOTS_OFFSET;

    const uint batch_slot = wave_params.batch_slot & 7u;

    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];
    threadgroup ulong s_val[WORKGROUP_SIZE];
    threadgroup uint s_idx[WORKGROUP_SIZE];
    threadgroup WaveTopKFinalizeBroadcast tg;

    if (local_id == 0u) {
        bool active = (ws.num_top_blocks > 0u)
            && (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) == ERR_NONE);
        tg.skip = active ? 0u : 1u;
        tg.pool_n = active
            ? min(WAVE_POOL_CAP, atomic_exchange_explicit(pool_cnt, 0u, memory_order_relaxed))
            : 0u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg.skip != 0u) {
        return;
    }

    const uint pool_n = tg.pool_n;
    if (pool_n == 0u) {
        if (local_id == 0u) {
            atomic_store_explicit(&global_atomics.error_flag, ERR_ARGMAX_MISMATCH, memory_order_relaxed);
            stage_empty_wave(ws, indirect, batch_done, batch_slot, state.merges_done);
        }

        return;
    }

    const uint K = min(WAVE_MAX_K, max(1u, params.wave_k));

    if (local_id < pool_n) {
        s_val[local_id] = pool_vals[local_id];
        s_idx[local_id] = pool_slots[local_id];
    } else {
        s_val[local_id] = 0ULL;
        s_idx[local_id] = 0u;
    }

    bitonic_sort_desc_256(local_id, s_val, s_idx);

    const uint fold_stride = WORKGROUP_SIZE - WAVE_MAX_K;
    for (uint base = WORKGROUP_SIZE; base < pool_n; base += fold_stride) {
        uint chunk = min(fold_stride, pool_n - base);

        if (local_id >= K) {
            if (local_id < K + chunk) {
                uint src = base + (local_id - K);
                s_val[local_id] = pool_vals[src];
                s_idx[local_id] = pool_slots[src];
            } else {
                s_val[local_id] = 0ULL;
                s_idx[local_id] = 0u;
            }
        }

        bitonic_sort_desc_256(local_id, s_val, s_idx);
    }

    uint cur_n = min(pool_n, K);
    uint rem_merges = state.max_merges - state.merges_done;
    uint rem_tokens = (TOKEN_MASK + 1u) - state.next_token_id;
    uint cand_count = min(cur_n, min(K, min(rem_merges, rem_tokens)));

    if (cand_count == 0u) {
        if (local_id == 0u) {
            atomic_store_explicit(&global_atomics.error_flag, ERR_NO_MORE_PAIRS, memory_order_relaxed);
            stage_empty_wave(ws, indirect, batch_done, batch_slot, state.merges_done);
        }

        return;
    }

    uint my_len = 0u;
    uint my_slot = 0u;
    uint my_cnt = 0u;
    uint my_pair = 0u;
    uint my_end = 0u;

    if (local_id < cand_count) {
        my_slot = s_idx[local_id];
        my_cnt = unpack_block_count(s_val[local_id]);
        my_pair = unpack_block_pair(s_val[local_id]);

        if (pair_counts[my_slot] != my_cnt || pair_ids[my_slot] != my_pair) {
            atomic_store_explicit(&global_atomics.error_flag, ERR_ARGMAX_MISMATCH, memory_order_relaxed);
        }

        my_end = atomic_load_explicit(&list_info[my_slot * LIST_INFO_STRIDE + LIST_END], memory_order_relaxed);
        my_len = atomic_load_explicit(&list_info[my_slot * LIST_INFO_STRIDE + LIST_LEN], memory_order_relaxed);
    }

    uint inspect_total = 0u;
    uint work_start = threadgroup_exclusive_scan_256(my_len, simd_id, lane_id, shared_sums, inspect_total);

    if (local_id < cand_count) {
        WaveCand c;
        c.pair = my_pair;
        c.count = my_cnt;
        c.slot = my_slot;
        c.list_base = my_end - my_len;
        c.list_len = my_len;
        c.work_start = work_start;
        c.work_end = work_start + my_len;
        c._pad = 0u;
        cands[local_id] = c;
    }

    if (local_id == 0u) {
        ws.wave_id += 1u;
        ws.cand_count = cand_count;
        ws.certified_count = 0u;
        ws.inspect_total = inspect_total;
        ws.apply_total = 0u;
        set_indirect_grid_1d(&indirect[INDIRECT_INSPECT_BASE], (inspect_total + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE);
    }
}
