/* ============================================================
 * WAVEFRONT CERTIFY
 * ============================================================ */

struct WaveReduceBroadcast {
    uint cand_count;
};

/*
 * Wave step 4a (`SELECT_GROUPS = 8` parallel threadgroups):
 *   - Distributes sketch reduction across GPU cores and resets only non-zero buckets.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_wave_reduce_sketch(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device uint *wave_scratch [[buffer(17)]]
) {
    device const WaveState &ws = *(device const WaveState *)wave_scratch;
    device atomic_uint *left_cnt   = (device atomic_uint *)(wave_scratch + WS_LEFT_CNT_OFFSET);
    device atomic_uint *left_min_x = (device atomic_uint *)(wave_scratch + WS_LEFT_MINX_OFFSET);
    device atomic_uint *right_cnt  = (device atomic_uint *)(wave_scratch + WS_RIGHT_CNT_OFFSET);
    device uint *out_max_rc        = wave_scratch + WS_CAND_MAX_RC_OFFSET;
    device ulong *out_max_lp       = (device ulong *)(wave_scratch + WS_CAND_MAX_LP_OFFSET);

    threadgroup WaveReduceBroadcast tg;
    threadgroup uint shared_u32[SIMD_GROUPS_PER_TG];
    threadgroup ulong shared_u64[SIMD_GROUPS_PER_TG];

    if (local_id == 0u) {
        tg.cand_count = ws.cand_count;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cand_count = tg.cand_count;
    if (cand_count == 0u) {
        return;
    }

    for (uint i = group_id; i < cand_count; i += SELECT_GROUPS) {
        uint idx = i * WAVE_SKETCH_BUCKETS + local_id;
        uint lc = atomic_load_explicit(&left_cnt[idx], memory_order_relaxed);
        uint rc = atomic_load_explicit(&right_cnt[idx], memory_order_relaxed);
        uint lx = ALL_BITS_SET;

        if (lc != 0u) {
            lx = atomic_load_explicit(&left_min_x[idx], memory_order_relaxed);
            atomic_store_explicit(&left_cnt[idx], 0u, memory_order_relaxed);
            atomic_store_explicit(&left_min_x[idx], ALL_BITS_SET, memory_order_relaxed);
        }

        if (rc != 0u) {
            atomic_store_explicit(&right_cnt[idx], 0u, memory_order_relaxed);
        }

        ulong lp = (lc == 0u) ? 0ULL : ((ulong(lc) << 32u) | ulong(ALL_BITS_SET - lx));
        uint g_rc = simd_max_u32(rc);
        ulong g_lp = simd_max_u64(lp);

        if (lane_id == 0u) {
            shared_u32[simd_id] = g_rc;
            shared_u64[simd_id] = g_lp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            uint v_rc = (lane_id < SIMD_GROUPS_PER_TG) ? shared_u32[lane_id] : 0u;
            ulong v_lp = (lane_id < SIMD_GROUPS_PER_TG) ? shared_u64[lane_id] : 0ULL;
            v_rc = simd_max_u32(v_rc);
            v_lp = simd_max_u64(v_lp);

            if (lane_id == 0u) {
                out_max_rc[i] = v_rc;
                out_max_lp[i] = v_lp;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


struct WaveCertifyBroadcast {
    uint cand_count;
    uint certified_b;
    uint base_tok;
    uint base_merges;
};

/*
 * Wave step 4b (1 threadgroup of 256 threads):
 *   - Certifies the longest exact prefix `B` satisfying disjointness, no new-pair
 *     overtaking, and pre-apply zero-rollback capacity reservations.
 *   - Logs `B` merges, queues winner blocks dirty, and stages `bpe_wave_apply`.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_wave_certify(
    uint local_id [[thread_position_in_threadgroup]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device IterState &state [[buffer(11)]],
    device uint *merge_log [[buffer(12)]],
    device uint *indirect [[buffer(13)]],
    constant StepParams &params [[buffer(14)]],
    device uint *dirty_blocks [[buffer(15)]],
    device uint *wave_scratch [[buffer(17)]],
    constant WaveParams &wave_params [[buffer(18)]]
) {
    device WaveState &ws = *(device WaveState *)wave_scratch;
    device const WaveCand *cands      = (device const WaveCand *)(wave_scratch + WS_CANDS_OFFSET);
    device uint *prev_pairs           = wave_scratch + WS_PREV_PAIRS_OFFSET;
    device uint *prev_slots           = wave_scratch + WS_PREV_SLOTS_OFFSET;
    device atomic_uint *conflict      = (device atomic_uint *)(wave_scratch + WS_CONFLICT_OFFSET);
    device atomic_uint *cand_records  = (device atomic_uint *)(wave_scratch + WS_RECORDS_OFFSET);
    device uint *batch_done           = wave_scratch + WS_BATCH_DONE_OFFSET;
    device const uint *in_max_rc      = wave_scratch + WS_CAND_MAX_RC_OFFSET;
    device const ulong *in_max_lp     = (device const ulong *)(wave_scratch + WS_CAND_MAX_LP_OFFSET);

    const uint batch_slot = wave_params.batch_slot & 7u;
    const uint dry_run = wave_params.dry_run;

    threadgroup WaveCertifyBroadcast tg;
    threadgroup uint cand_max_rc[WAVE_MAX_K];
    threadgroup ulong cand_max_lp[WAVE_MAX_K];
    threadgroup uint conflict_snap[WAVE_MAX_K];
    threadgroup uint records_snap[WAVE_MAX_K];

    if (local_id == 0u) {
        tg.cand_count = ws.cand_count;
        state.log_count = 0u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cand_count = tg.cand_count;
    if (cand_count == 0u) {
        if (local_id == 0u) {
            batch_done[batch_slot] = state.merges_done;
        }
        return;
    }

    if (local_id < cand_count) {
        conflict_snap[local_id] = atomic_load_explicit(&conflict[local_id], memory_order_relaxed);
        records_snap[local_id] = atomic_load_explicit(&cand_records[local_id], memory_order_relaxed);
        atomic_store_explicit(&conflict[local_id], 0u, memory_order_relaxed);
        atomic_store_explicit(&cand_records[local_id], 0u, memory_order_relaxed);
        cand_max_rc[local_id] = in_max_rc[local_id];
        cand_max_lp[local_id] = in_max_lp[local_id];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (local_id == 0u) {
        uint err_now = atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed);
        uint B = 0u;

        if (err_now == ERR_NONE) {
            uint cur_list_top = atomic_load_explicit(&global_atomics.list_top, memory_order_relaxed);
            uint cur_table_used = atomic_load_explicit(&global_atomics.table_used, memory_order_relaxed);
            uint max_safe_table = state.table_size - (state.table_size >> 2u);

            uint cum_records = 0u;
            uint run_max_rc = 0u;
            ulong run_max_lp = 0ULL;

            for (uint k = 0u; k < cand_count; k++) {
                WaveCand c = cands[k];

                if (k > 0u) {
                    if (conflict_snap[k] != 0u) {
                        ws.trunc_by_conflict += 1u;
                        break;
                    }

                    uint max_lc = uint(run_max_lp >> 32u);
                    uint min_lx = ALL_BITS_SET - uint(run_max_lp & ulong(ALL_BITS_SET));
                    uint a_k = unpack_first(c.pair);
                    bool overtaken = (run_max_rc > c.count)
                        || (max_lc > c.count)
                        || (max_lc == c.count && run_max_lp != 0ULL && min_lx < a_k);

                    if (overtaken) {
                        ws.trunc_by_newpair += 1u;
                        break;
                    }
                }

                uint rec_k = records_snap[k];
                bool log_ok = (rec_k <= params.log_cap - cum_records);
                bool arena_ok = (cur_list_top <= params.list_cap)
                    && (cum_records <= params.list_cap - cur_list_top)
                    && (rec_k <= params.list_cap - cur_list_top - cum_records);
                bool table_ok = (cur_table_used < max_safe_table)
                    && (cum_records <= max_safe_table - cur_table_used)
                    && (rec_k <= max_safe_table - cur_table_used - cum_records);

                if (!log_ok || !arena_ok || !table_ok) {
                    if (k == 0u) {
                        uint cap_err = !log_ok
                            ? ERR_APPEND_LOG_FULL
                            : (!arena_ok ? ERR_LIST_ARENA_FULL : ERR_PAIR_TABLE_FULL);
                        atomic_store_explicit(&global_atomics.error_flag, cap_err, memory_order_relaxed);
                    } else {
                        ws.trunc_by_cap += 1u;
                    }
                    break;
                }

                B = k + 1u;
                cum_records += rec_k;
                run_max_rc = max(run_max_rc, cand_max_rc[k]);
                run_max_lp = max(run_max_lp, cand_max_lp[k]);
            }
        }

        tg.certified_b = B;
        tg.base_tok = state.next_token_id;
        tg.base_merges = state.merges_done;
        ws.base_token_id = state.next_token_id;
        ws.certified_count = B;

        if (B == 0u) {
            ws.cand_count = 0u;
            ws.apply_total = 0u;
            batch_done[batch_slot] = state.merges_done;
            set_indirect_grid_1d(&indirect[INDIRECT_APPLY_BASE], 0u);
            set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 0u);
        } else if (dry_run != 0u) {
            ws.apply_total = 0u;
            batch_done[batch_slot] = state.merges_done;
            set_indirect_grid_1d(&indirect[INDIRECT_APPLY_BASE], 0u);
            set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 0u);
        } else {
            uint apply_total = cands[B - 1u].work_end;
            ws.apply_total = apply_total;
            ws.prev_certified_count = B;
            ws.total_waves += 1u;
            state.next_token_id += B;
            state.merges_done += B;
            batch_done[batch_slot] = state.merges_done;
            set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 1u);
            set_indirect_grid_1d(&indirect[INDIRECT_APPLY_BASE], (apply_total + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint B = tg.certified_b;
    if (B == 0u || dry_run != 0u) {
        return;
    }

    if (local_id < B) {
        WaveCand c = cands[local_id];
        uint log_base = (tg.base_merges + local_id) * MERGE_LOG_STRIDE;
        merge_log[log_base + MERGE_LOG_PAIR]  = c.pair;
        merge_log[log_base + MERGE_LOG_TOKEN] = tg.base_tok + local_id;
        merge_log[log_base + MERGE_LOG_COUNT] = c.count;

        prev_pairs[local_id] = c.pair;
        prev_slots[local_id] = c.slot;

        device atomic_uint *refresh_indirect = (device atomic_uint *)&indirect[INDIRECT_REFRESH_BASE];
        queue_dirty_block(c.slot / params.slots_per_block, global_atomics, dirty_blocks, refresh_indirect);
    }
}
