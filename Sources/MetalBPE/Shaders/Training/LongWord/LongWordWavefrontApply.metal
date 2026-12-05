/* ============================================================
 * LONG-WORD WAVEFRONT APPLY
 * ============================================================ */

/* Exact Wavefront Step 5a: short-word dense apply + long-word `B1` mark & staging. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_long_wave_apply(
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
    device const uint *wave_scratch [[buffer(17)]],
    device const ushort *long_sym [[buffer(19)]],
    device const int *long_prv [[buffer(20)]],
    device const int *long_nxt [[buffer(21)]],
    device const uint *long_word [[buffer(22)]],
    device atomic_uint *long_mark [[buffer(23)]],
    device uint *long_acc_pos [[buffer(24)]],
    device LongWordState &long_state [[buffer(25)]],
    device uchar *long_acc_rank [[buffer(26)]]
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
    const uint raw = list_arena[cand.list_base + (gid - cand.work_start)];
    const uint expected_claim = (tg.wave_id << 8u) | (0xFFu - j);

    if ((raw & LONG_WORD_TAG) != 0u) {
        uint p = raw & LONG_WORD_MASK;
        uint word_id = long_word[p];
        if (word_claim[word_id] != expected_claim) {
            return;
        }
        bpe_accept_long_b1(
            p, unpack_first(cand.pair), unpack_second(cand.pair), tg.base_tok + j, uchar(j),
            global_atomics, long_sym, long_prv, long_nxt, long_mark,
            long_state, long_acc_pos, long_acc_rank, indirect
        );
        return;
    }

    const uint word_id = raw;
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
    uint merged_count = 0u;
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
            merged_count += 1u;
        } else {
            word_syms[offset + write_pos] = ushort(cur_sym);
            prev_orig = cur_sym;
            last_out = cur_sym;
            read_pos += 1u;
            write_pos += 1u;
        }
    }

    atomic_store_explicit(&word_meta[meta_base + META_LENGTH], write_pos, memory_order_relaxed);

    if (winner_sub != 0u) {
        atomic_fetch_sub_explicit(&pair_counts[cand.slot], winner_sub, memory_order_relaxed);
    }

    uint group_merged = simd_sum(merged_count);
    if (simd_is_first() && group_merged != 0u) {
        atomic_fetch_sub_explicit(&global_atomics.symbol_total, group_merged, memory_order_relaxed);
    }
}


/* Exact Wavefront Step 5b (indirect grid = `ceil(M / 256)`, 0 TGs when `M == 0`): parallel neighbor updates. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_long_wave_apply_b2(
    uint gid [[thread_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    device const uint *word_meta [[buffer(1)]],
    device atomic_uint *pair_counts [[buffer(2)]],
    device atomic_uint *pair_ids [[buffer(3)]],
    device atomic_uint *list_info [[buffer(4)]],
    device uint *append_log [[buffer(6)]],
    device uint *new_lists [[buffer(7)]],
    BPEBlockMaxPtr block_max [[buffer(8)]],
    device const ulong *block_max_snap [[buffer(9)]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device atomic_uint *indirect [[buffer(13)]],
    constant StepParams &params [[buffer(14)]],
    device uint *dirty_blocks [[buffer(15)]],
    device const uint *wave_scratch [[buffer(17)]],
    device const ushort *long_sym [[buffer(19)]],
    device const int *long_prv [[buffer(20)]],
    device const int *long_nxt [[buffer(21)]],
    device const uint *long_word [[buffer(22)]],
    device const atomic_uint *long_mark [[buffer(23)]],
    device const uint *long_acc_pos [[buffer(24)]],
    device LongWordState &long_state [[buffer(25)]],
    device const uchar *long_acc_rank [[buffer(26)]]
) {
    threadgroup WaveCand tg_cands[WAVE_MAX_K];
    threadgroup uint tg_base_tok;

    device const WaveState &ws = *(device const WaveState *)wave_scratch;
    device const WaveCand *cands = (device const WaveCand *)(wave_scratch + WS_CANDS_OFFSET);

    if (local_id == 0u) {
        tg_base_tok = ws.base_token_id;
    }

    if (local_id < WAVE_MAX_K) {
        tg_cands[local_id] = cands[local_id];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Consumer double-lock: clamp `acc_0` to `acc_cap` before reading `long_acc_pos` or forwarding `acc_1`. */
    uint total_m = min(atomic_load_explicit(&long_state.acc_0, memory_order_relaxed), long_state.acc_cap);

    if (gid == 0u) {
        long_state.acc_1 = total_m;
        atomic_store_explicit(&indirect[INDIRECT_LONG_B2_BASE], 0u, memory_order_relaxed);
    }

    bool ok = atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) == ERR_NONE;
    bool active = ok && (gid < total_m);

    uint my_sub = 0u;
    uint my_slot = 0u;
    uint my_merged = 0u;
    device atomic_uint *refresh_indirect = &indirect[INDIRECT_REFRESH_BASE];

    if (active) {
        uint p = long_acc_pos[gid];
        uint j = uint(long_acc_rank[gid]);
        WaveCand cand = tg_cands[j];
        uint wi = long_word[p];
        uint wt = word_meta[wi * WORD_META_STRIDE + META_WEIGHT];
        uint left_sym = unpack_first(cand.pair);
        uint right_sym = unpack_second(cand.pair);
        uint new_sym = tg_base_tok + j;
        uint mark = new_sym;
        uint table_mask = params.table_mask;
        uint slots_per_block = params.slots_per_block;
        uint log_cap = params.log_cap;

        my_sub = wt;
        my_slot = cand.slot;
        my_merged = 1u;

        int q = long_nxt[p];
        int l = long_prv[p];
        int r = long_nxt[q];

        if (l >= 0) {
            int lp = long_prv[l];
            bool l_is_right_half = (lp >= 0) && (atomic_load_explicit(&long_mark[lp], memory_order_relaxed) == mark);
            uint old_p = l_is_right_half ? pack_pair(right_sym, left_sym) : pack_pair(uint(long_sym[l]), left_sym);
            uint new_p = l_is_right_half ? pack_pair(new_sym, new_sym)    : pack_pair(uint(long_sym[l]), new_sym);
            uint rec_pos = l_is_right_half ? uint(lp) : uint(l);

            apply_sub(old_p, wt, pair_ids, pair_counts, block_max_snap, global_atomics,
                      dirty_blocks, refresh_indirect, table_mask, slots_per_block);
            uint slot = apply_add(new_p, wt, pair_ids, pair_counts, block_max, block_max_snap,
                                  global_atomics, dirty_blocks, refresh_indirect, table_mask, slots_per_block);
            if (slot != INVALID_TOKEN) {
                list_record(slot, LONG_WORD_TAG | rec_pos, list_info, append_log, new_lists, global_atomics, log_cap);
            }
        }

        if (r >= 0) {
            bool r_is_left_half = (atomic_load_explicit(&long_mark[r], memory_order_relaxed) == mark);
            if (!r_is_left_half) {
                uint rs = uint(long_sym[r]);
                apply_sub(pack_pair(right_sym, rs), wt, pair_ids, pair_counts, block_max_snap, global_atomics,
                          dirty_blocks, refresh_indirect, table_mask, slots_per_block);
                uint slot = apply_add(pack_pair(new_sym, rs), wt, pair_ids, pair_counts, block_max, block_max_snap,
                                      global_atomics, dirty_blocks, refresh_indirect, table_mask, slots_per_block);
                if (slot != INVALID_TOKEN) {
                    list_record(slot, LONG_WORD_TAG | p, list_info, append_log, new_lists, global_atomics, log_cap);
                }
            }
        }
    }

    uint first_slot = simd_broadcast_first(my_slot);
    uint aligned_slot = active ? my_slot : first_slot;
    if (simd_all(aligned_slot == first_slot)) {
        uint group_sub = simd_sum(my_sub);
        if (simd_is_first() && group_sub != 0u) {
            atomic_fetch_sub_explicit(&pair_counts[first_slot], group_sub, memory_order_relaxed);
        }
    } else if (my_sub != 0u) {
        atomic_fetch_sub_explicit(&pair_counts[my_slot], my_sub, memory_order_relaxed);
    }

    uint group_merged = simd_sum(my_merged);
    if (simd_is_first() && group_merged != 0u) {
        atomic_fetch_sub_explicit(&global_atomics.symbol_total, group_merged, memory_order_relaxed);
    }
}


/* Exact Wavefront Step 5c (indirect grid = `ceil(M / 256)`): data-race-free parallel doubly-linked splice. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_long_wave_apply_b3(
    uint gid [[thread_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device atomic_uint *indirect [[buffer(13)]],
    device const uint *wave_scratch [[buffer(17)]],
    device ushort *long_sym [[buffer(19)]],
    device int *long_prv [[buffer(20)]],
    device int *long_nxt [[buffer(21)]],
    device const uint *long_acc_pos [[buffer(24)]],
    device LongWordState &long_state [[buffer(25)]],
    device const uchar *long_acc_rank [[buffer(26)]]
) {
    threadgroup uint tg_base_tok;

    if (local_id == 0u) {
        device const WaveState &ws = *(device const WaveState *)wave_scratch;
        tg_base_tok = ws.base_token_id;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_m = min(long_state.acc_1, long_state.acc_cap);

    if (gid == 0u) {
        atomic_store_explicit(&long_state.acc_0, 0u, memory_order_relaxed);
        atomic_store_explicit(&indirect[INDIRECT_LONG_B3_BASE], 0u, memory_order_relaxed);
    }

    if (gid >= total_m) {
        return;
    }

    if (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE) {
        return;
    }

    uint p = long_acc_pos[gid];
    uint j = uint(long_acc_rank[gid]);
    int q = long_nxt[p];
    int r = long_nxt[q];

    long_sym[p] = ushort(tg_base_tok + j);
    long_nxt[p] = r;
    if (r >= 0) {
        long_prv[r] = int(p);
    }
    long_prv[q] = -2;
    long_nxt[q] = -1;
}
