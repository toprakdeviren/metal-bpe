/*
 * Merge / wave step 1 (indirect grid = `1 + dirty_count`):
 *   - Threadgroup 0 assigns `list_arena` ranges to `new_lists` from the previous merge/wave,
 *     syncs clean `block_max_snap` entries, and snapshots `log_count`.
 *   - Threadgroups `1..dirty_count` rescan the dirty argmax blocks in parallel.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_refresh_max(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uint *pair_counts [[buffer(2)]],
    device const uint *pair_ids [[buffer(3)]],
    device atomic_uint *list_info [[buffer(4)]],
    device const uint *new_lists [[buffer(7)]],
    device ulong *block_max [[buffer(8)]],
    device ulong *block_max_snap [[buffer(9)]],
    device GlobalAtomics &global_atomics [[buffer(10)]],
    device IterState &state [[buffer(11)]],
    constant StepParams &params [[buffer(14)]],
    device const uint *dirty_blocks [[buffer(15)]]
) {
    threadgroup uint shared_counts[SIMD_GROUPS_PER_TG];
    threadgroup uint shared_pairs[SIMD_GROUPS_PER_TG];

    if (group_id == 0u) {
        bool has_error = atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE;

        if (has_error) {
            if (local_id == 0u) {
                state.log_count = 0u;
                atomic_store_explicit(&global_atomics.new_lists, 0u, memory_order_relaxed);
                atomic_store_explicit(&global_atomics.log_top, 0u, memory_order_relaxed);
            }

            return;
        }

        uint new_count = min(atomic_load_explicit(&global_atomics.new_lists, memory_order_relaxed), params.log_cap);
        uint list_top = atomic_load_explicit(&global_atomics.list_top, memory_order_relaxed);
        bool list_overflow = false;

        for (uint base = 0u; base < new_count; base += WORKGROUP_SIZE) {
            uint index = base + local_id;
            uint slot = 0u;
            uint length = 0u;

            if (index < new_count) {
                slot = new_lists[index];
                length = atomic_load_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_LEN], memory_order_relaxed);

                uint block = slot / params.slots_per_block;
                uint dirty_word = atomic_load_explicit(&global_atomics.dirty[block >> BIT_WORD_SHIFT], memory_order_relaxed);
                bool block_is_clean = ((dirty_word >> (block & BIT_INDEX_MASK)) & 1u) == 0u;

                if (block_is_clean) {
                    block_max_snap[block] = block_max[block];
                }
            }

            uint block_sum = 0u;
            uint my_offset = threadgroup_exclusive_scan_256(length, simd_id, lane_id, shared_counts, block_sum);

            if (index < new_count) {
                bool fits = list_top < params.list_cap
                    && my_offset < params.list_cap - list_top
                    && length <= params.list_cap - list_top - my_offset;

                if (!fits) {
                    list_overflow = true;
                } else {
                    uint end_offset = list_top + my_offset + length;
                    atomic_store_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], end_offset, memory_order_relaxed);
                }
            }

            uint available = (list_top < params.list_cap) ? (params.list_cap - list_top) : 0u;

            if (block_sum > available) {
                list_overflow = true;
                list_top = params.list_cap;
            } else {
                list_top += block_sum;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (list_overflow) {
            atomic_store_explicit(&global_atomics.error_flag, ERR_LIST_ARENA_FULL, memory_order_relaxed);
        }

        if (local_id == 0u) {
            if (new_count > 0u && !list_overflow) {
                atomic_store_explicit(&global_atomics.list_top, list_top, memory_order_relaxed);
            }

            uint logged = atomic_exchange_explicit(&global_atomics.log_top, 0u, memory_order_relaxed);
            atomic_store_explicit(&global_atomics.new_lists, 0u, memory_order_relaxed);
            state.log_count = list_overflow ? 0u : min(logged, params.log_cap);
        }

        return;
    }

    const uint slots_per_block = params.slots_per_block;
    uint block = dirty_blocks[group_id - 1u];
    uint block_start = block * slots_per_block;

    uint best_count = 0u;
    uint best_pair = 0u;

    for (uint offset = local_id; offset < slots_per_block; offset += WORKGROUP_SIZE) {
        uint slot = block_start + offset;
        uint count = pair_counts[slot];

        if (count >= best_count && count > 0u) {
            uint pair = pair_ids[slot];

            if (is_better(count, pair, best_count, best_pair)) {
                best_count = count;
                best_pair = pair;
            }
        }
    }

    threadgroup_reduce_better_256(best_count, best_pair, simd_id, lane_id, shared_counts, shared_pairs);

    if (simd_id == 0u && lane_id == 0u) {
        ulong packed = pack_block_max(best_count, best_pair);
        block_max[block] = packed;
        block_max_snap[block] = packed;
    }
}


inline void stage_empty_apply(device IterState &state, device uint *indirect) {
    state.apply_count = 0u;
    set_indirect_grid_1d(&indirect[INDIRECT_APPLY_BASE], 0u);
    set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 0u);
}


/* Validates invariants on lane 0, logs the winning merge, and stages indirect dispatch grids. */
inline bool select_winner(
    uint max_count,
    uint pair,
    device IterState &state,
    device uint *merge_log,
    device GlobalAtomics &global_atomics,
    device const uint *pair_ids,
    device const uint *pair_counts,
    device const atomic_uint *list_info,
    device uint *indirect,
    uint table_mask
) {
    if (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE) {
        stage_empty_apply(state, indirect);
        return false;
    }

    bool prev_winner_nonzero = state.winner_slot != INVALID_TOKEN
        && pair_ids[state.winner_slot] == state.winner_pair
        && pair_counts[state.winner_slot] != 0u;

    if (prev_winner_nonzero) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_STALE_WINNER_COUNT, memory_order_relaxed);
        stage_empty_apply(state, indirect);
        return false;
    }

    if (state.merges_done >= state.max_merges) {
        stage_empty_apply(state, indirect);
        return false;
    }

    bool done_merging = max_count < MIN_MERGE_COUNT || state.next_token_id > TOKEN_MASK;

    if (done_merging) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_NO_MORE_PAIRS, memory_order_relaxed);
        stage_empty_apply(state, indirect);
        return false;
    }

    state.symbol_a = unpack_first(pair);
    state.symbol_b = unpack_second(pair);
    state.max_count = max_count;
    state.new_symbol = state.next_token_id;

    uint log_base = state.merges_done * MERGE_LOG_STRIDE;
    merge_log[log_base + MERGE_LOG_PAIR]  = pair;
    merge_log[log_base + MERGE_LOG_TOKEN] = state.next_token_id;
    merge_log[log_base + MERGE_LOG_COUNT] = max_count;

    state.next_token_id += 1u;
    state.merges_done += 1u;

    uint slot = table_find_plain(pair, pair_ids, table_mask);
    state.winner_slot = slot;
    state.winner_pair = pair;

    if (slot == INVALID_TOKEN) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_PAIR_TABLE_FULL, memory_order_relaxed);
        stage_empty_apply(state, indirect);
        return false;
    }

    if (pair_counts[slot] != max_count) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_ARGMAX_MISMATCH, memory_order_relaxed);
        stage_empty_apply(state, indirect);
        return false;
    }

    uint end = atomic_load_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], memory_order_relaxed);
    uint length = atomic_load_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_LEN], memory_order_relaxed);
    state.apply_base = end - length;
    state.apply_count = length;

    uint apply_groups = (length + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    set_indirect_grid_1d(&indirect[INDIRECT_APPLY_BASE], apply_groups);
    set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 1u);
    return true;
}


/*
 * Merge step 2 (`SELECT_GROUPS` threadgroups):
 *   - All threadgroups scatter the previous merge's SoA `append_log` into `list_arena`.
 *   - Threadgroup 0 clears `dirty`, reduces `block_max` via `ulong4` loads, and selects the winner.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_select_walk(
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
    device uint *merge_log [[buffer(12)]],
    device uint *indirect [[buffer(13)]],
    constant StepParams &params [[buffer(14)]]
) {
    uint log_count = state.log_count;
    bool ok = atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) == ERR_NONE;

    if (log_count > 0u && ok) {
        const uint log_cap = params.log_cap;
        device const uint *log_slot = append_log;
        device const uint *log_pos  = append_log + log_cap;
        device const uint *log_word = append_log + log_cap * 2u;
        device const uint2 *info2   = (device const uint2 *)list_info;
        const uint stride = SELECT_GROUPS * WORKGROUP_SIZE;

        for (uint record = group_id * WORKGROUP_SIZE + local_id; record < log_count; record += stride) {
            uint slot = log_slot[record];
            uint pos = log_pos[record];
            uint word_id = log_word[record];
            uint2 info = info2[slot]; /* info.x = LIST_END, info.y = LIST_LEN */
            list_arena[info.x - info.y + pos] = word_id;
        }
    }

    if (group_id != 0u) {
        return;
    }

    for (uint word = local_id; word < DIRTY_WORDS; word += WORKGROUP_SIZE) {
        atomic_store_explicit(&global_atomics.dirty[word], 0u, memory_order_relaxed);
    }

    threadgroup uint shared_counts[SIMD_GROUPS_PER_TG];
    threadgroup uint shared_pairs[SIMD_GROUPS_PER_TG];

    ulong local_best = 0ULL;
    device const ulong4 *block_max4 = (device const ulong4 *)block_max;
    const uint vec_count = params.block_count >> 2u;

    for (uint index = local_id; index < vec_count; index += WORKGROUP_SIZE) {
        ulong4 quad = block_max4[index];
        local_best = max(local_best, max(max(quad.x, quad.y), max(quad.z, quad.w)));
    }

    uint best_count = unpack_block_count(local_best);
    uint best_pair = unpack_block_pair(local_best);
    threadgroup_reduce_better_256(best_count, best_pair, simd_id, lane_id, shared_counts, shared_pairs);

    if (simd_id == 0u && lane_id == 0u) {
        select_winner(best_count, best_pair, state, merge_log, global_atomics, pair_ids, pair_counts,
                      list_info, indirect, params.table_mask);
    }
}


/* Replaces an adjacent neighbor pair `old_pair` with `new_pair` around a merged occurrence. */
inline void replace_neighbor_pair(
    uint old_pair,
    uint new_pair,
    uint weight,
    uint word_id,
    uint meta_base,
    thread uint &stamp_state,
    thread uint *seen,
    thread uint &seen_count,
    device atomic_uint *word_meta,
    device atomic_uint *pair_ids,
    device atomic_uint *pair_counts,
    device atomic_uint *list_info,
    device uint *append_log,
    device uint *new_lists,
    BPEBlockMaxPtr block_max,
    device const ulong *block_max_snap,
    device GlobalAtomics &global_atomics,
    device uint *dirty_blocks,
    device atomic_uint *refresh_indirect,
    uint table_mask,
    uint slots_per_block,
    uint log_cap
) {
    apply_sub(old_pair, weight, pair_ids, pair_counts, block_max_snap, global_atomics,
              dirty_blocks, refresh_indirect, table_mask, slots_per_block);

    uint slot = apply_add(new_pair, weight, pair_ids, pair_counts, block_max, block_max_snap,
                          global_atomics, dirty_blocks, refresh_indirect, table_mask, slots_per_block);

    bool cache_was_full = (seen_count == SEEN_PAIRS_CAP);

    if (slot != INVALID_TOKEN && seen_insert(new_pair, seen, seen_count)) {
        list_record(slot, word_id, list_info, append_log, new_lists, global_atomics, log_cap);

        if (cache_was_full && stamp_state == 0u) {
            stamp_state = STAMP_NEEDS_DEDUP;
            atomic_store_explicit(&word_meta[meta_base + META_STAMP], STAMP_NEEDS_DEDUP, memory_order_relaxed);
        }
    }
}


/*
 * Merge step 3: rewrites every word in the winning pair's list left to right without
 * overlap, updating neighbor pair counts and logging newly formed pair memberships.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_apply_words(
    uint list_index [[thread_position_in_grid]],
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
    device const IterState &state [[buffer(11)]],
    device atomic_uint *indirect [[buffer(13)]],
    constant StepParams &params [[buffer(14)]],
    device uint *dirty_blocks [[buffer(15)]]
) {
    if (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE) {
        return;
    }

    if (list_index >= state.apply_count) {
        return;
    }

    const uint table_mask = params.table_mask;
    const uint slots_per_block = params.slots_per_block;
    const uint log_cap = params.log_cap;

    const uint word_id = list_arena[state.apply_base + list_index];
    const uint meta_base = word_id * WORD_META_STRIDE;

    uint length = atomic_load_explicit(&word_meta[meta_base + META_LENGTH], memory_order_relaxed);

    if (length < 2u) {
        return;
    }

    /* Words with `stamp == 0` never overflowed `SEEN_PAIRS_CAP` and appear at most once per list. */
    uint stamp_state = atomic_load_explicit(&word_meta[meta_base + META_STAMP], memory_order_relaxed);

    if (stamp_state != 0u) {
        uint merge_stamp = state.new_symbol;

        if (stamp_state == merge_stamp) {
            return;
        }

        uint prev_stamp = atomic_exchange_explicit(&word_meta[meta_base + META_STAMP], merge_stamp, memory_order_relaxed);

        if (prev_stamp == merge_stamp) {
            return;
        }
    }

    uint offset = atomic_load_explicit(&word_meta[meta_base + META_OFFSET], memory_order_relaxed);
    uint left_sym = state.symbol_a;
    uint right_sym = state.symbol_b;

    /* Fast-reject stale words before loading `weight` or entering the rewrite loop. */
    uint first_hit = length;

    for (uint pos = 0u; pos + 1u < length; pos++) {
        bool matches_pair = uint(word_syms[offset + pos]) == left_sym
            && uint(word_syms[offset + pos + 1u]) == right_sym;

        if (matches_pair) {
            first_hit = pos;
            break;
        }
    }

    if (first_hit == length) {
        return;
    }

    uint weight = atomic_load_explicit(&word_meta[meta_base + META_WEIGHT], memory_order_relaxed);
    uint new_sym = state.new_symbol;
    uint winner_slot = state.winner_slot;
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

    uint group_sub = simd_sum(winner_sub);
    uint group_merged = simd_sum(merged_count);

    if (simd_is_first()) {
        if (group_sub != 0u) {
            atomic_fetch_sub_explicit(&pair_counts[winner_slot], group_sub, memory_order_relaxed);
            queue_dirty_block(winner_slot / slots_per_block, global_atomics, dirty_blocks, refresh_indirect);
        }

        if (group_merged != 0u) {
            atomic_fetch_sub_explicit(&global_atomics.symbol_total, group_merged, memory_order_relaxed);
        }
    }
}

