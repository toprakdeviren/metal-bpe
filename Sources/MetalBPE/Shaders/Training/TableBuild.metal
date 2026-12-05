/* ============================================================
 * TRAINING
 * ============================================================ */

/* Initializes the pair table, arena counters, and dirty-block queue for a full table build. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_clear_table(
    uint slot [[thread_position_in_grid]],
    device uint *pair_counts [[buffer(0)]],
    device uint *pair_ids [[buffer(1)]],
    constant ClearParams &params [[buffer(2)]],
    device uint *list_info [[buffer(3)]],
    device GlobalAtomics &global_atomics [[buffer(4)]],
    device uint *dirty_blocks [[buffer(5)]],
    device uint *indirect [[buffer(6)]],
    device IterState &state [[buffer(7)]]
) {
    if (slot < DIRTY_WORDS) {
        atomic_store_explicit(&global_atomics.dirty[slot], ALL_BITS_SET, memory_order_relaxed);
    }

    if (slot < BLOCK_COUNT) {
        dirty_blocks[slot] = slot;
    }

    if (slot == 0u) {
        atomic_store_explicit(&global_atomics.list_top, 0u, memory_order_relaxed);
        atomic_store_explicit(&global_atomics.log_top, 0u, memory_order_relaxed);
        atomic_store_explicit(&global_atomics.new_lists, 0u, memory_order_relaxed);
        atomic_store_explicit(&global_atomics.table_used, 0u, memory_order_relaxed);
        state.log_count = 0u;
        set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 1u + BLOCK_COUNT);
    }

    if (slot >= params.table_size) {
        return;
    }

    pair_ids[slot] = INVALID_TOKEN;

    if (params.already_zeroed == 0u) {
        pair_counts[slot] = 0u;
        list_info[slot * LIST_INFO_STRIDE + LIST_END] = 0u;
        list_info[slot * LIST_INFO_STRIDE + LIST_LEN] = 0u;
    }
}


/*
 * Pass 0 counts every adjacent pair across all unique words and sizes each pair's word list;
 * Pass 1 (after `bpe_build_alloc`) writes the word ids into their allocated ranges.
 */
kernel void bpe_build_table(
    uint word_id [[thread_position_in_grid]],
    device const ushort *word_syms [[buffer(0)]],
    device atomic_uint *word_meta [[buffer(1)]],
    device atomic_uint *pair_counts [[buffer(2)]],
    device atomic_uint *pair_ids [[buffer(3)]],
    device atomic_uint *list_info [[buffer(4)]],
    device uint *list_arena [[buffer(5)]],
    device GlobalAtomics &global_atomics [[buffer(6)]],
    constant uint &word_total [[buffer(7)]],
    constant uint &table_mask [[buffer(8)]],
    constant uint &list_cap [[buffer(9)]],
    constant uint &fill_pass [[buffer(10)]]
) {
    if (word_id >= word_total) {
        return;
    }

    bool has_error = atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE;

    if (fill_pass != 0u && has_error) {
        return;
    }

    const uint meta_base = word_id * WORD_META_STRIDE;
    uint offset = atomic_load_explicit(&word_meta[meta_base + META_OFFSET], memory_order_relaxed);
    uint length = atomic_load_explicit(&word_meta[meta_base + META_LENGTH], memory_order_relaxed);
    uint weight = atomic_load_explicit(&word_meta[meta_base + META_WEIGHT], memory_order_relaxed);

    if (length < 2u) {
        return;
    }

    uint seen[SEEN_PAIRS_CAP];
    uint seen_count = 0u;

    for (uint pos = 0u; pos + 1u < length; pos++) {
        uint pair_id = pack_pair(uint(word_syms[offset + pos]), uint(word_syms[offset + pos + 1u]));
        uint slot = (fill_pass == 0u)
            ? table_add(pair_id, weight, pair_ids, pair_counts, global_atomics, table_mask)
            : table_find(pair_id, pair_ids, table_mask);

        bool cache_was_full = (seen_count == SEEN_PAIRS_CAP);

        if (seen_insert(pair_id, seen, seen_count)) {
            if (slot != INVALID_TOKEN) {
                if (fill_pass == 0u) {
                    atomic_fetch_add_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_LEN], 1u, memory_order_relaxed);
                } else {
                    uint arena_pos = atomic_fetch_add_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], 1u, memory_order_relaxed);

                    if (arena_pos < list_cap) {
                        list_arena[arena_pos] = word_id;
                    }
                }
            }

            if (cache_was_full && fill_pass == 0u) {
                atomic_store_explicit(&word_meta[meta_base + META_STAMP], STAMP_NEEDS_DEDUP, memory_order_relaxed);
            }
        }
    }
}


/* Assigns each counted pair list its contiguous range in `list_arena`, aggregated per SIMD group. */
kernel void bpe_build_alloc(
    uint slot [[thread_position_in_grid]],
    device atomic_uint *list_info [[buffer(0)]],
    device GlobalAtomics &global_atomics [[buffer(1)]],
    constant ClearParams &params [[buffer(2)]],
    constant uint &list_cap [[buffer(3)]]
) {
    if (slot >= params.table_size) {
        return;
    }

    uint length = atomic_load_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_LEN], memory_order_relaxed);

    if (length == 0u) {
        return;
    }

    uint group_length = simd_sum(length);
    uint lane_offset = simd_prefix_exclusive_sum(length);
    uint group_base = 0u;

    if (simd_is_first()) {
        group_base = list_allocate(group_length, global_atomics, list_cap);
    }

    uint base = simd_broadcast_first(group_base);

    if (base != INVALID_TOKEN) {
        atomic_store_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], base + lane_offset, memory_order_relaxed);
    }
}
