/* ============================================================
 * MERGE ZERO
 * ============================================================ */

/*
 * Direct Merge-0 initialization (`bpe_m0_clear`, `bpe_m0_count`, `bpe_m0_seed`, `bpe_m0_fill`):
 * exploits the byte-alphabet invariant at merge 0 (symbols in `0..255` -> at most 65,536
 * distinct pairs) to accumulate directly in a 65,536-entry scratch array before seeding
 * `pair_ids`, `pair_counts`, `list_info`, and `block_max` in one pass without per-occurrence
 * open-addressing probes or full-table `bpe_refresh_max` scans.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_m0_clear(
    uint slot [[thread_position_in_grid]],
    device uint *pair_counts [[buffer(0)]],
    device uint *pair_ids [[buffer(1)]],
    constant ClearParams &params [[buffer(2)]],
    device uint *list_info [[buffer(3)]],
    device GlobalAtomics &global_atomics [[buffer(4)]],
    device uint *indirect [[buffer(5)]],
    device IterState &state [[buffer(6)]],
    device uint *scratch [[buffer(7)]],
    device ulong *block_max [[buffer(8)]],
    device ulong *block_max_snap [[buffer(9)]]
) {
    if (slot < DIRTY_WORDS) {
        atomic_store_explicit(&global_atomics.dirty[slot], 0u, memory_order_relaxed);
    }

    if (slot == 0u) {
        atomic_store_explicit(&global_atomics.list_top, 0u, memory_order_relaxed);
        atomic_store_explicit(&global_atomics.log_top, 0u, memory_order_relaxed);
        atomic_store_explicit(&global_atomics.new_lists, 0u, memory_order_relaxed);
        atomic_store_explicit(&global_atomics.table_used, 0u, memory_order_relaxed);
        state.log_count = 0u;
        set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 1u);
    }

    if (slot < M0_SLOTS_OFFSET) {
        scratch[slot] = 0u;
    }

    if (params.already_zeroed == 0u && slot < BLOCK_COUNT) {
        block_max[slot] = 0ULL;
        block_max_snap[slot] = 0ULL;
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


[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_m0_count(
    uint word_id [[thread_position_in_grid]],
    device const ushort *word_syms [[buffer(0)]],
    device atomic_uint *word_meta [[buffer(1)]],
    device atomic_uint *scratch [[buffer(2)]],
    constant uint &word_total [[buffer(3)]]
) {
    if (word_id >= word_total) {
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
        uint left_b = uint(word_syms[offset + pos]) & BYTE_MASK;
        uint right_b = uint(word_syms[offset + pos + 1u]) & BYTE_MASK;
        uint bp = (left_b << 8u) | right_b;

        atomic_fetch_add_explicit(&scratch[bp], weight, memory_order_relaxed);

        bool cache_was_full = (seen_count == SEEN_PAIRS_CAP);

        if (seen_insert(bp, seen, seen_count)) {
            atomic_fetch_add_explicit(&scratch[M0_LENS_OFFSET + bp], 1u, memory_order_relaxed);

            if (cache_was_full) {
                atomic_store_explicit(&word_meta[meta_base + META_STAMP], STAMP_NEEDS_DEDUP, memory_order_relaxed);
            }
        }
    }
}


[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_m0_seed(
    uint bp [[thread_position_in_grid]],
    device uint *scratch [[buffer(0)]],
    device uint *pair_counts [[buffer(1)]],
    device atomic_uint *pair_ids [[buffer(2)]],
    device atomic_uint *list_info [[buffer(3)]],
    BPEBlockMaxPtr block_max [[buffer(4)]],
    device GlobalAtomics &global_atomics [[buffer(5)]],
    device uint *dirty_blocks [[buffer(6)]],
    device atomic_uint *indirect [[buffer(7)]],
    constant StepParams &params [[buffer(8)]]
) {
    if (bp >= M0_BYTE_PAIRS) {
        return;
    }

    uint total_count = scratch[bp];

    if (total_count == 0u) {
        scratch[M0_SLOTS_OFFSET + bp] = INVALID_TOKEN;
        return;
    }

    uint len = scratch[M0_LENS_OFFSET + bp];
    uint group_len = simd_sum(len);
    uint lane_offset = simd_prefix_exclusive_sum(len);
    uint group_base = 0u;

    if (simd_is_first()) {
        group_base = list_allocate(group_len, global_atomics, params.list_cap);
    }

    uint arena_base = simd_broadcast_first(group_base);

    if (arena_base == INVALID_TOKEN) {
        scratch[M0_SLOTS_OFFSET + bp] = INVALID_TOKEN;
        return;
    }

    uint pair_id = pack_pair(bp >> 8u, bp & BYTE_MASK);
    uint base_hash = hash_avalanche32(pair_id) & params.table_mask;
    uint slot = INVALID_TOKEN;

    for (uint probe = 0u; probe < MAX_PROBE; probe++) {
        uint cand = probe_slot(base_hash, probe, params.table_mask);
        uint expected = INVALID_TOKEN;

        while (true) {
            bool claimed = atomic_compare_exchange_weak_explicit(
                &pair_ids[cand], &expected, pair_id,
                memory_order_relaxed, memory_order_relaxed
            );

            if (claimed) {
                slot = cand;
                break;
            }

            if (expected != INVALID_TOKEN) {
                break;
            }
        }

        if (slot != INVALID_TOKEN) {
            break;
        }
    }

    if (slot == INVALID_TOKEN) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_PAIR_TABLE_FULL, memory_order_relaxed);
        scratch[M0_SLOTS_OFFSET + bp] = INVALID_TOKEN;
        return;
    }

    uint group_claimed = simd_sum(1u);

    if (simd_is_first()) {
        atomic_fetch_add_explicit(&global_atomics.table_used, group_claimed, memory_order_relaxed);
    }

    pair_counts[slot] = total_count;
    atomic_store_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_LEN], len, memory_order_relaxed);
    atomic_store_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], arena_base + lane_offset, memory_order_relaxed);
    scratch[M0_SLOTS_OFFSET + bp] = slot;

    uint block = slot / params.slots_per_block;
#if BPE_HAVE_ATOMIC_ULONG
    (void)dirty_blocks;
    (void)indirect;
    atomic_max_explicit(&block_max[block], pack_block_max(total_count, pair_id), memory_order_relaxed);
#else
    (void)block_max;
    queue_dirty_block(block, global_atomics, dirty_blocks, &indirect[INDIRECT_REFRESH_BASE]);
#endif
}


[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_m0_fill(
    uint tid [[thread_position_in_grid]],
    device const ushort *word_syms [[buffer(0)]],
    device const uint *word_meta [[buffer(1)]],
    device const uint *scratch [[buffer(2)]],
    device atomic_uint *list_info [[buffer(3)]],
    device uint *list_arena [[buffer(4)]],
    device const ulong *block_max [[buffer(5)]],
    device ulong *block_max_snap [[buffer(6)]],
    device GlobalAtomics &global_atomics [[buffer(7)]],
    constant uint &word_total [[buffer(8)]],
    constant StepParams &params [[buffer(9)]]
) {
    if (atomic_load_explicit(&global_atomics.error_flag, memory_order_relaxed) != ERR_NONE) {
        return;
    }

#if BPE_HAVE_ATOMIC_ULONG
    if (tid < BLOCK_COUNT) {
        block_max_snap[tid] = block_max[tid];
    }
#else
    (void)block_max;
    (void)block_max_snap;
#endif

    if (tid >= word_total) {
        return;
    }

    const uint meta_base = tid * WORD_META_STRIDE;
    uint offset = word_meta[meta_base + META_OFFSET];
    uint length = word_meta[meta_base + META_LENGTH];

    if (length < 2u) {
        return;
    }

    uint seen[SEEN_PAIRS_CAP];
    uint seen_count = 0u;

    for (uint pos = 0u; pos + 1u < length; pos++) {
        uint bp = ((uint(word_syms[offset + pos]) & BYTE_MASK) << 8u)
                | (uint(word_syms[offset + pos + 1u]) & BYTE_MASK);

        if (seen_insert(bp, seen, seen_count)) {
            uint slot = scratch[M0_SLOTS_OFFSET + bp];

            if (slot != INVALID_TOKEN) {
                uint arena_pos = atomic_fetch_add_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], 1u, memory_order_relaxed);

                if (arena_pos < params.list_cap) {
                    list_arena[arena_pos] = tid;
                }
            }
        }
    }
}

