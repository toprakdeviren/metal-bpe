/* ============================================================
 * TABLES
 * ============================================================ */

inline uint pack_pair(uint left, uint right) {
    return (left << TOKEN_BITS) | (right & TOKEN_MASK);
}


inline uint unpack_first(uint pair) {
    return pair >> TOKEN_BITS;
}


inline uint unpack_second(uint pair) {
    return pair & TOKEN_MASK;
}


/* Higher count wins; ties break toward the smaller packed pair id. */
inline bool is_better(uint count_new, uint pair_new, uint count_old, uint pair_old) {
    return count_new > count_old || (count_new == count_old && pair_new < pair_old);
}


/*
 * 64-bit order-preserving encoding of `(count, pair)` so unsigned `>` matches `is_better`.
 * Empty blocks store 0ULL; any pair with count >= 1 strictly exceeds 0ULL.
 */
inline ulong pack_block_max(uint count, uint pair) {
    if (count == 0u) {
        return 0ULL;
    }

    return (ulong(count) << 32u) | ulong(ALL_BITS_SET - pair);
}


inline uint unpack_block_count(ulong packed) {
    return uint(packed >> 32u);
}


inline uint unpack_block_pair(ulong packed) {
    if (packed == 0ULL) {
        return 0u;
    }

    return ALL_BITS_SET - uint(packed & ulong(ALL_BITS_SET));
}


/* Triangular probe step: visits every slot of a power-of-two table. */
inline uint probe_slot(uint base_hash, uint probe, uint table_mask) {
    return (base_hash + (probe * (probe + 1u)) / 2u) & table_mask;
}


inline void set_indirect_grid_1d(device uint *indirect_args, uint groups) {
    indirect_args[0] = groups;
    indirect_args[1] = 1u;
    indirect_args[2] = 1u;
}


/* Inserts `pair_id` when missing and adds `weight` to its count; sets `old_count_out`. */
inline uint table_insert_or_add(
    uint pair_id,
    uint weight,
    device atomic_uint *pair_ids,
    device atomic_uint *pair_counts,
    device GlobalAtomics &global_atomics,
    uint table_mask,
    thread uint &old_count_out
) {
    uint base_hash = hash_avalanche32(pair_id) & table_mask;

    for (uint probe = 0u; probe < MAX_PROBE; probe++) {
        uint slot = probe_slot(base_hash, probe, table_mask);
        uint expected = INVALID_TOKEN;

        while (true) {
            bool inserted = atomic_compare_exchange_weak_explicit(
                &pair_ids[slot], &expected, pair_id,
                memory_order_relaxed, memory_order_relaxed
            );

            if (inserted || expected == pair_id) {
                if (inserted) {
                    atomic_fetch_add_explicit(&global_atomics.table_used, 1u, memory_order_relaxed);
                }

                old_count_out = atomic_fetch_add_explicit(&pair_counts[slot], weight, memory_order_relaxed);
                return slot;
            }

            if (expected != INVALID_TOKEN) {
                break;
            }
        }
    }

    atomic_store_explicit(&global_atomics.error_flag, ERR_PAIR_TABLE_FULL, memory_order_relaxed);
    old_count_out = 0u;
    return INVALID_TOKEN;
}


inline uint table_add(
    uint pair_id,
    uint weight,
    device atomic_uint *pair_ids,
    device atomic_uint *pair_counts,
    device GlobalAtomics &global_atomics,
    uint table_mask
) {
    uint unused_old = 0u;
    return table_insert_or_add(pair_id, weight, pair_ids, pair_counts, global_atomics, table_mask, unused_old);
}


inline uint table_find(uint pair_id, device const atomic_uint *pair_ids, uint table_mask) {
    uint base_hash = hash_avalanche32(pair_id) & table_mask;

    for (uint probe = 0u; probe < MAX_PROBE; probe++) {
        uint slot = probe_slot(base_hash, probe, table_mask);
        uint current = atomic_load_explicit(&pair_ids[slot], memory_order_relaxed);

        if (current == pair_id) {
            return slot;
        }

        if (current == INVALID_TOKEN) {
            break;
        }
    }

    return INVALID_TOKEN;
}


inline uint table_find_plain(uint pair_id, device const uint *pair_ids, uint table_mask) {
    uint base_hash = hash_avalanche32(pair_id) & table_mask;

    for (uint probe = 0u; probe < MAX_PROBE; probe++) {
        uint slot = probe_slot(base_hash, probe, table_mask);
        uint current = pair_ids[slot];

        if (current == pair_id) {
            return slot;
        }

        if (current == INVALID_TOKEN) {
            break;
        }
    }

    return INVALID_TOKEN;
}


/* Appends `block` to `dirty_blocks` the first time its dirty bit transitions from 0 to 1. */
inline void queue_dirty_block(
    uint block,
    device GlobalAtomics &global_atomics,
    device uint *dirty_blocks,
    device atomic_uint *refresh_indirect
) {
    uint mask = 1u << (block & BIT_INDEX_MASK);
    uint old_bits = atomic_fetch_or_explicit(&global_atomics.dirty[block >> BIT_WORD_SHIFT], mask, memory_order_relaxed);

    if ((old_bits & mask) == 0u) {
        uint prev_groups = atomic_fetch_add_explicit(refresh_indirect, 1u, memory_order_relaxed);
        dirty_blocks[prev_groups - 1u] = block; /* group 0 is reserved for new-list allocation */
    }
}


/*
 * Adds `weight` to `pair_id` and updates `block_max` in place via 64-bit `atomic_max`
 * on Apple8+ GPUs, or queues the block for a 32-bit dirty-block rescan on Apple7 (M1).
 */
inline uint apply_add(
    uint pair_id,
    uint weight,
    device atomic_uint *pair_ids,
    device atomic_uint *pair_counts,
    BPEBlockMaxPtr block_max,
    device const ulong *block_max_snap,
    device GlobalAtomics &global_atomics,
    device uint *dirty_blocks,
    device atomic_uint *refresh_indirect,
    uint table_mask,
    uint slots_per_block
) {
    /* `pack_pair(65535, 65535) == INVALID_TOKEN`, reachable only on the final merge of 64K. */
    if (pair_id == INVALID_TOKEN) {
        return INVALID_TOKEN;
    }

    uint old_count = 0u;
    uint slot = table_insert_or_add(pair_id, weight, pair_ids, pair_counts, global_atomics, table_mask, old_count);

    if (slot != INVALID_TOKEN) {
        uint block = slot >> ctz(slots_per_block);
        ulong packed = pack_block_max(old_count + weight, pair_id);

        if (packed > block_max_snap[block]) {
#if BPE_HAVE_ATOMIC_ULONG
            (void)dirty_blocks;
            (void)refresh_indirect;
            atomic_max_explicit(&block_max[block], packed, memory_order_relaxed);
#else
            (void)block_max;
            queue_dirty_block(block, global_atomics, dirty_blocks, refresh_indirect);
#endif
        }
    }

    return slot;
}


/* Subtracts `weight` from `pair_id`; queues its block for refresh only if it held the block max. */
inline void apply_sub(
    uint pair_id,
    uint weight,
    device atomic_uint *pair_ids,
    device atomic_uint *pair_counts,
    device const ulong *block_max_snap,
    device GlobalAtomics &global_atomics,
    device uint *dirty_blocks,
    device atomic_uint *refresh_indirect,
    uint table_mask,
    uint slots_per_block
) {
    uint slot = table_find(pair_id, pair_ids, table_mask);

    if (slot == INVALID_TOKEN) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_MISSING_PAIR_ON_SUB, memory_order_relaxed);
        return;
    }

    atomic_fetch_sub_explicit(&pair_counts[slot], weight, memory_order_relaxed);

    uint block = slot / slots_per_block;
    ulong snapshot = block_max_snap[block];

    if (snapshot != 0ULL && pair_id == unpack_block_pair(snapshot)) {
        queue_dirty_block(block, global_atomics, dirty_blocks, refresh_indirect);
    }
}


inline void simd_reduce_better(thread uint &count, thread uint &pair) {
    for (ushort offset = SIMD_WIDTH / 2u; offset > 0u; offset >>= 1u) {
        uint other_count = simd_shuffle_down(count, offset);
        uint other_pair = simd_shuffle_down(pair, offset);

        if (is_better(other_count, other_pair, count, pair)) {
            count = other_count;
            pair = other_pair;
        }
    }
}


/* Reduces `(count, pair)` across all 256 threads of a threadgroup; leaves the winner on lane 0. */
inline void threadgroup_reduce_better_256(
    thread uint &count,
    thread uint &pair,
    uint simd_id,
    uint lane_id,
    threadgroup uint *shared_counts,
    threadgroup uint *shared_pairs
) {
    simd_reduce_better(count, pair);

    if (lane_id == 0u) {
        shared_counts[simd_id] = count;
        shared_pairs[simd_id] = pair;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        count = (lane_id < SIMD_GROUPS_PER_TG) ? shared_counts[lane_id] : 0u;
        pair = (lane_id < SIMD_GROUPS_PER_TG) ? shared_pairs[lane_id] : 0u;
        simd_reduce_better(count, pair);
    }
}
