/*
 * LongWord.metal
 *
 * Hybrid position-indexed L2 merge kernels for words with initial length `>= T`
 * (default `T = 512`), sharing the exact global `PairTable`, tie-breaking, and
 * certified `Exact Wavefront + Serial` pipeline with dense short words:
 *
 *   - Short words (`initial length < T`): dense `word_syms` + `word_id` (`bit 31 == 0`)
 *     entries in `list_arena` and `append_log`.
 *   - Long words (`initial length >= T`): compact stable-slot doubly-linked arena
 *     (`long_sym`, `long_prv`, `long_nxt`, `long_word`, `long_mark`) of size `N_long`
 *     only, with position-indexed `LONG_WORD_TAG | lpos` entries (`bit 31 == 1`) in the
 *     shared `list_arena`. When `N_long == 0`, zero bytes are allocated and the host
 *     dispatches the unmodified short-word kernels directly.
 *   - Wavefront enforces exact word-level conflict (`word_claim[word_id]`) across both
 *     short and long words, executes `O(1)` / `O(run)` position-indexed `inspect`, and
 *     runs data-race-free 3-phase parallel `apply` (`B1 -> B2 -> B3`, skipped via 0-TG
 *     indirect dispatch whenever a merge or wave accepts zero long-word positions).
 */


/* Initializes `long_sym/prv/nxt/word/mark[0..<n_long]` and tags `word_meta[wi].stamp = LONG_WORD_TAG | lbase`. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_long_init(
    uint lpos [[thread_position_in_grid]],
    device const ushort *word_syms [[buffer(0)]],
    device uint *word_meta [[buffer(1)]],
    device const uint *long_starts [[buffer(2)]],
    device const uint *long_wids [[buffer(3)]],
    constant uint &w_long [[buffer(4)]],
    constant uint &n_long [[buffer(5)]],
    device uint *indirect [[buffer(6)]],
    device ushort *long_sym [[buffer(19)]],
    device int *long_prv [[buffer(20)]],
    device int *long_nxt [[buffer(21)]],
    device uint *long_word [[buffer(22)]],
    device atomic_uint *long_mark [[buffer(23)]],
    device LongWordState &long_state [[buffer(25)]]
) {
    if (lpos == 0u) {
        atomic_store_explicit(&long_state.acc_0, 0u, memory_order_relaxed);
        long_state.acc_1 = 0u;
        set_indirect_grid_1d(&indirect[INDIRECT_LONG_B2_BASE], 0u);
        set_indirect_grid_1d(&indirect[INDIRECT_LONG_B3_BASE], 0u);
    }

    if (lpos >= n_long) {
        return;
    }

    uint lo = 0u;
    uint hi = w_long;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (lpos < long_starts[mid]) {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    uint wi = long_wids[lo];
    uint lbase = long_starts[lo];
    uint lend = long_starts[lo + 1u];
    uint local_k = lpos - lbase;
    uint meta_base = wi * WORD_META_STRIDE;
    uint woff = word_meta[meta_base + META_OFFSET];

    long_sym[lpos]  = word_syms[woff + local_k];
    long_prv[lpos]  = (lpos == lbase) ? -1 : int(lpos - 1u);
    long_nxt[lpos]  = (lpos + 1u == lend) ? -1 : int(lpos + 1u);
    long_word[lpos] = wi;
    atomic_store_explicit(&long_mark[lpos], 0u, memory_order_relaxed);

    if (lpos == lbase) {
        word_meta[meta_base + META_STAMP] = LONG_WORD_TAG | lbase;
    }
}


/* Direct Merge-0 Pass 1: counts byte pairs; short words per-word (`tid < word_total`), long words per-position (`tid >= word_total`). */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_long_m0_count(
    uint tid [[thread_position_in_grid]],
    device const ushort *word_syms [[buffer(0)]],
    device atomic_uint *word_meta [[buffer(1)]],
    device atomic_uint *scratch [[buffer(2)]],
    constant uint &word_total [[buffer(3)]],
    device const ushort *long_sym [[buffer(19)]],
    device const int *long_nxt [[buffer(21)]],
    device const uint *long_word [[buffer(22)]],
    constant uint &n_long [[buffer(24)]]
) {
    if (tid >= word_total) {
        uint lpos = tid - word_total;
        bool active = false;
        uint bp = 0u;
        uint wt = 0u;
        if (lpos < n_long) {
            int nxt = long_nxt[lpos];
            if (nxt >= 0) {
                uint left_b  = uint(long_sym[lpos]) & BYTE_MASK;
                uint right_b = uint(long_sym[uint(nxt)]) & BYTE_MASK;
                bp = (left_b << 8u) | right_b;
                uint wi = long_word[lpos];
                wt = atomic_load_explicit(&word_meta[wi * WORD_META_STRIDE + META_WEIGHT], memory_order_relaxed);
                active = true;
            }
        }
        uint first_bp = simd_broadcast_first(bp);
        uint aligned_bp = active ? bp : first_bp;
        if (simd_all(aligned_bp == first_bp)) {
            uint sum_wt = simd_sum(wt);
            uint sum_cnt = simd_sum(active ? 1u : 0u);
            if (simd_is_first() && sum_cnt != 0u) {
                atomic_fetch_add_explicit(&scratch[first_bp], sum_wt, memory_order_relaxed);
                atomic_fetch_add_explicit(&scratch[M0_LENS_OFFSET + first_bp], sum_cnt, memory_order_relaxed);
            }
        } else if (active) {
            atomic_fetch_add_explicit(&scratch[bp], wt, memory_order_relaxed);
            atomic_fetch_add_explicit(&scratch[M0_LENS_OFFSET + bp], 1u, memory_order_relaxed);
        }
        return;
    }

    const uint word_id = tid;
    const uint meta_base = word_id * WORD_META_STRIDE;
    uint offset = atomic_load_explicit(&word_meta[meta_base + META_OFFSET], memory_order_relaxed);
    uint length = atomic_load_explicit(&word_meta[meta_base + META_LENGTH], memory_order_relaxed);
    uint weight = atomic_load_explicit(&word_meta[meta_base + META_WEIGHT], memory_order_relaxed);
    uint stamp  = atomic_load_explicit(&word_meta[meta_base + META_STAMP], memory_order_relaxed);

    if (length < 2u || (stamp & LONG_WORD_TAG) != 0u) {
        return;
    }

    uint seen[SEEN_PAIRS_CAP];
    uint seen_count = 0u;

    for (uint pos = 0u; pos + 1u < length; pos++) {
        uint left_b  = uint(word_syms[offset + pos]) & BYTE_MASK;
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


/* Direct Merge-0 Pass 3: populates `list_arena` with `word_id` (short, `tid < word_total`) or `LONG_WORD_TAG | lpos` (long, `tid >= word_total`). */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void bpe_long_m0_fill(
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
    constant StepParams &params [[buffer(9)]],
    device const ushort *long_sym [[buffer(19)]],
    device const int *long_nxt [[buffer(21)]],
    constant uint &n_long [[buffer(24)]]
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
        uint lpos = tid - word_total;
        if (lpos >= n_long) {
            return;
        }
        int nxt = long_nxt[lpos];
        if (nxt < 0) {
            return;
        }
        uint bp = ((uint(long_sym[lpos]) & BYTE_MASK) << 8u)
                | (uint(long_sym[uint(nxt)]) & BYTE_MASK);
        uint slot = scratch[M0_SLOTS_OFFSET + bp];
        if (slot != INVALID_TOKEN) {
            uint arena_pos = atomic_fetch_add_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], 1u, memory_order_relaxed);
            if (arena_pos < params.list_cap) {
                list_arena[arena_pos] = LONG_WORD_TAG | lpos;
            }
        }
        return;
    }

    const uint meta_base = tid * WORD_META_STRIDE;
    uint offset = word_meta[meta_base + META_OFFSET];
    uint length = word_meta[meta_base + META_LENGTH];
    uint stamp  = word_meta[meta_base + META_STAMP];

    if (length < 2u || (stamp & LONG_WORD_TAG) != 0u) {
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


/* Periodic full-table rebuild supporting both dense short words and partially-merged doubly-linked long words. */
kernel void bpe_long_build_table(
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
    constant uint &fill_pass [[buffer(10)]],
    device const ushort *long_sym [[buffer(19)]],
    device const int *long_nxt [[buffer(21)]]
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
    uint stamp  = atomic_load_explicit(&word_meta[meta_base + META_STAMP], memory_order_relaxed);

    if ((stamp & LONG_WORD_TAG) != 0u) {
        if (length == 0u) {
            return;
        }

        int p = int(stamp & LONG_WORD_MASK);
        while (p >= 0) {
            int q = long_nxt[p];
            if (q < 0) {
                break;
            }

            uint pair_id = pack_pair(uint(long_sym[p]), uint(long_sym[q]));
            uint slot = (fill_pass == 0u)
                ? table_add(pair_id, weight, pair_ids, pair_counts, global_atomics, table_mask)
                : table_find(pair_id, pair_ids, table_mask);

            if (slot != INVALID_TOKEN) {
                if (fill_pass == 0u) {
                    atomic_fetch_add_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_LEN], 1u, memory_order_relaxed);
                } else {
                    uint arena_pos = atomic_fetch_add_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_END], 1u, memory_order_relaxed);
                    if (arena_pos < list_cap) {
                        list_arena[arena_pos] = LONG_WORD_TAG | uint(p);
                    }
                }
            }

            p = q;
        }
        return;
    }

    if (length < 2u) {
        return;
    }

    if (fill_pass == 0u && stamp != 0u) {
        atomic_store_explicit(&word_meta[meta_base + META_STAMP], 0u, memory_order_relaxed);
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
