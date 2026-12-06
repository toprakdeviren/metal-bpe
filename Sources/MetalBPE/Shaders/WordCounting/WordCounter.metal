/*
 * WordCounter.metal
 *
 * Pre-tokenizing and distinct-word counting on the GPU (`GPU/WordCounting/WordCounter.swift`),
 * compiled into the single MetalBPE shader library via `Engine.shaderManifest`.
 *
 *   TYPES     parameters, atomic counters, 8-byte uint2 sequential read window
 *   INSERT    wc_same_word, wc_add, wc_insert (open-addressing table by first offset)
 *   ORDERING  wc_mark, wc_block_sums, wc_emit (deterministic first-occurrence rank)
 *   PACKING   wc_len_block_sums, wc_pack_words (flat ushort symbols and uint4 metadata)
 */

constant uint WC_EMPTY_KEY        = 0u;
constant uint WC_ERR_TABLE_FULL   = 1u;
constant uint WC_ERR_EMIT_MISSING = 2u;
constant uint BITS_PER_BYTE       = 8u;


/* ============================================================
 * TYPES
 * ============================================================ */

struct WordCounterParams {
    uint input_length;
    uint span;
    uint table_mask;
    uint max_probe;
    uint range_start;
    uint range_end;
    uint boundary[8];
};


struct WordCounterStats {
    atomic_uint error_flag;
    atomic_uint total_words;
};


/* Sequential byte reads through an aligned 8-byte (`uint2`) register window. */
struct ByteWindow {
    device const uint2 *pairs;
    uint2 cached_pair;
    uint cached_index;

    ByteWindow(device const uchar *bytes)
        : pairs(reinterpret_cast<device const uint2 *>(bytes)),
          cached_pair(uint2(0u)),
          cached_index(ALL_BITS_SET) {}

    uint operator[](uint byte_offset) {
        uint pair_index = byte_offset >> BYTE_WINDOW_SHIFT;

        if (pair_index != cached_index) {
            cached_index = pair_index;
            cached_pair = pairs[pair_index];
        }

        bool in_upper_word = (byte_offset & BYTE_WINDOW_HALF) != 0u;
        uint word = select(cached_pair.x, cached_pair.y, in_upper_word);
        uint bit_shift = (byte_offset & BYTE_IN_WORD_MASK) * BITS_PER_BYTE;
        return (word >> bit_shift) & BYTE_MASK;
    }
};


/* ============================================================
 * INSERT
 * ============================================================ */

/*
 * True when the word starting at `other_pos` equals `bytes[pos ..< pos + length)`.
 * Bounded by `params.range_end` (always a word boundary or EOF) so concurrent
 * streaming reads never expose bytes beyond the active slice.
 */
inline bool wc_same_word(
    device const uchar *bytes,
    constant uchar *classes,
    constant WordCounterParams &params,
    uint other_pos,
    uint pos,
    uint length,
    uint first_byte,
    uint last_byte,
    uint last_class
) {
    const uint valid_end = params.range_end;
    bool out_of_range = length > valid_end || other_pos > valid_end - length;

    if (out_of_range) {
        return false;
    }

    bool endpoints_differ = bytes[other_pos] != first_byte
        || bytes[other_pos + length - 1u] != last_byte;

    if (endpoints_differ) {
        return false;
    }

    for (uint index = 1u; index + 1u < length; index++) {
        if (bytes[other_pos + index] != bytes[pos + index]) {
            return false;
        }
    }

    uint other_end = other_pos + length;
    return other_end == valid_end || is_class_boundary(params.boundary, last_class, classes[bytes[other_end]]);
}


/* Inserts or increments the word at `pos`, keeping the slot's key at `(first_offset + 1)`. */
inline void wc_add(
    device const uchar *bytes,
    constant uchar *classes,
    constant WordCounterParams &params,
    device atomic_uint *keys,
    device atomic_uint *counts,
    device WordCounterStats *stats,
    uint pos,
    uint length,
    uint hash,
    uint first_byte,
    uint last_byte,
    uint last_class
) {
    uint slot = hash_avalanche32(hash) & params.table_mask;
    uint candidate_key = pos + 1u;

    for (uint probe = 0u; probe < params.max_probe; probe++) {
        uint key = atomic_load_explicit(&keys[slot], memory_order_relaxed);

        if (key == WC_EMPTY_KEY) {
            uint expected = WC_EMPTY_KEY;
            bool claimed = atomic_compare_exchange_weak_explicit(
                &keys[slot], &expected, candidate_key,
                memory_order_relaxed, memory_order_relaxed
            );

            if (claimed) {
                atomic_fetch_add_explicit(&counts[slot], 1u, memory_order_relaxed);
                return;
            }

            if (expected == WC_EMPTY_KEY) {
                continue;
            }

            key = expected;
        }

        if (wc_same_word(bytes, classes, params, key - 1u, pos, length, first_byte, last_byte, last_class)) {
            if (key > candidate_key) {
                atomic_fetch_min_explicit(&keys[slot], candidate_key, memory_order_relaxed);
            }

            atomic_fetch_add_explicit(&counts[slot], 1u, memory_order_relaxed);
            return;
        }

        slot = (slot + 1u) & params.table_mask;
    }

    atomic_store_explicit(&stats->error_flag, WC_ERR_TABLE_FULL, memory_order_relaxed);
}


/* Each thread owns every word that starts in `[slice_start, slice_end)` within `[range_start, range_end)`. */
kernel void wc_insert(
    uint thread_id [[thread_position_in_grid]],
    device const uchar *bytes [[buffer(0)]],
    constant uchar *classes [[buffer(1)]],
    constant WordCounterParams &params [[buffer(2)]],
    device atomic_uint *keys [[buffer(3)]],
    device atomic_uint *counts [[buffer(4)]],
    device WordCounterStats *stats [[buffer(5)]]
) {
    const uint valid_end = params.range_end;
    uint word_count = 0u;
    uint slice_start = params.range_start + thread_id * params.span;

    if (slice_start < valid_end) {
        uint slice_end = min(slice_start + params.span, valid_end);
        ByteWindow window(bytes);
        uint pos = slice_start;

        if (pos > 0u) {
            uint prev_class = classes[window[pos - 1u]];

            while (pos < slice_end) {
                uint cur_class = classes[window[pos]];

                if (is_class_boundary(params.boundary, prev_class, cur_class)) {
                    break;
                }

                prev_class = cur_class;
                pos++;
            }
        }

        /* Scan one word per outer step so SIMD lanes reconverge before probing the table. */
        while (pos < slice_end) {
            uint word_start = pos;
            uint first_byte = window[pos];
            uint last_byte = first_byte;
            uint prev_class = classes[first_byte];
            uint hash = (FNV_BASIS ^ first_byte) * FNV_PRIME;

            for (pos++; pos < valid_end; pos++) {
                uint cur_byte = window[pos];
                uint cur_class = classes[cur_byte];

                if (is_class_boundary(params.boundary, prev_class, cur_class)) {
                    break;
                }

                last_byte = cur_byte;
                hash = (hash ^ cur_byte) * FNV_PRIME;
                prev_class = cur_class;
            }

            wc_add(bytes, classes, params, keys, counts, stats,
                   word_start, pos - word_start, hash, first_byte, last_byte, prev_class);
            word_count++;
        }
    }

    uint group_words = simd_sum(word_count);

    if (simd_is_first() && group_words > 0u) {
        atomic_fetch_add_explicit(&stats->total_words, group_words, memory_order_relaxed);
    }
}


/* ============================================================
 * ORDERING
 * ============================================================ */

/* Marks each distinct word's first-occurrence byte offset in `bitmap`. */
kernel void wc_mark(
    uint slot [[thread_position_in_grid]],
    device const uint *keys [[buffer(0)]],
    device atomic_uint *bitmap [[buffer(1)]],
    constant WordCounterParams &params [[buffer(2)]]
) {
    if (slot > params.table_mask) {
        return;
    }

    uint key = keys[slot];

    if (key == WC_EMPTY_KEY) {
        return;
    }

    uint offset = key - 1u;
    atomic_fetch_or_explicit(&bitmap[offset >> BIT_WORD_SHIFT], 1u << (offset & BIT_INDEX_MASK), memory_order_relaxed);
}


/* Popcount of each 1024-word bitmap block. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void wc_block_sums(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    device const uint4 *bitmap [[buffer(0)]],
    device uint *block_sums [[buffer(1)]]
) {
    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];

    uint4 quad = bitmap[group_id * WORKGROUP_SIZE + local_id];
    uint my_bits = popcount(quad.x) + popcount(quad.y) + popcount(quad.z) + popcount(quad.w);
    uint total = threadgroup_sum_256(my_bits, local_id, simd_id, shared_sums);

    if (local_id == 0u) {
        block_sums[group_id] = total;
    }
}


/* Byte length and FNV-1a hash of the word starting at `pos`. */
inline uint wc_word_at(
    device const uchar *bytes,
    constant uchar *classes,
    constant WordCounterParams &params,
    uint pos,
    thread uint &hash_out
) {
    const uint input_len = params.input_length;
    uint cur_byte = bytes[pos];
    uint prev_class = classes[cur_byte];
    hash_out = (FNV_BASIS ^ cur_byte) * FNV_PRIME;

    uint cursor = pos + 1u;

    for (; cursor < input_len; cursor++) {
        cur_byte = bytes[cursor];
        uint cur_class = classes[cur_byte];

        if (is_class_boundary(params.boundary, prev_class, cur_class)) {
            break;
        }

        hash_out = (hash_out ^ cur_byte) * FNV_PRIME;
        prev_class = cur_class;
    }

    return cursor - pos;
}


/* Ranks every set bit in `bitmap` and emits offset, length and count in first-occurrence order. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void wc_emit(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uchar *bytes [[buffer(0)]],
    constant uchar *classes [[buffer(1)]],
    constant WordCounterParams &params [[buffer(2)]],
    device const uint *keys [[buffer(3)]],
    device const uint *counts [[buffer(4)]],
    device const uint4 *bitmap [[buffer(5)]],
    device const uint *block_prefix [[buffer(6)]],
    device uint *out_offsets [[buffer(7)]],
    device uint *out_lengths [[buffer(8)]],
    device uint *out_counts [[buffer(9)]],
    device WordCounterStats *stats [[buffer(10)]]
) {
    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];

    uint4 quad = bitmap[group_id * WORKGROUP_SIZE + local_id];
    uint my_words = popcount(quad.x) + popcount(quad.y) + popcount(quad.z) + popcount(quad.w);
    uint unused_total = 0u;
    uint local_offset = threadgroup_exclusive_scan_256(my_words, simd_id, lane_id, shared_sums, unused_total);

    if (my_words == 0u) {
        return;
    }

    uint rank = block_prefix[group_id] + local_offset;
    uint base_bit = (group_id * BLOCK_ITEMS + local_id * ITEMS_PER_THREAD) * BITS_PER_WORD;

    for (uint item = 0u; item < ITEMS_PER_THREAD; item++) {
        uint bits = quad[item];

        while (bits != 0u) {
            uint bit = ctz(bits);
            bits &= bits - 1u;

            uint offset = base_bit + item * BITS_PER_WORD + bit;
            uint hash = 0u;
            uint length = wc_word_at(bytes, classes, params, offset, hash);
            uint slot = hash_avalanche32(hash) & params.table_mask;
            uint target_key = offset + 1u;
            uint probe = 0u;

            while (keys[slot] != target_key && probe < params.max_probe) {
                slot = (slot + 1u) & params.table_mask;
                probe++;
            }

            if (probe == params.max_probe) {
                atomic_store_explicit(&stats->error_flag, WC_ERR_EMIT_MISSING, memory_order_relaxed);
                return;
            }

            out_offsets[rank] = offset;
            out_lengths[rank] = length;
            out_counts[rank] = counts[slot];
            rank++;
        }
    }
}


/* ============================================================
 * PACKING
 * ============================================================ */

/* Total symbol length, long-word count, and long-word symbol length of each 1024-word block. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void wc_len_block_sums(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    device const uint4 *lengths [[buffer(0)]],
    device uint *block_sums [[buffer(1)]],
    device uint *long_cnt_block_sums [[buffer(2)]],
    device uint *long_sym_block_sums [[buffer(3)]],
    constant uint &long_threshold [[buffer(4)]]
) {
    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];

    uint4 quad = lengths[group_id * WORKGROUP_SIZE + local_id];
    uint total = threadgroup_sum_256(quad.x + quad.y + quad.z + quad.w, local_id, simd_id, shared_sums);

    if (local_id == 0u) {
        block_sums[group_id] = total;
    }

    uint lcnt = uint(quad.x >= long_threshold)
              + uint(quad.y >= long_threshold)
              + uint(quad.z >= long_threshold)
              + uint(quad.w >= long_threshold);
    uint lsym = (quad.x >= long_threshold ? quad.x : 0u)
              + (quad.y >= long_threshold ? quad.y : 0u)
              + (quad.z >= long_threshold ? quad.z : 0u)
              + (quad.w >= long_threshold ? quad.w : 0u);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total_lcnt = threadgroup_sum_256(lcnt, local_id, simd_id, shared_sums);
    if (local_id == 0u) {
        long_cnt_block_sums[group_id] = total_lcnt;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total_lsym = threadgroup_sum_256(lsym, local_id, simd_id, shared_sums);
    if (local_id == 0u) {
        long_sym_block_sums[group_id] = total_lsym;
    }
}


/* Packs unique words into `ushort` symbol ids, `uint4` metadata, and optional GPU long-word partition arrays. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void wc_pack_words(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uchar *input [[buffer(0)]],
    device const uint *in_offsets [[buffer(1)]],
    device const uint4 *in_lengths [[buffer(2)]],
    device const uint *in_counts [[buffer(3)]],
    device const uint *block_prefix [[buffer(4)]],
    device ushort *word_syms [[buffer(5)]],
    device uint4 *word_meta [[buffer(6)]],
    constant uint &unique_count [[buffer(7)]],
    device const uint *long_cnt_prefix [[buffer(8)]],
    device const uint *long_sym_prefix [[buffer(9)]],
    device uint *long_wids [[buffer(10)]],
    device uint *long_starts [[buffer(11)]],
    constant uint4 &long_params [[buffer(12)]]
) {
    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];

    uint4 quad_lengths = in_lengths[group_id * WORKGROUP_SIZE + local_id];
    uint my_symbols = quad_lengths.x + quad_lengths.y + quad_lengths.z + quad_lengths.w;
    uint unused_total = 0u;
    uint local_offset = threadgroup_exclusive_scan_256(my_symbols, simd_id, lane_id, shared_sums, unused_total);

    const uint long_threshold = long_params.x;
    const uint w_long = long_params.y;
    const uint n_long = long_params.z;

    uint long_w_off = 0u;
    uint long_s_off = 0u;

    if (w_long > 0u) {
        uint my_lcnt = uint(quad_lengths.x >= long_threshold)
                     + uint(quad_lengths.y >= long_threshold)
                     + uint(quad_lengths.z >= long_threshold)
                     + uint(quad_lengths.w >= long_threshold);
        uint my_lsym = (quad_lengths.x >= long_threshold ? quad_lengths.x : 0u)
                     + (quad_lengths.y >= long_threshold ? quad_lengths.y : 0u)
                     + (quad_lengths.z >= long_threshold ? quad_lengths.z : 0u)
                     + (quad_lengths.w >= long_threshold ? quad_lengths.w : 0u);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local_lcnt = threadgroup_exclusive_scan_256(my_lcnt, simd_id, lane_id, shared_sums, unused_total);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local_lsym = threadgroup_exclusive_scan_256(my_lsym, simd_id, lane_id, shared_sums, unused_total);

        long_w_off = long_cnt_prefix[group_id] + local_lcnt;
        long_s_off = long_sym_prefix[group_id] + local_lsym;

        if (group_id == 0u && local_id == 0u) {
            long_starts[w_long] = n_long;
        }
    }

    uint base_word = group_id * BLOCK_ITEMS + local_id * ITEMS_PER_THREAD;

    if (base_word >= unique_count) {
        return;
    }

    uint dst_offset = block_prefix[group_id] + local_offset;

    for (uint item = 0u; item < ITEMS_PER_THREAD; item++) {
        uint word_id = base_word + item;

        if (word_id >= unique_count) {
            break;
        }

        uint length = quad_lengths[item];
        uint src_offset = in_offsets[word_id];
        uint count = in_counts[word_id];
        word_meta[word_id] = uint4(dst_offset, length, count, 0u);

        if (w_long > 0u && length >= long_threshold) {
            long_wids[long_w_off] = word_id;
            long_starts[long_w_off] = long_s_off;
            long_w_off++;
            long_s_off += length;
        }

        for (uint index = 0u; index < length; index++) {
            word_syms[dst_offset + index] = ushort(input[src_offset + index]);
        }

        dst_offset += length;
    }
}
