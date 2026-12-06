/* ============================================================
 * ENCODING
 * ============================================================ */

/* Loads the aligned 8-byte `uint2` containing `offset` on demand and extracts its byte. */
inline uint read_window_byte(
    device const uint2 *input_pairs,
    uint offset,
    thread uint &cached_index,
    thread uint2 &cached_pair
) {
    uint pair_index = offset >> BYTE_WINDOW_SHIFT;

    if (pair_index != cached_index) {
        cached_index = pair_index;
        cached_pair = input_pairs[pair_index];
    }

    bool in_upper_word = (offset & BYTE_WINDOW_HALF) != 0u;
    uint word = select(cached_pair.x, cached_pair.y, in_upper_word);
    uint bit_shift = (offset & BYTE_IN_WORD_MASK) * TRIE_BYTE_BITS;
    return (word >> bit_shift) & BYTE_MASK;
}


inline void trie_unpack_slot(uint2 entry, thread uint &child_out, thread uint &token_out) {
    child_out = (entry.y >> TRIE_CHILD_LOW_SHIFT) | ((entry.x >> TRIE_CHILD_HIGH_SHIFT) & TRIE_CHILD_HIGH_MASK);

    if ((entry.x & TRIE_SLOT_HAS_TOKEN) != 0u) {
        token_out = entry.y & TOKEN_MASK;
    }
}


/* Probes primary cuckoo slot first; skips secondary hash/load when `TRIE_SLOT_NO_EVICTED` is set. */
inline void trie_cuckoo_lookup(
    device const uint2 *transitions,
    uint table_shift,
    uint node,
    uint next_byte,
    thread uint &child_out,
    thread uint &token_out
) {
    uint key = (node << TRIE_BYTE_BITS) | next_byte;
    uint slot_a = (key * TRIE_CUCKOO_HASH1_MUL) >> table_shift;
    uint2 entry_a = transitions[slot_a];
    bool hit_a = (entry_a.x & TRIE_SLOT_RAW_KEY_MASK) == key;

    if (hit_a) {
        trie_unpack_slot(entry_a, child_out, token_out);
    } else if ((entry_a.x & TRIE_SLOT_NO_EVICTED) == 0u) {
        uint slot_b = ((key ^ (key >> TRIE_CUCKOO_HASH2_SHIFT)) * TRIE_CUCKOO_HASH2_MUL) >> table_shift;
        uint2 entry_b = transitions[slot_b];
        bool hit_b = (entry_b.x & TRIE_SLOT_RAW_KEY_MASK) == key;

        if (hit_b) {
            trie_unpack_slot(entry_b, child_out, token_out);
        }
    }
}


/*
 * Greedy longest-match encoding over one word-aligned chunk per thread, streaming
 * input through an 8-byte `uint2` register window with lazy two-slot cuckoo probes.
 * Depth-0 byte edges map straight to `byte + 1`, and leaf hits (`child == 0`)
 * emit immediately without a wasted follow-up lookup.
 */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void trie_tokenizer_chunked(
    uint chunk_id [[thread_position_in_grid]],
    device const uchar *input [[buffer(0)]],
    device ushort *token_output [[buffer(1)]],
    device uint *chunk_counts [[buffer(2)]],
    constant TrieParams &params [[buffer(3)]],
    device uint *chunk_starts [[buffer(4)]],
    device const uint2 *transitions [[buffer(5)]],
    constant uint &table_shift [[buffer(6)]],
    constant uchar *classes [[buffer(7)]]
) {
    if (chunk_id >= params.num_chunks) {
        return;
    }

    const uint input_len = params.input_length;
    uint slice_start = chunk_id * params.chunk_size;

    if (slice_start >= input_len) {
        chunk_starts[chunk_id] = input_len;
        chunk_counts[chunk_id] = 0u;
        return;
    }

    uint slice_end = min(slice_start + params.chunk_size, input_len);
    uint chunk_start = (slice_start > 0u)
        ? find_next_word_start(input, classes, params.boundary, slice_start, slice_end)
        : 0u;

    chunk_starts[chunk_id] = chunk_start;

    if (chunk_start >= slice_end) {
        chunk_counts[chunk_id] = 0u;
        return;
    }

    uint chunk_end = (slice_end < input_len)
        ? find_next_word_start(input, classes, params.boundary, slice_end, input_len)
        : input_len;

    /* A chunk never emits more tokens than bytes, so its tokens fit at `chunk_start`. */
    device const uint2 *input_pairs = reinterpret_cast<device const uint2 *>(input);
    uint out_base = chunk_start;
    uint written = 0u;
    uint pos = chunk_start;
    uint cached_index = pos >> BYTE_WINDOW_SHIFT;
    uint2 cached_pair = input_pairs[cached_index];
    bool first_in_upper = (pos & BYTE_WINDOW_HALF) != 0u;
    uint first_word = select(cached_pair.x, cached_pair.y, first_in_upper);
    uint first_byte = (first_word >> ((pos & BYTE_IN_WORD_MASK) * TRIE_BYTE_BITS)) & BYTE_MASK;
    uint node = first_byte + TRIE_ROOT_NODE_OFFSET;
    uint best_token = first_byte;
    uint best_end = pos + 1u;
    bool root_has_child = (params.root_has_children[first_byte >> 5u] & (1u << (first_byte & 31u))) != 0u;
    uint cursor = root_has_child ? (pos + 1u) : chunk_end;

    while (pos < chunk_end) {
        uint child = INVALID_TOKEN;
        uint token = INVALID_TOKEN;

        if (cursor < chunk_end) {
            uint next_byte = read_window_byte(input_pairs, cursor, cached_index, cached_pair);
            trie_cuckoo_lookup(transitions, table_shift, node, next_byte, child, token);
        }

        bool is_internal_node = (child - 1u) < (INVALID_TOKEN - 1u);

        if (is_internal_node) {
            node = child;
            cursor++;

            if (token != INVALID_TOKEN) {
                best_token = token;
                best_end = cursor;
            }
        } else {
            if (child == TRIE_LEAF_NODE) {
                best_token = token;
                best_end = cursor + 1u;
            }

            token_output[out_base + written] = ushort(best_token);
            written++;
            pos = best_end;

            if (pos < chunk_end) {
                first_byte = read_window_byte(input_pairs, pos, cached_index, cached_pair);
                node = first_byte + TRIE_ROOT_NODE_OFFSET;
                best_token = first_byte;
                best_end = pos + 1u;
                bool root_has_child = (params.root_has_children[first_byte >> 5u] & (1u << (first_byte & 31u))) != 0u;
                cursor = root_has_child ? (pos + 1u) : chunk_end;
            }
        }
    }

    chunk_counts[chunk_id] = written;
}


/* Exclusive scan of `counts[0..<num_chunks]` in one threadgroup (4 items/thread); writes total to `total_out[0]`. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void prefix_sum(
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uint *counts [[buffer(0)]],
    device uint *offsets [[buffer(1)]],
    device uint *total_out [[buffer(2)]],
    constant PrefixSumParams &params [[buffer(3)]]
) {
    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];

    const uint count = params.num_chunks;
    uint running_total = 0u;

    for (uint base = 0u; base < count; base += BLOCK_ITEMS) {
        uint idx0 = base + local_id * ITEMS_PER_THREAD;
        uint v0 = (idx0 + 0u < count) ? counts[idx0 + 0u] : 0u;
        uint v1 = (idx0 + 1u < count) ? counts[idx0 + 1u] : 0u;
        uint v2 = (idx0 + 2u < count) ? counts[idx0 + 2u] : 0u;
        uint v3 = (idx0 + 3u < count) ? counts[idx0 + 3u] : 0u;

        uint s1 = v0;
        uint s2 = s1 + v1;
        uint s3 = s2 + v2;
        uint my_sum = s3 + v3;

        uint block_total = 0u;
        uint local_offset = threadgroup_exclusive_scan_256(my_sum, simd_id, lane_id, shared_sums, block_total);
        uint off = running_total + local_offset;

        if (idx0 + 0u < count) { offsets[idx0 + 0u] = off; }
        if (idx0 + 1u < count) { offsets[idx0 + 1u] = off + s1; }
        if (idx0 + 2u < count) { offsets[idx0 + 2u] = off + s2; }
        if (idx0 + 3u < count) { offsets[idx0 + 3u] = off + s3; }

        running_total += block_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (local_id == 0u) {
        total_out[0] = running_total;
    }
}


/* Gathers each chunk's 16-bit staged tokens into contiguous 32-bit output (one SIMD group per chunk). */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void trie_tokenizer_compact(
    uint group_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const ushort *chunked_tokens [[buffer(0)]],
    device const uint *chunk_counts [[buffer(1)]],
    device const uint *chunk_offsets [[buffer(2)]],
    device uint *compact_output [[buffer(3)]],
    constant CompactTrieParams &params [[buffer(4)]],
    device const uint *chunk_starts [[buffer(5)]]
) {
    uint chunk_id = group_id * SIMD_GROUPS_PER_TG + simd_id;

    if (chunk_id >= params.num_chunks) {
        return;
    }

    uint token_count = chunk_counts[chunk_id];

    if (token_count == 0u) {
        return;
    }

    uint src_base = chunk_starts[chunk_id];
    uint dst_base = chunk_offsets[chunk_id];

    for (uint index = lane_id; index < token_count; index += SIMD_WIDTH) {
        compact_output[dst_base + index] = uint(chunked_tokens[src_base + index]);
    }
}
