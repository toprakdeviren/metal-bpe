/* ============================================================
 * DECODING
 * ============================================================ */

/* Decoded byte length of each 1024-token block; special and out-of-range ids contribute 0. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void decode_block_sums(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    device const uint *ids [[buffer(0)]],
    device const uint *vocab_offsets [[buffer(1)]],
    device uint *block_sums [[buffer(2)]],
    constant uint &token_count [[buffer(3)]],
    constant uint &vocab_size [[buffer(4)]]
) {
    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];

    uint base = group_id * BLOCK_ITEMS + local_id * ITEMS_PER_THREAD;
    uint thread_bytes = 0u;

    for (uint item = 0u; item < ITEMS_PER_THREAD; item++) {
        uint index = base + item;

        if (index < token_count) {
            uint token_id = ids[index];

            if (token_id < vocab_size) {
                thread_bytes += vocab_offsets[token_id + 1u] - vocab_offsets[token_id];
            }
        }
    }

    uint total = threadgroup_sum_256(thread_bytes, local_id, simd_id, shared_sums);

    if (local_id == 0u) {
        block_sums[group_id] = total;
    }
}


/* Copies each token's vocabulary slice into its scanned position in `out_bytes`. */
[[required_threads_per_threadgroup(WORKGROUP_SIZE)]]
kernel void decode_scatter(
    uint group_id [[threadgroup_position_in_grid]],
    uint local_id [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]],
    device const uint *ids [[buffer(0)]],
    device const uchar *vocab_bytes [[buffer(1)]],
    device const uint *vocab_offsets [[buffer(2)]],
    device const uint *block_prefix [[buffer(3)]],
    device uchar *out_bytes [[buffer(4)]],
    constant uint &token_count [[buffer(5)]],
    constant uint &vocab_size [[buffer(6)]]
) {
    threadgroup uint shared_sums[SIMD_GROUPS_PER_TG];

    uint base = group_id * BLOCK_ITEMS + local_id * ITEMS_PER_THREAD;
    uint4 entry_offsets = uint4(0u);
    uint4 entry_lengths = uint4(0u);

    for (uint item = 0u; item < ITEMS_PER_THREAD; item++) {
        uint index = base + item;

        if (index < token_count) {
            uint token_id = ids[index];

            if (token_id < vocab_size) {
                uint start = vocab_offsets[token_id];
                entry_offsets[item] = start;
                entry_lengths[item] = vocab_offsets[token_id + 1u] - start;
            }
        }
    }

    uint thread_bytes = entry_lengths.x + entry_lengths.y + entry_lengths.z + entry_lengths.w;
    uint unused_total = 0u;
    uint local_offset = threadgroup_exclusive_scan_256(thread_bytes, simd_id, lane_id, shared_sums, unused_total);

    if (base >= token_count) {
        return;
    }

    uint dst_offset = block_prefix[group_id] + local_offset;

    for (uint item = 0u; item < ITEMS_PER_THREAD; item++) {
        if (base + item >= token_count) {
            break;
        }

        uint length = entry_lengths[item];
        uint src_offset = entry_offsets[item];

        for (uint byte_index = 0u; byte_index < length; byte_index++) {
            out_bytes[dst_offset + byte_index] = vocab_bytes[src_offset + byte_index];
        }

        dst_offset += length;
    }
}

