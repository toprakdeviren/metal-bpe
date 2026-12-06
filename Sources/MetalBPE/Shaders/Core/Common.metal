/*
 * Common.metal
 *
 * Shared constants, host-mirrored structs, and threadgroup/SIMD primitives for
 * the single-translation-unit MetalBPE shader pipeline (`Engine.shaderManifest`):
 *
 *   Core/         Common.metal
 *   Codec/        Encoding.metal, Decoding.metal
 *   Training/     PairTable, PairLists, TableBuild, MergeZero, SequentialMerge
 *                 Wavefront/{Types, TopK, Inspect, Certify, Apply}
 *                 LongWord/{Build, Common, Sequential, WavefrontInspect, WavefrontApply}
 *   WordCounting/ WordCounter.metal
 */

#include <metal_stdlib>
using namespace metal;


/* ============================================================
 * CONSTANTS
 * ============================================================ */

constant uint WORKGROUP_SIZE     = 256u;
constant uint SIMD_WIDTH         = 32u;
constant uint SIMD_LAST_LANE     = SIMD_WIDTH - 1u;
constant uint SIMD_GROUPS_PER_TG = WORKGROUP_SIZE / SIMD_WIDTH;

/* Parallel block reductions and scans process four items per thread (1024 per threadgroup). */
constant uint ITEMS_PER_THREAD   = 4u;
constant uint BLOCK_ITEMS        = WORKGROUP_SIZE * ITEMS_PER_THREAD;

/* 32-bit bitmap word addressing. */
constant uint BITS_PER_WORD      = 32u;
constant uint BIT_WORD_SHIFT     = 5u;
constant uint BIT_INDEX_MASK     = BITS_PER_WORD - 1u;
constant uint ALL_BITS_SET       = 0xFFFFFFFFu;

/* Learned token ids fit in 16 bits (0..65535); pairs pack two ids into 32 bits. */
constant uint INVALID_TOKEN      = 0xFFFFFFFFu;
constant uint TOKEN_BITS         = 16u;
constant uint TOKEN_MASK         = 0xFFFFu;
constant uint MIN_MERGE_COUNT    = 2u;

/* Open-addressing hash probing and avalanche constants (shared with WordCounter.metal). */
constant uint MAX_PROBE          = 128u;
constant uint FNV_BASIS          = 0x811C9DC5u;
constant uint FNV_PRIME          = 0x01000193u;
constant uint HASH_MIX_SHIFT1    = 16u;
constant uint HASH_MIX_SHIFT2    = 15u;
constant uint HASH_MIX_MUL1      = 0x7FEB352Du;
constant uint HASH_MIX_MUL2      = 0x846CA68Bu;

/*
 * Packed cuckoo transition slot (TrieCompiler.TransitionTable in Vocabulary/Trie.swift):
 *   word 0: bits 0..26 = (node << 8 | byte), bit 27 = has_token, bits 28..30 = child[16..18],
 *           bit 31 = no_evicted (empty slots are 0xFFFFFFFF and also carry bit 31 = 1)
 *   word 1: bits 0..15 = token id, bits 16..31 = child[0..15]
 */
constant uint TRIE_LEAF_NODE          = 0u;
constant uint TRIE_ROOT_NODE_OFFSET   = 1u;
constant uint TRIE_BYTE_BITS          = 8u;
constant uint TRIE_CUCKOO_HASH1_MUL   = 0x9E3779B1u;
constant uint TRIE_CUCKOO_HASH2_SHIFT = 15u;
constant uint TRIE_CUCKOO_HASH2_MUL   = 0x2C1B3C6Du;
constant uint TRIE_SLOT_RAW_KEY_MASK  = 0x07FFFFFFu;
constant uint TRIE_SLOT_HAS_TOKEN     = 0x08000000u;
constant uint TRIE_SLOT_NO_EVICTED    = 0x80000000u;
constant uint TRIE_CHILD_LOW_SHIFT    = 16u;
constant uint TRIE_CHILD_HIGH_SHIFT    = 12u;
constant uint TRIE_CHILD_HIGH_MASK    = 0x00070000u;

/* Eight-byte (`uint2`) register window over the input byte stream. */
constant uint BYTE_WINDOW_SHIFT       = 3u;
constant uint BYTE_WINDOW_HALF        = 4u;
constant uint BYTE_IN_WORD_MASK       = 3u;
constant uint BYTE_MASK               = 0xFFu;

/* Defined by GPU/Engine.swift from TrainingPipeline.blockCount / 32. */
#ifndef BPE_DIRTY_WORDS
#error "BPE_DIRTY_WORDS must be defined by the host (Engine.swift)"
#endif
#ifndef BPE_HAVE_ATOMIC_ULONG
#define BPE_HAVE_ATOMIC_ULONG 1
#endif
#if BPE_HAVE_ATOMIC_ULONG
typedef device atomic_ulong *BPEBlockMaxPtr;
#else
typedef device const ulong *BPEBlockMaxPtr;
#endif
constant uint DIRTY_WORDS   = BPE_DIRTY_WORDS;
constant uint BLOCK_COUNT   = DIRTY_WORDS * BITS_PER_WORD;
constant uint SELECT_GROUPS = 8u;
static_assert((BLOCK_COUNT & 3u) == 0u, "BLOCK_COUNT must be a multiple of 4 for ulong4 scans");

/* Direct Merge-0 byte-pair scratch layout (3 * 65,536 uints = 768 KB, aliases `append_log`). */
constant uint M0_BYTE_PAIRS       = 65536u;
constant uint M0_LENS_OFFSET      = M0_BYTE_PAIRS;
constant uint M0_SLOTS_OFFSET     = M0_LENS_OFFSET + M0_BYTE_PAIRS;

/* Per-word register cache for deduplicating pair-list appends; overflows set META_STAMP. */
constant uint SEEN_PAIRS_CAP      = 16u;
constant uint STAMP_NEEDS_DEDUP   = 1u;

/* Element strides and field offsets inside flat device buffers. */
constant uint WORD_META_STRIDE    = 4u;
constant uint META_OFFSET         = 0u;
constant uint META_LENGTH         = 1u;
constant uint META_WEIGHT         = 2u;
constant uint META_STAMP          = 3u;

constant uint LIST_INFO_STRIDE    = 2u;
constant uint LIST_END            = 0u;
constant uint LIST_LEN            = 1u;

constant uint MERGE_LOG_STRIDE    = 3u;
constant uint MERGE_LOG_PAIR      = 0u;
constant uint MERGE_LOG_TOKEN     = 1u;
constant uint MERGE_LOG_COUNT     = 2u;

/* Shared 3-uint indirect dispatch offsets inside the 72-byte indirect buffer. */
constant uint INDIRECT_APPLY_BASE   = 0u;
constant uint INDIRECT_REFRESH_BASE = 3u;
constant uint INDIRECT_LONG_B2_BASE = 12u;
constant uint INDIRECT_LONG_B3_BASE = 15u;

/* Bit 31 tags position-indexed long-word occurrence entries in `list_arena` and `META_STAMP`. */
constant uint LONG_WORD_TAG         = 0x80000000u;
constant uint LONG_WORD_MASK        = 0x7FFFFFFFu;

/*
 * Training status codes in GlobalAtomics.error_flag.
 * Codes 2, 6, 8 grow buffers and retry on the host; 3, 4, 9 are hard invariant failures.
 */
constant uint ERR_NONE                = 0u;
constant uint ERR_NO_MORE_PAIRS       = 1u;
constant uint ERR_PAIR_TABLE_FULL     = 2u;
constant uint ERR_STALE_WINNER_COUNT  = 3u;
constant uint ERR_ARGMAX_MISMATCH     = 4u;
constant uint ERR_LIST_ARENA_FULL     = 6u;
constant uint ERR_APPEND_LOG_FULL     = 8u;
constant uint ERR_MISSING_PAIR_ON_SUB = 9u;


/* ============================================================
 * TYPES
 * ============================================================ */

/* Per-merge and wavefront state shared across refresh, select, wave, and apply kernels (64 bytes). */
struct IterState {
    uint symbol_count;
    uint table_size;
    uint apply_count;
    uint next_token_id;
    uint symbol_a;
    uint symbol_b;
    uint new_symbol;
    uint max_count;
    uint merges_done;
    uint max_symbols;
    uint winner_pair;
    uint winner_slot;
    uint apply_base;
    uint log_count;
    uint max_merges;
    uint _pad;
};


/* Device-wide atomic counters and dirty-block bitmap for one training run. */
struct GlobalAtomics {
    atomic_uint error_flag;
    uint _pad_symbol_total;
    atomic_uint list_top;
    atomic_uint log_top;
    atomic_uint new_lists;
    atomic_uint table_used;
    uint _pad[2];
    atomic_uint dirty[BPE_DIRTY_WORDS];
};


struct ClearParams {
    uint table_size;
    uint already_zeroed;
};


struct StepParams {
    uint table_mask;
    uint slots_per_block;
    uint block_count;
    uint list_cap;
    uint log_cap;
    uint wave_k;
};


/* Staging counters and capacity bounds for hybrid long-word parallel apply (`B1 -> B2 -> B3`, 16 bytes). */
struct LongWordState {
    atomic_uint acc_0;
    uint acc_1;
    uint acc_cap;
    uint n_long;
};


struct TrieParams {
    uint input_length;
    uint num_chunks;
    uint chunk_size;
    uint _pad;
    uint boundary[8];
    uint root_has_children[8];
};


struct PrefixSumParams {
    uint num_chunks;
    uint _pad;
};


struct CompactTrieParams {
    uint num_chunks;
    uint _pad;
};


/* ============================================================
 * PRIMITIVES
 * ============================================================ */

/* 32-bit Murmur3 avalanche mixer shared by pair hashing and word counting. */
inline uint hash_avalanche32(uint value) {
    value = (value ^ (value >> HASH_MIX_SHIFT1)) * HASH_MIX_MUL1;
    value = (value ^ (value >> HASH_MIX_SHIFT2)) * HASH_MIX_MUL2;
    return value ^ (value >> HASH_MIX_SHIFT1);
}


/* True when a word starts at a byte of `cur_class` following `prev_class`. */
inline bool is_class_boundary(constant uint *boundary, uint prev_class, uint cur_class) {
    return ((boundary[prev_class] >> cur_class) & 1u) != 0u;
}


/* The first word boundary in `[pos, limit)` (requires `pos > 0`), or `limit` when none exists. */
inline uint find_next_word_start(
    device const uchar *input,
    constant uchar *classes,
    constant uint *boundary,
    uint pos,
    uint limit
) {
    uint prev_class = classes[input[pos - 1u]];

    while (pos < limit) {
        uint cur_class = classes[input[pos]];

        if (is_class_boundary(boundary, prev_class, cur_class)) {
            break;
        }

        prev_class = cur_class;
        pos++;
    }

    return pos;
}


/* The sum of `value` across all 256 threads of a threadgroup, returned on thread 0. */
inline uint threadgroup_sum_256(
    uint value,
    uint local_id,
    uint simd_id,
    threadgroup uint *shared_sums
) {
    uint group_sum = simd_sum(value);

    if (simd_is_first()) {
        shared_sums[simd_id] = group_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = 0u;

    if (local_id == 0u) {
        for (uint group = 0u; group < SIMD_GROUPS_PER_TG; group++) {
            total += shared_sums[group];
        }
    }

    return total;
}


/*
 * Exclusive prefix sum of `value` across all 256 threads of a threadgroup;
 * writes the sum of all 256 lanes into `block_total_out`.
 */
inline uint threadgroup_exclusive_scan_256(
    uint value,
    uint simd_id,
    uint lane_id,
    threadgroup uint *shared_sums,
    thread uint &block_total_out
) {
    uint lane_prefix = simd_prefix_exclusive_sum(value);

    if (lane_id == SIMD_LAST_LANE) {
        shared_sums[simd_id] = lane_prefix + value;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group_offset = 0u;
    uint total = 0u;

    for (uint group = 0u; group < SIMD_GROUPS_PER_TG; group++) {
        uint group_sum = shared_sums[group];

        if (group < simd_id) {
            group_offset += group_sum;
        }

        total += group_sum;
    }

    block_total_out = total;
    return group_offset + lane_prefix;
}


/* Reserves one index per active lane in the SIMD group with a single atomic add on `counter`. */
inline uint simd_atomic_claim_one(device atomic_uint *counter) {
    uint active_lanes = simd_sum(1u);
    uint lane_offset = simd_prefix_exclusive_sum(1u);
    uint group_base = 0u;

    if (simd_is_first()) {
        group_base = atomic_fetch_add_explicit(counter, active_lanes, memory_order_relaxed);
    }

    return simd_broadcast_first(group_base) + lane_offset;
}
