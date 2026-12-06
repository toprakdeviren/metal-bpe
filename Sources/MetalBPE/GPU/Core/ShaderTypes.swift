/*
 * ShaderTypes.swift
 *
 * Host-side mirrors of the parameter and state structs in `Shaders/Common.metal`
 * and `Shaders/Wavefront.metal`. Field order, types, and alignment must match byte for byte.
 *
 *   CONFIG    compile-time preprocessor constants shared with MSL shaders
 *   TRAINING  per-merge / wavefront state and table/step parameters
 *   CODEC     chunked trie encoding, prefix-sum, and compaction parameters
 */


/* ============================================================
 * CONFIG
 * ============================================================ */

enum ShaderConfig {
    static let trainingBlockCount = 8192
    static let dirtyWords = trainingBlockCount / 32
}


/* ============================================================
 * TRAINING
 * ============================================================ */

/* Shared per-merge and wavefront state updated by the training kernels (64 bytes). */
struct IterState {
    var symbol_count: UInt32
    var table_size: UInt32
    var apply_count: UInt32
    var next_token_id: UInt32
    var symbol_a: UInt32
    var symbol_b: UInt32
    var new_symbol: UInt32
    var max_count: UInt32
    var merges_done: UInt32
    var max_symbols: UInt32
    var winner_pair: UInt32
    var winner_slot: UInt32
    var apply_base: UInt32 = 0
    var log_count: UInt32 = 0
    var max_merges: UInt32 = 0
    var _pad: UInt32 = 0

    static let mergesDoneOffset = 32
}


/* Wavefront state header at offset 0 of `waveScratch` (64 bytes). */
struct WaveState {
    var wave_id: UInt32 = 0
    var cand_count: UInt32 = 0
    var certified_count: UInt32 = 0
    var base_token_id: UInt32 = 0
    var inspect_total: UInt32 = 0
    var apply_total: UInt32 = 0
    var total_waves: UInt32 = 0
    var trunc_by_conflict: UInt32 = 0
    var trunc_by_newpair: UInt32 = 0
    var trunc_by_cap: UInt32 = 0
    var prev_certified_count: UInt32 = 0
    var num_top_blocks: UInt32 = 0
    var floor_lo: UInt32 = 0
    var floor_hi: UInt32 = 0
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}


/* Exact global Top-K candidate descriptor in `waveScratch` (32 bytes). */
struct WaveCand {
    var pair: UInt32
    var count: UInt32
    var slot: UInt32
    var list_base: UInt32
    var list_len: UInt32
    var work_start: UInt32
    var work_end: UInt32
    var _pad: UInt32
}


struct ClearParams {
    var table_size: UInt32
    var already_zeroed: UInt32 = 0
}


struct StepParams {
    var table_mask: UInt32
    var slots_per_block: UInt32
    var block_count: UInt32
    var list_cap: UInt32
    var log_cap: UInt32
    var wave_k: UInt32
}


struct WaveParams {
    var batch_slot: UInt32
    var dry_run: UInt32 = 0
}


/* Staging counters and capacity bounds for hybrid long-word parallel apply (16 bytes). */
struct LongWordState {
    var acc_0: UInt32 = 0
    var acc_1: UInt32 = 0
    var acc_cap: UInt32 = 0
    var n_long: UInt32 = 0
}


/* ============================================================
 * CODEC
 * ============================================================ */

struct TrieParams {
    var input_length: UInt32
    var num_chunks: UInt32
    var chunk_size: UInt32
    var _pad: UInt32 = 0
    var boundary: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
    var root_has_children: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
}


struct PrefixSumParams {
    var num_chunks: UInt32
    var _pad: UInt32 = 0
}


struct CompactTrieParams {
    var num_chunks: UInt32
    var _pad: UInt32 = 0
}


struct WordCounterParams {
    var input_length: UInt32
    var span: UInt32
    var table_mask: UInt32
    var max_probe: UInt32
    var range_start: UInt32
    var range_end: UInt32
    var boundary: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
}
