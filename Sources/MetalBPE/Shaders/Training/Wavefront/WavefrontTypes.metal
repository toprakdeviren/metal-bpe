/* ============================================================
 * WAVEFRONT
 * ============================================================ */

constant uint WAVE_SCATTER_GROUPS      = 16u;
constant uint INDIRECT_INSPECT_BASE    = 6u;
constant uint INDIRECT_TOPK_PAIRS_BASE = 9u;

/* `waveScratch` word offsets (65,536 uints = 256 KB dedicated buffer). */
constant uint WAVE_MAX_K               = 64u;
constant uint WAVE_POOL_CAP            = 4096u;
constant uint WAVE_SKETCH_BUCKETS      = 256u;
constant uint WS_CANDS_OFFSET          = 16u;    /* 64 * 8 = 512 uints */
constant uint WS_PREV_PAIRS_OFFSET     = 528u;   /* 64 uints */
constant uint WS_PREV_SLOTS_OFFSET     = 592u;   /* 64 uints */
constant uint WS_CONFLICT_OFFSET       = 656u;   /* 64 atomic_uints */
constant uint WS_RECORDS_OFFSET        = 720u;   /* 64 atomic_uints */
constant uint WS_LEFT_CNT_OFFSET       = 784u;   /* 64 * 256 = 16384 atomic_uints */
constant uint WS_LEFT_MINX_OFFSET      = 17168u; /* 64 * 256 = 16384 atomic_uints */
constant uint WS_RIGHT_CNT_OFFSET      = 33552u; /* 64 * 256 = 16384 atomic_uints */
constant uint WS_BATCH_DONE_OFFSET     = 49936u; /* 8 uints */
constant uint WS_POOL_CNT_OFFSET       = 49944u; /* 1 atomic_uint + 7 pad */
constant uint WS_TOP_BLOCKS_OFFSET     = 49952u; /* 64 uints */
constant uint WS_CAND_MAX_RC_OFFSET    = 50016u; /* 64 uints */
constant uint WS_CAND_MAX_LP_OFFSET    = 50080u; /* 64 ulongs = 128 uints (64B aligned) */
constant uint WS_POOL_VALS_OFFSET      = 50208u; /* 4096 ulongs = 8192 uints (64B aligned) */
constant uint WS_POOL_SLOTS_OFFSET     = 58400u; /* 4096 uints (ends at 62496) */
static_assert(WAVE_MAX_K >= 1u && (WAVE_MAX_K + 1u) * 2u <= WORKGROUP_SIZE,
              "WAVE_MAX_K must satisfy 2*(K+1) <= WORKGROUP_SIZE for split-fold Top-K");
static_assert(WAVE_POOL_CAP >= WAVE_MAX_K * WAVE_MAX_K,
              "WAVE_POOL_CAP must hold at least K*K block-filtered candidates");


struct WaveState {
    uint wave_id;
    uint cand_count;
    uint certified_count;
    uint base_token_id;
    uint inspect_total;
    uint apply_total;
    uint total_waves;
    uint trunc_by_conflict;
    uint trunc_by_newpair;
    uint trunc_by_cap;
    uint prev_certified_count;
    uint num_top_blocks;
    uint floor_lo;
    uint floor_hi;
    uint _pad0;
    uint _pad1;
};


struct WaveCand {
    uint pair;
    uint count;
    uint slot;
    uint list_base;
    uint list_len;
    uint work_start;
    uint work_end;
    uint _pad;
};


struct WaveParams {
    uint batch_slot;
    uint dry_run;
};


inline ulong simd_shuffle_xor_u64(ulong val, ushort mask) {
    uint lo = simd_shuffle_xor(uint(val & 0xFFFFFFFFULL), mask);
    uint hi = simd_shuffle_xor(uint(val >> 32u), mask);
    return (ulong(hi) << 32u) | ulong(lo);
}


/* Sorts 256 `(vals, idxs)` entries in descending `vals` order using SIMD shuffles for intra-group stages. */
inline void bitonic_sort_desc_256(
    uint tid,
    threadgroup ulong *vals,
    threadgroup uint *idxs
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong v = vals[tid];
    uint idx = idxs[tid];

    /* Stages k = 2..32 (15 compare-exchange steps): purely intra-SIMD, zero barriers. */
    for (uint k = 2u; k <= SIMD_WIDTH; k <<= 1u) {
        bool desc = ((tid & k) == 0u);
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            bool is_lower = ((tid & j) == 0u);
            ulong ov = simd_shuffle_xor_u64(v, ushort(j));
            uint oi = simd_shuffle_xor(idx, ushort(j));
            bool want_max = (desc == is_lower);
            bool take_other = want_max ? (ov > v) : (ov < v);
            if (take_other) {
                v = ov;
                idx = oi;
            }
        }
    }

    /* Stages k = 64, 128, 256: cross-SIMD steps in shared memory, intra-SIMD steps via shuffle. */
    for (uint k = SIMD_WIDTH << 1u; k <= WORKGROUP_SIZE; k <<= 1u) {
        vals[tid] = v;
        idxs[tid] = idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool desc = ((tid & k) == 0u);
        for (uint j = k >> 1u; j >= SIMD_WIDTH; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                ulong v_i = vals[tid];
                ulong v_x = vals[ixj];
                bool swap_needed = desc ? (v_i < v_x) : (v_i > v_x);
                if (swap_needed) {
                    vals[tid] = v_x;
                    vals[ixj] = v_i;
                    uint i_i = idxs[tid];
                    idxs[tid] = idxs[ixj];
                    idxs[ixj] = i_i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        v = vals[tid];
        idx = idxs[tid];

        for (uint j = SIMD_WIDTH >> 1u; j > 0u; j >>= 1u) {
            bool is_lower = ((tid & j) == 0u);
            ulong ov = simd_shuffle_xor_u64(v, ushort(j));
            uint oi = simd_shuffle_xor(idx, ushort(j));
            bool want_max = (desc == is_lower);
            bool take_other = want_max ? (ov > v) : (ov < v);
            if (take_other) {
                v = ov;
                idx = oi;
            }
        }
    }

    vals[tid] = v;
    idxs[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}


inline uint simd_max_u32(uint val) {
    return simd_max(val);
}


inline uint simd_min_u32(uint val) {
    return simd_min(val);
}


inline ulong simd_max_u64(ulong val) {
    for (ushort offset = SIMD_WIDTH / 2u; offset > 0u; offset >>= 1u) {
        uint lo = simd_shuffle_down(uint(val & 0xFFFFFFFFULL), offset);
        uint hi = simd_shuffle_down(uint(val >> 32u), offset);
        ulong other = (ulong(hi) << 32u) | ulong(lo);
        val = max(val, other);
    }

    return val;
}


struct WaveInspectBroadcast {
    uint cand_count;
    uint wave_id;
    uint inspect_total;
    uint base_tok;
    uint first_conflict;
};

struct WaveApplyBroadcast {
    uint b;
    uint wave_id;
    uint base_tok;
    uint apply_total;
};

inline void stage_empty_wave(
    device WaveState &ws,
    device uint *indirect,
    device uint *batch_done,
    uint batch_slot,
    uint merges_done
) {
    ws.cand_count = 0u;
    ws.certified_count = 0u;
    ws.num_top_blocks = 0u;
    ws.inspect_total = 0u;
    ws.apply_total = 0u;
    batch_done[batch_slot] = merges_done;
    set_indirect_grid_1d(&indirect[INDIRECT_INSPECT_BASE], 0u);
    set_indirect_grid_1d(&indirect[INDIRECT_APPLY_BASE], 0u);
    set_indirect_grid_1d(&indirect[INDIRECT_REFRESH_BASE], 0u);
    set_indirect_grid_1d(&indirect[INDIRECT_TOPK_PAIRS_BASE], 0u);
}
