/* ============================================================
 * LONG-WORD COMMON
 * ============================================================ */

/*
 * Appends one accepted long-word position `(p, rank)` and increments indirect B2/B3 grids
 * on 256-item boundaries. Mathematically `M <= floor(n_long / 2) < acc_cap`; if `acc_cap`
 * is ever constrained and exceeded, sets `ERR_APPEND_LOG_FULL` without out-of-bounds writes
 * or wild indirect threadgroup counts, while B2/B3 consumers also clamp `total_m` to `acc_cap`.
 */
inline void bpe_push_long_accepted(
    uint p,
    uchar rank,
    device GlobalAtomics &global_atomics,
    device LongWordState &long_state,
    device uint *long_acc_pos,
    device uchar *long_acc_rank,
    device atomic_uint *indirect
) {
    uint idx = atomic_fetch_add_explicit(&long_state.acc_0, 1u, memory_order_relaxed);
    if (idx >= long_state.acc_cap) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_APPEND_LOG_FULL, memory_order_relaxed);
        return;
    }
    long_acc_pos[idx] = p;
    long_acc_rank[idx] = rank;
    if ((idx & (WORKGROUP_SIZE - 1u)) == 0u) {
        atomic_fetch_add_explicit(&indirect[INDIRECT_LONG_B2_BASE], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&indirect[INDIRECT_LONG_B3_BASE], 1u, memory_order_relaxed);
    }
}


/*
 * Phase B1 (idempotent under duplicate `LONG_WORD_TAG | p` entries in `list_arena`):
 *   - Every sequential merge (`mark = state.new_symbol`) and certified wave candidate
 *     (`mark = ws.base_token_id + j`) uses a strictly monotonically increasing token ID
 *     `mark >= 256 > 0` that never appeared in `long_mark` prior to this step.
 *   - `atomic_exchange_explicit(&long_mark[p], mark)` elects at most one thread per slot `p`
 *     (and per run-head `p` when `a == b`), rejecting any duplicate occurrence in `O(1)`.
 */
inline void bpe_accept_long_b1(
    uint p,
    uint left_sym,
    uint right_sym,
    uint mark,
    uchar rank,
    device GlobalAtomics &global_atomics,
    device const ushort *long_sym,
    device const int *long_prv,
    device const int *long_nxt,
    device atomic_uint *long_mark,
    device LongWordState &long_state,
    device uint *long_acc_pos,
    device uchar *long_acc_rank,
    device atomic_uint *indirect
) {
    if (long_prv[p] == -2 || uint(long_sym[p]) != left_sym) {
        return;
    }

    int q = long_nxt[p];
    if (q < 0 || uint(long_sym[q]) != right_sym) {
        return;
    }

    if (left_sym != right_sym) {
        if (atomic_exchange_explicit(&long_mark[p], mark, memory_order_relaxed) != mark) {
            bpe_push_long_accepted(p, rank, global_atomics, long_state, long_acc_pos, long_acc_rank, indirect);
        }
    } else {
        int l = long_prv[p];
        if (l >= 0 && uint(long_sym[l]) == left_sym) {
            return; /* O(1) early exit on non-head slots of a homogeneous run */
        }

        if (atomic_exchange_explicit(&long_mark[p], mark, memory_order_relaxed) == mark) {
            return; /* Duplicate run-head entry in list_arena: idempotent O(1) exit */
        }
        bpe_push_long_accepted(p, rank, global_atomics, long_state, long_acc_pos, long_acc_rank, indirect);

        int cur = long_nxt[q];
        while (cur >= 0 && uint(long_sym[cur]) == left_sym) {
            int cq = long_nxt[cur];
            if (cq < 0 || uint(long_sym[cq]) != left_sym) {
                break;
            }
            if (atomic_exchange_explicit(&long_mark[cur], mark, memory_order_relaxed) != mark) {
                bpe_push_long_accepted(uint(cur), rank, global_atomics, long_state, long_acc_pos, long_acc_rank, indirect);
            }
            cur = long_nxt[cq];
        }
    }
}
