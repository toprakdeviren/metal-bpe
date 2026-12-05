/* ============================================================
 * PAIR LISTS
 * ============================================================ */

/*
 * Logs a `(slot, position, word_id)` entry in SoA layout for a newly formed pair.
 * Every pair added by apply contains the merge's new symbol, so its word list is
 * populated in this single merge or wave and never grows afterwards.
 */
inline void list_record(
    uint slot,
    uint word_id,
    device atomic_uint *list_info,
    device uint *append_log,
    device uint *new_lists,
    device GlobalAtomics &global_atomics,
    uint log_cap
) {
    if (slot == INVALID_TOKEN) {
        return;
    }

    uint position = atomic_fetch_add_explicit(&list_info[slot * LIST_INFO_STRIDE + LIST_LEN], 1u, memory_order_relaxed);

    if (position == 0u) {
        uint list_index = simd_atomic_claim_one(&global_atomics.new_lists);

        if (list_index < log_cap) {
            new_lists[list_index] = slot;
        }
    }

    uint record_index = simd_atomic_claim_one(&global_atomics.log_top);

    if (record_index >= log_cap) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_APPEND_LOG_FULL, memory_order_relaxed);
        return;
    }

    append_log[record_index]                = slot;
    append_log[log_cap + record_index]      = position;
    append_log[log_cap * 2u + record_index] = word_id;
}


/* Claims `length` entries from `list_arena`, setting `ERR_LIST_ARENA_FULL` on overflow. */
inline uint list_allocate(uint length, device GlobalAtomics &global_atomics, uint list_cap) {
    uint base = atomic_fetch_add_explicit(&global_atomics.list_top, length, memory_order_relaxed);
    bool out_of_room = base >= list_cap || length > list_cap - base;

    if (out_of_room) {
        atomic_store_explicit(&global_atomics.error_flag, ERR_LIST_ARENA_FULL, memory_order_relaxed);
        return INVALID_TOKEN;
    }

    return base;
}


/* Returns true when `pair_id` is not yet in `seen[0..<seen_count]`, appending it if room remains. */
inline bool seen_insert(uint pair_id, thread uint *seen, thread uint &seen_count) {
    for (uint index = 0u; index < seen_count; index++) {
        if (seen[index] == pair_id) {
            return false;
        }
    }

    if (seen_count < SEEN_PAIRS_CAP) {
        seen[seen_count++] = pair_id;
    }

    return true;
}
