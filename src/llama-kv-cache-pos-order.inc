// fork: cells in position order for the banded attention
// Included by llama-kv-cache.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of llama-kv-cache.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

uint32_t llama_kv_cache::get_n_kv_pos_contiguous(const slot_info & sinfo, const llama_ubatch & ubatch) const {
    if (sinfo.n_stream() != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0 ||
        ubatch.pos == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.seq_id == nullptr || ubatch.seq_id[0] == nullptr) {
        return 0;
    }

    const llama_seq_id seq_id = ubatch.seq_id[0][0];
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }

    const uint32_t stream = seq_to_stream[seq_id];
    if (sinfo.strm[0] < 0 || (uint32_t) sinfo.strm[0] != stream || stream >= v_cells.size()) {
        return 0;
    }

    const auto & cells = v_cells[stream];
    const llama_pos pos_max = cells.seq_pos_max(seq_id);

    if (pos_max < 0 || pos_max >= (llama_pos) cells.size()) {
        return 0;
    }

    // the banded op aligns Q to the tail of K: the ubatch must be that monotonic tail, else dense bias
    if ((uint32_t) pos_max + 1 < ubatch.n_tokens) {
        return 0;
    }
    const llama_pos pos_start = pos_max + 1 - ubatch.n_tokens;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != pos_start + (llama_pos) i ||
            ubatch.n_seq_id[i] < 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq_id) {
            return 0;
        }
    }

    // the sequence must be one run of cells c0 + pos, pos = 0..pos_max; the cells before c0 hold other sequences
    // (several slots in a unified cache) and are masked, so the distances stay cell differences
    uint32_t c0 = 0;
    while (c0 < cells.size() && (cells.is_empty(c0) || !cells.seq_has(c0, seq_id))) {
        ++c0;
    }
    if ((uint64_t) c0 + pos_max + 1 > cells.size()) {
        return 0;
    }
    for (llama_pos pos = 0; pos <= pos_max; ++pos) {
        const uint32_t i = c0 + pos;
        if (cells.is_empty(i) || cells.pos_get(i) != pos || !cells.seq_has(i, seq_id)) {
            return 0;
        }
    }

    return c0 + pos_max + 1;
}

uint32_t llama_kv_cache::get_n_kv_pos_sorted(const slot_info & sinfo, const llama_ubatch & ubatch, std::vector<int32_t> & order) const {
    order.clear();
    if (sinfo.n_stream() != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0 ||
        ubatch.pos == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.seq_id == nullptr || ubatch.seq_id[0] == nullptr) {
        return 0;
    }

    const llama_seq_id seq_id = ubatch.seq_id[0][0];
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }

    const uint32_t stream = seq_to_stream[seq_id];
    if (sinfo.strm[0] < 0 || (uint32_t) sinfo.strm[0] != stream || stream >= v_cells.size()) {
        return 0;
    }

    const auto & cells = v_cells[stream];
    const llama_pos pos_max = cells.seq_pos_max(seq_id);
    if (pos_max < 0 || (uint32_t) pos_max + 1 < ubatch.n_tokens) {
        return 0;
    }

    // the ubatch must be the monotonic tail of the sequence
    const llama_pos pos_start = pos_max + 1 - ubatch.n_tokens;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != pos_start + (llama_pos) i ||
            ubatch.n_seq_id[i] < 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq_id) {
            return 0;
        }
    }

    llama_pos pos_lo = pos_max;
    uint32_t  n_seq  = 0;
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            pos_lo = std::min(pos_lo, cells.pos_get(i));
            ++n_seq;
        }
    }
    const uint32_t n = (uint32_t) (pos_max - pos_lo + 1);
    if (n != n_seq) {
        return 0; // a gap, or a position held twice
    }

    order.assign(n, -1);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            int32_t & slot = order[cells.pos_get(i) - pos_lo];
            if (slot >= 0) {
                order.clear();
                return 0;
            }
            slot = (int32_t) i;
        }
    }

    return n;
}
