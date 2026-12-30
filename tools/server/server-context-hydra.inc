// fork: hydra heads: state cells and slots
// Included by server-context.cpp inside struct server_context_impl, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

    // A recurrent memory has state cells for the normal slots only (llama_context_params::n_seq_alloc). A hydra of
    // n_heads heads needs one more cell per head while it runs, taken from the expert hot store. The cells stay while
    // hydras keep coming and go back when another request starts (hydra_release)
    bool hydra_reserve(int n_heads) {
        // the heads of another hydra can still run
        int n_busy = 0;
        for (const auto & slot : slots) {
            n_busy += slot.is_head && slot.is_processing();
        }

        const uint32_t n_cells = llama_seq_cells(ctx_tgt);
        const uint32_t n_need  = (uint32_t) (params_base.n_parallel + n_busy + n_heads);

        // the memory of an MTP draft can count state cells too, although it holds no state (qwen4exp)
        // Its buffers grow with the sequences and it has no hot store of its own, so the target's makes room
        if (ctx_dft && ctx_dft != ctx_tgt && llama_seq_cells(ctx_dft) > 0 && llama_seq_cells(ctx_dft) < n_need) {
            bool ok = llama_seq_reserve(ctx_dft, n_need);
            for (size_t mib = 256; !ok && mib <= 1024; mib *= 2) {
                llama_expert_hotstore_free_bytes(ctx_tgt, mib*1024*1024);
                ok = llama_seq_reserve(ctx_dft, n_need);
            }
            if (!ok) {
                SRV_WRN("hydra: no state cells in the draft context for %d heads\n", n_heads);
                return false;
            }
        }

        if (n_cells == 0 || n_cells >= n_need) {
            return true;
        }

        const int64_t t_start = ggml_time_us();
        const bool ok = llama_seq_reserve(ctx_tgt, n_need);

        SRV_INF("hydra: %s state cells for %d heads, %u -> %u cells in %.1f ms, expert hot store %d slots\n",
                ok ? "made" : "FAILED to make", n_heads, n_cells, llama_seq_cells(ctx_tgt), (ggml_time_us() - t_start) / 1e3,
                llama_expert_hotstore_free_bytes(ctx_tgt, 0));

        return ok;
    }

    // A head that finished while other heads of its hydra still write gives its state cell back, so the expert hot
    // store gets the VRAM (about 2 slots of the 35B on a 6 GB card) for the heads that are left. It waits
    // HEAD_TRIM_US after the last head finished: heads that end together (crawl pages) cost one trim or none,
    // instead of a reallocation each. When no head runs, the cells stay for the next hydra (hydra_release).
    // TODO: the finished head's KV cells are the larger part (a long transcription tail is ~10k cells, 200 MiB),
    // but the unified cache holds every head's cells mixed together and only shrinks from the end, so they stay
    // until the hydra is over. Giving them back needs the cache compacted (cells moved down) while it is in use
    static constexpr int64_t HEAD_TRIM_US = 5 * 1000 * 1000;

    void hydra_trim() {
        if (t_head_done_us == 0 || ggml_time_us() - t_head_done_us < HEAD_TRIM_US) {
            return;
        }
        t_head_done_us = 0;

        int n_busy = 0;
        for (const auto & slot : slots) {
            n_busy += slot.is_head && slot.is_processing();
        }

        const uint32_t n_cells = llama_seq_cells(ctx_tgt);
        const uint32_t n_want  = (uint32_t) (params_base.n_parallel + n_busy);

        if (n_busy == 0 || n_cells <= n_want) {
            return;
        }

        const int64_t t_start = ggml_time_us();
        const bool ok = llama_seq_reserve(ctx_tgt, n_want);

        SRV_INF("hydra: %s the state cells of finished heads while %d heads still write, %u -> %u cells in %.1f ms, expert hot store %d slots\n",
                ok ? "gave back" : "FAILED to give back", n_busy, n_cells, llama_seq_cells(ctx_tgt), (ggml_time_us() - t_start) / 1e3,
                llama_expert_hotstore_free_bytes(ctx_tgt, 0));
    }

    void hydra_release() {
        const uint32_t n_cells = llama_seq_cells(ctx_tgt);

        if (params_base.hydra_heads <= 0 || n_cells <= (uint32_t) params_base.n_parallel) {
            return;
        }

        for (const auto & slot : slots) {
            if (slot.is_head && slot.is_processing()) {
                return;
            }
        }

        const int64_t t_start = ggml_time_us();
        const bool ok = llama_seq_reserve(ctx_tgt, params_base.n_parallel);
        if (ctx_dft && ctx_dft != ctx_tgt && llama_seq_cells(ctx_dft) > 0) {
            llama_seq_reserve(ctx_dft, params_base.n_parallel);
        }

        SRV_INF("hydra: %s the heads' state cells, %u -> %u cells in %.1f ms\n",
                ok ? "gave back" : "FAILED to give back", n_cells, llama_seq_cells(ctx_tgt), (ggml_time_us() - t_start) / 1e3);
    }

    // the heads of slot's hydra that stand at an image chunk, or at a short text before one (with --mtmd-pack), whose
    // image has as many tokens as slot's, slot first (see process_mtmd_group). Heads with images of another size form
    // their own group when their turn comes. wait: a head of the hydra has not started its tail yet, all heads go
    // together in the next pass
    std::vector<const server_slot *> find_mtmd_group(const server_slot & slot, bool & wait) const {
        std::vector<const server_slot *> res;

        wait = false;

        const size_t n_batch = llama_n_batch(ctx_tgt);

        // n_tok: tokens of the image, n_text: text tokens before it
        const auto at_image = [&](const server_slot & s, size_t & n_tok, size_t & n_text) {
            if (s.state != SLOT_STATE_PROCESSING_PROMPT || !s.task || !s.task->hydra || !s.task->is_child()) {
                return false;
            }
            const auto & tokens = s.task->tokens;
            const size_t n_all = s.task->n_tokens();
            const size_t idx   = s.prompt.n_tokens();

            size_t i = idx;
            while (i < n_all && tokens[i] != LLAMA_TOKEN_NULL && i - idx < n_batch) {
                i++;
            }
            if (i >= n_all || tokens[i] != LLAMA_TOKEN_NULL || (i > idx && !mtmd_pack)) {
                return false;
            }
            const auto & chunk = tokens.find_chunk(i);
            if (mtmd_input_chunk_get_type(chunk.get()) != MTMD_INPUT_CHUNK_TYPE_IMAGE || mtmd_decode_use_non_causal(s.mctx, chunk.get())) {
                return false;
            }
            n_text = i - idx;
            n_tok  = mtmd_input_chunk_get_n_tokens(chunk.get());
            const int32_t n_ctx_limit = s.task->params.n_ctx_limit;
            return n_text + n_tok <= n_batch && (n_ctx_limit <= 0 || i + n_tok <= (size_t) n_ctx_limit);
        };

        size_t n0 = 0;
        size_t t0 = 0;
        if (!at_image(slot, n0, t0)) {
            return res;
        }

        for (const auto & other : slots) {
            if (other.id != slot.id && other.task && other.task->id_parent == slot.task->id_parent &&
                    (other.state == SLOT_STATE_STARTED || other.state == SLOT_STATE_WAIT_OTHER)) {
                wait = true;
                return res;
            }
        }

        res.push_back(&slot);

        std::string other_sizes;
        for (const auto & other : slots) {
            size_t n = 0;
            size_t t = 0;
            if (other.id == slot.id || !other.task || other.task->id_parent != slot.task->id_parent || !at_image(other, n, t) ||
                    !are_lora_equal(slot.lora, other.lora)) {
                continue;
            }
            if (n == n0) {
                res.push_back(&other);
            } else {
                other_sizes += string_format(" %d:%zu", other.id, n);
            }
        }

        if (!other_sizes.empty()) {
            SLT_INF(slot, "hydra image group: %zu heads at %zu tokens, other sizes (slot:tokens)%s go in their own groups\n",
                    res.size(), n0, other_sizes.c_str());
        }

        return res;
    }
