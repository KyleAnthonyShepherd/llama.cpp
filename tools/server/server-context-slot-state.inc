// fork: slot state capture and restore, RAM slot store
// Included by server-context.cpp inside struct server_context_impl, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

    // grow the KV cache so that a restored state fits. Under --ctx-max the cache shrinks back
    // between requests (see maybe_shrink_for_request), so it is easily smaller than a state
    // saved earlier. The next request shrinks it again to what that request needs.
    // n_tokens = 0 means the size of the state is not known yet, so grow all the way
    bool maybe_grow_for_restore(server_slot & slot, int32_t n_tokens) {
        if (params_base.n_ctx_max == 0) {
            return false;
        }

        const int32_t n_ctx_cur = llama_n_ctx_seq(ctx_tgt);

        // +1 for the cell the first sampled token lands in
        const int32_t n_target = n_tokens > 0 ? std::min(n_tokens + 1, params_base.n_ctx_max) : params_base.n_ctx_max;

        if (n_target <= n_ctx_cur) {
            return false;
        }

        // the restore replaces the whole sequence anyway, and resize() refuses while any cell
        // is still live
        slot.mem.seq_rm(slot.id, -1, -1);
        slot.prompt.clear();

        const int64_t t_start = ggml_time_us();

        const int32_t ret = llama_set_n_ctx(ctx_tgt, (uint32_t) n_target);
        if (ret != 0) {
            SLT_WRN(slot, "failed to grow the KV cache for a restore (ret = %d, target = %d) - keeping n_ctx = %d\n", ret, n_target, n_ctx_cur);

            return false;
        }

        refresh_n_ctx();

        SLT_INF(slot, "grew KV cache for a restore: n_ctx %d -> %d in %.1f ms\n", n_ctx_cur, llama_n_ctx_seq(ctx_tgt), (ggml_time_us() - t_start) / 1e3);

        return true;
    }

    // copy the whole state of the slot (target and draft context, tokens, checkpoints) to host memory
    bool slot_state_capture(const server_slot & slot, server_prompt_cache_state & state, std::string & err) const {
        const bool has_dft = ctx_dft && ctx_dft != ctx_tgt;

        common_speculative_flush(spec.get(), slot.id);

        const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t size_dft = has_dft ? llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        try {
            state.data.main.resize(size_tgt);
            state.data.drft.resize(size_dft);
        } catch (const std::bad_alloc & e) {
            err = string_format("failed to allocate %.3f MiB for the slot state: %s", (size_tgt + size_dft) / (1024.0 * 1024.0), e.what());

            return false;
        }

        llama_state_seq_get_data_ext(ctx_tgt, state.data.main.data(), size_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (has_dft) {
            llama_state_seq_get_data_ext(ctx_dft, state.data.drft.data(), size_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }

        state.prompt = slot.prompt.clone();

        return true;
    }

    // write a captured state back into the slot. On failure the slot is empty
    bool slot_state_restore(server_slot & slot, const server_prompt_cache_state & state, std::string & err) {
        const auto & data = state.data;

        {
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.main.data(), data.main.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (n != data.main.size()) {
                slot.prompt.clear(); // the KV cache may already be invalidated
                err = "unable to restore slot, no available space in KV cache";

                return false;
            }
        }

        if (!data.drft.empty()) {
            GGML_ASSERT(ctx_dft);

            const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.drft.data(), data.drft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (n != data.drft.size()) {
                slot.prompt.clear();
                err = "unable to restore the draft state of the slot";

                return false;
            }
        }

        slot.prompt = state.prompt.clone();

        return true;
    }

    // save the slot state (target and draft) into the RAM store under `name`, overwriting any
    // entry with the same name. Returns the number of bytes stored, or 0 with `err` set
    size_t ram_store_save(const server_slot & slot, const std::string & name, std::string & err) {
        const bool has_dft = ctx_dft && ctx_dft != ctx_tgt;

        const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t size_dft = has_dft ? llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        size_t size_ckpt = 0;
        for (const auto & ckpt : slot.prompt.checkpoints) {
            size_ckpt += ckpt->size();
        }

        const size_t size_new = size_tgt + size_dft + size_ckpt;

        if (ram_store.limit > 0) {
            // an entry under the same name is replaced, so its bytes are not counted twice
            size_t size_cur = ram_store.size();

            const auto it = ram_store.states.find(name);
            if (it != ram_store.states.end()) {
                size_cur -= it->second.size();
            }

            if (size_cur + size_new > ram_store.limit) {
                err = string_format(
                        "RAM slot store is full: this state needs %.3f MiB and %.3f MiB of the %.3f MiB limit are in use. "
                        "Drop a state with action=drop, or save this one with \"store\": \"disk\"",
                        size_new / (1024.0 * 1024.0), size_cur / (1024.0 * 1024.0), ram_store.limit / (1024.0 * 1024.0));

                return 0;
            }
        }

        server_prompt_cache_state state;

        if (!slot_state_capture(slot, state, err)) {
            return 0;
        }

        ram_store.states.insert_or_assign(name, std::move(state));

        return size_new;
    }

    // restore a named RAM state into the slot. Returns the number of bytes read, or 0 with `err` set
    size_t ram_store_restore(server_slot & slot, const std::string & name, std::string & err) {
        const auto it = ram_store.states.find(name);
        if (it == ram_store.states.end()) {
            err = string_format("no RAM slot state named '%s'", name.c_str());

            return 0;
        }

        maybe_grow_for_restore(slot, (int32_t) it->second.prompt.tokens.size());

        if (!slot_state_restore(slot, it->second, err)) {
            return 0;
        }

        return it->second.size();
    }
