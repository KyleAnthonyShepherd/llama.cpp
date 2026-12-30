// fork: KV cache growth and shrink (--ctx-max)
// Included by server-context.cpp inside struct server_context_impl, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

    // keep the server's own n_ctx bookkeeping in sync with the underlying context - needed
    // after any growth, whether triggered proactively (maybe_grow_for_request()) or
    // transparently inside llama_decode() itself (see llama_context_params::n_ctx_max)
    void refresh_n_ctx() {
        const int32_t n_ctx_seq_now = llama_n_ctx_seq(ctx_tgt);

        n_ctx = llama_n_ctx(ctx_tgt);

        for (auto & slot : slots) {
            slot.n_ctx = n_ctx_seq_now;
        }

        // keep MTP's side context in lockstep: it needs to track roughly the same
        // position range as ctx_tgt (begin() compares its own KV position against the
        // prompt length - see NOTES.md's Part 1 discovery item 10). ctx_dft is a
        // completely separate llama_context/memory object for the qwen35(moe) family
        // (the target model this is written for), so resizing ctx_tgt never resizes it on
        // its own. For architectures where the draft shares ctx_tgt's memory instead
        // (e.g. gemma4's is_mem_shared mode), resize() already refuses to touch a cache
        // that shares cells with another (Phase 2's [TAG_KV_CACHE_SHARE_CELLS] guard),
        // so this is a harmless no-op there (resizing ctx_tgt's memory already covers it).
        if (ctx_dft && ctx_dft != ctx_tgt) {
            const int32_t n_ctx_seq_dft = llama_n_ctx_seq(ctx_dft);

            if (n_ctx_seq_dft != n_ctx_seq_now) {
                // the draft owns no expert hot store - ctx_tgt holds it, and on a growing
                // context it has usually just taken everything the device had free. The draft
                // has nothing of its own to give, so ask ctx_tgt to make the room for it
                const size_t need = llama_resize_peak_bytes(ctx_dft, (uint32_t) n_ctx_seq_now);
                if (need > 0) {
                    llama_expert_hotstore_free_bytes(ctx_tgt, need);
                }

                const int32_t ret = llama_set_n_ctx(ctx_dft, (uint32_t) n_ctx_seq_now);

                if (ret == 0) {
                    SRV_INF("resized MTP draft context in lockstep: n_ctx %d -> %d\n",
                            n_ctx_seq_dft, llama_n_ctx_seq(ctx_dft));
                } else {
                    // note: this also fires (harmlessly) for architectures where the draft
                    // shares ctx_tgt's memory instead of owning its own (e.g. gemma4's
                    // is_mem_shared mode) - resize() refuses to touch a shared cache, but
                    // resizing ctx_tgt's memory already covers it in that case, so there's
                    // nothing actually wrong; the return code doesn't distinguish that from
                    // a real allocation failure, so this stays a warning either way
                    SRV_WRN("failed to resize MTP draft context in lockstep (ret = %d)\n", ret);

                    // the two have to track the same position range, so a draft that cannot
                    // follow takes the target back down with it - generation then stops at the
                    // old context limit instead of failing the next draft decode outright
                    if (llama_set_n_ctx(ctx_tgt, (uint32_t) n_ctx_seq_dft) == 0) {
                        n_ctx = llama_n_ctx(ctx_tgt);

                        for (auto & slot : slots) {
                            slot.n_ctx = llama_n_ctx_seq(ctx_tgt);
                        }

                        SRV_WRN("took the target context back to n_ctx = %d to stay in lockstep\n",
                                llama_n_ctx_seq(ctx_tgt));
                    }
                }
            }
        }

        // both contexts have settled at the new size now. The draft released its own KV on
        // the way down, which ctx_tgt's own refit could not see yet, so ask again for what
        // is free - otherwise the hot store stays a slot or two short of what fits
        const int32_t n_hot = llama_expert_hotstore_refit(ctx_tgt);
        if (n_hot >= 0) {
            SRV_DBG("expert hot store holds %d slots after the resize\n", n_hot);
        }
    }

    // the size the cache should settle at for this request: the prompt plus a fixed slice of
    // generation headroom. n_predict is a ceiling a client picks rather than an estimate of
    // what it will use, so it caps the headroom but never sets it - sizing to it reserves
    // cells the request almost never touches, and under -ehs those cells come straight out
    // of the expert hot store. Generation that outruns the headroom grows reactively in
    // maybe_grow_mid_generation(), which costs one resize per headroom worth of tokens
    int32_t n_ctx_want_for_request(const server_slot & slot) const {
        // -1 is "generate until something else stops it", so only the ceiling bounds it
        const auto n_headroom = [&](const server_task & task) {
            const int32_t n_predict = task.params.n_predict;
            const int32_t n_gen_max = n_predict >= 0 ? n_predict : params_base.n_ctx_max;
            // at least one cell, also for n_predict = 0 (a prompt that is only cached): a prompt that fills the cache
            // to its last cell is refused before it is processed. The cache size is a multiple of 256, so without
            // this cell a prompt of e.g. 8192 tokens grew the cache to 8192 and then did not fit it
            return std::max(1, std::min(n_gen_max, params_base.n_ctx_grow_headroom));
        };

        // the heads of a hydra share one unified pool: the root once, then every head's tail and headroom. Sized
        // for this head alone, the heads' first image group did not fit, and the growth inside llama_decode()
        // then asked for 1.5x the cache, whose compute buffers did not fit a 6 GB card at a 99k root
        // The root sizes the same pool: its heads are launched (waiting) before it prefills, so it can grow - or
        // shrink, after a larger root - once for the whole hydra
        const bool is_root = slot.task->hydra && !slot.task->is_child();
        if (params_base.kv_unified && ((slot.task->hydra && slot.task->is_child() && slot.task->hydra_n_root > 0) || is_root)) {
            const int   id_hydra = is_root ? slot.task->id : slot.task->id_parent;
            const int32_t n_root = is_root ? slot.task->n_tokens() : slot.task->hydra_n_root;

            int64_t n_pool = n_root;
            for (const auto & other : slots) {
                if (other.task && other.task->hydra && other.task->is_child() && other.task->id_parent == id_hydra) {
                    n_pool += other.task->n_tokens() - n_root + n_headroom(*other.task);
                }
            }
            return (int32_t) std::min<int64_t>(n_pool, params_base.n_ctx_max);
        }

        int32_t n_needed = slot.task->n_tokens() + n_headroom(*slot.task);

        // nothing past the context budget is ever processed, so do not size the cache for it
        // (+1 for the cell the last sampled token lands in)
        if (slot.task->params.n_ctx_limit > 0) {
            n_needed = std::min(n_needed, slot.task->params.n_ctx_limit + 1);
        }

        return std::min(n_needed, params_base.n_ctx_max);
    }

    // grow the KV cache once, right before prefill, to what this request is expected to use. false: the request
    // cannot run and err holds why (the caller sends it); a growth that only fails leaves the size check to the caller
    bool maybe_grow_for_request(const server_slot & slot, std::string & err) {
        if (params_base.n_ctx_max == 0) {
            return true;
        }

        const int32_t n_ctx_cur = llama_n_ctx_seq(ctx_tgt);
        if (n_ctx_cur >= params_base.n_ctx_max) {
            return true; // already at the ceiling
        }

        const int32_t n_target = n_ctx_want_for_request(slot);

        if (n_target <= n_ctx_cur) {
            return true;
        }

        const int64_t t_start = ggml_time_us();

        // the target, then the MTP draft in lockstep (refresh_n_ctx). A draft that cannot follow takes the target
        // back down, so the growth only counts when the target is still at the new size afterwards
        const auto grow = [&]() {
            if (llama_set_n_ctx(ctx_tgt, (uint32_t) n_target) != 0) {
                return false;
            }
            refresh_n_ctx();
            return (int64_t) llama_n_ctx_seq(ctx_tgt) >= n_target;
        };

        bool grown = grow();

        // The heads' recurrent state cells stay on the device from the last hydra, or from this hydra's launch, and
        // hold nothing until a head starts its tail. On a 6 GB card they can be the margin a long root's growth is
        // missing (2026-12-03: 5 cells held, the draft's compute buffers for a 106k root failed by 353 MiB, and the
        // growth went through once the cells were down to 2). Give them back for the growth; take them again only
        // for heads that are waiting
        const uint32_t n_cells = llama_seq_cells(ctx_tgt);
        if (!grown && n_cells > (uint32_t) params_base.n_parallel) {
            bool heads_idle    = true; // no head holds a state
            int  heads_waiting = 0;    // heads of this slot's hydra, launched but not started
            for (const auto & other : slots) {
                if (!other.is_head || !other.is_processing()) {
                    continue;
                }
                if (other.task && other.task->id_parent == slot.task->id && other.state == SLOT_STATE_WAIT_OTHER) {
                    heads_waiting++;
                } else {
                    heads_idle = false;
                }
            }

            if (heads_idle) {
                llama_seq_reserve(ctx_tgt, params_base.n_parallel);
                grown = grow();

                const bool cells_back = heads_waiting == 0 || llama_seq_reserve(ctx_tgt, n_cells);

                SLT_WRN(slot, "growth to %d cells %s after giving back %u heads' state cells%s\n", n_target,
                        grown ? "succeeded" : "failed again", n_cells - params_base.n_parallel,
                        heads_waiting == 0 ? "" : cells_back ? ", took them back for the waiting heads" : ", could NOT take them back");

                if (!cells_back) {
                    err = string_format("hydra: not enough device memory for the states of %d heads at a context of %d "
                            "tokens, send fewer heads", heads_waiting, llama_n_ctx_seq(ctx_tgt));
                    return false;
                }
            }
        }

        if (grown) {
            SLT_INF(slot, "grew KV cache ahead of prefill: n_ctx %d -> %d in %.1f ms (prompt = %d tokens, n_predict = %d)\n",
                    n_ctx_cur, llama_n_ctx_seq(ctx_tgt), (ggml_time_us() - t_start) / 1e3, slot.task->n_tokens(), slot.task->params.n_predict);
        } else {
            SLT_WRN(slot, "failed to grow KV cache ahead of prefill (n_ctx %d, target = %d) - request may hit the context limit\n",
                    llama_n_ctx_seq(ctx_tgt), n_target);
        }

        return true;
    }

    // hand KV cells back when a request needs far less room than the cache is holding -
    // the mirror of maybe_grow_for_request(). Without it the cache stays at the session
    // high-water mark for the life of the server, which is wrong for an agent loop that
    // fills the context, writes a handoff file, then starts a fresh instance from a short
    // prompt. Must run after the cache-reuse logic settled n_past: only the cells the
    // request actually keeps may survive the resize.
    void maybe_shrink_for_request(server_slot & slot) {
        if (params_base.n_ctx_max == 0) {
            return;
        }

        // the pool of a unified cache also holds the other running slots (e.g. the heads of a hydra). The heads of
        // this slot's own hydra that wait for the root hold no cells yet, and the root's target counts their tails:
        // without this exception a hydra root never shrank, and one long root kept every later hydra at its size
        // (2026-12-03: 108,800 cells for 10k roots, a few hot store slots and ~3 tok/s less per head)
        for (const auto & other : slots) {
            if (other.id == slot.id || !other.is_processing()) {
                continue;
            }
            const bool own_waiting_head = slot.task->hydra && other.task && other.task->id_parent == slot.task->id &&
                    other.state == SLOT_STATE_WAIT_OTHER;
            if (!own_waiting_head) {
                return;
            }
        }

        const int32_t n_ctx_cur = llama_n_ctx_seq(ctx_tgt);

        // the same target the grow path uses, so the two can never disagree and oscillate.
        // Never below the size the server launched with, and never so tight that there is
        // no room left to sample into
        int32_t n_target = n_ctx_want_for_request(slot);

        n_target = std::max({ n_target, params_base.n_ctx, slot.task->n_tokens() + 1 });
        n_target = std::min(n_target, params_base.n_ctx_max);

        // hysteresis: a resize copies the whole KV cache, so only pay for it when it hands
        // back a real share of what is allocated
        if (n_target > n_ctx_cur / 2) {
            // a shrink would also bring KV layers back from host memory, so try that alone
            if (llama_kv_unspill(ctx_tgt, false)) {
                SLT_INF(slot, "%s", "moved KV cache layers back to the GPU ahead of prefill\n");
            }
            return;
        }

        // drop the cells above the reused prefix now - the resize refuses while any of them
        // is still live, and prefill discards them anyway (the same seq_rm call, below)
        slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

        const int64_t t_start = ggml_time_us();

        const int32_t ret = llama_set_n_ctx(ctx_tgt, (uint32_t) n_target);
        if (ret == 0) {
            refresh_n_ctx();

            SLT_INF(slot, "shrank KV cache ahead of prefill: n_ctx %d -> %d in %.1f ms (prompt = %d tokens, reused = %d)\n",
                    n_ctx_cur, llama_n_ctx_seq(ctx_tgt), (ggml_time_us() - t_start) / 1e3, slot.task->n_tokens(), slot.prompt.n_tokens());
        } else {
            SLT_WRN(slot, "failed to shrink KV cache ahead of prefill (ret = %d, target = %d) - keeping n_ctx = %d\n",
                    ret, n_target, n_ctx_cur);
        }
    }

    // try to grow before running out of room mid-generation (e.g. an open-ended
    // n_predict = -1 request that organically outgrows what maybe_grow_for_request()
    // sized at prompt time). This must happen here, in process_token()'s "are we about
    // to run out of context" check - not just inside llama_decode()'s own reactive
    // auto-grow hook - because if that check decides to stop generation
    // (has_next_token = false), llama_decode() is never called again for this slot, so
    // its hook never gets a chance to run. Stepped by ctx_grow_factor (unlike
    // maybe_grow_for_request()'s exact-fit sizing), matching the same formula the
    // in-decode() hook uses, since this is the same "reactive, don't know how much more
    // is coming" situation, just relocated to a place that actually executes.
    void maybe_grow_mid_generation(server_slot & slot) {
        if (params_base.n_ctx_max == 0) {
            return;
        }

        const int32_t n_ctx_cur = llama_n_ctx_seq(ctx_tgt);
        if (n_ctx_cur >= params_base.n_ctx_max) {
            return; // already at the ceiling
        }

        // grow when the next token no longer fits - the same boundary the caller in
        // process_token() triggers on (n_tokens + 1 >= n_ctx). With <= here the hook
        // was a no-op at exactly that boundary and generation truncated at n_ctx
        const int32_t n_needed = slot.prompt.n_tokens() + 1;
        if (n_needed < n_ctx_cur) {
            return;
        }

        // step by a fixed headroom rather than a multiple of the current size: at a large
        // n_ctx the multiple asks for hundreds of MiB at once, while the cost of a resize is
        // roughly flat once -ehs has to give slots back. 0 keeps the old factor stepping
        const int32_t n_step = params_base.n_ctx_grow_headroom > 0
            ? n_needed + params_base.n_ctx_grow_headroom
            : (int32_t) (n_ctx_cur * params_base.ctx_grow_factor);

        const int32_t n_target = std::min(params_base.n_ctx_max, std::max(n_needed, n_step));

        const int64_t t_start = ggml_time_us();

        const int32_t ret = llama_set_n_ctx(ctx_tgt, (uint32_t) n_target);
        if (ret == 0) {
            refresh_n_ctx();

            SLT_INF(slot, "grew KV cache mid-generation: n_ctx %d -> %d in %.1f ms (n_tokens = %d)\n",
                    n_ctx_cur, llama_n_ctx_seq(ctx_tgt), (ggml_time_us() - t_start) / 1e3, slot.prompt.n_tokens());
        } else {
            SLT_WRN(slot, "failed to grow KV cache mid-generation (ret = %d, target = %d) - generation may stop/shift at the current limit\n",
                    ret, n_target);
        }
    }
