// fork: pause, resume, interject and the GPU lease
// Included by server-context.cpp inside struct server_context_impl, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

    // a paused or resumed event on the stream of the slot, see PLAN-gpu-lease.md section 2.1
    void send_control_event(server_slot & slot, const char * event, const char * source) {
        const auto rt = slot.task->params.res_type;
        if (!slot.task->params.stream || (rt != TASK_RESPONSE_TYPE_OAI_CHAT && rt != TASK_RESPONSE_TYPE_NONE)) {
            return;
        }

        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        res->control = json {
            {"event",     event},
            {"source",    source},
            {"n_decoded", slot.stats.n_gen},
        };

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.n_prompt_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = rt;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        queue_results.send(std::move(res));
    }

    // leave a pause, once neither the client nor a lease holds the slot
    void slot_unpause(server_slot & slot, bool by_lease) {
        const bool was = slot.is_paused();
        if (by_lease) {
            slot.paused_by_lease = false;
        } else {
            slot.paused        = false;
            slot.pause_pending = false;
        }
        if (was && !slot.is_paused()) {
            SLT_INF(slot, "resumed after %d tokens\n", (int) slot.stats.n_gen);
            send_control_event(slot, "resumed", by_lease ? "lease" : "client");
        }
    }

    // free VRAM as the driver's budget counts it (cudaMemGetInfo), the least of any GPU of the model. SIZE_MAX without a GPU.
    // On Windows it can read ~500 MiB higher than llama_vram_free(), which also counts NVML. See PLAN-mmproj-lazy-vram.md 7.4
    size_t vram_budget_free() const {
        size_t res = SIZE_MAX;
        for (int i = 0; ggml_backend_dev_t dev = llama_model_get_device(model_tgt, i); ++i) {
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                res = std::min(res, free);
            }
        }
        return res;
    }

    // MiB for a log line, -1 without a GPU
    static int64_t vram_mib(size_t n) {
        return n == SIZE_MAX ? -1 : (int64_t) (n / (1024*1024));
    }

    json gpu_lease_status() const {
        const auto & l = gpu_lease;
        const int64_t now = ggml_time_us();

        auto or_null = [](size_t n) { return n == SIZE_MAX ? json(nullptr) : json(n); };

        json res = {
            {"active",      l.active()},
            {"vram_free",   or_null(llama_vram_free(ctx_tgt))},
            {"budget_free", or_null(vram_budget_free())},
        };
        if (l.active()) {
            res["lease"]         = l.id;
            res["holder"]        = l.holder;
            res["bytes"]         = l.bytes;
            res["held_ms"]       = (now - l.t_grant_us) / 1000;
            res["expires_in_ms"] = std::max<int64_t>(0, (l.t_expire_us - now) / 1000);
        }
        return res;
    }

    // stop decoding and make room for `bytes` on the device, until gpu_lease_release()
    json gpu_lease_grant(const server_task::gpu_lease_req & req) {
        auto & l = gpu_lease;

        const int64_t t_start = ggml_time_us();

        l.id          = random_string().substr(0, 16);
        l.holder      = req.holder;
        l.bytes       = req.bytes;
        l.t_grant_us  = t_start;
        l.t_expire_us = t_start + req.ttl_ms * 1000;

        // every slot stops where it is: between two batches, so no decode is in flight
        int n_paused = 0;
        for (server_slot & slot : slots) {
            if (slot.is_processing() && !slot.paused_by_lease) {
                const bool was = slot.is_paused();
                slot.paused_by_lease = true;
                n_paused++;
                if (!was) {
                    send_control_event(slot, "paused", "lease");
                }
            }
        }

        const size_t vram_free_0 = llama_vram_free(ctx_tgt);

        // what the ops freed stays mapped to this process until the pools let go of it
        size_t trimmed = llama_pool_trim(ctx_tgt);
        if (ctx_dft && ctx_dft != ctx_tgt) {
            trimmed += llama_pool_trim(ctx_dft);
        }
        if (mctx) {
            mtmd_pool_trim(mctx);
        }

        // the same tenants as for an image encode, and the margin a growing KV cache keeps
        const size_t room = req.bytes + (size_t) params_base.kv_spill_margin * 1024 * 1024;

        l.aside = std::make_unique<vram_step_aside>(ctx_tgt, ctx_dft);
        l.aside->release(room, room);
        l.dft_spilled = ctx_dft && ctx_dft != ctx_tgt && llama_kv_spill(ctx_dft, room);

        // a spill reserves the graph again
        trimmed += llama_pool_trim(ctx_tgt);

        // the weights are the last to go: they cost a copy out and back, and host memory of their size
        if (req.weights && params_base.gpu_lease_weights && std::min(llama_vram_free(ctx_tgt), vram_budget_free()) < req.bytes) {
            l.weights = llama_weights_evict(ctx_tgt);
            if (ctx_dft && ctx_dft != ctx_tgt) {
                l.weights += llama_weights_evict(ctx_dft);
            }
        }

        const size_t vram_free = llama_vram_free(ctx_tgt);
        const size_t budget    = vram_budget_free();
        const size_t freed     = vram_free != SIZE_MAX && vram_free > vram_free_0 ? vram_free - vram_free_0 : 0;
        // the two counts disagree by hundreds of MiB on Windows, either way round
        const bool   partial   = vram_free == SIZE_MAX || std::min(vram_free, budget) < req.bytes;

        const int64_t took_ms = (ggml_time_us() - t_start) / 1000;

        SRV_INF("gpu lease %s granted to '%s': %zu MiB asked for, free %" PRId64 " -> %" PRId64 " MiB (budget %" PRId64 " MiB)%s, %d slots paused, pools trimmed %zu MiB%s%s%s, took %" PRId64 " ms, ttl %" PRId64 " ms\n",
                l.id.c_str(), l.holder.c_str(), req.bytes / (1024*1024), vram_mib(vram_free_0), vram_mib(vram_free), vram_mib(budget),
                partial ? ", PARTIAL" : "", n_paused, trimmed / (1024*1024),
                l.aside->n_hot_room >= 0 ? string_format(", hot store at %d slots", l.aside->n_hot_room).c_str() : "",
                l.aside->kv_spilled || l.dft_spilled ? ", KV cache moved out" : "",
                l.weights > 0 ? string_format(", %zu MiB of weights moved out", l.weights / (1024*1024)).c_str() : "",
                took_ms, req.ttl_ms);

        json res = gpu_lease_status();
        res["freed"]   = freed;
        res["partial"] = partial;
        res["weights"] = l.weights;
        res["took_ms"] = took_ms;
        return res;
    }

    // take the room back and let the slots go on, in the reverse order of gpu_lease_grant()
    json gpu_lease_release(const char * why) {
        auto & l = gpu_lease;
        GGML_ASSERT(l.active());

        const int64_t t_start = ggml_time_us();
        const int64_t held_ms = (t_start - l.t_grant_us) / 1000;

        // first of all, nothing works without them. A holder that did not let go in time is waited for
        if (l.weights > 0) {
            for (int i = 0; !llama_weights_restore(ctx_tgt, 10000) || (ctx_dft && ctx_dft != ctx_tgt && !llama_weights_restore(ctx_dft, 10000)); i++) {
                SRV_ERR("the weights do not fit back on the device after the lease of '%s', still waiting\n", l.holder.c_str());
                if (i >= 11) {
                    GGML_ABORT("the device memory lent to '%s' did not come back in two minutes", l.holder.c_str());
                }
            }
        }

        if (l.dft_spilled) {
            llama_kv_unspill(ctx_dft, true);
        }
        l.aside->restore();

        const std::string id     = l.id;
        const std::string holder = l.holder;
        const std::string moved  = l.aside->moved();

        l = {};

        // a slot the client paused itself stays paused; an interjection that came meanwhile acts now
        for (server_slot & slot : slots) {
            if (slot.paused_by_lease) {
                slot_unpause(slot, true);
            }
        }

        // the completions that came during the lease
        queue_tasks.pop_deferred_tasks(-1);

        const int64_t took_ms = (ggml_time_us() - t_start) / 1000;

        SRV_INF("gpu lease %s of '%s' %s after %" PRId64 " ms%s, free %" PRId64 " MiB, took %" PRId64 " ms\n",
                id.c_str(), holder.c_str(), why, held_ms, moved.c_str(), vram_mib(llama_vram_free(ctx_tgt)), took_ms);

        json res = gpu_lease_status();
        res["released"] = id;
        res["held_ms"]  = held_ms;
        res["took_ms"]  = took_ms;
        return res;
    }

    void handle_gpu_lease(const server_task & task) {
        const auto & req = task.gpu_lease;
        auto & l = gpu_lease;

        json data;
        switch (req.op) {
            case server_task::gpu_lease_req::GRANT:
                if (l.active()) {
                    send_error(task, string_format("the GPU is lent to '%s' (lease %s) for %" PRId64 " ms more",
                            l.holder.c_str(), l.id.c_str(), std::max<int64_t>(0, (l.t_expire_us - ggml_time_us()) / 1000)), ERROR_TYPE_CONFLICT);
                    return;
                }
                data = gpu_lease_grant(req);
                break;
            case server_task::gpu_lease_req::RENEW:
                if (!l.active() || l.id != req.id) {
                    send_error(task, "no such lease, it may have expired", ERROR_TYPE_NOT_FOUND);
                    return;
                }
                l.t_expire_us = ggml_time_us() + req.ttl_ms * 1000;
                data = gpu_lease_status();
                break;
            case server_task::gpu_lease_req::RELEASE:
                if (!l.active() || l.id != req.id) {
                    send_error(task, "no such lease, it may have expired", ERROR_TYPE_NOT_FOUND);
                    return;
                }
                data = gpu_lease_release("released");
                break;
            case server_task::gpu_lease_req::STATUS:
                data = gpu_lease_status();
                break;
        }

        auto res = std::make_unique<server_task_result_gpu_lease>();
        res->id   = task.id;
        res->data = std::move(data);
        queue_results.send(std::move(res));
    }

    // a holder that crashed cannot park the model for longer than its TTL
    void gpu_lease_check_expiry() {
        if (gpu_lease.active() && ggml_time_us() >= gpu_lease.t_expire_us) {
            SRV_WRN("gpu lease %s of '%s' expired, taking the GPU back\n", gpu_lease.id.c_str(), gpu_lease.holder.c_str());
            gpu_lease_release("expired");
        }
    }

    // pause, resume and interject on a completion, see PLAN-gpu-lease.md section 2.1.
    // A hydra request has a slot per head: pause and resume act on all of them
    void handle_generation_control(const server_task & task, server_task_result_control & res) {
        std::vector<server_slot *> targets;
        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == task.params.control_cmpl_id) {
                if (slot.rt || slot.audio_stream || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
                    res.success = false;
                    res.message = "pause, resume and interject act on a text completion only";
                    return;
                }
                targets.push_back(&slot);
            }
        }

        switch (task.params.control_action) {
            case SERVER_CONTROL_ACTION_PAUSE:
                for (server_slot * slot : targets) {
                    if (slot->paused) {
                        continue;
                    }
                    // held by a lease at a clean point: the pause holds from now, and the release does not resume
                    if (slot->paused_by_lease && slot->state == SLOT_STATE_GENERATING && slot->spec_draft.empty()) {
                        slot->paused = true;
                        send_control_event(*slot, "paused", "client");
                        continue;
                    }
                    slot->pause_pending = true;
                }
                break;
            case SERVER_CONTROL_ACTION_RESUME:
                for (server_slot * slot : targets) {
                    slot_unpause(*slot, false);
                }
                break;
            case SERVER_CONTROL_ACTION_INTERJECT:
                {
                    if (targets.size() != 1) {
                        res.success = false;
                        res.message = string_format("interject acts on one reply, this request has %zu", targets.size());
                        return;
                    }
                    if (!guard_tmpl.ok) {
                        res.success = false;
                        res.message = "interject needs a chat template that renders a system message after an assistant message, see PLAN-loop-guard.md";
                        return;
                    }
                    if (task.params.control_text.empty()) {
                        res.success = false;
                        res.message = "interject needs a text";
                        return;
                    }

                    server_slot & slot = *targets[0];

                    // the note is framed by the phase, and only the budget sampler knows when the reply is in its thinking
                    const auto & sp = slot.task->params.sampling;
                    const bool phase_known = sp.reasoning_budget_start.empty() || sp.reasoning_control || sp.reasoning_budget_tokens >= 0 || sp.grammar_lazy;
                    if (slot.task->params.guard_thinking && !phase_known) {
                        res.success = false;
                        res.message = "interject on a reply that may think needs \"reasoning_control\": true in the request, or --loop-guard log";
                        return;
                    }
                    if (slot.guard.reflecting) {
                        res.success = false;
                        res.message = "the loop guard is reflecting on this reply, try again";
                        return;
                    }

                    auto & g = slot.guard;
                    g.interject    = true;
                    g.trip_pending = true;
                    g.n_wait       = 0;
                    g.note         = task.params.control_text;

                    SLT_INF(slot, "interjection armed after %d tokens\n", (int) slot.stats.n_gen);

                    slot_unpause(slot, false);
                } break;
            default:
                GGML_ABORT("not a generation control action");
        }

        res.success = true;
    }
