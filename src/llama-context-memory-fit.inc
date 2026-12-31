// fork: KV growth and spill, seq_reserve, the expert hot store, the weight tier and the adaptive ubatch
// Included by llama-context.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of llama-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

// where the device memory is when a resize could not get what it wanted: without it a failure only names
// the buffer that did not fit, not what holds the rest (2026-12-03, a 106k root on a 6 GB card)
static void llama_log_vram_breakdown(const llama_context & ctx, const char * what, size_t hot_bytes, int hot_slots,
        uint32_t n_seq_cells, size_t vram_free) {
    size_t model = 0, context = 0, compute = 0, host_context = 0;

    for (const auto & [buft, data] : ctx.memory_breakdown()) {
        if (ggml_backend_buft_is_host(buft)) {
            host_context += data.context;
            continue;
        }
        model   += data.model;
        context += data.context;
        compute += data.compute;
    }

    LLAMA_LOG_WARN("%s: device memory: free %zu MiB | model %zu MiB, KV + state cells %zu MiB (%u state cells; "
            "%zu MiB of cache in host memory), compute %zu MiB, expert hot store %zu MiB (%d slots)\n",
            what, vram_free >> 20, model >> 20, context >> 20, n_seq_cells, host_context >> 20, compute >> 20,
            hot_bytes >> 20, hot_slots);
}

int32_t llama_context::set_n_ctx(uint32_t n_ctx_new) {
    n_ctx_new = GGML_PAD(n_ctx_new, 256);

    if (n_ctx_new == cparams.n_ctx) {
        return 0;
    }

    if (n_ctx_new == 0) {
        LLAMA_LOG_WARN("%s: n_ctx_new must be non-zero\n", __func__);
        return -1;
    }

    if (!memory) {
        LLAMA_LOG_WARN("%s: no memory module - nothing to resize\n", __func__);
        return -1;
    }

    // recompute n_ctx_seq with the exact formula the constructor uses (this is the value
    // actually sized by create_memory(), not n_ctx itself)
    uint32_t n_ctx_seq_new = n_ctx_new;
    if (!cparams.kv_unified) {
        n_ctx_seq_new = GGML_PAD(n_ctx_new / cparams.n_seq_max, 256);
        if (n_ctx_seq_new == 0) {
            LLAMA_LOG_WARN("%s: n_ctx_new (%u) is too small for n_seq_max (%u)\n", __func__, n_ctx_new, cparams.n_seq_max);
            return -1;
        }
        n_ctx_new = n_ctx_seq_new * cparams.n_seq_max;

        // the rounding above can land back on the current size
        if (n_ctx_new == cparams.n_ctx) {
            return 0;
        }
    }

    // the GPU may still read the old buffers, also from host memory
    synchronize();

    const bool is_grow = n_ctx_new > cparams.n_ctx;

    const uint32_t n_ctx_old     = cparams.n_ctx;
    const uint32_t n_ctx_seq_old = cparams.n_ctx_seq;

    // Take VRAM off the expert hot store before the cache asks for it. Asking first and
    // evicting only if the allocation fails does not work: on Windows an oversubscribed
    // cudaMalloc succeeds by placing the buffer in host memory rather than failing, so the
    // failure never arrives and the cache silently ends up across PCIe for the rest of its
    // life (see ggml_cuda_fits_in_vram()). The compute buffers are budgeted separately, below -
    // they can only be measured once the cache is at its new size.
    const size_t kv_need = is_grow ? memory->resize_peak_bytes(n_ctx_seq_new) : 0;

    // the cache keeps kv_spill_margin free and spills layers to host memory otherwise, so
    // make room for the margin too
    const size_t kv_keep = kv_need > 0 ? kv_need + model.kv_spill_margin() : 0;

    // The store that lends the VRAM: this context's own, or the target's for a draft context, as in set_n_ubatch().
    // A draft has no store of its own, so its growth used to have nothing to give back when its compute buffers did
    // not fit, and failed (2026-12-03, the MTP draft growing to a 106k root on a 6 GB card)
    llama_context * store_ctx = expert_hotstore ? this : nullptr;
    if (!store_ctx && ctx_sibling && ctx_sibling->expert_hotstore) {
        store_ctx = ctx_sibling;
    }

    // the other context's reserved graph points into the store that was just re-slotted
    const auto store_changed = [&](int hot_s_before) {
        if (store_ctx != this && store_ctx->expert_hotstore->hot_s != hot_s_before) {
            store_ctx->reserve_worst_case_graph();
        }
    };

    const auto store_shrink = [&](size_t n_bytes) {
        if (!store_ctx) {
            return false;
        }
        const int hot_s_before = store_ctx->expert_hotstore->hot_s;
        const bool res = store_ctx->shrink_expert_hotstore(n_bytes);
        store_changed(hot_s_before);
        return res;
    };

    const auto store_drop = [&](int n) {
        if (!store_ctx) {
            return false;
        }
        const int hot_s_before = store_ctx->expert_hotstore->hot_s;
        const bool res = store_ctx->drop_expert_hotstore_slots(n);
        store_changed(hot_s_before);
        return res;
    };

    const auto log_vram = [&]() {
        const auto * hs    = store_ctx ? store_ctx->expert_hotstore.get() : nullptr;
        const int    hot_s = hs ? hs->hot_s : 0;
        llama_log_vram_breakdown(*this, __func__, hs ? (size_t) hot_s * hs->bytes_per_slot_total() : 0, hot_s,
                memory->seq_cells(), vram_free());
    };

    if (kv_keep > 0) {
        store_shrink(kv_keep);
    }

    // kv_need is what the cache reports it will want, but the device does not always have
    // that much on hand the moment it is asked: a driver that has not finished returning what
    // the store just handed back reads low, and a heap fragmented by the store's own re-slot
    // can refuse a layer while the total still looks sufficient. resize() puts itself back on
    // failure, so give more slots up and ask again rather than failing the request.
    // Hold the device to what it really has free for the growth itself. This is the one place
    // that can answer a refusal - by giving expert slots back and asking again - so it is the
    // only place that asks. Everywhere else keeps the driver's own behavior: a refusal in a
    // path with no recovery is just a failure that path was never written to handle.
    ggml_backend_set_vram_strict(true);

    // relaxed once nothing is left to free. A dense model has no hot store at all, and a
    // context that cannot grow fails the request outright - worse than one that runs slower.
    bool relaxed = false;

    // Slots the retry loops below give up WITHOUT measuring. They cannot know the real
    // deficit, so they escalate and deliberately overshoot. Counted here so the refit at the
    // end of a successful growth knows there is something to reclaim - and so a growth that
    // never overshot does not pay for a re-plant it does not need.
    int dropped_blind = 0;

    for (int i = 0; !memory->resize(n_ctx_seq_new); ++i) {
        // Measure before guessing. shrink_expert_hotstore() computes the deficit against what
        // the device reports free RIGHT NOW, and the store released memory since it was last
        // called above, so that number has moved. One more measured drop usually lands on the
        // exact remainder. The blind ladder below is for when the number does not explain the
        // failure at all - fragmentation, or a sibling context mid-allocation.
        if (i == 0 && store_shrink(kv_keep)) {
            LLAMA_LOG_INFO("%s: retrying the resize to %u cells after a second measured drop\n",
                    __func__, n_ctx_seq_new);
            continue;
        }

        const int give = 1 << i;

        if (i < 4 && store_drop(give)) {
            dropped_blind += give;
            LLAMA_LOG_INFO("%s: retrying the resize to %u cells with %d fewer hot expert slots\n",
                    __func__, n_ctx_seq_new, give);
            continue;
        }

        if (!relaxed) {
            relaxed = true;

            LLAMA_LOG_WARN("%s: not enough VRAM for %u cells and nothing left to free - falling back "
                    "to host memory, expect much slower decoding at this context size\n", __func__, n_ctx_seq_new);

            ggml_backend_set_vram_strict(false);
            continue;
        }

        LLAMA_LOG_WARN("%s: memory->resize(%u) failed (unsupported memory topology or allocation failure)\n", __func__, n_ctx_seq_new);
        log_vram();

        ggml_backend_set_vram_strict(false);

        return -2;
    }

    cparams.n_ctx     = n_ctx_new;
    cparams.n_ctx_seq = n_ctx_seq_new;

    LLAMA_LOG_INFO("%s: n_ctx: %u -> %u (n_ctx_seq: %u -> %u)\n",
            __func__, n_ctx_old, n_ctx_new, n_ctx_seq_old, n_ctx_seq_new);

    // The KV cache just gave VRAM back, so take the hot store back up towards the slot
    // count it was asked for at load - the mirror of the give-back above. Before the
    // reserve below, which has to run after any store resize: a reserved graph holds
    // pointers into the store's tensors and resize() frees them.
    // Deliberately conservative - a shrink still has the compute buffers of the old,
    // larger size allocated, and a sibling context resized in lockstep afterwards has not
    // released anything yet. The caller picks the rest up via llama_expert_hotstore_refit().
    if (!is_grow) {
        refit_expert_hotstore(false);
    }

    // The compute buffers follow the context too, and at a long context they are the larger
    // half of what a growth step costs. Measure what they will want now that the cache is at
    // its new size, and make room before the reserve rather than after it fails.
    size_t compute_need = is_grow ? compute_growth_bytes() : 0;

    if (compute_need > 0) {
        store_shrink(compute_need + model.kv_spill_margin());
    }

    // the compute buffers stage host KV layers for the GPU, so the first spill makes them
    // grow; spill more layers until the margin also holds after the reserve
    while (compute_need > 0 && compute_need + model.kv_spill_margin() > vram_free() && memory->spill_layers()) {
        compute_need = compute_growth_bytes();
    }

    if (is_grow) {
        // bias to the smallest growth seen: a one-off prefill jump can need many times what a
        // mid-generation step does, and reserving for that would park slots that never come back.
        // Under-reserving only costs a re-plant, which the retry above already handles.
        // The jump to a long prompt says little about the next growth, which is one turn: count that much of it
        const uint32_t n_grow = n_ctx_new - n_ctx_old;
        const uint32_t n_turn = 4096;
        const size_t   need   = (size_t) ((double) (kv_need + compute_need) * std::min(n_grow, n_turn) / n_grow);

        ctx_grow_need = ctx_grow_need > 0 ? std::min(ctx_grow_need, need) : need;
    }

    // The large ubatch of a prompt can want more VRAM than slots and cache can give (Qwen4 at 100k cells: 1.6 GB on a
    // 6 GB card). A prompt in more passes is better than a refused one, and the next prompt tries the large size again
    const auto ubatch_smaller = [&]() {
        if (cparams.n_ubatch_gen == 0 || cparams.n_ubatch <= cparams.n_ubatch_gen) {
            return false;
        }
        n_ubatch_failed  = cparams.n_ubatch;
        cparams.n_ubatch = std::max(cparams.n_ubatch/2, cparams.n_ubatch_gen);
        memory->set_ubatch_cells(cparams.n_ubatch);
        LLAMA_LOG_WARN("set_n_ctx: no room for the compute buffers of n_ubatch = %u at n_ctx = %u, trying %u\n",
                n_ubatch_failed, cparams.n_ctx, cparams.n_ubatch);
        return true;
    };

    // A reserve that fails leaves the graph allocator holding no buffers at all, so the
    // context cannot be carried forward in that state - the next decode() would place tensors
    // against buffers that are not there. The measurement above can still be overtaken by
    // another process, so keep giving slots up until the allocator is satisfied.
    for (int i = 0; !reserve_worst_case_graph(); ++i) {
        // Nothing to measure against here - reserve_worst_case_graph() reports pass or fail
        // and no byte figure - so this one stays a guess. It escalates 1, 2, 4, 8 rather than
        // starting large: the refit at the end of this function reclaims the overshoot, but
        // only after paying for a re-plant, so a small first step is still worth having.
        const int give = 1 << i;

        if (i < 4 && store_drop(give)) {
            dropped_blind += give;
            continue;
        }

        // the KV cache is the larger and the more movable of the two, so hand its VRAM over to
        // the compute buffers before letting those fall back to host memory: a compute buffer
        // there is crossed on every graph node, a KV cache there only by the attention
        if (memory->spill_layers()) {
            LLAMA_LOG_INFO("%s: moved the KV cache to host memory to fit the compute buffers at n_ctx = %u\n",
                    __func__, n_ctx_new);
            continue;
        }

        if (ubatch_smaller()) {
            continue;
        }

        // same last resort as the cache resize above - a context that cannot reserve is no
        // context at all, so slower beats rolling the growth back
        if (!relaxed) {
            relaxed = true;

            ggml_backend_set_vram_strict(false);
            continue;
        }

        LLAMA_LOG_WARN("%s: could not reserve compute buffers at n_ctx = %u, rolling back to %u\n",
                __func__, n_ctx_new, n_ctx_old);
        log_vram();

        cparams.n_ctx     = n_ctx_old;
        cparams.n_ctx_seq = n_ctx_seq_old;

        ggml_backend_set_vram_strict(false);

        // the smaller size has to reserve, or the context is left without compute buffers: free what the
        // growth would have freed (hot store slots, then the cache's device layers) before giving up
        bool restored = memory->resize(n_ctx_seq_old);
        for (int j = 0; restored && !reserve_worst_case_graph(); ++j) {
            if (j < 4 && store_drop(1 << j)) {
                dropped_blind += 1 << j;
                continue;
            }
            if (memory->spill_layers()) {
                LLAMA_LOG_INFO("%s: moved the KV cache to host memory to restore n_ctx = %u\n", __func__, n_ctx_old);
                continue;
            }
            if (ubatch_smaller()) {
                continue;
            }
            restored = false;
        }

        if (!restored) {
            LLAMA_LOG_ERROR("%s: could not restore n_ctx = %u - the context is no longer usable\n",
                    __func__, n_ctx_old);
            log_vram();
        }

        return -2;
    }

    ggml_backend_set_vram_strict(false);

    // The retry loops above hand slots back without measuring how much that frees, so a growth
    // that needed one slot's worth can give up several. Nothing recorded the overshoot, and
    // the refit that could undo it is skipped on the growth path - so those slots stayed gone
    // until something else shrank the cache. In an agent loop the context only ever grows for
    // hours at a time, which means "never", and the store ratcheted all the way down over a
    // single iteration.
    //
    // This is the one point on a growth where asking is safe: the cache is at its new size,
    // the compute buffers are reserved, and nothing is mid-allocation, so what the device
    // reports free is honest. refit_expert_hotstore() holds ctx_grow_need back on top of its
    // own margin, so it cannot take back what the next growth is going to want.
    //
    // Gated on an overshoot having actually happened: a refit re-slots the store, which frees
    // the buffer and re-plants every slot from host. Paying that on growths that measured
    // correctly would cost more than the ratchet does.
    if (weight_tier) {
        if (!is_grow) {
            // the compute buffers only grow, a new scheduler gets them at the smaller size
            synchronize();
            pool_trim();
            expert_hotstore_resized();
            sched_need_reserve = true;
            sched_reserve();
        }
        // the compute buffers have their new size now, so the rest of the free VRAM can be used
        refit_expert_hotstore(true);
    }

    if (is_grow && dropped_blind > 0 && expert_hotstore) {
        const int hot_s_before = expert_hotstore->hot_s;

        const int hot_s_after = (int) refit_expert_hotstore(true);

        if (hot_s_after > hot_s_before) {
            LLAMA_LOG_INFO("%s: reclaimed %d of the %d hot expert slots the retries gave up (%d -> %d)\n",
                    __func__, hot_s_after - hot_s_before, dropped_blind, hot_s_before, hot_s_after);
        }
    }

    return 0;
}

// Make state cells for n sequences in a memory whose per-sequence state is allocated (recurrent), and size the compute
// buffers for that many sequences in a batch. A growth takes its VRAM from the expert hot store first, as a KV growth
// does in set_n_ctx(); a shrink gives it back. On failure the context stays as it was
bool llama_context::seq_reserve(uint32_t n) {
    if (!memory || memory->seq_cells() == 0) {
        return true;
    }

    n = std::max(1u, std::min(n, cparams.n_seq_max));

    const uint32_t n_old = memory->seq_cells();
    if (n == n_old) {
        return true;
    }

    const bool is_grow = n > n_old;

    synchronize();

    const size_t need = memory->seq_reserve_bytes(n);
    const size_t keep = need > 0 ? need + model.kv_spill_margin() : 0;

    if (keep > 0) {
        shrink_expert_hotstore(keep);
    }

    ggml_backend_set_vram_strict(true);

    bool ok = memory->seq_reserve(n);
    for (int i = 0; !ok && is_grow && i < 4 && drop_expert_hotstore_slots(1 << i); ++i) {
        ok = memory->seq_reserve(n);
    }

    // no slots left to give: the KV cache makes way, slower heads are better than a refused request
    const bool spilled = !ok && is_grow && memory->spill_layers();
    if (spilled) {
        LLAMA_LOG_WARN("%s: moved the KV cache to host memory for the state cells of %u sequences\n", __func__, n);
        kv_back_n_ctx = 0;
        ok = memory->seq_reserve(n);
    }

    if (!ok) {
        ggml_backend_set_vram_strict(false);
        if (spilled) {
            reserve_worst_case_graph();
        }
        LLAMA_LOG_WARN("%s: could not make state cells for %u sequences (%u now)\n", __func__, n, n_old);
        return false;
    }

    const size_t compute_need = is_grow ? compute_growth_bytes() : 0;
    if (compute_need > 0) {
        shrink_expert_hotstore(compute_need + model.kv_spill_margin());
    }

    ok = reserve_worst_case_graph();
    for (int i = 0; !ok && i < 4 && drop_expert_hotstore_slots(1 << i); ++i) {
        ok = reserve_worst_case_graph();
    }

    ggml_backend_set_vram_strict(false);

    if (!ok) {
        LLAMA_LOG_WARN("%s: could not reserve compute buffers for %u sequences, back to %u\n", __func__, n, n_old);

        if (!memory->seq_reserve(n_old) || !reserve_worst_case_graph()) {
            LLAMA_LOG_ERROR("%s: could not restore %u state cells - the context is no longer usable\n", __func__, n_old);
        }

        return false;
    }

    if (!is_grow) {
        refit_expert_hotstore(true);
    }

    LLAMA_LOG_INFO("%s: state cells %u -> %u, %.1f MiB of VRAM asked for\n", __func__, n_old, n, need / (1024.0*1024.0));

    return true;
}

// re-reserve the worst-case graph and invalidate the scheduler/graph-reuse caches right
// away - mirrors the tail of memory_update() (same category of change: the structure the
// scheduler caches changed under its feet). This must happen synchronously (not via the
// lazy sched_need_reserve flag some other mutators use) because set_n_ctx() can be called
// mid-decode() (the auto-grow hook), after sched_reserve() already ran once at the top of
// this decode() call - setting the flag alone would only take effect on the *next* call.
bool llama_context::reserve_worst_case_graph() {
    const auto mctx = memory->init_full();
    if (!mctx) {
        LLAMA_LOG_ERROR("%s: failed to initialize memory context after the resize\n", __func__);
        return false;
    }

    const uint32_t n_seqs         = n_seqs_reserve();
    const uint32_t n_tokens       = std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t n_outputs_max  = std::min(n_tokens, n_outputs_reserve());

    if (!graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get())) {
        // the allocator freed its old buffers on the way to failing, so the context is not
        // usable as it stands - set_n_ctx() frees VRAM and retries, then rolls back
        LLAMA_LOG_WARN("%s: failed to reserve compute buffers for n_ctx = %u\n", __func__, cparams.n_ctx);
        return false;
    }

    return true;
}

size_t llama_context::vram_free() const {
    size_t res = SIZE_MAX;

    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());

        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            res = std::min(res, llama_dev_free_vram(dev));
        }
    }

    return res;
}

// hand the KV cache's VRAM to something that needs it for a while - an image encode - and take it
// back afterwards with unspill_kv(true). Nothing moves while the device has need_bytes to spare.
bool llama_context::spill_kv(size_t need_bytes) {
    if (!memory || vram_free() >= need_bytes) {
        return false;
    }

    // the GPU may still use what goes away
    synchronize();

    if (!memory->spill_layers()) {
        return false;
    }
    kv_back_n_ctx = 0;

    reserve_worst_case_graph();

    return true;
}

bool llama_context::unspill_kv(bool force) {
    // the GPU may still read the rows of a step from the host memory that goes away
    synchronize();

    if (!memory || !memory->unspill_layers(force)) {
        return false;
    }

    // the compute buffers follow the new placement
    while (!reserve_worst_case_graph()) {
        if (!memory->spill_layers()) {
            LLAMA_LOG_ERROR("%s: could not reserve compute buffers after moving KV layers back\n", __func__);
            break;
        }
    }

    return true;
}

// VRAM to keep free next to the weights: the scratch of the CUDA backend grows during the first decodes, and WDDM pages
// VRAM out well before it is full
static constexpr size_t WEIGHT_TIER_MARGIN = 288ull*1024*1024;
// weights that made room for something temporary come back as long as this much stays free
static constexpr size_t WEIGHT_TIER_FLOOR  = 192ull*1024*1024;

bool llama_context::resize_weight_tier(int n) {
    synchronize();
    if (!weight_tier->resize(n)) {
        return false;
    }
    // the graphs have the old placement of the weights
    expert_hotstore_resized();
    return true;
}

// put as many of the streamed weights as fit into VRAM, see llama_weight_tier
void llama_context::init_weight_tier() {
    if (!model.stream_weights_auto() || model.no_alloc() || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || !backend_pf) {
        return;
    }
    if (model.weight_tier_used.exchange(true)) {
        LLAMA_LOG_WARN("%s: another context already moves the weights of this model\n", __func__);
        return;
    }

    std::vector<int> layers;
    std::vector<int> layers_pair;
    for (int il = 0; il < (int) model.layers.size(); ++il) {
        const auto & layer = model.layers[il];
        if (layer.ffn_down && (layer.ffn_down->flags & GGML_TENSOR_FLAG_STREAM)) {
            layers.push_back(il);
            if (layer.ffn_gate && layer.ffn_up && (layer.ffn_gate->flags & GGML_TENSOR_FLAG_STREAM) && (layer.ffn_up->flags & GGML_TENSOR_FLAG_STREAM)) {
                layers_pair.push_back(il);
            }
        }
    }

    // bit-reversed order: the first n of it are spread evenly for every n
    auto spread = [](const std::vector<int> & v) {
        std::vector<int> res;
        size_t n = 1;
        int    n_bits = 0;
        while (n < v.size()) {
            n *= 2;
            n_bits++;
        }
        for (size_t i = 0; i < n; ++i) {
            size_t r = 0;
            for (int b = 0; b < n_bits; ++b) {
                r |= ((i >> b) & 1) << (n_bits - 1 - b);
            }
            if (r < v.size()) {
                res.push_back(v[r]);
            }
        }
        return res;
    };

    std::vector<llama_weight_tier::weight> weights;
    for (int il : spread(layers)) {
        weights.push_back({ model.layers[il].ffn_down, il, true });
    }
    for (int il : spread(layers_pair)) {
        weights.push_back({ model.layers[il].ffn_gate, il, false });
        weights.push_back({ model.layers[il].ffn_up,   il, false });
    }

    ggml_backend_t backend_gpu = nullptr;
    for (auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == ggml_backend_get_device(backend_pf.get())) {
            backend_gpu = backend.get();
        }
    }

    for (const auto & [backend, set_n_threads] : set_n_threads_fns) {
        set_n_threads(backend, cparams.n_threads);
    }

    synchronize();
    // the token embeddings stay on the CPU
    const size_t gpu_bytes = model.size() - (model.tok_embd ? ggml_nbytes(model.tok_embd) : 0);
    weight_tier = std::make_unique<llama_weight_tier>(std::move(weights), backend_gpu, backend_cpu, gpu_bytes);

    const size_t have = vram_free();
    resize_weight_tier(weight_tier->fit(have - std::min(have, WEIGHT_TIER_MARGIN)));

    sched_need_reserve = true;
    sched_reserve();
}

int32_t llama_context::free_expert_hotstore_bytes(size_t n_bytes) {
    if (weight_tier) {
        // exactly n_bytes: the caller has its own margin and gives the VRAM back soon. Freed VRAM can show up late or in
        // coarser steps, so check what is free after each step
        const int before = weight_tier->n_resident();
        for (int i = 0; i < 4 && n_bytes > 0 && vram_free() < n_bytes; ++i) {
            const size_t held = weight_tier->bytes(weight_tier->n_resident());
            if (!resize_weight_tier(weight_tier->fit(held - std::min(held, n_bytes - vram_free())))) {
                break;
            }
        }
        if (weight_tier->n_resident() < before) {
            weight_tier_lent = std::max(weight_tier_lent, before);
        }
        return weight_tier->n_resident();
    }
    if (!expert_hotstore) {
        return -1;
    }

    shrink_expert_hotstore(n_bytes);

    // the caller counts free VRAM as vram_free() does, and the driver's own figure can read higher
    const size_t free_mem = vram_free();
    const size_t per_slot = expert_hotstore->bytes_per_slot_total();

    if (free_mem < n_bytes && per_slot > 0) {
        drop_expert_hotstore_slots((int) ((n_bytes - free_mem + per_slot - 1) / per_slot));
    }

    return expert_hotstore->hot_s;
}

// Hand VRAM back from the expert hot store until n_bytes of it are free. The store is sized
// once at load against the initial n_ctx, so a context that grows afterwards is competing with
// slots that were budgeted while the KV cache and the compute buffers were still small.
// Returns whether any slot was actually dropped - false means there was already room, or there
// was nothing to give.
bool llama_context::shrink_expert_hotstore(size_t n_bytes) {
    if (weight_tier && n_bytes > 0) {
        weight_tier_lent = 0; // the context has a new size
        const size_t want = n_bytes + WEIGHT_TIER_MARGIN - WEIGHT_TIER_MARGIN/3; // the callers already add a margin
        const size_t have = vram_free();
        if (want <= have) {
            return false;
        }
        const size_t held = weight_tier->bytes(weight_tier->n_resident());
        return resize_weight_tier(weight_tier->fit(held - std::min(held, want - have)));
    }

    if (!expert_hotstore || expert_hotstore->hot_s <= 0 || !expert_hotstore_buft || !expert_heatmap) {
        return false;
    }

    if (n_bytes == 0) {
        return false;
    }

    ggml_backend_dev_t dev = ggml_backend_buft_get_device(expert_hotstore_buft);
    if (!dev) {
        return false;
    }

    // the card's own figure: on Windows the driver's is a budget of ~5 of 6 GB
    const size_t free_mem = llama_dev_free_vram(dev);

    if (n_bytes <= free_mem) {
        return false;
    }

    const size_t per_slot = expert_hotstore->bytes_per_slot_total();
    if (per_slot == 0) {
        return false;
    }

    const size_t deficit = n_bytes - free_mem;
    const int    drop    = (int) ((deficit + per_slot - 1) / per_slot);

    LLAMA_LOG_INFO("%s: the context needs %zu MiB with %zu MiB free, dropping %d hot expert slots\n",
            __func__, n_bytes / (1024 * 1024), free_mem / (1024 * 1024), drop);

    expert_hotstore->resize(expert_hotstore->hot_s - drop, *expert_heatmap, expert_hotstore_buft);
    expert_hotstore_resized();

    return true;
}

// bumped whenever a hot store is rebuilt: a context whose graphs read another context's store (an MTP draft on its
// target's) drops its reusable graphs when it sees a new value
static std::atomic<uint32_t> g_expert_hotstore_epoch{0};

void llama_context::expert_hotstore_resized() {
    g_expert_hotstore_epoch++;
    hotstore_epoch_seen = g_expert_hotstore_epoch.load();
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;
}

// give up n slots without asking how much that frees - for a caller that knows it is short but
// not by how much. Returns whether the store actually got smaller.
bool llama_context::drop_expert_hotstore_slots(int n) {
    if (weight_tier) {
        weight_tier_lent = 0;
        return resize_weight_tier(weight_tier->n_resident() - 3*n);
    }

    if (!expert_hotstore || expert_hotstore->hot_s <= 0 || !expert_hotstore_buft || !expert_heatmap) {
        return false;
    }

    const int before = expert_hotstore->hot_s;

    expert_hotstore->resize(std::max(0, before - n), *expert_heatmap, expert_hotstore_buft);
    expert_hotstore_resized();

    return expert_hotstore->hot_s < before;
}

// Extra VRAM the compute buffers want at the context's current size, over what the graph
// allocator already holds. Measured with the same no_alloc sizing pass the initial reserve
// uses - it allocates nothing - rather than scaled from the context length: with flash
// attention most of the buffer follows n_ubatch, not n_ctx, and scaling reads several times
// too high. The allocator frees its old buffers before it takes the new ones, so only the
// difference has to be found.
size_t llama_context::compute_growth_bytes() {
    if (model.no_alloc() || backend_ptrs.empty() || !memory) {
        return 0;
    }

    size_t have = 0;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        have += ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
    }

    const auto mctx = memory->init_full();
    if (!mctx) {
        return 0;
    }

    const uint32_t n_seqs        = n_seqs_reserve();
    const uint32_t n_tokens      = std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t n_outputs_max = std::min(n_tokens, n_outputs_reserve());

    std::vector<size_t> sizes(backend_ptrs.size(), 0);

    if (!graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get(), true, sizes.data())) {
        return 0;
    }

    size_t want = 0;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        want += sizes[i];
    }

    return want > have ? want - have : 0;
}

// scratch one op takes from the backend pool (CUDA) outside the compute buffers. The pool hands it back after the op,
// so the largest op sets the pool size. Counts what grows with the batch; small temporaries go into the margin
static size_t llama_op_scratch(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                const ggml_tensor * a = node->src[0];
                const ggml_tensor * b = node->src[1];
                const bool    ids  = node->op == GGML_OP_MUL_MAT_ID;
                const int64_t rows = ids ? node->ne[1]*node->ne[2] : ggml_nrows(b);
                if (ggml_is_quantized(a->type)) {
                    // MMQ: b quantized to q8_1 (36 bytes per 32 values), plus the id tables of an expert matmul
                    return (size_t) (rows*GGML_PAD(b->ne[0], 512)*9/8 + (ids ? rows*3*sizeof(int32_t) : 0));
                }
                if (a->type == GGML_TYPE_F32) {
                    return b->type == GGML_TYPE_F32 ? 0 : (size_t) ggml_nelements(b)*sizeof(float);
                }
                // cuBLAS in half precision converts b and keeps the output
                return (size_t) (rows*b->ne[0] + ggml_nelements(node))*sizeof(ggml_fp16_t);
            }
        case GGML_OP_FLASH_ATTN_EXT_BANDED:
            {
                // quantized K/V go to an F16 copy, the split-KV decode keeps (D + 2) floats per row and chunk
                const ggml_tensor * q = node->src[0];
                const ggml_tensor * k = node->src[1];
                const ggml_tensor * v = node->src[2];
                const size_t conv = (size_t) ((ggml_is_quantized(k->type) ? ggml_nelements(k) : 0) +
                                              (ggml_is_quantized(v->type) ? ggml_nelements(v) : 0))*sizeof(ggml_fp16_t);
                const size_t part = q->ne[1] <= 16 ? (size_t) ggml_nrows(q)*64*(q->ne[0] + 2)*sizeof(float) : 0;
                return conv + part;
            }
        case GGML_OP_FLASH_ATTN_EXT:
            {
                // a quantized cache is converted to F16 first
                const ggml_tensor * k = node->src[1];
                const ggml_tensor * v = node->src[2];
                const size_t conv = (size_t) ((k->type == GGML_TYPE_F16 ? 0 : ggml_nelements(k)) + (v->type == GGML_TYPE_F16 ? 0 : ggml_nelements(v)))*sizeof(ggml_fp16_t);
                // GPUs without the MMA kernels keep a copy of the output per KV split, about 30 MiB at most for a prompt batch
                const size_t split = std::min<size_t>(32ull*1024ull*1024ull, 64*ggml_nbytes(node));
                // the row lists of a sparse mask: one per 4 queries, the union of their visible cells
                const int64_t n_vis  = ((const int32_t *) node->op_params)[4];
                const size_t  sparse = n_vis > 0 ? (size_t) (std::min(k->ne[1], 4*n_vis)*(node->src[0]->ne[1]/4 + 1))*sizeof(int32_t) : 0;
                return conv + split + sparse;
            }
        default:
            return 0;
    }
}

// the scratch pool of a backend, through the CUDA backend's procs; 0 / true for a backend without them
static size_t llama_backend_pool_mapped(ggml_backend_t backend, size_t * peak = nullptr) {
    typedef void (*pool_stats_t)(ggml_backend_t backend, size_t * mapped, size_t * used, size_t * peak);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto fn = reg ? (pool_stats_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_stats") : nullptr;
    size_t mapped = 0, used = 0, p = 0;
    if (fn) {
        fn(backend, &mapped, &used, &p);
    }
    if (peak) {
        *peak = p;
    }
    return mapped;
}

ggml_backend_t llama_context::backend_gpu() const {
    for (auto * backend : backend_ptrs) {
        if (ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return backend;
        }
    }
    return nullptr;
}

bool llama_context::prefetch_active() const {
    return backend_pf && cparams.n_expert_prefetch > 0 && (cparams.n_ubatch == cparams.n_ubatch_max || model.n_stream_weights() > 0);
}

size_t llama_context::pool_trim() {
    typedef void (*pool_trim_t)(ggml_backend_t backend);

    size_t freed = 0;
    for (auto * backend : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn = reg ? (pool_trim_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim") : nullptr;
        if (fn) {
            const size_t before = llama_backend_pool_mapped(backend);
            fn(backend);
            const size_t after = llama_backend_pool_mapped(backend);
            freed += before > after ? before - after : 0;
        }
    }
    return freed;
}

// the CUDA backend's procs for graphs that did not fit in VRAM, null without a CUDA GPU
struct llama_graph_oom_procs {
    bool   (*take)()     = nullptr;
    void   (*relieved)() = nullptr;
    int64_t (*built)()   = nullptr;
};

static const llama_graph_oom_procs & llama_graph_oom_get(ggml_backend_t gpu) {
    static llama_graph_oom_procs procs;
    static bool looked = false;
    if (!looked && gpu) {
        looked = true;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu));
        if (reg) {
            procs.take     = (bool   (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_oom_take");
            procs.relieved = (void   (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_oom_relieved");
            procs.built    = (int64_t (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_oom_built");
        }
    }
    return procs;
}

// VRAM a refit leaves free for the CUDA graphs once one did not fit. Until a graph is made again, the slot given back
// for them. Then only room for graphs of new shapes: the ones made already hold their VRAM, and all of a Qwen4 + MTP
// run took about 26 MiB. Not measured from the free VRAM: other threads allocate at the same time.
size_t llama_context::graph_oom_hold() const {
    if (graph_oom_given == 0) {
        return 0;
    }
    const auto & procs = llama_graph_oom_get(backend_gpu());
    const size_t room = 32ull*1024ull*1024ull;
    if (procs.built && procs.built() <= graph_oom_built_at) {
        return (expert_hotstore ? expert_hotstore->bytes_per_slot_total() : 0) + room;
    }
    return room;
}

// The CUDA backend runs a graph's nodes directly when its executable does not fit in VRAM (a hard failure on Linux),
// and flags it. Between steps, one slot of the store that lends this context VRAM (its own, or the target's for a
// draft) is given back and the backend tries its graphs again: a slot is lost only on a card that really runs out.
void llama_context::graph_oom_relief() {
    const auto & procs = llama_graph_oom_get(backend_gpu());
    if (!procs.take || !procs.relieved || !procs.take()) {
        return;
    }

    llama_context * store_ctx = expert_hotstore || weight_tier ? this : nullptr;
    if (!store_ctx && ctx_sibling && (ctx_sibling->expert_hotstore || ctx_sibling->weight_tier)) {
        store_ctx = ctx_sibling;
    }
    if (!store_ctx) {
        LLAMA_LOG_WARN("%s: a CUDA graph did not fit in VRAM and there is no hot store to free, it stays off\n", __func__);
        return;
    }

    // the executables take a few MiB in all, so a graph that still fails after a few slots is not short of VRAM
    if (store_ctx->graph_oom_given >= 4) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            LLAMA_LOG_WARN("%s: a CUDA graph did not fit in VRAM after %d hot slots were given back, the graphs that do not fit stay off\n",
                    __func__, store_ctx->graph_oom_given);
        }
        return;
    }

    synchronize();
    if (store_ctx != this) {
        store_ctx->synchronize();
    }
    const int hot_s_before = store_ctx->expert_hotstore ? store_ctx->expert_hotstore->hot_s : -1;
    if (!store_ctx->drop_expert_hotstore_slots(1)) {
        LLAMA_LOG_WARN("%s: a CUDA graph did not fit in VRAM and the hot store has nothing left to give, it stays off\n", __func__);
        return;
    }
    // the other context's reserved graph points into the store that was just re-slotted
    if (store_ctx != this) {
        store_ctx->reserve_worst_case_graph();
    }
    // a refit keeps the slot free until the graphs are made again, then only room for new ones (see graph_oom_hold())
    store_ctx->graph_oom_given++;
    store_ctx->graph_oom_built_at = procs.built ? procs.built() : 0;
    LLAMA_LOG_WARN("%s: a CUDA graph did not fit in VRAM, gave back a hot slot (%d -> %d), CUDA graphs are tried again\n", __func__,
            hot_s_before, store_ctx->expert_hotstore ? store_ctx->expert_hotstore->hot_s : -1);
    procs.relieved();
}

// Give VRAM back for a graph that did not fit, more with each attempt: slots of the hot store first, then the large
// ubatch's buffers of the target, which a draft that runs after it does not need. The target takes both back on its
// next large batch or refit. false when there is nothing left to give
bool llama_context::free_vram_for_graph(int attempt) {
    llama_context * store_ctx = expert_hotstore || weight_tier ? this : nullptr;
    if (!store_ctx && ctx_sibling && (ctx_sibling->expert_hotstore || ctx_sibling->weight_tier)) {
        store_ctx = ctx_sibling;
    }

    synchronize();
    if (ctx_sibling) {
        ctx_sibling->synchronize();
    }

    if (store_ctx && store_ctx->drop_expert_hotstore_slots(1 << std::min(attempt, 4))) {
        // the other context's reserved graph points into the store that was just re-slotted
        if (store_ctx != this) {
            store_ctx->reserve_worst_case_graph();
        }
        return true;
    }

    return ctx_sibling && ctx_sibling->lend_ubatch();
}

// LLAMA_DEBUG_GRAPH_FAKE_OOM=N: the first N prompt graphs of a draft context lose their buffers as after a real failure
bool llama_context::graph_fake_oom(uint32_t n_tokens) {
    static std::atomic<int> left{getenv("LLAMA_DEBUG_GRAPH_FAKE_OOM") ? atoi(getenv("LLAMA_DEBUG_GRAPH_FAKE_OOM")) : 0};
    if (left.load() <= 0 || !ctx_sibling || n_tokens <= 32 || left.fetch_sub(1) <= 0) {
        return false;
    }
    LLAMA_LOG_WARN("%s: LLAMA_DEBUG_GRAPH_FAKE_OOM: failing a graph of %u tokens\n", __func__, n_tokens);
    synchronize();
    ggml_backend_sched_release_buffers(sched.get());
    return true;
}

// The buffers are reserved for the worst case, but a graph can still be planned a little larger. The allocator then
// frees them and asks for more, which fails on a full card, and a failed decode here fails the whole request
bool llama_context::alloc_graph_retry(llm_graph_result * res, const llm_graph_params & gparams, ggml_cgraph *& gf) {
    for (int i = 0; free_vram_for_graph(i); ++i) {
        res->reset();
        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        gf = model.build_graph(gparams);
        if (!gf) {
            return false;
        }
        if (ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_WARN("%s: a graph of %u tokens did not fit in VRAM, made room for it in %d steps\n", __func__, gparams.ubatch.n_tokens, i + 1);
            return true;
        }
    }

    return false;
}

static bool llama_backend_pool_reserve(ggml_backend_t backend, size_t size) {
    typedef bool (*pool_reserve_t)(ggml_backend_t backend, size_t size);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto fn = reg ? (pool_reserve_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_reserve") : nullptr;
    return fn ? fn(backend, size) : true;
}

void llama_context::backend_prewarm() {
    if (ggml_backend_t gpu = backend_gpu()) {
        llama_backend_pool_reserve(gpu, 0);
    }
}

size_t llama_context::compute_bytes_at(uint32_t n_ubatch_new, size_t * scratch) {
    if (scratch) {
        *scratch = 0;
    }

    if (model.no_alloc() || backend_ptrs.empty() || !memory) {
        return 0;
    }

    const uint32_t n_ubatch_old = cparams.n_ubatch;
    cparams.n_ubatch = n_ubatch_new;

    const uint32_t n_seqs        = n_seqs_reserve();
    const uint32_t n_tokens      = std::min(cparams.n_ctx, n_ubatch_new);
    const uint32_t n_outputs_max = std::min(n_tokens, n_outputs_reserve());
    const size_t   max_nodes     = graph_max_nodes(n_tokens);

    // measure on a scratch scheduler, so the real one keeps its buffers
    ggml_backend_sched_ptr sched_tmp(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
    if (prefetch_active()) {
        ggml_backend_sched_set_prefetch(sched_tmp.get(), backend_pf.get(), cparams.n_expert_prefetch);
    }
    llm_graph_result_ptr res_tmp(new llm_graph_result(max_nodes));

    std::swap(sched, sched_tmp);
    std::swap(gf_res_reserve, res_tmp);

    std::vector<size_t> sizes(backend_ptrs.size(), 0);

    const auto mctx = memory->init_full();
    ggml_cgraph * gf = mctx ? graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get(), true, sizes.data()) : nullptr;
    const bool    ok = gf != nullptr;

    for (int i = 0; ok && scratch && i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), node);
        if (backend && ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            *scratch = std::max(*scratch, llama_op_scratch(node));
        }
    }

    std::swap(sched, sched_tmp);
    std::swap(gf_res_reserve, res_tmp);

    cparams.n_ubatch = n_ubatch_old;

    size_t res = 0;
    for (size_t i = 0; ok && i < backend_ptrs.size(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i])) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            res += sizes[i];
        }
    }

    return res;
}

// The pool that lends the ops their scratch grows inside a step, where an out of memory has no way back (an abort on
// Linux). set_n_ubatch() reserves it when the ubatch grows, but not for prompts that fit the small ubatch, after the KV
// cache grew, or after pool_trim() emptied it for an image encode. So it is mapped here, between steps
void llama_context::ensure_scratch(uint32_t n_tokens) {
    llama_context * store_ctx = expert_hotstore ? this : nullptr;
    if (!store_ctx && ctx_sibling && ctx_sibling->expert_hotstore) {
        store_ctx = ctx_sibling;
    }
    ggml_backend_t gpu = store_ctx ? backend_gpu() : nullptr;
    if (!gpu) {
        return;
    }

    if (scratch_n_ubatch != cparams.n_ubatch || scratch_n_ctx != cparams.n_ctx) {
        synchronize();
        size_t scratch = 0;
        compute_bytes_at(cparams.n_ubatch, &scratch);
        scratch_need     = scratch > 0 ? scratch + 8*1024*1024 : 0;
        scratch_n_ubatch = cparams.n_ubatch;
        scratch_n_ctx    = cparams.n_ctx;
    }

    // for what a step takes besides: CUDA graphs, library handles. A generation step takes nothing new, so only the
    // prompt batches pay for the query
    const size_t   free_min  = 64ull*1024ull*1024ull;
    const uint32_t n_gen_max = 32;

    const size_t mapped = llama_backend_pool_mapped(gpu);
    if (mapped >= scratch_need && (n_tokens <= n_gen_max || vram_free() >= free_min)) {
        return;
    }

    synchronize();
    const int hot_s_before = store_ctx->expert_hotstore->hot_s;

    ggml_backend_set_vram_strict(true);
    bool ok = llama_backend_pool_reserve(gpu, scratch_need);
    for (int i = 0; !ok && i < 4 && store_ctx->drop_expert_hotstore_slots(1); ++i) {
        ok = llama_backend_pool_reserve(gpu, scratch_need);
    }
    ggml_backend_set_vram_strict(false);
    for (int i = 0; i < 4 && vram_free() < free_min && store_ctx->drop_expert_hotstore_slots(1); ++i) {
    }

    if (store_ctx != this && store_ctx->expert_hotstore->hot_s != hot_s_before) {
        store_ctx->reserve_worst_case_graph();
    }

    // the store is empty: a draft runs after its target, whose large ubatch buffers are idle until its next large batch.
    // Only for scratch that the step cannot do without, not for free_min: the target may not get that ubatch back, and
    // half the ubatch is twice the expert uploads for the rest of the prompt
    if (!ok && store_ctx != this && store_ctx->lend_ubatch()) {
        LLAMA_LOG_WARN("%s: short of VRAM with %d hot slots left, released the large ubatch of the target, %.1f MiB free\n", __func__,
                store_ctx->expert_hotstore->hot_s, vram_free()/1024.0/1024.0);
        ggml_backend_set_vram_strict(true);
        ok = llama_backend_pool_reserve(gpu, scratch_need);
        ggml_backend_set_vram_strict(false);
    }
    if (!ok) {
        LLAMA_LOG_WARN("%s: no room for %.1f MiB of scratch at n_ubatch = %u\n", __func__, scratch_need/1024.0/1024.0, cparams.n_ubatch);
    }
    LLAMA_LOG_INFO("%s: scratch pool %.1f -> %.1f MiB, hot expert slots %d -> %d\n", __func__,
            mapped/1024.0/1024.0, llama_backend_pool_mapped(gpu)/1024.0/1024.0, hot_s_before, store_ctx->expert_hotstore->hot_s);
}

bool llama_context::set_n_ubatch(uint32_t n_ubatch_new, bool refit) {
    const uint32_t n_ubatch_old = cparams.n_ubatch;
    const bool     grow         = n_ubatch_new > n_ubatch_old;
    const int64_t  t_start_us   = ggml_time_us();

    synchronize();

    // the store that lends the VRAM: this context's own, or the target's for a draft context
    llama_context * store_ctx = expert_hotstore ? this : nullptr;
    if (!store_ctx && ctx_sibling && ctx_sibling->expert_hotstore) {
        store_ctx = ctx_sibling;
    }

    ggml_backend_t gpu = backend_gpu();

    // the large ops also take scratch from the backend pool, outside the compute buffers. It is reserved below with the
    // buffers: a pool that grows mid-graph has no way back from an out of memory (Linux), or pages to host (Windows)
    size_t scratch     = 0;
    size_t need        = 0;
    size_t pool_mapped = 0;
    // the SWA cells a larger ubatch needs, on top of the compute buffers
    const size_t swa_grow = grow && memory ? memory->ubatch_cells_bytes(n_ubatch_new) : 0;

    if (grow) {
        need        = compute_bytes_at(n_ubatch_new, &scratch) + swa_grow;
        pool_mapped = gpu ? llama_backend_pool_mapped(gpu) : 0;

        // small temporaries of the same ops, e.g. the MMQ stream-k fixup
        scratch_large = scratch > 0 ? scratch + 8*1024*1024 : 0;
    }
    const size_t pool_grow = scratch_large > pool_mapped ? scratch_large - pool_mapped : 0;

    // make room before the reserve: on Windows an oversubscribed cudaMalloc lands in host memory instead of failing
    if (grow && store_ctx) {
        size_t have = 0;
        for (auto * backend : backend_ptrs) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                have += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            }
        }

        if (need + pool_grow > have) {
            const int hot_s_before = store_ctx->expert_hotstore->hot_s;

            store_ctx->free_expert_hotstore_bytes(need + pool_grow - have + model.kv_spill_margin());

            // the other context's reserved graph points into the store that was just re-slotted
            if (store_ctx != this && store_ctx->expert_hotstore->hot_s != hot_s_before) {
                store_ctx->reserve_worst_case_graph();
            }
        }
    }

    // the SWA cache follows the ubatch: a shrink here frees the cells the hot store refit below takes back
    if (memory && !memory->set_ubatch_cells(n_ubatch_new) && grow) {
        LLAMA_LOG_WARN("%s: no room for the SWA cells of n_ubatch = %u, staying at %u\n", __func__, n_ubatch_new, n_ubatch_old);
        return false;
    }

    cparams.n_ubatch = n_ubatch_new;

    // a reused scheduler only grows its compute buffers (shared with the draft), so a shrink frees them and the reserve
    // below allocates them at the new size; the contexts that share them must be done with them first
    if (!grow) {
        sched_sync_family();
        ggml_backend_sched_release_buffers(sched.get());
    }

    ggml_backend_set_vram_strict(grow);

    bool ok = false;
    for (int i = 0; ; ++i) {
        sched_need_reserve = true;
        try {
            sched_reserve();
            ok = true;
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, e.what());
        }

        if (ok && pool_grow > 0 && !llama_backend_pool_reserve(gpu, scratch_large)) {
            LLAMA_LOG_WARN("%s: no room for %.1f MiB of scratch at n_ubatch = %u\n", __func__, scratch_large/1024.0/1024.0, n_ubatch_new);
            ok = false;
        }

        if (ok || !grow || i >= 4 || !store_ctx || !store_ctx->drop_expert_hotstore_slots(1 << i)) {
            break;
        }

        if (store_ctx != this) {
            store_ctx->reserve_worst_case_graph();
        }
    }

    ggml_backend_set_vram_strict(false);

    if (!ok) {
        LLAMA_LOG_WARN("%s: no room for the compute buffers of n_ubatch = %u, staying at %u\n", __func__, n_ubatch_new, n_ubatch_old);

        cparams.n_ubatch   = n_ubatch_old;
        if (memory) {
            memory->set_ubatch_cells(n_ubatch_old);
        }
        sched_need_reserve = true;
        sched_reserve();

        return false;
    }

    // the contexts that share the buffers get their part back before the hot store takes what is free: a draft that shrinks
    // alone leaves only its own size, and the target would take the rest out of the margin on its next step
    if (!grow) {
        llama_context * root = sched_child ? ctx_parent : this;
        if (root != this) {
            root->reserve_worst_case_graph();
        }
        for (llama_context * child : root->ctx_children) {
            if (child != this) {
                child->reserve_worst_case_graph();
            }
        }
    }

    // the compute buffers gave VRAM back, take it into the hot store - unless the store owner still holds its large
    // buffers: it refits when it shrinks too, and each refit re-plants the store from host
    const bool owner_large = store_ctx && store_ctx != this && store_ctx->cparams.n_ubatch_gen > 0 &&
        store_ctx->cparams.n_ubatch > store_ctx->cparams.n_ubatch_gen;
    if (!grow && refit && store_ctx && !owner_large) {
        store_ctx->kv_back_before_slots();
        store_ctx->refit_expert_hotstore(true);
    }

    size_t pool_peak = 0;
    const size_t pool_now = gpu ? llama_backend_pool_mapped(gpu, &pool_peak) : 0;

    LLAMA_LOG_INFO("%s: n_ubatch %u -> %u in %.1f ms, %d hot expert slots, scratch pool %.1f MiB (want %.1f, peak use %.1f)\n",
            __func__, n_ubatch_old, n_ubatch_new, (ggml_time_us() - t_start_us)/1000.0, store_ctx ? store_ctx->expert_hotstore->hot_s : 0,
            pool_now/1024.0/1024.0, scratch_large/1024.0/1024.0, pool_peak/1024.0/1024.0);

    return true;
}

bool llama_context::release_ubatch() {
    n_ubatch_failed = 0;
    if (cparams.n_ubatch_gen == 0 || cparams.n_ubatch <= cparams.n_ubatch_gen) {
        return false;
    }
    return set_n_ubatch(cparams.n_ubatch_gen, false);
}

// As release_ubatch(), but the target keeps in mind which sizes did not fit: it tries again on its next large batch
bool llama_context::lend_ubatch() {
    const uint32_t failed = n_ubatch_failed;
    if (!release_ubatch()) {
        n_ubatch_failed = failed;
        return false;
    }
    n_ubatch_failed = failed;
    ubatch_lent     = true;
    return true;
}

// A growth on a full card moves KV caches to host memory, and every step then copies them to the device: that costs far
// more than the hot slots that fit in their place are worth (Qwen4 35B at 24k cells: 13 against 23 tokens/s). So the
// caches of this context come back when a generation starts, before the store takes the VRAM, and slots make room for them.
// Not ahead of a prompt: there the large ubatch has more use for the VRAM
void llama_context::kv_back_before_slots() {
    llama_context * store_ctx = expert_hotstore ? this : ctx_sibling;
    if (!memory || !store_ctx || !store_ctx->expert_hotstore || memory->spilled_bytes(SIZE_MAX) == 0) {
        return;
    }

    // asked at every generation step while a cache is out: only again when there is something new to give
    const size_t held = store_ctx->expert_hotstore->hot_s*store_ctx->expert_hotstore->bytes_per_slot_total();
    const size_t seen = vram_free() + held;
    if (kv_back_n_ctx == cparams.n_ctx && (kv_back_failed >= 2 || seen <= kv_back_have + 16ull*1024ull*1024ull)) {
        return;
    }
    kv_back_failed = kv_back_n_ctx == cparams.n_ctx ? kv_back_failed : 0;
    kv_back_n_ctx  = cparams.n_ctx;
    kv_back_have   = seen;

    synchronize();
    store_ctx->synchronize();

    // the compute buffers stage a cache that is in host memory, they are smaller once it is back
    const bool released = !sched_child && ctx_children.empty();
    if (released) {
        ggml_backend_sched_release_buffers(sched.get());
    }

    // the placement needs the margin too, the buffers are padded and those of a generation step come back
    const size_t keep   = model.kv_spill_margin() + (released ? 72ull : 8ull)*1024ull*1024ull;
    const size_t have   = vram_free() + held;
    const size_t budget = have > keep ? have - keep : 0;

    // the main cache is worth more than a smaller one that took its place
    const bool   swapped = memory->spill_minor(budget);
    const size_t need    = memory->spilled_bytes(swapped ? vram_free() + held - keep : budget);

    const int hot_s_before = store_ctx->expert_hotstore->hot_s;
    if (need > 0) {
        store_ctx->free_expert_hotstore_bytes(need + keep);
    }
    const bool back = need > 0 && unspill_kv(true);
    kv_back_failed += need > 0 && !back;
    if (!back && (released || swapped)) {
        reserve_worst_case_graph();
    }
    if (store_ctx != this && store_ctx->expert_hotstore->hot_s != hot_s_before) {
        store_ctx->reserve_worst_case_graph();
    }
    kv_back_have = vram_free() + store_ctx->expert_hotstore->hot_s*store_ctx->expert_hotstore->bytes_per_slot_total();

    LLAMA_LOG_WARN("%s: %.1f MiB of the KV cache moved back to the device, %.1f MiB stay in host memory, hot expert slots %d -> %d, %.1f MiB free\n",
            __func__, back ? need/1024.0/1024.0 : 0.0, memory->spilled_bytes(SIZE_MAX)/1024.0/1024.0,
            hot_s_before, store_ctx->expert_hotstore->hot_s, vram_free()/1024.0/1024.0);
}

bool llama_context::kv_out() const {
    // The buffers of n_ubatch_gen stage the window of a cache that is in host memory for good (--kv-cpu-layers): 5 hot
    // slots at 100k cells, ~6 ms per step. To go below n_ubatch_gen and back takes ~1 s, too much for each message of a
    // few hundred tokens. So only from a large ubatch, where the store is planted anew in any case, or after enough steps
    const bool pays = cparams.n_ubatch > cparams.n_ubatch_gen || n_steps_ubatch_gen >= N_STEPS_UBATCH_GEN;
    const auto out  = [&](const llama_memory_i * mem) {
        return mem && (mem->spilled_bytes(SIZE_MAX) > 0 || (pays && mem->main_in_host()));
    };

    return out(memory.get()) || (!expert_hotstore && ctx_sibling && out(ctx_sibling->memory.get()));
}

uint32_t llama_context::ubatch_for(uint32_t n_tokens) const {
    // LLAMA_UBATCH_STEP=N: the smallest size, 0 = always n_ubatch_gen
    static const uint32_t n_min = getenv("LLAMA_UBATCH_STEP") ? (uint32_t) std::max(0, atoi(getenv("LLAMA_UBATCH_STEP"))) : 32;
    if (n_min == 0) {
        return cparams.n_ubatch_gen;
    }
    uint32_t n = n_min;
    while (n < n_tokens) {
        n *= 2;
    }
    return std::min(n, cparams.n_ubatch_gen);
}

void llama_context::settle_ubatch() {
    // what the first step would allocate on the way, before the store takes the room
    backend_prewarm();

    if (cparams.n_ubatch_gen > 0 && memory && memory->main_in_host() && cparams.n_ubatch > ubatch_for(1)) {
        set_n_ubatch(ubatch_for(1));
    }
}

bool llama_context::restore_ubatch() {
    if (cparams.n_ubatch_gen == 0 || cparams.n_ubatch == cparams.n_ubatch_max) {
        return false;
    }
    return grow_ubatch();
}

bool llama_context::grow_ubatch(uint32_t n_tokens) {
    const auto grow = [&]() {
        for (uint32_t n = cparams.n_ubatch_max; n > cparams.n_ubatch_gen; n /= 2) {
            if (n_ubatch_failed != 0 && n >= n_ubatch_failed) {
                continue;
            }
            if (n <= cparams.n_ubatch) {
                return false;
            }
            if (set_n_ubatch(n)) {
                return true;
            }
            n_ubatch_failed = n;
        }
        return cparams.n_ubatch < cparams.n_ubatch_gen && set_n_ubatch(cparams.n_ubatch_gen);
    };

    bool res = grow();

    // Each ubatch of a prompt uploads the experts once, so a small one costs seconds for every pass more, and the KV cache
    // in host memory costs one copy per pass. It comes back when the generation starts
    // With the main cache there already only a small one moves, that pays for any larger size
    const uint32_t n_want = std::min(n_tokens, cparams.n_ubatch_max);
    if (expert_hotstore && memory && cparams.n_ubatch < (memory->main_in_host() ? n_want : n_want/2) && spill_kv(SIZE_MAX)) {
        LLAMA_LOG_WARN("%s: moved the KV cache to host memory for a prompt of %u tokens, the ubatch was %u\n", __func__, n_tokens, cparams.n_ubatch);
        release_ubatch(); // the buffers of a size in between would be in the way of the full one
        n_ubatch_failed = 0;
        res = grow() || res;
    }
    return res;
}

int32_t llama_context::refit_expert_hotstore(bool reserve) {
    if (expert_hotstore && expert_hotstore->vram_margin > 0 && !vram_probed && backend_gpu()) {
        vram_probed = true;
        synchronize();
        llama_dev_probe_vram(ggml_backend_get_device(backend_gpu()));
    }

    if (weight_tier) {
        const int    before = weight_tier->n_resident();
        const size_t have   = vram_free() + weight_tier->bytes(before);
        int          n      = weight_tier->fit(have - std::min(have, WEIGHT_TIER_MARGIN));

        // Something temporary is gone: at least as many weights as before it. The CUDA scratch grows after the first fit, so
        // less than the margin can be free by then, and the margin would keep some of these weights out for good
        const bool back = weight_tier_lent > before && weight_tier->bytes(weight_tier_lent) + WEIGHT_TIER_FLOOR <= have;
        if (back) {
            n = std::max(n, weight_tier_lent);
        }
        weight_tier_lent = 0;

        // not for one weight, the free VRAM changes by more than that on its own
        if ((back || n >= before + 2) && resize_weight_tier(n) && reserve && !reserve_worst_case_graph()) {
            resize_weight_tier(before);
            reserve_worst_case_graph();
        }
        return weight_tier->n_resident();
    }

    if (!expert_hotstore || !expert_hotstore_buft || !expert_heatmap) {
        return -1;
    }

    if (expert_hotstore->hot_s >= expert_hotstore->hot_s_max) {
        return expert_hotstore->hot_s;
    }

    ggml_backend_dev_t dev = ggml_backend_buft_get_device(expert_hotstore_buft);
    if (!dev) {
        return expert_hotstore->hot_s;
    }

    // the card's own figure: on Windows the driver's is a budget of ~5 of 6 GB
    const size_t free_mem = llama_dev_free_vram(dev);

    // resize() frees the old store before it allocates the new one, so what it already
    // holds counts as available on top of what the device reports free
    size_t have = free_mem + expert_hotstore->bytes_resident();

    // Hold back what a context growth was last measured to need, on top of a small margin for
    // allocations that are not the store (fragmentation, a sibling context's buffers). A store
    // that fills to the brim here has to give slots straight back on the next growth, and every
    // one of those round trips costs a full re-plant from host - far more than the slot or two
    // held back. The growth step is the caller's to pick, so this waits for the first one to
    // measure it rather than guessing at the size. The margin is the one a growing KV cache keeps (--kv-spill-margin,
    // includes model.vram_reserve): on Linux a store filled to within a few MiB leaves no room for the CUDA graphs
    // and pool blocks of the first decode after an image encode, and the driver fails hard instead of paging
    // A fitted store keeps the margin of the fit (-fitt) instead, free to allocate: llama_dev_free_vram() has already left out
    // what the driver refuses. A step that finds no memory for a pool block or a CUDA graph aborts
    const size_t margin = std::max(expert_hotstore->vram_margin, std::max<size_t>(16ull*1024ull*1024ull, model.kv_spill_margin()));
    const size_t vram_reserve = margin + ctx_grow_need + graph_oom_hold();

    have = have > vram_reserve ? have - vram_reserve : 0;

    const int fits = expert_hotstore->slots_that_fit(have);

    if (fits > expert_hotstore->hot_s) {
        const int hot_s_before = expert_hotstore->hot_s;

        expert_hotstore->resize(fits, *expert_heatmap, expert_hotstore_buft);
        expert_hotstore_resized();

        // the store's tensors were freed and rebuilt, so any reserved graph still pointing
        // at the old ones has to go. set_n_ctx() passes false: it reserves right after
        if (reserve && !reserve_worst_case_graph()) {
            // the store grew into VRAM the compute buffers needed. A failed reserve leaves the
            // allocator holding nothing (see reserve_worst_case_graph()), so go straight back
            // to the size that was already working rather than stepping down from here
            LLAMA_LOG_WARN("%s: compute buffers did not fit at %d slots, stepping back to %d\n",
                    __func__, expert_hotstore->hot_s, hot_s_before);

            expert_hotstore->resize(hot_s_before, *expert_heatmap, expert_hotstore_buft);

            reserve_worst_case_graph();
        }
    }

    return expert_hotstore->hot_s;
}
