// fork: K/V slots, a bank of cache rows on the device for a cache in host memory
// Included by llama-kv-cache.cpp at file scope: not a standalone file (see FORK-SYNC.md).
//
// Sparse attention (Qwen4) picks ~2300 cells per token, and most of them are those of the step before. The cache stays in
// pinned host memory, complete at all times. The bank holds the rows of K and V used last, and a step reads only the others
// over the bus. See "ggml_internal_kv_gather_slots" in ops-kv-gather.inc.
//
// A row in the bank must never be older than the cache:
// - decode writes cells: apply() notes them, the next graph with the op drops them from the bank. It may be a later graph
//   than the one that wrote, so the note stays until a graph that got it has run
// - everything else that writes rows (a restore, a shift, a resize) calls slots_reset(): a new epoch, the bank is empty

struct llama_kv_cache::row_slots {
    explicit row_slots(bool no_alloc) : bufs(no_alloc) {}

    struct layer {
        ggml_backend_dev_t dev  = nullptr;
        ggml_tensor      * bank = nullptr; // [n_embd_head, n_head_kv, 2, n_slots]
        ggml_tensor      * tags = nullptr; // I32 [4, n_slots + 1], the last row counts
    };

    std::vector<layer> layers;     // as llama_kv_cache::layers
    llama_memory_bufs  bufs;

    uint32_t n_slots = 0;          // rows per layer

    int64_t              epoch  = 1;
    std::vector<int32_t> written;  // cells written since the last graph that dropped them
    size_t               n_sent = 0; // the first of them are in the inputs of the present graph

    std::vector<std::array<uint32_t, 2>> count; // per layer: rows from the bank and from the cache at the last slots_stats()
};

// rows per layer that this cache wants on the device, 0 = no slots. env LLAMA_KV_SLOTS=N, 0 turns them off
uint32_t llama_kv_cache::slots_want(const llama_model & model, bool offload, bool v_trans, uint32_t n_stream, ggml_type type_k, ggml_type type_v, const layer_filter_cb & filter) {
    const auto & hparams = model.hparams;

    if (model.arch != LLM_ARCH_QWEN4EXP || hparams.indexer_kpool == 0 || !offload || v_trans || n_stream != 1 || type_k != type_v ||
            (type_k != GGML_TYPE_F16 && type_k != GGML_TYPE_F32)) {
        return 0;
    }

    const char * LLAMA_KV_SLOTS  = getenv("LLAMA_KV_SLOTS");
    const char * LLAMA_KV_PINNED = getenv("LLAMA_KV_PINNED");
    const char * LLAMA_KV_GATHER = getenv("LLAMA_KV_GATHER");
    if ((LLAMA_KV_PINNED && atoi(LLAMA_KV_PINNED) == 0) || (LLAMA_KV_GATHER && atoi(LLAMA_KV_GATHER) == 0)) {
        return 0;
    }

    // the cache makes way for experts: with all of them on the device it is better there too
    bool experts_out = false;
    for (const auto & layer : model.layers) {
        const ggml_tensor * t = layer.ffn_down_exps;
        experts_out = experts_out || (t && t->buffer && ggml_backend_buffer_is_host(t->buffer));
    }
    if (!experts_out) {
        return 0;
    }

    uint32_t n_layer = 0;
    int32_t  il_kv   = -1;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.has_kv(il) && (!filter || filter(il))) {
            if (!ggml_backend_dev_host_buffer_type(model.dev_layer(il)) || ggml_backend_dev_type(model.dev_layer(il)) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                    hparams.n_embd_k_gqa(il) != hparams.n_embd_v_gqa(il)) {
                return 0;
            }
            il_kv = (int32_t) il;
            n_layer++;
        }
    }
    if (n_layer == 0) {
        return 0;
    }

    // a draft model has one layer and calls it twice per step
    const int     n_env = LLAMA_KV_SLOTS ? std::max(0, atoi(LLAMA_KV_SLOTS)) : n_layer == 1 ? 4096 : 8192;
    const int64_t n     = GGML_PAD(n_env, 32);
    if (n == 0) {
        return 0;
    }

    // does the device have the op
    ggml_context_ptr ctx(ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }));
    const int64_t n_head = hparams.n_head_kv(il_kv);
    const int64_t n_embd = hparams.n_embd_head_k(il_kv);
    ggml_tensor * args[] = {
        ggml_new_tensor_3d(ctx.get(), type_k, n_embd, n_head, 256),
        ggml_new_tensor_3d(ctx.get(), type_v, n_embd, n_head, 256),
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 256),
        ggml_new_tensor_4d(ctx.get(), type_k, n_embd, n_head, 2, n),
        ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, n + 1),
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1),
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, N_SLOTS_WRITTEN),
    };
    const ggml_tensor * op = ggml_custom_4d(ctx.get(), type_k, n_embd, n_head, 256, 2, args, 7, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_kv_gather_slots"));

    return ggml_backend_dev_supports_op(model.dev_layer(il_kv), op) ? (uint32_t) n : 0;
}

void llama_kv_cache::slots_init(uint32_t n_slots, bool no_alloc) {
    if (n_slots == 0) {
        return;
    }

    slots = std::make_unique<row_slots>(no_alloc);
    slots->n_slots = n_slots;
    for (const auto & layer : layers) {
        slots->layers.push_back({ model.dev_layer(layer.il), nullptr, nullptr });
    }

    const bool ok = slots_alloc();
    LLAMA_LOG_INFO("%s: the cache is in host memory, the device holds %u rows per layer of it, %.2f MiB%s\n", __func__,
            n_slots, slots_bytes()/1024.0/1024.0, ok ? "" : ", no room now");
}

size_t llama_kv_cache::slots_bytes() const {
    size_t res = 0;
    if (slots) {
        for (const auto & layer : layers) {
            res += (size_t) slots->n_slots*(layer.k->nb[1] + layer.v->nb[1] + 4*sizeof(int32_t));
        }
    }
    return res;
}

bool llama_kv_cache::slots_ready() const {
    return slots && !slots->bufs.empty();
}

bool llama_kv_cache::slots_alloc() {
    if (!slots || slots_ready()) {
        return slots != nullptr;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        auto       & s     = slots->layers[i];

        auto & ctx = ctxs[ggml_backend_dev_buffer_type(s.dev)];
        if (!ctx) {
            ctx.reset(ggml_init({ 2*layers.size()*ggml_tensor_overhead(), nullptr, true }));
        }

        s.bank = ggml_new_tensor_4d(ctx.get(), layer.k->type, hparams.n_embd_head_k(layer.il), hparams.n_head_kv(layer.il), 2, slots->n_slots);
        s.tags = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, slots->n_slots + 1);
        ggml_format_name(s.bank, "cache_slots_l%d", layer.il);
        ggml_format_name(s.tags, "cache_slots_tags_l%d", layer.il);
    }

    // the graphs hold the tensors
    n_relayout++;

    try {
        for (auto & [buft, ctx] : ctxs) {
            slots->bufs.emplace(std::move(ctx), buft, "K/V slots"); // all zero: no tag has a valid epoch
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: %s\n", __func__, e.what());
        slots->bufs.bufs.clear();
        return false;
    }

    slots->count.assign(layers.size(), {});
    slots_reset();

    return true;
}

// no copy back: the cache has every row
bool llama_kv_cache::slots_free() {
    if (!slots_ready()) {
        return false;
    }
    slots->bufs.bufs.clear();
    n_relayout++;

    return true;
}

void llama_kv_cache::slots_reset() {
    if (slots) {
        slots->epoch++;
        slots->written.clear();
        slots->n_sent = 0;
    }
}

void llama_kv_cache::slots_note(const slot_info & sinfo) {
    if (!slots_ready()) {
        return;
    }

    slots->n_sent = 0; // the graph before this one failed if it still is set

    const auto & idxs = sinfo.idxs[0];
    if (slots->written.size() + idxs.size() > N_SLOTS_WRITTEN) {
        slots_reset(); // a prompt, the bank starts anew
        return;
    }
    for (const uint32_t idx : idxs) {
        slots->written.push_back((int32_t) idx);
    }
}

void llama_kv_cache::slots_done() {
    if (slots && slots->n_sent > 0) {
        slots->written.erase(slots->written.begin(), slots->written.begin() + slots->n_sent);
        slots->n_sent = 0;
    }
}

void llama_kv_cache::set_input_slots(ggml_tensor * epoch, ggml_tensor * written) const {
    GGML_ASSERT(slots_ready() && ggml_nelements(written) == N_SLOTS_WRITTEN);

    std::vector<int32_t> data(N_SLOTS_WRITTEN, -1);
    std::copy(slots->written.begin(), slots->written.end(), data.begin());
    slots->n_sent = slots->written.size();

    ggml_backend_tensor_set(epoch,   &slots->epoch, 0, sizeof(slots->epoch));
    ggml_backend_tensor_set(written, data.data(),   0, ggml_nbytes(written));
}

llama_kv_cache::slot_tensors llama_kv_cache::get_slots(int32_t il) const {
    if (!slots_ready()) {
        return {};
    }
    const auto & layer = slots->layers[map_layer_ids.at(il)];

    return { layer.bank, layer.tags };
}

// bytes of K and V that the steps since the last call took from the bank and from the cache
bool llama_kv_cache::slots_stats(uint64_t & n_bank, uint64_t & n_cache) const {
    n_bank  = 0;
    n_cache = 0;
    if (!slots_ready() || slots->bufs.no_alloc) {
        return false;
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const ggml_tensor * tags = slots->layers[i].tags;
        const size_t        row  = layers[i].k->nb[1] + layers[i].v->nb[1];

        std::array<uint32_t, 2> count;
        ggml_backend_tensor_get(tags, count.data(), (size_t) slots->n_slots*tags->nb[1], sizeof(count));
        n_bank  += (uint64_t) (count[0] - slots->count[i][0])*row;
        n_cache += (uint64_t) (count[1] - slots->count[i][1])*row;
        slots->count[i] = count;
    }
    return true;
}
