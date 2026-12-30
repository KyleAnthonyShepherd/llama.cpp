// fork: the pooled keys of a k-pool indexer in a dense table on the device
// Included by llama-memory-hybrid-idx.cpp at file scope: not a standalone file (see FORK-SYNC.md).
//
// Each step scores one pooled key per kpool cells and reads the raw keys of a few cells. With the pooled key in the row
// of its cell, 7/8 of the index (qwen4exp: kpool 4, raw | pooled) take device memory for nothing. Here the cache rows
// hold the raw key only and can stay in host memory, and a pool has a slot of the table, found by its last member's cell.
// The table is not part of a saved state: like after any edit of a sequence, the pools are made again from the raw keys.

struct llama_memory_hybrid_idx::kpool_table {
    struct layer {
        int32_t              il;
        ggml_backend_dev_t   dev; // nullptr: not offloaded
        ggml_tensor        * t;   // [n_embd, n_slots + 2]
    };

    kpool_table(const llama_model & model, bool no_alloc) : model(model), bufs(no_alloc) {}

    const llama_model & model;

    std::vector<layer> layers;
    llama_memory_bufs  bufs;

    // the row n_slots takes the padding writes that have no free slot, the row n_slots + 1 stays zero for the padding reads
    uint32_t n_slots = 0;
    uint32_t id      = 0;     // new with each allocation, the graphs hold the tensors
    bool     full    = false; // a slot per cell: sequences that share cells in different groupings

    std::vector<int32_t>  slot_of; // cell of a pool's last member -> slot, -1 for none
    std::vector<int32_t>  cell_of; // slot -> cell, -1 for a free slot
    std::vector<uint32_t> free;
};

void llama_memory_hybrid_idx::kpool_table_init(const llama_model & model, bool no_alloc, bool offload, const layer_filter_cb & filter_idx) {
    if (!mem_idx || get_kpool() == 0 || hparams_idx.indexer_kpool_row != 1) {
        return;
    }

    kpool_tab = std::make_unique<kpool_table>(model, no_alloc);
    for (uint32_t il = 0; il < hparams_idx.n_layer_all; ++il) {
        if (hparams_idx.has_kv(il) && filter_idx(il)) {
            kpool_tab->layers.push_back({ (int32_t) il, offload ? model.dev_layer(il) : nullptr, nullptr });
        }
    }

    if (!kpool_table_alloc()) {
        throw std::runtime_error("failed to allocate the pooled keys of the indexer");
    }

    size_t size = 0;
    for (const auto & [_, n] : kpool_tab->bufs.memory_breakdown()) {
        size += n;
    }
    LLAMA_LOG_INFO("%s: pooled indexer keys, size = %.2f MiB, %u slots\n", __func__, size/1024.0/1024.0, kpool_tab->n_slots);
}

// slots for every pool the cells can make, plus one per sequence for the pool where it leaves a shared prefix, plus some
// for the padding entries of a graph
uint32_t llama_memory_hybrid_idx::kpool_table_slots(uint32_t n_cells) const {
    const uint32_t n_all = n_cells*mem_idx->get_n_stream();

    return kpool_tab->full ? n_all : n_all/get_kpool() + mem_idx->get_n_seq_max() + 256;
}

size_t llama_memory_hybrid_idx::kpool_table_bytes(uint32_t n_cells) const {
    size_t res = 0;
    for (const auto & layer : kpool_tab->layers) {
        if (layer.dev) {
            const ggml_tensor * k = mem_idx->get_k_storage(layer.il);
            res += ggml_row_size(k->type, hparams_idx.indexer_head_size)*(kpool_table_slots(n_cells) + 2);
        }
    }
    return res;
}

// the table for the present number of cells, empty: every pool is stale after it
bool llama_memory_hybrid_idx::kpool_table_alloc() {
    auto & tab = *kpool_tab;

    const uint32_t n_cells = mem_idx->get_size()*mem_idx->get_n_stream();

    tab.bufs.bufs.clear();
    tab.n_slots = kpool_table_slots(mem_idx->get_size());
    tab.id++;

    const auto alloc = [&](bool host) {
        std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
        for (auto & layer : tab.layers) {
            ggml_backend_buffer_type_t buft = nullptr;
            if (layer.dev) {
                buft = host ? ggml_backend_dev_host_buffer_type(layer.dev) : ggml_backend_dev_buffer_type(layer.dev);
            }
            if (!buft) {
                buft = ggml_backend_cpu_buffer_type();
            }
            auto & ctx = ctxs[buft];
            if (!ctx) {
                ctx.reset(ggml_init({ tab.layers.size()*ggml_tensor_overhead(), nullptr, true }));
            }
            layer.t = ggml_new_tensor_2d(ctx.get(), mem_idx->get_k_storage(layer.il)->type, hparams_idx.indexer_head_size, tab.n_slots + 2);
            ggml_format_name(layer.t, "cache_idx_pooled_l%d", layer.il);
        }
        try {
            for (auto & [buft, ctx] : ctxs) {
                tab.bufs.emplace(std::move(ctx), buft, "pooled indexer keys");
            }
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: %s\n", "kpool_table_alloc", e.what());
            tab.bufs.bufs.clear();
            return false;
        }
        return true;
    };

    // as the layers of the caches do, it goes to host memory if the device refuses it, until the next resize
    if (!alloc(false) && !alloc(true)) {
        return false;
    }

    tab.slot_of.assign(n_cells, -1);
    tab.cell_of.assign(tab.n_slots, -1);
    tab.free.resize(tab.n_slots);
    for (uint32_t i = 0; i < tab.n_slots; ++i) {
        tab.free[i] = tab.n_slots - 1 - i;
    }

    mem_idx_stale_set(-1, 0);

    return true;
}

// A new sequence over the cells of the source reads the slots of the source's pools, there is nothing to make again
bool llama_memory_hybrid_idx::kpool_table_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    if (!kpool_tab || !kpool_lay || mem_idx->get_n_stream() != 1 || seq_id_src == seq_id_dst || mem_idx->seq_pos_min(seq_id_dst) >= 0) {
        return false;
    }
    mem_idx->seq_cp(seq_id_src, seq_id_dst, -1, -1);
    kpool_lay->seqs[seq_id_dst] = kpool_layout::seq();
    mem_idx_stale[seq_id_dst]   = mem_idx_stale[seq_id_src];
    return true;
}

void llama_memory_hybrid_idx::kpool_table_breakdown(std::map<ggml_backend_buffer_type_t, size_t> & mb) const {
    if (kpool_tab) {
        for (const auto & [buft, size] : kpool_tab->bufs.memory_breakdown()) {
            mb[buft] += size;
        }
    }
}

uint32_t llama_memory_hybrid_idx::kpool_table_id() const {
    return kpool_tab ? kpool_tab->id : 0;
}

uint32_t llama_memory_hybrid_idx::kpool_slot_pad() const {
    return kpool_tab->n_slots;
}

ggml_tensor * llama_memory_hybrid_idx::kpool_table_get(int32_t il) const {
    if (kpool_tab) {
        for (const auto & layer : kpool_tab->layers) {
            if (layer.il == il) {
                return layer.t;
            }
        }
    }
    return nullptr;
}

ggml_backend_dev_t llama_memory_hybrid_idx::kpool_raw_host_dev(int32_t il) const {
    if (kpool_tab) {
        for (const auto & layer : kpool_tab->layers) {
            if (layer.il != il) {
                continue;
            }
            const ggml_tensor * k = mem_idx->get_k_storage(il);
            const bool gpu = layer.dev && ggml_backend_dev_type(layer.dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
            return gpu && k->buffer && ggml_backend_buffer_is_host(k->buffer) && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32) ? layer.dev : nullptr;
        }
    }
    return nullptr;
}

// the pools of the layout that end at or after the stale position of their sequence, fn(seq, pool index)
template <typename F>
void llama_memory_hybrid_idx::kpool_stale_each(const F & fn) const {
    const uint32_t kpool = get_kpool();
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (mem_idx_stale[s] == POS_CLEAN) {
            continue;
        }
        const auto & sq = kpool_lay->seqs[s];
        const auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), mem_idx_stale[s],
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            fn(s, (size_t) (it - sq.pools.begin()));
        }
    }
}

// give back the slots of the pools that are gone
void llama_memory_hybrid_idx::kpool_slot_gc() {
    auto & tab = *kpool_tab;

    std::vector<uint8_t> live(tab.slot_of.size(), 0);
    for (const auto & sq : kpool_lay->seqs) {
        for (const uint32_t j : sq.pools) {
            live[(size_t) sq.strm*mem_idx->get_size() + sq.cells[j + get_kpool() - 1].second] = 1;
        }
    }

    for (uint32_t i = 0; i < tab.n_slots; ++i) {
        const int32_t c = tab.cell_of[i];
        if (c >= 0 && !live[c]) {
            tab.slot_of[c] = -1;
            tab.cell_of[i] = -1;
            tab.free.push_back(i);
        }
    }
}

void llama_memory_hybrid_idx::kpool_slot_take(int64_t cell) {
    auto & tab = *kpool_tab;
    if (tab.slot_of[cell] >= 0) {
        return;
    }
    if (tab.free.empty()) {
        kpool_slot_gc();
    }
    GGML_ASSERT(!tab.free.empty() && "more k-pools than slots, see kpool_table_update()");

    const uint32_t slot = tab.free.back();
    tab.free.pop_back();
    tab.slot_of[cell] = slot;
    tab.cell_of[slot] = cell;
}

int32_t llama_memory_hybrid_idx::kpool_slot(int64_t cell) const {
    const int32_t res = kpool_tab->slot_of[cell];
    GGML_ASSERT(res >= 0);
    return res;
}

const std::vector<uint32_t> & llama_memory_hybrid_idx::kpool_slots_free() const {
    return kpool_tab->free;
}

const std::vector<uint32_t> & llama_memory_hybrid_idx::kpool_slots_free(uint32_t n_want) {
    if (kpool_tab->free.size() < n_want) {
        kpool_slot_gc();
    }
    return kpool_tab->free;
}

// Sequences that share cells list the shared pools once each but use one slot for them. Only groupings that differ (a
// sequence that lost its first cells after the copy) can need more slots than the table has
bool llama_memory_hybrid_idx::kpool_table_update(const std::vector<llama_ubatch> & ubatches) {
    if (!kpool_tab || kpool_tab->full || kpool_tab_grow || mem_idx->get_n_stream() != 1) {
        return false;
    }

    uint64_t n_new = 0;
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            n_new += ubatch.n_seq_id[i];
        }
    }

    const auto & cells = mem_idx->get_cells(0);

    uint64_t n_all = n_new;
    uint32_t n_seq = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const size_t n = cells.seq_pos_get(s).size();
        n_all += n;
        n_seq += n > 0;
    }

    const uint32_t kpool = get_kpool();
    if (n_all/kpool <= kpool_tab->n_slots) {
        return false;
    }

    const auto & lay = kpool_layout_update();

    std::vector<uint8_t> seen(cells.size(), 0);
    uint64_t n_pool = n_new/kpool + n_seq + ubatches.size()*mem_idx->get_n_seq_max();
    for (const auto & sq : lay.seqs) {
        for (const uint32_t j : sq.pools) {
            uint8_t & x = seen[sq.cells[j + kpool - 1].second];
            n_pool += x == 0;
            x = 1;
        }
    }

    kpool_tab_grow = n_pool > kpool_tab->n_slots;
    kpool_stale    = kpool_stale || kpool_tab_grow;

    return kpool_tab_grow;
}

// more stale pools than the graph of a batch has room for
bool llama_memory_hybrid_idx::kpool_repool_need() {
    if (!kpool_tab || kpool_tab->bufs.no_alloc) {
        return false;
    }
    if (std::all_of(mem_idx_stale.begin(), mem_idx_stale.end(), [](llama_pos p) { return p == POS_CLEAN; })) {
        return false;
    }
    kpool_layout_update();

    size_t n = 0;
    kpool_stale_each([&](llama_seq_id, size_t) { ++n; });

    return n > KPOOL_STALE_MAX;
}

ggml_tensor * llama_build_kv_gather(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_dev_t dev, ggml_tensor * kv, ggml_tensor * rows) {
    ggml_tensor * args[] = { kv, rows };
    ggml_tensor * res = ggml_custom_4d(ctx, kv->type, kv->ne[0], kv->ne[1], rows->ne[0], rows->ne[1], args, 2,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_kv_gather_rows"));

    // the scheduler would place it next to the cache, on the CPU. That is right only if the GPU cannot read this memory
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == dev && ggml_backend_supports_op(backend, res)) {
            ggml_backend_sched_set_tensor_backend(sched, res, backend);
            break;
        }
    }
    return res;
}

ggml_tensor * llama_build_kpool_mean(ggml_context * ctx, ggml_tensor * rows) {
    const int64_t kpool = rows->ne[1];

    // kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * res = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx, rows, rows->ne[0], rows->ne[2], rows->nb[2], i*rows->nb[1]);
        res = res ? ggml_add(ctx, res, slice) : ggml_cont(ctx, slice);
    }
    return ggml_scale(ctx, res, 1.0f/(float) kpool);
}

// Make all stale pools again, in parts: as a part of the batch's graph they would set the size of the compute buffers
// (100k cells: 60 MiB). The ops are those of the graph, see llama_model_qwen4exp::graph::build_qsa_sel()
bool llama_memory_hybrid_idx::kpool_repool(llama_context * lctx) {
    const auto & lay   = kpool_layout_update();
    const auto & model = kpool_tab->model;

    const uint32_t kpool   = get_kpool();
    const int64_t  n_embd  = hparams_idx.indexer_head_size;
    const int64_t  n_cells = (int64_t) mem_idx->get_size()*mem_idx->get_n_stream();

    std::vector<uint8_t> seen(n_cells, 0);
    std::vector<std::pair<llama_seq_id, uint32_t>> pools; // first member's rank in the sequence
    kpool_stale_each([&](llama_seq_id s, size_t k) {
        const auto &   sq  = lay.seqs[s];
        const uint32_t j   = sq.pools[k];
        const int64_t  rep = (int64_t) sq.strm*mem_idx->get_size() + sq.cells[j + kpool - 1].second;
        if (!seen[rep]) {
            seen[rep] = 1;
            pools.emplace_back(s, j);
            kpool_slot_take(rep);
        }
    });

    const int64_t t_start_us = ggml_time_us();

    lctx->synchronize();

    auto * sched = lctx->get_sched();
    auto * res   = lctx->get_gf_res_reserve();

    const size_t n_part = 4096;
    for (size_t i0 = 0; i0 < pools.size(); i0 += n_part) {
        const int64_t n = std::min(n_part, pools.size() - i0);

        std::vector<int32_t> v_idxs(n*kpool);
        std::vector<int64_t> v_slot(n);
        std::vector<int32_t> v_pos(4*n);
        for (int64_t i = 0; i < n; ++i) {
            const auto & [s, j] = pools[i0 + i];
            const auto &  sq   = lay.seqs[s];
            const int64_t base = (int64_t) sq.strm*mem_idx->get_size();
            for (uint32_t k = 0; k < kpool; ++k) {
                v_idxs[i*kpool + k] = (int32_t) (base + sq.cells[j + k].second);
            }
            v_slot[i] = kpool_slot(base + sq.cells[j + kpool - 1].second);

            const auto & e = mem_idx->get_cells(s).ext_get(sq.cells[j].second);
            v_pos[0*n + i] = sq.cells[j].first;
            v_pos[1*n + i] = e.y;
            v_pos[2*n + i] = e.x;
            v_pos[3*n + i] = sq.cells[j].first;
        }

        ggml_backend_sched_reset(sched);
        res->reset();

        ggml_context * ctx = res->get_ctx();
        ggml_cgraph  * gf  = res->get_gf();

        ggml_tensor * idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n*kpool);
        ggml_tensor * slot = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
        ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*n);
        for (ggml_tensor * t : { idxs, slot, pos }) {
            ggml_set_input(t);
        }

        for (const auto & layer : kpool_tab->layers) {
            ggml_tensor * k = mem_idx->get_k_storage(layer.il);

            ggml_tensor * rows = nullptr;
            if (ggml_backend_dev_t dev = kpool_raw_host_dev(layer.il)) {
                rows = llama_build_kv_gather(ctx, sched, dev, ggml_view_3d(ctx, k, n_embd, 1, n_cells, k->nb[1], k->nb[1], 0), idxs);
                rows = rows->type == GGML_TYPE_F32 ? rows : ggml_cast(ctx, rows, GGML_TYPE_F32);
            } else {
                rows = ggml_get_rows(ctx, ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], 0), idxs);
            }

            ggml_tensor * cur = llama_build_kpool_mean(ctx, ggml_reshape_3d(ctx, rows, n_embd, kpool, n));
            cur = ggml_rms_norm(ctx, cur, model.hparams.f_norm_rms_eps);
            cur = ggml_mul(ctx, cur, model.layers[layer.il].index_k_norm);
            cur = llama_build_rope(ctx, ggml_reshape_3d(ctx, cur, n_embd, 1, n), pos, model.hparams, model.get_rope_params(lctx->get_cparams(), layer.il));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, layer.t, ggml_reshape_2d(ctx, cur, n_embd, n), slot));
        }

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate the compute graph\n", __func__);
            return false;
        }

        ggml_backend_tensor_set(idxs, v_idxs.data(), 0, ggml_nbytes(idxs));
        ggml_backend_tensor_set(slot, v_slot.data(), 0, ggml_nbytes(slot));
        ggml_backend_tensor_set(pos,  v_pos.data(),  0, ggml_nbytes(pos));

        if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: failed to compute the pooled keys\n", __func__);
            return false;
        }
        lctx->synchronize();
    }

    mem_idx_stale_clear();

    LLAMA_LOG_DEBUG("%s: %zu pooled keys in %.1f ms\n", __func__, pools.size(), (ggml_time_us() - t_start_us)/1000.0);

    return true;
}

// the part of a memory update that belongs to the table
bool llama_memory_hybrid_idx::kpool_table_apply(llama_context * lctx) {
    if (kpool_tab_grow) {
        kpool_tab_grow  = false;
        kpool_tab->full = true;
        lctx->synchronize();
        if (!kpool_table_alloc()) {
            return false;
        }
        LLAMA_LOG_INFO("%s: the sequences share cells in different groupings, the table of pooled keys has %u slots now\n", __func__, kpool_tab->n_slots);
    }

    return !kpool_repool_need() || kpool_repool(lctx);
}
