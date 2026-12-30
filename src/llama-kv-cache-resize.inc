// fork: KV cache resize, compaction, placement and relayout (--ctx-max, KV spill)
// Included by llama-kv-cache.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of llama-kv-cache.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

llama_kv_cache::layer_storage llama_kv_cache::build_layer_storage(size_t i, uint32_t n_cells) const {
    const auto & layer = layers[i];

    layer_storage out;

    // 2 tensors (k, v) plus their per-stream views (n_stream == 1 wherever this is used)
    ggml_init_params params = {
        /*.mem_size   =*/ size_t(2u*(1 + n_stream)*ggml_tensor_overhead()),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    out.ctx = ggml_context_ptr(ggml_init(params));
    if (!out.ctx) {
        return out;
    }

    ggml_context * ctx = out.ctx.get();

    // k always exists (only v can be null, for MLA layers)
    out.k = ggml_new_tensor_3d(ctx, layer.k->type, layer.k->ne[0], n_cells, layer.k->ne[2]);
    ggml_format_name(out.k, "%s", layer.k->name);
    out.k_stream = ggml_view_2d(ctx, out.k, out.k->ne[0], n_cells, out.k->nb[1], 0);

    if (layer.v) {
        out.v = ggml_new_tensor_3d(ctx, layer.v->type, layer.v->ne[0], n_cells, layer.v->ne[2]);
        ggml_format_name(out.v, "%s", layer.v->name);
        out.v_stream = ggml_view_2d(ctx, out.v, out.v->ne[0], n_cells, out.v->nb[1], 0);
    }

    return out;
}

size_t llama_kv_cache::resize_peak_bytes(uint32_t n_new) const {
    const uint32_t n_old = get_size();

    if (n_new == n_old || n_old == 0 || other || n_stream != 1) {
        return 0;
    }

    size_t bytes_old = 0;
    size_t hold_max  = 0;

    // layers in host memory stay there when the cache grows, they ask nothing of the device
    for (const auto & [_, buf] : ctxs_bufs) {
        if (ggml_backend_buffer_is_host(buf.get())) {
            continue;
        }
        const size_t bytes = ggml_backend_buffer_get_size(buf.get());

        bytes_old += bytes;
        hold_max   = std::max(hold_max, bytes);
    }

    size_t bytes_new = 0;
    size_t new_max   = 0;

    for (size_t i = 0; i < layers.size(); ++i) {
        if (ggml_backend_buffer_is_host(layers[i].k->buffer)) {
            continue;
        }

        const layer_storage ls = build_layer_storage(i, n_new);
        if (!ls.ctx) {
            return 0;
        }

        const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
                ls.ctx.get(), ggml_backend_buffer_get_type(layers[i].k->buffer));

        bytes_new += bytes;
        new_max    = std::max(new_max, bytes);
    }

    // resize() moves one layer at a time and hands an old buffer back once every layer in it
    // has moved, so what is held peaks either at the start (the whole old cache plus the first
    // new layer) or at the end (the whole new cache plus the last old layer). A cache that
    // lives in a single buffer cannot hand anything back until the last copy lands, which is
    // the same formula with hold_max covering all of it.
    const size_t peak = std::max(bytes_old + new_max, bytes_new + hold_max);

    return peak > bytes_old ? peak - bytes_old : 0;
}

bool llama_kv_cache::resize(uint32_t n_new) {
    const uint32_t n_old = get_size();

    // all layers and the cells are the source's: the source resizes, this cache only follows it
    if (other && shared_src.size() == layers.size()) {
        relink_shared();
        if (get_size() != n_new) {
            LLAMA_LOG_DEBUG("%s: shared cache follows its source at %u cells (asked for %u)\n", __func__, get_size(), n_new);
        }
        return true;
    }

    // TODO: [TAG_KV_CACHE_SHARE_CELLS] lift this once cross-cache cell sharing needs it
    if (other) {
        LLAMA_LOG_WARN("%s: resize() is not supported for a cache that shares cells with another cache\n", __func__);
        return false;
    }

    if (n_stream != 1) {
        LLAMA_LOG_WARN("%s: resize() is only supported for n_stream == 1 (got %u)\n", __func__, n_stream);
        return false;
    }

    if (n_new == n_old) {
        return true;
    }

    if (n_new < n_old) {
        // the cells above n_new go away with the old buffer - the caller must seq_rm()
        // whatever it is not willing to lose before asking for a smaller cache
        for (uint32_t s = 0; s < n_stream; ++s) {
            const uint32_t used_p1 = v_cells[s].used_max_p1();

            if (used_p1 > n_new) {
                LLAMA_LOG_WARN("%s: cannot shrink to %u cells, stream %u still holds data up to cell %u\n",
                        __func__, n_new, s, used_p1);
                return false;
            }
        }
    }

    return relayout(n_new, plan_placement(n_new, n_new < n_old));
}

bool llama_kv_cache::compact_resize(uint32_t n_new) {
    if (n_new >= get_size() || other || n_stream != 1 || v_trans || n_swa == 0) {
        return resize(n_new);
    }

    auto & cells = v_cells[0];

    if (cells.used_max_p1() > n_new) {
        // the cells some sequence can still attend to, in cell order
        std::vector<uint32_t> keep;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i)) {
                continue;
            }
            for (llama_seq_id s = 0; s < (llama_seq_id) LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_has(i, s) && !llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(s) + 1)) {
                    keep.push_back(i);
                    break;
                }
            }
        }

        if (keep.size() > n_new) {
            LLAMA_LOG_WARN("%s: cannot shrink to %u cells, %zu cells are still in the window\n", __func__, n_new, keep.size());
            return false;
        }

        // move the kept rows to the front: keep[j] >= j, so a row is read before anything overwrites it.
        // Each run of neighbouring cells is one read; the rows go back in one write per tensor
        std::vector<std::pair<uint32_t, uint32_t>> runs; // [first, last + 1)
        for (uint32_t i : keep) {
            if (!runs.empty() && runs.back().second == i) {
                runs.back().second++;
            } else {
                runs.emplace_back(i, i + 1);
            }
        }

        slots_reset();

        std::vector<uint8_t> buf;
        for (auto & layer : layers) {
            for (ggml_tensor * t : { layer.k, layer.v }) {
                if (!t) {
                    continue;
                }
                const size_t row = t->nb[1];
                buf.resize(keep.size()*row);
                size_t off = 0;
                for (const auto & [i0, i1] : runs) {
                    ggml_backend_tensor_get(t, buf.data() + off, (size_t) i0*row, (size_t) (i1 - i0)*row);
                    off += (size_t) (i1 - i0)*row;
                }
                ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
            }
        }

        const llama_kv_cells kept = cells.cp(keep);

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i)) {
                cells.rm(i);
            }
        }
        cells.set(0, kept);

        v_heads[0] = (uint32_t) keep.size();

        LLAMA_LOG_DEBUG("%s: moved %zu cells of the window to the front\n", __func__, keep.size());
    }

    return resize(n_new);
}

// Where the movable layers of each device go at n_cells: all on the device, or all in host memory.
// Nothing in between - a mixed layout keeps the device layers AND makes the scheduler stage the
// host ones in a VRAM buffer of its own, so on a card that is nearly full it costs more than it
// frees (measured on a 6 GB card: 7 of 16 layers in host memory was 2x slower than either end).
// A device that reports 0 free tells us nothing, so its layers stay where they are and the
// allocator decides - relayout() puts in host memory what the device refuses.
std::vector<ggml_backend_buffer_type_t> llama_kv_cache::plan_placement(uint32_t n_cells, bool allow_back, bool force_back) const {
    const size_t n = layers.size();

    std::vector<ggml_backend_buffer_type_t> cur(n);
    for (size_t i = 0; i < n; ++i) {
        cur[i] = ggml_backend_buffer_get_type(layers[i].k->buffer);
    }

    // per device: what its layers want at n_cells, what they hold now, and what it reports free
    std::map<ggml_backend_dev_t, int64_t> want;
    std::map<ggml_backend_dev_t, int64_t> held;
    std::map<ggml_backend_dev_t, int64_t> free_mem;

    std::vector<ggml_backend_dev_t> devs(n, nullptr);

    for (size_t i = 0; i < n; ++i) {
        if (!layers[i].buft_dev) {
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(layers[i].buft_dev);

        const layer_storage ls = build_layer_storage(i, n_cells);
        if (!dev || !ls.ctx) {
            continue;
        }

        devs[i] = dev;

        want[dev] += (int64_t) ggml_backend_alloc_ctx_tensors_from_buft_size(ls.ctx.get(), layers[i].buft_dev);
        held[dev] += cur[i] == layers[i].buft_dev ? (int64_t) ggml_nbytes(layers[i].k) + (layers[i].v ? (int64_t) ggml_nbytes(layers[i].v) : 0) : 0;

        if (free_mem.find(dev) == free_mem.end()) {
            free_mem[dev] = (int64_t) llama_dev_free_vram(dev);
        }
    }

    if (free_mem.empty()) {
        return cur;
    }

    const int64_t margin = (int64_t) model.kv_spill_margin();

    std::vector<ggml_backend_buffer_type_t> t = cur;

    for (const auto & [dev, free] : free_mem) {
        if (free <= 0) {
            continue; // no usable figure: leave the layers where they are
        }

        // relayout() frees the old buffers before it takes the new ones, so what they hold counts
        const int64_t have = free + held.at(dev);

        const bool spill = have < want.at(dev) + margin;

        // a move back has to survive the next growth too, and never comes right after a spill -
        // unless the caller asked for it, which is the other half of a spill it made itself
        const bool back = allow_back && have >= want.at(dev) + (force_back ? margin : 2*margin) &&
            (force_back || ggml_time_us() - t_spill_us >= 60ll*1000*1000);

        LLAMA_LOG_DEBUG("%s: %s: %lld MiB free + %lld MiB held, layers want %lld MiB, keeping %lld MiB -> %s\n",
                __func__, ggml_backend_dev_name(dev), (long long) (free >> 20), (long long) (held.at(dev) >> 20),
                (long long) (want.at(dev) >> 20), (long long) (margin >> 20), spill ? "host memory" : "device");

        for (size_t i = 0; i < n; ++i) {
            if (devs[i] != dev) {
                continue;
            }

            if (spill) {
                t[i] = layers[i].buft_host;
            } else if (cur[i] == layers[i].buft_dev || back) {
                t[i] = layers[i].buft_dev;
            }
        }
    }

    return t;
}

bool llama_kv_cache::spill_layers() {
    if (other || n_stream != 1) {
        return false;
    }

    // the K/V slots are the part of a cache in host memory that the device has
    const bool freed = slots_free();

    std::vector<ggml_backend_buffer_type_t> t(layers.size());

    bool spill = false;

    for (size_t i = 0; i < layers.size(); ++i) {
        t[i] = ggml_backend_buffer_get_type(layers[i].k->buffer);

        if (layers[i].buft_dev && t[i] == layers[i].buft_dev) {
            t[i] = layers[i].buft_host;
            spill = true;
        }
    }

    return (spill && relayout(get_size(), t)) || freed;
}

size_t llama_kv_cache::spilled_bytes(size_t budget) const {
    if (other || n_stream != 1) {
        return 0;
    }

    size_t res = 0;
    for (const auto & layer : layers) {
        if (layer.buft_dev && ggml_backend_buffer_get_type(layer.k->buffer) != layer.buft_dev) {
            res += ggml_nbytes(layer.k) + (layer.v ? ggml_nbytes(layer.v) : 0);
        }
    }

    if (slots && !slots_ready()) {
        res += slots_bytes();
    }

    return res <= budget ? res : 0;
}

size_t llama_kv_cache::device_bytes() const {
    size_t res = 0;
    for (const auto & layer : layers) {
        if (layer.buft_dev && ggml_backend_buffer_get_type(layer.k->buffer) == layer.buft_dev) {
            res += ggml_nbytes(layer.k) + (layer.v ? ggml_nbytes(layer.v) : 0);
        }
    }

    return res;
}

bool llama_kv_cache::unspill_layers(bool force) {
    if (other || n_stream != 1) {
        return false;
    }

    if (slots && !slots_ready() && !layers.empty()) {
        return llama_dev_free_vram(model.dev_layer(layers[0].il)) >= slots_bytes() + model.kv_spill_margin() && slots_alloc();
    }

    const auto t = plan_placement(get_size(), true, force);

    bool back = false;

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto buft = ggml_backend_buffer_get_type(layers[i].k->buffer);

        if (t[i] != buft) {
            if (t[i] != layers[i].buft_dev) {
                return false; // the device is short - leave it to the next resize
            }

            back = true;
        }
    }

    return back && relayout(get_size(), t);
}

// Move every layer to n_new cells in the buffer type bufts[i]. The cells both sizes have in common
// are kept: they are read into host memory first, so the old buffers go back before the new ones are
// taken and the device only ever holds one copy of the cache. A layer the device refuses is placed
// in host memory instead (see plan_placement()).
bool llama_kv_cache::relayout(uint32_t n_new, const std::vector<ggml_backend_buffer_type_t> & bufts) {
    const uint32_t n_old = get_size();

    GGML_ASSERT(bufts.size() == layers.size());

    std::vector<ggml_backend_buffer_type_t> bufts_old(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        bufts_old[i] = ggml_backend_buffer_get_type(layers[i].k->buffer);
    }

    if (n_new == n_old && bufts == bufts_old) {
        return true;
    }

    // the new storage of every layer, while nothing is allocated yet: a cache whose layers are not
    // where we expect them is refused before any state changes
    std::vector<layer_storage> ls(layers.size());

    for (size_t i = 0; i < layers.size(); ++i) {
        ls[i] = build_layer_storage(i, n_new);

        if (!ls[i].ctx) {
            LLAMA_LOG_ERROR("%s: failed to create ggml context for layer %zu of the resized kv cache\n", __func__, i);
            return false;
        }
    }

    n_relayout++;
    slots_reset();

    // simulated memory (no_alloc): only the sizes change, there is no data to move
    if (ctxs_bufs.no_alloc) {
        ctxs_bufs.bufs.clear();
        for (size_t i = 0; i < layers.size(); ++i) {
            ctxs_bufs.emplace(std::move(ls[i].ctx), bufts[i], "kv cache");

            layers[i].k = ls[i].k;
            layers[i].v = ls[i].v;

            layers[i].k_stream[0] = ls[i].k_stream;
            layers[i].v_stream[0] = ls[i].v_stream;
        }
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (n_new > n_old) {
                v_cells[s].grow(n_new);
            } else if (n_new < n_old) {
                v_cells[s].shrink(n_new);
            }
        }
        return true;
    }

    // V is transposed when flash attention is off: each of the n_embd_v_gqa "rows" is n_cells
    // contiguous elements, so a resize changes the row stride and the common cells are no longer a
    // contiguous prefix (v_trans implies a non-quantized type, see llama-context.cpp's
    // "quantized V cache requires flash_attn" check)
    auto row_copy = [&](ggml_tensor * dst, const uint8_t * src, uint32_t n_from) {
        const size_t type_size    = ggml_type_size(dst->type);
        const size_t row_old      = (size_t) n_from * type_size;
        const size_t row_new      = (size_t) n_new * type_size;
        const size_t n_embd_v_gqa = ggml_nbytes(dst) / row_new;

        ggml_backend_tensor_set_2d(dst, src, 0, std::min(row_old, row_new), n_embd_v_gqa, row_new, row_old);
    };

    // hold the cells both sizes have in common in host memory while the buffers are replaced
    std::vector<std::vector<uint8_t>> host(layers.size());

    std::vector<size_t> k_bytes(layers.size(), 0);
    std::vector<size_t> v_bytes(layers.size(), 0);

    for (size_t i = 0; i < layers.size(); ++i) {
        auto & layer = layers[i];

        k_bytes[i] = std::min(ggml_nbytes(layer.k), ggml_nbytes(ls[i].k));
        v_bytes[i] = layer.v ? (v_trans ? ggml_nbytes(layer.v) : std::min(ggml_nbytes(layer.v), ggml_nbytes(ls[i].v))) : 0;

        host[i].resize(k_bytes[i] + v_bytes[i]);

        ggml_backend_tensor_get(layer.k, host[i].data(), 0, k_bytes[i]);

        if (v_bytes[i] > 0) {
            ggml_backend_tensor_get(layer.v, host[i].data() + k_bytes[i], 0, v_bytes[i]);
        }
    }

    // everything the cache held is in host memory now, so the old buffers can go
    ctxs_bufs.bufs.clear();

    bool ok = true;

    for (size_t i = 0; i < layers.size(); ++i) {
        auto & layer = layers[i];

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ls[i].ctx.get(), bufts[i]);

        // the device refused it: host memory is the fallback, and it is what spills a device whose
        // free figure says nothing (see plan_placement())
        if (!buf && bufts[i] != layers[i].buft_host) {
            LLAMA_LOG_INFO("%s: layer %zu does not fit in %s at %u cells, placing it in host memory\n",
                    __func__, i, ggml_backend_buft_name(bufts[i]), n_new);

            buf = ggml_backend_alloc_ctx_tensors_from_buft(ls[i].ctx.get(), layers[i].buft_host);
        }

        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate layer %zu of the resized kv cache at %u cells\n", __func__, i, n_new);

            ok = false;
            break;
        }

        ggml_backend_buffer_clear(buf, 0);

        ggml_backend_tensor_set(ls[i].k, host[i].data(), 0, k_bytes[i]);

        if (v_bytes[i] > 0) {
            if (!v_trans) {
                ggml_backend_tensor_set(ls[i].v, host[i].data() + k_bytes[i], 0, v_bytes[i]);
            } else {
                row_copy(ls[i].v, host[i].data() + k_bytes[i], n_old);
            }
        }

        host[i].clear();
        host[i].shrink_to_fit();

        ctxs_bufs.bufs.emplace_back(std::move(ls[i].ctx), ggml_backend_buffer_ptr(buf));

        layer.k = ls[i].k;
        layer.v = ls[i].v;

        layer.k_stream[0] = ls[i].k_stream;
        layer.v_stream[0] = ls[i].v_stream;
    }

    if (!ok) {
        // host memory could not hold a layer either - the cache no longer has all of its cells
        LLAMA_LOG_ERROR("%s: the kv cache is left incomplete after a failed resize to %u cells\n", __func__, n_new);

        return false;
    }

    // resize the cell metadata, keeping the surviving prefix (n_stream == 1, checked by resize())
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (n_new > n_old) {
            v_cells[s].grow(n_new);
        } else if (n_new < n_old) {
            v_cells[s].shrink(n_new);
        }
    }

    int                n_host = 0;
    ggml_backend_dev_t dev    = nullptr;

    for (size_t i = 0; i < layers.size(); ++i) {
        const bool is_host = ggml_backend_buffer_is_host(layers[i].k->buffer);

        n_host += is_host ? 1 : 0;

        if (layers[i].buft_dev) {
            dev = dev ? dev : ggml_backend_buft_get_device(layers[i].buft_dev);

            if (is_host && bufts_old[i] == layers[i].buft_dev) {
                t_spill_us = ggml_time_us();
            }
        }
    }

    LLAMA_LOG_INFO("%s: kv resize %u -> %u cells, %d/%zu layers in host memory, VRAM free %zu MiB\n",
            __func__, n_old, n_new, n_host, layers.size(), dev ? llama_dev_free_vram(dev)/1024/1024 : 0);

    {
        std::map<std::string, size_t> by_name;

        for (const auto & [_, buf] : ctxs_bufs) {
            by_name[ggml_backend_buffer_name(buf.get())] += ggml_backend_buffer_get_size(buf.get());
        }

        for (const auto & [name, bytes] : by_name) {
            LLAMA_LOG_DEBUG("%s: %10s KV buffer size = %8.2f MiB\n", __func__, name.c_str(), bytes/1024.0/1024.0);
        }
    }

    return true;
}
