// fork: K-cache mean centering (--kv-mean-center)
// Included by llama-kv-cache.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of llama-kv-cache.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

bool llama_kv_cache::load_kv_mean_center(const char * path, bool require_q4_0) {
    GGML_ASSERT(path != nullptr);
    GGML_ASSERT(k_bar.empty() && "K-cache mean-centering already loaded");

    ggml_context * ctx_data = nullptr;

    struct gguf_init_params gguf_params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx_data,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, gguf_params);
    if (!ctx_gguf) {
        LLAMA_LOG_ERROR("%s: failed to load K-cache mean-centering bias file from %s\n", __func__, path);
        return false;
    }

    // validate the cache type first, so an unsupported cache type gets its actionable error
    // even when the bias file's basis would also mismatch
    if (require_q4_0) {
        for (const auto & layer : layers) {
            if (layer.k->type != GGML_TYPE_Q4_0) {
                LLAMA_LOG_ERROR("%s: K-cache mean-centering requires K cache type %s, but layer %d has type %s\n",
                        __func__, ggml_type_name(GGML_TYPE_Q4_0), layer.il, ggml_type_name(layer.k->type));
                gguf_free(ctx_gguf);
                ggml_free(ctx_data);
                return false;
            }
        }
    }

    // the bias is only valid in the basis it was measured in: a bias calibrated with the
    // Hadamard K-cache rotation active must be applied with the rotation active, and vice
    // versa. a mismatched basis measurably degrades quantization quality instead of
    // improving it (see tools/kv-mean-center/README.md), so refuse it outright.
    {
        const int64_t idx_k_rot = gguf_find_key(ctx_gguf, "kv_mean_center.k_rot");
        if (idx_k_rot >= 0) {
            if (gguf_get_kv_type(ctx_gguf, idx_k_rot) != GGUF_TYPE_BOOL) {
                LLAMA_LOG_ERROR("%s: bias file %s has a non-boolean kv_mean_center.k_rot key - malformed file\n",
                        __func__, path);
                gguf_free(ctx_gguf);
                ggml_free(ctx_data);
                return false;
            }
            const bool bias_k_rot = gguf_get_val_bool(ctx_gguf, idx_k_rot);
            if (bias_k_rot != (n_rot_k > 0)) {
                LLAMA_LOG_ERROR("%s: bias file %s was calibrated with the K-cache rotation %s, but it is %s "
                        "for this context - recalibrate with matching cache settings "
                        "(or set LLAMA_ATTN_ROT_DISABLE=1 consistently in both)\n",
                        __func__, path,
                        bias_k_rot  ? "active" : "inactive",
                        (n_rot_k > 0) ? "active" : "inactive");
                gguf_free(ctx_gguf);
                ggml_free(ctx_data);
                return false;
            }
        } else {
            LLAMA_LOG_WARN("%s: bias file %s does not record its calibration basis (kv_mean_center.k_rot); "
                    "K-cache rotation is %s for this context - a basis mismatch degrades quality\n",
                    __func__, path, (n_rot_k > 0) ? "active" : "inactive");
        }
    }

    k_bar.resize(layers.size(), nullptr);

    // one ggml context (+ backend buffer) per unique buffer type, so each bias tensor ends up
    // on the same device as the K cache tensor it is subtracted against (see cpy_k())
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }

        ggml_init_params params = {
            /*.mem_size   =*/ layers.size()*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };

        ggml_context * res = ggml_init(params);
        if (res) {
            ctx_map.emplace(buft, res);
            k_bar_ctxs.emplace_back(res);
        }

        return res;
    };

    bool ok = true;
    size_t n_centered = 0;

    for (size_t ikv = 0; ikv < layers.size() && ok; ++ikv) {
        const int32_t il = layers[ikv].il;

        const std::string name = "kv_bar.blk." + std::to_string(il) + ".k";

        ggml_tensor * src = ggml_get_tensor(ctx_data, name.c_str());
        if (!src) {
            // no bias provided for this layer - leave it uncentered
            continue;
        }

        if (src->type != GGML_TYPE_F32) {
            LLAMA_LOG_ERROR("%s: bias tensor %s must be F32 (got %s)\n",
                    __func__, name.c_str(), ggml_type_name(src->type));
            ok = false;
            break;
        }

        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        const int64_t n_head_kv   = hparams.n_head_kv(il);

        if (ggml_nelements(src) != n_embd_head*n_head_kv) {
            LLAMA_LOG_ERROR("%s: bias tensor %s has %" PRId64 " elements, expected %" PRId64 " (n_embd_head_k * n_head_kv)\n",
                    __func__, name.c_str(), ggml_nelements(src), n_embd_head*n_head_kv);
            ok = false;
            break;
        }

        // follow the layer's K cache, which may be in host memory (kv_cpu_layers)
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(layers[ikv].k->buffer);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for K-cache mean-centering bias (layer %d)\n", __func__, il);
            ok = false;
            break;
        }

        ggml_tensor * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_head, n_head_kv);
        ggml_format_name(bias, "kv_bar_l%d", il);

        k_bar[ikv] = bias;
        n_centered++;
    }

    if (ok) {
        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                LLAMA_LOG_ERROR("%s: failed to allocate buffer for K-cache mean-centering bias\n", __func__);
                ok = false;
                break;
            }
            k_bar_bufs.emplace_back(buf);
        }
    }

    if (ok) {
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (!k_bar[ikv]) {
                continue;
            }

            const int32_t il = layers[ikv].il;
            const std::string name = "kv_bar.blk." + std::to_string(il) + ".k";

            ggml_tensor * src = ggml_get_tensor(ctx_data, name.c_str());
            ggml_backend_tensor_set(k_bar[ikv], src->data, 0, ggml_nbytes(k_bar[ikv]));
        }
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx_data);

    if (!ok) {
        // roll back so cpy_k() never observes a half-initialized k_bar
        k_bar.clear();
        k_bar_bufs.clear();
        k_bar_ctxs.clear();

        return false;
    }

    LLAMA_LOG_INFO("%s: loaded K-cache mean-centering bias for %zu / %zu layer(s) from %s\n",
            __func__, n_centered, layers.size(), path);

    return true;
}
