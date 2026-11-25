#include "llama-expert-heatmap.h"
#include "llama-impl.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

int64_t llama_expert_read_sel_ids(const ggml_tensor * t, std::vector<int32_t> & ids) {
    if (!t || !t->data || t->type != GGML_TYPE_I32) {
        return 0;
    }

    const int64_t n_expert_used = t->ne[0];
    const int64_t n_tokens      = t->ne[1];

    ids.resize(n_expert_used * n_tokens);

    const size_t row = n_expert_used*sizeof(int32_t);
    if (t->nb[0] != sizeof(int32_t)) {
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (int64_t j = 0; j < n_expert_used; ++j) {
                ggml_backend_tensor_get(t, ids.data() + i*n_expert_used + j, i*t->nb[1] + j*t->nb[0], sizeof(int32_t));
            }
        }
    } else if (t->nb[1] == row) {
        ggml_backend_tensor_get(t, ids.data(), 0, row*n_tokens);
    } else {
        // the ids are usually a view of the argsort rows (n_expert ints per token): one read of the whole span,
        // not one device read per token (2048 tokens x 48 layers took ~1.5 s per ubatch)
        std::vector<uint8_t> span(ggml_nbytes(t));
        ggml_backend_tensor_get(t, span.data(), 0, span.size());
        for (int64_t i = 0; i < n_tokens; ++i) {
            memcpy(ids.data() + i*n_expert_used, span.data() + i*t->nb[1], row);
        }
    }

    return n_tokens;
}

void llama_expert_read_sel(const std::vector<std::pair<int, ggml_tensor *>> & moe_sel, llama_expert_sel & out) {
    out.n_expert_used = 0;
    out.n_tokens      = 0;
    out.layers.clear();

    // one batched read of every layer's span (one copy and one sync on a GPU), not one read per layer
    // PROBE (temporary): LLAMA_EXPERT_SEL_PER_LAYER=1 reads each layer on its own, as before
    static const bool per_layer = getenv("LLAMA_EXPERT_SEL_PER_LAYER") != nullptr;
    std::vector<const ggml_tensor *> ts;
    std::vector<size_t> offs, sizes, data_offs;
    size_t total = 0;
    for (const auto & [il, t] : moe_sel) {
        if (!per_layer && t && t->data && t->type == GGML_TYPE_I32 && t->nb[0] == sizeof(int32_t)) {
            ts.push_back(t);
            offs.push_back(0);
            sizes.push_back(ggml_nbytes(t));
            data_offs.push_back(total);
            total += ggml_nbytes(t);
        }
    }
    std::vector<uint8_t> span(total);
    ggml_backend_tensor_get_n(ts.data(), span.data(), offs.data(), sizes.data(), data_offs.data(), ts.size());

    size_t k = 0;
    for (const auto & [il, tensor] : moe_sel) {
        std::vector<int32_t> ids;
        int64_t n = 0;
        if (k < ts.size() && ts[k] == tensor) {
            const int64_t n_expert_used = tensor->ne[0];
            n = tensor->ne[1];
            ids.resize(n_expert_used * n);
            for (int64_t i = 0; i < n; ++i) {
                memcpy(ids.data() + i*n_expert_used, span.data() + data_offs[k] + i*tensor->nb[1], n_expert_used*sizeof(int32_t));
            }
            k++;
        } else {
            n = llama_expert_read_sel_ids(tensor, ids);
        }
        if (n == 0) {
            continue;
        }
        out.n_expert_used = (int) tensor->ne[0];
        out.n_tokens      = n;
        out.layers.emplace_back(il, std::move(ids));
    }
}

llama_expert_heatmap::llama_expert_heatmap(
        int n_layers, int n_experts,
        float decay_rate, int log_period, int hot_s) :
    n_layers(n_layers),
    n_experts(n_experts),
    hot_s(hot_s),
    decay_rate(decay_rate),
    log_period(log_period),
    tokens_total(0),
    heat(n_layers * n_experts, 0.0f) {
}

void llama_expert_heatmap::update(int layer_idx, const int32_t * expert_ids, int n_expert_used, int n_tokens) {
    float * layer_heat = heat.data() + layer_idx * n_experts;

    for (int t = 0; t < n_tokens; t++) {
        for (int e = 0; e < n_expert_used; e++) {
            int32_t id = expert_ids[t * n_expert_used + e];
            if (id >= 0 && id < n_experts) {
                layer_heat[id] += 1.0f;
            }
        }
    }
}
void llama_expert_heatmap::update_batch(const llama_expert_sel & sel, int64_t n_tokens) {
    n_tokens = std::min(n_tokens, sel.n_tokens);
    if (n_tokens <= 0 || sel.layers.empty()) {
        return;
    }

    decay_all(n_tokens);

    for (const auto & [il, ids] : sel.layers) {
        update(il, ids.data(), sel.n_expert_used, (int) n_tokens);
    }

    // diagnostic: LLAMA_EXPERT_SEL_DUMP=<file> appends every counted selection, for offline replay.
    // record: i32 n_tokens, n_layers, n_expert_used, then per layer i32 il and n_tokens x n_expert_used ids
    static FILE * dump = getenv("LLAMA_EXPERT_SEL_DUMP") ? fopen(getenv("LLAMA_EXPERT_SEL_DUMP"), "ab") : nullptr;
    if (dump) {
        const int32_t hdr[3] = { (int32_t) n_tokens, (int32_t) sel.layers.size(), (int32_t) sel.n_expert_used };
        fwrite(hdr, sizeof(int32_t), 3, dump);
        for (const auto & [il, ids] : sel.layers) {
            const int32_t l = il;
            fwrite(&l, sizeof(int32_t), 1, dump);
            fwrite(ids.data(), sizeof(int32_t), (size_t) n_tokens * sel.n_expert_used, dump);
        }
        fflush(dump);
    }

    tokens_total += n_tokens;
    if (log_period > 0 && tokens_total / log_period > (tokens_total - n_tokens) / log_period) {
        log();
    }
}

void llama_expert_heatmap::update_from_graph(const std::vector<std::pair<int, ggml_tensor *>> & moe_sel_experts) {
    llama_expert_sel sel;
    llama_expert_read_sel(moe_sel_experts, sel);
    update_batch(sel, sel.n_tokens);
}

void llama_expert_heatmap::decay_all(int64_t n_tokens) {
    if (n_tokens <= 0) {
        return;
    }
    const float d = powf(decay_rate, (float) n_tokens);
    for (int i = 0; i < n_layers * n_experts; i++) {
        heat[i] *= d;
    }
}

void llama_expert_heatmap::log() const {
    LLAMA_LOG("=== Expert heatmap (tokens %" PRId64 ") ===\n", tokens_total);

    for (int l = 0; l < n_layers; l++) {
        const float * layer_heat = heat.data() + l * n_experts;
        int active_count = 0;
        float max_heat = 0.0f;
        int max_id = -1;

        for (int e = 0; e < n_experts; e++) {
            if (layer_heat[e] > 0.01f) {
                active_count++;
            }
            if (layer_heat[e] > max_heat) {
                max_heat = layer_heat[e];
                max_id = e;
            }
        }

        if (active_count > 0) {
            LLAMA_LOG("  layer %3d: %d warm experts, max heat=%.2f (expert %d)",
                l, active_count, max_heat, max_id);

            auto top = get_top_s(l, 8);
            LLAMA_LOG("  top-8=");
            for (size_t i = 0; i < top.size(); i++) {
                LLAMA_LOG("%s%d", i > 0 ? "," : "{", top[i]);
            }
            LLAMA_LOG("}\n");
        }
    }
}

float llama_expert_heatmap::get_score(int layer_idx, int expert_id) const {
    if (layer_idx < 0 || layer_idx >= n_layers || expert_id < 0 || expert_id >= n_experts) {
        return 0.0f;
    }
    return heat[layer_idx * n_experts + expert_id];
}

std::vector<int> llama_expert_heatmap::get_top_s(int layer_idx, int s) const {
    std::vector<int> result;
    if (layer_idx < 0 || layer_idx >= n_layers || s <= 0) {
        return result;
    }

    const float * layer_heat = heat.data() + layer_idx * n_experts;

    std::vector<int> indices(n_experts);
    for (int i = 0; i < n_experts; i++) {
        indices[i] = i;
    }

    int k = std::min(s, n_experts);
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
        [layer_heat](int a, int b) {
            return layer_heat[a] > layer_heat[b];
        });

    result.assign(indices.begin(), indices.begin() + k);
    return result;
}
