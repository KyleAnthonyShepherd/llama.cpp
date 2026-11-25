#include "llama-expert-tier.h"
#include "llama-ext.h"
#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {
    struct tier_entry {
        ggml_tensor * dst_hot;    // [ne0, ne1, hot_s]
        ggml_tensor * hot_lut;    // f32 [n_experts]
        ggml_tensor * cold_mask;  // f32 [n_experts] (read as int zero-check by cold op)
        ggml_tensor * stage = nullptr; // [ne0, ne1, fetch slots] or nullptr
    };

    // the expert weights of one FFN, for the fetch plan op (stable address: the op keeps a pointer)
    struct fetch_ffn {
        std::vector<ggml_tensor *> ws;
    };
    std::deque<fetch_ffn> g_fetch_ffns;
    std::unordered_map<ggml_tensor *, fetch_ffn *> g_fetch_by_w;
    ggml_backend_t g_fetch_backend = nullptr;

    struct fetch_stats {
        std::atomic<int64_t> visits{0}, planned{0}, experts{0}, cold{0};
        std::atomic<int64_t> bytes{0}, us{0};
    } g_fetch_st;

    std::mutex g_mtx;
    std::unordered_map<ggml_tensor *, tier_entry> g_table;

    // host per-expert scale -> its device copy in the hot store
    std::unordered_map<ggml_tensor *, ggml_tensor *> g_scale_dev;

    std::atomic<int32_t> g_max_tokens{(int32_t) LLAMA_EXPERT_TIER_MAX_TOKENS_DEFAULT};

    // One layer's gate/up/down are three calls that pass the same router selection, so the
    // flatten and both gathers off it are identical across them. Hold the last one and reuse
    // it. Keyed on the selection AND the layer's LUT so a stale hit is not possible.
    // Only valid inside one graph build: the tensors live in the graph's own context, which
    // llm_graph_result::reset() throws away - hence llama_expert_tier_reset_graph().
    struct tier_memo {
        ggml_tensor * selected = nullptr;
        ggml_tensor * hot_lut  = nullptr;
        ggml_tensor * flat_ids = nullptr;
        ggml_tensor * ids_hot  = nullptr;
        // fetch plan of the current visit
        ggml_tensor * plan_sel  = nullptr; // the selection the plan was built for
        ggml_tensor * ids_stage = nullptr; // i32 [n_expert_used, n_tokens], staging slot or -1
        ggml_tensor * cold_eff  = nullptr; // i32 [n_experts], cold and not fetched
    };

    thread_local tier_memo g_memo;
}

void llama_expert_tier_register(ggml_tensor * src,
                                ggml_tensor * dst_hot,
                                ggml_tensor * hot_lut,
                                ggml_tensor * cold_mask) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_table[src] = {dst_hot, hot_lut, cold_mask, nullptr};
}

void llama_expert_tier_register_scale(ggml_tensor * host, ggml_tensor * dev) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_scale_dev[host] = dev;
}

void llama_expert_tier_register_stage(ggml_tensor * src, ggml_tensor * stage, ggml_backend_t backend) {
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_table.find(src);
    if (it != g_table.end()) {
        it->second.stage = stage;
    }
    g_fetch_backend = backend;
}

void llama_expert_tier_clear() {
    llama_expert_tier_fetch_log();
    std::lock_guard<std::mutex> lk(g_mtx);
    g_table.clear();
    g_scale_dev.clear();
    g_fetch_by_w.clear();
    g_fetch_ffns.clear();
    g_fetch_backend = nullptr;
    g_memo = {};
}

void llama_expert_tier_reset_graph() {
    g_memo = {};
}

// a later visit of a shared layer weight (looped layers) holds a whole-tensor view of it
static ggml_tensor * tier_key(ggml_tensor * w) {
    return w->view_src && w->view_offs == 0 && w->type == w->view_src->type && ggml_are_same_shape(w, w->view_src) ? w->view_src : w;
}

ggml_tensor * llama_expert_tier_scale_dev(ggml_tensor * w_s) {
    if (w_s == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_scale_dev.find(tier_key(w_s));
    return it != g_scale_dev.end() ? it->second : w_s;
}

bool llama_expert_tier_has(ggml_tensor * w) {
    std::lock_guard<std::mutex> lk(g_mtx);
    return g_table.find(tier_key(w)) != g_table.end();
}

// Raise the limit to n_tokens, or lower it to what MMVQ serves for a weight type that has no MMQ path on its
// device (the generic per-expert fallback is correct but syncs the stream), see ggml_backend_cuda_mmid_tier_max_batch
int32_t llama_expert_tier_widen(int32_t n_tokens) {
    typedef int (*tier_max_t)(ggml_backend_dev_t dev, enum ggml_type type, int n_tokens);

    std::lock_guard<std::mutex> lk(g_mtx);

    const int32_t cur  = g_max_tokens.load(std::memory_order_relaxed);
    int32_t       safe = std::max(cur, n_tokens);
    for (const auto & [w, ent] : g_table) {
        ggml_backend_buffer_t      buf  = ent.dst_hot ? ent.dst_hot->buffer : nullptr;
        ggml_backend_dev_t         dev  = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
        ggml_backend_reg_t         reg  = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto                       fn   = reg ? (tier_max_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmid_tier_max_batch") : nullptr;

        if (fn) {
            safe = std::min(safe, (int32_t) fn(dev, w->type, safe));
        }
    }

    if (!g_table.empty() && safe != cur) {
        LLAMA_LOG_INFO("%s: expert tier limit %d -> %d tokens per batch (asked for %d)\n", __func__, cur, safe, n_tokens);
        g_max_tokens.store(safe, std::memory_order_relaxed);
    }

    return g_max_tokens.load(std::memory_order_relaxed);
}

int32_t llama_expert_tier_max_tokens(void) {
    return g_max_tokens.load(std::memory_order_relaxed);
}

void llama_expert_tier_set_max_tokens(int32_t n) {
    g_max_tokens.store(n > 0 ? n : (int32_t) LLAMA_EXPERT_TIER_MAX_TOKENS_DEFAULT,
            std::memory_order_relaxed);
}

// Gather a per-expert f32 LUT into a per-(draw, token) tensor [1, n_expert_used, n_tokens],
// broadcastable against a mul_mat_id output of shape [out, n_eu, n_tok].
// The flatten-then-1d-get_rows pattern avoids the ggml_repeat_4d + view_2d strides that the
// CUDA mul_mat_id kernel mishandles on multi-token ubatches.
static ggml_tensor * gather_per_draw(ggml_context * ctx,
                              ggml_tensor * lut,
                              ggml_tensor * flat_ids,
                              int n_experts,
                              int n_expert_used,
                              int n_tokens) {
    ggml_tensor * r = ggml_get_rows(ctx, ggml_reshape_2d(ctx, lut, 1, n_experts), flat_ids);

    return ggml_reshape_3d(ctx, r, 1, n_expert_used, n_tokens);
}

static bool tier_lookup(ggml_tensor * w, int64_t n_tokens, tier_entry & ent) {
    const int64_t n_tokens_max = llama_expert_tier_max_tokens();
    if (n_tokens > n_tokens_max || !ggml_is_quantized(w->type)) {
        // one-shot: a silently bypassed tier looks exactly like an engaged one
        static bool logged = false;
        if (!logged && llama_expert_tier_has(w)) {
            logged = true;
            LLAMA_LOG_WARN("%s: expert tier bypassed: n_tokens=%d (max %d), %s is %s\n",
                    __func__, (int) n_tokens, (int) n_tokens_max, w->name, ggml_type_name(w->type));
        }
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_table.find(tier_key(w));
        if (it == g_table.end()) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                LLAMA_LOG_WARN("%s: expert tier bypassed: %s has no registered hot store\n", __func__, w->name);
            }
            return false;
        }
        ent = it->second;
    }

    {
        static bool logged = false;
        if (!logged) {
            logged = true;
            LLAMA_LOG_INFO("%s: expert tier engaged: n_tokens=%d, %s\n", __func__, (int) n_tokens, w->name);
        }
    }

    return true;
}

bool llama_expert_tier_serves(ggml_tensor * w, int64_t n_tokens) {
    tier_entry ent;
    return tier_lookup(w, n_tokens, ent);
}

// The flatten and the gathers off it are the same for all expert matmuls of a layer, which pass the same
// router selection. Build them once and reuse (see tier_memo).
// ggml_cont defends against argsort views that may not be contiguous.
static void tier_memo_update(ggml_context * ctx, const tier_entry & ent, ggml_tensor * ids, int n_experts) {
    const int n_expert_used = (int) ids->ne[0];
    const int n_tokens      = (int) ids->ne[1];

    if (g_memo.selected != ids || g_memo.hot_lut != ent.hot_lut) {
        ggml_tensor * flat_ids = ggml_reshape_1d(ctx,
            ggml_cont(ctx, ids), n_expert_used * n_tokens);

        // hot_lut[e] = the expert's slot, -1 for a cold one, which mul_mat_id skips (its rows are 0).
        // Small integers, exact in f32, so the cast back is exact.
        ggml_tensor * base = gather_per_draw(ctx, ent.hot_lut, flat_ids, n_experts, n_expert_used, n_tokens);

        g_memo.selected = ids;
        g_memo.hot_lut  = ent.hot_lut;
        g_memo.flat_ids = flat_ids;
        g_memo.ids_hot  = ggml_cast(ctx, ggml_reshape_2d(ctx, base, n_expert_used, n_tokens), GGML_TYPE_I32);
    }
}

int llama_expert_tier_fetch_slots(void) {
    static const int n = [] {
        const char * e = getenv("LLAMA_EXPERT_FETCH");
        return e ? std::max(0, atoi(e)) : 0;
    }();
    return n;
}

static double fetch_env(const char * name, double def) {
    const char * e = getenv(name);
    return e ? atof(e) : def;
}

// One visit: count the rows of each cold expert, move the experts that cost the CPU more than the link to the
// fetch lane (most rows first) while the link stays below the CPU's remaining time, write the staging ids and
// the reduced cold mask, and queue the uploads on the compute stream.
static void tier_plan_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();

    static const double pcie_bps = fetch_env("LLAMA_EXPERT_FETCH_PCIE_GBS", 9.5) * 1e9;
    static const double cpu_bps  = fetch_env("LLAMA_EXPERT_FETCH_CPU_GBS", 30.0) * 1e9;
    static const double row_s_b  = fetch_env("LLAMA_EXPERT_FETCH_ROW_US_MB", 7.8) * 1e-6 / 1e6; // CPU s per row per weight byte

    const fetch_ffn   * ffn  = (const fetch_ffn *) userdata;
    const ggml_tensor * ids  = dst->src[0];
    const ggml_tensor * mask = dst->src[1];

    const int n_eu  = (int) ids->ne[0];
    const int n_tok = (int) ids->ne[1];
    const int n_exp = (int) mask->ne[0];

    int32_t * st = (int32_t *) dst->data;
    int32_t * ce = st + (size_t) n_eu * n_tok;
    const int32_t * cm = (const int32_t *) mask->data;

    std::vector<ggml_tensor *> stages(ffn->ws.size(), nullptr);
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        for (size_t i = 0; i < ffn->ws.size(); ++i) {
            auto it = g_table.find(tier_key(ffn->ws[i]));
            stages[i] = it != g_table.end() ? it->second.stage : nullptr;
            bytes += ffn->ws[i]->nb[2];
        }
    }
    int n_slots = INT32_MAX;
    for (ggml_tensor * s : stages) {
        n_slots = s ? std::min(n_slots, (int) s->ne[2]) : 0;
    }
    if (g_fetch_backend == nullptr) {
        n_slots = 0;
    }

    std::vector<int32_t> cnt(n_exp, 0);
    for (int t = 0; t < n_tok; ++t) {
        for (int j = 0; j < n_eu; ++j) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + j*ids->nb[0]);
            if (e >= 0 && e < n_exp && cm[e] != 0) {
                cnt[e]++;
            }
        }
    }

    std::vector<int32_t> order;
    double t_cpu = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        if (cnt[e] > 0) {
            order.push_back(e);
            t_cpu += bytes/cpu_bps + cnt[e]*bytes*row_s_b;
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return cnt[a] > cnt[b]; });

    std::vector<int32_t> slot(n_exp, -1);
    double t_pcie = 0.0;
    int k = 0;
    for (int32_t e : order) {
        if (k >= n_slots) {
            break;
        }
        const double c = bytes/cpu_bps + cnt[e]*bytes*row_s_b;
        const double p = bytes/pcie_bps;
        if (t_pcie + p > t_cpu - c) {
            break;
        }
        t_pcie += p;
        t_cpu  -= c;
        slot[e] = k++;
    }

    for (int t = 0; t < n_tok; ++t) {
        for (int j = 0; j < n_eu; ++j) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + j*ids->nb[0]);
            st[t*n_eu + j] = e >= 0 && e < n_exp ? slot[e] : -1;
        }
    }
    for (int e = 0; e < n_exp; ++e) {
        ce[e] = cm[e] != 0 && slot[e] < 0 ? 1 : 0;
    }

    for (int e = 0; e < n_exp; ++e) {
        if (slot[e] < 0) {
            continue;
        }
        for (size_t i = 0; i < ffn->ws.size(); ++i) {
            const ggml_tensor * w = ffn->ws[i];
            ggml_backend_tensor_set_async(g_fetch_backend, stages[i], (const char *) w->data + (size_t) e*w->nb[2],
                    (size_t) slot[e]*stages[i]->nb[2], w->nb[2]);
        }
    }

    g_fetch_st.visits++;
    g_fetch_st.cold    += (int64_t) order.size();
    g_fetch_st.planned += k > 0 ? 1 : 0;
    g_fetch_st.experts += k;
    g_fetch_st.bytes   += (int64_t) k * bytes;
    g_fetch_st.us      += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}

void llama_expert_tier_fetch_log(void) {
    const int64_t v = g_fetch_st.visits.load();
    if (v == 0) {
        return;
    }
    LLAMA_LOG("expert fetch: %lld visits, %lld with uploads, %lld of %lld cold experts fetched (%.1f%%), %.1f MiB, plan op %.1f ms (%.1f us per visit)\n",
            (long long) v, (long long) g_fetch_st.planned.load(), (long long) g_fetch_st.experts.load(), (long long) g_fetch_st.cold.load(),
            100.0 * g_fetch_st.experts.load() / std::max<int64_t>(1, g_fetch_st.cold.load()),
            g_fetch_st.bytes.load() / 1048576.0, g_fetch_st.us.load() / 1e3, (double) g_fetch_st.us.load() / v);
}

ggml_tensor * llama_expert_tier_build_plan(ggml_context * ctx,
                                           ggml_tensor * const * ws,
                                           int n_ws,
                                           ggml_tensor * ids,
                                           int64_t n_tokens) {
    static const int64_t min_tokens = (int64_t) fetch_env("LLAMA_EXPERT_FETCH_MIN_TOKENS", 2);

    g_memo.plan_sel  = nullptr;
    g_memo.ids_stage = nullptr;
    g_memo.cold_eff  = nullptr;

    if (llama_expert_tier_fetch_slots() <= 0 || n_tokens < min_tokens || n_ws <= 0) {
        return nullptr;
    }

    std::vector<ggml_tensor *> wv;
    tier_entry ent0 = {};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        for (int i = 0; i < n_ws; ++i) {
            if (ws[i] == nullptr) {
                continue;
            }
            auto it = g_table.find(tier_key(ws[i]));
            if (it == g_table.end() || it->second.stage == nullptr) {
                return nullptr;
            }
            if (wv.empty()) {
                ent0 = it->second;
            }
            wv.push_back(ws[i]);
        }
        if (wv.empty() || g_fetch_backend == nullptr) {
            return nullptr;
        }
    }

    fetch_ffn * ffn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_fetch_by_w.find(tier_key(wv[0]));
        if (it == g_fetch_by_w.end()) {
            g_fetch_ffns.push_back({wv});
            ffn = &g_fetch_ffns.back();
            g_fetch_by_w[tier_key(wv[0])] = ffn;
        } else {
            ffn = it->second;
        }
    }

    const int64_t n_eu  = ids->ne[0];
    const int64_t n_exp = wv[0]->ne[2];

    ggml_tensor * args[2] = { ids, ent0.cold_mask };
    ggml_tensor * plan = ggml_custom_4d(ctx, GGML_TYPE_I32, n_eu*n_tokens + n_exp, 1, 1, 1, args, 2, tier_plan_op, 1, ffn);
    ggml_set_name(plan, "ffn_moe_fetch_plan");

    g_memo.plan_sel  = ids;
    g_memo.ids_stage = ggml_view_2d(ctx, plan, n_eu, n_tokens, n_eu*sizeof(int32_t), 0);
    g_memo.cold_eff  = ggml_view_1d(ctx, plan, n_exp, n_eu*n_tokens*sizeof(int32_t));

    return plan;
}

ggml_tensor * llama_expert_tier_build_part(ggml_context * ctx,
                                           ggml_tensor * w,
                                           ggml_tensor * cur,
                                           ggml_tensor * ids,
                                           ggml_tensor * w_s,
                                           llama_expert_tier_part part) {
    tier_entry ent;
    if (!tier_lookup(w, cur->ne[2], ent)) {
        return nullptr;
    }

    const int n_experts     = (int) w->ne[2];
    const int n_expert_used = (int) ids->ne[0];
    const int n_tokens      = (int) cur->ne[2];

    if (part != LLAMA_EXPERT_TIER_COLD) {
        w_s = llama_expert_tier_scale_dev(w_s);
    }

    if (part == LLAMA_EXPERT_TIER_HOT) {
        tier_memo_update(ctx, ent, ids, n_experts);

        ggml_tensor * res = ggml_mul_mat_id(ctx, ent.dst_hot, cur, g_memo.ids_hot);
        if (w_s) {
            res = ggml_mul(ctx, res, gather_per_draw(ctx, w_s, g_memo.flat_ids, n_experts, n_expert_used, n_tokens));
        }
        return res;
    }

    const bool planned = g_memo.plan_sel == ids && g_memo.ids_stage != nullptr;

    if (part == LLAMA_EXPERT_TIER_FETCH) {
        GGML_ASSERT(planned && ent.stage != nullptr);
        ggml_tensor * res = ggml_mul_mat_id(ctx, ent.stage, cur, g_memo.ids_stage);
        if (w_s) {
            ggml_tensor * s = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, w_s, 1, n_experts, 1), 1, n_experts, n_tokens, 1);
            res = ggml_mul(ctx, res, ggml_get_rows(ctx, s, ids));
        }
        return res;
    }

    ggml_tensor * res = ggml_mul_mat_id_cold(ctx, w, cur, ids, planned ? g_memo.cold_eff : ent.cold_mask);
    if (w_s) {
        // gathered from the real ids, so this part needs no other input from the hot side
        ggml_tensor * s = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, w_s, 1, n_experts, 1), 1, n_experts, n_tokens, 1);
        res = ggml_mul(ctx, res, ggml_get_rows(ctx, s, ids));
    }
    return res;
}

ggml_tensor * llama_expert_tier_build(ggml_context * ctx,
                                      ggml_tensor * w,
                                      ggml_tensor * cur,
                                      ggml_tensor * ids,
                                      ggml_tensor * w_s) {
    tier_entry ent;
    if (!tier_lookup(w, cur->ne[2], ent)) {
        return nullptr;
    }

    const int n_experts     = (int) w->ne[2];
    const int n_expert_used = (int) ids->ne[0];
    const int n_tokens      = (int) cur->ne[2];

    tier_memo_update(ctx, ent, ids, n_experts);

    // hot path: GPU tier tensor, indexed by hot slot.
    ggml_tensor * hot = ggml_mul_mat_id(ctx, ent.dst_hot, cur, g_memo.ids_hot);

    // cold path: dedicated CPU op that computes ONLY cold-selected experts.
    // ent.cold_mask is f32 [n_experts] with 1.0f = cold; the op treats it
    // as integer-zero-check (0.0f = hot = skip, non-zero = cold = compute).
    ggml_tensor * cold = ggml_mul_mat_id_cold(ctx, w, cur, ids, ent.cold_mask);

    // each draw is non-zero in only one of the two, so the sum is exact
    ggml_tensor * res = ggml_add(ctx, hot, cold);

    // the per-expert quant scale, once on the sum instead of on each part
    if (w_s) {
        res = ggml_mul(ctx, res, gather_per_draw(ctx, w_s, g_memo.flat_ids, n_experts, n_expert_used, n_tokens));
    }

    return res;
}