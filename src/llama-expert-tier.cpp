#include "llama-expert-tier.h"
#include "llama-expert-hotstore.h"
#include "llama-ext.h"
#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
    struct tier_entry {
        ggml_tensor * dst_hot;    // [ne0, ne1, hot_s]
        ggml_tensor * hot_lut;    // f32 [n_experts]
        ggml_tensor * cold_mask;  // f32 [n_experts] (read as int zero-check by cold op)
        int           il = -1;    // layer of the weight in the hot store
    };

    // the expert weights of one FFN, for the fetch plan op (stable address: the op keeps a pointer)
    struct fetch_ffn {
        std::vector<ggml_tensor *> ws;  // model tensors
        std::vector<ggml_tensor *> dst; // their hot tensors
        int il = -1;
    };
    std::deque<fetch_ffn> g_fetch_ffns;
    std::unordered_map<ggml_tensor *, fetch_ffn *> g_fetch_by_w;
    ggml_backend_t          g_fetch_backend = nullptr;
    llama_expert_hotstore * g_store         = nullptr;

    // --expert-fetch: -1 auto, 0 off, N = at most N uploads per visit. g_fetch_max is what auto resolved to
    std::atomic<int32_t> g_fetch_req{0};
    int32_t              g_fetch_max = 0;

    // below this batch the third part and the upload wait cost more than the CPU time they save (speculative verify,
    // hydra steps: -17..-20% decode at 2-8 tokens, PLAN-fetch-lane.md section 6.3)
    constexpr int64_t FETCH_MIN_TOKENS = LLAMA_EXPERT_FETCH_MIN_TOKENS;
    // the lane is measured up to here; a larger batch takes the full expert upload
    constexpr int32_t FETCH_TIER_CAP = 512;

    // Cost model of the lane. The rates start from the probe at load and follow the measured uploads and cold parts.
    struct fetch_rates {
        double bulk_bps = 0.0; // single slices with nothing else running (probe): the full upload's rate
        double pcie_bps = 0.0; // the worker's uploads during lane batches
        double row_s_b  = 0.0; // CPU s per row per weight byte of the cold part
        int    n_pcie   = 0;
        int    n_row    = 0;
        int32_t limit   = 0;   // largest batch where the lane beats the full upload
        bool    fixed   = false;
        double  eff     = 1.0; // measured lane visit time / modeled, for the limit
        int     n_eff   = 0;
    } g_rate;
    constexpr double FETCH_CPU_BPS = 30e9; // first read of an expert's bytes by the CPU, small next to the rows

    struct fetch_stats {
        std::atomic<int64_t> visits{0}, planned{0}, experts{0}, cold{0};
        std::atomic<int64_t> bytes{0}, us{0}, wait_us{0};
    } g_fetch_st;

    // Upload worker: a pageable cudaMemcpyAsync blocks the calling thread for the whole copy, so the uploads run on a
    // thread and a stream of their own while the CPU computes the cold experts.
    struct fetch_copy {
        ggml_tensor * dst;
        size_t        offs;
        const void *  src;
        size_t        size;
    };
    struct fetch_worker {
        ggml_backend_t       up      = nullptr; // own stream on the compute device
        ggml_backend_event_t ev_free = nullptr; // compute stream: the work that reads the old slot contents is done
        ggml_backend_event_t ev_done = nullptr; // upload stream: this visit's slots are filled
        std::thread             th;
        std::mutex              m;
        std::condition_variable cv;
        std::vector<fetch_copy> job;
        int64_t n_post   = 0;
        int64_t n_done   = 0;
        bool    stop     = false;
        int64_t up_us    = 0; // time and size of the last job's uploads
        size_t  up_bytes = 0;

        // fetch_worker_free() joins the thread. When the process exits without it (Ctrl+Break, a closed console, a
        // second Ctrl+C), ExitProcess has already killed the thread: a joinable std::thread here would call terminate()
        ~fetch_worker() {
            if (th.joinable()) {
                th.detach();
            }
        }

        void run() {
            for (;;) {
                std::vector<fetch_copy> cur;
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return stop || n_post > n_done; });
                    if (stop) {
                        return;
                    }
                    cur.swap(job);
                }
                // wait on the host, so the time below is the copies alone
                ggml_backend_event_synchronize(ev_free);
                const auto t0 = std::chrono::steady_clock::now();
                size_t n = 0;
                for (const auto & c : cur) {
                    ggml_backend_tensor_set_async(up, c.dst, c.src, c.offs, c.size);
                    n += c.size;
                }
                ggml_backend_synchronize(up);
                const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
                ggml_backend_event_record(ev_done, up);
                {
                    std::lock_guard<std::mutex> lk(m);
                    up_us    = us;
                    up_bytes = n;
                    n_done++;
                }
                cv.notify_all();
            }
        }
    };
    std::unique_ptr<fetch_worker> g_worker;
    bool g_fetch_posted = false; // the current visit handed uploads to the worker
    bool g_fetch_ab_off = false; // PROBE, see llama_expert_tier_reset_graph()

    // the current visit, from the plan op to the wait op
    struct visit_state {
        int    n_tok = 0, n_cold = 0, k = 0, cpu_exp = 0, cpu_rows = 0;
        double bytes = 0, t_cpu_all = 0, t_cpu_left = 0, t_pcie = 0;
        std::chrono::steady_clock::time_point t_plan_start, t_plan_end;
    } g_vt;
    // PROBE (LLAMA_EXPERT_FETCH_TRACE=<file>): plan vs measured time per visit
    FILE * g_trace = nullptr;

    std::mutex g_mtx;
    std::unordered_map<ggml_tensor *, tier_entry> g_table;

    // host per-expert scale -> its device copy in the hot store
    std::unordered_map<ggml_tensor *, ggml_tensor *> g_scale_dev;

    std::atomic<int32_t> g_max_tokens{(int32_t) LLAMA_EXPERT_TIER_MAX_TOKENS_DEFAULT};
    std::atomic<int32_t> g_split_tokens{0};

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
        ggml_tensor * ids_stage = nullptr; // i32 [n_expert_used, n_tokens], hot slot of a fetched expert or -1
        ggml_tensor * cold_eff  = nullptr; // i32 [n_experts], cold and not fetched
    };

    thread_local tier_memo g_memo;
}

void llama_expert_tier_register(ggml_tensor * src,
                                ggml_tensor * dst_hot,
                                ggml_tensor * hot_lut,
                                ggml_tensor * cold_mask,
                                int il) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_table[src] = {dst_hot, hot_lut, cold_mask, il};
}

void llama_expert_tier_register_scale(ggml_tensor * host, ggml_tensor * dev) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_scale_dev[host] = dev;
}

static int32_t fetch_limit_calc();

void llama_expert_tier_set_fetch(int32_t n) {
    g_fetch_req.store(n, std::memory_order_relaxed);
}

void llama_expert_tier_set_bulk_rate(double bps) {
    if (bps > g_rate.bulk_bps && !g_rate.fixed) {
        g_rate.bulk_bps = bps;
        g_rate.limit    = fetch_limit_calc();
    }
}

bool llama_expert_tier_fetch_on(void) {
    return g_fetch_req.load(std::memory_order_relaxed) != 0;
}

void llama_expert_tier_register_fetch(llama_expert_hotstore * store, ggml_backend_t backend, double probe_bps, bool pinned) {
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_store         = store;
        g_fetch_backend = backend;
    }
    const int32_t req = g_fetch_req.load(std::memory_order_relaxed);
    // auto: the cost model and the free slots limit a visit; this only bounds one job of the worker
    g_fetch_max = req > 0 ? req : 64;

    // the rates outlive a resize of the store; the first registration starts them from the probe
    if (g_rate.bulk_bps <= 0.0) {
        g_rate.bulk_bps = probe_bps > 0.0 ? probe_bps : 10e9;
        g_rate.pcie_bps = g_rate.bulk_bps;
        // fitted on the pageable lane (PLAN-fetch-lane.md section 6.3), refit from the cold parts of the first visits
        g_rate.row_s_b  = (pinned ? 7.8 : 14.0) * 1e-12;
        // debug override: LLAMA_EXPERT_FETCH_RATES=<upload GB/s>,<cold row us/MB>[,<bulk GB/s>] fixes the rates, so
        // the plans and repeat runs do not depend on timing
        if (const char * e = getenv("LLAMA_EXPERT_FETCH_RATES")) {
            double up = 0.0, row = 0.0, bulk = 0.0;
            const int n = sscanf(e, "%lf,%lf,%lf", &up, &row, &bulk);
            if (n >= 2 && up > 0.0 && row > 0.0) {
                g_rate.pcie_bps = up * 1e9;
                g_rate.row_s_b  = row * 1e-12;
                g_rate.bulk_bps = n >= 3 && bulk > 0.0 ? bulk * 1e9 : g_rate.bulk_bps;
                g_rate.fixed    = true;
            }
        }
        g_rate.limit = fetch_limit_calc();
    }

    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    if (dev && !g_worker) {
        auto w = std::make_unique<fetch_worker>();
        w->up      = ggml_backend_dev_init(dev, nullptr);
        w->ev_free = w->up ? ggml_backend_event_new(dev) : nullptr;
        w->ev_done = w->up ? ggml_backend_event_new(dev) : nullptr;
        if (w->up && w->ev_free && w->ev_done) {
            if (const char * tf = getenv("LLAMA_EXPERT_FETCH_TRACE")) {
                g_trace = g_trace ? g_trace : fopen(tf, "w");
            }
            w->th = std::thread([p = w.get()] { p->run(); });
            g_worker = std::move(w);
            LLAMA_LOG_INFO("%s: expert fetch lane: up to %d uploads per visit into the hot slots (weights %s), lane up to %d tokens\n",
                    __func__, g_fetch_max, pinned ? "pinned" : "pageable", g_rate.limit);
        } else {
            if (w->ev_free) { ggml_backend_event_free(w->ev_free); }
            if (w->ev_done) { ggml_backend_event_free(w->ev_done); }
            if (w->up)      { ggml_backend_free(w->up); }
        }
    }
}

static void fetch_worker_free() {
    if (!g_worker) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(g_worker->m);
        g_worker->stop = true;
    }
    g_worker->cv.notify_all();
    g_worker->th.join();
    ggml_backend_synchronize(g_worker->up);
    ggml_backend_event_free(g_worker->ev_free);
    ggml_backend_event_free(g_worker->ev_done);
    ggml_backend_free(g_worker->up);
    g_worker.reset();
}

void llama_expert_tier_clear() {
    llama_expert_tier_fetch_log();
    fetch_worker_free();
    std::lock_guard<std::mutex> lk(g_mtx);
    g_table.clear();
    g_scale_dev.clear();
    g_fetch_by_w.clear();
    g_fetch_ffns.clear();
    g_fetch_backend = nullptr;
    g_store         = nullptr;
    g_memo = {};
}

void llama_expert_tier_reset_graph() {
    g_memo = {};

    // PROBE (LLAMA_EXPERT_FETCH_AB_FILE=<path>): no lane in graphs built while the file exists, for in-process A/B
    static const char * ab_file = getenv("LLAMA_EXPERT_FETCH_AB_FILE");
    if (ab_file) {
        FILE * f = fopen(ab_file, "rb");
        g_fetch_ab_off = f != nullptr;
        if (f) {
            fclose(f);
        }
    }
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
    // a grown ubatch above the split size runs on the tier only while the lane beats the full upload
    const int32_t n_split = g_split_tokens.load(std::memory_order_relaxed);
    if (n_split > 0 && n_tokens > n_split && (!g_worker || g_fetch_ab_off || n_tokens > g_rate.limit)) {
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

static void fetch_ewma(double & v, int & n, double x) {
    // the start value counts as one sample, so the first measurements move it fast
    const double a = std::max(0.1, 1.0 / (n + 2));
    v += a * (x - v);
    n++;
}

// Largest batch where the lane beats the full upload of the layer. Per visit and weight byte, for n tokens with
// uniform picks: the full upload moves all E experts at the bulk rate; the lane splits the u cold experts it sees
// between the CPU (c each, with r rows) and the link (p each) at the best ratio, u c p / (c + p).
// The expert bytes and the visits per token cancel out.
static int32_t fetch_limit_calc() {
    const llama_expert_hotstore * st = g_store;
    if (!st || st->n_experts <= 0 || g_rate.bulk_bps <= 0.0 || g_rate.pcie_bps <= 0.0) {
        return FETCH_TIER_CAP;
    }
    const double E = st->n_experts;
    const double h = std::min<double>(std::max(st->hot_s, 0), E - 1);
    const double k = st->n_expert_used;
    // a slow probe (first touch, a busy bus) reads low; the lane's own uploads share the link with the CPU, so they bound it from below
    const double t_full = E / std::max(g_rate.bulk_bps, g_rate.pcie_bps);
    const double p = 1.0 / g_rate.pcie_bps;
    int32_t lim = 0;
    for (int n = (int) FETCH_MIN_TOKENS; n <= FETCH_TIER_CAP; n += 8) {
        const double u = (E - h) * (1.0 - std::pow(1.0 - k / E, n));
        const double r = n * k * (E - h) / E / std::max(u, 1e-9);
        const double c = 1.0 / FETCH_CPU_BPS + r * g_rate.row_s_b;
        if (g_rate.eff * u * c * p / (c + p) >= t_full) {
            break;
        }
        lim = n;
    }
    return lim;
}

int32_t llama_expert_tier_fetch_lane(void) {
    return g_worker && g_store ? FETCH_TIER_CAP : 0;
}

void llama_expert_tier_set_split_max(int32_t n) {
    g_split_tokens.store(n, std::memory_order_relaxed);
}

int32_t llama_expert_tier_split_max(void) {
    const int32_t s = g_split_tokens.load(std::memory_order_relaxed);
    const int32_t m = llama_expert_tier_max_tokens();
    return s > 0 ? std::min(s, m) : m;
}

// One visit: count the rows of each expert, move the cold experts that cost the CPU more than the link to the
// fetch lane (most rows first) while the link stays below the CPU's remaining time, let the hot store give them
// slots, write the slot ids and the reduced cold mask, and hand the uploads to the worker.
static void tier_plan_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();

    const double pcie_bps = g_rate.pcie_bps;
    const double row_s_b  = g_rate.row_s_b;

    const fetch_ffn   * ffn  = (const fetch_ffn *) userdata;
    const ggml_tensor * ids  = dst->src[0];
    const ggml_tensor * mask = dst->src[1];

    const int n_eu  = (int) ids->ne[0];
    const int n_tok = (int) ids->ne[1];
    const int n_exp = (int) mask->ne[0];

    int32_t * st = (int32_t *) dst->data;
    int32_t * ce = st + (size_t) n_eu * n_tok;
    const int32_t * cm = (const int32_t *) mask->data;

    size_t bytes = 0;
    for (const ggml_tensor * w : ffn->ws) {
        bytes += w->nb[2];
    }

    // admit() changes the host cold mask, but this visit's hot part already ran on the old one
    std::vector<uint8_t> cold0(n_exp);
    std::vector<int32_t> cnt(n_exp, 0);
    for (int e = 0; e < n_exp; ++e) {
        cold0[e] = cm[e] != 0;
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int j = 0; j < n_eu; ++j) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + j*ids->nb[0]);
            if (e >= 0 && e < n_exp) {
                cnt[e]++;
            }
        }
    }

    std::vector<int32_t> order;
    double t_cpu = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        if (cnt[e] > 0 && cold0[e]) {
            order.push_back(e);
            t_cpu += bytes/FETCH_CPU_BPS + cnt[e]*bytes*row_s_b;
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return cnt[a] > cnt[b]; });

    const double t_cpu_all = t_cpu;
    std::vector<int32_t> want;
    double t_pcie = 0.0;
    for (int32_t e : order) {
        if ((int) want.size() >= g_fetch_max) {
            break;
        }
        const double c = bytes/FETCH_CPU_BPS + cnt[e]*bytes*row_s_b;
        const double p = bytes/pcie_bps;
        if (t_pcie + p > t_cpu - c) {
            break;
        }
        t_pcie += p;
        t_cpu  -= c;
        want.push_back(e);
    }

    std::vector<int32_t> slot(want.size(), -1);
    if (!want.empty() && g_store) {
        g_store->admit(ffn->il, cnt.data(), want.data(), (int) want.size(), slot.data());
    }
    std::vector<int32_t> fslot(n_exp, -1);
    int k = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (slot[i] >= 0) {
            fslot[want[i]] = slot[i];
            k++;
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        for (int j = 0; j < n_eu; ++j) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + j*ids->nb[0]);
            st[t*n_eu + j] = e >= 0 && e < n_exp ? fslot[e] : -1;
        }
    }
    for (int e = 0; e < n_exp; ++e) {
        ce[e] = cold0[e] && fslot[e] < 0 ? 1 : 0;
    }

    std::vector<fetch_copy> copies;
    for (int e = 0; e < n_exp; ++e) {
        if (fslot[e] < 0) {
            continue;
        }
        for (size_t i = 0; i < ffn->ws.size(); ++i) {
            const ggml_tensor * w = ffn->ws[i];
            copies.push_back({ ffn->dst[i], (size_t) fslot[e]*ffn->dst[i]->nb[2], (const char *) w->data + (size_t) e*w->nb[2], (size_t) w->nb[2] });
        }
    }
    g_fetch_posted = false;
    if (g_worker && !copies.empty()) {
        // the slots may be overwritten once the compute stream is past the work queued so far, which includes this
        // visit's hot part (built before the plan) and the earlier readers of the victims
        ggml_backend_event_record(g_worker->ev_free, g_fetch_backend);
        {
            std::lock_guard<std::mutex> lk(g_worker->m);
            g_worker->job.swap(copies);
            g_worker->n_post++;
        }
        g_worker->cv.notify_all();
        g_fetch_posted = true;
    }

    g_vt = {};
    g_vt.n_tok  = n_tok;
    g_vt.n_cold = (int) order.size();
    g_vt.k      = k;
    for (int32_t e : order) {
        if (fslot[e] < 0) {
            g_vt.cpu_exp++;
            g_vt.cpu_rows += cnt[e];
        }
    }
    g_vt.bytes      = (double) bytes;
    g_vt.t_cpu_all  = t_cpu_all;
    g_vt.t_cpu_left = g_vt.cpu_exp*bytes/FETCH_CPU_BPS + g_vt.cpu_rows*bytes*row_s_b;
    g_vt.t_pcie     = k*bytes/pcie_bps;
    g_vt.t_plan_start = t0;
    g_vt.t_plan_end   = std::chrono::steady_clock::now();

    g_fetch_st.visits++;
    g_fetch_st.cold    += (int64_t) order.size();
    g_fetch_st.planned += k > 0 ? 1 : 0;
    g_fetch_st.experts += k;
    g_fetch_st.bytes   += (int64_t) k * bytes;
    g_fetch_st.us      += std::chrono::duration_cast<std::chrono::microseconds>(g_vt.t_plan_end - t0).count();
}

void llama_expert_tier_fetch_log(void) {
    const int64_t v = g_fetch_st.visits.load();
    if (v == 0) {
        return;
    }
    LLAMA_LOG("expert fetch: %lld visits, %lld with uploads, %lld of %lld cold experts fetched (%.1f%%), %.1f MiB, plan op %.1f ms (%.1f us per visit), worker wait %.1f ms\n",
            (long long) v, (long long) g_fetch_st.planned.load(), (long long) g_fetch_st.experts.load(), (long long) g_fetch_st.cold.load(),
            100.0 * g_fetch_st.experts.load() / std::max<int64_t>(1, g_fetch_st.cold.load()),
            g_fetch_st.bytes.load() / 1048576.0, g_fetch_st.us.load() / 1e3, (double) g_fetch_st.us.load() / v, g_fetch_st.wait_us.load() / 1e3);
    LLAMA_LOG("expert fetch: rates: bulk %.2f GB/s, lane uploads %.2f GB/s (%d samples), cold rows %.1f us/MB (%d samples), visits %.2fx the model, lane up to %d tokens\n",
            g_rate.bulk_bps / 1e9, g_rate.pcie_bps / 1e9, g_rate.n_pcie, g_rate.row_s_b * 1e12, g_rate.n_row, g_rate.eff, g_rate.limit);
}

ggml_tensor * llama_expert_tier_build_plan(ggml_context * ctx,
                                           ggml_tensor * const * ws,
                                           int n_ws,
                                           ggml_tensor * ids,
                                           int64_t n_tokens) {
    g_memo.plan_sel  = nullptr;
    g_memo.ids_stage = nullptr;
    g_memo.cold_eff  = nullptr;

    if (!g_worker || !g_store || g_fetch_max <= 0 || n_tokens < FETCH_MIN_TOKENS || n_ws <= 0) {
        return nullptr;
    }

    if (g_fetch_ab_off) {
        return nullptr;
    }

    fetch_ffn  cand;
    tier_entry ent0 = {};
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        for (int i = 0; i < n_ws; ++i) {
            if (ws[i] == nullptr) {
                continue;
            }
            auto it = g_table.find(tier_key(ws[i]));
            if (it == g_table.end()) {
                return nullptr;
            }
            if (cand.ws.empty()) {
                ent0    = it->second;
                cand.il = it->second.il;
            }
            cand.ws.push_back(tier_key(ws[i]));
            cand.dst.push_back(it->second.dst_hot);
        }
        if (cand.ws.empty() || cand.il < 0 || g_fetch_backend == nullptr) {
            return nullptr;
        }
    }

    fetch_ffn * ffn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_fetch_by_w.find(cand.ws[0]);
        if (it == g_fetch_by_w.end()) {
            g_fetch_ffns.push_back(std::move(cand));
            ffn = &g_fetch_ffns.back();
            g_fetch_by_w[ffn->ws[0]] = ffn;
        } else {
            ffn = it->second;
        }
    }

    const int64_t n_eu  = ids->ne[0];
    const int64_t n_exp = ffn->ws[0]->ne[2];

    ggml_tensor * args[2] = { ids, ent0.cold_mask };
    ggml_tensor * plan = ggml_custom_4d(ctx, GGML_TYPE_I32, n_eu*n_tokens + n_exp, 1, 1, 1, args, 2, tier_plan_op, 1, ffn);
    ggml_set_name(plan, "ffn_moe_fetch_plan");

    g_memo.plan_sel  = ids;
    g_memo.ids_stage = ggml_view_2d(ctx, plan, n_eu, n_tokens, n_eu*sizeof(int32_t), 0);
    g_memo.cold_eff  = ggml_view_1d(ctx, plan, n_exp, n_eu*n_tokens*sizeof(int32_t));

    return plan;
}

// After the cold part on the CPU: refit the row cost from its time, wait for the worker's uploads of this visit,
// order the compute stream behind them and behind the changed LUT rows, then pass the slot ids to the fetch part.
static void tier_fetch_wait_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    if (ith != 0) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const double t_cold = std::chrono::duration<double>(t0 - g_vt.t_plan_end).count();
    if (g_vt.cpu_rows > 0 && g_vt.bytes > 0.0) {
        const double base = g_vt.cpu_exp * g_vt.bytes / FETCH_CPU_BPS;
        if (t_cold > base && !g_rate.fixed) {
            fetch_ewma(g_rate.row_s_b, g_rate.n_row, (t_cold - base) / (g_vt.cpu_rows * g_vt.bytes));
        }
    }

    const bool posted = g_fetch_posted && g_worker;
    double up_ms = 0.0;
    if (posted) {
        size_t up_bytes = 0;
        int64_t up_us   = 0;
        {
            std::unique_lock<std::mutex> lk(g_worker->m);
            g_worker->cv.wait(lk, [] { return g_worker->n_done == g_worker->n_post; });
            up_bytes = g_worker->up_bytes;
            up_us    = g_worker->up_us;
        }
        ggml_backend_event_wait(g_fetch_backend, g_worker->ev_done);
        g_fetch_posted = false;
        g_fetch_st.wait_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        // a few small copies time the call overhead, not the link
        if (up_us > 0 && up_bytes >= (4u << 20) && !g_rate.fixed) {
            fetch_ewma(g_rate.pcie_bps, g_rate.n_pcie, up_bytes / (up_us * 1e-6));
        }
        up_ms = up_us / 1e3;
    }
    if (g_store) {
        g_store->admit_flush(g_fetch_backend);
    }
    g_rate.limit = fetch_limit_calc();

    if (g_trace) {
        // n_tok n_cold k cpu_exp cpu_rows bytes_per_expert | model ms: cpu_all cpu_left pcie | measured ms: cold part, upload, wait
        const auto t1 = std::chrono::steady_clock::now();
        fprintf(g_trace, "%d %d %d %d %d %.0f %.3f %.3f %.3f %.3f %.3f %.3f\n", g_vt.n_tok, g_vt.n_cold, g_vt.k, g_vt.cpu_exp, g_vt.cpu_rows, g_vt.bytes,
                g_vt.t_cpu_all*1e3, g_vt.t_cpu_left*1e3, g_vt.t_pcie*1e3, t_cold*1e3, up_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    // the model leaves out the plan, the waits and the split overheads: scale the limit by what a visit really took
    const double t_model = std::max(g_vt.t_cpu_left, g_vt.t_pcie);
    if (t_model > 0.5e-3 && !g_rate.fixed) {
        const double t_visit = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_vt.t_plan_start).count();
        fetch_ewma(g_rate.eff, g_rate.n_eff, std::min(4.0, std::max(0.5, t_visit / t_model)));
        g_rate.limit = fetch_limit_calc();
    }
    memcpy(dst->data, dst->src[0]->data, ggml_nbytes(dst));
}

ggml_tensor * llama_expert_tier_build_fetch_wait(ggml_context * ctx, ggml_tensor * cold) {
    if (!g_worker || g_memo.ids_stage == nullptr) {
        return nullptr;
    }
    ggml_tensor * plan = g_memo.ids_stage->view_src;
    ggml_tensor * args[2] = { plan, cold };
    ggml_tensor * ids = ggml_custom_4d(ctx, GGML_TYPE_I32, g_memo.ids_stage->ne[0], g_memo.ids_stage->ne[1], 1, 1, args, 2, tier_fetch_wait_op, 1, nullptr);
    ggml_set_name(ids, "ffn_moe_fetch_ids");
    g_memo.ids_stage = ids;
    return ids;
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
        GGML_ASSERT(planned);
        // the fetched experts sit in the hot slots the plan admitted them to
        ggml_tensor * res = ggml_mul_mat_id(ctx, ent.dst_hot, cur, g_memo.ids_stage);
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