#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-draft-region.h"
#include "server-http.h"
#include "server-loop-guard.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include "../../src/llama-ext.h"

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__GLIBC__)
#include <malloc.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// env LLAMA_SPEC_STEP_TRACE=<file>: a JSON line per generated token ("tok") and per speculative verify step ("step"),
// for per-region drafter studies (toolbag/tests/qwen4/mtp1207/regions.py)
static FILE * spec_step_trace() {
    static FILE * f = []() -> FILE * {
        const char * path = getenv("LLAMA_SPEC_STEP_TRACE");
        return path ? fopen(path, "a") : nullptr;
    }();
    return f;
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel + std::max(0, params.hydra_heads), common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// true if the last n tokens are one sequence of period p <= n/3 repeated, so at least 3 times
static bool is_repeating(const llama_tokens & tokens, int32_t n) {
    const int32_t n_tokens = (int32_t) tokens.size();
    if (n <= 0 || n_tokens < n) {
        return false;
    }

    const llama_token * end = tokens.data() + n_tokens;
    for (int32_t p = 1; p <= n / 3; ++p) {
        int32_t i = 1;
        while (i <= n - p && end[-i] == end[-i - p]) {
            ++i;
        }
        if (i > n - p) {
            return true;
        }
    }

    return false;
}

// logprob of `token` and entropy (in nats) of the whole distribution, from the raw logits at batch index idx
static void token_stats(llama_context * ctx, const llama_vocab * vocab, int idx, llama_token token, float & logprob, float & entropy) {
    const float * logits  = llama_get_logits_ith(ctx, idx);
    const int     n_vocab = llama_vocab_n_tokens(vocab);

    if (logits == nullptr || token < 0 || token >= n_vocab) {
        return;
    }

    float max_l = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_l = std::max(max_l, logits[i]);
    }

    // s = sum of exp(d), sd = sum of d * exp(d), with d = logit - max
    double s  = 0.0;
    double sd = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const float d = logits[i] - max_l;
        // the tail adds nothing that a float can hold
        if (d > -30.0f) {
            const double e = std::exp((double) d);
            s  += e;
            sd += e * d;
        }
    }

    const double log_s = std::log(s);

    logprob = (float) ((double) (logits[token] - max_l) - log_s);
    entropy = (float) (log_s - sd / s);
}

static const char * guard_phase_name(common_sampler_phase phase) {
    switch (phase) {
        case COMMON_SAMPLER_PHASE_CONTENT:   return "content";
        case COMMON_SAMPLER_PHASE_REASONING: return "thinking";
        case COMMON_SAMPLER_PHASE_FORCED:    return "forced";
    }
    return "content";
}

// make text fit on one line of a log or a TSV file
static std::string guard_escape(const std::string & text) {
    std::string res;
    for (const char c : text) {
        switch (c) {
            case '\n': res += "\\n";  break;
            case '\r': res += "\\r";  break;
            case '\t': res += "\\t";  break;
            case '\\': res += "\\\\"; break;
            default:   res += c;
        }
    }
    return res;
}

// what the loop guard puts around its system note, cut from renders of the chat template
struct server_guard_template {
    bool ok = false;

    std::string pre_think;   // ends a reply that is in its thinking, starts the system turn
    std::string pre_content; // ends a reply that is in its answer, starts the system turn
    std::string post_on;     // ends the system turn, starts a reply with thinking on
    std::string post_off;    // same, with thinking off

    // generation prompts of the reply that follows, for the chat parser
    std::string gen_on;
    std::string gen_off;

    // the start of an assistant reply with no thinking, when the template has no generation prompt and the model
    // writes it itself (Inkling 2: <|message_model|><|content_text|>). The reflection's grammar starts after it
    std::string open_off;
};
// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.id_slot != id_slot || t.i_embd < 0);
            return t.id_slot == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

// Adaptive draft confidence (--spec-adaptive-width).
//
// A draft token is worth verifying when its chance of being accepted beats what it costs to carry
// through the verify batch. Both sides are knowable before the batch runs, so nothing here probes:
//
//   benefit  the draft head already scores every token it produces, and the impls already drop
//            tokens below p_min. Drafting is one MTP layer, ~1/40 of a verify token, so the score
//            is cheap to obtain and arrives before the target sees anything.
//   cost     an extra token widens the verify batch, and on this MoE the batch is priced by the
//            distinct cold experts it touches - the ones no hot slot holds, which have to cross
//            the bus. llama_expert_cold_last() reports that count for the batch that just ran.
//
// Break even for one extra token, where c is the marginal time it adds and T0 the fixed cost of a
// step it would save:
//
//   p * (T0 + c) > c    ->    p > c / (T0 + c)
//
// which is the p_min this hands back. When the store covers the routing, c is small against T0 and
// the threshold falls to nothing - draft freely. When the generation moves somewhere the store
// does not cover, c rises, the threshold rises with it, and the draft stops early on its own.
//
// T0 and the per-cold-expert slope come from a decayed least squares of step time against cold
// count. That does NOT need batches of different widths to identify: the cold count varies by a
// factor of two on its own as the hit rate moves through a run (measured, 489 cold experts in one
// window against 276 in another), which is all the spread a two-parameter fit needs. An earlier
// version explored widths on purpose to create that spread; it was solving a problem the data did
// not have, and the exploring cost more than the fit was worth.
struct server_spec_width {
    // the fit maps a cold expert count to a step time - a property of the box and the model, so
    // it wants a long window: ~35 samples of half-life
    static constexpr double DECAY = 0.98;

    // samples before the fit is trusted
    static constexpr int N_WARMUP = 16;

    bool enabled = false;

    int64_t t_step_beg = 0;

    int n_sample = 0;

    // decayed least squares of t_step_us against the batch's cold expert count
    double s_w = 0.0, s_x = 0.0, s_y = 0.0, s_xx = 0.0, s_xy = 0.0;

    double cold_per_token = 0.0; // cold experts one token pulled in the batch that just ran
    float  p_min_cur = 0.0f;     // what was handed to the drafter last

    void reset(bool on) {
        enabled = on;
        t_step_beg = 0;
        n_sample = 0;
        s_w = s_x = s_y = s_xx = s_xy = 0.0;
        cold_per_token = 0.0;
        p_min_cur = 0.0f;
    }

    void add_sample(int64_t t_step_us, int cold_distinct, int n_tokens) {
        if (!enabled || t_step_us <= 0 || n_tokens <= 0) {
            return;
        }

        const double x = cold_distinct;
        const double y = t_step_us;

        s_w  = DECAY*s_w  + 1.0;
        s_x  = DECAY*s_x  + x;
        s_y  = DECAY*s_y  + y;
        s_xx = DECAY*s_xx + x*x;
        s_xy = DECAY*s_xy + x*y;

        cold_per_token = x / n_tokens;
        n_sample++;
    }

    // break-even confidence for one more draft token, or a negative value to leave the configured
    // p_min alone (not enough samples yet, or a fit that has not separated the two terms)
    float p_min() {
        if (!enabled || n_sample < N_WARMUP || cold_per_token <= 0.0) {
            return -1.0f;
        }

        const double den = s_w*s_xx - s_x*s_x;
        if (den <= 0.0) {
            return -1.0f;
        }

        const double slope = (s_w*s_xy - s_x*s_y) / den;
        const double t0    = (s_y - slope*s_x) / s_w;

        // a fit that says a wider batch is free, or that a step costs nothing before it reads an
        // expert, has not seen enough spread in the cold count yet
        if (!(slope > 0.0) || !(t0 > 0.0)) {
            return -1.0f;
        }

        const double c = slope*cold_per_token;

        p_min_cur = (float) (c / (t0 + c));

        return p_min_cur;
    }
};

// Adaptive draft depth (--spec-adaptive-width without the expert hot store).
//
// On a dense model a cycle drafts W tokens and verifies 1 + W. Take the W that gives the most
// tokens per unit of time:
//
//   W* = argmax over W in [1, W_cap] of  G(W) / T(W)
//   G(W) = 1 + sum_{k=1..W} prod_{j<=k} a_j     expected tokens per cycle
//
// a_j is the decayed rate at which draft position j is accepted after j-1 was, T(W) the decayed
// mean time of a cycle that drafted W tokens. Draft confidence is not used: an MTP head is often
// sure and wrong, so only what the target accepted counts.
struct server_spec_depth {
    static constexpr double DECAY_ACC = 0.90; // acceptance follows the text, ~7 cycles half-life
    static constexpr double DECAY_T   = 0.98; // cycle time is a property of the box, ~35 samples
    static constexpr double PRIOR_N   = 2.0;  // pseudo count that pulls a position towards the one before it
    static constexpr double PRIOR_A0  = 0.8;
    static constexpr int    N_PROBE   = 16;   // a_{W+1} and T(W-1) are only seen when we go there
    static constexpr double MARGIN    = 1.02; // a move has to win by this much

    bool enabled = false;

    int w_cap   = 0;
    int w       = 0;
    int n_cycle = 0;
    int n_probe = 0;

    std::vector<double> acc_n, acc_d; // [w_cap] decayed accepts / tries of each draft position
    std::vector<double> t_s,   t_w;   // [w_cap + 1] decayed sum of cycle us / weight, by drafted count
    std::vector<int>    t_n;          // [w_cap + 1] timed cycles seen, by drafted count

    void init(bool on, int cap) {
        enabled = on && cap > 0;
        w_cap   = cap;
        w       = 1;
        n_cycle = 0;
        n_probe = 0;
        acc_n.assign(std::max(cap, 0), 0.0);
        acc_d.assign(std::max(cap, 0), 0.0);
        t_s.assign(std::max(cap, 0) + 1, 0.0);
        t_w.assign(std::max(cap, 0) + 1, 0.0);
        t_n.assign(std::max(cap, 0) + 1, 0);
    }

    // depth to draft this cycle
    int next() {
        if (!enabled) {
            return -1;
        }

        // warm-up: time every depth once before trusting the rule
        for (int i = 1; i <= w_cap; ++i) {
            if (t_w[i] == 0.0) {
                return i;
            }
        }

        if (n_cycle > 0 && n_cycle % N_PROBE == 0) {
            // alternate up and down, so both neighbours stay fresh
            const bool up = (n_probe++ % 2 == 0);
            if (up && w < w_cap) {
                return w + 1;
            }
            if (!up && w > 1) {
                return w - 1;
            }
        }

        return w;
    }

    double acc(int k, double prev) const {
        return (acc_n[k] + PRIOR_N*prev) / (acc_d[k] + PRIOR_N);
    }

    // expected tokens per us when drafting d tokens, or -1 when that depth has no timing yet
    double rate(int d) const {
        if (d < 1 || d > w_cap || t_w[d] == 0.0) {
            return -1.0;
        }

        double g = 1.0;
        double p = 1.0;
        double a = PRIOR_A0;
        for (int k = 0; k < d; ++k) {
            a  = acc(k, a);
            p *= a;
            g += p;
        }

        return g / (t_s[d] / t_w[d]);
    }

    void add_cycle(int n_draft, int n_accepted, int64_t t_us) {
        if (!enabled || n_draft < 1 || n_draft > w_cap) {
            return;
        }

        for (int k = 0; k < w_cap; ++k) {
            acc_n[k] *= DECAY_ACC;
            acc_d[k] *= DECAY_ACC;
        }
        for (int k = 0; k < n_draft && k <= n_accepted; ++k) {
            acc_d[k] += 1.0;
            acc_n[k] += k < n_accepted ? 1.0 : 0.0;
        }

        // the first two cycles of a new verify width also capture its CUDA graph
        if (t_us > 0 && t_n[n_draft]++ < 2) {
            t_us = 0;
        }

        if (t_us > 0) {
            // one slow cycle must not stick to a depth that is rarely revisited
            double t = (double) t_us;
            if (t_w[n_draft] > 0.0) {
                t = std::min(t, 2.0*t_s[n_draft]/t_w[n_draft]);
            }
            t_s[n_draft] = DECAY_T*t_s[n_draft] + t;
            t_w[n_draft] = DECAY_T*t_w[n_draft] + 1.0;
        }

        n_cycle++;

        // climb one step at a time, but drop straight to the best shallower depth: a wasted draft
        // step costs a full cycle slot, a missed one only a little speed
        const double r_cur = rate(w);
        if (r_cur < 0.0) {
            return;
        }

        int    d_best = w;
        double r_best = r_cur;
        for (int d = 1; d < w; ++d) {
            const double r = rate(d);
            if (r > r_best) {
                d_best = d;
                r_best = r;
            }
        }

        if (d_best < w && r_best > r_cur*MARGIN) {
            w = d_best;
        } else if (rate(w + 1) > r_cur*MARGIN) {
            w++;
        }
    }
};

// loop guard state of the running request, see PLAN-loop-guard.md
struct server_slot_guard {
    server_loop_monitor  mon;
    common_sampler_phase phase   = COMMON_SAMPLER_PHASE_CONTENT;
    int32_t              n_trips = 0;

    bool intervene = false; // false = only log a trip

    // a trip that waits for a token where the reply can be closed
    bool        trip_pending = false;
    int32_t     n_wait       = 0;
    std::string note;

    // the pending note comes from the client (interject control), not from the monitor. See PLAN-gpu-lease.md
    bool interject = false;

    bool    stop    = false; // out of interventions, end the request
    int32_t n_notes = 0;     // notes added to this request

    // the note is on its way through the prompt path
    bool hop = false;

    // prompt size of the request as the client sent it, -1 = the task still has it
    int32_t n_prompt_tokens = -1;

    // not streamed: the messages from before each note
    std::vector<server_guard_segment> segments;

    // what the monitor saw at the trip
    json        signals;
    std::string evidence;

    // reflect mode: the reflection runs on the slot, the request waits in `parked`
    bool        reflecting = false;
    std::string reflection; // text of the last reflection

    struct {
        std::unique_ptr<const server_task> task;
        common_sampler_ptr                 smpl;

        common_chat_input generated;
        llama_tokens generated_tokens;
        size_t       n_sent_text   = 0;
        size_t       last_nl_pos   = 0;
        bool         has_new_line  = false;
        int32_t      n_predict_max = -1;
        llama_token  sampled       = LLAMA_TOKEN_NULL;

        std::vector<completion_token_output> generated_token_probs;

        server_slot_stats stats;

        // the whole state of the slot in host memory. Nothing evicts it, see PLAN-loop-guard.md section 3.6
        server_prompt_cache_state state;

        // light park (hydra head): `state` holds only what the reflection overwrites (recurrent state and
        // SWA window), the global KV cells before the park position stay in place, shared with the other heads
        bool light = false;
    } parked;

    std::ofstream trace;

    void reset() {
        mon.reset();
        phase   = COMMON_SAMPLER_PHASE_CONTENT;
        n_trips = 0;

        intervene    = false;
        trip_pending = false;
        n_wait       = 0;
        note.clear();
        interject = false;
        stop    = false;
        n_notes = 0;
        hop     = false;

        n_prompt_tokens = -1;
        segments.clear();

        signals = json();
        evidence.clear();

        reflecting = false;
        reflection.clear();
        parked = {};

        if (trace.is_open()) {
            trace.close();
        }
    }
};

struct server_slot {
    int id;

    // a hydra head slot (--hydra-heads): only the heads of a hydra request run here, see get_free_slots()
    bool is_head = false;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;

    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;
    // KV preemption: tokens to recompute, the state to go back to and the number of releases seen when it was paused
    // the checkpoints stay valid, the recompute makes the same tokens
    llama_tokens preempt_tokens;
    decltype(server_prompt::checkpoints) preempt_checkpoints;
    slot_state   preempt_state = SLOT_STATE_IDLE;
    uint64_t     preempt_epoch = 0;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        common_speculative_flush(spec, id);
        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id, n_ctx);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();

        shares_cells = false;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()
    std::function<void(server_slot &)>       callback_on_guard_abort;

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    server_spec_width spec_w;
    server_spec_depth spec_d;

    // what the model is writing now, for --spec-policy
    server_draft_region draft_region;

    server_slot_guard guard;

    // generation control, see PLAN-gpu-lease.md. A paused slot keeps its state and its stream, and is not scheduled
    bool pause_pending   = false; // pause at the next point where no draft is in flight
    bool paused          = false; // by the client
    bool paused_by_lease = false; // by a GPU lease, the client's own pause is kept apart

    bool is_paused() const {
        return paused || paused_by_lease;
    }

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;

        guard.reset();

        pause_pending   = false;
        paused          = false;
        paused_by_lease = false;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        preempt_tokens.clear();
        preempt_checkpoints.clear();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        if (task->params.sampling.rep_skip_prompt) {
            common_sampler_reset_rep(smpl.get());
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    // prompt size of the request. The loop guard grows the task's tokens, the client did not send those
    int32_t n_prompt_tokens() const {
        return guard.n_prompt_tokens >= 0 ? guard.n_prompt_tokens : task->n_tokens();
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        // a draft that runs past the context budget would be thrown away anyway
        if (task->params.n_ctx_limit > 0) {
            n_draft_max = std::max(0, std::min(n_draft_max, task->params.n_ctx_limit - prompt.n_tokens()));
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            // the request ended under a loop guard reflection: leave the parked context in the slot, not the reflection
            if (guard.reflecting) {
                callback_on_guard_abort(*this);
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        // what the generation had to work with: the hot store gives VRAM to the KV cache as it grows
        SLT_INF(*this,
                "       hot store = %10d expert slots or FFN weights now, n_ctx = %d\n",
                llama_expert_hotstore_free_bytes(ctx_tgt, 0), llama_n_ctx(ctx_tgt));
        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            if (spec_d.enabled && n_draft_verif_steps > 0) {
                std::string est;
                double a = server_spec_depth::PRIOR_A0;
                for (int d = 1; d <= spec_d.w_cap; ++d) {
                    a = spec_d.acc(d - 1, a);
                    est += string_format(" %d: T %.1f ms a %.2f", d,
                            spec_d.t_w[d] > 0.0 ? spec_d.t_s[d]/spec_d.t_w[d]/1000.0 : 0.0, a);
                }
                SLT_INF(*this,
                        "  adaptive depth = %5.2f mean drafted, now %d |%s\n",
                        (double) n_draft_total / n_draft_verif_steps, spec_d.w, est.c_str());
            }
            SLT_INF(*this,
                    "   tier bypassed = %10" PRId64 " batches too wide for -ehs\n",
                    llama_expert_tier_n_bypassed(ctx_tgt));
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        mem.seq_rm(other.id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(id, other.id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(id, other.id, 0, other.prompt.tokens.pos_next());
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        common_speculative_seq_cp(spec, id, other.id);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
// The large ubatch of the adaptive mechanism holds its compute buffers between batches, and on a long context they
// can take more than the whole hot store (1.8 GiB for the target and 0.8 GiB for the MTP draft at -ub 4096 and 34k
// cells, 6 GB card). When the device is short of room for an encode, they go back to the small ubatch's size
// first and come back after it, before the hot store refits. The draft borrows from the target's store, so it
// steps aside first and comes back last
struct ubatch_step_aside {
    llama_context * tgt;
    llama_context * dft;
    bool tgt_released = false;
    bool dft_released = false;

    ubatch_step_aside(llama_context * ctx_tgt, llama_context * ctx_dft) : tgt(ctx_tgt), dft(ctx_dft != ctx_tgt ? ctx_dft : nullptr) {}

    // when fewer than n_bytes are free
    void release(size_t n_bytes) {
        if (n_bytes == 0 || llama_vram_free(tgt) >= n_bytes) {
            return;
        }
        dft_released = dft && llama_ubatch_release(dft);
        tgt_released = llama_ubatch_release(tgt);
    }

    void restore() {
        if (tgt_released) {
            llama_ubatch_restore(tgt);
        }
        if (dft_released) {
            llama_ubatch_restore(dft);
        }
    }

    bool released() const { return tgt_released || dft_released; }
};

// The tenants of the device that step aside for something this process does not track (an image encode, a GPU
// lease) and come back after it. In this order: the large ubatch's buffers, the expert hot store (back in a fraction
// of a second), the KV cache (a long one takes seconds). Back in the reverse order. See PLAN-mmproj-lazy-vram.md 7.4
struct vram_step_aside {
    llama_context * ctx;
    ubatch_step_aside ubatch;

    int  n_hot_room = -1; // hot store slots after the room was made, -1 = not asked
    bool kv_spilled = false;
    bool kv_back    = false;
    int  n_hot      = -1; // hot store slots after the restore

    vram_step_aside(llama_context * ctx_tgt, llama_context * ctx_dft) : ctx(ctx_tgt), ubatch(ctx_tgt, ctx_dft) {}

    // room: free bytes the device must have, 0 = nothing to do. The large ubatch steps aside only when fewer than
    // ubatch_room are free
    void release(size_t room, size_t ubatch_room) {
        if (room == 0) {
            return;
        }
        ubatch.release(ubatch_room);
        // the hot store is asked every time, because it also counts on the driver's budget and that can be used up
        // while the device still reports free memory
        n_hot_room = llama_expert_hotstore_free_bytes(ctx, room);
        kv_spilled = llama_kv_spill(ctx, room);
    }

    void restore() {
        kv_back = kv_spilled && llama_kv_unspill(ctx, true);
        ubatch.restore();
        n_hot   = n_hot_room >= 0 ? llama_expert_hotstore_refit(ctx) : -1;
    }

    // for a log line
    std::string moved() const {
        std::string s;
        if (ubatch.released()) {
            s += ", large ubatch released and back";
        }
        if (kv_spilled) {
            s += kv_back ? ", KV cache moved out and back" : ", KV cache moved out and NOT back";
        }
        if (n_hot != n_hot_room) {
            s += ", hot store refit";
        }
        return s;
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// vram_keep stays free during the encode, as it does when the KV cache grows
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t vram_keep) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    // the encoder wants VRAM for the length of the encode, and a big image wants a lot more than
    // the warmup reserved (and frees it again under --mmproj-compute-lazy). The KV cache and the
    // expert hot store are the tenants that can step aside and come back, so they do. If that is
    // still not enough, the encode runs on the CPU or fails the request by itself
    const int64_t t_room = ggml_time_us();
    const size_t need = mtmd_batch_encode_vram_need(mbatch.get());
    const size_t vram_free_0 = need > 0 ? llama_vram_free(slot.ctx_tgt) : 0;

    // vram_keep stays free during the encode, as it does when the KV cache grows
    const size_t room = need + vram_keep;

    vram_step_aside aside(slot.ctx_tgt, slot.ctx_dft);
    aside.release(need > 0 ? room : 0, room);

    const size_t vram_free = need > 0 ? llama_vram_free(slot.ctx_tgt) : 0;

    const int64_t t_encode = ggml_time_us();
    res = mtmd_batch_encode(mbatch.get());
    bool on_cpu = false;
    const size_t used = mtmd_batch_encode_vram_used(mbatch.get(), &on_cpu);

    const int64_t t_restore = ggml_time_us();
    aside.restore();

    if (need > 0) {
        SLT_INF(slot, "media encode took %zu MiB of VRAM, %zu MiB asked for, free %zu -> %zu MiB%s%s, room %.1f ms, encode %.1f ms, restore %.1f ms\n",
                used / (1024*1024), need / (1024*1024), vram_free_0 / (1024*1024), vram_free / (1024*1024),
                on_cpu ? ", on the CPU" : "",
                aside.moved().c_str(),
                (t_encode - t_room) / 1000.0, (t_restore - t_encode) / 1000.0, (ggml_time_us() - t_restore) / 1000.0);
    }

    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// a media decode can grow the target's KV inside llama_decode (n_ctx_max). The draft then has to follow before it
// decodes the same batch: grown inside its own decode it cannot make room, the expert hot store belongs to the target.
// refresh_n_ctx() does the same for normal decodes, and the server's bookkeeping after this one
static void draft_follow_target(llama_context * ctx_tgt, llama_context * ctx_dft) {
    if (ctx_dft == nullptr || ctx_dft == ctx_tgt) {
        return;
    }

    const uint32_t n_tgt = llama_n_ctx_seq(ctx_tgt);
    if ((uint32_t) llama_n_ctx_seq(ctx_dft) >= n_tgt) {
        return;
    }

    const size_t need = llama_resize_peak_bytes(ctx_dft, n_tgt);
    if (need > 0) {
        llama_expert_hotstore_free_bytes(ctx_tgt, need);
    }

    // a failure leaves the draft as it was, and its decode below grows it or fails as before
    llama_set_n_ctx(ctx_dft, n_tgt);
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out, size_t vram_keep) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                    llama_context * ctx_dft;
                } cb_data = { slot.spec, slot.ctx_tgt, slot.ctx_dft };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    draft_follow_target(data->ctx, data->ctx_dft);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx, vram_keep) != 0) {
        return -1;
    }

    return try_decode();
}

// free VRAM that an allocation can take without paging: the device figure, and on Windows the driver's budget,
// which can be lower
static size_t vram_free_usable(llama_context * ctx) {
    size_t res = llama_vram_free(ctx);
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            res = std::min(res, free);
        }
    }
    return res;
}

// end of a run of image chunks from idx, with only text between them, that fits in n_max tokens.
// returns idx when the run has fewer than two images. The text after the last image is not part of a run
static size_t find_mtmd_run(const server_slot & slot, size_t idx, size_t n_max) {
    const auto & input_tokens = slot.task->tokens;
    const size_t n_all = slot.task->n_tokens();

    size_t i       = idx;
    size_t end     = idx;
    int    n_media = 0;
    while (i < n_all) {
        const bool is_media = input_tokens[i] == LLAMA_TOKEN_NULL;
        size_t next = i;
        if (is_media) {
            const auto & chunk = input_tokens.find_chunk(i);
            if (mtmd_input_chunk_get_type(chunk.get()) != MTMD_INPUT_CHUNK_TYPE_IMAGE || mtmd_decode_use_non_causal(slot.mctx, chunk.get())) {
                break;
            }
            next += mtmd_input_chunk_get_n_tokens(chunk.get());
        } else {
            while (next < n_all && input_tokens[next] != LLAMA_TOKEN_NULL) {
                next++;
            }
            if (next == n_all) {
                break;
            }
        }
        if (next - idx > n_max) {
            break;
        }
        if (is_media) {
            end = next;
            n_media++;
        }
        i = next;
    }

    return n_media >= 2 ? end : idx;
}

// encode the images in [idx, idx_end) with one round of making room, then decode the range, the text between the
// images included, as one batch of embeddings. Text rows come from the token embedding table, so they are the same
// rows the token path reads. text_ids: the text goes in as token ids instead, in a batch that mixes them with the
// image embeddings, for models whose input needs the ids (the n-gram table of qwen4exp). returns 0 on success
static int process_mtmd_run(const server_slot & slot, size_t idx, size_t idx_end, size_t vram_keep, bool text_ids) {
    mtmd_context * mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const llama_model * model = llama_get_model(slot.ctx_tgt);
    const size_t n_embd = llama_model_n_embd_inp(model);
    const bool   mrope  = mtmd_decode_use_mrope(mctx);
    const size_t n_pos_per_embd = mrope ? 4 : 1;

    std::vector<mtmd::batch_ptr> mbatches;
    std::vector<const mtmd_input_chunk *> chunks;
    size_t need = 0;
    for (size_t i = idx; i < idx_end; ) {
        if (input_tokens[i] != LLAMA_TOKEN_NULL) {
            i++;
            continue;
        }
        const auto & chunk = input_tokens.find_chunk(i);
        mbatches.emplace_back(mtmd_batch_init(mctx));
        if (mtmd_batch_add_chunk(mbatches.back().get(), chunk.get()) != 0) {
            return -1;
        }
        need = std::max(need, mtmd_batch_encode_vram_need(mbatches.back().get()));
        chunks.push_back(chunk.get());
        i += mtmd_input_chunk_get_n_tokens(chunk.get());
    }

    // with the vision weights in host memory, every encode streams them to the device again. The run copies them
    // once instead, when there is room for them next to the largest encode. MTMD_PIN_WEIGHTS=0 turns this off
    static const bool pin_weights = !getenv("MTMD_PIN_WEIGHTS") || atoi(getenv("MTMD_PIN_WEIGHTS")) != 0;
    const size_t w_bytes = need > 0 && pin_weights ? mtmd_weights_device_bytes(mctx) : 0;

    // make room once for the largest encode of the run, see process_mtmd_chunk()
    const int64_t t_room = ggml_time_us();
    const size_t vram_free_0 = need > 0 ? llama_vram_free(slot.ctx_tgt) : 0;
    const size_t room = need + w_bytes + vram_keep;

    // the large ubatch steps aside when the encode itself is short of room; the weights alone do not ask for it
    vram_step_aside aside(slot.ctx_tgt, slot.ctx_dft);
    aside.release(need > 0 ? room : 0, need + vram_keep);

    const int64_t t_encode = ggml_time_us();
    // a copy that does not fit pages on Windows, and can push the encode itself to the CPU
    const bool on_device = w_bytes > 0 && vram_free_usable(slot.ctx_tgt) >= need + w_bytes + vram_keep && mtmd_weights_to_device(mctx);

    int32_t res = 0;
    size_t used = 0;
    bool on_cpu = false;
    for (auto & mb : mbatches) {
        res = mtmd_batch_encode(mb.get());
        bool cpu = false;
        used = std::max(used, mtmd_batch_encode_vram_used(mb.get(), &cpu));
        on_cpu = on_cpu || cpu;
        if (res != 0) {
            break;
        }
    }
    if (on_device) {
        mtmd_weights_to_host(mctx);
    }

    const int64_t t_restore = ggml_time_us();
    aside.restore();
    const int64_t t_decode = ggml_time_us();

    if (res != 0) {
        SLT_ERR(slot, "failed to encode an image of the run idx = [%zu, %zu), res = %d\n", idx, idx_end, res);
        return -1;
    }

    const size_t n = idx_end - idx;
    std::vector<float>       embd(n * n_embd);
    std::vector<llama_pos>   pos(n * n_pos_per_embd);
    std::vector<llama_token> text;
    std::vector<size_t>      text_rows;

    llama_pos p = slot.prompt.tokens.pos_next();
    size_t ic = 0;
    for (size_t i = idx; i < idx_end; ) {
        const size_t row = i - idx;
        if (input_tokens[i] != LLAMA_TOKEN_NULL) {
            text.push_back(input_tokens[i]);
            text_rows.push_back(row);
            // a text token takes the same position in every M-RoPE section, as in llama_batch_allocr
            for (size_t j = 0; j < n_pos_per_embd; j++) {
                pos[j*n + row] = p;
            }
            p++;
            i++;
            continue;
        }

        const mtmd_input_chunk * chunk = chunks[ic];
        const size_t nt = mtmd_input_chunk_get_n_tokens(chunk);
        const float * out = mtmd_batch_get_output_embd(mbatches[ic].get(), chunk);
        if (out == nullptr) {
            return -1;
        }
        std::memcpy(embd.data() + row*n_embd, out, nt*n_embd*sizeof(float));

        if (mrope) {
            std::vector<mtmd_decoder_pos> rel(nt);
            mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(chunk), p, rel.data());
            for (size_t k = 0; k < nt; k++) {
                pos[0*n + row + k] = rel[k].t;
                pos[1*n + row + k] = rel[k].y;
                pos[2*n + row + k] = rel[k].x;
                pos[3*n + row + k] = rel[k].z;
            }
        } else {
            for (size_t k = 0; k < nt; k++) {
                pos[row + k] = p + (llama_pos) k;
            }
        }
        p += mtmd_input_chunk_get_n_pos(chunk);
        i += nt;
        ic++;
    }

    if (!text.empty() && !text_ids) {
        std::vector<float> rows(text.size() * n_embd);
        if (!llama_model_get_tok_embd_rows_inp(model, text.data(), (int32_t) text.size(), rows.data())) {
            SLT_ERR(slot, "%s", "failed to read the token embeddings for the text of a media run\n");
            return -1;
        }
        for (size_t k = 0; k < text.size(); k++) {
            std::memcpy(embd.data() + text_rows[k]*n_embd, rows.data() + k*n_embd, n_embd*sizeof(float));
        }
    }

    std::vector<llama_token> row_tok(n, LLAMA_TOKEN_NULL);
    if (text_ids) {
        for (size_t k = 0; k < text.size(); k++) {
            row_tok[text_rows[k]] = text[k];
        }
    }

    common_batch batch(slot.ctx_tgt);
    for (size_t k = 0; k < n; k++) {
        if (row_tok[k] != LLAMA_TOKEN_NULL) {
            batch.add(row_tok[k], pos[k], slot.id, false);
            continue;
        }
        llama_pos pk[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
        for (size_t j = 0; j < n_pos_per_embd; j++) {
            pk[j] = pos[j*n + k];
        }
        batch.add_embd({ embd.data() + k*n_embd, 1, n_embd }, pk, slot.id, false);
    }

    res = llama_process(slot.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to decode the media run idx = [%zu, %zu), res = %d\n", idx, idx_end, res);
        return -1;
    }
    draft_follow_target(slot.ctx_tgt, slot.ctx_dft);
    if (!common_speculative_process(slot.spec, batch)) {
        SLT_ERR(slot, "%s", "failed to process the media run in the draft\n");
        return -1;
    }

    SLT_INF(slot, "media run: %zu images + %zu text tokens = %zu tokens, VRAM %zu of %zu MiB asked for, free %zu MiB%s%s%s, room %.1f ms, encode %.1f ms, restore %.1f ms, decode %.1f ms\n",
            chunks.size(), text.size(), n, used / (1024*1024), need / (1024*1024), vram_free_0 / (1024*1024),
            on_device ? ", weights on the device" : "",
            on_cpu ? ", on the CPU" : "",
            aside.moved().c_str(),
            (t_encode - t_room) / 1000.0, (t_restore - t_encode) / 1000.0, (t_decode - t_restore) / 1000.0, (ggml_time_us() - t_decode) / 1000.0);

    return 0;
}

// The heads of a hydra that are each at an image chunk with the same token count (see the caller): one round of making
// room, one encode per image, then one decode of the embeddings of all heads, each row with its head's sequence and
// positions. A batch of several sequences splits into ubatches with an equal number of tokens per sequence, so heads
// with images of the same size fill each ubatch, and the expert upload of a large ubatch is paid once for all of
// them. text_ids: see process_mtmd_run(). returns 0 on success
static int process_mtmd_group(const std::vector<const server_slot *> & heads, size_t vram_keep, bool text_ids) {
    GGML_ASSERT(!heads.empty());

    const server_slot & slot0 = *heads[0];

    mtmd_context * mctx = slot0.mctx;
    llama_context * ctx = slot0.ctx_tgt;
    const llama_model * model = llama_get_model(ctx);
    const size_t n_embd = llama_model_n_embd_inp(model);
    const bool   mrope  = mtmd_decode_use_mrope(mctx);
    const size_t n_pos_per_embd = mrope ? 4 : 1;

    std::vector<mtmd::batch_ptr> mbatches;
    std::vector<const mtmd_input_chunk *> chunks;
    std::vector<size_t> n_text; // text tokens of each head before its image
    size_t need = 0;
    for (const server_slot * h : heads) {
        const auto & tokens = h->task->tokens;
        const size_t idx = h->prompt.n_tokens();
        size_t i = idx;
        while (tokens[i] != LLAMA_TOKEN_NULL) {
            i++;
        }
        const auto & chunk = tokens.find_chunk(i);
        mbatches.emplace_back(mtmd_batch_init(mctx));
        if (mtmd_batch_add_chunk(mbatches.back().get(), chunk.get()) != 0) {
            return -1;
        }
        need = std::max(need, mtmd_batch_encode_vram_need(mbatches.back().get()));
        chunks.push_back(chunk.get());
        n_text.push_back(i - idx);
    }

    const size_t nt = mtmd_input_chunk_get_n_tokens(chunks[0]);

    // the same room-making as process_mtmd_run(): once for the largest encode, with the vision weights on the device
    static const bool pin_weights = !getenv("MTMD_PIN_WEIGHTS") || atoi(getenv("MTMD_PIN_WEIGHTS")) != 0;
    const size_t w_bytes = need > 0 && pin_weights && heads.size() > 1 ? mtmd_weights_device_bytes(mctx) : 0;

    const int64_t t_room = ggml_time_us();
    const size_t vram_free_0 = need > 0 ? llama_vram_free(ctx) : 0;
    const size_t room = need + w_bytes + vram_keep;

    vram_step_aside aside(ctx, slot0.ctx_dft);
    aside.release(need > 0 ? room : 0, need + vram_keep);

    const int64_t t_encode = ggml_time_us();
    const bool on_device = w_bytes > 0 && vram_free_usable(ctx) >= need + w_bytes + vram_keep && mtmd_weights_to_device(mctx);

    int32_t res = 0;
    size_t used = 0;
    bool on_cpu = false;
    for (auto & mb : mbatches) {
        res = mtmd_batch_encode(mb.get());
        bool cpu = false;
        used = std::max(used, mtmd_batch_encode_vram_used(mb.get(), &cpu));
        on_cpu = on_cpu || cpu;
        if (res != 0) {
            break;
        }
    }
    if (on_device) {
        mtmd_weights_to_host(mctx);
    }

    const int64_t t_restore = ggml_time_us();
    aside.restore();
    const int64_t t_decode = ggml_time_us();

    if (res != 0) {
        SLT_ERR(slot0, "failed to encode an image of a group of %zu heads, res = %d\n", heads.size(), res);
        return -1;
    }

    // whole heads per decode, as many as n_batch holds
    const size_t n_batch = llama_n_batch(ctx);

    int    n_decodes = 0;
    size_t n_text_all = 0;
    for (size_t h0 = 0; h0 < heads.size(); ) {
        size_t h1 = h0;
        size_t n  = 0;
        while (h1 < heads.size() && (h1 == h0 || n + n_text[h1] + nt <= n_batch)) {
            n += n_text[h1] + nt;
            h1++;
        }

        std::vector<float>         embd(n * n_embd);
        std::vector<llama_pos>     pos(n * n_pos_per_embd);
        std::vector<llama_seq_id>  seq(n);
        std::vector<llama_token>   row_tok(n, LLAMA_TOKEN_NULL);

        size_t row = 0;
        for (size_t ih = h0; ih < h1; ih++) {
            const server_slot & h = *heads[ih];
            const size_t row0 = row;
            llama_pos p = h.prompt.tokens.pos_next();

            // the text before the image, as rows of the token embedding table (or as token ids, see text_ids)
            if (n_text[ih] > 0) {
                std::vector<llama_token> text(n_text[ih]);
                for (size_t k = 0; k < n_text[ih]; k++) {
                    text[k] = h.task->tokens[h.prompt.n_tokens() + k];
                }
                if (text_ids) {
                    std::copy(text.begin(), text.end(), row_tok.begin() + row);
                } else if (!llama_model_get_tok_embd_rows_inp(model, text.data(), (int32_t) text.size(), embd.data() + row*n_embd)) {
                    SLT_ERR(h, "%s", "failed to read the token embeddings for the text before an image\n");
                    return -1;
                }
                // a text token takes the same position in every M-RoPE section, as in llama_batch_allocr
                for (size_t k = 0; k < n_text[ih]; k++) {
                    for (size_t j = 0; j < n_pos_per_embd; j++) {
                        pos[j*n + row + k] = p + (llama_pos) k;
                    }
                }
                row += n_text[ih];
                p   += (llama_pos) n_text[ih];
                n_text_all += n_text[ih];
            }

            const float * out = mtmd_batch_get_output_embd(mbatches[ih].get(), chunks[ih]);
            if (out == nullptr) {
                return -1;
            }
            std::memcpy(embd.data() + row*n_embd, out, nt*n_embd*sizeof(float));

            if (mrope) {
                std::vector<mtmd_decoder_pos> rel(nt);
                mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(chunks[ih]), p, rel.data());
                for (size_t k = 0; k < nt; k++) {
                    pos[0*n + row + k] = rel[k].t;
                    pos[1*n + row + k] = rel[k].y;
                    pos[2*n + row + k] = rel[k].x;
                    pos[3*n + row + k] = rel[k].z;
                }
            } else {
                for (size_t k = 0; k < nt; k++) {
                    pos[row + k] = p + (llama_pos) k;
                }
            }
            row += nt;

            for (size_t k = row0; k < row; k++) {
                seq[k] = h.id;
            }
        }
        GGML_ASSERT(row == n);

        common_batch batch(ctx);
        for (size_t k = 0; k < n; k++) {
            if (row_tok[k] != LLAMA_TOKEN_NULL) {
                batch.add(row_tok[k], pos[k], seq[k], false);
                continue;
            }
            llama_pos pk[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
            for (size_t j = 0; j < n_pos_per_embd; j++) {
                pk[j] = pos[j*n + k];
            }
            batch.add_embd({ embd.data() + k*n_embd, 1, n_embd }, pk, seq[k], false);
        }

        res = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (res != 0) {
            SLT_ERR(slot0, "failed to decode the images of a group of %zu heads, res = %d\n", heads.size(), res);
            return -1;
        }
        draft_follow_target(ctx, slot0.ctx_dft);
        if (!common_speculative_process(slot0.spec, batch)) {
            SLT_ERR(slot0, "%s", "failed to process the images of a head group in the draft\n");
            return -1;
        }
        n_decodes++;

        h0 = h1;
    }

    SLT_INF(slot0, "hydra image group: %zu heads x %zu image tokens + %zu text tokens in %d decode(s), VRAM %zu of %zu MiB asked for, free %zu MiB%s%s%s, room %.1f ms, encode %.1f ms, restore %.1f ms, decode %.1f ms\n",
            heads.size(), nt, n_text_all, n_decodes, used / (1024*1024), need / (1024*1024), vram_free_0 / (1024*1024),
            on_device ? ", weights on the device" : "",
            on_cpu ? ", on the CPU" : "",
            aside.moved().c_str(),
            (t_encode - t_room) / 1000.0, (t_restore - t_encode) / 1000.0, (t_decode - t_restore) / 1000.0, (ggml_time_us() - t_decode) / 1000.0);

    return 0;
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    // --spec-policy: drafter and depth per output region
    server_draft_policy draft_policy;

    server_guard_template guard_tmpl;

    // GPU lease: decode stops and the tenants that step aside for an image encode stay aside, so that another
    // process can have their VRAM. One at a time. See PLAN-gpu-lease.md section 2.2
    struct server_gpu_lease {
        std::string id; // empty = no lease
        std::string holder;
        size_t      bytes       = 0;
        int64_t     t_grant_us  = 0;
        int64_t     t_expire_us = 0;

        std::unique_ptr<vram_step_aside> aside;
        bool dft_spilled = false;

        bool active() const { return !id.empty(); }
    } gpu_lease;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // slots that generated in the batch now in flight, see server_spec_width
    int n_generating_last = 0;
    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    // named slot states kept in RAM, see /slots?action=save with `store: "ram"`
    server_slot_ram_store ram_store;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    // --mtmd-pack, and the model can give its token embeddings as rows
    bool mtmd_pack = false;

    // --mtmd-pack sends the text between the images as token ids, in a batch mixed with the image embeddings
    bool mtmd_pack_ids = false;

    int64_t t_last_load_progress_ms = 0;

    // keeps the prompts for the next start, the idle slots included
    void flush_prompt_cache() {
        if (!prompt_cache || !prompt_cache->disk) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }

        prompt_cache->flush_to_disk();
    }

    void destroy() {
        flush_prompt_cache();

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            if (gpu_lease.active()) {
                SRV_WRN("gpu lease %s of '%s' ends, the model is unloaded\n", gpu_lease.id.c_str(), gpu_lease.holder.c_str());
                gpu_lease = {};
            }
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        // a unified KV cache is one pool for all slots, and it grows as one
        if (params_base.n_ctx_max != 0 && params_base.n_parallel != 1 && !params_base.kv_unified) {
            SRV_ERR("--ctx-max with several slots needs a unified KV cache (-kvu); got --parallel %d\n", params_base.n_parallel);
            return false;
        }

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            // the weights fill the VRAM, a projector that stays there would slow down every token
            if (params_base.n_stream_weights < 0 && params_base.mmproj_use_gpu && !(params_base.mmproj_weights_host && params_base.mmproj_compute_lazy)) {
                SRV_INF("%s", "--stream-weights auto turns on --mmproj-weights-host and --mmproj-compute-lazy: the projector uses VRAM only during an encode\n");
                params_base.mmproj_weights_host = true;
                params_base.mmproj_compute_lazy = true;
            }
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.weights_host     = params_base.mmproj_weights_host;
            mparams.compute_lazy     = params_base.mmproj_compute_lazy;
            mparams.cpu_fallback     = params_base.mmproj_cpu_fallback;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                // under --mmproj-weights-host the weights sit on a different device than the
                // encode, so the total above is not what any one device has to find
                for (auto & [dev, size] : mmproj_mem) {
                    SRV_TRC("[mtmd]   %s: %.2f MiB\n", ggml_backend_dev_name(dev), size / (1024.0 * 1024.0));
                }
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }

            // the fit must leave the encode reserve alone too. auto is only known after the load
            if (params_base.mmproj_vram_reserve > 0 && params_base.mmproj_use_gpu) {
                ggml_backend_dev_t dev = params_base.mmproj_device ? params_base.mmproj_device : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                for (size_t i = 0; i < ggml_backend_dev_count() && i < params_base.fit_params_target.size(); i++) {
                    if (ggml_backend_dev_get(i) == dev) {
                        params_base.fit_params_target[i] += (size_t) params_base.mmproj_vram_reserve * 1024 * 1024;
                    }
                }
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            if (params_base.mtmd_pack) {
                // only for models whose graph takes the text embedding as the plain table row (Gemma, for example,
                // scales token input but not embedding input)
                char arch[64] = {};
                llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch));
                static const std::set<std::string> plain_embd = { "qwen2vl", "qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe", "inkling2", "inkling2_loop" };
                // models whose input reads the token ids too (qwen4exp: the n-gram table hashes the last tokens), and
                // that take a batch mixing token ids and embeddings
                static const std::set<std::string> mixed_ids = { "qwen4exp" };

                const llama_token tok = 0;
                std::vector<float> row(llama_model_n_embd_inp(model_tgt));
                mtmd_pack_ids = mixed_ids.count(arch) > 0;
                mtmd_pack = mtmd_pack_ids || (plain_embd.count(arch) > 0 && llama_model_get_tok_embd_rows_inp(model_tgt, &tok, 1, row.data()));
                if (!mtmd_pack) {
                    SRV_WRN("--mtmd-pack is off: not supported for architecture '%s'\n", arch);
                }
            }

            if (params_base.mmproj_vram_reserve != 0) {
                const size_t reserve = params_base.mmproj_vram_reserve < 0
                    ? mtmd_encode_vram_need_max(mctx)
                    : (size_t) params_base.mmproj_vram_reserve * 1024 * 1024;

                // the hot store was sized before the reserve was known
                llama_model_set_vram_reserve(model_tgt, reserve);
                llama_expert_hotstore_free_bytes(ctx_tgt, reserve);
                SRV_INF("keeping %zu MiB of VRAM free for the media encode\n", reserve / (1024*1024));
            }

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        // debug: hold VRAM after the load, to test what runs close to the limit
        static ggml_backend_buffer_t vram_hog = nullptr;
        if (const char * hog_mib = getenv("LLAMA_DEBUG_VRAM_HOG_MIB"); hog_mib && !vram_hog) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            vram_hog = dev ? ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), (size_t) atoll(hog_mib) * 1024 * 1024) : nullptr;
            SRV_WRN("LLAMA_DEBUG_VRAM_HOG_MIB: %s %s MiB of VRAM\n", vram_hog ? "holding" : "failed to allocate", hog_mib);
        }
        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // the head slots come after the normal slots, so the normal slots keep their ids
        const int n_heads = std::max(0, params_base.hydra_heads);
        const int n_slots = params_base.n_parallel + n_heads;

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        if (n_heads > 0) {
            SRV_INF("hydra: %d head slots (ids %d..%d), their recurrent states are made when a hydra starts (%u state cells now)\n",
                    n_heads, params_base.n_parallel, n_slots - 1, llama_seq_cells(ctx_tgt));
        }

        // initialize slots
        for (int i = 0; i < n_slots; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, n_slots));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");

            if (!params_base.speculative.policy.empty()) {
                try {
                    draft_policy.load(params_base.speculative.policy);
                    draft_policy.resolve(params_base.speculative.types);
                    SRV_INF("drafting by output region, policy '%s'\n", params_base.speculative.policy.c_str());
                } catch (const std::exception & e) {
                    SRV_ERR("--spec-policy: %s\n", e.what());
                    return false;
                }
            }
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        // below the op-offload threshold a batch the tier does not serve runs every expert on the CPU, so let the hot
        // store serve up to the threshold: short prompts and prompt chunks between two checkpoints use the hot experts
        // too (the tier beats the CPU matmul by 15-30% there, PLAN-ngram-mod-expert-cache.md section 16). Above it
        // the stock path uploads the whole expert tensors, which wins for large batches. At the threshold itself the
        // two are even. With the fetch lane the tier takes a grown ubatch up to 512 tokens, as long as the lane's cost model
        // says it beats the full upload (llama_expert_tier_fetch_lane); a batch above the threshold still grows the small generation ubatch first
        if (params_base.expert_hot_s != 0 && params_base.expert_tier_max_tokens == 0 && params_base.op_offload_min_batch > 1) {
            llama_expert_tier_set_split_max(params_base.op_offload_min_batch - 1);
            const int32_t n_tier = llama_expert_tier_widen(std::max(params_base.op_offload_min_batch - 1, llama_expert_tier_fetch_lane()));
            SRV_INF("the expert hot store serves batches up to %d tokens (op-offload threshold %d)\n",
                    n_tier, params_base.op_offload_min_batch);
        }

        // all heads generating are one batch of n_heads x (1 + draft) tokens. The expert hot store serves batches up to
        // 32 tokens by default, so widen it to that batch where the device has an MMQ path for the weights
        if (n_heads > 0 && params_base.expert_hot_s != 0 && params_base.expert_tier_max_tokens == 0) {
            const int32_t n_want = n_heads * (1 + (spec ? common_speculative_n_max(&params_base.speculative) : 0));
            const int32_t n_tier = llama_expert_tier_widen(n_want);
            if (n_tier < n_want) {
                SRV_INF("hydra: %d heads decode %d tokens per step, the expert hot store serves at most %d, so wider steps run on the stock path\n",
                        n_heads, n_want, n_tier);
            } else {
                SRV_INF("hydra: %d heads decode %d tokens per step, the expert hot store serves them (up to %d)\n", n_heads, n_want, n_tier);
            }
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        bool spec_adaptive = params_base.speculative.adaptive_width;
        bool spec_depth    = false;

        if (spec_adaptive) {
            if (!spec) {
                spec_adaptive = false;
            } else if (common_speculative_n_max(&params_base.speculative) != params_base.speculative.draft.n_max) {
                SRV_WRN("%s", "--spec-adaptive-width only drives the draft-model speculators, "
                        "and another speculator here drafts wider. disabling it\n");
                spec_adaptive = false;
            } else if (params_base.expert_hot_s == 0) {
                // no cold experts to price a draft token by: adapt the depth instead
                SRV_INF("--spec-adaptive-width: no expert hot store, adapting the draft depth in [1, %d]\n",
                        params_base.speculative.draft.n_max);
                spec_adaptive = false;
                spec_depth    = true;
            }
        }

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

            // TODO: test the memory with a bounded rollback (RS), then enable it
            const auto is_supported = [](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            };

            const char * reason = nullptr;
            if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.hydra_heads > 0) {
                // the heads of a hydra share the cells of their root in their own way
                reason = "not compatible with --hydra-heads";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (n_swa > 0) {
                // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
                reason = "not supported with a sliding window, it needs --swa-full";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        for (int i = 0; i < n_slots; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.is_head = i >= params_base.n_parallel;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                n_slot_release++;
                queue_tasks.pop_deferred_tasks(id_slot);
                if (slots[id_slot].is_head) {
                    t_head_done_us = ggml_time_us();      // see hydra_trim()
                }
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.callback_on_guard_abort = [this](server_slot & slot) {
                if (!guard_restore_parked(slot)) {
                    slot.prompt_clear();
                }
            };

            // kept across tasks: the fit describes the box and the model, not one request
            slot.spec_w.reset(spec_adaptive);
            slot.spec_d.init(spec_depth, params_base.speculative.draft.n_max);

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, n_slots), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);

            if (!params_base.cache_disk_path.empty()) {
                const size_t limit_size = 1024ull*1024ull*(params_base.cache_disk_max_size_mib < 0 ? 0 : params_base.cache_disk_max_size_mib);

                SRV_WRN("%s", "--cache-disk is experimental, its behavior and file format can change in the future\n");

                const auto id_tgt = llama_state_seq_compat_id(ctx_tgt);
                const auto id_dft = ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt;
                prompt_cache->disk = std::make_unique<server_prompt_cache_disk>(
                        params_base.cache_disk_path, server_prompt_cache_disk_compat(params_base, id_tgt, id_dft), limit_size, mctx != nullptr);
                prompt_cache->disk->min_tokens = params_base.cache_disk_min_tokens;
                prompt_cache->disk->lora       = params_base.lora_adapters;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");

            if (!params_base.cache_disk_path.empty()) {
                SRV_WRN("%s", "--cache-disk needs the prompt cache, it is ignored\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.slot_ram_limit_mib != 0) {
            ram_store.enabled = true;
            ram_store.limit   = params_base.slot_ram_limit_mib < 0 ? 0 : 1024ull*1024ull*params_base.slot_ram_limit_mib;

            SRV_INF("RAM slot store is enabled, size limit: %s\n",
                    ram_store.limit == 0 ? "no limit" : (std::to_string(params_base.slot_ram_limit_mib) + " MiB").c_str());
        }

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });
        queue_tasks.on_idle_tick([this]() {
            return gpu_lease.active() && ggml_time_us() >= gpu_lease.t_expire_us;
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        if (!guard_probe_template() && params_base.loop_guard.mode >= COMMON_LOOP_GUARD_NOTE) {
            SRV_ERR("%s", "--loop-guard note and reflect put a system message after an assistant message, and the chat template does not render one there\n");
            SRV_ERR("%s", "load a template that does with --chat-template-file, e.g. models/templates/Qwen3.6-35B-A3B-unsloth-loop-guard.jinja. See PLAN-loop-guard.md\n");
            return false;
        }

        return true;
    }

    // find what the chat template puts around a system message that follows an assistant message
    bool guard_probe_template() {
        static const std::string mark_r = "LGPROBER";
        static const std::string mark_c = "LGPROBEC";
        static const std::string mark_z = "LGPROBEZ";

        // text between two marks, and the text after the second one
        auto cut = [&](bool with_content, bool thinking, std::string & pre, std::string & post, std::string & gen) {
            common_chat_templates_inputs inputs;
            inputs.use_jinja             = chat_params.use_jinja;
            inputs.chat_template_kwargs  = chat_params.chat_template_kwargs;
            inputs.reasoning_format      = chat_params.reasoning_format;
            inputs.enable_thinking       = thinking;
            inputs.add_generation_prompt = true;

            common_chat_msg user;
            user.role    = "user";
            user.content = "LGPROBEU";

            common_chat_msg assistant;
            assistant.role              = "assistant";
            assistant.reasoning_content = mark_r;
            assistant.content           = with_content ? mark_c : "";

            common_chat_msg system;
            system.role    = "system";
            system.content = mark_z;

            inputs.messages = { user, assistant, system };

            const auto res = common_chat_templates_apply(chat_params.tmpls.get(), inputs);

            const std::string & mark_a = with_content ? mark_c : mark_r;

            const std::string prompt = res.prompt.str();

            const size_t pos_a = prompt.find(mark_a);
            const size_t pos_z = prompt.find(mark_z);
            if (pos_a == std::string::npos || pos_z == std::string::npos || pos_z < pos_a) {
                return false;
            }

            pre  = prompt.substr(pos_a + mark_a.size(), pos_z - pos_a - mark_a.size());
            post = prompt.substr(pos_z + mark_z.size());
            gen  = res.generation_prompt;

            return !pre.empty() && !post.empty();
        };

        guard_tmpl = {};

        try {
            std::string post;
            std::string gen;

            guard_tmpl.ok =
                cut(false, true,  guard_tmpl.pre_think,   guard_tmpl.post_on,  guard_tmpl.gen_on) &&
                cut(false, false, guard_tmpl.pre_think,   guard_tmpl.post_off, guard_tmpl.gen_off) &&
                cut(true,  true,  guard_tmpl.pre_content, post,                gen);

            // no generation prompt: the reply's own opening is whatever the template puts before an answer
            if (guard_tmpl.ok && guard_tmpl.gen_off.empty()) {
                auto render = [&](bool with_reply) {
                    common_chat_templates_inputs inputs;
                    inputs.use_jinja             = chat_params.use_jinja;
                    inputs.chat_template_kwargs  = chat_params.chat_template_kwargs;
                    inputs.reasoning_format      = chat_params.reasoning_format;
                    inputs.enable_thinking       = false;
                    inputs.add_generation_prompt = false;

                    common_chat_msg user;
                    user.role    = "user";
                    user.content = "LGPROBEU";
                    inputs.messages = { user };

                    if (with_reply) {
                        common_chat_msg assistant;
                        assistant.role    = "assistant";
                        assistant.content = mark_c;
                        inputs.messages.push_back(assistant);
                    }

                    return common_chat_templates_apply(chat_params.tmpls.get(), inputs).prompt.str();
                };

                const std::string p_user  = render(false);
                const std::string p_reply = render(true);
                const size_t      pos_c   = p_reply.find(mark_c);
                if (pos_c != std::string::npos && pos_c >= p_user.size() && p_reply.compare(0, p_user.size(), p_user) == 0) {
                    guard_tmpl.open_off = p_reply.substr(p_user.size(), pos_c - p_user.size());
                }
            }
        } catch (const std::exception & e) {
            SRV_TRC("loop guard: the chat template refused a system message after an assistant message: %s\n", e.what());
            guard_tmpl.ok = false;
        }

        if (guard_tmpl.ok && params_base.loop_guard.mode != COMMON_LOOP_GUARD_OFF) {
            SRV_INF("loop guard: mode = %s\n", common_loop_guard_mode_name(params_base.loop_guard.mode));
            SRV_INF("loop guard: note framing, after thinking: '%s'\n", guard_escape(guard_tmpl.pre_think).c_str());
            SRV_INF("loop guard: note framing, after content:  '%s'\n", guard_escape(guard_tmpl.pre_content).c_str());
            SRV_INF("loop guard: note framing, next reply:     '%s'\n", guard_escape(guard_tmpl.post_on).c_str());
            SRV_INF("loop guard: note framing, no thinking:    '%s'\n", guard_escape(guard_tmpl.post_off).c_str());
            if (!guard_tmpl.open_off.empty()) {
                SRV_INF("loop guard: no generation prompt, reflection opens with: '%s'\n", guard_escape(guard_tmpl.open_off).c_str());
            }
        }

        return guard_tmpl.ok;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around). A client only addresses the normal slots, never a head
        id_slot = id_slot % params_base.n_parallel;

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt_epoch;
            info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();
            info.is_head = slot.is_head;

            res.push_back(info);
        }
        return res;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            infos[i].can_donate = other.is_processing()
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        slot.prompt_save(*prompt_cache);

        const auto lora = get_task_lora(task);

        // under --ctx-max the cache may have shrunk below the size of the cached state
        {
            int lcp = 0;
            float f_keep = -1.0f;
            const auto it = prompt_cache->find_better(slot.prompt, task.tokens, lora, lcp, f_keep);
            if (it != prompt_cache->states.cend()) {
                maybe_grow_for_restore(slot, (int32_t) it->prompt.tokens.size());
            }
        }

        if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // the prompt may spell the cached text with other tokens than the ones the model sampled
        if (task.params.cache_prompt && !slot.prompt.tokens.empty() && task.type == SERVER_TASK_TYPE_COMPLETION) {
            const int64_t t_start = ggml_time_us();
            const size_t  n_old   = task.tokens.size();

            const auto edits = task.tokens.align_to(slot.prompt.tokens, vocab);

            if (!edits.empty()) {
                // message positions after a replacement move with it
                for (auto & span : task.params.message_spans.spans) {
                    int64_t shift = 0;
                    for (const auto & e : edits) {
                        if (e[0] + e[1] <= span.pos) {
                            shift += (int64_t) e[2] - (int64_t) e[1];
                        }
                    }
                    span.pos = (size_t) ((int64_t) span.pos + shift);
                }

                SLT_INF(slot, "prompt spells the cached text with other tokens at %zu places, took the cached tokens (%zu -> %zu tokens, %.2f ms)\n",
                        edits.size(), n_old, task.tokens.size(), (ggml_time_us() - t_start) / 1000.0);
            }
        }

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        slot.prompt.n_system = -1;
        slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                slot.prompt.n_system = (int32_t) span.pos;
                break;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            // the loop guard reads the raw logits too
            const bool need_pre_sample_logits =
                (task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs) ||
                task.params.loop_guard.mode != COMMON_LOOP_GUARD_OFF;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        guard_begin(slot);

        // the region tracker starts inside thinking when the prompt opened it (e.g. a generation prompt ending in <think>)
        {
            std::string tail;
            const auto & toks = slot.task->tokens;
            for (size_t i = toks.size() > 4 ? toks.size() - 4 : 0; i < toks.size(); i++) {
                if (toks[i] != LLAMA_TOKEN_NULL) {
                    tail += common_token_to_piece(slot.ctx_tgt, toks[i], true);
                }
            }
            while (!tail.empty() && isspace((unsigned char) tail.back())) {
                tail.pop_back();
            }
            slot.draft_region.reset(tail.size() >= 7 && tail.compare(tail.size() - 7, 7, "<think>") == 0);
        }

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    void guard_begin(server_slot & slot) {
        const auto & lg = slot.task->params.loop_guard;

        if (lg.mode == COMMON_LOOP_GUARD_OFF || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
            return;
        }

        slot.guard.mon.configure(lg.n_gram, lg.n_window, lg.n_min, lg.n_line_min, lg.n_words, lg.n_words_min);

        // a note needs chat turns, a client that can hold them, and a template that renders them.
        // A hydra head is a branch of its own for the client, unlike the copies of an n > 1 request
        slot.guard.intervene =
            lg.mode >= COMMON_LOOP_GUARD_NOTE && guard_tmpl.ok &&
            slot.task->params.res_type == TASK_RESPONSE_TYPE_OAI_CHAT &&
            (slot.task->hydra || (slot.task->params.n_cmpl == 1 && !slot.task->is_child()));

        if (lg.mode >= COMMON_LOOP_GUARD_NOTE && !slot.guard.intervene) {
            SLT_WRN(slot, "%s", "loop guard: this request is only watched (needs /v1/chat/completions, n = 1, and a chat template that passed the startup check)\n");
        }

        if (!lg.trace_dir.empty()) {
            const auto path = std::filesystem::path(lg.trace_dir) / string_format("%012" PRId64 "-task%d.tsv", ggml_time_ms(), slot.task->id);

            slot.guard.trace.open(path);
            if (slot.guard.trace) {
                slot.guard.trace << "i\ttoken\tphase\tlogprob\tentropy\trate\tnovelty\tline_repeats\ttrip\tpiece\n";
            } else {
                SLT_ERR(slot, "loop guard: failed to create %s\n", path.string().c_str());
            }
        }
    }

    // text of the model that goes into a note or a prompt: short, and with no angle brackets,
    // so that it cannot spell a special token
    static std::string guard_plain(const std::string & text, size_t n_max = 200) {
        std::string res = text.substr(0, n_max);
        res.resize(validate_utf8(res));
        std::replace(res.begin(), res.end(), '<', '(');
        std::replace(res.begin(), res.end(), '>', ')');
        return string_strip(res);
    }

    // a text of the loop guard: the one from the request if it has one, with {evidence} filled in
    static std::string guard_text(const std::string & custom, const std::string & built_in, const std::string & evidence) {
        std::string res = custom.empty() ? built_in : custom;
        string_replace_all(res, "{evidence}", evidence);
        return res;
    }

    // the note of the "note" mode, and the fallback of the "reflect" mode
    static std::string guard_note_text(const common_params_loop_guard & lg, const std::string & evidence) {
        return guard_text(lg.note_text,
                "LOOP GUARD: a monitor ended your last reply because it went in circles. {evidence}"
                " Going over it again will not help. Write what the user asked for now, from what you already have."
                " If the task cannot be done as asked, say so plainly.",
                evidence);
    }

    // the text around the reflection's advice in the note of the "reflect" mode
    static std::string guard_note_header(const common_params_loop_guard & lg, const std::string & evidence) {
        return guard_text(lg.note_header, "LOOP GUARD: a monitor ended your last reply because it went in circles.", evidence);
    }

    static std::string guard_note_footer(const common_params_loop_guard & lg, const std::string & evidence) {
        return guard_text(lg.note_footer, "", evidence);
    }

    // feed one generated token to the loop guard
    void guard_push(server_slot & slot, const completion_token_output & result, const std::string & piece) {
        const auto & lg = slot.task->params.loop_guard;
        auto & g = slot.guard;

        const auto phase = common_sampler_get_phase(slot.smpl.get());
        if (phase != g.phase) {
            // a draft copied from the thinking into the answer is not a repeat
            g.mon.reset();
            g.phase        = phase;
            // an interjection waits for a seam in the next phase, e.g. after a tool call is written
            g.trip_pending = g.trip_pending && g.interject;
        }

        // forced output repeats honestly, and a half written tool call cannot be closed
        const bool watch = phase != COMMON_SAMPLER_PHASE_FORCED;
        if (watch) {
            g.mon.push(result.tok, piece, result.logprob, result.entropy);
        }

        const bool trip = watch && !g.trip_pending && g.mon.tripped(lg.rate, lg.novelty, lg.line_repeats);

        if (g.trace.is_open()) {
            g.trace << slot.stats.n_gen << '\t' << result.tok << '\t' << guard_phase_name(phase) << '\t'
                    << result.logprob << '\t' << result.entropy << '\t'
                    << g.mon.rate() << '\t' << g.mon.novelty() << '\t' << g.mon.line_repeats << '\t' << (trip ? 1 : 0) << '\t' << guard_escape(piece) << '\n';
        }

        if (!trip) {
            return;
        }

        g.n_trips++;

        SLT_WRN(slot, "loop guard: trip %d in %s, n_gen = %d, novelty = %.3f, rate = %.2f, line repeats = %d, mean logprob = %.2f, mean entropy = %.2f, line = '%s'\n",
                g.n_trips, guard_phase_name(phase), (int) slot.stats.n_gen, g.mon.novelty(), g.mon.rate(), g.mon.line_repeats,
                g.mon.mean_logprob(), g.mon.mean_entropy(), g.mon.line_top.c_str());

        if (g.intervene) {
            if (g.n_notes >= lg.n_max) {
                g.stop = true;
            } else {
                g.trip_pending = true;
                g.n_wait       = 0;

                g.signals = json {
                    {"novelty",      g.mon.novelty()},
                    {"rate",         g.mon.rate()},
                    {"line_repeats", g.mon.line_repeats},
                    {"line",         g.mon.line_top},
                    {"n_tokens",     g.mon.n_tokens},
                    {"mean_logprob", g.mon.mean_logprob()},
                    {"mean_entropy", g.mon.mean_entropy()},
                };

                g.evidence = string_format("The reply spent %d tokens in its %s, and only %d%% of its last %d words were new: it kept going over the same things.",
                        g.mon.n_tokens, phase == COMMON_SAMPLER_PHASE_REASONING ? "thinking" : "answer", (int) (100.0f * g.mon.novelty() + 0.5f), g.mon.n_words);
                if (g.mon.line_repeats >= 3 && !g.mon.line_top.empty()) {
                    g.evidence += string_format(" This line came %d times: \"%s\".", g.mon.line_repeats, guard_plain(g.mon.line_top).c_str());
                }

                g.note = guard_note_text(lg, g.evidence);
            }
        }

        g.mon.rearm(lg.line_repeats);
    }

    // true if appending the tokens `add` of `text` gives what tokenizing the reply and `text` in one piece gives.
    // the client sends the reply back as text, and its tokens have to match the cache
    bool guard_seam_ok(const server_slot & slot, const llama_tokens & add, const std::string & text) const {
        // the chat template trims a message
        if (slot.generated.text.empty() || std::isspace((unsigned char) slot.generated.text.back())) {
            return false;
        }

        // the end of the reply: tokens that are decoded, then the one that waits
        llama_tokens tail;
        const int n = slot.prompt.n_tokens();
        for (int i = std::max(0, n - 15); i < n; ++i) {
            const llama_token tok = slot.prompt.tokens[i];
            if (tok == LLAMA_TOKEN_NULL) {
                tail.clear();
            } else {
                tail.push_back(tok);
            }
        }
        tail.push_back(slot.sampled);

        const llama_tokens joined = common_tokenize(vocab, common_detokenize(vocab, tail, true) + text, false, true);

        // the head of `tail` has lost its left context, so compare only around the seam
        const size_t n_tail = std::min<size_t>(2, tail.size());
        if (joined.size() < n_tail + add.size()) {
            return false;
        }

        return std::equal(tail.end() - n_tail, tail.end(), joined.end() - add.size() - n_tail) &&
               std::equal(add.begin(), add.end(), joined.end() - add.size());
    }

    void send_guard_event(server_slot & slot, const json & event, bool split = false, const std::string & generation_prompt = "") {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        res->loop_guard              = event;
        res->guard_split             = split;
        res->guard_generation_prompt = generation_prompt;

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.n_prompt_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        queue_results.send(std::move(res));
    }

    // close the reply, add `note` as a system turn and open a new reply.
    // everything is appended, the context of the reply is not changed. See PLAN-loop-guard.md section 3.4
    void guard_inject(server_slot & slot, const std::string & note, const llama_tokens & add) {
        auto & g = slot.guard;

        const bool think_on = guard_think_after(slot);
        const std::string & generation_prompt = think_on ? guard_tmpl.gen_on : guard_tmpl.gen_off;

        // the grammar of the request (e.g. a JSON schema) has to start again with the new reply, same as the parser
        if (!common_sampler_restart_grammar(slot.smpl.get(), vocab, generation_prompt)) {
            send_error(slot, "loop guard: the grammar of the request does not accept the reply after the note", ERROR_TYPE_SERVER);
            slot.release();
            return;
        }

        server_task next(SERVER_TASK_TYPE_COMPLETION);

        next.id      = slot.task->id;
        next.index   = slot.task->index;
        next.id_slot = slot.task->id_slot;
        next.params  = slot.task->params;

        // a child (n_cmpl or hydra head) stays one
        next.id_parent    = slot.task->id_parent;
        next.hydra        = slot.task->hydra;
        next.hydra_n_root = slot.task->hydra_n_root;

        // the hop must reuse the whole slot
        next.params.cache_prompt = true;

        next.tokens = slot.prompt.tokens.clone();
        next.tokens.push_back(slot.sampled);
        next.tokens.insert(add);

        if (g.n_prompt_tokens < 0) {
            g.n_prompt_tokens = slot.task->n_tokens();
        }

        // the reply so far is a message of its own from here on
        if (slot.task->params.stream) {
            json event = {
                {"event",   "note"},
                {"phase",   guard_phase_name(g.phase)},
                {"message", json {{"role", "system"}, {"content", note}}},
            };
            if (g.interject) {
                event["source"] = "interject";
            }
            send_guard_event(slot, event, true, generation_prompt);
        } else {
            g.segments.push_back({ slot.generated.text, note, generation_prompt });
        }

        slot.generated = {};
        slot.n_sent_text  = 0;
        slot.last_nl_pos  = 0;
        slot.has_new_line = false;

        // the sampler has to know about the thinking tags that are added here
        for (const llama_token tok : add) {
            common_sampler_accept_prompt(slot.smpl.get(), tok);
        }

        // the new reply may have to state what the old one stated. Penalties and DRY would stop it
        if (slot.task->params.loop_guard.rep_after == 1) {
            common_sampler_reset_rep(slot.smpl.get());
        } else if (slot.task->params.loop_guard.rep_after == 2) {
            common_sampler_set_rep_off(slot.smpl.get(), true);
        }

        SLT_INF(slot, "loop guard: %s added in %s, %d tokens: %s\n",
                g.interject ? "interjection" : string_format("note %d", g.n_notes).c_str(), guard_phase_name(g.phase), (int) add.size(), note.c_str());

        slot.task  = std::make_unique<const server_task>(std::move(next));
        slot.state = SLOT_STATE_STARTED;

        g.hop = true;

        g.mon.reset();
        g.phase = common_sampler_get_phase(slot.smpl.get());
    }

    // does the reply after a note start with a thinking block
    static bool guard_think_after(const server_slot & slot) {
        // the reply after an interjection answers at once
        return !slot.guard.interject && slot.task->params.guard_thinking && slot.task->params.loop_guard.think_after;
    }

    // what the note is wrapped in: the end of the reply, a system turn, the start of the next reply
    std::string guard_frame(const server_slot & slot, const std::string & text, bool think_on) const {
        const bool in_think = slot.guard.phase == COMMON_SAMPLER_PHASE_REASONING;

        return (in_think ? guard_tmpl.pre_think : guard_tmpl.pre_content) + text +
               (think_on ? guard_tmpl.post_on   : guard_tmpl.post_off);
    }

    // park the request in host memory and run the reflection on the slot, after the parked context.
    // returns false if the reflection could not start, the slot is then unchanged
    bool guard_begin_reflection(server_slot & slot) {
        auto & g = slot.guard;

        static const std::string grammar =
            "root ::= \"CAUSE: \" sent \"\\nSTUCK: \" (\"yes\" | \"no\") \"\\nNOTE: You \" sent (\" \" sent)? (\" \" sent)? \"\\n\"?\n"
            "sent ::= ([^\\n<>.!?] | \".\" [0-9a-z]){1,250} [.!?]\n";

        // the verdict comes after the cause, so that it follows from what the model just wrote.
        // The sentences are counted by the grammar: a reflection that may ramble does ramble, and its
        // note then walks the agent back into the loop
        const auto & lg = slot.task->params.loop_guard;

        const std::string prompt = guard_text(lg.reflect_prompt,
            "LOOP GUARD REFLECTION. A monitor stopped the assistant's reply above. {evidence}\n"
            "You are not the assistant. Do not do the task yourself. Judge the reply above, and answer in exactly three lines:\n"
            "CAUSE: one sentence: what the reply keeps going back to.\n"
            "STUCK: yes if it goes over the same point again and again without a new result. no if the repeated text is real progress, like the rows of a long table or the next part of a long text.\n"
            "NOTE: a short note to the assistant, starting with You. Tell it to stop going over that point and to write its answer now. "
            "Do not give any value, reading or result of your own: if the assistant reached the same result more than once, tell it to keep that one. "
            "If the task cannot be done as asked (the clues contradict each other, or the data is missing or unreadable), tell it to say so in its answer instead of forcing a result.",
            g.evidence);

        const llama_tokens add = common_tokenize(vocab, guard_frame(slot, prompt, false) + guard_tmpl.open_off, false, true);

        server_task next(SERVER_TASK_TYPE_COMPLETION);

        next.id        = slot.task->id;
        next.index     = slot.task->index;
        next.id_slot   = slot.task->id_slot;
        next.id_parent    = slot.task->id_parent;
        next.hydra        = slot.task->hydra;
        next.hydra_n_root = slot.task->hydra_n_root;

        // response formatting of the request, so that the events of the reflection reach its stream
        next.params.res_type          = slot.task->params.res_type;
        next.params.oaicompat_model   = slot.task->params.oaicompat_model;
        next.params.oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;
        next.params.verbose           = slot.task->params.verbose;

        // the text goes out as loop guard events, not as a reply
        next.params.stream           = false;
        next.params.cache_prompt     = true;
        next.params.n_predict        = lg.reflect_n_predict;
        next.params.t_max_predict_ms = 120000;
        next.params.repetition_stop  = 96;

        next.params.sampling            = params_base.sampling;
        next.params.sampling.seed       = slot.task->params.sampling.seed;
        next.params.sampling.temp       = lg.reflect_temp;
        next.params.sampling.n_probs    = 0;

        // no repetition control: the reflection has to quote the reply as it is
        next.params.sampling.penalty_repeat  = 1.0f;
        next.params.sampling.penalty_freq    = 0.0f;
        next.params.sampling.penalty_present = 0.0f;
        next.params.sampling.dry_multiplier  = 0.0f;
        next.params.sampling.grammar    = common_grammar(COMMON_GRAMMAR_TYPE_USER, grammar);
        next.params.sampling.logit_bias = slot.task->params.sampling.logit_bias;

        next.tokens = slot.prompt.tokens.clone();
        next.tokens.push_back(slot.sampled);
        next.tokens.insert(add);

        common_sampler_ptr smpl;
        try {
            smpl.reset(common_sampler_init(model_tgt, next.params.sampling));
        } catch (const std::exception & e) {
            SLT_ERR(slot, "loop guard: failed to make the sampler of the reflection: %s\n", e.what());
            return false;
        }

        const int64_t t_start = ggml_time_us();

        // a hydra head shares the root's cells with the other heads: a full park would give it its own copy
        // of the root on restore. The reflection only appends, so the head's cells stay put and only the
        // state it overwrites is parked
        g.parked.light = slot.task->hydra && params_base.kv_unified;

        std::string err;
        if (!(g.parked.light ? guard_park_light(slot, g.parked.state, err) : slot_state_capture(slot, g.parked.state, err))) {
            SLT_ERR(slot, "loop guard: failed to park the request: %s\n", err.c_str());
            g.parked.state = {};
            return false;
        }

        SLT_INF(slot, "loop guard: parked %d tokens in host memory%s, %.3f MiB in %.1f ms\n",
                slot.prompt.n_tokens(), g.parked.light ? " (recurrent and SWA state, the KV cells stay)" : "",
                g.parked.state.size() / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1e3);

        if (slot.task->params.stream) {
            send_guard_event(slot, json {
                {"event",   "reflect_start"},
                {"phase",   guard_phase_name(g.phase)},
                {"signals", g.signals},
            });
        }

        if (g.n_prompt_tokens < 0) {
            g.n_prompt_tokens = slot.task->n_tokens();
        }

        g.parked.sampled               = slot.sampled;
        g.parked.n_sent_text           = slot.n_sent_text;
        g.parked.last_nl_pos           = slot.last_nl_pos;
        g.parked.has_new_line          = slot.has_new_line;
        g.parked.n_predict_max         = slot.n_predict_max;
        g.parked.stats                 = slot.stats;
        g.parked.generated              = std::move(slot.generated);
        g.parked.generated_tokens      = std::move(slot.generated_tokens);
        g.parked.generated_token_probs = std::move(slot.generated_token_probs);
        g.parked.smpl                  = std::move(slot.smpl);
        g.parked.task                  = std::move(slot.task);

        slot.generated = {};
        slot.generated_tokens.clear();
        slot.generated_token_probs.clear();
        slot.n_sent_text   = 0;
        slot.last_nl_pos   = 0;
        slot.has_new_line  = false;
        slot.n_predict_max = next.params.n_predict;
        slot.stats.n_gen   = 0; // keeps the timestamps, the reflection has its own token budget

        slot.smpl  = std::move(smpl);
        slot.task  = std::make_unique<const server_task>(std::move(next));
        slot.state = SLOT_STATE_STARTED;

        g.hop        = true;
        g.reflecting = true;
        g.reflection.clear();

        return true;
    }

    // light park: the partial state (recurrent state, SWA window) of the slot and its tokens. The global KV
    // cells are not copied: the reflection appends after them and they are cut back by position on unpark
    bool guard_park_light(const server_slot & slot, server_prompt_cache_state & state, std::string & err) const {
        const size_t size = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        try {
            state.data.main.resize(size);
            state.data.drft.clear();
        } catch (const std::bad_alloc & e) {
            err = string_format("failed to allocate %.3f MiB for the parked state: %s", size / (1024.0 * 1024.0), e.what());

            return false;
        }

        llama_state_seq_get_data_ext(ctx_tgt, state.data.main.data(), size, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        state.prompt = slot.prompt.clone();

        return true;
    }

    // undo the reflection: the partial state back first (the recurrent state then ends before the park
    // position), then drop every cell from the park position on, i.e. the waiting token and the reflection
    bool guard_unpark_light(server_slot & slot, const server_prompt_cache_state & state, std::string & err) {
        const auto & data = state.data.main;

        if (llama_state_seq_set_data_ext(ctx_tgt, data.data(), data.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != data.size()) {
            slot.prompt.clear();
            err = "failed to restore the recurrent and SWA state";

            return false;
        }

        if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, state.prompt.tokens.pos_next(), -1)) {
            slot.prompt.clear();
            err = "failed to remove the reflection from the KV cache";

            return false;
        }

        // the MTP draft context wrote the reflection too (a KV cache, so it cuts back by position)
        if (ctx_dft && ctx_dft != ctx_tgt && !llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, state.prompt.tokens.pos_next(), -1)) {
            slot.prompt.clear();
            err = "failed to remove the reflection from the draft KV cache";

            return false;
        }

        slot.prompt = state.prompt.clone();

        return true;
    }

    // put the parked context back into the slot. true if the slot holds exactly what was parked
    bool guard_restore_parked(server_slot & slot) {
        auto & g = slot.guard;

        const int32_t n_park = (int32_t) g.parked.state.prompt.tokens.size();
        const int64_t t_start = ggml_time_us();

        std::string err;
        const bool restored = g.parked.light ? guard_unpark_light(slot, g.parked.state, err) : slot_state_restore(slot, g.parked.state, err);
        const bool ok = restored && slot.prompt.n_tokens() == n_park;

        if (ok) {
            SLT_INF(slot, "loop guard: restored the parked context, %d tokens in %.1f ms\n", n_park, (ggml_time_us() - t_start) / 1e3);
        } else {
            SLT_ERR(slot, "loop guard: failed to restore the parked context: %s\n", err.c_str());
        }

        g.parked.state = {};

        return ok;
    }

    // the reflection is done: restore the parked request, then add the note or go on without one
    void guard_end_reflection(server_slot & slot) {
        auto & g = slot.guard;

        g.reflection = string_strip(slot.generated.text);

        SLT_INF(slot, "loop guard: reflection, %d tokens: %s\n", (int) slot.stats.n_gen, guard_escape(g.reflection).c_str());

        const bool ok = guard_restore_parked(slot);

        slot.task                  = std::move(g.parked.task);
        slot.smpl                  = std::move(g.parked.smpl);
        slot.sampled               = g.parked.sampled;
        slot.n_sent_text           = g.parked.n_sent_text;
        slot.last_nl_pos           = g.parked.last_nl_pos;
        slot.has_new_line          = g.parked.has_new_line;
        slot.n_predict_max         = g.parked.n_predict_max;
        slot.stats                 = g.parked.stats;
        slot.generated              = std::move(g.parked.generated);
        slot.generated_tokens      = std::move(g.parked.generated_tokens);
        slot.generated_token_probs = std::move(g.parked.generated_token_probs);

        slot.stop           = STOP_TYPE_NONE;
        slot.has_next_token = true;
        slot.i_batch        = -1;

        g.parked     = {};
        g.reflecting = false;
        g.hop        = false;

        if (!ok) {
            send_error(slot, "loop guard: failed to restore the context after the reflection", ERROR_TYPE_SERVER);
            slot.release();
            return;
        }

        // CAUSE: ... \n STUCK: yes|no \n NOTE: ...
        auto field = [&](const std::string & key) {
            const size_t pos = g.reflection.find(key);
            if (pos == std::string::npos) {
                return std::string();
            }
            const size_t beg = pos + key.size();
            const size_t end = g.reflection.find('\n', beg);
            return string_strip(g.reflection.substr(beg, end == std::string::npos ? end : end - beg));
        };

        const std::string looping = field("STUCK:");
        const std::string cause   = field("CAUSE:");
        std::string advice = guard_plain(field("NOTE:"), 1000);

        // the reflection tends to copy sentences of the footer, from an earlier note or from its own prompt. The footer is added below
        {
            const std::string footer = guard_note_footer(slot.task->params.loop_guard, g.evidence);

            size_t cut = std::string::npos;
            for (const auto & sentence : string_split<std::string>(footer, '.')) {
                const std::string head = string_strip(sentence).substr(0, 20);
                if (head.size() < 12) {
                    continue;
                }
                // case aside: the copy may start a sentence of its own
                std::string a = advice;
                std::string h = head;
                std::transform(a.begin(), a.end(), a.begin(), ::tolower);
                std::transform(h.begin(), h.end(), h.begin(), ::tolower);
                cut = std::min(cut, a.find(h));
            }
            if (cut != std::string::npos) {
                advice = string_strip(advice.substr(0, cut));

                // the cut can fall inside a sentence: "stop examining X and"
                for (const char * tail : { " and", " or", ",", ";" }) {
                    if (string_ends_with(advice, tail)) {
                        advice = string_strip(advice.substr(0, advice.size() - strlen(tail)));
                    }
                }
                if (!advice.empty() && advice.back() != '.' && advice.back() != '!' && advice.back() != '?') {
                    advice += ".";
                }
            }
        }

        if (looping == "no") {
            SLT_INF(slot, "%s", "loop guard: the reflection found no loop, the reply goes on\n");

            if (slot.task->params.stream) {
                send_guard_event(slot, json {
                    {"event", "resume"},
                    {"cause", cause},
                });
            }

            // the drafter has seen the reflection, show it the reply again
            if (slot.can_speculate()) {
                common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
            }

            return;
        }

        // no usable answer: the fixed note
        std::string note = g.note;
        if (looping == "yes" && !advice.empty()) {
            const auto & lg = slot.task->params.loop_guard;

            const std::string footer = guard_note_footer(lg, g.evidence);

            note = guard_note_header(lg, g.evidence) + " " + advice + (footer.empty() ? "" : " " + footer);
        }

        const llama_tokens add = common_tokenize(vocab, guard_frame(slot, note, guard_think_after(slot)), false, true);

        guard_inject(slot, note, add);
    }

    // act on a recorded trip, at a token where the reply can be closed cleanly
    void guard_act(server_slot & slot) {
        auto & g = slot.guard;

        if (g.interject) {
            // without a monitor nothing else tracks the phase
            g.phase = common_sampler_get_phase(slot.smpl.get());

            // a tool call or the end of the thinking is being written, it cannot be closed
            if (g.phase == COMMON_SAMPLER_PHASE_FORCED) {
                return;
            }
        }

        const std::string text = guard_frame(slot, g.note, guard_think_after(slot));

        const llama_tokens add = common_tokenize(vocab, text, false, true);

        if (!guard_seam_ok(slot, add, text)) {
            if (g.n_wait++ < 32) {
                return; // look again after the next token
            }

            SLT_WRN(slot, "%s", "loop guard: found no clean place to close the reply, the next request may not match the cache\n");
        }

        g.trip_pending = false;

        const bool reflect = !g.interject && slot.task->params.loop_guard.mode == COMMON_LOOP_GUARD_REFLECT;

        // the token that waits, the reflection and its prompt, the note, and some room to answer
        const int32_t n_need = slot.prompt.n_tokens() + 1 + (int32_t) add.size() + (reflect ? 768 : 256);
        if (n_need > std::max(slot.n_ctx, params_base.n_ctx_max)) {
            // the reply goes on, and its end reports the interjection as not applied
            if (g.interject) {
                SLT_WRN(slot, "no room for the interjection (need %d tokens), the reply goes on\n", n_need);
                return;
            }

            SLT_WRN(slot, "loop guard: no room to step in (need %d tokens), stopping\n", n_need);

            slot.stop           = STOP_TYPE_REPETITION;
            slot.has_next_token = false;

            slot.print_timings();
            send_final_response(slot);
            slot.release();

            return;
        }

        if (g.interject) {
            guard_inject(slot, g.note, add);
            g.interject = false;
            return;
        }

        g.n_notes++;

        if (reflect && guard_begin_reflection(slot)) {
            return;
        }

        guard_inject(slot, g.note, add);
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        if (FILE * f_trace = spec_step_trace()) {
            const json line = {{"tok", slot.task->id}, {"slot", slot.id}, {"us", ggml_time_us()}, {"t", token_str}};
            fprintf(f_trace, "%s\n", safe_json_to_str(line).c_str());
            fflush(f_trace);
        }

        slot.draft_region.feed(token_str);

        if (slot.task->params.loop_guard.mode != COMMON_LOOP_GUARD_OFF && slot.task->type == SERVER_TASK_TYPE_COMPLETION) {
            guard_push(slot, result, token_str);
        }

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens || slot.task->params.repetition_stop > 0) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            } else if (slot.guard.reflecting && slot.guard.parked.task->params.stream && !result.text_to_send.empty()) {
                // the reflection is shown to the client, marked as such
                send_guard_event(slot, json {
                    {"event", "reflect_delta"},
                    {"text",  result.text_to_send},
                });
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // stop at the request's context budget. This is not the out-of-room check below:
        // the budget normally sits well under n_ctx, and exists so that the caller still
        // has context left to do something with (e.g. write a handoff file). It runs first
        // so that a request stopping here never pays for a bigger cache on the way out
        if (slot.task->params.n_ctx_limit > 0 && slot.prompt.n_tokens() + 1 >= slot.task->params.n_ctx_limit) {
            slot.stop           = STOP_TYPE_CTX_LIMIT;
            slot.has_next_token = false;

            SLT_INF(slot, "stopped at the context limit, prompt.n_tokens() = %d, n_gen = %d, n_ctx_limit = %d\n",
                    slot.prompt.n_tokens(), (int) slot.stats.n_gen, slot.task->params.n_ctx_limit);
        }

        // try growing before giving up / shifting - this must run regardless of whether
        // ctx_shift is enabled: growing here also makes the ctx_shift check in
        // pre_decode() naturally skip shifting for as long as growth still has room,
        // giving "grow first, shift only once ctx_max is reached" for free rather than
        // needing separate precedence logic in the shift path itself
        if (slot.has_next_token && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            maybe_grow_mid_generation(slot);
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (slot.has_next_token && is_repeating(slot.generated_tokens, slot.task->params.repetition_stop)) {
            slot.stop           = STOP_TYPE_REPETITION;
            slot.has_next_token = false;

            SLT_WRN(slot, "stopped by repetition, n_gen = %d, repetition_stop = %d\n", (int) slot.stats.n_gen, slot.task->params.repetition_stop);
        }

        if (slot.has_next_token && slot.guard.stop) {
            slot.stop           = STOP_TYPE_REPETITION;
            slot.has_next_token = false;

            SLT_WRN(slot, "stopped by the loop guard after %d notes, n_gen = %d\n", slot.guard.n_notes, (int) slot.stats.n_gen);
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.n_prompt_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = slot.task->params.return_tokens ? std::move(slot.generated_tokens) : llama_tokens{};
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.n_prompt_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        res->guard_segments   = std::move(slot.guard.segments);
        res->guard_reflection = slot.guard.reflection;

        res->interject_not_applied = slot.guard.interject;

        queue_results.send(std::move(res));
    }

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

        const size_t vram_free = llama_vram_free(ctx_tgt);
        const size_t budget    = vram_budget_free();
        const size_t freed     = vram_free != SIZE_MAX && vram_free > vram_free_0 ? vram_free - vram_free_0 : 0;
        // the two counts disagree by hundreds of MiB on Windows, either way round
        const bool   partial   = vram_free == SIZE_MAX || std::min(vram_free, budget) < req.bytes;

        const int64_t took_ms = (ggml_time_us() - t_start) / 1000;

        SRV_INF("gpu lease %s granted to '%s': %zu MiB asked for, free %" PRId64 " -> %" PRId64 " MiB (budget %" PRId64 " MiB)%s, %d slots paused, pools trimmed %zu MiB%s%s, took %" PRId64 " ms, ttl %" PRId64 " ms\n",
                l.id.c_str(), l.holder.c_str(), req.bytes / (1024*1024), vram_mib(vram_free_0), vram_mib(vram_free), vram_mib(budget),
                partial ? ", PARTIAL" : "", n_paused, trimmed / (1024*1024),
                l.aside->n_hot_room >= 0 ? string_format(", hot store at %d slots", l.aside->n_hot_room).c_str() : "",
                l.aside->kv_spilled || l.dft_spilled ? ", KV cache moved out" : "",
                took_ms, req.ttl_ms);

        json res = gpu_lease_status();
        res["freed"]   = freed;
        res["partial"] = partial;
        res["took_ms"] = took_ms;
        return res;
    }

    // take the room back and let the slots go on, in the reverse order of gpu_lease_grant()
    json gpu_lease_release(const char * why) {
        auto & l = gpu_lease;
        GGML_ASSERT(l.active());

        const int64_t t_start = ggml_time_us();
        const int64_t held_ms = (t_start - l.t_grant_us) / 1000;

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

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    // A recurrent memory has state cells for the normal slots only (llama_context_params::n_seq_alloc). A hydra of
    // n_heads heads needs one more cell per head while it runs, taken from the expert hot store. The cells stay while
    // hydras keep coming and go back when another request starts (hydra_release)
    bool hydra_reserve(int n_heads) {
        // the heads of another hydra can still run
        int n_busy = 0;
        for (const auto & slot : slots) {
            n_busy += slot.is_head && slot.is_processing();
        }

        const uint32_t n_cells = llama_seq_cells(ctx_tgt);
        const uint32_t n_need  = (uint32_t) (params_base.n_parallel + n_busy + n_heads);

        if (n_cells == 0 || n_cells >= n_need) {
            return true;
        }

        const int64_t t_start = ggml_time_us();
        const bool ok = llama_seq_reserve(ctx_tgt, n_need);

        SRV_INF("hydra: %s state cells for %d heads, %u -> %u cells in %.1f ms, expert hot store %d slots\n",
                ok ? "made" : "FAILED to make", n_heads, n_cells, llama_seq_cells(ctx_tgt), (ggml_time_us() - t_start) / 1e3,
                llama_expert_hotstore_free_bytes(ctx_tgt, 0));

        return ok;
    }

    // A head that finished while other heads of its hydra still write gives its state cell back, so the expert hot
    // store gets the VRAM (about 2 slots of the 35B on a 6 GB card) for the heads that are left. It waits
    // HEAD_TRIM_US after the last head finished: heads that end together (crawl pages) cost one trim or none,
    // instead of a reallocation each. When no head runs, the cells stay for the next hydra (hydra_release).
    // TODO: the finished head's KV cells are the larger part (a long transcription tail is ~10k cells, 200 MiB),
    // but the unified cache holds every head's cells mixed together and only shrinks from the end, so they stay
    // until the hydra is over. Giving them back needs the cache compacted (cells moved down) while it is in use
    static constexpr int64_t HEAD_TRIM_US = 5 * 1000 * 1000;

    void hydra_trim() {
        if (t_head_done_us == 0 || ggml_time_us() - t_head_done_us < HEAD_TRIM_US) {
            return;
        }
        t_head_done_us = 0;

        int n_busy = 0;
        for (const auto & slot : slots) {
            n_busy += slot.is_head && slot.is_processing();
        }

        const uint32_t n_cells = llama_seq_cells(ctx_tgt);
        const uint32_t n_want  = (uint32_t) (params_base.n_parallel + n_busy);

        if (n_busy == 0 || n_cells <= n_want) {
            return;
        }

        const int64_t t_start = ggml_time_us();
        const bool ok = llama_seq_reserve(ctx_tgt, n_want);

        SRV_INF("hydra: %s the state cells of finished heads while %d heads still write, %u -> %u cells in %.1f ms, expert hot store %d slots\n",
                ok ? "gave back" : "FAILED to give back", n_busy, n_cells, llama_seq_cells(ctx_tgt), (ggml_time_us() - t_start) / 1e3,
                llama_expert_hotstore_free_bytes(ctx_tgt, 0));
    }

    void hydra_release() {
        const uint32_t n_cells = llama_seq_cells(ctx_tgt);

        if (params_base.hydra_heads <= 0 || n_cells <= (uint32_t) params_base.n_parallel) {
            return;
        }

        for (const auto & slot : slots) {
            if (slot.is_head && slot.is_processing()) {
                return;
            }
        }

        const int64_t t_start = ggml_time_us();
        const bool ok = llama_seq_reserve(ctx_tgt, params_base.n_parallel);

        SRV_INF("hydra: %s the heads' state cells, %u -> %u cells in %.1f ms\n",
                ok ? "gave back" : "FAILED to give back", n_cells, llama_seq_cells(ctx_tgt), (ggml_time_us() - t_start) / 1e3);
    }

    // the heads of slot's hydra that stand at an image chunk, or at a short text before one (with --mtmd-pack), whose
    // image has as many tokens as slot's, slot first (see process_mtmd_group). Heads with images of another size form
    // their own group when their turn comes. wait: a head of the hydra has not started its tail yet, all heads go
    // together in the next pass
    std::vector<const server_slot *> find_mtmd_group(const server_slot & slot, bool & wait) const {
        std::vector<const server_slot *> res;

        wait = false;

        const size_t n_batch = llama_n_batch(ctx_tgt);

        // n_tok: tokens of the image, n_text: text tokens before it
        const auto at_image = [&](const server_slot & s, size_t & n_tok, size_t & n_text) {
            if (s.state != SLOT_STATE_PROCESSING_PROMPT || !s.task || !s.task->hydra || !s.task->is_child()) {
                return false;
            }
            const auto & tokens = s.task->tokens;
            const size_t n_all = s.task->n_tokens();
            const size_t idx   = s.prompt.n_tokens();

            size_t i = idx;
            while (i < n_all && tokens[i] != LLAMA_TOKEN_NULL && i - idx < n_batch) {
                i++;
            }
            if (i >= n_all || tokens[i] != LLAMA_TOKEN_NULL || (i > idx && !mtmd_pack)) {
                return false;
            }
            const auto & chunk = tokens.find_chunk(i);
            if (mtmd_input_chunk_get_type(chunk.get()) != MTMD_INPUT_CHUNK_TYPE_IMAGE || mtmd_decode_use_non_causal(s.mctx, chunk.get())) {
                return false;
            }
            n_text = i - idx;
            n_tok  = mtmd_input_chunk_get_n_tokens(chunk.get());
            const int32_t n_ctx_limit = s.task->params.n_ctx_limit;
            return n_text + n_tok <= n_batch && (n_ctx_limit <= 0 || i + n_tok <= (size_t) n_ctx_limit);
        };

        size_t n0 = 0;
        size_t t0 = 0;
        if (!at_image(slot, n0, t0)) {
            return res;
        }

        for (const auto & other : slots) {
            if (other.id != slot.id && other.task && other.task->id_parent == slot.task->id_parent &&
                    (other.state == SLOT_STATE_STARTED || other.state == SLOT_STATE_WAIT_OTHER)) {
                wait = true;
                return res;
            }
        }

        res.push_back(&slot);

        std::string other_sizes;
        for (const auto & other : slots) {
            size_t n = 0;
            size_t t = 0;
            if (other.id == slot.id || !other.task || other.task->id_parent != slot.task->id_parent || !at_image(other, n, t) ||
                    !are_lora_equal(slot.lora, other.lora)) {
                continue;
            }
            if (n == n0) {
                res.push_back(&other);
            } else {
                other_sizes += string_format(" %d:%zu", other.id, n);
            }
        }

        if (!other_sizes.empty()) {
            SLT_INF(slot, "hydra image group: %zu heads at %zu tokens, other sizes (slot:tokens)%s go in their own groups\n",
                    res.size(), n0, other_sizes.c_str());
        }

        return res;
    }

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    // heads: the head slots (in id order, so a hydra of K heads uses the sequences n_parallel .. n_parallel + K - 1),
    // otherwise the normal slots
    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot, bool heads = false) {
        std::vector<server_slot *> free_slots;
        if (!heads) {
            for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
                free_slots.push_back(get_slot_by_id(id));
            }
            return free_slots;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot && slot.is_head) {
                free_slots.push_back(&slot);
            }
        }

        std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot * a, const server_slot * b) {
            if ((a->prompt.n_tokens() == 0) != (b->prompt.n_tokens() == 0)) {
                return a->prompt.n_tokens() == 0;
            }
            return a->t_last_used < b->t_last_used;
        });

        if (free_slots.size() > n_slots_needed) {
            free_slots.resize(n_slots_needed);
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        const int id_task = slot.task->id;

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // grow the KV cache so that a restored state fits. Under --ctx-max the cache shrinks back
    // between requests (see maybe_shrink_for_request), so it is easily smaller than a state
    // saved earlier. The next request shrinks it again to what that request needs.
    // n_tokens = 0 means the size of the state is not known yet, so grow all the way
    bool maybe_grow_for_restore(server_slot & slot, int32_t n_tokens) {
        if (params_base.n_ctx_max == 0) {
            return false;
        }

        const int32_t n_ctx_cur = llama_n_ctx_seq(ctx_tgt);

        // +1 for the cell the first sampled token lands in
        const int32_t n_target = n_tokens > 0 ? std::min(n_tokens + 1, params_base.n_ctx_max) : params_base.n_ctx_max;

        if (n_target <= n_ctx_cur) {
            return false;
        }

        // the restore replaces the whole sequence anyway, and resize() refuses while any cell
        // is still live
        slot.mem.seq_rm(slot.id, -1, -1);
        slot.prompt.clear();

        const int64_t t_start = ggml_time_us();

        const int32_t ret = llama_set_n_ctx(ctx_tgt, (uint32_t) n_target);
        if (ret != 0) {
            SLT_WRN(slot, "failed to grow the KV cache for a restore (ret = %d, target = %d) - keeping n_ctx = %d\n", ret, n_target, n_ctx_cur);

            return false;
        }

        refresh_n_ctx();

        SLT_INF(slot, "grew KV cache for a restore: n_ctx %d -> %d in %.1f ms\n", n_ctx_cur, llama_n_ctx_seq(ctx_tgt), (ggml_time_us() - t_start) / 1e3);

        return true;
    }

    // copy the whole state of the slot (target and draft context, tokens, checkpoints) to host memory
    bool slot_state_capture(const server_slot & slot, server_prompt_cache_state & state, std::string & err) const {
        const bool has_dft = ctx_dft && ctx_dft != ctx_tgt;

        common_speculative_flush(spec.get(), slot.id);

        const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t size_dft = has_dft ? llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        try {
            state.data.main.resize(size_tgt);
            state.data.drft.resize(size_dft);
        } catch (const std::bad_alloc & e) {
            err = string_format("failed to allocate %.3f MiB for the slot state: %s", (size_tgt + size_dft) / (1024.0 * 1024.0), e.what());

            return false;
        }

        llama_state_seq_get_data_ext(ctx_tgt, state.data.main.data(), size_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (has_dft) {
            llama_state_seq_get_data_ext(ctx_dft, state.data.drft.data(), size_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }

        state.prompt = slot.prompt.clone();

        return true;
    }

    // write a captured state back into the slot. On failure the slot is empty
    bool slot_state_restore(server_slot & slot, const server_prompt_cache_state & state, std::string & err) {
        const auto & data = state.data;

        {
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.main.data(), data.main.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (n != data.main.size()) {
                slot.prompt.clear(); // the KV cache may already be invalidated
                err = "unable to restore slot, no available space in KV cache";

                return false;
            }
        }

        if (!data.drft.empty()) {
            GGML_ASSERT(ctx_dft);

            const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.drft.data(), data.drft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (n != data.drft.size()) {
                slot.prompt.clear();
                err = "unable to restore the draft state of the slot";

                return false;
            }
        }

        slot.prompt = state.prompt.clone();

        return true;
    }

    // save the slot state (target and draft) into the RAM store under `name`, overwriting any
    // entry with the same name. Returns the number of bytes stored, or 0 with `err` set
    size_t ram_store_save(const server_slot & slot, const std::string & name, std::string & err) {
        const bool has_dft = ctx_dft && ctx_dft != ctx_tgt;

        const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t size_dft = has_dft ? llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        size_t size_ckpt = 0;
        for (const auto & ckpt : slot.prompt.checkpoints) {
            size_ckpt += ckpt->size();
        }

        const size_t size_new = size_tgt + size_dft + size_ckpt;

        if (ram_store.limit > 0) {
            // an entry under the same name is replaced, so its bytes are not counted twice
            size_t size_cur = ram_store.size();

            const auto it = ram_store.states.find(name);
            if (it != ram_store.states.end()) {
                size_cur -= it->second.size();
            }

            if (size_cur + size_new > ram_store.limit) {
                err = string_format(
                        "RAM slot store is full: this state needs %.3f MiB and %.3f MiB of the %.3f MiB limit are in use. "
                        "Drop a state with action=drop, or save this one with \"store\": \"disk\"",
                        size_new / (1024.0 * 1024.0), size_cur / (1024.0 * 1024.0), ram_store.limit / (1024.0 * 1024.0));

                return 0;
            }
        }

        server_prompt_cache_state state;

        if (!slot_state_capture(slot, state, err)) {
            return 0;
        }

        ram_store.states.insert_or_assign(name, std::move(state));

        return size_new;
    }

    // restore a named RAM state into the slot. Returns the number of bytes read, or 0 with `err` set
    size_t ram_store_restore(server_slot & slot, const std::string & name, std::string & err) {
        const auto it = ram_store.states.find(name);
        if (it == ram_store.states.end()) {
            err = string_format("no RAM slot state named '%s'", name.c_str());

            return 0;
        }

        maybe_grow_for_restore(slot, (int32_t) it->second.prompt.tokens.size());

        if (!slot_state_restore(slot, it->second, err)) {
            return 0;
        }

        return it->second.size();
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        common_speculative_flush(spec.get(), slot.id);
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // the GPU is lent, the task waits for the release. This also keeps image encodes off the lent memory
                    if (gpu_lease.active()) {
                        SRV_DBG("gpu lease %s held, defer task, id_task = %d\n", gpu_lease.id.c_str(), task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // the heads of a hydra run in the head slots when the server has them
                    const bool on_heads = task.hydra && task.is_parent() && params_base.hydra_heads > 0;

                    // a request that is not a hydra gets the VRAM of the heads' states back first
                    if (!on_heads) {
                        hydra_release();
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id, on_heads);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (on_heads && !hydra_reserve((int) n_child_tasks)) {
                            const std::string err = string_format("hydra: not enough memory for the states of %zu heads, send fewer heads", n_child_tasks);
                            for (const auto & child : task.child_tasks) {
                                send_error(child, err, ERROR_TYPE_UNAVAILABLE);
                            }
                            send_error(task, err, ERROR_TYPE_UNAVAILABLE);
                            break; // drop the task
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    const auto donor = find_donor(*slot, task);

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_GPU_LEASE:
                {
                    handle_gpu_lease(task);
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_PAUSE
                            || task.params.control_action == SERVER_CONTROL_ACTION_RESUME
                            || task.params.control_action == SERVER_CONTROL_ACTION_INTERJECT) {
                        handle_generation_control(task, *res);
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    const std::string filename = task.slot_action.filename;
                    const std::string filepath = task.slot_action.filepath;

                    size_t nwrite = 0;

                    if (task.slot_action.use_ram) {
                        std::string err;

                        nwrite = ram_store_save(*slot, filename, err);
                        if (nwrite == 0) {
                            send_error(task, err, ERROR_TYPE_UNAVAILABLE);
                            break;
                        }
                    } else {
                        std::vector<char> packed;
                        try {
                            packed = slot->prompt.tokens.serialize();
                        } catch (const std::exception & err) {
                            send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                            break;
                        }

                        GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                        nwrite = llama_state_seq_save_file(
                            ctx_tgt, filepath.c_str(), slot->id,
                            reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                        if (nwrite == 0) {
                            send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                            break;
                        }

                        // the draft state goes into the save file itself (save_slot_draft below). A companion
                        // .dft file left by an older save would not match this state, so it is removed
                        std::remove((filepath + ".dft").c_str());
                    }

                    // the appendices go after the llama state payload in the save file. A RAM save has no
                    // file (filepath is empty): its state already holds the checkpoints and the draft context
                    size_t nwrite_ckpt = 0;
                    if (!task.slot_action.use_ram && !save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!task.slot_action.use_ram && !save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id        = task.id;
                    res->id_slot   = id_slot;
                    res->filename  = filename;
                    res->is_save   = true;
                    res->n_tokens  = slot->prompt.tokens.size();
                    res->n_bytes   = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms      = t_save_ms;
                    res->store     = task.slot_action.use_ram ? "ram" : "disk";
                    res->ram_store = ram_store.to_json();
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    const std::string filename = task.slot_action.filename;
                    const std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;

                    if (task.slot_action.use_ram) {
                        std::string err;

                        nread = ram_store_restore(*slot, filename, err);
                        if (nread == 0) {
                            // not ERROR_TYPE_NOT_FOUND: the http layer replaces the body of every
                            // 404 with a generic one, which would hide the message
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    } else {
                        // read the token count first, then the tokens and the state. returns 0 on failure
                        // n_file_tokens: the token count in the file's header, known even when the state does not fit
                        const auto load_file = [slot](llama_context * ctx, const std::string & path, llama_tokens & tokens, size_t & n_file_tokens) {
                            size_t n_tokens = 0;
                            size_t n = llama_state_seq_load_file(ctx, path.c_str(), slot->id, nullptr, 0, &n_tokens);
                            n_file_tokens = n != 0 ? n_tokens : 0;
                            if (n != 0) {
                                tokens.resize(std::max<size_t>(1, n_tokens));
                                n = llama_state_seq_load_file(ctx, path.c_str(), slot->id, tokens.data(), tokens.size(), &n_tokens);
                            }
                            tokens.resize(n != 0 ? n_tokens : 0);
                            return n;
                        };

                        try {
                            llama_tokens packed;
                            size_t n_file_tokens = 0;
                            nread = load_file(ctx_tgt, filepath, packed, n_file_tokens);

                            // under --ctx-max the cache may be smaller than the saved state. Grow it to the size the
                            // header gives (growing to --ctx-max instead fails when that much KV does not fit, e.g.
                            // 262144 on a 6 GB GPU), and only then, as a last try, all the way. The file is still
                            // there, so reading it again is safe
                            if (nread == 0 && n_file_tokens > 0 && maybe_grow_for_restore(*slot, (int32_t) n_file_tokens)) {
                                nread = load_file(ctx_tgt, filepath, packed, n_file_tokens);
                            }
                            if (nread == 0 && maybe_grow_for_restore(*slot, 0)) {
                                nread = load_file(ctx_tgt, filepath, packed, n_file_tokens);
                            }

                            if (nread == 0) {
                                throw std::runtime_error("No available space in KV cache or invalid slot save file");
                            }

                            server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                            if (restored.size() > (size_t) slot->n_ctx) {
                                throw std::runtime_error("Restored prompt does not fit in the slot context");
                            }

                            if (!restored.validate(ctx_tgt)) {
                                throw std::runtime_error("Invalid tokens in slot save file");
                            }

                            slot->prompt.clear();
                            slot->prompt.tokens = std::move(restored);
                        } catch (const std::exception & err) {
                            slot->prompt_clear();
                            send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }

                    }

                    // nread is the end offset of the llama state payload within the file. A RAM restore has
                    // no file, and load_slot_draft would clear the draft context ram_store_restore just set
                    size_t nread_ckpt = 0;
                    size_t nread_dft  = 0;
                    if (!task.slot_action.use_ram) {
                        nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                        nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                        // files saved before the draft state was appended keep it in a companion .dft file.
                        // It is optional: without it the draft is re-primed on the next request
                        const std::string filepath_dft = filepath + ".dft";
                        if (nread_dft == 0 && ctx_dft && ctx_dft != ctx_tgt && std::ifstream(filepath_dft, std::ios::binary).good()) {
                            size_t n_tokens_dft = 0;
                            llama_tokens tokens_dft(std::max<size_t>(1, slot->prompt.tokens.size()));
                            nread_dft = llama_state_seq_load_file(ctx_dft, filepath_dft.c_str(), slot->id, tokens_dft.data(), tokens_dft.size(), &n_tokens_dft);
                            if (nread_dft == 0) {
                                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot->id, -1, -1);
                                SLT_WRN(*slot, "failed to restore the draft state from '%s' - it is re-primed on the next request\n", filepath_dft.c_str());
                            }
                        }
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id        = task.id;
                    res->id_slot   = id_slot;
                    res->filename  = filename;
                    res->is_save   = false;
                    res->n_tokens  = slot->prompt.tokens.size();
                    res->n_bytes   = nread + nread_ckpt + nread_dft;
                    res->t_ms      = t_restore_ms;
                    res->store     = task.slot_action.use_ram ? "ram" : "disk";
                    res->ram_store = ram_store.to_json();
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_DROP:
                {
                    const std::string filename = task.slot_action.filename;

                    size_t n_bytes = 0;

                    const auto it = ram_store.states.find(filename);
                    if (it != ram_store.states.end()) {
                        n_bytes = it->second.size();

                        ram_store.states.erase(it);

                        SRV_INF("dropped RAM slot state '%s', freed %.3f MiB\n", filename.c_str(), n_bytes / (1024.0 * 1024.0));
                    }

                    auto res = std::make_unique<server_task_result_slot_drop>();
                    res->id        = task.id;
                    res->id_slot   = task.slot_action.id_slot;
                    res->filename  = filename;
                    res->n_bytes   = n_bytes;
                    res->ram_store = ram_store.to_json();
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        gpu_lease_check_expiry();

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop. So has a paused slot
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait && !slot.is_paused()) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

#if defined(__GLIBC__)
                // once per busy -> idle: free pages inside the heaps stay resident until trimmed, and the
                // finished tasks' tokens and images were just freed
                if (!malloc_trimmed) {
                    malloc_trimmed = true;

                    const int64_t t_start = ggml_time_us();
                    malloc_trim(0);
                    SRV_DBG("malloc_trim while idle took %.1f ms\n", (ggml_time_us() - t_start) / 1e3);
                }
#endif

                // a lease holds the room it made, the release takes it back
                if (gpu_lease.active()) {
                    return;
                }

                // Take the expert hot store back up to what fits now that nothing is running.
                // A resize that ran while the device was momentarily short gives up slots that
                // no later resize is obliged to hand back, so without this the store only ever
                // ratchets down over the life of the server.
                const int32_t n_hot = llama_expert_hotstore_refit(ctx_tgt);

                if (n_hot >= 0 && n_hot != n_hot_idle) {
                    if (n_hot_idle >= 0) {
                        SRV_INF("hot store refit while idle: %d -> %d expert slots or FFN weights\n", n_hot_idle, n_hot);
                    }

                    n_hot_idle = n_hot;
                }

                if (llama_kv_unspill(ctx_tgt, false)) {
                    SRV_INF("%s", "moved KV cache layers back to the GPU while idle\n");
                }

                return; // skip further processing

            } else {
                malloc_trimmed = false;

                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        // between two decodes: a finished head's state cell can go
        hydra_trim();

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt || slot.is_paused()) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS || slot.is_paused()) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        start_waiting_slots();
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt_state;
                slot.preempt_tokens.clear();
                slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_tasks(slot.id);
            }
        });

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // loop guard: act on a recorded trip. No draft is in flight here, and the slot leaves the generating state.
        // A pause lands here too, so the token that waits is decoded once it resumes
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.spec_draft.empty() || slot.is_paused()) {
                return;
            }
            if (slot.guard.trip_pending) {
                guard_act(slot);
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.pause_pending) {
                slot.pause_pending = false;
                slot.paused        = true;
                SLT_INF(slot, "paused after %d tokens\n", (int) slot.stats.n_gen);
                send_control_event(slot, "paused", "client");
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.is_paused()) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                int n_draft_max = slot.get_n_draft_max();

                if (slot.spec_d.enabled && n_draft_max > 0) {
                    n_draft_max = std::min(n_draft_max, slot.spec_d.next());
                }

                // --spec-policy: the depth and the drafter for what the model is writing now
                common_speculative_type draft_prefer = COMMON_SPECULATIVE_TYPE_NONE;
                if (draft_policy.enabled && n_draft_max > 0) {
                    const auto rule = draft_policy.lookup(slot.draft_region, slot.task->params.draft_tools);
                    if (rule.n_max > 0) {
                        n_draft_max = std::min(n_draft_max, rule.n_max);
                    }
                    draft_prefer = rule.type;
                }

                // the width stays where the user put it. What adapts is how sure the drafter has
                // to be before it adds another token, which is what actually costs cold experts
                const float p_min_cur = slot.spec_w.p_min();

                if (trace > 0 && p_min_cur >= 0.0f) {
                    SLT_INF(slot, "adaptive draft p_min = %.3f (%.1f cold experts per token)\n",
                            p_min_cur, slot.spec_w.cold_per_token);
                }

                slot.spec_w.t_step_beg = ggml_time_us();

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .p_min    = */ p_min_cur,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };
                        common_speculative_get_draft_params(spec.get(), slot.id).prefer = draft_prefer;

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // a step time is only a step time when one slot owns the batch
        n_generating_last = (int) generating.size();

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                if (slot.is_paused()) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // absolute context budget for this request, 0 = none. prefill stops here
                    // just like generation does, see process_token()
                    const int32_t n_ctx_limit = slot.task->params.n_ctx_limit;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        // a loop guard hop is part of a running request, its timings and stats go on
                        if (!slot.guard.hop) {
                            slot.stats.update_prompt_start();
                        }

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        // grow ahead of prefill if this request needs more room than the
                        // current KV cache has, so it doesn't stall mid-generation later
                        {
                            std::string err;
                            if (!maybe_grow_for_request(slot, err)) {
                                send_error(slot, err, ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            // with a context budget only the head of the prompt is evaluated,
                            // so a prompt past it is not an error - the tail is just dropped
                            const int32_t n_prompt_eval = n_ctx_limit > 0
                                ? std::min(slot.task->n_tokens(), n_ctx_limit)
                                : slot.task->n_tokens();

                            if (n_prompt_eval >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // a shared cell cannot be shifted, it would move for the other slot too
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    !slot.shares_cells;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            // The reusable prefix already fills this request's budget, so there is
                            // nothing left to prefill and nothing will be sampled. Answer now and
                            // leave the memory untouched: cutting n_past back instead would ask
                            // for a rollback that a recurrent/hybrid memory cannot always do (and
                            // seq_rm aborts the process when it can't), and reprocessing from
                            // scratch would redo the whole prompt only to discard the result.
                            if (n_ctx_limit > 0 && n_past >= n_ctx_limit) {
                                // no decode runs for this request, so the prompt phase ends here
                                slot.stats.n_prompt_cached = n_past;
                                slot.stats.update_prompt_last();

                                slot.stop           = STOP_TYPE_CTX_LIMIT;
                                slot.has_next_token = false;
                                slot.truncated      = true;

                                SLT_INF(slot, "cached prefix already reaches the context limit, nothing to process (n_past = %d, task.n_tokens = %d, n_ctx_limit = %d)\n",
                                        n_past, slot.task->n_tokens(), n_ctx_limit);

                                send_final_response(slot);
                                slot.release();

                                return;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // a loop guard hop only appends. Anything else would rewind the context of the reply
                        if (slot.guard.hop && n_past != slot.prompt.n_tokens()) {
                            SLT_ERR(slot, "loop guard: the hop is not an append (n_past = %d, slot tokens = %d)\n", n_past, slot.prompt.n_tokens());
                            send_error(slot, "loop guard: failed to append to the context", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        if (!slot.guard.hop) {
                            slot.stats.n_prompt_cached    = n_past;
                            slot.stats.n_prompt_processed = 0;

                            metrics.add_prompt_cached(n_past);
                        }

                        slot.prompt.tokens.keep_first(n_past);

                        // now that n_past is settled, hand back any cache this request does
                        // not need (see maybe_grow_for_request() for the other direction)
                        if (!slot.guard.hop) {
                            maybe_shrink_for_request(slot);
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream && !slot.guard.hop) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    if (p0 == 0) {
                        slot.shares_cells = false;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks, and not for the few tokens of a loop guard hop.
                    // A hydra head is cleared when it ends, so nothing would ever restore its checkpoints
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION && !slot.guard.hop &&
                        !(slot.task->hydra && slot.task->is_child());

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();

                        // the heads of a hydra that all stand at an image of one size, or at a short text before it:
                        // one encode round and one decode for all of them
                        if (cur_token_idx < slot.task->n_tokens() && slot.task->hydra && slot.task->is_child() &&
                                lora_get_enabled_ids(slot.lora).empty()) {
                            bool wait = false;
                            const auto group = find_mtmd_group(slot, wait);
                            if (wait) {
                                return; // the other heads start their tails in this pass, go on with them in the next
                            }
                            if (group.size() >= 2) {
                                metrics_pre_decode();

                                int32_t res = 0;
                                queue_tasks.yield_to_queue([&]() {
                                    res = process_mtmd_group(group, (size_t) params_base.kv_spill_margin * 1024 * 1024, mtmd_pack_ids);
                                });

                                if (res != 0) {
                                    for (const server_slot * h : group) {
                                        server_slot & hs = slots[h->id];
                                        send_error(hs, "failed to process the images of a hydra head group", ERROR_TYPE_SERVER);
                                        hs.release();
                                    }
                                    return;
                                }

                                for (const server_slot * h : group) {
                                    server_slot & hs = slots[h->id];
                                    const auto & tokens = hs.task->tokens;

                                    size_t n_done = 0;
                                    while (tokens[hs.prompt.n_tokens()] != LLAMA_TOKEN_NULL) {
                                        hs.prompt.tokens.push_back(tokens[hs.prompt.n_tokens()]);
                                        n_done++;
                                    }

                                    const auto & chunk = tokens.find_chunk(hs.prompt.n_tokens());
                                    n_done += mtmd_input_chunk_get_n_tokens(chunk.get());
                                    hs.prompt.tokens.push_back_placeholder(chunk.get());

                                    metrics_queue_prompt(n_done);
                                    hs.stats.n_prompt_processed += n_done;
                                    hs.stats.update_prompt_last();
                                }

                                // the text after the images goes in the next pass, for all heads in one batch
                                return;
                            }
                        }

                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_token_idx == slot.n_tokens_split
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // a run of images with short text between them: one encode round and one decode for all of it
                        if (mtmd_pack && lora_get_enabled_ids(slot.lora).empty()) {
                            size_t n_max = (size_t) n_batch;
                            if (n_ctx_limit > 0) {
                                n_max = std::min(n_max, (size_t) std::max(0, n_ctx_limit - (int32_t) cur_token_idx));
                            }
                            const size_t idx_end = find_mtmd_run(slot, cur_token_idx, n_max);
                            if (idx_end > (size_t) cur_token_idx) {
                                int32_t res = 0;
                                queue_tasks.yield_to_queue([&]() {
                                    res = process_mtmd_run(slot, cur_token_idx, idx_end, (size_t) params_base.kv_spill_margin * 1024 * 1024, mtmd_pack_ids);
                                });

                                if (res != 0) {
                                    send_error(slot, "failed to process a run of mtmd chunks", ERROR_TYPE_SERVER);
                                    slot.release();
                                    return;
                                }

                                metrics_queue_prompt(idx_end - cur_token_idx);
                                slot.stats.n_prompt_processed += idx_end - cur_token_idx;
                                slot.stats.update_prompt_last();

                                for (size_t i = cur_token_idx; i < idx_end; ) {
                                    if (input_tokens[i] != LLAMA_TOKEN_NULL) {
                                        slot.prompt.tokens.push_back(input_tokens[i]);
                                        i++;
                                    } else {
                                        const auto & chunk = input_tokens.find_chunk(i);
                                        slot.prompt.tokens.push_back_placeholder(chunk.get());
                                        i += mtmd_input_chunk_get_n_tokens(chunk.get());
                                    }
                                }

                                has_mtmd = true;
                                continue;
                            }
                        }

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out, (size_t) params_base.kv_spill_margin * 1024 * 1024);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                        // the rest of the prompt is past the context budget - leave it unprocessed
                        if (n_ctx_limit > 0 && slot.prompt.n_tokens() >= n_ctx_limit) {
                            break;
                        }

                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed, or the context budget cut it short
                    if (slot.prompt.n_tokens() == slot.task->n_tokens() ||
                            (n_ctx_limit > 0 && slot.prompt.n_tokens() >= n_ctx_limit)) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        // after a loop guard hop the reply goes on with its counters and its sampler
                        if (!slot.guard.hop) {
                            slot.stats.n_gen = 0;
                            slot.init_sampler();
                        }
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx, (size_t) params_base.kv_spill_margin * 1024 * 1024);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            const int32_t n_batch_before = batch.size();
            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // the KV cache is full: pause the request that the scheduler picks so that the others can go on
    // the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
    // returns false when no request can be paused to make room
    bool preempt_slot(int32_t off) {
        GGML_ASSERT(off >= 0 && off < batch.size());

        // tokens of each slot in the batch that are not decoded yet
        std::vector<int32_t> n_undecoded;
        for (const auto & slot : slots) {
            n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
        }

        const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
        if (id_victim < 0) {
            return false;
        }

        server_slot * victim = get_slot_by_id(id_victim);

        // the entries of the victim that are not decoded yet and sit before batch index i
        const auto n_removed_before = [&](int32_t i) {
            return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                    [&](const auto & t) { return t.id_slot == victim->id; });
        };

        // fix the batch index of the other slots, then drop the entries of the victim
        victim->i_batch = -1;

        for (auto & slot : slots) {
            if (slot.i_batch >= 0) {
                slot.i_batch -= n_removed_before(slot.i_batch);
            }
            for (auto & i : slot.spec_i_batch) {
                i -= n_removed_before(i);
            }
        }

        const int32_t n_removed = n_removed_before(batch.size());
        batch.remove_slot(victim->id, off);

        victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

        // the drafts were in the entries removed above, they are made again after resuming
        if (victim->can_speculate()) {
            victim->spec_draft.clear();
            victim->spec_draft_q.clear();
            victim->spec_i_batch.clear();
            victim->spec_ckpt.clear();
            victim->spec_is_replay = false;
        }

        if (victim->state != SLOT_STATE_PREEMPTED) {
            victim->preempt_tokens = victim->prompt.tokens.get_text_tokens();
            victim->preempt_checkpoints = std::move(victim->prompt.checkpoints);
            victim->preempt_state  = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
        }

        metrics.n_kv_preempted++;
        metrics.n_kv_preempted_tokens += victim->prompt.n_tokens();

        // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
        // prompt_clear() ends the sharing, the recompute fills cells of its own
        victim->prompt_clear();
        victim->state         = SLOT_STATE_PREEMPTED;
        victim->preempt_epoch = n_slot_release;

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
            // get a cell and no smaller batch can fit: make room by pausing a request.
            // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
            // a request is paused at the first failure
            // TODO: should a request be paused before n_batch is halved down to 1?
            if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
                // idle slots keep their cells until the next task, free them before pausing a running request
                if (try_clear_idle_slots() || preempt_slot(off)) {
                    return false; // retry, cells were freed
                }
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // llama_decode() may have grown the KV cache transparently on its own (see
        // llama_context_params::n_ctx_max) - keep the server's bookkeeping in sync so the
        // next request's length checks and /props see the current size
        if (params_base.n_ctx_max != 0) {
            refresh_n_ctx();
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);

                    if (child->task->hydra) {
                        // a hydra head holds the root now; the prompt path reuses it and prefills only the tail
                        child->i_batch = -1;
                        child->stats   = server_slot_stats();
                        child->state   = SLOT_STATE_STARTED;
                    } else {
                        child->state = SLOT_STATE_DONE_PROMPT;
                    }
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress && !slot.guard.hop) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                slot.guard.hop = false;

                // stop before sampling anything, leaving the cache holding exactly the prompt:
                // - the prompt alone spent the context budget, so the caller gets the same clean
                //   stop it would get mid-generation
                // - n_predict = 0 asks to evaluate the prompt into the cache and nothing more
                const bool at_ctx_limit = slot.task->params.n_ctx_limit > 0 && slot.prompt.n_tokens() >= slot.task->params.n_ctx_limit;

                if (at_ctx_limit || !slot.has_budget()) {
                    slot.stop           = at_ctx_limit ? STOP_TYPE_CTX_LIMIT : STOP_TYPE_LIMIT_TOKEN;
                    slot.has_next_token = false;
                    slot.truncated      = slot.prompt.n_tokens() < slot.task->n_tokens();

                    SLT_INF(slot, "stopped after prompt processing, prompt.n_tokens() = %d, task.n_tokens = %d, n_ctx_limit = %d, n_predict = %d\n",
                            slot.prompt.n_tokens(), slot.task->n_tokens(), slot.task->params.n_ctx_limit, slot.task->params.n_predict);

                    send_final_response(slot);
                    slot.release();
                    slot.i_batch = -1;

                    return;
                }

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            // a step that drafted nothing still prices a step, and it is the cheapest anchor the
            // fit gets for the fixed term
            if (slot.spec_w.enabled && n_generating_last == 1) {
                int32_t cold = 0;
                int32_t n_tokens = 0;

                if (llama_expert_cold_last(slot.ctx_tgt, &cold, &n_tokens) && n_tokens == 1) {
                    slot.spec_w.add_sample(t_now - slot.spec_w.t_step_beg, cold, n_tokens);
                }
            }

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            // a softmax over the vocabulary per token (about 5% of a 35B-A3B step): only for the trace
            if (slot.task->params.loop_guard.mode != COMMON_LOOP_GUARD_OFF && !slot.task->params.loop_guard.trace_dir.empty()) {
                token_stats(slot.ctx_tgt, vocab, tok_idx, id, result.logprob, result.entropy);
            }

            if (!process_token(result, slot)) {
                if (slot.guard.reflecting) {
                    guard_end_reflection(slot);
                    return;
                }

                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            const bool want_probs = slot.task->params.sampling.n_probs > 0;
            const bool want_stats = slot.task->params.loop_guard.mode != COMMON_LOOP_GUARD_OFF && !slot.task->params.loop_guard.trace_dir.empty();

            // probabilities of the accepted tokens
            std::vector<completion_token_output> spec_out;

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                const auto i_batch = std::move(slot.spec_i_batch);
                slot.spec_i_batch.clear();

                GGML_ASSERT(i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay && slot.use_spec_rejection()) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, i_batch, slot.spec_draft);
                }
                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                // read the logits now, they are gone after the next decode
                if (want_probs || want_stats) {
                    spec_out.resize(accepted.size());
                    for (size_t i = 0; i < accepted.size(); ++i) {
                        auto & out = spec_out[i];

                        out.tok  = accepted[i];
                        out.prob = 1.0f;

                        // only the pre-sampling values can be read here, also when the request asked for post-sampling ones
                        if (want_probs) {
                            populate_token_probs(slot, out, false, params_base.special, i_batch[i]);
                        }
                        if (want_stats) {
                            token_stats(slot.ctx_tgt, vocab, i_batch[i], accepted[i], out.logprob, out.entropy);
                        }
                    }
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            if (slot.spec_w.enabled && n_generating_last == 1) {
                int32_t cold = 0;
                int32_t n_tokens = 0;

                // the count is the last decode's, whatever that was. a batch of exactly the
                // verify width is the one this step paid for, anything else is a foreign batch
                if (llama_expert_cold_last(slot.ctx_tgt, &cold, &n_tokens) && n_tokens == (int32_t) n_draft + 1) {
                    slot.spec_w.add_sample(ggml_time_us() - slot.spec_w.t_step_beg, cold, n_tokens);
                }
            }

            if (slot.spec_d.enabled) {
                // a step time is only this slot's when it owns the batch. the first cycles of a
                // request also pay for the draft context catching up on the prompt
                const bool timed = n_generating_last == 1 && slot.stats.n_draft_verif_steps > 2;
                const int64_t t_cycle = timed ? ggml_time_us() - slot.spec_w.t_step_beg : 0;
                slot.spec_d.add_cycle((int) n_draft, (int) n_accepted, t_cycle);
            }

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            if (FILE * f_trace = spec_step_trace()) {
                const json line = {
                    {"step",    slot.task ? slot.task->id : -1},
                    {"slot",    slot.id},
                    {"drafter", common_speculative_type_to_str(common_speculative_last_type(spec.get(), slot.id))},
                    {"n_draft", n_draft},
                    {"n_acc",   n_accepted},
                    {"region",  slot.draft_region.name()},
                };
                fprintf(f_trace, "%s\n", line.dump().c_str());
                fflush(f_trace);
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f;

                if (i < spec_out.size()) {
                    result.prob    = spec_out[i].prob;
                    result.probs   = std::move(spec_out[i].probs);
                    result.logprob = spec_out[i].logprob;
                    result.entropy = spec_out[i].entropy;
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    if (slot.guard.reflecting) {
                        guard_end_reflection(slot);
                        return;
                    }

                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // last slot count reported by the idle refit, so a steady state stays quiet in the log
    int32_t n_hot_idle = -1;

    // glibc: the freed memory was handed back once since the server last went idle (see server_tune_malloc())
    bool malloc_trimmed = true;

    // when the last hydra head finished, 0 = nothing to trim (hydra_trim)
    int64_t t_head_done_us = 0;

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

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
            return std::min(n_gen_max, params_base.n_ctx_grow_headroom);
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

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            // the tokens of a loop guard hop are not part of the prompt the client sent
            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set() && !slot.guard.hop) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set() && !slot.guard.hop) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,

        /* hydra_max_heads         */ impl->params_base.hydra_heads > 0 ? impl->params_base.hydra_heads : std::max(0, impl->params_base.n_parallel - 1),
        /* hydra_media_tails       */ impl->mctx != nullptr,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    return handle_results(std::move(res), req, json_value(data, "stream", false), res_type, sse_ping_interval);
}

// the hydra root is not a choice: only its prompt progress goes out, as a "hydra" chunk without choices
static json hydra_root_chunk(server_task_result * result) {
    auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result);
    if (partial == nullptr || !partial->is_progress) {
        return nullptr;
    }

    return json {
        {"object",  "chat.completion.chunk"},
        {"choices", json::array()},
        {"hydra",   {{"root_progress", partial->progress.to_json()}}},
    };
}

// send the results of the posted tasks. hydra_root_index >= 0: the result with this index is the hydra root, hide it
std::unique_ptr<server_res_generator> server_routes::handle_results(
            std::unique_ptr<server_res_generator> res,
            const server_http_req & req,
            bool stream,
            task_response_type res_type,
            int32_t sse_ping_interval,
            int hydra_root_index) {
    auto & rd = res->rd;

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                if ((int) res->index == hydra_root_index) {
                    continue;
                }
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = (int) first_result->index == hydra_root_index
            ? hydra_root_chunk(first_result.get())
            : first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval, hydra_root_index](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    if ((int) result->index == hydra_root_index) {
                        const json chunk = hydra_root_chunk(result.get());
                        output = chunk.is_null() ? "" : format_oai_sse(chunk);
                        return true;
                    }
                    json res_json = result->to_json();
                    if (res_json.is_null()) {
                        // a result that only starts the stream (the heads of a hydra send one each)
                        output = "";
                        return true;
                    }
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

// hydra: one root (the shared messages) and N heads (root + the head's own messages), see PLAN-hydra.md.
// The root is prefilled once into one slot, each head forks from it in its own slot and prefills only its tail,
// then all heads decode in the same batch. Choice i of the reply is head i
std::unique_ptr<server_res_generator> server_routes::handle_hydra(const server_http_req & req, const json & body) {
    auto res = create_response();
    auto & rd = res->rd;

    res->set_req(&req);

    const auto completion_id = gen_chatcmplid();

    int32_t sse_ping_interval = params.sse_ping_interval;
    int     n_heads           = 0;

    try {
        const json heads = json_value(body.at("hydra"), "heads", json::array());

        if (!heads.is_array() || heads.empty()) {
            throw std::invalid_argument("hydra: \"heads\" must be a non-empty array");
        }

        n_heads = (int) heads.size();

        if (meta->hydra_max_heads == 0) {
            throw std::invalid_argument("hydra: not available on this server (it needs --hydra-heads N, or -np 2 or more)");
        }
        if (n_heads > meta->hydra_max_heads) {
            throw std::invalid_argument(params.hydra_heads > 0
                ? string_format("hydra: %d heads and this server has %d head slots (--hydra-heads)", n_heads, meta->hydra_max_heads)
                : string_format("hydra: %d heads need %d slots and this server has %d (-np), so at most %d heads",
                        n_heads, n_heads + 1, params.n_parallel, meta->hydra_max_heads));
        }
        if (json_value(body, "n", 1) != 1 || json_value(body, "n_cmpl", 1) != 1) {
            throw std::invalid_argument("hydra: \"n\" cannot be used with \"hydra\", add heads instead");
        }

        json base = body;
        base.erase("hydra");

        if (!base.contains("messages") || !base.at("messages").is_array() || base.at("messages").empty()) {
            throw std::invalid_argument("hydra: \"messages\" (the root) must be a non-empty array");
        }

        // the same tokenization as a normal chat request, so a head sees what a separate request would
        const auto tokenize = [&](const json & data, const std::vector<raw_buffer> & files) -> server_tokens {
            const std::string prompt = data.at("prompt").get<std::string>();
            if (ctx_server.mctx != nullptr) {
                return process_mtmd_prompt(ctx_server.mctx, prompt, files, ctx_server.init_opt);
            }
            return std::move(tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt)[0]);
        };

        const auto make_task = [&](const json & data, server_tokens && tokens, const common_chat_session & session) {
            server_task task(SERVER_TASK_TYPE_COMPLETION);

            task.id     = rd.get_new_id();
            task.hydra  = true;
            task.tokens = std::move(tokens);
            task.params = server_schema::eval_llama_cmpl_schema(ctx_server.vocab, params, meta->logit_bias_eog, data);

            // a head finds the root in its slot through the prompt cache path
            task.params.cache_prompt = true;

            task.apply_chat_session(session);
            task.chat_session = std::make_shared<const common_chat_session>(session);

            task.params.res_type          = TASK_RESPONSE_TYPE_OAI_CHAT;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            return task;
        };

        // the root: the shared messages as closed turns, prefill only
        json root_body = base;
        root_body["add_generation_prompt"] = false;
        root_body.erase("continue_final_message");

        std::vector<raw_buffer> root_files;
        common_chat_session     root_session;
        json root_data = oaicompat_chat_params_parse(ctx_server.vocab, root_body, meta->chat_params, root_files, root_session, false);
        root_data["n_predict"] = 0;
        root_data.erase("max_tokens");
        root_data.erase("max_completion_tokens");

        const std::string root_prompt = root_data.at("prompt").get<std::string>();

        server_task root = make_task(root_data, tokenize(root_data, root_files), root_session);
        root.id_slot = json_value(body, "id_slot", -1);

        for (int i = 0; i < n_heads; i++) {
            const json & head = heads[i];

            if (!head.is_object() || !head.contains("messages") || !head.at("messages").is_array() || head.at("messages").empty()) {
                throw std::invalid_argument(string_format("hydra: head %d needs a non-empty \"messages\" array (its tail)", i));
            }

            // the shared fields are the defaults, a head can override any of them
            json head_body = base;
            for (const auto & item : head.items()) {
                if (item.key() != "messages") {
                    head_body[item.key()] = item.value();
                }
            }
            for (const auto & msg : head.at("messages")) {
                head_body["messages"].push_back(msg);
            }

            std::vector<raw_buffer> head_files;
            common_chat_session     head_session;
            json head_data = oaicompat_chat_params_parse(ctx_server.vocab, head_body, meta->chat_params, head_files, head_session);

            const std::string head_prompt = head_data.at("prompt").get<std::string>();

            // a head forks from the root, so the template must render the root as a prefix of root + tail
            if (head_prompt.size() <= root_prompt.size() || head_prompt.compare(0, root_prompt.size(), root_prompt) != 0) {
                throw std::invalid_argument(string_format(
                    "hydra: head %d: the chat template does not render the root messages as a prefix of root + tail, so the heads cannot share the root", i));
            }

            server_tokens tokens;

            if (root_files.empty()) {
                tokens = tokenize(head_data, head_files);

                if (tokens.size() <= root.tokens.size() || tokens.get_common_prefix(root.tokens) != root.tokens.size()) {
                    throw std::invalid_argument(string_format(
                        "hydra: head %d: the root tokens are not a prefix of the head tokens (the tokenizer merges text across the end of the root)", i));
                }
            } else {
                // media in the root: tokenize only the tail, so the images are not processed again for every head
                const std::string tail = head_prompt.substr(root_prompt.size());

                // the files of the head are the root's, then the tail's
                size_t n_tail_media = 0;
                for (size_t pos = tail.find(get_media_marker()); pos != std::string::npos; pos = tail.find(get_media_marker(), pos + 1)) {
                    n_tail_media++;
                }
                if (n_tail_media + root_files.size() != head_files.size()) {
                    throw std::invalid_argument(string_format("hydra: head %d: %zu media files for %zu media markers", i, head_files.size(), n_tail_media + root_files.size()));
                }

                // the head takes the root's cells from the root slot and never encodes the root's media itself, so
                // it keeps only placeholders: N heads with full copies held N x the root's preprocessed pages in RAM
                tokens = root.tokens.clone_placeholders();

                if (n_tail_media == 0) {
                    for (const llama_token tok : tokenize_mixed(ctx_server.vocab, json(tail), false, true)) {
                        tokens.push_back(tok);
                    }
                } else {
                    const std::vector<raw_buffer> tail_files(head_files.end() - n_tail_media, head_files.end());
                    const server_tokens tail_tokens = process_mtmd_prompt(ctx_server.mctx, tail, tail_files, ctx_server.init_opt, false, false);

                    for (size_t k = 0; k < tail_tokens.size(); ) {
                        if (tail_tokens[k] != LLAMA_TOKEN_NULL) {
                            tokens.push_back(tail_tokens[k]);
                            k++;
                        } else {
                            const auto & chunk = tail_tokens.find_chunk(k);
                            tokens.push_back(chunk.get());
                            k += mtmd_input_chunk_get_n_tokens(chunk.get());
                        }
                    }
                }
            }

            server_task task = make_task(head_data, std::move(tokens), head_session);
            task.id_parent    = root.id;
            task.hydra_n_root = root.n_tokens();

            root.child_tasks.push_back(std::move(task));
        }

        // a full KV cache fails every running slot, so give each head a token budget that fits. With a unified
        // cache the root, all tails and all replies share one pool: each head gets an equal share of what is left.
        // With --ctx-max the pool grows when it is full, up to that size
        {
            const int32_t n_ctx = params.n_ctx_max > 0 && params.kv_unified ? std::max(params.n_ctx_max, meta->slot_n_ctx) : meta->slot_n_ctx;

            int64_t n_left = n_ctx;
            if (params.kv_unified) {
                n_left -= root.n_tokens();
                for (const auto & head : root.child_tasks) {
                    n_left -= head.n_tokens() - root.n_tokens();
                }

                n_left /= n_heads;

                // a loop guard reflection appends its prompt and its text after the head and gives the cells
                // back when it ends (light park): each head keeps room for one
                const auto & lg = root.child_tasks[0].params.loop_guard;
                if (lg.mode == COMMON_LOOP_GUARD_REFLECT) {
                    n_left -= 512 + lg.reflect_n_predict;
                }
            }

            for (size_t i = 0; i < root.child_tasks.size(); i++) {
                auto & head = root.child_tasks[i];

                // the per-slot limit: a head is also a sequence of the slot's context size
                const int64_t n_budget = std::min<int64_t>(n_left, n_ctx - head.n_tokens()) - 1;

                if (n_budget < 1) {
                    throw std::invalid_argument(string_format(
                        "hydra: the context (%d tokens) is too small for a root of %d tokens and %d heads; start the server with a larger -c",
                        n_ctx, root.n_tokens(), n_heads));
                }

                if (head.params.n_predict < 0 || head.params.n_predict > n_budget) {
                    head.params.n_predict = (int32_t) n_budget;
                }
            }

            SRV_INF("hydra: context %d tokens, each head generates at most %d tokens\n", n_ctx, root.child_tasks[0].params.n_predict);
        }

        SRV_INF("hydra: root = %d tokens, %d heads, tails = %s\n", root.n_tokens(), n_heads, [&]() {
            std::string s;
            for (const auto & t : root.child_tasks) {
                s += (s.empty() ? "" : ", ") + std::to_string(t.n_tokens() - root.n_tokens());
            }
            return s;
        }().c_str());

        sse_ping_interval = root.params.sse_ping_interval;

        std::vector<server_task> tasks;
        tasks.push_back(std::move(root));
        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    return handle_results(std::move(res), req, json_value(body, "stream", false), TASK_RESPONSE_TYPE_OAI_CHAT, sse_ping_interval, n_heads);
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "hydra_max_heads",             meta.hydra_max_heads },
        { "hydra_media_tails",           meta.hydra_media_tails },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty() && params.slot_ram_limit_mib == 0) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path` and/or `--slot-ram-limit`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }
        if (action == "drop") {
            return handle_slots_drop(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        if (body.contains("hydra")) {
            return handle_hydra(req, body);
        }
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        static const std::map<std::string, server_control_action> actions = {
            { "reasoning_end", SERVER_CONTROL_ACTION_REASONING_END },
            { "pause",         SERVER_CONTROL_ACTION_PAUSE         },
            { "resume",        SERVER_CONTROL_ACTION_RESUME        },
            { "interject",     SERVER_CONTROL_ACTION_INTERJECT     },
        };
        const auto it = actions.find(action);
        if (it == actions.end()) {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const std::string text = json_value(body, "text", std::string());
        if (it->second == SERVER_CONTROL_ACTION_INTERJECT && text.empty()) {
            res->error(format_error_response("interject needs a \"text\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = it->second;
            task.params.control_text    = text;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    // GPU lease, see PLAN-gpu-lease.md section 2.2. The work is a task on the main loop
    auto run_gpu_lease = [this](const server_http_req & req, std::unique_ptr<server_res_generator> res, server_task::gpu_lease_req && op) {
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GPU_LEASE);
            task.id        = rd.get_new_id();
            task.gpu_lease = std::move(op);
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    // a lease is short: a crashed holder must not park the model for long
    auto gpu_lease_ttl = [](const json & body) {
        return std::clamp<int64_t>(json_value(body, "ttl_ms", (int64_t) 10000), 100, 600000);
    };

    this->get_gpu_lease = [this, run_gpu_lease](const server_http_req & req) {
        auto res = create_response();
        server_task::gpu_lease_req op;
        op.op = server_task::gpu_lease_req::STATUS;
        return run_gpu_lease(req, std::move(res), std::move(op));
    };

    this->post_gpu_lease = [this, run_gpu_lease, gpu_lease_ttl](const server_http_req & req) {
        auto res = create_response();
        const json body = req.body.empty() ? json::object() : json::parse(req.body);

        const int64_t bytes = json_value(body, "bytes", (int64_t) 0);
        if (bytes <= 0) {
            res->error(format_error_response("a lease needs \"bytes\" > 0", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        server_task::gpu_lease_req op;
        op.op     = server_task::gpu_lease_req::GRANT;
        op.bytes  = (size_t) bytes;
        op.ttl_ms = gpu_lease_ttl(body);
        op.holder = json_value(body, "holder", std::string("unnamed"));
        return run_gpu_lease(req, std::move(res), std::move(op));
    };

    this->post_gpu_lease_renew = [this, run_gpu_lease, gpu_lease_ttl](const server_http_req & req) {
        auto res = create_response();
        const json body = req.body.empty() ? json::object() : json::parse(req.body);

        server_task::gpu_lease_req op;
        op.op     = server_task::gpu_lease_req::RENEW;
        op.id     = req.get_param("id");
        op.ttl_ms = gpu_lease_ttl(body);
        return run_gpu_lease(req, std::move(res), std::move(op));
    };

    this->delete_gpu_lease = [this, run_gpu_lease](const server_http_req & req) {
        auto res = create_response();
        server_task::gpu_lease_req op;
        op.op = server_task::gpu_lease_req::RELEASE;
        op.id = req.get_param("id");
        return run_gpu_lease(req, std::move(res), std::move(op));
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* prefill_assistant */ true,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

// resolve the "store" field of a /slots action into task.slot_action, "disk" if it is absent.
// returns an error response when the requested store is not available, nullptr otherwise
std::unique_ptr<server_res_generator> server_routes::parse_slot_store(const json & request_data, const std::string & filename, struct server_task::slot_action & out) {
    const std::string store = json_value(request_data, "store", std::string("disk"));

    if (store != "disk" && store != "ram") {
        auto res = create_response();
        res->error(format_error_response("Invalid store, expected \"disk\" or \"ram\"", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    out.use_ram = store == "ram";

    if (out.use_ram) {
        if (params.slot_ram_limit_mib == 0) {
            auto res = create_response();
            res->error(format_error_response("The RAM slot store is disabled. Start the server with `--slot-ram-limit N`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
    } else {
        if (params.slot_save_path.empty()) {
            auto res = create_response();
            res->error(format_error_response("This server does not support saving slots to disk. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        out.filepath = params.slot_save_path + filename;
    }

    out.filename = filename;

    return nullptr;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
    task.slot_action.id_slot = id_slot;

    if (auto err = parse_slot_store(request_data, filename, task.slot_action)) {
        return err;
    }

    auto & rd = res->rd;
    {
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
    task.slot_action.id_slot = id_slot;

    if (auto err = parse_slot_store(request_data, filename, task.slot_action)) {
        return err;
    }

    auto & rd = res->rd;
    {
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_drop(const server_http_req & req, int id_slot) {
    auto res = create_response();
    if (params.slot_ram_limit_mib == 0) {
        res->error(format_error_response("The RAM slot store is disabled. Start the server with `--slot-ram-limit N`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_DROP);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.use_ram  = true;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
