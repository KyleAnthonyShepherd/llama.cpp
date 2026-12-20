// fork: adaptive draft width and depth (--spec-adaptive-width)
// Included by server-context.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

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
