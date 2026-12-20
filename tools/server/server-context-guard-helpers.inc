// fork: repetition check, token stats and loop guard helpers
// Included by server-context.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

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
