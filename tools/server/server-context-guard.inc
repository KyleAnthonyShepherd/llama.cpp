// fork: loop guard (--loop-guard)
// Included by server-context.cpp inside struct server_context_impl, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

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
