// fork: options: context growth, limits and the loop guard
// Included by arg.cpp inside a function body, at the place this code used to be: not a standalone file.
// Kept out of arg.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

    add_opt(common_arg(
        {"--ctx-max"}, "N",
        string_format(
            "upper bound the KV cache may grow to automatically as needed during generation "
            "(default: %d, 0 = disabled). When set without an explicit -c/--ctx-size, the "
            "initial context defaults to a small size and grows from there; requests/prompts "
            "larger than --ctx-max are still rejected as too long, same as today",
            params.n_ctx_max),
        [](common_params & params, int value) {
            params.n_ctx_max = value;
        }
    ).set_env("LLAMA_ARG_CTX_MAX"));
    add_opt(common_arg(
        {"--ctx-grow-factor"}, "N",
        string_format("growth multiplier used when --ctx-max automatically grows the KV cache (default: %.1f)", (double) params.ctx_grow_factor),
        [](common_params & params, const std::string & value) {
            params.ctx_grow_factor = std::stof(value);
        }
    ).set_env("LLAMA_ARG_CTX_GROW_FACTOR"));
    add_opt(common_arg(
        {"--ctx-grow-headroom"}, "N",
        string_format(
            "spare cells the server keeps ahead of generation when `--ctx-max` sizes the KV cache "
            "(default: %d, 0 = step by --ctx-grow-factor instead). n_predict is a ceiling a client picks, "
            "not an estimate, so it caps this headroom but never sets it - a request asking for 16k tokens "
            "no longer reserves 16k cells it will not use",
            params.n_ctx_grow_headroom),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("ctx-grow-headroom must be non-negative");
            }
            params.n_ctx_grow_headroom = value;
        }
    ).set_env("LLAMA_ARG_CTX_GROW_HEADROOM"));
    add_opt(common_arg(
        {"--ctx-limit"}, "N",
        string_format(
            "stop generation cleanly once the context holds N tokens, wherever that lands - "
            "during prompt processing, reasoning, or output (default: %d, 0 = disabled). "
            "Prompt tokens past N are not processed. Lets an agent loop keep room to write a "
            "handoff before it runs out of context; requests may override it with n_ctx_limit",
            params.n_ctx_limit),
        [](common_params & params, int value) {
            params.n_ctx_limit = value;
        }
    ).set_env("LLAMA_ARG_CTX_LIMIT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--repetition-stop"}, "N",
        string_format(
            "stop generation once the last N generated tokens are one sequence repeated 3 or more times "
            "(default: %d, 0 = disabled); requests may override it with repetition_stop",
            params.repetition_stop),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::runtime_error(string_format("error: invalid repetition-stop = %d\n", value));
            }
            params.repetition_stop = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--loop-guard"}, "MODE",
        string_format(
            "watch thinking and normal output for text that repeats itself (default: %s)\n"
            "- off\n"
            "- log: report a trip in the server log\n"
            "- note: close the reply, add a system note, open a new reply\n"
            "- reflect: as note, but a reflection on the parked context writes the note\n"
            "note and reflect need a chat template that renders a system message after an assistant message, "
            "see models/templates/*-loop-guard.jinja and PLAN-loop-guard.md; requests may override the mode with loop_guard",
            common_loop_guard_mode_name(params.loop_guard.mode)),
        [](common_params & params, const std::string & value) {
            params.loop_guard.mode = common_loop_guard_mode_from_name(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--loop-guard-trace"}, "DIR",
        "write one TSV file per completion with the per-token loop guard signals (logprob, entropy, repeat rate, line repeats)",
        [](common_params & params, const std::string & value) {
            params.loop_guard.trace_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
