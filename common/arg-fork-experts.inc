// fork: options: expert hot store, fetch lane and prefetch
// Included by arg.cpp inside a function body, at the place this code used to be: not a standalone file.
// Kept out of arg.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

    add_opt(common_arg(
        {"--expert-heat-decay"}, "F",
        "expert heatmap decay rate per update (default: 0.999)",
        [](common_params & params, const std::string & value) {
            params.expert_heat_decay = std::stof(value);
        }
    ).set_env("LLAMA_ARG_EXPERT_HEAT_DECAY"));
    add_opt(common_arg(
        {"--expert-heat-log-period"}, "N",
        "expert heatmap log interval in updates (default: 0, 0 = off)",
        [](common_params & params, int value) {
            params.expert_heat_log_period = value;
        }
    ).set_env("LLAMA_ARG_EXPERT_HEAT_LOG_PERIOD"));
    add_opt(common_arg(
        {"--expert-hyst"}, "F",
        "expert hot store hysteresis ratio (default: 1.3, 0 = off)",
        [](common_params & params, const std::string & value) {
            params.expert_hyst = std::stof(value);
        }
    ).set_env("LLAMA_ARG_EXPERT_HYST"));
    add_opt(common_arg(
        {"--expert-dwell"}, "N",
        "expert hot store minimum dwell updates before swap (default: 0 = off)",
        [](common_params & params, int value) {
            params.expert_dwell = value;
        }
    ).set_env("LLAMA_ARG_EXPERT_DWELL"));
    add_opt(common_arg(
        {"--expert-pool"}, "{auto,layer,shared}",
        "expert hot store slot layout: 'layer' gives every layer the same slots, 'shared' pools the slots of the layers "
        "that share expert tensor types and shapes and gives them to the hottest (layer, expert) pairs; the VRAM of "
        "each pool follows the visits per token of its layers. 'auto' is shared for models that run layers more than once (default: auto)",
        [](common_params & params, const std::string & value) {
            if (value == "auto") {
                params.expert_pool = -1;
            } else if (value == "layer") {
                params.expert_pool = 0;
            } else if (value == "shared") {
                params.expert_pool = 1;
            } else {
                throw std::invalid_argument("invalid value");
            }
        }
    ).set_env("LLAMA_ARG_EXPERT_POOL"));
    add_opt(common_arg(
        {"--expert-sync"}, "N",
        "expert hot store re-sync period in tokens (default: 0 = auto, 8 for models that run layers more than once, else 50)",
        [](common_params & params, int value) {
            params.expert_sync = value;
        }
    ).set_env("LLAMA_ARG_EXPERT_SYNC"));
    add_opt(common_arg(
        {"--expert-fetch"}, "off|auto|N",
        "expert fetch lane of the hot store, for batches of 16 tokens or more: while the CPU computes the cold experts, "
        "the ones that cost it more than the PCIe link are uploaded into hot slots and computed on the GPU. "
        "auto = up to one layer's slots per visit, lane up to the batch size where the full expert upload wins (from measured rates); "
        "N = at most N uploads per visit (default: off)",
        [](common_params & params, const std::string & value) {
            if (value == "off") {
                params.expert_fetch = 0;
            } else if (value == "auto") {
                params.expert_fetch = -1;
            } else {
                const int n = std::stoi(value);
                if (n < 0) {
                    throw std::invalid_argument("invalid value");
                }
                params.expert_fetch = n;
            }
        }
    ).set_env("LLAMA_ARG_EXPERT_FETCH"));
    add_opt(common_arg(
        {"-ehs", "--expert-hot-s"}, "N",
        "-1 = autofit slots from free VRAM, 0 = disabled, N = manual top-N slots. "
        "also raises the op-offload threshold to 128, see --op-offload-min-batch",
        [](common_params & params, int value) {
            params.expert_hot_s = value;
        }
    ).set_env("LLAMA_ARG_EXPERT_HOT_S"));
    add_opt(common_arg(
        {"--ecf", "--expert-cache-force"},
        {},
        "enable the expert cache (hot store) on non-CUDA backends (testing/emergency only)",
        [](common_params & params, bool value) {
            params.expert_cache_force = value;
        }
    ));
    add_opt(common_arg(
        {"--expert-tier-max-tokens"}, "N",
        "largest batch the expert hot store serves; above it the stock matmul runs instead "
        "(0 = built-in default of 32). a speculative verify batch is 1 + the draft width",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.expert_tier_max_tokens = value;
        }
    ).set_env("LLAMA_ARG_EXPERT_TIER_MAX_TOKENS"));
    add_opt(common_arg(
        {"--expert-heat-defer"},
        {"--no-expert-heat-defer"},
        string_format("count only the accepted prefix of a speculative draft in the expert heatmap "
                      "(default: %s)", params.expert_heat_defer ? "true" : "false"),
        [](common_params & params, bool value) {
            params.expert_heat_defer = value;
        }
    ).set_env("LLAMA_ARG_EXPERT_HEAT_DEFER"));
