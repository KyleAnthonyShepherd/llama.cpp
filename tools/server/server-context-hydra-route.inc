// fork: hydra request handler
// Included by server-context.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

// hydra: one root (the shared messages) and N heads (root + the head's own messages), see PLAN-hydra.md.
// The root is prefilled once into one slot, each head forks from it in its own slot and prefills only its tail,
// then all heads decode in the same batch. Choice i of the reply is head i
std::unique_ptr<server_res_generator> server_routes::handle_hydra(const server_http_req & req, const json & body) {
    auto res = create_response();
    auto & rd = res->rd;

    res->set_req(&req);
    res->track_activity(ctx_server.activity, req, "hydra");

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
