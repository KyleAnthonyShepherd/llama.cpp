// fork: loop guard: chat template probe
// Included by server-context.cpp inside struct server_context_impl, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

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
