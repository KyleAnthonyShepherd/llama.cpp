// fork: fill the list behind GET /activity from the slots and the GPU lease
// Included by server-context.cpp inside struct server_context_impl: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

    static server_activity_state activity_state(const server_slot & slot) {
        if (slot.is_paused()) {
            return SERVER_ACTIVITY_PAUSED;
        }
        if (slot.audio_wait || (slot.rt && slot.rt->is_idle())) {
            return SERVER_ACTIVITY_LISTENING;
        }
        switch (slot.state) {
            case SLOT_STATE_STARTED:
            case SLOT_STATE_PROCESSING_PROMPT:
            case SLOT_STATE_DONE_PROMPT:
                return SERVER_ACTIVITY_READING;
            case SLOT_STATE_GENERATING:
                return SERVER_ACTIVITY_WRITING;
            default:
                return SERVER_ACTIVITY_WAITING;
        }
    }

    // once per pass of the main loop. A request can have many slots (hydra heads, n > 1), they add up
    void activity_publish() {
        if (gpu_lease.active()) {
            activity.set_lease({ gpu_lease.holder.empty() ? "unknown" : gpu_lease.holder, gpu_lease.t_grant_us, gpu_lease.t_expire_us });
        } else {
            activity.set_lease({});
        }

        // the slot that says most about the request gives its state
        const auto rank = [](server_activity_state state) {
            switch (state) {
                case SERVER_ACTIVITY_WRITING:   return 4;
                case SERVER_ACTIVITY_READING:   return 3;
                case SERVER_ACTIVITY_LISTENING: return 2;
                case SERVER_ACTIVITY_PAUSED:    return 1;
                default:                        return 0;
            }
        };

        for (size_t i = 0; i < slots.size(); i++) {
            const auto entry_of = [&](size_t j) {
                return slots[j].is_processing() && slots[j].task ? slots[j].task->activity.get() : nullptr;
            };

            server_activity_entry * entry = entry_of(i);
            bool is_first = entry != nullptr;
            for (size_t j = 0; j < i && is_first; j++) {
                is_first = entry_of(j) != entry;
            }
            if (!is_first) {
                continue;
            }

            server_activity_state state = SERVER_ACTIVITY_WAITING;
            int32_t n_prompt = 0;
            int32_t n_done   = 0;
            int32_t n_gen    = 0;
            int32_t n_max    = 0;
            for (size_t j = i; j < slots.size(); j++) {
                if (entry_of(j) != entry) {
                    continue;
                }
                const server_slot & slot = slots[j];

                const auto slot_state = activity_state(slot);
                if (rank(slot_state) > rank(state)) {
                    state = slot_state;
                }

                const int32_t n_slot_prompt = slot.n_prompt_tokens();
                n_prompt += n_slot_prompt;
                if (slot.state == SLOT_STATE_GENERATING) {
                    n_done += n_slot_prompt;
                } else if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                    n_done += std::min(slot.prompt.n_tokens(), n_slot_prompt);
                }

                n_gen += (int32_t) slot.stats.n_gen;
                n_max  = n_max < 0 || slot.n_predict_max < 0 ? -1 : n_max + slot.n_predict_max;
            }

            entry->n_prompt      = n_prompt;
            entry->n_prompt_done = n_done;
            entry->n_gen         = n_gen;
            entry->n_gen_max     = n_max;
            entry->state         = state;
        }
    }

    // a slot lets go of its task, it is idle already
    void activity_task_done(const server_slot & slot) {
        if (!slot.task || !slot.task->activity) {
            return;
        }
        const auto & entry = slot.task->activity;
        const bool has_other_slot = std::any_of(slots.begin(), slots.end(), [&](const server_slot & other) {
            return other.is_processing() && other.task && other.task->activity == entry;
        });
        if (!has_other_slot) {
            entry->state = SERVER_ACTIVITY_WAITING; // for the next task of the request, if any
        }
        entry->n_tasks--;
    }
