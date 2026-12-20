// fork: per-slot loop guard state
// Included by server-context.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of server-context.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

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
