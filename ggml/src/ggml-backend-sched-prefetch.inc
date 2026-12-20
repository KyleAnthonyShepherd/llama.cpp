// fork: scheduler: host expert prefetch (-epf) and split overlap helpers
// Included by ggml-backend.cpp at file scope, at the place this code used to be: not a standalone file.
// Kept out of ggml-backend.cpp so that upstream merges do not conflict with it (see FORK-SYNC.md).

// the host weight that the first node of a split, a MUL_MAT_ID, reads - if the whole tensor is worth uploading:
// with at least 2 routed picks per expert nearly every expert is used, so a whole copy costs about the same as a
// copy of the used experts, and it needs no read back of the ids, so it can start before the router has run
static struct ggml_tensor * ggml_backend_sched_pf_input(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split) {
    if (split->backend_id != sched->pf_backend_id || split->graph.n_nodes == 0) {
        return NULL;
    }

    const struct ggml_tensor * node = split->graph.nodes[0];
    const bool moe = node->op == GGML_OP_MUL_MAT_ID && ggml_nelements(node->src[2]) >= 2*node->src[0]->ne[2];
    if (!moe && node->op != GGML_OP_MUL_MAT) {
        return NULL;
    }

    for (int i = 0; i < split->n_inputs; i++) {
        struct ggml_tensor * input = split->inputs[i].tensor;
        if (!moe && !(input->flags & GGML_TENSOR_FLAG_STREAM)) {
            continue;
        }
        if (input->buffer && ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_is_host(input->buffer) && node->src[0] == ggml_backend_sched_split_input_copy(sched, split, i)) {
            return input;
        }
    }

    return NULL;
}

// slot size the current splits need, 0 if none of them is a prefetch candidate.
// The slots are sized for the common weights: a rare larger one (at most 1 in 8, e.g. the Q8_0 expert layers of a
// mostly 4-bit model) takes neighbouring slots and gives up its overlap with the split before it.
static size_t ggml_backend_sched_pf_need(ggml_backend_sched_t sched) {
    if (sched->pf_n_slots == 0) {
        return 0;
    }

    ggml_backend_buffer_type_t buft = sched->bufts[sched->pf_backend_id];
    const size_t align = ggml_backend_buft_get_alignment(buft);

    std::vector<size_t> sizes;
    size_t size_max = 0;
    for (int i = 0; i < sched->n_splits; i++) {
        const struct ggml_tensor * input = ggml_backend_sched_pf_input(sched, &sched->splits[i]);
        if (input) {
            sizes.push_back(GGML_PAD(ggml_backend_buft_get_alloc_size(buft, input), align));
            size_max = std::max(size_max, sizes.back());
        }
    }
    if (sizes.empty()) {
        return 0;
    }

    const size_t size_min = GGML_PAD((size_max + sched->pf_n_slots - 1)/sched->pf_n_slots, align);

    size_t best = size_max;
    for (const size_t s : sizes) {
        if (s >= best || s < size_min) {
            continue;
        }
        size_t n_wide = 0;
        for (const size_t t : sizes) {
            n_wide += t > s;
        }
        if (8*n_wide <= sizes.size()) {
            best = s;
        }
    }

    return best;
}

static void ggml_backend_sched_pf_free_slots(ggml_backend_sched_t sched) {
    if (sched->pf_buf) {
        ggml_backend_synchronize(sched->pf_backend);
        ggml_backend_synchronize(sched->backends[sched->pf_backend_id]);
        ggml_backend_buffer_free(sched->pf_buf);
    }
    ggml_free(sched->pf_ctx);

    sched->pf_buf       = NULL;
    sched->pf_ctx       = NULL;
    sched->pf_all       = NULL;
    sched->pf_ahead     = NULL;
    sched->pf_slot_size = 0;
    for (int s = 0; s < GGML_SCHED_MAX_PREFETCH; s++) {
        sched->pf_slot[s]         = NULL;
        sched->pf_done_pending[s] = false;
    }
}

static bool ggml_backend_sched_pf_alloc_slots(ggml_backend_sched_t sched, size_t slot_size) {
    if (slot_size <= sched->pf_slot_size) {
        return true;
    }

    ggml_backend_sched_pf_free_slots(sched);

    ggml_backend_buffer_type_t buft = sched->bufts[sched->pf_backend_id];

    sched->pf_buf = ggml_backend_buft_alloc_buffer(buft, slot_size*sched->pf_n_slots);
    if (!sched->pf_buf) {
        GGML_LOG_ERROR("%s: failed to allocate %d prefetch slots of %.2f MiB\n", __func__, sched->pf_n_slots, slot_size/1024.0/1024.0);
        return false;
    }

    // MMQ reads a little past the end of a tensor, these bytes must not be NaN
    ggml_backend_buffer_clear(sched->pf_buf, 0);

    struct ggml_init_params params = {
        /* .mem_size   = */ (GGML_SCHED_MAX_PREFETCH + 1)*ggml_tensor_overhead(),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    sched->pf_ctx = ggml_init(params);

    char * base = (char *) ggml_backend_buffer_get_base(sched->pf_buf);

    sched->pf_all = ggml_new_tensor_1d(sched->pf_ctx, GGML_TYPE_I8, (int64_t) (slot_size*sched->pf_n_slots));
    ggml_format_name(sched->pf_all, "prefetch_slots");
    GGML_ASSERT(ggml_backend_tensor_alloc(sched->pf_buf, sched->pf_all, base) == GGML_STATUS_SUCCESS);

    GGML_LOG_INFO("%s: %d prefetch slots of %.2f MiB\n", __func__, sched->pf_n_slots, slot_size/1024.0/1024.0);
    for (int s = 0; s < sched->pf_n_slots; s++) {
        sched->pf_slot[s] = ggml_new_tensor_1d(sched->pf_ctx, GGML_TYPE_I8, (int64_t) slot_size);
        ggml_format_name(sched->pf_slot[s], "prefetch_slot_%d", s);
        GGML_ASSERT(ggml_backend_tensor_alloc(sched->pf_buf, sched->pf_slot[s], base + s*slot_size) == GGML_STATUS_SUCCESS);
    }

    sched->pf_slot_size = slot_size;

    return true;
}

static void ggml_backend_sched_pf_disable(ggml_backend_sched_t sched) {
    ggml_backend_sched_pf_free_slots(sched);

    for (int s = 0; s < GGML_SCHED_MAX_PREFETCH; s++) {
        ggml_backend_event_free(sched->pf_ready[s]);
        ggml_backend_event_free(sched->pf_done[s]);
        sched->pf_ready[s] = NULL;
        sched->pf_done[s]  = NULL;
    }

    sched->pf_backend    = NULL;
    sched->pf_backend_id = -1;
    sched->pf_n_slots    = 0;
}

// PROBE (temporary): GGML_SCHED_COUNT=1 counts the syncs, copies and launches of compute_splits per call site and graph kind
struct sched_count_kind {
    int64_t n = 0;
    std::map<std::pair<std::string, int>, int64_t> hits;
    std::map<std::string, std::pair<int64_t, int64_t>> us; // label -> (calls, total us)
};
static thread_local sched_count_kind * sched_count_cur = NULL;
// host time of a block, per graph kind (GGML_SCHED_COUNT)
struct sched_count_timer {
    const char * label;
    int64_t t0;
    explicit sched_count_timer(const char * l) : label(l), t0(sched_count_cur ? ggml_time_us() : 0) {}
    ~sched_count_timer() {
        if (sched_count_cur) {
            auto & e = sched_count_cur->us[label];
            e.first++;
            e.second += ggml_time_us() - t0;
        }
    }
};
#define SCHED_COUNT(what) do { if (sched_count_cur) { sched_count_cur->hits[{what, __LINE__}]++; } } while (0)
#define SCHED_COUNT_B(what, b) do { if (sched_count_cur) { sched_count_cur->hits[{std::string(what) + " " + ggml_backend_name(b), __LINE__}]++; } } while (0)
static void sched_count_copy(const char * what, int line, const struct ggml_tensor * src, const struct ggml_tensor * dst) {
    std::string name;
    for (const char * c = src->name; *c; c++) {
        if (*c < '0' || *c > '9') {
            name += *c;
        }
    }
    sched_count_cur->hits[{std::string(what) + " " + ggml_backend_buffer_name(src->buffer) + " -> " + ggml_backend_buffer_name(dst->buffer) + " " +
        std::to_string(ggml_nbytes(src)) + "B " + name, line}]++;
}
#define SCHED_COUNT_C(what, src, dst) do { if (sched_count_cur) { sched_count_copy(what, __LINE__, src, dst); } } while (0)

// input copies of one split: user inputs queued async and waited for once, and the weight uploaded ahead (prefetch)
struct ggml_backend_sched_copy_state {
    bool user_inputs_waited  = false;
    bool user_inputs_pending = false;

    struct ggml_tensor * pf_input    = NULL;
    int                  pf_s        = -1;
    struct ggml_tensor * pf_cpy      = NULL;
    void *               pf_cpy_data = NULL;

    // downloads queued on these backends, see ggml_backend_sched_copy_wait
    bool down_pending[GGML_SCHED_MAX_BACKENDS] = {};
};

// PROBE (temporary): GGML_SCHED_SYNC_COPY=1 copies split inputs between a device and host memory with full syncs, as before
// PROBE (temporary): GGML_SCHED_AB_FILE=<path> turns both on while the file exists (checked every 32 graphs), for A/B in one process
static bool g_sched_ab_old = false;
static void ggml_backend_sched_ab_poll(void) {
    static const char * path = getenv("GGML_SCHED_AB_FILE");
    static int64_t n = 0;
    if (path && n++ % 32 == 0) {
        FILE * f = fopen(path, "rb");
        if (f) {
            fclose(f);
        }
        g_sched_ab_old = f != NULL;
    }
}

static bool ggml_backend_sched_sync_copy(void) {
    static const bool on = getenv("GGML_SCHED_SYNC_COPY") != NULL;
    return on || g_sched_ab_old;
}

// tensor data in the default buffer type of the backend, which its async get/set accept
static bool ggml_backend_sched_in_default_buft(ggml_backend_t backend, const struct ggml_tensor * t) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf != NULL && ggml_backend_buffer_get_type(buf) == ggml_backend_get_default_buffer_type(backend);
}

// wait for the uploads from host data that are still in flight, except those on backend `keep` (-1: all)
static void ggml_backend_sched_flush_uploads(ggml_backend_sched_t sched, int keep) {
    sched_count_timer tm("flush uploads");
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->up_pending[b] && b != keep) {
            SCHED_COUNT("event_sync up");
            ggml_backend_event_synchronize(sched->up_events[b]);
            sched->up_pending[b] = false;
        }
    }
}

static void ggml_backend_sched_copy_record(ggml_backend_sched_t sched, ggml_backend_sched_copy_state & st) {
    for (int b = 0; b < sched->n_backends; b++) {
        if (st.down_pending[b]) {
            SCHED_COUNT("event_record down");
            ggml_backend_event_record(sched->down_events[b], sched->backends[b]);
        }
    }
}

static void ggml_backend_sched_copy_wait(ggml_backend_sched_t sched, ggml_backend_sched_copy_state & st) {
    sched_count_timer tm("wait downloads");
    for (int b = 0; b < sched->n_backends; b++) {
        if (st.down_pending[b]) {
            SCHED_COUNT("event_sync down");
            ggml_backend_event_synchronize(sched->down_events[b]);
            st.down_pending[b] = false;
            // the uploads queued before on this stream are done too
            sched->up_pending[b] = false;
        }
    }
}
