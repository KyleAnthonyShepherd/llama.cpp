// fork: CUDA graph instantiation when the device is out of memory, included in place by ggml-cuda.cu
//
// An executable graph takes a few MiB of VRAM (about 26 MiB over a whole Qwen4 + MTP run), and a full card on Linux
// refuses it. The graph is then turned off and its nodes run directly. The failure is flagged for llama, which frees
// VRAM between steps (one slot of the expert hot store) and calls ggml_backend_cuda_graph_oom_relieved(): the graphs
// turned off before that are tried again. From the first such failure on, the VRAM that new executables take is
// counted (ggml_backend_cuda_graph_oom_bytes(), _built()), so llama can keep room for them and no more.
//
// Test switches, for Windows where VRAM pages instead of failing: GGML_CUDA_GRAPH_FAKE_OOM=N fails every
// instantiation after the first N, GGML_CUDA_GRAPH_FAKE_OOM_ONE=N fails only the next one after the first N.

#ifdef USE_CUDA_GRAPH
static std::atomic<bool>     g_cuda_graph_oom_pending{false}; // a graph was turned off since llama last asked
static std::atomic<uint32_t> g_cuda_graph_oom_gen{0};         // bumped when llama has freed VRAM
static std::atomic<bool>     g_cuda_graph_oom_seen{false};    // count the VRAM of new executables from now on
static std::atomic<size_t>   g_cuda_graph_oom_bytes{0};       // VRAM the executables took since the first failure
static std::atomic<int64_t>  g_cuda_graph_oom_built{0};       // executables made since the first failure

// true once per out-of-memory event: the caller frees VRAM and then calls ggml_backend_cuda_graph_oom_relieved()
static bool ggml_backend_cuda_graph_oom_take() {
    return g_cuda_graph_oom_pending.exchange(false);
}

static void ggml_backend_cuda_graph_oom_relieved() {
    g_cuda_graph_oom_gen++;
}

static size_t ggml_backend_cuda_graph_oom_bytes() {
    return g_cuda_graph_oom_bytes.load();
}

static int64_t ggml_backend_cuda_graph_oom_built() {
    return g_cuda_graph_oom_built.load();
}

static void ggml_cuda_graph_oom_disable(ggml_cuda_graph * graph) {
    graph->disable_due_to_oom = true;
    graph->oom_gen            = g_cuda_graph_oom_gen.load();
    g_cuda_graph_oom_pending  = true;
    g_cuda_graph_oom_seen     = true;
}

// turn a graph back on after VRAM was freed for it
static void ggml_cuda_graph_oom_retry(ggml_cuda_graph * graph) {
    if (graph->disable_due_to_oom && graph->oom_gen != g_cuda_graph_oom_gen.load()) {
        graph->disable_due_to_oom = false;
        graph->warmup_complete    = false;
    }
}

static bool ggml_cuda_graph_fake_oom() {
    static const char * env_all = getenv("GGML_CUDA_GRAPH_FAKE_OOM");
    static const char * env_one = getenv("GGML_CUDA_GRAPH_FAKE_OOM_ONE");
    static std::atomic<int> left_all{env_all ? atoi(env_all) : 0};
    static std::atomic<int> left_one{env_one ? atoi(env_one) : -1};
    if (env_all != nullptr && left_all.fetch_sub(1) <= 0) {
        return true;
    }
    return env_one != nullptr && left_one.fetch_sub(1) == 0;
}

// false if the device has no memory for the executable, the caller runs the nodes directly then
static bool ggml_cuda_graph_instantiate(cudaGraphExec_t * exec, cudaGraph_t cuda_graph) {
    // the free VRAM moves in 2 MiB steps, so small executables add up to whole steps now and then
    const bool count = g_cuda_graph_oom_seen.load();
    size_t free_before = 0, free_after = 0, total = 0;
    if (count && cudaMemGetInfo(&free_before, &total) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    const cudaError_t err = ggml_cuda_graph_fake_oom() ? cudaErrorMemoryAllocation : cudaGraphInstantiate(exec, cuda_graph, nullptr, nullptr, 0);
    if (count && err == cudaSuccess) {
        g_cuda_graph_oom_built++;
        if (cudaMemGetInfo(&free_after, &total) != cudaSuccess) {
            (void) cudaGetLastError();
        } else if (free_before > free_after) {
            g_cuda_graph_oom_bytes += free_before - free_after;
        }
    }
    if (err == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        *exec = nullptr;
        // once per round of freed VRAM, a graph that stays off is not reported again
        static std::atomic<uint32_t> warned_gen{UINT32_MAX};
        const uint32_t gen = g_cuda_graph_oom_gen.load();
        if (warned_gen.exchange(gen) != gen) {
            GGML_LOG_WARN("%s: out of device memory for a CUDA graph, running its nodes without it until VRAM is freed\n", __func__);
        }
        return false;
    }
    CUDA_CHECK(err);
    return true;
}
#endif // USE_CUDA_GRAPH
