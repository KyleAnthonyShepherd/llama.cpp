// fork: per-device free VRAM and the device graph launcher
// Included by ggml-cuda.cu at file scope, at the place this code used to be: not a standalone file.
// Kept out of ggml-cuda.cu so that upstream merges do not conflict with it (see FORK-SYNC.md).

// free VRAM of a device as the card reports it - see ggml_cuda_nvml_free_vram()
static size_t ggml_backend_cuda_device_free_vram(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_free_vram(ctx->device);
}

// Find out how much of the free VRAM the driver refuses: a refusal of a large buffer only says that it is at least so much.
// Ask for all of the rest in steps of 32 MiB until it is granted. Only WDDM keeps some back
static void ggml_backend_cuda_device_probe_vram(ggml_backend_dev_t dev) {
#ifdef _WIN32
    const auto * ctx = (const ggml_backend_cuda_device_context *) dev->context;
    ggml_cuda_set_device(ctx->device);

    const size_t step  = 32ull*1024*1024;
    auto       & kept  = ggml_cuda_refused_free[ctx->device];
    const size_t first = kept.load();
    for (int i = 0; i < 32; ++i) {
        const size_t size = ggml_cuda_free_vram(ctx->device);
        if (size <= step) {
            break;
        }
        void * ptr = nullptr;
        if (cudaMalloc(&ptr, size - step/2) == cudaSuccess) {
            cudaFree(ptr);
            break;
        }
        (void) cudaGetLastError();
        kept += step;
    }
    GGML_LOG_INFO("%s: device %d: the driver keeps %.0f MiB of the free VRAM back (%.0f MiB before the test)\n", __func__,
            ctx->device, kept.load()/1024.0/1024.0, first/1024.0/1024.0);
#else
    GGML_UNUSED(dev);
#endif
}

// scratch pools of a backend, see ggml_cuda_pool. For a caller that shares the device with
// something else and must know, or bound, what a graph compute takes outside its buffers

static void ggml_backend_cuda_pool_stats(ggml_backend_t backend, size_t * mapped, size_t * used, size_t * peak) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    *mapped = *used = *peak = 0;
    for (auto & pools : cuda_ctx->pools) {
        for (auto & pool : pools) {
            if (pool) {
                size_t m = 0, u = 0, p = 0;
                pool->stats(&m, &u, &p);
                *mapped += m;
                *used   += u;
                *peak   += p;
            }
        }
    }
}

static bool ggml_backend_cuda_pool_reserve(ggml_backend_t backend, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    // size 0, at load: make the cuBLAS handle and its workspace now, a failure inside a step aborts
    if (size == 0) {
        cuda_ctx->cublas_handle();
    }

    return cuda_ctx->pool().reserve(size);
}

static void ggml_backend_cuda_pool_trim(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    // nothing may still read the scratch
    ggml_backend_cuda_synchronize(backend);

    size_t mapped_before = 0, used = 0, peak = 0;
    ggml_backend_cuda_pool_stats(backend, &mapped_before, &used, &peak);

    for (auto & pools : cuda_ctx->pools) {
        for (auto & pool : pools) {
            if (pool) {
                pool->trim();
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    // a captured graph replays the scratch addresses it was given at capture time, and those are no longer mapped
    size_t mapped_after = 0;
    ggml_backend_cuda_pool_stats(backend, &mapped_after, &used, &peak);
    if (mapped_after < mapped_before) {
        cuda_ctx->cuda_graphs.clear();
    }
#else
    GGML_UNUSED(mapped_before);
#endif // USE_CUDA_GRAPH
}

// Lend the device memory of a buffer (see ggml-cuda-evict.inc): its contents wait in host memory. Nothing may compute with
// the buffer until ggml_backend_cuda_buffer_restore(). Returns the bytes freed, 0 when the buffer cannot be lent
static size_t ggml_backend_cuda_buffer_evict(ggml_backend_t backend, ggml_backend_buffer_t buffer) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
#ifdef USE_CUDA_GRAPH
    // the addresses stay good, but a captured graph is not promised to survive an unmap. The next launch captures again
    ggml_backend_cuda_synchronize(backend);
    ((ggml_backend_cuda_context *) backend->context)->cuda_graphs.clear();
#endif
    if (!ggml_backend_buffer_is_cuda(buffer)) {
        return 0;
    }
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (ctx->evict_mapped == 0 || ctx->evict_host != nullptr) {
        return 0;
    }
    ggml_cuda_set_device(ctx->device);
    ggml_backend_cuda_synchronize(backend);
    CUDA_CHECK(cudaDeviceSynchronize());

    void * host = malloc(ctx->evict_mapped);
    if (host == nullptr) {
        return 0;
    }
    if (cudaMemcpy(host, ctx->dev_ptr, ggml_backend_buffer_get_size(buffer), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        free(host);
        return 0;
    }
    CU_CHECK(cuMemUnmap((CUdeviceptr) ctx->dev_ptr, ctx->evict_mapped));
    ctx->evict_host = host;
    return ctx->evict_mapped;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(buffer);
    return 0;
#endif
}

// false: the device has no room yet, try again. True for a buffer that is not lent
static bool ggml_backend_cuda_buffer_restore(ggml_backend_t backend, ggml_backend_buffer_t buffer) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    if (!ggml_backend_buffer_is_cuda(buffer)) {
        return true;
    }
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (ctx->evict_host == nullptr) {
        return true;
    }
    ggml_cuda_set_device(ctx->device);
    if (!ggml_cuda_evict_map(ctx->device, ctx->dev_ptr, ctx->evict_mapped)) {
        return false;
    }
    CUDA_CHECK(cudaMemcpy(ctx->dev_ptr, ctx->evict_host, ggml_backend_buffer_get_size(buffer), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    free(ctx->evict_host);
    ctx->evict_host = nullptr;
#else
    GGML_UNUSED(buffer);
#endif
    GGML_UNUSED(backend);
    return true;
}

// true if the device runs this FLASH_ATTN_EXT op on the MMA kernel. Only the shapes and types are read,
// so a caller can describe an op it is going to build
static bool ggml_backend_cuda_fattn_uses_mma(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return op->op == GGML_OP_FLASH_ATTN_EXT && ggml_cuda_flash_attn_ext_uses_mma(ctx->device, op);
}

// largest MUL_MAT_ID batch (tokens) that the device runs on MMVQ for this weight type. MMVQ has no id compaction,
// so ids repeated inside one token's list are fine there
// the largest MUL_MAT_ID batch, up to n_tokens, that runs without the per-expert fallback: any batch with an
// MMQ path for the type, else the MMVQ bound
static int ggml_backend_cuda_mmid_tier_max_batch(ggml_backend_dev_t dev, enum ggml_type type, int n_tokens) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    if (!ggml_is_quantized(type)) {
        return 0;
    }

    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (ggml_cuda_should_use_mmq(type, cc, n_tokens, /*n_experts =*/ 1)) {
        return n_tokens;
    }

    return std::min(n_tokens, get_mmvq_mmid_max_batch(type, cc));
}

// device-side launch of a head graph (GGML_SCHED_DEVLAUNCH, devlaunch.cuh), used by ggml_backend_sched_compute_splits
#define GGML_CUDA_DL_SLOTS  256
#define GGML_CUDA_DL_STRIDE 16 // unsigned ints between two flags: one cache line each

static bool ggml_cuda_devlaunch_flags(ggml_backend_cuda_context * ctx) {
    if (ctx->dl_flags == nullptr) {
        const size_t size = (GGML_CUDA_DL_SLOTS + 1) * GGML_CUDA_DL_STRIDE * sizeof(unsigned int);
        if (cudaHostAlloc((void **) &ctx->dl_flags, size, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            ctx->dl_flags = nullptr;
            return false;
        }
        memset(ctx->dl_flags, 0, size);
        CUDA_CHECK(cudaHostGetDevicePointer((void **) &ctx->dl_flags_dev, ctx->dl_flags, 0));
    }
    return true;
}

static volatile unsigned int * ggml_cuda_devlaunch_err(ggml_backend_cuda_context * ctx) {
    return ctx->dl_flags + GGML_CUDA_DL_SLOTS * GGML_CUDA_DL_STRIDE;
}

// out of device memory: make no more device-launch graphs in this context. On Linux the driver can crash in the next
// cudaGraphInstantiateWithFlags(DeviceLaunch) after such a failure, and each of these graphs takes VRAM anyway
static void ggml_cuda_devlaunch_oom(ggml_backend_cuda_context * ctx, cudaError_t err) {
    if (err == cudaErrorMemoryAllocation && !ctx->dl_off) {
        ctx->dl_off = true;
        GGML_LOG_WARN("%s: out of device memory, using host launches from now on\n", __func__);
    }
}

// true if the GPU can launch this graph itself: it was captured as one CUDA graph under the same id and is warm
static bool ggml_backend_cuda_devlaunch_ready(ggml_backend_t backend, ggml_cgraph * cgraph) {
#if defined(USE_CUDA_GRAPH) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (!ggml_cuda_devlaunch_enabled() || ctx->dl_off || cgraph->uid == 0 || cgraph->n_nodes == 0 || !ggml_cuda_devlaunch_flags(ctx)) {
        return false;
    }
    if (*ggml_cuda_devlaunch_err(ctx) != 0) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: device-side launch failed (error %u), using host launches from now on\n", __func__, *ggml_cuda_devlaunch_err(ctx));
        }
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_graph * graph = ctx->cuda_graph(ggml_cuda_graph_get_key(cgraph));
    if (!graph->is_enabled() || !graph->warmup_complete || graph->uid != cgraph->uid || graph->instances.size() != 1 ||
            graph->dl_graph == nullptr || graph->dl_failed) {
        return false;
    }
    if (graph->dl_exec == nullptr) {
        cudaError_t err = cudaGraphInstantiateWithFlags(&graph->dl_exec, graph->dl_graph, cudaGraphInstantiateFlagDeviceLaunch);
        if (err == cudaSuccess) {
            err = cudaGraphUpload(graph->dl_exec, ctx->stream());
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: no device launch for a graph of %d nodes: %s\n", __func__, cgraph->n_nodes, cudaGetErrorString(err));
            if (graph->dl_exec) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->dl_exec));
                graph->dl_exec = nullptr;
            }
            graph->dl_failed = true;
            ggml_cuda_devlaunch_oom(ctx, err);
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(cgraph);
    return false;
#endif
}

// queue on the stream: wait for flag `slot`, copy n inputs from pinned host memory, then the GPU launches the graph.
// Call ready() before. The host must not wait on this stream until it calls release(slot).
static bool ggml_backend_cuda_devlaunch_queue(ggml_backend_t backend, ggml_cgraph * cgraph, int n, void * const * dst, const void * const * src,
        const size_t * size, int slot) {
#if defined(USE_CUDA_GRAPH) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (slot < 0 || slot >= GGML_CUDA_DL_SLOTS) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_graph * graph = ctx->cuda_graph(ggml_cuda_graph_get_key(cgraph));
    GGML_ASSERT(graph->dl_exec != nullptr);

    std::vector<size_t> copies;
    for (int i = 0; i < n; i++) {
        copies.push_back((size_t) dst[i]);
        copies.push_back((size_t) src[i]);
        copies.push_back(size[i]);
    }
    if (graph->dl_launcher == nullptr || graph->dl_copies != copies || graph->dl_slot != slot) {
        if (graph->dl_launcher) {
            CUDA_CHECK(cudaGraphExecDestroy(graph->dl_launcher));
            graph->dl_launcher = nullptr;
        }
        unsigned int * flag = ctx->dl_flags_dev + slot * GGML_CUDA_DL_STRIDE;
        unsigned int * err  = ctx->dl_flags_dev + GGML_CUDA_DL_SLOTS * GGML_CUDA_DL_STRIDE;
        cudaGraph_t g;
        CUDA_CHECK(cudaGraphCreate(&g, 0));
        cudaGraphNode_t wait;
        cudaError_t e = ggml_cuda_devlaunch_add_wait(&wait, g, nullptr, 0, flag, err);
        std::vector<cudaGraphNode_t> cps(n);
        for (int i = 0; i < n && e == cudaSuccess; i++) {
            e = cudaGraphAddMemcpyNode1D(&cps[i], g, &wait, 1, dst[i], src[i], size[i], cudaMemcpyHostToDevice);
        }
        cudaGraphNode_t launch;
        if (e == cudaSuccess) {
            e = ggml_cuda_devlaunch_add_launch(&launch, g, n > 0 ? cps.data() : &wait, n > 0 ? n : 1, graph->dl_exec, err);
        }
        if (e == cudaSuccess) {
            e = cudaGraphInstantiateWithFlags(&graph->dl_launcher, g, cudaGraphInstantiateFlagDeviceLaunch);
        }
        if (e == cudaSuccess) {
            e = cudaGraphUpload(graph->dl_launcher, ctx->stream());
        }
        CUDA_CHECK(cudaGraphDestroy(g));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: cannot build the launcher graph: %s\n", __func__, cudaGetErrorString(e));
            if (graph->dl_launcher) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->dl_launcher));
                graph->dl_launcher = nullptr;
            }
            graph->dl_failed = true;
            ggml_cuda_devlaunch_oom(ctx, e);
            return false;
        }
        graph->dl_copies = copies;
        graph->dl_slot   = slot;
    }
    ((volatile unsigned int *) ctx->dl_flags)[slot * GGML_CUDA_DL_STRIDE] = 0;
    CUDA_CHECK(cudaGraphLaunch(graph->dl_launcher, ctx->stream()));
    return true;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(n);
    GGML_UNUSED(dst);
    GGML_UNUSED(src);
    GGML_UNUSED(size);
    GGML_UNUSED(slot);
    return false;
#endif
}

// the inputs of the graph queued for `slot` are final: the GPU may go on
static void ggml_backend_cuda_devlaunch_release(ggml_backend_t backend, int slot) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (ctx->dl_flags != nullptr && slot >= 0 && slot < GGML_CUDA_DL_SLOTS) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        ((volatile unsigned int *) ctx->dl_flags)[slot * GGML_CUDA_DL_STRIDE] = 1;
    }
}
