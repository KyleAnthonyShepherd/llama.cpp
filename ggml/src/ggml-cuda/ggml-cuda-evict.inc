// fork: buffers whose physical memory can be lent to another process for a while (a GPU lease)
// Included by ggml-cuda.cu before ggml_backend_cuda_buffer_context: not a standalone file.
//
// The buffer is a range of virtual addresses with memory mapped into it, as the scratch pool's. Evicting copies it to
// host memory and unmaps the device memory; restoring maps new memory at the SAME addresses and copies it back. So no
// tensor->data changes, and nothing that remembers an address goes stale.

static std::atomic<bool> g_cuda_evictable { false };

// buffers allocated from now on can be evicted (or cannot). Meant for the time a model's weights are allocated
static void ggml_backend_cuda_set_evictable(bool on) {
    g_cuda_evictable = on;
}

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
// size must be a multiple of the granularity
static bool ggml_cuda_evict_map(int device, void * ptr, size_t size) {
    const int physical_device = ggml_cuda_get_physical_device(device);

    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = physical_device;

    CUmemGenericAllocationHandle handle;
    if (cuMemCreate(&handle, size, &prop, 0) != CUDA_SUCCESS) {
        return false;
    }
    const CUresult err = cuMemMap((CUdeviceptr) ptr, size, 0, handle, 0);
    CU_CHECK(cuMemRelease(handle)); // the mapping keeps the memory
    if (err != CUDA_SUCCESS) {
        return false;
    }

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = physical_device;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess((CUdeviceptr) ptr, size, &access, 1) != CUDA_SUCCESS) {
        CU_CHECK(cuMemUnmap((CUdeviceptr) ptr, size));
        return false;
    }
    return true;
}
#endif

// null: use cudaMalloc. Sets *mapped to the size of the range
static void * ggml_cuda_evict_alloc(int device, size_t size, size_t * mapped) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    const auto & info = ggml_cuda_info().devices[device];
    if (!g_cuda_evictable || !info.vmm || ggml_cuda_p2p_enabled() || size < 8*1024*1024) {
        return nullptr;
    }
    const size_t n = GGML_PAD(size, info.vmm_granularity);
    CUdeviceptr ptr = 0;
    if (cuMemAddressReserve(&ptr, n, 0, 0, 0) != CUDA_SUCCESS) {
        return nullptr;
    }
    if (!ggml_cuda_evict_map(device, (void *) ptr, n)) {
        CU_CHECK(cuMemAddressFree(ptr, n));
        return nullptr;
    }
    *mapped = n;
    return (void *) ptr;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(size);
    GGML_UNUSED(mapped);
    return nullptr;
#endif
}

static void ggml_cuda_evict_free(void * ptr, size_t mapped, void * host) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    if (host == nullptr) {
        CU_CHECK(cuMemUnmap((CUdeviceptr) ptr, mapped));
    }
    CU_CHECK(cuMemAddressFree((CUdeviceptr) ptr, mapped));
    free(host);
#else
    GGML_UNUSED(ptr);
    GGML_UNUSED(mapped);
    GGML_UNUSED(host);
#endif
}
