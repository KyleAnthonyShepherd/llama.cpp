// fork: free VRAM from NVML and the learned WDDM refusal line
// Included by ggml-cuda.cu at file scope, at the place this code used to be: not a standalone file.
// Kept out of ggml-cuda.cu so that upstream merges do not conflict with it (see FORK-SYNC.md).

// cudaMemGetInfo returns what is left of this process' WDDM budget, which reads 0 once the process
// is at its budget even while the card still has memory free - every VRAM check below would then
// refuse. NVML reports what nvidia-smi reports: memory really resident on the card, over all
// processes. 0 when NVML is not there (then the callers fall back to cudaMemGetInfo).
static size_t ggml_cuda_nvml_free_vram(int device) {
    struct nvml {
        typedef int   (*init_t)     (void);
        typedef int   (*handle_t)   (const char *, void **);
        typedef int   (*mem_t)      (void *, unsigned long long *);

        handle_t get_handle = nullptr;
        mem_t    get_memory = nullptr;

        std::mutex                          mutex;
        std::map<int, void *>               handles;

        nvml() {
            static const bool disable = getenv("GGML_CUDA_NO_NVML") != nullptr;
            if (disable) {
                return;
            }
#if defined(_WIN32)
            HMODULE lib = LoadLibraryA("nvml.dll");
            if (!lib) {
                lib = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
            }
            if (!lib) {
                return;
            }
            auto sym = [lib](const char * name) { return (void *) GetProcAddress(lib, name); };
#else
            void * lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
            if (!lib) {
                return;
            }
            auto sym = [lib](const char * name) { return dlsym(lib, name); };
#endif
            auto init = (init_t) sym("nvmlInit_v2");
            if (!init || init() != 0) {
                return;
            }

            get_handle = (handle_t) sym("nvmlDeviceGetHandleByPciBusId_v2");
            get_memory = (mem_t)    sym("nvmlDeviceGetMemoryInfo");
        }
    };

    static nvml nvml_lib;

    if (!nvml_lib.get_handle || !nvml_lib.get_memory) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(nvml_lib.mutex);

    auto it = nvml_lib.handles.find(device);
    if (it == nvml_lib.handles.end()) {
        char pci_bus_id[64] = {};
        if (cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), ggml_cuda_get_physical_device(device)) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }

        void * handle = nullptr;
        if (nvml_lib.get_handle(pci_bus_id, &handle) != 0) {
            handle = nullptr;
        }

        it = nvml_lib.handles.emplace(device, handle).first;
    }

    if (!it->second) {
        return 0;
    }

    // nvmlMemory_t: total, free, used
    unsigned long long mem[3] = {};
    if (nvml_lib.get_memory(it->second, mem) != 0) {
        return 0;
    }

    // virtual devices share the physical GPU's memory (see ggml_backend_cuda_get_device_memory)
    return (size_t) mem[1] / ggml_cuda_info().devices[device].physical_share_count;
}

// VRAM of the card the driver keeps back from this process. On WDDM it can refuse allocations
// while the card still has hundreds of MiB free (seen: ~350 MiB on the 6 GB laptop card after a
// reboot), where before it paged instead. The process' budget that the driver reports is no help:
// it read 0 with ~340 MiB more still granted. So the line is learned from the first refusal.
// 0 = none seen.
static std::atomic<size_t> ggml_cuda_refused_free[GGML_CUDA_MAX_DEVICES];

// free VRAM as the card reports it, falling back to the driver's budget figure
size_t ggml_cuda_free_vram(int device) {
    const size_t nvml_free = ggml_cuda_nvml_free_vram(device);
    if (nvml_free > 0) {
        const size_t kept = ggml_cuda_refused_free[device].load(std::memory_order_relaxed);
        return nvml_free > kept ? nvml_free - kept : 0;
    }

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_cuda_get_device_memory(device, &free_mem, &total_mem);

    return free_mem;
}

// an allocation failed although the card had room for it: from now on keep that much free
static void ggml_cuda_note_alloc_failure(int device, size_t size) {
    const size_t nvml_free = ggml_cuda_nvml_free_vram(device);
    if (nvml_free <= size) {
        return;
    }
    // the line is somewhere between nvml_free - size and nvml_free
    const size_t kept = nvml_free - size;
    size_t old = ggml_cuda_refused_free[device].load(std::memory_order_relaxed);
    while (kept > old && !ggml_cuda_refused_free[device].compare_exchange_weak(old, kept)) {
    }
    if (kept > old) {
        GGML_LOG_WARN("%s: device %d refused %.2f MiB with %.2f MiB free on the card: keeping %.2f MiB free from now on\n",
                      __func__, device, size/1024.0/1024.0, nvml_free/1024.0/1024.0, kept/1024.0/1024.0);
    }
}
