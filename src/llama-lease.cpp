#include "llama-lease.h"

#include "llama-context.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <chrono>
#include <thread>

static bool g_weights_evictable = false;

void llama_set_weights_evictable(bool on) {
    g_weights_evictable = on;
}

static void * lease_proc(ggml_backend_dev_t dev, const char * name) {
    ggml_backend_reg_t reg = dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

llama_evictable_scope::llama_evictable_scope(ggml_backend_buffer_type_t buft) {
    if (g_weights_evictable) {
        set = (void (*)(bool)) lease_proc(ggml_backend_buft_get_device(buft), "ggml_backend_cuda_set_evictable");
    }
    if (set) {
        set(true);
    }
}

llama_evictable_scope::~llama_evictable_scope() {
    if (set) {
        set(false);
    }
}

size_t llama_weights_evict(struct llama_context * ctx) {
    typedef size_t (*evict_t)(ggml_backend_t, ggml_backend_buffer_t);

    size_t freed = 0;
    for (ggml_backend_t backend : ctx->lease_backends()) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        auto evict = (evict_t) lease_proc(dev, "ggml_backend_cuda_buffer_evict");
        if (!evict) {
            continue;
        }
        for (ggml_backend_buffer_t buf : ctx->get_model().weight_buffers()) {
            if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) == dev) {
                freed += evict(backend, buf);
            }
        }
    }
    return freed;
}

bool llama_weights_restore(struct llama_context * ctx, int64_t timeout_ms) {
    typedef bool (*restore_t)(ggml_backend_t, ggml_backend_buffer_t);

    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    bool told = false;
    for (ggml_backend_t backend : ctx->lease_backends()) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        auto restore = (restore_t) lease_proc(dev, "ggml_backend_cuda_buffer_restore");
        if (!restore) {
            continue;
        }
        for (ggml_backend_buffer_t buf : ctx->get_model().weight_buffers()) {
            if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) != dev) {
                continue;
            }
            while (!restore(backend, buf)) {
                if (std::chrono::steady_clock::now() > t_end) {
                    return false;
                }
                if (!told) {
                    LLAMA_LOG_WARN("%s: no room for the weights yet, waiting for the holder of the lease to let go\n", __func__);
                    told = true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    }
    return true;
}
