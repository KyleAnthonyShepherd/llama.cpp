#pragma once

// fork: a model's weights leave the device while it is lent to another process, see PLAN-gpu-lease.md section 10

#include "ggml-backend.h"

// while it lives, buffers of buft are allocated so that they can be lent. Does nothing unless llama_set_weights_evictable(true)
struct llama_evictable_scope {
    void (*set)(bool) = nullptr;

    explicit llama_evictable_scope(ggml_backend_buffer_type_t buft);
    ~llama_evictable_scope();

    llama_evictable_scope(const llama_evictable_scope &) = delete;
    llama_evictable_scope & operator=(const llama_evictable_scope &) = delete;
};
