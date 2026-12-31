// fork: internal op "ggml_internal_kv_gather_rows", the listed rows of a K or V cache as a compact tensor
// Included by ops.cpp at file scope: not a standalone file (see FORK-SYNC.md).
//
// src[0]: [n_embd_head, n_head_kv, n_kv] the cache
// src[1]: I32 [n_res, n_list] rows to read, a row outside of [0, n_kv) gives zeros
// dst:    [n_embd_head, n_head_kv, n_res, n_list]
// op param 0: 1 = leave the empty end of the lists undefined, set by the scheduler if it clears it on the device

// past the CPU caches where possible: the next reader is the GPU
static void ggml_kv_gather_copy_row(char * dst, const char * src, size_t size) {
#if defined(__AVX2__)
    if ((uintptr_t) dst % 32 == 0 && size % 32 == 0) {
        for (size_t i = 0; i < size; i += 32) {
            _mm256_stream_si256((__m256i *) (dst + i), _mm256_loadu_si256((const __m256i *) (src + i)));
        }
        return;
    }
#endif
    memcpy(dst, src, size);
}

static void ggml_compute_forward_kv_gather_rows(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * rows = dst->src[1];

    GGML_ASSERT(rows->type == GGML_TYPE_I32 && ggml_is_contiguous(rows) && ggml_is_contiguous(dst));
    GGML_ASSERT(src->type == dst->type && src->nb[2] == dst->nb[2] && src->ne[3] == 1);
    GGML_ASSERT(rows->ne[0] == dst->ne[2] && rows->ne[1] == dst->ne[3]);

    // the empty rows are at the end of a list: share out the others, or some threads have nothing to copy
    const bool    keep_end = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS) != 0;
    const size_t  row_size = dst->nb[2];

    for (int64_t l = 0; l < rows->ne[1]; ++l) {
        const int32_t * list = (const int32_t *) rows->data + l*rows->ne[0];
        char          * out  = (char *) dst->data + l*dst->nb[3];

        int64_t n = rows->ne[0];
        while (n > 0 && (list[n - 1] < 0 || list[n - 1] >= src->ne[2])) {
            --n;
        }

        for (int64_t i = n*params->ith/params->nth; i < n*(params->ith + 1)/params->nth; ++i) {
            if (list[i] >= 0 && list[i] < src->ne[2]) {
                ggml_kv_gather_copy_row(out + i*row_size, (const char *) src->data + list[i]*src->nb[2], row_size);
            } else {
                memset(out + i*row_size, 0, row_size);
            }
        }

        if (!keep_end) {
            const int64_t n_end = rows->ne[0] - n;
            const int64_t e0    = n_end*params->ith/params->nth;
            const int64_t e1    = n_end*(params->ith + 1)/params->nth;
            memset(out + (n + e0)*row_size, 0, (e1 - e0)*row_size);
        }
    }
#if defined(__AVX2__)
    _mm_sfence();
#endif
}

// fork: internal op "ggml_internal_kv_gather_slots", the listed rows of K and of V with a bank of rows on the device
//
// src[0], src[1]: [n_embd_head, n_head_kv, n_kv] K and V
// src[2]: I32 rows to read, a row outside of [0, n_kv) gives zeros
// src[3]: [n_embd_head, n_head_kv, 2, n_slots] K and V of the rows the bank holds, zeros at the start
// src[4]: I32 [4, n_slots + 1] tags: cell, slot, epoch; the last row counts the rows read from the bank and from the cache
// src[5]: I64 [1] epoch, never 0. The bank is empty for a new one
// src[6]: I32 cells whose rows are new since the last run of the op with this bank, -1 = none
// dst:    [n_embd_head, n_head_kv, n_rows, 2]
// The bank only changes where the bytes come from: this is the reference, it reads the cache
static void ggml_compute_forward_kv_gather_slots(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * rows = dst->src[2];
    const int64_t       n    = ggml_nelements(rows);

    GGML_ASSERT(rows->type == GGML_TYPE_I32 && ggml_is_contiguous(rows) && ggml_is_contiguous(dst));
    GGML_ASSERT(dst->ne[2] == n && dst->ne[3] == 2);

    for (int j = 0; j < 2; ++j) {
        const ggml_tensor * src = dst->src[j];
        GGML_ASSERT(src->type == dst->type && src->nb[2] == dst->nb[2] && src->ne[3] == 1);

        for (int64_t i = n*params->ith/params->nth; i < n*(params->ith + 1)/params->nth; ++i) {
            const int32_t row = ((const int32_t *) rows->data)[i];
            char * out = (char *) dst->data + j*dst->nb[3] + i*dst->nb[2];
            if (row >= 0 && row < src->ne[2]) {
                memcpy(out, (const char *) src->data + row*src->nb[2], dst->nb[2]);
            } else {
                memset(out, 0, dst->nb[2]);
            }
        }
    }
}

// fork: internal op "ggml_internal_kv_store_rows", as ggml_set_rows into a cache that may be in host memory, but the
// result is not the cache: so the scheduler can leave the node on the device, which writes the rows over the bus itself
//
// src[0]: [n, n_cells] the cache, written in place
// src[1]: F32 [n, n_rows] the new rows
// src[2]: I64 [n_rows] their cells
// dst:    I32 [1], no meaning
static void ggml_compute_forward_kv_store_rows(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * kv   = dst->src[0];
    const ggml_tensor * rows = dst->src[1];
    const ggml_tensor * idxs = dst->src[2];

    GGML_ASSERT(rows->type == GGML_TYPE_F32 && idxs->type == GGML_TYPE_I64 && (kv->type == GGML_TYPE_F16 || kv->type == GGML_TYPE_F32));
    GGML_ASSERT(rows->ne[0] == kv->ne[0] && rows->ne[1] == idxs->ne[0]);

    for (int64_t i = params->ith; i < rows->ne[1]; i += params->nth) {
        const int64_t cell = ((const int64_t *) idxs->data)[i];
        GGML_ASSERT(cell >= 0 && cell < kv->ne[1]);

        const float * in  = (const float *) ((const char *) rows->data + i*rows->nb[1]);
        char        * out = (char *) kv->data + cell*kv->nb[1];
        if (kv->type == GGML_TYPE_F16) {
            ggml_cpu_fp32_to_fp16(in, (ggml_fp16_t *) out, kv->ne[0]);
        } else {
            memcpy(out, in, kv->nb[1]);
        }
    }
}
