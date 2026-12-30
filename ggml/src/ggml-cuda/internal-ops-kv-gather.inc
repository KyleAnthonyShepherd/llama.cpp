// fork: the listed rows of a K or V cache as a compact tensor, the cache may be in pinned host memory
// Included by internal-ops.cu at file scope: not a standalone file (see FORK-SYNC.md).
// Same result as ggml_compute_forward_kv_gather_rows in ggml-cpu/ops-kv-gather.inc

// src may be the device address of host memory. The bus is the limit: 32 blocks with one row each at a time read
// about 25% faster than one block per row (PCIe 4.0 x8, rows of 1 KB)
static constexpr int KV_GATHER_BLOCKS = 32;

static __global__ void kv_gather_rows(const int4 * __restrict__ src, const int32_t * __restrict__ rows, int4 * __restrict__ dst,
        const int width, const int64_t n_src, const int64_t n_rows) {
    for (int64_t i = blockIdx.x; i < n_rows; i += gridDim.x) {
        const int32_t row = rows[i];

        // no zeros, no reads over the bus: attention masks these rows but still multiplies with them
        const bool valid = row >= 0 && row < n_src;

        for (int j = threadIdx.x; j < width; j += blockDim.x) {
            dst[i*width + j] = valid ? src[(int64_t) row*width + j] : make_int4(0, 0, 0, 0);
        }
    }
}

static bool ggml_cuda_internal_kv_gather_supported(const ggml_tensor * op) {
    const ggml_tensor * src  = op->src[0];
    const ggml_tensor * rows = op->src[1];

    if (!src || !rows || src->type != op->type || rows->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(op) || !ggml_is_contiguous(rows) ||
            src->nb[2] != op->nb[2] || src->nb[2] % sizeof(int4) != 0 || src->ne[3] != 1 ||
            rows->ne[0] != op->ne[2] || rows->ne[1] != op->ne[3]) {
        return false;
    }

    // the scheduler does not copy src, see ggml_backend_sched_reads_in_place()
    const ggml_backend_buffer_t buf = src->view_src ? src->view_src->buffer : src->buffer;
    return buf == nullptr || !ggml_backend_buffer_is_host(buf) || ggml_cuda_host_dev_ptr(src->data, ggml_nbytes(src)) != nullptr;
}

static void ggml_cuda_internal_kv_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * rows = dst->src[1];

    const ggml_backend_buffer_t buf = src->view_src ? src->view_src->buffer : src->buffer;
    const void * data = ggml_backend_buffer_is_host(buf) ? ggml_cuda_host_dev_ptr(src->data, ggml_nbytes(src)) : src->data;
    GGML_ASSERT(data != nullptr);

    const int width = src->nb[2]/sizeof(int4);

    const int64_t n_rows = ggml_nelements(rows);

    kv_gather_rows<<<std::min<int64_t>(n_rows, KV_GATHER_BLOCKS), std::min(width, 128), 0, ctx.stream()>>>(
        (const int4 *) data, (const int32_t *) rows->data, (int4 *) dst->data, width, src->ne[2], n_rows);
}
