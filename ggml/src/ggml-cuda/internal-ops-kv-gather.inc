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

// The same rows of K and V through a bank of rows on the device, see ggml_compute_forward_kv_gather_slots for the sources.
// After llama.cpp PR 35869 (Aman Gupta). Here a step may have several tokens, and a cell that is written again drops its
// own row only: a rejected draft does that at almost every step

// One warp per set of 32 slots. A lane holds a cell and its slot, the one used last first
// plan: slot + 1 to read it from the bank, -(slot + 1) to read it from the cache and keep it, 0 to only read it
static __global__ void kv_slots_plan(const int32_t * __restrict__ rows, const int32_t * __restrict__ written, const int64_t * epoch,
        int4 * __restrict__ tags, int32_t * __restrict__ plan, const int n, const int n_written, const int n_kv) {
    constexpr int n_ways = 32;

    const int  lane  = threadIdx.x;
    const int  base  = blockIdx.x*n_ways;
    const int4 old   = tags[base + lane];
    const int  lo    = (int) *epoch;
    const int  hi    = (int) (*epoch >> 32);
    const bool valid = old.z == lo && old.w == hi;

    int cell = valid ? old.x : -1;
    int slot = valid ? old.y : lane;

    for (int i = 0; i < n_written; ++i) {
        if (cell == written[i]) {
            cell = -1;
        }
    }

    // the first n_used lanes are rows of this step: the gather needs their slots
    int n_used = 0;

    for (int i = 0; i < n; i += n_ways) {
        const int row = i + lane < n ? rows[i + lane] : -1;

        unsigned pending = __ballot_sync(0xffffffff, row >= 0 && row < n_kv && row % gridDim.x == blockIdx.x);
        while (pending) {
            const int j = __ffs(pending) - 1;
            pending &= pending - 1;

            const int      id    = __shfl_sync(0xffffffff, row, j);
            const unsigned hits  = __ballot_sync(0xffffffff, cell == id);
            const unsigned empty = __ballot_sync(0xffffffff, cell < 0);
            const int      way   = hits ? __ffs(hits) - 1 : empty ? 31 - __clz(empty) : n_ways - 1;

            // listed twice, or more rows than ways
            if (way < n_used) {
                if (lane == 0) {
                    plan[i + j] = 0;
                }
                continue;
            }

            const int target = __shfl_sync(0xffffffff, slot, way);
            if (lane == 0) {
                plan[i + j] = (hits ? 1 : -1)*(base + target + 1);
            }

            const int cell_prev = __shfl_up_sync(0xffffffff, cell, 1);
            const int slot_prev = __shfl_up_sync(0xffffffff, slot, 1);
            if (lane <= way) {
                cell = lane == 0 ? id     : cell_prev;
                slot = lane == 0 ? target : slot_prev;
            }
            n_used++;
        }
    }

    tags[base + lane] = make_int4(cell, slot, lo, hi);
}

static __global__ void kv_slots_gather(const int4 * __restrict__ k, const int4 * __restrict__ v, const int32_t * __restrict__ rows,
        const int32_t * __restrict__ plan, int4 * __restrict__ bank, int4 * __restrict__ dst, int32_t * count,
        const int width, const int n, const int n_kv) {
    int n_bank  = 0;
    int n_cache = 0;

    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int32_t row   = rows[i];
        const bool    valid = row >= 0 && row < n_kv;
        const int     entry = valid ? plan[i] : 0;
        const int64_t slot  = abs(entry) - 1;

        n_bank  += entry > 0;
        n_cache += valid && entry <= 0;

        for (int j = threadIdx.x; j < 2*width; j += blockDim.x) {
            const int  col = j < width ? j : j - width;
            int4 val = make_int4(0, 0, 0, 0);
            if (entry > 0) {
                val = bank[slot*2*width + j];
            } else if (valid) {
                val = (j < width ? k : v)[(int64_t) row*width + col];
                if (entry < 0) {
                    bank[slot*2*width + j] = val;
                }
            }
            dst[((int64_t) i + (j < width ? 0 : n))*width + col] = val;
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(count + 0, n_bank);
        atomicAdd(count + 1, n_cache);
    }
}

static bool ggml_cuda_internal_kv_slots_supported(const ggml_tensor * op) {
    const ggml_tensor * k       = op->src[0];
    const ggml_tensor * v       = op->src[1];
    const ggml_tensor * rows    = op->src[2];
    const ggml_tensor * bank    = op->src[3];
    const ggml_tensor * tags    = op->src[4];
    const ggml_tensor * epoch   = op->src[5];
    const ggml_tensor * written = op->src[6];

    if (!k || !v || !rows || !bank || !tags || !epoch || !written) {
        return false;
    }

    if (k->type != op->type || v->type != op->type || bank->type != op->type || rows->type != GGML_TYPE_I32 ||
            tags->type != GGML_TYPE_I32 || epoch->type != GGML_TYPE_I64 || written->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(op) || !ggml_is_contiguous(rows) || !ggml_is_contiguous(bank) || !ggml_is_contiguous(tags) || !ggml_is_contiguous(written) ||
            k->ne[2] != v->ne[2] || k->ne[2] > INT_MAX || k->ne[3] != 1 || v->ne[3] != 1 ||
            k->nb[2] != op->nb[2] || v->nb[2] != op->nb[2] || bank->nb[2] != op->nb[2] || op->nb[2] % sizeof(int4) != 0 ||
            ggml_nelements(rows) != op->ne[2] || op->ne[2] > INT_MAX/2 || op->ne[3] != 2 || bank->ne[2] != 2 ||
            bank->ne[3] % 32 != 0 || tags->ne[0] != 4 || tags->ne[1] != bank->ne[3] + 1) {
        return false;
    }

    // the scheduler does not copy K and V, see ggml_backend_sched_reads_in_place()
    for (const ggml_tensor * t : { k, v }) {
        const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (buf != nullptr && ggml_backend_buffer_is_host(buf) && ggml_cuda_host_dev_ptr(t->data, ggml_nbytes(t)) == nullptr) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_kv_slots(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const void * kv[2];
    for (int j = 0; j < 2; ++j) {
        const ggml_tensor * t = dst->src[j];
        const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        kv[j] = ggml_backend_buffer_is_host(buf) ? ggml_cuda_host_dev_ptr(t->data, ggml_nbytes(t)) : t->data;
        GGML_ASSERT(kv[j] != nullptr);
    }

    const int32_t * rows    = (const int32_t *) dst->src[2]->data;
    int4          * bank    = (int4 *) dst->src[3]->data;
    int4          * tags    = (int4 *) dst->src[4]->data;
    const int       n_slots = dst->src[3]->ne[3];
    const int       n       = dst->ne[2];
    const int       n_kv    = dst->src[0]->ne[2];
    const int       width   = dst->nb[2]/sizeof(int4);

    ggml_cuda_pool_alloc<int32_t> plan(ctx.pool(), n);

    kv_slots_plan<<<n_slots/32, 32, 0, ctx.stream()>>>(rows, (const int32_t *) dst->src[6]->data, (const int64_t *) dst->src[5]->data,
        tags, plan.get(), n, (int) ggml_nelements(dst->src[6]), n_kv);

    kv_slots_gather<<<std::min(n, KV_GATHER_BLOCKS), std::min(2*width, 128), 0, ctx.stream()>>>((const int4 *) kv[0], (const int4 *) kv[1], rows,
        plan.get(), bank, (int4 *) dst->data, (int32_t *) (tags + n_slots), width, n, n_kv);
}
