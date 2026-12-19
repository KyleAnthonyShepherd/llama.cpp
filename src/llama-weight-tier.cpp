#include "llama-weight-tier.h"

#include "llama-impl.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <set>

// CUDA gives out VRAM in steps of 2 MiB. Single weights would waste up to that much each, so they are allocated in groups
static constexpr size_t VRAM_STEP     = 2*1024*1024;
static constexpr int    CHUNK_WEIGHTS = 3;

llama_weight_tier::llama_weight_tier(std::vector<weight> weights_, ggml_backend_t backend_gpu, ggml_backend_t backend_cpu, size_t gpu_bytes) :
        weights(std::move(weights_)), backend_gpu(backend_gpu), backend_cpu(backend_cpu) {
    buft_gpu = ggml_backend_dev_buffer_type(ggml_backend_get_device(backend_gpu));

    const size_t align = ggml_backend_buft_get_alignment(buft_gpu);
    for (const auto & w : weights) {
        weight_size = std::max(weight_size, GGML_PAD(ggml_backend_buft_get_alloc_size(buft_gpu, w.tensor), align));
        n_down += w.down;
        host_data.push_back(w.tensor->data);
        host_buf.push_back(w.tensor->buffer);
    }

    measure(gpu_bytes);
    update_split();
}

llama_weight_tier::~llama_weight_tier() {
    while (!chunks.empty()) {
        drop_chunk();
    }
    for (auto & w : weights) {
        w.tensor->flags |= GGML_TENSOR_FLAG_STREAM;
    }
}

size_t llama_weight_tier::bytes(int n) const {
    const int n_full = n/CHUNK_WEIGHTS;
    const int n_rest = n%CHUNK_WEIGHTS;
    return n_full*GGML_PAD(CHUNK_WEIGHTS*weight_size, VRAM_STEP) + GGML_PAD(n_rest*weight_size, VRAM_STEP);
}

int llama_weight_tier::fit(size_t size) const {
    int n = n_weights();
    while (n > 0 && bytes(n) > size) {
        n--;
    }
    return n;
}

bool llama_weight_tier::add_chunk(int first, int n) {
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft_gpu, n*weight_size);
    if (buf == nullptr) {
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // MMQ reads a little past the end of a tensor, these bytes must not be NaN
    ggml_backend_buffer_clear(buf, 0);

    char * base = (char *) ggml_backend_buffer_get_base(buf);
    for (int i = 0; i < n; ++i) {
        ggml_tensor * t = weights[first + i].tensor;
        t->data   = nullptr;
        t->buffer = nullptr;
        GGML_ASSERT(ggml_backend_tensor_alloc(buf, t, base + i*weight_size) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(t, host_data[first + i], 0, ggml_nbytes(t));
    }

    chunks.push_back({ buf, first, n });
    resident += n;
    return true;
}

void llama_weight_tier::drop_chunk() {
    const chunk c = chunks.back();
    chunks.pop_back();
    for (int i = c.first; i < c.first + c.n; ++i) {
        weights[i].tensor->data   = host_data[i];
        weights[i].tensor->buffer = host_buf[i];
    }
    ggml_backend_buffer_free(c.buf);
    resident -= c.n;
}

bool llama_weight_tier::resize(int n) {
    n = std::max(0, std::min(n, n_weights()));

    // the gate and up of a layer stay together
    const int n_out = n_weights() - n;
    if (n_out > n_down && (n_out - n_down)%2 != 0) {
        n--;
    }
    if (n == resident) {
        return false;
    }

    const int before = resident;

    // free first: the last chunk if it is not full, then full ones
    while (!chunks.empty() && (chunks.back().n < CHUNK_WEIGHTS || resident > n)) {
        drop_chunk();
    }
    while (resident < n) {
        const int k = std::min(CHUNK_WEIGHTS, n - resident);
        if (!add_chunk(n_weights() - resident - k, k)) {
            LLAMA_LOG_WARN("%s: out of VRAM at %d of %d weights\n", __func__, resident, n);
            break;
        }
    }

    // an allocation that failed can leave a pair split
    const int n_out_new = n_weights() - resident;
    if (n_out_new > n_down && (n_out_new - n_down)%2 != 0) {
        drop_chunk();
        if ((n_weights() - resident - n_down)%2 != 0 && !chunks.empty()) {
            drop_chunk();
        }
    }

    update_split();

    return resident != before;
}

// The uploads run while the GPU and the CPU compute, and those two take turns. A token takes about
//   max(n_stream*t_upload, t_gpu + n_cpu*t_cpu)
// so the best split makes both sides equal.
void llama_weight_tier::update_split() {
    const int n_out = n_weights() - resident;

    // the whole FFN of a layer whose gate and up are out goes to the CPU, so it needs only one round trip
    std::set<int> cpu_layers;
    int n_pair = 0;
    for (int i = n_down; i < n_out; ++i) {
        cpu_layers.insert(weights[i].il);
        n_pair++;
    }

    std::vector<int> free_down; // ffn_down that can go either way
    int n_cpu = n_pair;
    for (int i = 0; i < std::min(n_out, n_down); ++i) {
        if (cpu_layers.count(weights[i].il) > 0) {
            n_cpu++;
        } else {
            free_down.push_back(i);
        }
    }

    const int n_cpu_best = (int) std::lround((n_out*t_upload - t_gpu)/(t_upload + t_cpu));
    // for tests: without CPU matmuls the output does not depend on where the weights are
    static const bool no_cpu = getenv("LLAMA_DEBUG_WEIGHT_TIER_NO_CPU") != nullptr;
    const int n_move     = no_cpu ? 0 : std::max(0, std::min((int) free_down.size(), n_cpu_best - n_cpu));

    std::sort(free_down.begin(), free_down.end(), [&](int a, int b) { return weights[a].il < weights[b].il; });
    std::set<int> on_cpu;
    for (int i = 0; i < n_move; ++i) {
        on_cpu.insert(free_down[(2*i + 1)*free_down.size()/(2*n_move)]);
    }

    int n_stream = 0;
    for (int i = 0; i < n_weights(); ++i) {
        ggml_tensor * t = weights[i].tensor;
        const bool stream = i < std::min(n_out, n_down) && cpu_layers.count(weights[i].il) == 0 && on_cpu.count(i) == 0;
        if (stream) {
            t->flags |= GGML_TENSOR_FLAG_STREAM;
        } else {
            t->flags &= ~GGML_TENSOR_FLAG_STREAM;
        }
        n_stream += stream;
    }

    LLAMA_LOG_INFO("%s: %d weights in VRAM (%zu MiB), %d streamed, %d on the CPU (%d layers with the whole FFN)\n", __func__,
            resident, bytes(resident)/1024/1024, n_stream, n_out - n_stream, (int) cpu_layers.size());
}

// time of one run of a graph with n_nodes matmuls, over different weights if there are enough, best of n_rep runs
static double time_mul_mat(ggml_backend_t backend, const std::vector<ggml_tensor *> & w, int n_nodes, int n_rep) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*(n_nodes + 1) + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };

    ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, w[0]->ne[0]);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    for (int i = 0; i < n_nodes; ++i) {
        ggml_build_forward_expand(gf, ggml_mul_mat(ctx.get(), w[i%w.size()], x));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors(ctx.get(), backend) };
    if (!buf) {
        return 0.0;
    }

    std::vector<float> data(w[0]->ne[0]);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin((float) i);
    }
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));

    double best = 0.0;
    for (int r = 0; r < n_rep; ++r) {
        const int64_t t0 = ggml_time_us();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return 0.0;
        }
        const double t = (ggml_time_us() - t0)/1000.0;
        best = r == 0 ? t : std::min(best, t);
    }
    return best;
}

void llama_weight_tier::measure(size_t gpu_bytes) {
    const size_t nbytes = ggml_nbytes(weights[0].tensor);

    // CPU: several weights in one graph, together larger than the caches
    const size_t n_probe = std::min<size_t>(8, weights.size());
    std::vector<ggml_tensor *> probe;
    for (size_t i = 0; i < n_probe; ++i) {
        probe.push_back(weights[i].tensor);
    }
    // two copies and two syncs for each matmul on the CPU
    constexpr double t_round_trip = 0.25;
    t_cpu = time_mul_mat(backend_cpu, probe, (int) n_probe, 4)/n_probe + t_round_trip;

    // upload and GPU matmul, with one weight in VRAM for the test
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };
    ggml_tensor * w = ggml_dup_tensor(ctx.get(), weights[0].tensor);
    ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft_gpu) };
    if (buf) {
        for (int i = 0; i < 4; ++i) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_tensor_set_async(backend_gpu, w, host_data[0], 0, nbytes);
            ggml_backend_synchronize(backend_gpu);
            const double t = (ggml_time_us() - t0)/1000.0;
            t_upload = i == 0 ? t : std::min(t_upload, t);
        }

        // one matmul is shorter than the launch of a graph: compare two graph lengths
        constexpr int n_long = 65;
        const double t_long = time_mul_mat(backend_gpu, { w }, n_long, 8);
        const double t_one  = time_mul_mat(backend_gpu, { w }, 1,      8);
        const double t_mm   = std::max(0.0, t_long - t_one)/(n_long - 1);

        // the other ops (attention, norms, recurrent state) take about 12% on top of the matmuls
        t_gpu = 1.12*t_mm*gpu_bytes/nbytes;
    }

    LLAMA_LOG_INFO("%s: %d weights of %.2f MiB, upload %.2f ms, CPU matmul %.2f ms with copies, GPU work %.1f ms per token\n", __func__,
            n_weights(), nbytes/1024.0/1024.0, t_upload, t_cpu, t_gpu);

    if (t_upload <= 0.0 || t_gpu <= 0.0) {
        // no measurement: stream everything
        t_upload = 0.0;
        t_gpu    = 0.0;
        t_cpu    = 1.0;
    }
}
