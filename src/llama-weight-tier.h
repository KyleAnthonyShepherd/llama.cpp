#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Dense FFN weights of one size that move between VRAM and pinned host memory while the model runs, the dense
// counterpart of the expert hot store (--stream-weights auto).
//
// All weights have a copy in pinned host memory. Some of them also have one in VRAM, the graph reads that one. The others
// are either streamed (GGML_TENSOR_FLAG_STREAM: uploaded ahead of their matmul on the GPU) or computed on the CPU. The CPU
// takes as many as it needs to finish its share together with the uploads, see update_split().
//
// The weights leave VRAM in a fixed order, so that those out of VRAM are always spread over the model.
struct llama_weight_tier {
    struct weight {
        ggml_tensor * tensor;
        int           il;
        bool          down; // ffn_down, can be streamed. The others (ffn_gate and ffn_up pairs) go to the CPU with the ffn_down of their layer
    };

    // weights: in the order they leave VRAM, the ffn_down first, then gate and up of a layer next to each other
    // n_threads: CPU threads of the decode, gpu_bytes: weights that the GPU reads when all of these are in VRAM
    llama_weight_tier(std::vector<weight> weights, ggml_backend_t backend_gpu, ggml_backend_t backend_cpu, size_t gpu_bytes);

    // puts the weights back to host memory, the model may outlive the context
    ~llama_weight_tier();

    int n_weights() const { return (int) weights.size(); }
    int n_resident() const { return resident; }

    // VRAM that n resident weights take
    size_t bytes(int n) const;

    // the most weights that fit into size bytes of VRAM
    int fit(size_t size) const;

    // Keep n weights in VRAM. The caller synchronizes the backends before and rebuilds the graphs after.
    // Returns false if the number did not change. It can end up with fewer than n when VRAM runs out.
    bool resize(int n);

private:
    struct chunk {
        ggml_backend_buffer_t buf;
        int first; // weights [first, first + n)
        int n;
    };

    bool add_chunk(int first, int n);
    void drop_chunk();
    void update_split();
    void measure(size_t gpu_bytes);

    std::vector<weight> weights;
    std::vector<void *> host_data;
    std::vector<ggml_backend_buffer_t> host_buf;

    ggml_backend_t backend_gpu;
    ggml_backend_t backend_cpu;
    ggml_backend_buffer_type_t buft_gpu;

    size_t weight_size = 0; // with padding
    int    n_down      = 0;

    // resident weights are the last ones of the order, in chunks from the end
    std::vector<chunk> chunks;
    int resident = 0;

    // ms: one upload, one matmul on the CPU with its copies and syncs, the GPU work of a token
    double t_upload = 0.0;
    double t_cpu    = 0.0;
    double t_gpu    = 0.0;
};
