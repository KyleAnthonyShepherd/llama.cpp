#pragma once

// Device-side graph launch behind a host flag (GGML_SCHED_DEVLAUNCH): the GPU starts the next head graph itself when
// the host writes the flag, so no host launch call sits between the CPU part and the next GPU part.
// The kernels live in devlaunch/devlaunch.cu, built with relocatable device code (device cudaGraphLaunch needs cudadevrt).

#include <cuda_runtime.h>

// adds a kernel node that waits until *flag != 0; after ~5 s it sets *err to 1 and goes on
cudaError_t ggml_cuda_devlaunch_add_wait(cudaGraphNode_t * node, cudaGraph_t graph, const cudaGraphNode_t * deps, size_t n_deps,
        const volatile unsigned int * flag, unsigned int * err);

// adds a kernel node that tail-launches exec (instantiated with cudaGraphInstantiateFlagDeviceLaunch and uploaded);
// on failure it writes the error code + 100 to *err
cudaError_t ggml_cuda_devlaunch_add_launch(cudaGraphNode_t * node, cudaGraph_t graph, const cudaGraphNode_t * deps, size_t n_deps,
        cudaGraphExec_t exec, unsigned int * err);
