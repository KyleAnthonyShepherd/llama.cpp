#include "../devlaunch.cuh"

static __global__ void ggml_cuda_devlaunch_wait_kernel(const volatile unsigned int * flag, unsigned int * err) {
    if (threadIdx.x != 0) {
        return;
    }
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (*flag == 0) {
        __nanosleep(256);
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > 5000000000ull) {
            *err = 1;
            __threadfence_system();
            return;
        }
    }
}

static __global__ void ggml_cuda_devlaunch_launch_kernel(cudaGraphExec_t exec, unsigned int * err) {
    if (threadIdx.x != 0) {
        return;
    }
    const cudaError_t e = cudaGraphLaunch(exec, cudaStreamGraphTailLaunch);
    if (e != cudaSuccess) {
        *err = 100 + (unsigned int) e;
        __threadfence_system();
    }
}

static cudaError_t ggml_cuda_devlaunch_add_kernel(cudaGraphNode_t * node, cudaGraph_t graph, const cudaGraphNode_t * deps, size_t n_deps,
        void * func, void ** args) {
    cudaKernelNodeParams p = {};
    p.func           = func;
    p.gridDim        = dim3(1, 1, 1);
    p.blockDim       = dim3(32, 1, 1);
    p.sharedMemBytes = 0;
    p.kernelParams   = args;
    p.extra          = nullptr;
    return cudaGraphAddKernelNode(node, graph, deps, n_deps, &p);
}

cudaError_t ggml_cuda_devlaunch_add_wait(cudaGraphNode_t * node, cudaGraph_t graph, const cudaGraphNode_t * deps, size_t n_deps,
        const volatile unsigned int * flag, unsigned int * err) {
    void * args[] = { (void *) &flag, (void *) &err };
    return ggml_cuda_devlaunch_add_kernel(node, graph, deps, n_deps, (void *) ggml_cuda_devlaunch_wait_kernel, args);
}

cudaError_t ggml_cuda_devlaunch_add_launch(cudaGraphNode_t * node, cudaGraph_t graph, const cudaGraphNode_t * deps, size_t n_deps,
        cudaGraphExec_t exec, unsigned int * err) {
    void * args[] = { (void *) &exec, (void *) &err };
    return ggml_cuda_devlaunch_add_kernel(node, graph, deps, n_deps, (void *) ggml_cuda_devlaunch_launch_kernel, args);
}
