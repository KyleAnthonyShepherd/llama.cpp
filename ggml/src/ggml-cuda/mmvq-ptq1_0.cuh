// PTQ1_0 mat-vec on a planar Q8_1 activation layout, for plain 2D MUL_MAT (from PrismML's llama.cpp).
//
// The generic kernel reads the activations as 32 scattered words per block and column, so every extra column costs a
// full pass. Here the 128 quants of a block are 8 aligned 16 byte pieces, and neighbor threads read neighbor pieces.
//
// Layout of one activation column (nblk = padded row length / 128):
//   plane t (t = 0..7): nblk * 16 bytes, byte b of block kb is the quant of element kb*128 + t*16 + b
//   plane 8:            nblk * 16 bytes, block kb holds 4 half2 (d, sum) with sum the exact int16 sum of 32 quants
// A column takes as many bytes as in block_q8_1, so strides in block_q8_1 units stay valid.
// This sum is not the d*sum of block_q8_1: a buffer must be read by the kernel it was written for.
#pragma once

#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#define PTQ1_0_PT_THREADS      128
#define PTQ1_0_PT_MAX_ROWS     16
#define PTQ1_0_PT_MAX_COLS     8
#define PTQ1_0_PT_SMEM_FLOATS  4096 // target when choosing rows per CTA, one item may need more

static __device__ __forceinline__ int int4_at(const int4 & v, const int k) {
    switch (k & 3) {
        case 0:  return v.x;
        case 1:  return v.y;
        case 2:  return v.z;
        default: return v.w;
    }
}

// one base-3 digit step on four bytes held as two 16-bit-lane words:
// returns the raw digits (0, 1, 2) as four unsigned bytes, advances the remainders.
// The digit bias is not applied here: the dot product uses the digits as-is with a mixed-sign
// dp4a and subtracts the exact integer activation sum of the 32-block once (see ptq1_0_pt_block_dot),
// which is the same integer as the biased sum, two ALU ops per 4 weights cheaper.
static __device__ __forceinline__ uint32_t ptq1_0_trit_step(uint32_t & vlo, uint32_t & vhi) {
    const uint32_t wlo = vlo * 3;
    const uint32_t whi = vhi * 3;
    vlo = wlo & 0x00FF00FF;
    vhi = whi & 0x00FF00FF;
    return __byte_perm(wlo, whi, 0x7531);
}

// Dot products of nrows PTQ1_0 blocks with the same block index of ncols
// activation columns. bq[i] points at the weight block of row i, ycol[j] at
// the PT column base of column j, kbx is the block index along K.
//
// The integer sum of each 32-element sub-block k is folded into the fp32
// accumulator as soon as the sub-block is complete, in the order k = 0..3,
// which is the expression acc = sum_k d8_k * sumi_k of the block_q8_1 kernel.
// sumi_k is accumulated from the raw digits {0,1,2} and corrected by the exact
// integer activation sum stored in the layout: sum((q-1)*a) = sum(q*a) - sum(a),
// exact in int32, so the result is bit-identical to the biased-weight form.
template <int ncols, int nrows>
static __device__ __forceinline__ void ptq1_0_pt_block_dot(
        const block_ptq1_0 * const (&bq)[nrows],
        const char * const (&ycol)[ncols],
        const int kbx, const int nblk,
        float (&result)[ncols][nrows]) {
    int4 dsraw[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        dsraw[j] = *((const int4 *) ycol[j] + 8*nblk + kbx);
    }

    int   sumi[ncols][nrows];
    float acc[ncols][nrows];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            sumi[j][i] = 0;
            acc[j][i]  = 0.0f;
        }
    }

    auto fold = [&](const int k) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const half2 ds   = ((const half2 *) &dsraw[j])[k];
            const float d8   = __low2float(ds);
            const int   isum = __half_as_short(__high2half(ds)); // exact sum of the 32 quantized activations
#pragma unroll
            for (int i = 0; i < nrows; ++i) {
                acc[j][i] = __fmaf_rn(d8, (float) (sumi[j][i] - isum), acc[j][i]); // one FFMA in every instantiation
                sumi[j][i] = 0;
            }
        }
    };

    // qs[0..15]: four groups of four bytes, five trits each: element 16*t + 4*g + b,
    // plane t holds words 4*t .. 4*t+3
    uint32_t vlo[nrows][4];
    uint32_t vhi[nrows][4];
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = get_int_b4(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        int4 u[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            u[j] = *((const int4 *) ycol[j] + t*nblk + kbx);
        }
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t q = ptq1_0_trit_step(vlo[i][g], vhi[i][g]);
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][i] = ggml_cuda_dp4a_us(q, int4_at(u[j], g), sumi[j][i]);
                }
            }
        }
        if (t == 1) {
            fold(0); // elements 0..31 done
        }
        if (t == 3) {
            fold(1); // elements 32..63 done
        }
    }

    // qs[16..23]: two groups of four bytes, five trits each: element 80 + 8*t + 4*g + b,
    // words 20..29 live in planes 5, 6 and the lower half of 7
    uint32_t vlo2[nrows][2];
    uint32_t vhi2[nrows][2];
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = get_int_b4(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
    int4 u2[ncols];
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        if (t % 2 == 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                u2[j] = *((const int4 *) ycol[j] + (5 + t/2)*nblk + kbx);
            }
        }
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t q = ptq1_0_trit_step(vlo2[i][g], vhi2[i][g]);
                const int w = 20 + 2*t + g; // word index within the 128-element block
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][i] = ggml_cuda_dp4a_us(q, int4_at(u2[j], w & 3), sumi[j][i]);
                }
            }
        }
        if (t == 1) {
            fold(2); // elements 64..95 done (words 16..23)
        }
    }

    // qh: two bytes, four trits each, interleaved: element 120 + 2*t + h -> words 30, 31,
    // the upper half of plane 7 that u2 still holds
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
        uint32_t v = (uint32_t) bq[i]->qh[0] | ((uint32_t) bq[i]->qh[1] << 16);
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            const uint32_t w0 = v * 3;
            v                 = w0 & 0x00FF00FF;
            const uint32_t w1 = v * 3;
            v                 = w1 & 0x00FF00FF;
            const uint32_t q = __byte_perm(w0, w1, 0x7531);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                sumi[j][i] = ggml_cuda_dp4a_us(q, int4_at(u2[j], 2 + t/2), sumi[j][i]);
            }
        }
    }
    fold(3); // elements 96..127 done

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            result[j][i] = __fmul_rn((float) bq[i]->d, acc[j][i]);
        }
    }
}

// The work items are (row group, K block) pairs of rows_per_cta rows in one index space, so all threads stay busy also
// when K is small. A thread handles ROWS rows per item and reuses the activations it loads. It writes one partial sum
// per (row, column, K block) to shared memory, then one thread per (row, column) adds them.
// rows_per_cta: fill whole 128-thread iterations where possible, within the shared memory budget
static __host__ int ptq1_0_pt_rows_per_cta(const int blocks_per_row, const int ncols_dst, const int rows_per_item) {
    int rmax = PTQ1_0_PT_SMEM_FLOATS / (ncols_dst * (blocks_per_row + 1));
    rmax = rmax < rows_per_item ? rows_per_item : (rmax > PTQ1_0_PT_MAX_ROWS ? PTQ1_0_PT_MAX_ROWS : rmax);
    rmax -= rmax % rows_per_item;
    int best = rows_per_item;
    double best_util = 0.0;
    for (int r = rows_per_item; r <= rmax; r += rows_per_item) {
        const int items = (r / rows_per_item) * blocks_per_row;
        const int iters = (items + PTQ1_0_PT_THREADS - 1) / PTQ1_0_PT_THREADS;
        const double util = (double) items / (double) (iters * PTQ1_0_PT_THREADS);
        if (util > best_util + 1e-9) {
            best_util = util;
            best = r;
        }
        if (util > 0.999) {
            break;
        }
    }
    return best;
}

// the one-row tile is tuned on sm_86
static constexpr __host__ __device__ int ptq1_0_pt_rows_per_item(const int ncols_dst) {
    return ncols_dst <= 4 ? 4 : 2;
}

static __host__ int ptq1_0_pt_rows_per_item_for_cc(const int ncols_dst, const int cc) {
    return ncols_dst == 1 && cc == 860 ? 1 : ptq1_0_pt_rows_per_item(ncols_dst);
}

// the +1 makes the stride odd, so the final sums have no bank conflicts
static __host__ size_t ptq1_0_pt_smem_bytes(const int blocks_per_row, const int ncols_dst, const int rows_per_item, const bool has_gate) {
    const int rows_per_cta = ptq1_0_pt_rows_per_cta(blocks_per_row, ncols_dst, rows_per_item);
    return (size_t) ncols_dst * rows_per_cta * (blocks_per_row + 1) * sizeof(float) * (has_gate ? 2 : 1);
}

template <int ncols, int ROWS, bool has_fusion, bool has_gate>
__launch_bounds__(PTQ1_0_PT_THREADS, (ncols <= 2 ? 4 : (ncols <= 4 ? 3 : 2)))
static __global__ void mul_mat_vec_ptq1_0_pt(
        const void * vx_ptr, const void * vy_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int rows_per_cta, const uint3 bpr_fd, const uint3 rpc_fd) {
    const void * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void * GGML_CUDA_RESTRICT vy  = vy_ptr;
    float      * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_sync();

    extern __shared__ float partials[];       // [ncols][rows_per_cta][bprp], then the same for the gate
    const int bpr  = ncols_x / QK_PTQ1_0;     // K blocks per row
    const int bprp = bpr + 1;
    [[maybe_unused]] float * partials_gate = partials + ncols*rows_per_cta*bprp;

    const int nblk = GGML_PAD(ncols_x, MATRIX_ROW_PADDING) / QK_PTQ1_0; // plane stride
    const int row0 = rows_per_cta * blockIdx.x;
    const int tid  = threadIdx.x;

    // the last CTA may own fewer rows
    const int n_rows_cta = min(rows_per_cta, nrows_x - row0);

    const char * ycol[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        ycol[j] = (const char *) ((const block_q8_1 *) vy + j*stride_col_y);
    }

    const int n_items = (rows_per_cta / ROWS) * bpr;
    for (int idx = tid; idx < n_items; idx += PTQ1_0_PT_THREADS) {
        const int rg  = fastdiv((uint32_t) idx, bpr_fd); // row group within the CTA
        const int kbx = idx - rg*bpr;

        const auto dot_rows = [&](const void * weights, float * out) {
            const block_ptq1_0 * bq[ROWS];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int r = min(rg*ROWS + i, n_rows_cta - 1); // clamp the tail, that result is not written
                bq[i] = (const block_ptq1_0 *) weights + (int64_t) (row0 + r)*stride_row_x + kbx;
            }
            float dots[ncols][ROWS];
            ptq1_0_pt_block_dot<ncols, ROWS>(bq, ycol, kbx, nblk, dots);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    out[(j*rows_per_cta + rg*ROWS + i)*bprp + kbx] = dots[j][i];
                }
            }
        };

        dot_rows(vx, partials);
        if constexpr (has_gate) {
            dot_rows(fusion.gate, partials_gate);
        }
    }

    __syncthreads();

    // one thread per (row, column), four interleaved accumulators
    for (int p = tid; p < rows_per_cta*ncols; p += PTQ1_0_PT_THREADS) {
        const int j   = fastdiv((uint32_t) p, rpc_fd); // column
        const int r   = p - j*rows_per_cta;            // row within the CTA
        const int row = row0 + r;
        if (row >= nrows_x) {
            continue;
        }

        const auto sum_row = [&](const float * src) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int kbx = 0;
            for (; kbx + 4 <= bpr; kbx += 4) {
                s0 += src[kbx + 0];
                s1 += src[kbx + 1];
                s2 += src[kbx + 2];
                s3 += src[kbx + 3];
            }
            for (; kbx < bpr; ++kbx) {
                s0 += src[kbx];
            }
            return (s0 + s1) + (s2 + s3);
        };

        float result = sum_row(partials + p*bprp);
        if constexpr (has_fusion) {
            if (fusion.x_bias) {
                result += ((const float *) fusion.x_bias)[j*stride_col_dst + row];
            }
            if constexpr (has_gate) {
                float gate_value = sum_row(partials_gate + p*bprp);
                if (fusion.gate_bias) {
                    gate_value += ((const float *) fusion.gate_bias)[j*stride_col_dst + row];
                }
                result = ggml_cuda_op_glu_single(fusion.glu_op, gate_value, result, fusion.glu_limit);
            }
        }
        dst[j*stride_col_dst + row] = result;
    }
}

template <int ncols, int ROWS = ptq1_0_pt_rows_per_item(ncols)>
static void mul_mat_vec_ptq1_0_pt_launch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    const int  bpr        = ncols_x / QK_PTQ1_0;
    const bool has_gate   = fusion.gate != nullptr;
    const bool has_fusion = has_gate || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int rows_per_cta = ptq1_0_pt_rows_per_cta(bpr, ncols, ROWS);
    const uint3 bpr_fd = init_fastdiv_values((uint32_t) bpr);
    const uint3 rpc_fd = init_fastdiv_values((uint32_t) rows_per_cta);
    const dim3 block_nums((nrows_x + rows_per_cta - 1) / rows_per_cta, 1, 1);
    const dim3 block_dims(PTQ1_0_PT_THREADS, 1, 1);

    const size_t smem = ptq1_0_pt_smem_bytes(bpr, ncols, ROWS, has_gate);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, smem, stream);

    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, fusion, dst, ncols_x, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, rows_per_cta, bpr_fd, rpc_fd);
    };

    if (!has_fusion) {
        launch(mul_mat_vec_ptq1_0_pt<ncols, ROWS, false, false>);
        return;
    }
    if constexpr (ncols == 1) {
        if (has_gate) {
            launch(mul_mat_vec_ptq1_0_pt<ncols, ROWS, true, true>);
        } else {
            launch(mul_mat_vec_ptq1_0_pt<ncols, ROWS, true, false>);
        }
    } else {
        GGML_ABORT("fusion is only supported for one column");
    }
}

// true if mul_mat_vec_ptq1_0_pt_switch can run a plain 2D mat-mul. The activations must then be in the planar layout.
static bool mul_mat_vec_ptq1_0_pt_supported(const int ncols_x, const int ncols_dst, const bool has_gate) {
    const auto & device_info = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (!GGML_CUDA_CC_IS_NVIDIA(device_info.cc) || device_info.cc < GGML_CUDA_CC_TURING) {
        return false;
    }
    if (ncols_x % QK_PTQ1_0 != 0 || ncols_dst < 1 || ncols_dst > PTQ1_0_PT_MAX_COLS) {
        return false;
    }
    const int rows_per_item = ptq1_0_pt_rows_per_item_for_cc(ncols_dst, device_info.cc);
    return ptq1_0_pt_smem_bytes(ncols_x / QK_PTQ1_0, ncols_dst, rows_per_item, has_gate) <= device_info.smpb;
}

static void mul_mat_vec_ptq1_0_pt_switch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst, cudaStream_t stream) {
#define PTQ1_0_PT_LAUNCH(...) \
    mul_mat_vec_ptq1_0_pt_launch<__VA_ARGS__>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream)
    switch (ncols_dst) {
        case 1:
            if (ptq1_0_pt_rows_per_item_for_cc(1, ggml_cuda_info().devices[ggml_cuda_get_device()].cc) == 1) {
                PTQ1_0_PT_LAUNCH(1, 1);
            } else {
                PTQ1_0_PT_LAUNCH(1);
            }
            break;
        case 2: PTQ1_0_PT_LAUNCH(2); break;
        case 3: PTQ1_0_PT_LAUNCH(3); break;
        case 4: PTQ1_0_PT_LAUNCH(4); break;
        case 5: PTQ1_0_PT_LAUNCH(5); break;
        case 6: PTQ1_0_PT_LAUNCH(6); break;
        case 7: PTQ1_0_PT_LAUNCH(7); break;
        case 8: PTQ1_0_PT_LAUNCH(8); break;
        default: GGML_ABORT("invalid number of columns");
    }
#undef PTQ1_0_PT_LAUNCH
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
