#pragma once

#include "common.cuh"
#include "convert.cuh"
#include "unary.cuh"

#include <cstdint>

// G256: Q4_K matrices where scale and min are the same for all 256 weights of a block.
// A weight is then a*q - b with one (a, b) pair per 256 values, so
//     sum(w*x) = sum over blocks of d_x * (a*sum(q*x_q) - b*sum(x_q))
// with x = d_x*x_q in INT8. sum(q*x_q) is accumulated in INT32 by the tensor cores
// over the whole block, with one conversion to float per 256 values.
//
// Weights are read straight from global memory into the MMA A fragments. The k order inside a block is
// free because x_q is stored in the same order: thread lane c (lane % 4) of a warp owns the code words
// 8*c .. 8*c+7 of a row, step s uses word 8*c+s, low nibbles in a0/a1 and high nibbles in a2/a3.
//
// src1 buffer, per group of 8 columns, per block of 256 values, per step, per thread lane t = 4*n + c:
//     int2 { values 64c + 4s .. +3 of column n, values 64c + 32 + 4s .. +3 }
// which is the m16n8k32 B fragment of that lane.
// scales buffer, per group of 8 columns, per block of 256 values: float2 { d, d*sum(x_q) } per column.

#define GGML_CUDA_G256_VALUES   256
#define GGML_CUDA_G256_COLS     8
#define GGML_CUDA_G256_INTS_PER_COL_BLOCK (GGML_CUDA_G256_VALUES/4)

// Grid (ncols_padded, nblocks), 64 threads: one block of 256 values of one column.
// One activation scale per column and per block: one scale per column loses 10x more KL.
template <typename src_t>
static __global__ void g256_quantize(
        const src_t * __restrict__ x, int * __restrict__ qb, float2 * __restrict__ ds,
        const int64_t stride, const int ncols, const int nblocks) {
    __shared__ float tmp_max[2];
    __shared__ int   tmp_sum[2];

    const int j = blockIdx.x;
    const int g = blockIdx.y;
    const int t = threadIdx.x;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (j < ncols) {
        const src_t * src = x + j*stride + g*GGML_CUDA_G256_VALUES + 4*t;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = static_cast<float>(src[l]);
        }
    }

    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, off));
    }
    if (t % 32 == 0) {
        tmp_max[t / 32] = m;
    }
    __syncthreads();
    m = fmaxf(tmp_max[0], tmp_max[1]);

    const float inv = m == 0.0f ? 0.0f : 127.0f / m;
    const float d   = m / 127.0f;

    uint32_t packed = 0;
    int sum = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int q = max(-127, min(127, int(rintf(v[l]*inv))));
        sum += q;
        packed |= (uint32_t(q) & 0xFF) << (8*l);
    }

    // thread t holds values 4t .. 4t+3 of the block, t = 16c + 8h + s
    const int c = t >> 4;
    const int h = (t >> 3) & 1;
    const int s = t & 7;
    const int n = j % GGML_CUDA_G256_COLS;
    const int64_t cb = j / GGML_CUDA_G256_COLS;

    const int64_t qb_base = (cb*nblocks + g) * (GGML_CUDA_G256_COLS*GGML_CUDA_G256_INTS_PER_COL_BLOCK);
    qb[qb_base + (s*32 + 4*n + c)*2 + h] = int(packed);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, off);
    }
    if (t % 32 == 0) {
        tmp_sum[t / 32] = sum;
    }
    __syncthreads();
    if (t == 0) {
        ds[(cb*nblocks + g)*GGML_CUDA_G256_COLS + n] = make_float2(d, d*float(tmp_sum[0] + tmp_sum[1]));
    }
}

static __device__ __forceinline__ void g256_mma(int (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const int2 b) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b);
#endif // __CUDA_ARCH__ >= 800
}

// Code words of one row for this thread lane, and the a, b of the block.
struct g256_row {
    uint32_t w[8];
    float a;
    float b;
};

static __device__ __forceinline__ g256_row g256_load_row(const char * __restrict__ x, const int64_t offset, const int c) {
    const char * blk = x + offset;
    const uint4 hdr = *(const uint4 *) blk; // half d, half dmin, uint8 scales[12]
    const float d    = __half2float(*(const half *) &hdr.x);
    const float dmin = __half2float(*((const half *) &hdr.x + 1));
    g256_row r;
    const uint4 q0 = *(const uint4 *) (blk + 16 + 32*c);
    const uint4 q1 = *(const uint4 *) (blk + 32 + 32*c);
    r.w[0] = q0.x; r.w[1] = q0.y; r.w[2] = q0.z; r.w[3] = q0.w;
    r.w[4] = q1.x; r.w[5] = q1.y; r.w[6] = q1.z; r.w[7] = q1.w;
    r.a  = d    * float(hdr.y & 0x3F); // scales[0]
    r.b  = dmin * float(hdr.z & 0x3F); // scales[4]
    return r;
}

#define GGML_CUDA_G256_BLOCK_BYTES 144

// A warp computes NA tiles of 16 rows x (8*NB) columns. WI x WJ warps per CUDA block.
// has_fusion: rows 0-7 of a tile are up weights and rows 8-15 are gate weights, the GLU of the two is written.
template <int NA, int NB, int WI, int WJ, bool has_fusion, typename dst_t>
static __launch_bounds__(WI*WJ*32, 1) __global__ void g256_mul_mat(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ qb, const float2 * __restrict__ ds,
        dst_t * __restrict__ dst, const int nblocks, const int nrows, const int ncols,
        const int64_t stride_row_x, const int64_t stride_col_dst, const ggml_glu_op glu_op, const float glu_limit) {
#if __CUDA_ARCH__ < 800
    NO_DEVICE_CODE;
#else
    constexpr int rows_per_tile = has_fusion ? 8 : 16;
    constexpr int I = WI*NA*rows_per_tile;
    constexpr int J = WJ*NB*GGML_CUDA_G256_COLS;

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int r = lane >> 2; // row of a0 / c0 in the tile
    const int c = lane & 3;  // k slot of the A fragment, column pair of the C fragment
    const int wi = warp % WI;
    const int wj = warp / WI;

    const int i0 = blockIdx.y*I + wi*NA*rows_per_tile;
    const int cb0 = blockIdx.x*(J/GGML_CUDA_G256_COLS) + wj*NB; // first group of 8 columns of this warp

    int64_t off[NA][2];
#pragma unroll
    for (int na = 0; na < NA; ++na) {
        const int i = i0 + na*rows_per_tile + r;
        off[na][0] = int64_t(min(i, nrows - 1)) * stride_row_x;
        off[na][1] = has_fusion ? off[na][0] : int64_t(min(i + 8, nrows - 1)) * stride_row_x;
    }
    const char * x_second = has_fusion ? x_gate : x;

    float f[NA][NB][4] = {};

    g256_row next[NA][2];
#pragma unroll
    for (int na = 0; na < NA; ++na) {
        next[na][0] = g256_load_row(x,        off[na][0], c);
        next[na][1] = g256_load_row(x_second, off[na][1], c);
    }

    const int64_t qb_stride = int64_t(nblocks) * (GGML_CUDA_G256_COLS*GGML_CUDA_G256_INTS_PER_COL_BLOCK);
    const int64_t ds_stride = int64_t(nblocks) * GGML_CUDA_G256_COLS;

    for (int g = 0; g < nblocks; ++g) {
        g256_row cur[NA][2];
#pragma unroll
        for (int na = 0; na < NA; ++na) {
            cur[na][0] = next[na][0];
            cur[na][1] = next[na][1];
        }
        // load the next block early to hide the latency
        if (g + 1 < nblocks) {
            const int64_t o = int64_t(g + 1) * GGML_CUDA_G256_BLOCK_BYTES;
#pragma unroll
            for (int na = 0; na < NA; ++na) {
                next[na][0] = g256_load_row(x,        off[na][0] + o, c);
                next[na][1] = g256_load_row(x_second, off[na][1] + o, c);
            }
        }

        int C[NA][NB][4] = {};

        const int * qbg = qb + cb0*qb_stride + g*(GGML_CUDA_G256_COLS*GGML_CUDA_G256_INTS_PER_COL_BLOCK) + lane*2;

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            int2 B[NB];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                B[nb] = *(const int2 *) (qbg + nb*qb_stride + s*64);
            }
#pragma unroll
            for (int na = 0; na < NA; ++na) {
                const uint32_t w0 = cur[na][0].w[s];
                const uint32_t w1 = cur[na][1].w[s];
                const uint32_t a0 =  w0       & 0x0F0F0F0F;
                const uint32_t a1 =  w1       & 0x0F0F0F0F;
                const uint32_t a2 = (w0 >> 4) & 0x0F0F0F0F;
                const uint32_t a3 = (w1 >> 4) & 0x0F0F0F0F;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    g256_mma(C[na][nb], a0, a1, a2, a3, B[nb]);
                }
            }
        }

#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const float4 s01 = *(const float4 *) (ds + (cb0 + nb)*ds_stride + g*GGML_CUDA_G256_COLS + 2*c);
#pragma unroll
            for (int na = 0; na < NA; ++na) {
                const float a0 = cur[na][0].a, b0 = cur[na][0].b;
                const float a1 = cur[na][1].a, b1 = cur[na][1].b;
                f[na][nb][0] += fmaf(a0*s01.x, float(C[na][nb][0]), -b0*s01.y);
                f[na][nb][1] += fmaf(a0*s01.z, float(C[na][nb][1]), -b0*s01.w);
                f[na][nb][2] += fmaf(a1*s01.x, float(C[na][nb][2]), -b1*s01.y);
                f[na][nb][3] += fmaf(a1*s01.z, float(C[na][nb][3]), -b1*s01.w);
            }
        }
    }

#pragma unroll
    for (int na = 0; na < NA; ++na) {
        const int i = i0 + na*rows_per_tile + r;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int j = (cb0 + nb)*GGML_CUDA_G256_COLS + 2*c;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                if (j + l >= ncols) {
                    continue;
                }
                dst_t * col = dst + (j + l)*stride_col_dst;
                if constexpr (has_fusion) {
                    if (i < nrows) {
                        col[i] = ggml_cuda_cast<dst_t>(ggml_cuda_op_glu_single(glu_op, f[na][nb][2 + l], f[na][nb][l], glu_limit));
                    }
                } else {
                    GGML_UNUSED_VARS(glu_op, glu_limit);
                    if (i < nrows) {
                        col[i] = ggml_cuda_cast<dst_t>(f[na][nb][l]);
                    }
                    if (i + 8 < nrows) {
                        col[i + 8] = ggml_cuda_cast<dst_t>(f[na][nb][2 + l]);
                    }
                }
            }
        }
    }
#endif // __CUDA_ARCH__ < 800
}
