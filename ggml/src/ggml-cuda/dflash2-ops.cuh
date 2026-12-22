#pragma once

// Fused DFlash2 dynamic grouped causal convolution and selector lattice ops for CUDA.
// Vectorized BF16 uint2 unpacking in k_dflash2_selector adapted from Strata
// (MIT License, Copyright (c) Strata contributors;
//  source: https://github.com/Niko1221/Strata : engine/src/glimmer/glimmer_kernels.cuh:5978-6000).

#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

// -----------------------------------------------------------------------------
// ggml_internal_dflash2_conv
//   src[0]: hidden  F32 [hidden_size, n_tokens]
//   src[1]: dynamic F32 [2 * kernel_size * n_groups, n_tokens]
//   src[2]: base    F32 [hidden_size, kernel_size, 2]
//   dst:    out     F32 [hidden_size, n_tokens]
//   op_params[GGML_INTERNAL_OP_PARAMS + 0..3]: { side, block_size, kernel_size, group_size }
// -----------------------------------------------------------------------------

static __global__ void k_dflash2_conv_f32(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base,
              float * __restrict__ dst,
        const int hidden_size,
        const int n_tokens,
        const int block_size,
        const int kernel_size,
        const int group_size,
        const int side) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= hidden_size || t >= n_tokens) {
        return;
    }

    const int n_groups = hidden_size / group_size;
    const int g        = c / group_size;
    const int blk_pos  = t % block_size;

    const float * dyn_t  = dynamic + (size_t) t * (size_t) (2 * kernel_size * n_groups)
                                   + (size_t) side * (size_t) (kernel_size * n_groups);
    const float * base_s = base    + (size_t) side * (size_t) (kernel_size * hidden_size);

    float acc = (__ldg(base_s + c) + __ldg(dyn_t + g)) * hidden[(size_t) t * hidden_size + c];
    for (int tap = 1; tap < kernel_size; ++tap) {
        if (blk_pos >= tap) {
            const float w = __ldg(base_s + (size_t) tap * hidden_size + c)
                          + __ldg(dyn_t  + (size_t) tap * n_groups    + g);
            acc = fmaf(w, hidden[(size_t) (t - tap) * hidden_size + c], acc);
        }
    }
    dst[(size_t) t * hidden_size + c] = acc;
}

static bool ggml_cuda_internal_dflash2_conv_supported(const ggml_tensor * op) {
    const ggml_tensor * hidden  = op->src[0];
    const ggml_tensor * dynamic = op->src[1];
    const ggml_tensor * base    = op->src[2];
    return hidden != nullptr && dynamic != nullptr && base != nullptr &&
        hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 &&
        base->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(hidden) && ggml_is_contiguous(dynamic) &&
        ggml_is_contiguous(base) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    int32_t p[4];
    memcpy(p, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
    const int side        = p[0];
    const int block_size  = p[1];
    const int kernel_size = p[2];
    const int group_size  = p[3];

    const int hidden_size = (int) hidden->ne[0];
    const int n_tokens    = (int) hidden->ne[1];

    const dim3 block(256);
    const dim3 grid((hidden_size + 255) / 256, n_tokens);
    k_dflash2_conv_f32<<<grid, block, 0, ctx.stream()>>>(
        (const float *) hidden->data,
        (const float *) dynamic->data,
        (const float *) base->data,
        (float *) dst->data,
        hidden_size, n_tokens, block_size, kernel_size, group_size, side);
}

// -----------------------------------------------------------------------------
// ggml_internal_dflash2_selector
//   src[0]: candidates    I32 [top_k, n_tokens]
//   src[1]: unary         F32 [top_k, n_tokens]
//   src[2]: gate          F32 [rank, n_tokens]
//   src[3]: selector_prev BF16|F16|F32 [rank, n_vocab]
//   src[4]: selector_next BF16|F16|F32 [rank, n_vocab]
//   src[5]: tokens        I32 [n_tokens]
//   dst:    lattice       F32 [top_k + top_k*top_k, block_size * n_blocks]
//   op_params[GGML_INTERNAL_OP_PARAMS + 0..3]: { tokens_per_block, block_size, n_blocks, softcap_bits }
// -----------------------------------------------------------------------------

template <typename TWeight>
static __device__ __forceinline__ float dflash2_load_w(const TWeight * ptr, int idx);

template <>
__device__ __forceinline__ float dflash2_load_w<float>(const float * ptr, int idx) {
    return __ldg(ptr + idx);
}

template <>
__device__ __forceinline__ float dflash2_load_w<half>(const half * ptr, int idx) {
    return __half2float(__ldg(ptr + idx));
}

template <>
__device__ __forceinline__ float dflash2_load_w<nv_bfloat16>(const nv_bfloat16 * ptr, int idx) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t *>(ptr + idx));
    return __uint_as_float((uint32_t) bits << 16);
}

// Fast shared-memory kernel for top_k <= 16 and rank <= 256 (covers Muse-Glimmer-1.5: top_k=16, rank=256).
// Grid: (block_size, n_blocks), Block: 512 (16 warps).
template <typename TWeight>
static __global__ void __launch_bounds__(512) k_dflash2_selector_smem(
        const int32_t * __restrict__ candidates,
        const float   * __restrict__ unary,
        const float   * __restrict__ gate,
        const TWeight * __restrict__ sel_prev,
        const TWeight * __restrict__ sel_next,
        const int32_t * __restrict__ tokens,
              float   * __restrict__ dst,
        const int top_k,
        const int rank,
        const int n_vocab,
        const int tokens_per_block,
        const int block_size,
        const float softcap) {
    const int pos = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_used = top_k + top_k * top_k;
    float * out_row = dst + (size_t) (blk * block_size + pos) * row_used;

    if (pos == 0) {
        for (int i = tid; i < row_used; i += 512) {
            out_row[i] = 0.0f;
        }
        return;
    }

    __shared__ float   s_gate[256];
    __shared__ float   s_prev_gated[16][256];
    __shared__ float   s_succ[16][256];
    __shared__ float   s_unary[16];
    __shared__ int32_t s_pred_id[16];
    __shared__ int32_t s_succ_id[16];

    const int tok_cur  = blk * tokens_per_block + pos;
    const int tok_prev = blk * tokens_per_block + (pos - 1);
    const int n_pred   = (pos == 1) ? 1 : top_k;

    if (tid < rank) {
        s_gate[tid] = __ldg(gate + (size_t) tok_cur * rank + tid);
    }
    if (tid < top_k) {
        const int32_t sid = candidates[(size_t) tok_cur * top_k + tid];
        s_succ_id[tid] = (sid >= 0 && sid < n_vocab) ? sid : 0;
        s_unary[tid]   = unary[(size_t) tok_cur * top_k + tid];
        out_row[tid]   = (float) sid;
    }
    if (tid < n_pred) {
        const int32_t pid = (pos == 1)
            ? tokens[blk * tokens_per_block]
            : candidates[(size_t) tok_prev * top_k + tid];
        s_pred_id[tid] = (pid >= 0 && pid < n_vocab) ? pid : 0;
    }
    __syncthreads();

    // Load successor rows and gated predecessor rows into shared memory (16 warps -> 1 warp per row).
    if (warp < top_k) {
        const TWeight * s_row = sel_next + (size_t) s_succ_id[warp] * rank;
        if constexpr (std::is_same_v<TWeight, nv_bfloat16>) {
            const bool vec4 = ((rank & 3) == 0) && ((reinterpret_cast<uintptr_t>(sel_next) & 7u) == 0u);
            if (vec4) {
                const uint2 * s4 = reinterpret_cast<const uint2 *>(s_row);
                for (int k4 = lane; k4 < (rank >> 2); k4 += 32) {
                    const uint2 sv = __ldg(s4 + k4);
                    const int k = k4 << 2;
                    s_succ[warp][k + 0] = __uint_as_float((sv.x & 0xFFFFu) << 16);
                    s_succ[warp][k + 1] = __uint_as_float(sv.x & 0xFFFF0000u);
                    s_succ[warp][k + 2] = __uint_as_float((sv.y & 0xFFFFu) << 16);
                    s_succ[warp][k + 3] = __uint_as_float(sv.y & 0xFFFF0000u);
                }
            } else {
                for (int k = lane; k < rank; k += 32) {
                    s_succ[warp][k] = dflash2_load_w(s_row, k);
                }
            }
        } else {
            for (int k = lane; k < rank; k += 32) {
                s_succ[warp][k] = dflash2_load_w(s_row, k);
            }
        }
    }

    if (warp < n_pred) {
        const TWeight * p_row = sel_prev + (size_t) s_pred_id[warp] * rank;
        if constexpr (std::is_same_v<TWeight, nv_bfloat16>) {
            const bool vec4 = ((rank & 3) == 0) && ((reinterpret_cast<uintptr_t>(sel_prev) & 7u) == 0u);
            if (vec4) {
                const uint2 * p4 = reinterpret_cast<const uint2 *>(p_row);
                for (int k4 = lane; k4 < (rank >> 2); k4 += 32) {
                    const uint2 pv = __ldg(p4 + k4);
                    const int k = k4 << 2;
                    s_prev_gated[warp][k + 0] = __uint_as_float((pv.x & 0xFFFFu) << 16) * s_gate[k + 0];
                    s_prev_gated[warp][k + 1] = __uint_as_float(pv.x & 0xFFFF0000u)      * s_gate[k + 1];
                    s_prev_gated[warp][k + 2] = __uint_as_float((pv.y & 0xFFFFu) << 16) * s_gate[k + 2];
                    s_prev_gated[warp][k + 3] = __uint_as_float(pv.y & 0xFFFF0000u)      * s_gate[k + 3];
                }
            } else {
                for (int k = lane; k < rank; k += 32) {
                    s_prev_gated[warp][k] = dflash2_load_w(p_row, k) * s_gate[k];
                }
            }
        } else {
            for (int k = lane; k < rank; k += 32) {
                s_prev_gated[warp][k] = dflash2_load_w(p_row, k) * s_gate[k];
            }
        }
    }
    __syncthreads();

    // Warp q computes dot(prev_gated[p], succ[q]) + unary[q] for all p in [0, n_pred).
    if (warp < top_k) {
        const int q = warp;
        const float u = s_unary[q];
        for (int p = 0; p < n_pred; ++p) {
            float sum = 0.0f;
            for (int k = lane; k < rank; k += 32) {
                sum = fmaf(s_prev_gated[p][k], s_succ[q][k], sum);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, d);
            }
            if (lane == 0) {
                float sc = sum + u;
                if (softcap > 0.0f) {
                    sc = softcap * tanhf(sc / softcap);
                }
                if (n_pred == 1) {
                    for (int pb = 0; pb < top_k; ++pb) {
                        out_row[top_k + pb * top_k + q] = sc;
                    }
                } else {
                    out_row[top_k + p * top_k + q] = sc;
                }
            }
        }
    }
}

// Generic fallback kernel for arbitrary top_k / rank.
// Grid: (top_k, block_size, n_blocks), Block: 32 (1 warp per (q, pos, blk)).
template <typename TWeight>
static __global__ void k_dflash2_selector_generic(
        const int32_t * __restrict__ candidates,
        const float   * __restrict__ unary,
        const float   * __restrict__ gate,
        const TWeight * __restrict__ sel_prev,
        const TWeight * __restrict__ sel_next,
        const int32_t * __restrict__ tokens,
              float   * __restrict__ dst,
        const int top_k,
        const int rank,
        const int n_vocab,
        const int tokens_per_block,
        const int block_size,
        const float softcap) {
    const int q    = blockIdx.x;
    const int pos  = blockIdx.y;
    const int blk  = blockIdx.z;
    const int lane = threadIdx.x;

    const int row_used = top_k + top_k * top_k;
    float * out_row = dst + (size_t) (blk * block_size + pos) * row_used;

    if (pos == 0) {
        if (q == 0) {
            for (int i = lane; i < row_used; i += 32) {
                out_row[i] = 0.0f;
            }
        }
        return;
    }

    const int tok_cur  = blk * tokens_per_block + pos;
    const int tok_prev = blk * tokens_per_block + (pos - 1);
    const int32_t sid_raw = candidates[(size_t) tok_cur * top_k + q];
    const int32_t sid     = (sid_raw >= 0 && sid_raw < n_vocab) ? sid_raw : 0;
    const float u         = unary[(size_t) tok_cur * top_k + q];
    if (lane == 0) {
        out_row[q] = (float) sid_raw;
    }

    const int n_pred = (pos == 1) ? 1 : top_k;
    const TWeight * s_row = sel_next + (size_t) sid * rank;
    const float   * g_row = gate     + (size_t) tok_cur * rank;

    for (int p = 0; p < n_pred; ++p) {
        const int32_t pid_raw = (pos == 1)
            ? tokens[blk * tokens_per_block]
            : candidates[(size_t) tok_prev * top_k + p];
        const int32_t pid = (pid_raw >= 0 && pid_raw < n_vocab) ? pid_raw : 0;
        const TWeight * p_row = sel_prev + (size_t) pid * rank;

        float sum = 0.0f;
        for (int k = lane; k < rank; k += 32) {
            const float a = dflash2_load_w(p_row, k) * __ldg(g_row + k);
            sum = fmaf(a, dflash2_load_w(s_row, k), sum);
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, d);
        }
        if (lane == 0) {
            float sc = sum + u;
            if (softcap > 0.0f) {
                sc = softcap * tanhf(sc / softcap);
            }
            if (n_pred == 1) {
                for (int pb = 0; pb < top_k; ++pb) {
                    out_row[top_k + pb * top_k + q] = sc;
                }
            } else {
                out_row[top_k + p * top_k + q] = sc;
            }
        }
    }
}

static bool ggml_cuda_internal_dflash2_selector_supported(const ggml_tensor * op) {
    const ggml_tensor * cand = op->src[0];
    const ggml_tensor * unar = op->src[1];
    const ggml_tensor * gate = op->src[2];
    const ggml_tensor * prev = op->src[3];
    const ggml_tensor * next = op->src[4];
    const ggml_tensor * toks = op->src[5];
    if (!cand || !unar || !gate || !prev || !next || !toks) {
        return false;
    }
    const bool w_ok = prev->type == next->type &&
        (prev->type == GGML_TYPE_BF16 || prev->type == GGML_TYPE_F16 || prev->type == GGML_TYPE_F32);
    return w_ok &&
        cand->type == GGML_TYPE_I32 && unar->type == GGML_TYPE_F32 &&
        gate->type == GGML_TYPE_F32 && toks->type == GGML_TYPE_I32 &&
        op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(cand) && ggml_is_contiguous(unar) &&
        ggml_is_contiguous(gate) && ggml_is_contiguous(prev) &&
        ggml_is_contiguous(next) && ggml_is_contiguous(toks) &&
        ggml_is_contiguous(op);
}

template <typename TWeight>
static void ggml_cuda_dflash2_selector_dispatch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cand,
        const ggml_tensor * unar,
        const ggml_tensor * gate,
        const ggml_tensor * prev,
        const ggml_tensor * next,
        const ggml_tensor * toks,
        ggml_tensor * dst,
        int tokens_per_block,
        int block_size,
        int n_blocks,
        float softcap) {
    const int top_k   = (int) cand->ne[0];
    const int rank    = (int) gate->ne[0];
    const int n_vocab = (int) prev->ne[1];

    if (top_k <= 16 && rank <= 256) {
        const dim3 grid(block_size, n_blocks);
        const dim3 block(512);
        k_dflash2_selector_smem<TWeight><<<grid, block, 0, ctx.stream()>>>(
            (const int32_t *) cand->data,
            (const float *)   unar->data,
            (const float *)   gate->data,
            (const TWeight *) prev->data,
            (const TWeight *) next->data,
            (const int32_t *) toks->data,
            (float *)         dst->data,
            top_k, rank, n_vocab, tokens_per_block, block_size, softcap);
    } else {
        const dim3 grid(top_k, block_size, n_blocks);
        const dim3 block(32);
        k_dflash2_selector_generic<TWeight><<<grid, block, 0, ctx.stream()>>>(
            (const int32_t *) cand->data,
            (const float *)   unar->data,
            (const float *)   gate->data,
            (const TWeight *) prev->data,
            (const TWeight *) next->data,
            (const int32_t *) toks->data,
            (float *)         dst->data,
            top_k, rank, n_vocab, tokens_per_block, block_size, softcap);
    }
}

static void ggml_cuda_internal_dflash2_selector(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cand = dst->src[0];
    const ggml_tensor * unar = dst->src[1];
    const ggml_tensor * gate = dst->src[2];
    const ggml_tensor * prev = dst->src[3];
    const ggml_tensor * next = dst->src[4];
    const ggml_tensor * toks = dst->src[5];

    int32_t p[4];
    memcpy(p, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
    const int tokens_per_block = p[0];
    const int block_size       = p[1];
    const int n_blocks         = p[2];
    float softcap = 0.0f;
    memcpy(&softcap, &p[3], sizeof(float));

    switch (prev->type) {
        case GGML_TYPE_BF16:
            ggml_cuda_dflash2_selector_dispatch<nv_bfloat16>(ctx, cand, unar, gate, prev, next, toks, dst, tokens_per_block, block_size, n_blocks, softcap);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_dflash2_selector_dispatch<half>(ctx, cand, unar, gate, prev, next, toks, dst, tokens_per_block, block_size, n_blocks, softcap);
            break;
        case GGML_TYPE_F32:
            ggml_cuda_dflash2_selector_dispatch<float>(ctx, cand, unar, gate, prev, next, toks, dst, tokens_per_block, block_size, n_blocks, softcap);
            break;
        default:
            GGML_ABORT("ggml_cuda_internal_dflash2_selector: unsupported weight type %s", ggml_type_name(prev->type));
    }
}
