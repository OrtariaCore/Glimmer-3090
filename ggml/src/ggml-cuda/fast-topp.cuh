#pragma once

// Exact GPU top-p candidate extraction for large vocabularies.
// Keeps up to K_MAX = 256 candidates per row in [514, n_rows] F32 output.

#include "common-context.cuh"

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

static constexpr int GGML_FAST_TOPP_K_MAX      = 256;
static constexpr int GGML_FAST_TOPP_STRIDE     = 2 + 2 * GGML_FAST_TOPP_K_MAX; // 514
static constexpr int GGML_FAST_TOPP_CAP        = 512;
static constexpr int GGML_FAST_TOPP_BLOCK_SIZE = 256;

static __device__ __forceinline__ bool fast_topp_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ float fast_topp_warp_max(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, d);
        if (o > v) {
            v = o;
        }
    }
    return v;
}

static __device__ __forceinline__ double fast_topp_warp_sum(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

static __global__ void __launch_bounds__(GGML_FAST_TOPP_BLOCK_SIZE) k_fast_topp_f32(
        const float * __restrict__ logits,
              float * __restrict__ dst,
        const int V,
        const float temp,
        const float top_p,
        const int32_t min_keep) {
    const int row_idx = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const float * row = logits + (size_t) row_idx * (size_t) V;
    float       * out = dst    + (size_t) row_idx * (size_t) GGML_FAST_TOPP_STRIDE;

    if (V <= 0 || V > 1000000 || temp != 1.0f || !(top_p > 0.0f) || !(top_p < 1.0f)) {
        if (tid == 0) {
            out[0] = 0.0f;
            out[1] = 1.0f;
        }
        return;
    }

    __shared__ float   s_warp[8];
    __shared__ double  s_dsum[8];
    __shared__ float   s_max;
    __shared__ double  s_sum_exp;
    __shared__ double  s_err[8];
    __shared__ int32_t s_count;
    __shared__ int32_t s_bad;
    __shared__ int32_t s_n_kept;
    __shared__ float   s_val[GGML_FAST_TOPP_CAP];
    __shared__ int32_t s_id[GGML_FAST_TOPP_CAP];
    __shared__ float   s_prob[GGML_FAST_TOPP_K_MAX];

    if (tid == 0) {
        s_count  = 0;
        s_bad    = 0;
        s_n_kept = 0;
    }

    // Step 1: block max in FP32
    float local_max = -INFINITY;
    int32_t local_bad = 0;
    for (int i = tid; i < V; i += GGML_FAST_TOPP_BLOCK_SIZE) {
        const float raw = __ldg(row + i);
        const float v   = (temp == 1.0f) ? raw : (raw / temp);
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            local_bad = 1;
        } else if (v > local_max) {
            local_max = v;
        }
    }
    local_max = fast_topp_warp_max(local_max);
    if (lane == 0) {
        s_warp[warp] = local_max;
    }
    if (local_bad) {
        atomicExch(&s_bad, 1);
    }
    __syncthreads();

    if (warp == 0) {
        float wmax = (lane < 8) ? s_warp[lane] : -INFINITY;
        wmax = fast_topp_warp_max(wmax);
        if (lane == 0) {
            s_max = wmax;
        }
    }
    __syncthreads();

    const float max_l = s_max;
    if (s_bad || !isfinite(max_l)) {
        if (tid == 0) {
            out[0] = 0.0f;
            out[1] = 1.0f;
        }
        return;
    }

    // Step 2: exact FP64 sum_exp + pass 1 candidate collection (thresh = -10.5)
    constexpr float thresh1 = -10.5f;
    constexpr float thresh2 = -6.0f;

    double local_sum = 0.0;
    double local_err = 0.0;
    for (int i = tid; i < V; i += GGML_FAST_TOPP_BLOCK_SIZE) {
        const float raw = __ldg(row + i);
        const float v   = (temp == 1.0f) ? raw : (raw / temp);
        const float scaled_l = v - max_l;
        const double weight = exp((double) scaled_l);
        local_sum += weight;
        // A host float addition loses at most the smaller of the addend and half an ulp.
        local_err += fmin(weight, 0.5 * FLT_EPSILON);
        if (scaled_l >= thresh1) {
            const int idx = atomicAdd(&s_count, 1);
            if (idx < GGML_FAST_TOPP_CAP) {
                s_val[idx] = scaled_l;
                s_id[idx]  = i;
            }
        }
    }
    local_sum = fast_topp_warp_sum(local_sum);
    local_err = fast_topp_warp_sum(local_err);
    if (lane == 0) {
        s_dsum[warp] = local_sum;
        s_err[warp] = local_err;
    }
    __syncthreads();

    if (warp == 0) {
        double wsum = (lane < 8) ? s_dsum[lane] : 0.0;
        double err = (lane < 8) ? s_err[lane] : 0.0;
        wsum = fast_topp_warp_sum(wsum);
        err = fast_topp_warp_sum(err);
        if (lane == 0) {
            s_sum_exp = wsum;
            s_err[0] = err;
        }
    }
    __syncthreads();

    const double sum_exp = s_sum_exp;
    if (!isfinite(sum_exp) || sum_exp <= 0.0) {
        if (tid == 0) {
            out[0] = 0.0f;
            out[1] = 1.0f;
        }
        return;
    }

    // Step 3: retry with tighter threshold if pass 1 overflowed shared buffer
    int32_t count = s_count;
    if (count > GGML_FAST_TOPP_CAP) {
        __syncthreads();
        if (tid == 0) {
            s_count = 0;
        }
        __syncthreads();
        for (int i = tid; i < V; i += GGML_FAST_TOPP_BLOCK_SIZE) {
            const float raw = __ldg(row + i);
            const float v   = (temp == 1.0f) ? raw : (raw / temp);
            const float scaled_l = v - max_l;
            if (scaled_l >= thresh2) {
                const int idx = atomicAdd(&s_count, 1);
                if (idx < GGML_FAST_TOPP_CAP) {
                    s_val[idx] = scaled_l;
                    s_id[idx]  = i;
                }
            }
        }
        __syncthreads();
        count = s_count;
    }

    if (count <= 0 || count > GGML_FAST_TOPP_CAP) {
        if (tid == 0) {
            out[0] = 0.0f;
            out[1] = 1.0f;
        }
        return;
    }

    // Step 4: bitonic sort descending by scaled_l, ascending by id on tie
    if (count > 1) {
        int m = 2;
        while (m < count) {
            m <<= 1;
        }
        for (int idx = count + tid; idx < m; idx += GGML_FAST_TOPP_BLOCK_SIZE) {
            s_val[idx] = -INFINITY;
            s_id[idx]  = INT32_MAX;
        }
        __syncthreads();

        const int half_m = m >> 1;
        for (int k = 2; k <= m; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                if (tid < half_m) {
                    const int pos = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
                    const int ixj = pos | j;
                    const bool dir = ((pos & k) == 0);
                    const float   va = s_val[pos];
                    const float   vb = s_val[ixj];
                    const int32_t ia = s_id[pos];
                    const int32_t ib = s_id[ixj];
                    const bool a_better = fast_topp_better(va, ia, vb, ib);
                    if (dir ? !a_better : a_better) {
                        s_val[pos] = vb;
                        s_val[ixj] = va;
                        s_id[pos]  = ib;
                        s_id[ixj]  = ia;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Step 5: compute candidate probs in parallel, then prefix sum to find exact top_p cutoff
    const int limit = (count < GGML_FAST_TOPP_K_MAX) ? count : GGML_FAST_TOPP_K_MAX;
    if (tid < limit) {
        s_prob[tid] = (float) (exp((double) s_val[tid]) / sum_exp);
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t mk = (min_keep > 1) ? min_keep : 1;
        // Relative error bound for the host sum (sum >= 1, V * 2^-24 < 0.06), expf and prefix rounding.
        const double margin = 1.2 * s_err[0] + (limit + 8) * FLT_EPSILON;
        float cum_p = 0.0f;
        int32_t n_kept = 0;
        for (int k = 0; k < limit; ++k) {
            // The host partial sort has no token ID tie-breaker.
            if (k + 1 < count && s_val[k] == s_val[k + 1]) {
                break;
            }
            cum_p += s_prob[k];
            if (k + 1 >= mk && fabs((double) cum_p - top_p) <= margin) {
                break;
            }
            if (cum_p >= top_p && (k + 1) >= mk) {
                n_kept = k + 1;
                break;
            }
        }
        s_n_kept = n_kept;
        if (n_kept > 0) {
            out[0] = (float) n_kept;
            out[1] = 0.0f;
        } else {
            out[0] = 0.0f;
            out[1] = 1.0f;
        }
    }
    __syncthreads();

    const int32_t n_kept = s_n_kept;
    if (n_kept > 0 && tid < n_kept) {
        out[2 + 2 * tid]     = __uint_as_float((uint32_t) s_id[tid]);
        out[2 + 2 * tid + 1] = s_val[tid];
    }
}

static bool ggml_cuda_internal_fast_topp_supported(const ggml_tensor * op) {
    const ggml_tensor * logits = op->src[0];
    return logits != nullptr &&
        logits->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        logits->ne[2] == 1 && logits->ne[3] == 1 &&
        op->ne[0] == GGML_FAST_TOPP_STRIDE && op->ne[1] == logits->ne[1] &&
        op->ne[2] == 1 && op->ne[3] == 1 &&
        ggml_is_contiguous(logits) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_fast_topp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];

    struct {
        float   temp;
        float   top_p;
        int32_t min_keep;
    } p;
    memcpy(&p, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));

    const int V      = (int) logits->ne[0];
    const int n_rows = (int) logits->ne[1];
    if (n_rows <= 0) {
        return;
    }

    const dim3 block(GGML_FAST_TOPP_BLOCK_SIZE);
    const dim3 grid(n_rows);
    k_fast_topp_f32<<<grid, block, 0, ctx.stream()>>>(
        (const float *) logits->data,
        (float *) dst->data,
        V, p.temp, p.top_p, p.min_keep);
}
