#include "fattn.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "ggml-impl.h"

#include <cstdint>
#include <type_traits>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_flash_attn_ext_int8_supported(int /*cc*/, const ggml_tensor * /*dst*/) {
    return false;
}

size_t ggml_cuda_flash_attn_ext_int8_get_alloc_size(const ggml_tensor * /*dst*/) {
    GGML_ABORT("not supported");
}

void ggml_cuda_flash_attn_ext_int8(ggml_backend_cuda_context & /*ctx*/, ggml_tensor * /*dst*/) {
    GGML_ABORT("not supported");
}

#else

// INT8 dense causal attention for GA10x: D = 128, 16 Q heads per KV head, one scale per vector.
// score = Q (s8) x K^T (s8), softmax in FP32, P (u8) x V (s8). One warp = one query x 16 heads.

#define FA8_TILE    64           // keys per tile
#define FA8_WARPS   4
#define FA8_MAGIC   12582912.0f   // 1.5*2^23: an int in +-2^22 added to its bits is the float value MAGIC + int
#define FA8_IMAGIC  0x4B400000
#define FA8_LOG2E   1.4426950408889634f

// K8, V8: per KV head, per tile of T keys, MMA B fragments in reading order:
//   K8[tile][g < T/8][s < 4]   [lane][2]: key = 16*(g/2) + 4*(r/2) + 2*(g%2) + r%2, dims 32*s + 16*b + 4*c ..+3
//   V8[tile][g < 16][s < T/32] [lane][2]: dim = 8*g + r,                           keys 32*s + 16*b + 4*c ..+3
// with lane = 4*r + c. The key order gives to thread c the keys 4c..4c+3 of each group of 16, on both products.

// 256 threads: 32 keys of one KV head, K (is_v = 0) or V.
template <bool is_v>
static __global__ void fa8_prepare(const char * __restrict__ src, uint32_t * __restrict__ dst, float * __restrict__ scales,
        const int64_t nb_key, const int64_t nb_head, const int n, const int64_t dst_stride, const int64_t sc_stride, const float mul) {
    constexpr int T = FA8_TILE;
    __shared__ uint32_t tmp[32][33];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int hkv = blockIdx.y;
    const int k0 = blockIdx.x*32;
    dst    += hkv*dst_stride;
    scales += hkv*sc_stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kl = warp + 8*i, key = k0 + kl;
        float x[4] = {0, 0, 0, 0};
        if (key < n) {
            const uint32_t * blk = (const uint32_t *) (src + key*nb_key + hkv*nb_head) + 5*(lane/8);
            const uint32_t hdr = blk[0];
            const float d = __half2float(*(const half *) &hdr), m = __half2float(*((const half *) &hdr + 1));
            const uint32_t w = blk[1 + lane%4] >> (lane%8 >= 4 ? 4 : 0);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                x[u] = d*float((w >> (8*u)) & 15) + m;
            }
        }
        float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        }
        const float s = a/127.0f, inv = a > 0.0f ? 127.0f/a : 0.0f;
        uint32_t p = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            p |= (uint32_t(max(-127, min(127, __float2int_rn(x[u]*inv)))) & 0xFF) << (8*u);
        }
        if (lane == 0) {
            scales[key] = s*mul;
        }
        if (is_v) {
            tmp[kl][lane] = p;
        } else {
            const int kt = key % T, q = kt % 16;
            const int g = 2*(kt/16) + (q%4)/2, r = 2*(q/4) + q%2;
            dst[int64_t(key/T)*(T*32) + ((g*4 + lane/8)*32 + 4*r + lane%4)*2 + (lane%8)/4] = p;
        }
    }
    if (is_v) {
        __syncthreads();
        // 16 bytes per thread: lanes 2*x and 2*x + 1 of fragment g
        const int g = threadIdx.x / 16, l0 = (threadIdx.x % 16)*2;
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int l = l0 + i/2, b = i%2, dim = 8*g + l/4, k = 16*b + 4*(l%4);
            o[i] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[i] |= ((tmp[k + j][dim/4] >> (8*(dim%4))) & 0xFF) << (8*j);
            }
        }
        const int s = (k0 % T)/32;
        *(uint4 *) (dst + int64_t(k0/T)*(T*32) + ((g*(T/32) + s)*32 + l0)*2) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

template <bool us>
static __device__ __forceinline__ void fa8_mma(int (&d)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint2 b, const bool first) {
#if __CUDA_ARCH__ >= 800
    const int m = FA8_IMAGIC;
#define FA8_MMA(ty, c0, c1, c2, c3) \
    asm("mma.sync.aligned.m16n8k32.row.col.s32." ty ".s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};" \
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(c0), "r"(c1), "r"(c2), "r"(c3))
    if (us) {
        if (first) { FA8_MMA("u8", m, m, m, m); } else { FA8_MMA("u8", d[0], d[1], d[2], d[3]); }
    } else {
        if (first) { FA8_MMA("s8", m, m, m, m); } else { FA8_MMA("s8", d[0], d[1], d[2], d[3]); }
    }
#undef FA8_MMA
#else
    GGML_UNUSED_VARS(d, a0, a1, a2, a3, b, first);
#endif // __CUDA_ARCH__ >= 800
}

static __device__ __forceinline__ float fa8_ex2(const float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ float fa8_rcp(const float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ float fa8_fma(const float a, const float b, const float c) {
    float y;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c));
    return y;
}

static constexpr float fa8_dither(const int i) { // frac((i + 0.5)*phi) on 7 bits, below 1 - 1/128
    return 32768.0f + float(int(((i + 0.5)*0.6180339887498949 - int((i + 0.5)*0.6180339887498949))*127.0))/128.0f;
}

template <int I> struct fa8_u { static constexpr float v = fa8_dither(I); };

// Grid x: query groups, then KV heads, then splits. W warps per block, no communication between warps.
__launch_bounds__(FA8_WARPS*32, 8/FA8_WARPS) static __global__ void fa8_attention(
        const char * __restrict__ Q, const uint32_t * __restrict__ K8, const uint32_t * __restrict__ V8,
        const float * __restrict__ SK, const float * __restrict__ SV, float * __restrict__ parts, float2 * __restrict__ meta,
        const int64_t nb_q, const int64_t nb_h, const int n, const int nq, const int32_t * __restrict__ n_past, const int nsplit,
        const int64_t stride8, const int64_t stride_s) {
    constexpr int T = FA8_TILE, W = FA8_WARPS, F = T/8, H = T/16, KS = T/32;
    const int nqg = (nq + W - 1)/W;
    const int hkv = (blockIdx.x/nqg) % 2, split = blockIdx.x/(2*nqg);
    const int q = (blockIdx.x % nqg)*W + threadIdx.x/32;
    if (q >= nq) {
        return;
    }
    const int lane = threadIdx.x % 32, r = lane/4, c = lane%4;

    // Q fragments: words of rows r and r + 8
    uint32_t qw[4][4];
    float sq[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const float * src = (const float *) (Q + q*nb_q + (16*hkv + r + 8*a)*nb_h) + 4*c;
        float4 x[8];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = *(const float4 *) (src + 16*i);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(x[i].x), fabsf(x[i].y)), fmaxf(fabsf(x[i].z), fabsf(x[i].w))));
        }
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 2));
        const bool ok = m > 1e-30f;
        const float inv = ok ? 127.0f/m : 0.0f;
        sq[a] = ok ? m/127.0f : 1.0f; // not 0, it also multiplies the -INFINITY of the masked keys
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v0 = __float2int_rn(x[i].x*inv), v1 = __float2int_rn(x[i].y*inv), v2 = __float2int_rn(x[i].z*inv), v3 = __float2int_rn(x[i].w*inv);
            qw[i/2][a + 2*(i%2)] = (v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) | (uint32_t(v3) << 24);
        }
    }

    const int past = *n_past;
    const int nv = min(n, past + q + 1); // cells that this query sees
    const int nt = (min(n, past + nq) + T - 1)/T; // the same split bounds for all queries
    const int t0 = int64_t(nt)*split/nsplit, t1 = int64_t(nt)*(split + 1)/nsplit;

    float m[2] = {-1e30f, -1e30f}, l[2] = {0, 0};
    float O[16][4] = {};

    const uint2 * k8 = (const uint2 *) (K8 + hkv*stride8) + lane + int64_t(t0)*(T*16);
    const uint2 * v8 = (const uint2 *) (V8 + hkv*stride8) + lane + int64_t(t0)*(T*16);
    const float4 * sk = (const float4 *) (SK + hkv*stride_s) + c + int64_t(t0)*(T/4);
    const float4 * sv = (const float4 *) (SV + hkv*stride_s) + c + int64_t(t0)*(T/4);

    // tail: the tile holds keys after the query
    const auto process_tile = [&](const int t, const auto tail) {
        int X[F][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int g = 0; g < F; ++g) {
                fa8_mma<false>(X[g], qw[s][0], qw[s][1], qw[s][2], qw[s][3], k8[(g*4 + s)*32], s == 0);
            }
        }

        float y[2][H][4];
        float mt[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float4 s4 = sk[h*4];
            const float s_[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float o = -FA8_MAGIC*s_[i]; // rounding error below one unit of the INT32 score
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    y[a][h][i] = fa8_fma(__int_as_float(X[2*h + i/2][2*a + i%2]), s_[i], o);
                }
            }
        }
        if constexpr (decltype(tail)::value) {
#pragma unroll
            for (int h = 0; h < H; ++h) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (t*T + 16*h + 4*c + i >= nv) {
                        y[0][h][i] = y[1][h][i] = -INFINITY;
                    }
                }
            }
        }
#pragma unroll
        for (int a = 0; a < 2; ++a) {
#pragma unroll
            for (int h = 0; h < H; ++h) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mt[a] = fmaxf(mt[a], y[a][h][i]);
                }
            }
            mt[a] = fmaxf(mt[a], __shfl_xor_sync(0xFFFFFFFF, mt[a], 1));
            mt[a] = fmaxf(mt[a], __shfl_xor_sync(0xFFFFFFFF, mt[a], 2));
            if (mt[a] > m[a]) { // rare: rescale the sums to the new maximum
                const float f = fa8_ex2((m[a] - mt[a])*sq[a]);
                m[a] = mt[a];
                l[a] *= f;
#pragma unroll
                for (int g = 0; g < 16; ++g) {
                    O[g][2*a]     *= f;
                    O[g][2*a + 1] *= f;
                }
            }
        }

        float zm[2] = {0, 0};
        const float mq[2] = {-m[0]*sq[0], -m[1]*sq[1]};
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float4 s4 = sv[h*4];
            const float s_[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
            for (int a = 0; a < 2; ++a) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float e = fa8_ex2(fa8_fma(y[a][h][i], sq[a], mq[a]));
                    l[a] += e;
                    y[a][h][i] = e*s_[i];
                    zm[a] = fmaxf(zm[a], y[a][h][i]);
                }
            }
        }
        uint32_t P[2][H];
        float sp[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            zm[a] = fmaxf(zm[a], __shfl_xor_sync(0xFFFFFFFF, zm[a], 1));
            zm[a] = fmaxf(zm[a], __shfl_xor_sync(0xFFFFFFFF, zm[a], 2));
            const bool ok = zm[a] > 1e-30f;
            const float inv = ok ? 255.0f*fa8_rcp(zm[a]) : 0.0f;
            sp[a] = ok ? zm[a]*(1.0f/255.0f) : 0.0f;
#define FA8_B(h, i) __float_as_uint(__fmaf_rz(y[a][h][i], inv, fa8_u<4*(h) + (i)>::v))
#define FA8_P(h) { \
                const uint32_t b0 = FA8_B(h, 0), b1 = FA8_B(h, 1), b2 = FA8_B(h, 2), b3 = FA8_B(h, 3); \
                P[a][h] = __byte_perm(__byte_perm(b0, b1, 0x0051), __byte_perm(b2, b3, 0x0051), 0x5410); }
            static_assert(H == 4, "one FA8_P per 16 keys");
            FA8_P(0) FA8_P(1) FA8_P(2) FA8_P(3)
#undef FA8_P
#undef FA8_B
        }

#pragma unroll
        for (int g = 0; g < 16; ++g) {
            int Y[4];
#pragma unroll
            for (int s = 0; s < KS; ++s) {
                fa8_mma<true>(Y, P[0][2*s], P[1][2*s], P[0][2*s + 1], P[1][2*s + 1], v8[(g*KS + s)*32], s == 0);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                O[g][i] = fa8_fma(__int_as_float(Y[i]) - FA8_MAGIC, sp[i/2], O[g][i]);
            }
        }
    };
    for (int t = t0; t < min(t1, nv/T); ++t) {
        process_tile(t, std::false_type{});
        k8 += T*16;
        v8 += T*16;
        sk += T/4;
        sv += T/4;
    }
    if (nv % T && t0 <= nv/T && nv/T < t1) {
        process_tile(nv/T, std::true_type{});
    }

#pragma unroll
    for (int a = 0; a < 2; ++a) {
        l[a] += __shfl_xor_sync(0xFFFFFFFF, l[a], 1);
        l[a] += __shfl_xor_sync(0xFFFFFFFF, l[a], 2);
        const int64_t row = (int64_t(split)*nq + q)*32 + 16*hkv + r + 8*a;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            *(float2 *) (parts + row*128 + 8*g + 2*c) = make_float2(O[g][2*a], O[g][2*a + 1]);
        }
        if (c == 0) {
            meta[row] = make_float2(m[a]*sq[a], l[a]);
        }
    }
}

// 128 threads: one (query, head).
static __global__ void fa8_combine(const float * __restrict__ parts, const float2 * __restrict__ meta, char * __restrict__ dst,
        const int64_t nb1, const int64_t nb2, const int nq, const int nsplit) {
    const int h = blockIdx.x % 32, q = blockIdx.x / 32, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) {
        const float2 x = meta[(int64_t(s)*nq + q)*32 + h];
        if (x.y > 0.0f) {
            M = fmaxf(M, x.x);
        }
    }
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const int64_t row = (int64_t(s)*nq + q)*32 + h;
        const float2 x = meta[row];
        if (x.y > 0.0f) {
            const float f = fa8_ex2(x.x - M);
            num = fmaf(f, parts[row*128 + d], num);
            den += f*x.y;
        }
    }
    *(float *) (dst + q*nb2 + h*nb1 + 4*d) = den > 0.0f ? num/den : 0.0f;
}

static int fa8_env(const char * name, const int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

// more splits give a better load balance over the SMs, a few tiles per split are enough
// at most 4096 rows, so that a smaller batch does not need a larger buffer than a full one
static int fa8_nsplit(const int64_t n_kv, const int64_t nq) {
    return (int) std::max<int64_t>(1, std::min<int64_t>(4096/nq, n_kv/(16*FA8_TILE)));
}

struct fa8_buffers {
    uintptr_t K, V, SK, SV, parts, meta, end;
    int64_t stride, stride_s;
};

// temporary data after the output of the op
static fa8_buffers fa8_get_buffers(const ggml_tensor * dst) {
    const int64_t n_kv = GGML_PAD(dst->src[1]->ne[1], FA8_TILE), nq = dst->src[0]->ne[1];
    const int64_t rows = fa8_nsplit(dst->src[1]->ne[1], nq)*nq*32;

    fa8_buffers b;
    b.stride   = n_kv*32;
    b.stride_s = n_kv;
    b.K     = GGML_PAD((uintptr_t) dst->data + ggml_nbytes(dst), 128);
    b.V     = b.K     + 2*b.stride*sizeof(uint32_t);
    b.SK    = b.V     + 2*b.stride*sizeof(uint32_t);
    b.SV    = b.SK    + GGML_PAD(2*b.stride_s*sizeof(float), 128);
    b.parts = b.SV    + GGML_PAD(2*b.stride_s*sizeof(float), 128);
    b.meta  = b.parts + rows*128*sizeof(float);
    b.end   = b.meta  + rows*sizeof(float2);
    return b;
}

size_t ggml_cuda_flash_attn_ext_int8_get_alloc_size(const ggml_tensor * dst) {
    return fa8_get_buffers(dst).end - (uintptr_t) dst->data;
}

bool ggml_cuda_flash_attn_ext_int8_supported(const int cc, const ggml_tensor * dst) {
    static const bool enabled  = fa8_env("GGML_CUDA_FATTN_INT8", 1) != 0;
    static const int  min_cols = fa8_env("GGML_CUDA_FATTN_INT8_MIN_COLS", 256);
    static const int  min_kv   = fa8_env("GGML_CUDA_FATTN_INT8_MIN_KV", 4096);
    // no limit by default. At 1M tokens a needle was lost once with INT8, set a smaller value to use the FP16 kernel for long contexts
    static const int  max_kv   = fa8_env("GGML_CUDA_FATTN_INT8_MAX_KV", 1 << 22);

    // only measured on GA10x
    if (!enabled || cc != GGML_CUDA_CC_AMPERE_GA10X || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (ggml_cuda_flash_attn_ext_kv_size(dst) > max_kv) {
        return false;
    }
    if (!ggml_flash_attn_ext_has_causal_mask(dst) || dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
            ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || Q->ne[0] != 128 || Q->ne[1] < min_cols || Q->ne[1] > 8192 || Q->ne[2] != 32 || Q->ne[3] != 1 ||
            Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }
    // the kernels read Q as float4 and K/V as 32 bit words, the buffers are aligned
    if (Q->view_offs % 16 != 0 || K->view_offs % 4 != 0 || V->view_offs % 4 != 0) {
        return false;
    }
    for (const ggml_tensor * t : {K, V}) {
        if (t->type != GGML_TYPE_Q4_1 || t->ne[0] != 128 || t->ne[1] < min_kv || t->ne[1] > (1 << 22) || t->ne[2] != 2 || t->ne[3] != 1 ||
                t->nb[1] % 4 != 0 || t->nb[2] % 4 != 0) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_flash_attn_ext_int8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const int n_kv   = (int) K->ne[1];
    const int nq     = (int) Q->ne[1];
    const int nsplit = fa8_nsplit(n_kv, nq);

    const fa8_buffers b = fa8_get_buffers(dst);

    cudaStream_t stream = ctx.stream();

    const dim3 grid_prepare((n_kv + FA8_TILE - 1)/FA8_TILE*(FA8_TILE/32), 2);
    fa8_prepare<false><<<grid_prepare, 256, 0, stream>>>(
        (const char *) K->data, (uint32_t *) b.K, (float *) b.SK, K->nb[1], K->nb[2], n_kv, b.stride, b.stride_s,
        ggml_get_op_params_f32(dst, 0)*FA8_LOG2E);
    CUDA_CHECK(cudaGetLastError());
    fa8_prepare<true><<<grid_prepare, 256, 0, stream>>>(
        (const char *) V->data, (uint32_t *) b.V, (float *) b.SV, V->nb[1], V->nb[2], n_kv, b.stride, b.stride_s, 1.0f);
    CUDA_CHECK(cudaGetLastError());

    fa8_attention<<<(nq + FA8_WARPS - 1)/FA8_WARPS*2*nsplit, FA8_WARPS*32, 0, stream>>>(
        (const char *) Q->data, (const uint32_t *) b.K, (const uint32_t *) b.V, (const float *) b.SK, (const float *) b.SV,
        (float *) b.parts, (float2 *) b.meta, Q->nb[1], Q->nb[2], n_kv, nq, (const int32_t *) dst->src[3]->data, nsplit, b.stride, b.stride_s);
    CUDA_CHECK(cudaGetLastError());

    fa8_combine<<<nq*32, 128, 0, stream>>>((const float *) b.parts, (const float2 *) b.meta, (char *) dst->data, dst->nb[1], dst->nb[2], nq, nsplit);
    CUDA_CHECK(cudaGetLastError());
}

#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
