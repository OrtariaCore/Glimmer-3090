#include "mmq-g256.cuh"
#include "common-arch.cuh"
#include "dequantize.cuh"
#include "fattn.cuh"
#include "mm.cuh"

#include <atomic>
#include <map>
#include <mutex>

// 8 warps of 1 x 8 tiles
#define G256_NA 1
#define G256_NB 8
#define G256_WI 8
#define G256_WJ 1

static constexpr int G256_J = G256_WJ*G256_NB*GGML_CUDA_G256_COLS;

// data pointer and size of a weight tensor, views can share the pointer
typedef std::pair<uintptr_t, size_t> g256_range;

static std::mutex                          g256_mutex;
static std::map<g256_range, bool>          g256_weights; // true if the scales are constant
static size_t                              g256_max_size = 0; // largest size ever stored in g256_weights
static std::atomic<uint64_t>               g256_generation{0};

static int g256_env(const char * name, const int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static bool g256_enabled() {
    static const bool enabled = g256_env("GGML_CUDA_G256", 1) != 0;
    return enabled;
}

// with less rows (attention K and V) the grid is too small and MMQ is faster
#define G256_MIN_ROWS 1024

// below this number of src1 columns the other quantized paths are faster
static int64_t g256_min_cols() {
    static const int64_t n = g256_env("GGML_CUDA_G256_MIN_COLS", 64);
    return n;
}

// longer context: a needle was lost at 1M tokens and the cause is not known, set a larger value to use G256 there
static int64_t g256_max_kv() {
    static const int64_t n = g256_env("GGML_CUDA_G256_MAX_KV", 262144);
    return n;
}

static __global__ void g256_check_kernel(const uint8_t * __restrict__ x, const int64_t nblocks, int * __restrict__ fail) {
    for (int64_t ib = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; ib < nblocks; ib += int64_t(gridDim.x)*blockDim.x) {
        const uint8_t * scales = x + ib*GGML_CUDA_G256_BLOCK_BYTES + 4;
        uint8_t d0, m0;
        get_scale_min_k4(0, scales, d0, m0);
        for (int j = 1; j < 8; ++j) {
            uint8_t d, m;
            get_scale_min_k4(j, scales, d, m);
            if (d != d0 || m != m0) {
                *fail = 1;
                return;
            }
        }
    }
}

static bool g256_supported(const int cc) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    GGML_UNUSED_VARS(cc);
    return false;
#else
    // only measured on Ampere and Ada
    return g256_enabled() && ampere_mma_available(cc) && cc <= GGML_CUDA_CC_ADA_LOVELACE;
#endif // GGML_CUDA_FORCE_CUBLAS
}

// The weights must not change without a call to ggml_cuda_g256_invalidate, so compute buffers are excluded.
static bool g256_weight_candidate(const ggml_tensor * w) {
    const ggml_backend_buffer_t buf = w->view_src ? w->view_src->buffer : w->buffer;
    return w->type == GGML_TYPE_Q4_K && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) &&
        (uintptr_t) w->data % 16 == 0 && // the kernel reads uint4
        buf && !ggml_backend_buffer_is_host(buf) && ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

static bool g256_weight_uniform(const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(g256_mutex);
    const auto it = g256_weights.find({ (uintptr_t) w->data, ggml_nbytes(w) });
    return it != g256_weights.end() && it->second;
}

void ggml_cuda_g256_check_weight(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!g256_supported(ggml_cuda_info().devices[ctx.device].cc) || !g256_weight_candidate(w)) {
        return;
    }
    const size_t size = ggml_nbytes(w);
    {
        std::lock_guard<std::mutex> lock(g256_mutex);
        if (g256_weights.count({ (uintptr_t) w->data, size }) > 0) {
            return;
        }
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<int> fail(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(fail.get(), 0, sizeof(int), stream));

    const int64_t nblocks = size / GGML_CUDA_G256_BLOCK_BYTES;
    const int     nthreads = 256;
    const int     nctas   = (int) std::min<int64_t>((nblocks + nthreads - 1) / nthreads, 4096);
    g256_check_kernel<<<nctas, nthreads, 0, stream>>>((const uint8_t *) w->data, nblocks, fail.get());
    CUDA_CHECK(cudaGetLastError());

    int result = 1;
    CUDA_CHECK(cudaMemcpyAsync(&result, fail.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    GGML_LOG_DEBUG("%s: %s: %s\n", __func__, w->name, result == 0 ? "constant scales, G256" : "scales vary, no G256");

    std::lock_guard<std::mutex> lock(g256_mutex);
    g256_weights[{ (uintptr_t) w->data, size }] = result == 0;
    g256_max_size = std::max(g256_max_size, size);
}

void ggml_cuda_g256_invalidate(const void * data, const size_t size) {
    const uintptr_t begin = (uintptr_t) data;
    const uintptr_t end   = begin + size;

    std::lock_guard<std::mutex> lock(g256_mutex);
    // the entries can be nested (views of a weight), so all entries that can reach begin are tested
    auto it = g256_weights.lower_bound({ begin - std::min<uintptr_t>(begin, g256_max_size), 0 });
    while (it != g256_weights.end() && it->first.first < end) {
        if (it->first.first + it->first.second > begin) {
            it = g256_weights.erase(it);
            g256_generation++;
        } else {
            ++it;
        }
    }
}

void ggml_cuda_g256_check_context(ggml_backend_cuda_context & ctx, const ggml_tensor * fa) {
    ctx.g256_disabled = ctx.g256_disabled || ggml_cuda_flash_attn_ext_kv_size(fa) > g256_max_kv();
}

uint64_t ggml_cuda_g256_generation() {
    return g256_generation;
}

bool ggml_cuda_should_use_g256(
        const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * gate,
        const ggml_tensor * dst, const ggml_prec prec_src1) {
    if (ctx.g256_disabled || !g256_supported(ggml_cuda_info().devices[ctx.device].cc) || !g256_weight_candidate(src0) || src0->ne[1] < G256_MIN_ROWS || !g256_weight_uniform(src0)) {
        return false;
    }
    if (gate && (!g256_weight_candidate(gate) || !g256_weight_uniform(gate) ||
            !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0))) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->nb[0] != ggml_type_size(src1->type) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->ne[1] < g256_min_cols()) {
        return false;
    }
    if ((dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) || dst->nb[0] != ggml_type_size(dst->type) ||
            dst->ne[0] != src0->ne[1]) {
        return false;
    }
    return ggml_cuda_mmq_prec_src1_supported(prec_src1);
}

template <bool has_fusion, typename dst_t>
static void g256_launch_mul_mat(
        const ggml_tensor * src0, const ggml_tensor * gate, const int * qb, const float2 * ds, ggml_tensor * dst,
        const int nblocks, const int ncols, const ggml_glu_op glu_op, const float glu_limit, cudaStream_t stream) {
    constexpr int I = G256_WI*G256_NA*(has_fusion ? 8 : 16);
    const int nrows = (int) src0->ne[1];
    const dim3 grid((ncols + G256_J - 1) / G256_J, (nrows + I - 1) / I);

    g256_mul_mat<G256_NA, G256_NB, G256_WI, G256_WJ, has_fusion><<<grid, G256_WI*G256_WJ*32, 0, stream>>>(
        (const char *) src0->data, gate ? (const char *) gate->data : nullptr, qb, ds, (dst_t *) dst->data,
        nblocks, nrows, ncols, (int64_t) src0->nb[1], (int64_t) (dst->nb[1] / ggml_type_size(dst->type)), glu_op, glu_limit);
    CUDA_CHECK(cudaGetLastError());
}

template <typename src_t>
static void g256_launch_quantize(const ggml_tensor * src1, int * qb, float2 * ds, const int nblocks, cudaStream_t stream) {
    const int     ncols  = (int) src1->ne[1];
    const int     padded = GGML_PAD(ncols, G256_J);
    const int64_t stride = src1->nb[1] / sizeof(src_t);
    const src_t * x      = (const src_t *) src1->data;

    g256_quantize<src_t><<<dim3(padded, nblocks), 64, 0, stream>>>(x, qb, ds, stride, ncols, nblocks);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_g256(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    GGML_ASSERT(!fusion || (gate && !fusion->x_scale && !fusion->gate_scale && !fusion->x_bias && !fusion->gate_bias));

    const int ncols   = (int) src1->ne[1];
    const int padded  = GGML_PAD(ncols, G256_J);
    const int nblocks = (int) (src0->ne[0] / GGML_CUDA_G256_VALUES);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int>    qb(ctx.pool(), size_t(padded)*nblocks*GGML_CUDA_G256_INTS_PER_COL_BLOCK);
    ggml_cuda_pool_alloc<float2> ds(ctx.pool(), size_t(padded)*nblocks);

    if (src1->type == GGML_TYPE_F32) {
        g256_launch_quantize<float>(src1, qb.get(), ds.get(), nblocks, stream);
    } else {
        g256_launch_quantize<nv_bfloat16>(src1, qb.get(), ds.get(), nblocks, stream);
    }

    const ggml_glu_op glu_op    = fusion ? fusion->glu_op : GGML_GLU_OP_COUNT;
    const float       glu_limit = fusion ? fusion->glu_limit : 0.0f;
    if (dst->type == GGML_TYPE_F32) {
        if (gate) {
            g256_launch_mul_mat<true, float>(src0, gate, qb.get(), ds.get(), dst, nblocks, ncols, glu_op, glu_limit, stream);
        } else {
            g256_launch_mul_mat<false, float>(src0, gate, qb.get(), ds.get(), dst, nblocks, ncols, glu_op, glu_limit, stream);
        }
    } else {
        if (gate) {
            g256_launch_mul_mat<true, nv_bfloat16>(src0, gate, qb.get(), ds.get(), dst, nblocks, ncols, glu_op, glu_limit, stream);
        } else {
            g256_launch_mul_mat<false, nv_bfloat16>(src0, gate, qb.get(), ds.get(), dst, nblocks, ncols, glu_op, glu_limit, stream);
        }
    }
}
