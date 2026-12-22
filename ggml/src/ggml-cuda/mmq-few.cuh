#pragma once

#include "common-context.cuh"

#include "mm.cuh"

#include <cstdlib>

static inline bool ggml_cuda_p11_l5_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_P11_L5");
        if (env == nullptr) {
            env = getenv("GGML_CUDA_P11_L5");
        }
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

static inline bool ggml_cuda_p11_l5_flag(const char * name) {
    const char * env = getenv(name);
    if (env != nullptr) {
        return atoi(env) != 0;
    }
    return ggml_cuda_p11_l5_enabled();
}

static inline bool ggml_cuda_p11_l5_scratch_enabled() {
    static const bool enabled = ggml_cuda_p11_l5_flag("GGML_CUDA_P11_L5_SCRATCH");
    return enabled;
}

static inline bool ggml_cuda_p11_l5_glu_enabled() {
    static const bool enabled = ggml_cuda_p11_l5_flag("GGML_CUDA_P11_L5_GLU");
    return enabled;
}

static inline bool ggml_cuda_p11_l5_qkv_enabled() {
    static const bool enabled = ggml_cuda_p11_l5_flag("GGML_CUDA_P11_L5_QKV");
    return enabled;
}

// 0: auto, 1: force 16 rows (nmt=1), 2: force 32 rows (nmt=2)
static inline int ggml_cuda_p11_l5_nmt_override() {
    static const int mode = [] {
        if (!ggml_cuda_p11_l5_enabled()) {
            return 0;
        }
        const char * env = getenv("GGML_CUDA_P11_L5_NMT");
        if (env == nullptr) {
            return 0;
        }
        const int v = atoi(env);
        return (v == 1 || v == 2) ? v : 0;
    }();
    return mode;
}

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

bool ggml_cuda_should_use_mmq_few_glu(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);

void ggml_cuda_mul_mat_q_few_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * x_up, const ggml_tensor * x_gate, const ggml_tensor * src1,
        ggml_tensor * dst, ggml_glu_op glu_op, float glu_limit);

bool ggml_cuda_should_use_mmq_few_multi3(const ggml_tensor * n0, const ggml_tensor * n1, const ggml_tensor * n2, int cc);

void ggml_cuda_mul_mat_q_few_multi3(ggml_backend_cuda_context & ctx, const ggml_tensor * n0, const ggml_tensor * n1, const ggml_tensor * n2);
