#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// size of the KV cache behind K, K itself can be a view of the used cells
int64_t ggml_cuda_flash_attn_ext_kv_size(const ggml_tensor * dst);

// fattn-int8.cu: dense causal attention with INT8 products, for long Q4_1 K/V and large batches
bool ggml_cuda_flash_attn_ext_int8_supported(int cc, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_int8_get_alloc_size(const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_int8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
