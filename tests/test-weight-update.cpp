// a backend can cache facts about the contents of a weight (e.g. CUDA G256), so MUL_MAT must follow every write to the weight

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t N_EMBD     = 512;
static constexpr int64_t N_ROWS     = 4096;
static constexpr int64_t N_COLS     = 128;
static constexpr size_t  BLOCK_SIZE = 144; // Q4_K: fp16 d, fp16 dmin, scales[12], qs[128]

static std::mt19937 rng(42);

// Q4_K blocks with the same scale and min for the 8 groups of a block, or with random ones
static std::vector<uint8_t> make_blocks(size_t size, bool constant) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> scale(1, 63);
    std::uniform_real_distribution<float> delta(0.002f, 0.006f);

    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; i += BLOCK_SIZE) {
        uint8_t * block = data.data() + i;
        for (size_t j = 4; j < BLOCK_SIZE; ++j) {
            block[j] = uint8_t(byte(rng));
        }
        const ggml_fp16_t d[2] = { ggml_fp32_to_fp16(delta(rng)), ggml_fp32_to_fp16(5.0f*delta(rng)) };
        memcpy(block, d, sizeof(d));
        if (constant) {
            const int s = scale(rng);
            const int m = scale(rng);
            for (int j = 0; j < 4; ++j) {
                block[4 + j]  = uint8_t(s | ((s >> 4) << 6));
                block[8 + j]  = uint8_t(m | ((m >> 4) << 6));
                block[12 + j] = uint8_t((s & 0xF) | ((m & 0xF) << 4));
            }
        }
    }
    return data;
}

struct model {
    ggml_backend_t backend;

    ggml_context_ptr        ctx_w;
    ggml_backend_buffer_ptr buf_w;
    ggml_tensor * w     = nullptr; // full weight
    ggml_tensor * inner = nullptr; // rows 1024 .. 2047 of w

    ggml_context_ptr        ctx_c;
    ggml_backend_buffer_ptr buf_c;
    ggml_tensor * x = nullptr;
    ggml_tensor * out_w     = nullptr;
    ggml_tensor * out_inner = nullptr;
    ggml_cgraph * gf = nullptr;

    // second graph, with a view that starts at the address of w
    ggml_tensor * head     = nullptr; // rows 0 .. 1023 of w
    ggml_tensor * out_head = nullptr;
    ggml_cgraph * gf_head  = nullptr;

    // offset: address of w in its buffer
    model(ggml_backend_t backend, const std::vector<float> & x_data, size_t offset = 0) : backend(backend) {
        ggml_init_params params = { 64*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };

        ctx_w.reset(ggml_init(params));
        w     = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_Q4_K, N_EMBD, N_ROWS);
        inner = ggml_view_2d(ctx_w.get(), w, N_EMBD, 1024, w->nb[1], 1024*w->nb[1]);
        head  = ggml_view_2d(ctx_w.get(), w, N_EMBD, 1024, w->nb[1], 0);
        buf_w.reset(ggml_backend_alloc_buffer(backend, ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend), w) + offset));
        GGML_ASSERT(buf_w);
        GGML_ASSERT(ggml_backend_tensor_alloc(buf_w.get(), w, (char *) ggml_backend_buffer_get_base(buf_w.get()) + offset) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_view_init(inner) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_view_init(head)  == GGML_STATUS_SUCCESS);
        ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ctx_c.reset(ggml_init(params));
        x         = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, N_EMBD, N_COLS);
        out_w     = ggml_mul_mat(ctx_c.get(), w, x);
        out_inner = ggml_mul_mat(ctx_c.get(), inner, x);
        gf = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf, out_w);
        ggml_build_forward_expand(gf, out_inner);
        out_head = ggml_mul_mat(ctx_c.get(), head, x);
        gf_head = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_head, out_head);
        buf_c.reset(ggml_backend_alloc_ctx_tensors(ctx_c.get(), backend));
        GGML_ASSERT(buf_c);
        ggml_backend_buffer_set_usage(buf_c.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));
    }

    std::vector<float> compute() {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf)      == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf_head) == GGML_STATUS_SUCCESS);
        const size_t n_w = ggml_nelements(out_w), n_inner = ggml_nelements(out_inner);
        std::vector<float> res(n_w + n_inner + ggml_nelements(out_head));
        ggml_backend_tensor_get(out_w,     res.data(),       0, n_w*sizeof(float));
        ggml_backend_tensor_get(out_inner, res.data() + n_w, 0, n_inner*sizeof(float));
        ggml_backend_tensor_get(out_head,  res.data() + n_w + n_inner, 0, ggml_nbytes(out_head));
        return res;
    }
};

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (double(a[i]) - b[i])*(double(a[i]) - b[i]);
        den += double(a[i])*a[i];
    }
    return num/den;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_ptr gpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!gpu) {
        printf("no GPU backend, skipping\n");
        return 0;
    }

    std::vector<float> x_data(N_EMBD*N_COLS);
    std::normal_distribution<float> normal;
    for (float & v : x_data) {
        v = normal(rng);
    }

    model ref(cpu.get(), x_data);
    auto  dev = std::make_unique<model>(gpu.get(), x_data);

    const size_t size = ggml_nbytes(ref.w);
    const size_t row  = ref.w->nb[1];

    int n_fail = 0;
    auto check = [&](const std::string & name) {
        const std::vector<float> expected = ref.compute();
        double err = 0.0;
        // several times, so that a captured graph is also covered
        for (int i = 0; i < 4; ++i) {
            const double e = nmse(expected, dev->compute());
            err = std::isfinite(e) ? std::max(err, e) : INFINITY;
        }
        const bool ok = err < 5e-4;
        n_fail += !ok;
        printf("%-52s nmse %.2e %s\n", name.c_str(), err, ok ? "OK" : "FAIL");
    };
    auto reset = [&] {
        const std::vector<uint8_t> data = make_blocks(size, true);
        ggml_backend_tensor_set(ref.w,  data.data(), 0, size);
        ggml_backend_tensor_set(dev->w, data.data(), 0, size);
    };
    auto for_both = [&](const std::function<void(model &)> & fn) {
        fn(ref);
        fn(*dev);
    };

    reset();
    check("constant scales");

    const struct { const char * name; size_t first, n; } ranges[] = {
        { "before the nested view", 0,    512 },
        { "in the nested view",     1536, 16  },
        { "after the nested view",  3000, 16  },
        { "last row",               4095, 1   },
        { "over the view start",    1000, 48  },
    };
    for (const auto & r : ranges) {
        const std::vector<uint8_t> data = make_blocks(r.n*row, false);

        reset();
        check(std::string("reset"));
        for_both([&](model & m) { ggml_backend_tensor_set(m.w, data.data(), r.first*row, data.size()); });
        check(std::string("set_tensor ") + r.name);

        reset();
        check(std::string("reset"));
        ggml_backend_tensor_set(ref.w, data.data(), r.first*row, data.size());
        ggml_backend_tensor_set_async(gpu.get(), dev->w, data.data(), r.first*row, data.size());
        ggml_backend_synchronize(gpu.get());
        check(std::string("set_tensor_async ") + r.name);

        // write through a graph
        reset();
        check(std::string("reset"));
        for_both([&](model & m) {
            ggml_init_params params = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            ggml_tensor * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, N_EMBD, r.n);
            ggml_tensor * dst = ggml_view_2d(ctx.get(), m.w, N_EMBD, r.n, row, r.first*row);
            ggml_cgraph * gf  = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, ggml_cpy(ctx.get(), src, dst));
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), m.backend));
            ggml_backend_tensor_set(src, data.data(), 0, data.size());
            GGML_ASSERT(ggml_backend_graph_compute(m.backend, gf) == GGML_STATUS_SUCCESS);
        });
        check(std::string("graph copy ") + r.name);
    }

    // write through another tensor at the address of the weight
    reset();
    check("reset");
    {
        const std::vector<uint8_t> data = make_blocks(N_ROWS/2*row, false);
        for_both([&](model & m) {
            ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, N_EMBD, N_ROWS/2);
            GGML_ASSERT(ggml_backend_tensor_alloc(m.w->buffer, t, m.w->data) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        });
        check("other tensor at the same address");
    }

    // new buffer
    reset();
    check("reset");
    dev.reset();
    dev = std::make_unique<model>(gpu.get(), x_data);
    const std::vector<uint8_t> data = make_blocks(size, false);
    for_both([&](model & m) { ggml_backend_tensor_set(m.w, data.data(), 0, size); });
    check("new buffer with varying scales");
    reset();
    check("back to constant scales");

    // G256 reads 16 bytes at a time, other kernels only need 4
    dev.reset();
    dev = std::make_unique<model>(gpu.get(), x_data, 8);
    reset();
    check("constant scales, weight not aligned to 16 bytes");

    printf("%d failures\n", n_fail);
    return n_fail == 0 ? 0 : 1;
}
