#include "llama-kv-cache.h"
#include "llama-model.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (bool swa : { false, true }) {
                model->hparams.is_swa_impl[0] = swa;

                for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                        if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                            continue;
                        }
                        auto params = llama_context_default_params();
                        (swa ? params.type_k_swa : params.type_k) = type_k;
                        (swa ? params.type_v_swa : params.type_v) = type_v;
                        errors.clear();
                        llama_context * ctx = llama_init_from_model(model.get(), params);
                        GGML_ASSERT(ctx == nullptr);
                        if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                            GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                        } else {
                            GGML_ASSERT(errors.find(swa ? "model does not support different SWA K" : "model does not support different K") != std::string::npos);
                        }
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_is_prefix agrees with a scan of all the cells after random edits
    {
        const uint32_t n = 24;

        std::mt19937 rng(1234);
        auto rnd = [&](uint32_t k) { return (uint32_t) (rng() % k); };

        llama_kv_cells cells;
        cells.resize(n);

        int n_prefix = 0;
        for (int step = 0; step < 200000; ++step) {
            const uint32_t     i = rnd(n);
            const llama_seq_id s = rnd(8) == 0;

            switch (rnd(64)) {
                case 0: cells.reset(); break;
                case 1: cells.seq_rm(s, rnd(n), rnd(2) ? rnd(n) : n + 8); break;
                case 2: if (!cells.is_empty(i)) { cells.rm(i); } break;
                case 3: cells.seq_keep(i, s); break;
                case 4: if (!cells.is_empty(i)) { cells.pos_add(i, (int) rnd(5) - 2); cells.reset_shift(); } break;
                case 5: if (!cells.is_empty(i)) { cells.pos_div(i, 2); cells.reset_shift(); } break;
                case 6: if (!cells.is_empty(i) && !cells.seq_has(i, s)) { cells.seq_add(i, s); } break;
                case 7: {
                    const auto saved = cells.cp(i, n - i);
                    cells.set(rnd(i + 1), saved);
                } break;
                default: {
                    const uint32_t e = cells.used_max_p1() < n && rnd(16) ? cells.used_max_p1() : i;
                    if (cells.is_empty(e)) {
                        cells.pos_set(e, rnd(32) ? e : rnd(n));
                        cells.seq_add(e, s && rnd(4) == 0);
                    }
                } break;
            }

            for (llama_seq_id q = 0; q < 2; ++q) {
                uint32_t len = 0;
                while (len < n && !cells.is_empty(len) && cells.seq_has(len, q) && cells.pos_get(len) == (llama_pos) len) {
                    ++len;
                }
                bool expected = true;
                for (uint32_t j = len; j < n; ++j) {
                    expected &= cells.is_empty(j);
                }
                GGML_ASSERT(cells.seq_is_prefix(q) == expected);
                n_prefix += expected && len > 2;
            }
        }
        GGML_ASSERT(n_prefix > 1000);
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        int32_t prefix = -1; // n_past of the implicit causal mask, -1 if the dense mask is needed

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            llama_kv_cache_context ctx(&kv, {sinfo}, {ubatch});
            GGML_ASSERT(ctx.apply());
            prefix = ctx.get_causal_prefix(ubatch);

            // several sequences need the dense mask
            ubatch.n_seqs_unq = 2;
            GGML_ASSERT(ctx.get_causal_prefix(ubatch) == -1);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 4) == 0 && prefix == 0);
        GGML_ASSERT(add(0, 4, 4) == 4 && prefix == 4);
        GGML_ASSERT(add(1, 0, 4) == 8 && prefix == -1);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5 && prefix == -1);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0 && prefix == -1);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);

        // a rollback of the tail keeps the causal prefix
        kv.clear(false);
        GGML_ASSERT(add(0, 0, 8) == 0 && prefix == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 4) == 6 && prefix == 6);

        // a hole: the next token takes a lower cell than its position
        GGML_ASSERT(kv.seq_rm(0, 2, 4));
        GGML_ASSERT(add(0, 10, 1) == 2 && prefix == -1);
        add(0, 11, 4);
        GGML_ASSERT(prefix == -1);

        // a gap in the positions
        kv.clear(false);
        add(0, 0, 8);
        add(0, 9, 2);
        GGML_ASSERT(prefix == -1);

        // shared cells are valid for both sequences, the cells of another sequence are not
        kv.clear(false);
        add(0, 0, 4);
        kv.seq_cp(0, 1, -1, -1);
        add(1, 4, 2);
        GGML_ASSERT(prefix == 4);
        add(0, 4, 2);
        GGML_ASSERT(prefix == -1);

        // a repeated copy must not hide the cells that the sequence does not have
        kv.clear(false);
        add(0, 0, 6);
        kv.seq_cp(0, 1, 3, -1);
        kv.seq_cp(0, 1, 3, -1);
        add(1, 6, 1);
        GGML_ASSERT(prefix == -1);

        // overlapping copies that cover all the cells
        kv.clear(false);
        add(0, 0, 6);
        kv.seq_cp(0, 1, 0, 4);
        kv.seq_cp(0, 1, 2, -1);
        add(1, 6, 1);
        GGML_ASSERT(prefix == 6);
        GGML_ASSERT(kv.seq_rm(1, 4, -1));
        add(1, 4, 1);
        GGML_ASSERT(prefix == -1);

        // random overlapping copies and removals against a full scan
        std::mt19937 rng(7);
        for (int iter = 0; iter < 20000; ++iter) {
            const llama_seq_id s  = rng() % 2;
            const llama_pos    p0 = (int) (rng() % 9) - 1;
            const llama_pos    p1 = (int) (rng() % 9) - 1;
            if (iter % 16 == 0) {
                kv.clear(false);
                add(s, 0, 4 + rng() % 4);
            } else if (rng() % 3 == 0) {
                GGML_ASSERT(kv.seq_rm(s, p0, p1));
            } else {
                kv.seq_cp(s, 1 - s, p0, p1);
            }
            const auto & cells = kv.get_cells(0);
            for (llama_seq_id q = 0; q < 2; ++q) {
                uint32_t len = 0;
                while (len < cells.size() && !cells.is_empty(len) && cells.seq_has(len, q) && cells.pos_get(len) == (llama_pos) len) {
                    len++;
                }
                GGML_ASSERT(cells.seq_is_prefix(q) == (len == cells.get_used()));
            }
        }
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}
