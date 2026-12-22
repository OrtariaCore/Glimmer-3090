#include "common.h"
#include "sampling.h"
#include "llama.h"

#include <cstdio>
#include <functional>

#undef NDEBUG
#include <cassert>

static bool is_argmax(const llama_model * model, const std::function<void(common_params_sampling &)> & edit) {
    common_params_sampling params;
    params.temp = 0.0f;
    edit(params);

    common_sampler_ptr smpl(common_sampler_init(model, params));
    assert(smpl);

    return common_sampler_is_argmax(smpl.get());
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab.gguf>\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;

    llama_model_ptr model(llama_model_load_from_file(argv[1], mparams));
    assert(model);

    using P = common_params_sampling;

    assert( is_argmax(model.get(), [](P &) {}));
    assert( is_argmax(model.get(), [](P & p) { p.top_k = 1; p.top_p = 0.5f; p.min_p = 0.5f; }));
    assert(!is_argmax(model.get(), [](P & p) { p.temp = 0.8f; }));
    assert(!is_argmax(model.get(), [](P & p) { p.dynatemp_range = 0.5f; }));
    assert(!is_argmax(model.get(), [](P & p) { p.penalty_repeat = 1.1f; }));
    assert( is_argmax(model.get(), [](P & p) { p.penalty_repeat = 1.1f; p.penalty_last_n = 0; }));
    assert(!is_argmax(model.get(), [](P & p) { p.dry_multiplier = 1.0f; }));
    assert(!is_argmax(model.get(), [](P & p) { p.typ_p = 0.9f; }));
    assert(!is_argmax(model.get(), [](P & p) { p.xtc_probability = 0.5f; }));
    assert(!is_argmax(model.get(), [](P & p) { p.mirostat = 2; }));
    assert(!is_argmax(model.get(), [](P & p) { p.n_probs = 1; }));
    assert(!is_argmax(model.get(), [](P & p) { p.logit_bias.push_back({ 1, 1.0f }); }));
    assert(!is_argmax(model.get(), [](P & p) { p.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= \"a\""); }));
    assert(!is_argmax(model.get(), [](P & p) { p.samplers = { COMMON_SAMPLER_TYPE_INFILL }; }));

    // temp = 0, but the chain does not end with a greedy sampler
    assert(!is_argmax(model.get(), [](P & p) { p.samplers = {}; }));
    assert(!is_argmax(model.get(), [](P & p) { p.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P }; }));
    assert(!is_argmax(model.get(), [](P & p) { p.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_P }; }));
    assert( is_argmax(model.get(), [](P & p) { p.samplers = { COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE }; }));
    assert( is_argmax(model.get(), [](P & p) { p.samplers = { COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TOP_K }; p.top_k = 1; }));
    // greedy chain, but temp > 0 is always refused
    assert(!is_argmax(model.get(), [](P & p) { p.temp = 0.8f; p.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_K }; p.top_k = 1; }));

    llama_backend_free();

    printf("OK\n");

    return 0;
}
