#include "common.h"
#include "ngram-map.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <random>

#undef NDEBUG
#include <cassert>

// same result as a plain backward scan of the history
static llama_tokens draft_ref(const llama_tokens & tokens, llama_token sampled, size_t n, size_t m) {
    if (tokens.size() <= n + m + 1) {
        return {};
    }
    llama_tokens pattern(tokens.end() - (n - 1), tokens.end());
    pattern.push_back(sampled);

    for (size_t j = tokens.size() - n - 1; j > 0; --j) {
        if (std::equal(pattern.begin(), pattern.end(), tokens.begin() + j)) {
            const size_t len = std::min(m, tokens.size() - (j + n));
            if (len < n) {
                return {};
            }
            return llama_tokens(tokens.begin() + j + n, tokens.begin() + j + n + len);
        }
    }
    return {};
}

static void test_search() {
    std::mt19937 rng(1);
    int n_found = 0;

    for (int iter = 0; iter < 20000; ++iter) {
        const size_t n     = 1 + rng() % 6;
        const size_t m     = n + rng() % 20;
        const int    vocab = 2 + rng() % 30;

        llama_tokens tokens(rng() % 600);
        for (auto & t : tokens) {
            t = rng() % vocab;
        }
        const llama_token sampled = rng() % vocab;

        const auto res = common_ngram_simple_draft({ (uint16_t) n, (uint16_t) m }, tokens, sampled);
        assert(res == draft_ref(tokens, sampled, n, m));
        n_found += !res.empty();
    }

    assert(n_found > 1000);
}

struct drafter {
    common_speculative * spec;
    llama_tokens prompt;
    llama_tokens result;

    size_t draft() {
        result.clear();
        auto & dp = common_speculative_get_draft_params(spec, 0);
        dp = {};
        dp.drafting = true;
        dp.n_max    = 1000;
        dp.id_last  = 3;
        dp.prompt   = &prompt;
        dp.result   = &result;
        common_speculative_draft(spec);
        return result.size();
    }
};

static void test_width_and_backoff() {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    params.ngram_simple.size_n = 4;
    params.ngram_simple.size_m = 48;

    drafter d { common_speculative_init(params, 1), {}, {} };
    assert(d.spec);

    // a periodic history always matches
    for (int i = 0; i < 400; ++i) {
        d.prompt.push_back(i % 100);
    }
    d.prompt.insert(d.prompt.end(), { 0, 1, 2 });

    // the width starts low and doubles on full acceptance
    assert(d.draft() == 16);
    common_speculative_accept(d.spec, 0, 16);
    assert(d.draft() == 32);
    common_speculative_accept(d.spec, 0, 32);
    assert(d.draft() == 48);
    common_speculative_accept(d.spec, 0, 20);
    assert(d.draft() == 20);

    // each miss in a row doubles the number of skipped drafts
    for (int n_skip = 1; n_skip <= 4; n_skip *= 2) {
        common_speculative_accept(d.spec, 0, 0);
        for (int i = 0; i < n_skip; ++i) {
            assert(d.draft() == 0);
            common_speculative_accept(d.spec, 0, 0);
        }
        assert(d.draft() == 16);
    }

    common_speculative_free(d.spec);
}

int main(void) {
    test_search();
    test_width_and_backoff();

    printf("OK\n");

    return 0;
}
