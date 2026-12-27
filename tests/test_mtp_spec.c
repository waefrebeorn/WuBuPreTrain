/*
 * test_mtp_spec.c -- Phase 4 Lane 5: MTP draft + MLA latent-KV speculative
 * decode gate.
 *
 * Two entry modes:
 *
 *   1. No arguments (run by `make test` and `make san`): deterministic
 *      mechanics tests for greedy-exact verification, the MTP draft decoder
 *      with a real trained WuBuMtp draft head, and the MLA latent-KV budget.
 *
 *   2. Benchmark mode (driven by scripts/wubu_mtp_spec_gate.py):
 *        --bench --model CKPT --corpus FILE --prompts N --max-new N
 *                --draft-tokens K --mtp-steps S --json-out OUT
 *      Loads a trained WuBuModel checkpoint and a trained WuBuMtp draft head,
 *      then compares verifier-exact greedy output for N prompts and reports
 *      the measured acceptance rate and MLA KV compression.
 *        --kv-rss full|latent --json-out OUT
 *      Allocates the full-KV or MLA latent-KV cache and reports peak RSS.
 *
 * Pure C11, builds clean under -O2 -Wall -Wextra -Werror and under
 * ASan+UBSan+LSan.
 */
#include "wubu_flex_infer.h"
#include "wubu_flex_train.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <unistd.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (double)(actual);                                          \
        double e_ = (double)(expected);                                        \
        if (fabs(a_ - e_) <= (double)(tol)) {                                  \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

/* ======================================================================== */
/* 1. Greedy-exact verifier mechanics                                       */
/* ======================================================================== */

static void fill_peaked_row(float *row, uint32_t vocab, uint32_t argmax)
{
    for (uint32_t v = 0; v < vocab; v++) {
        row[v] = (v == argmax) ? 0.70f : 0.30f / (float)(vocab - 1u);
    }
}

static void test_greedy_verify_mechanics(void)
{
    const uint32_t vocab = 8u;
    float draft[3u * vocab];
    float target[4u * vocab];

    /* All drafts match -> three accepted plus the bonus token. */
    for (uint32_t i = 0; i < 3u; i++) {
        fill_peaked_row(draft + i * vocab, vocab, i + 1u);
        fill_peaked_row(target + i * vocab, vocab, i + 1u);
    }
    fill_peaked_row(target + 3u * vocab, vocab, 6u);
    uint32_t out[8];
    uint32_t count = 0u;
    WuBuSpecStats stats;
    memset(&stats, 0, sizeof(stats));
    int rc = wubu_speculative_verify_greedy(draft, target, 3u, vocab, out, 8u,
                                            &count, &stats);
    CHECK(rc == 0, "greedy verify all-accept rc");
    CHECK(count == 4u, "greedy verify all-accept emits drafts + bonus");
    CHECK(out[0] == 1u && out[1] == 2u && out[2] == 3u && out[3] == 6u,
          "greedy verify all-accept token order");
    CHECK(stats.accepted == 3u && stats.rejected == 0u,
          "greedy verify all-accept stats");

    /* Mismatch on the second draft -> emit first draft plus target argmax. */
    memset(&stats, 0, sizeof(stats));
    fill_peaked_row(target + 1u * vocab, vocab, 5u);
    fill_peaked_row(target + 2u * vocab, vocab, 6u);
    fill_peaked_row(target + 3u * vocab, vocab, 7u);
    count = 0u;
    rc = wubu_speculative_verify_greedy(draft, target, 3u, vocab, out, 8u,
                                        &count, &stats);
    CHECK(rc == 0, "greedy verify mismatch rc");
    CHECK(count == 2u && out[0] == 1u && out[1] == 5u,
          "greedy verify mismatch emits draft then correction");
    CHECK(stats.accepted == 1u && stats.rejected == 1u,
          "greedy verify mismatch stats");

    /* Capacity / argument guards. */
    CHECK(wubu_speculative_verify_greedy(draft, target, 3u, vocab, out, 2u,
                                         &count, NULL) != 0,
          "greedy verify rejects small out_cap");
    CHECK(wubu_speculative_verify_greedy(draft, target, 0u, vocab, out, 8u,
                                         &count, NULL) != 0,
          "greedy verify rejects zero draft");
    CHECK(wubu_speculative_verify_greedy(NULL, target, 3u, vocab, out, 8u,
                                         &count, NULL) != 0,
          "greedy verify rejects NULL draft");
}

/* ======================================================================== */
/* 2. Deterministic synthetic target + draft decoder exactness              */
/* ======================================================================== */

#define SYNTH_VOCAB 32u

static uint32_t synth_truth(const uint32_t *ctx, uint32_t n)
{
    uint32_t a = n > 0u ? ctx[n - 1u] : 3u;
    uint32_t b = n > 1u ? ctx[n - 2u] : 7u;
    return (a * 3u + b * 5u + 11u) % SYNTH_VOCAB;
}

static int synth_target_logits(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                               float *logits_out)
{
    (void)ctx;
    uint32_t truth = synth_truth(tokens, n_tokens);
    for (uint32_t v = 0; v < SYNTH_VOCAB; v++) {
        logits_out[v] = 0.05f * (float)(v % 5u);
    }
    logits_out[truth] = 4.0f;
    return 0;
}

typedef struct {
    uint32_t wrong_every;
} SynthDraftCtx;

static int synth_draft_logits(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                              float *logits_out)
{
    const SynthDraftCtx *dc = (const SynthDraftCtx *)ctx;
    uint32_t truth = synth_truth(tokens, n_tokens);
    uint32_t pick = truth;
    if (dc && dc->wrong_every > 0u && (n_tokens % dc->wrong_every) == 0u) {
        pick = (truth + 1u) % SYNTH_VOCAB;
    }
    for (uint32_t v = 0; v < SYNTH_VOCAB; v++) {
        logits_out[v] = 0.0f;
    }
    logits_out[pick] = 5.0f;
    return 0;
}

static int verifier_only_greedy(const WuBuFlexModel *model,
                                const uint32_t *prompt, uint32_t prompt_len,
                                uint32_t max_new, uint32_t *out)
{
    WuBuGenConfig gc;
    memset(&gc, 0, sizeof(gc));
    gc.max_new_tokens = max_new;
    wubu_sampler_config_default(&gc.sampler);
    gc.sampler.kind = WUBU_SAMPLE_GREEDY;
    gc.sampler.temperature = 0.0f;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 1234u);
    uint32_t n = 0u;
    if (wubu_flex_generate(model, prompt, prompt_len, &gc, &rng,
                           out, max_new, &n, NULL) != 0) {
        return -1;
    }
    return (int)n;
}

static void test_mtp_synth_exactness(void)
{
    WuBuFlexModel model;
    memset(&model, 0, sizeof(model));
    model.vocab = SYNTH_VOCAB;
    model.next_logits = synth_target_logits;

    SynthDraftCtx dctx;
    dctx.wrong_every = 5u;

    WuBuMtpSpecConfig cfg;
    wubu_mtp_spec_config_default(&cfg);
    cfg.max_new_tokens = 16u;
    cfg.n_draft = 4u;
    cfg.greedy = 1u;
    cfg.draft_logits = synth_draft_logits;
    cfg.draft_ctx = &dctx;

    const uint32_t prompts = 64u;
    uint32_t prompts_matched = 0u;
    uint64_t accepted_total = 0u;
    uint64_t passes_total = 0u;
    uint64_t draft_total = 0u;
    for (uint32_t p = 0; p < prompts; p++) {
        uint32_t prompt[4] = { p % SYNTH_VOCAB, (p * 3u + 1u) % SYNTH_VOCAB,
                               (p * 5u + 2u) % SYNTH_VOCAB,
                               (p * 7u + 4u) % SYNTH_VOCAB };
        uint32_t ref[16];
        uint32_t got[16];
        int ref_n = verifier_only_greedy(&model, prompt, 4u, 16u, ref);
        uint32_t got_n = 0u;
        WuBuMtpSpecStats st;
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, 99u + p);
        int rc = wubu_mtp_spec_decode(&model, prompt, 4u, &cfg, &rng,
                                      got, 16u, &got_n, &st);
        int same = (rc == 0 && ref_n == (int)got_n && got_n == 16u);
        for (uint32_t i = 0; same && i < got_n; i++) {
            same = (ref[i] == got[i]);
        }
        if (same) {
            prompts_matched++;
        }
        accepted_total += st.accepted_tokens;
        passes_total += st.verifier_passes;
        draft_total += st.draft_tokens;
    }
    double accepted_per_pass = passes_total > 0u
        ? (double)accepted_total / (double)passes_total : 0.0;
    printf("[metric] mtp_synth prompts=%u exact_match=%.4f accepted_per_pass=%.3f "
           "draft_tokens=%llu verifier_passes=%llu\n",
           prompts, (double)prompts_matched / (double)prompts, accepted_per_pass,
           (unsigned long long)draft_total, (unsigned long long)passes_total);
    CHECK(prompts_matched == prompts, "synth MTP greedy decode is verifier-exact");
    CHECK(accepted_per_pass >= 1.25, "synth MTP accepted tokens per verifier pass >= 1.25");
    CHECK(draft_total > 0u && passes_total > 0u, "synth MTP stats populated");
}

/* ======================================================================== */
/* 3. Real WuBuMtp draft head + lag-2 teacher                               */
/* ======================================================================== */

#define MTP_TEST_VOCAB 16u

static void gen_lag2_stream(uint32_t *tokens, size_t T, uint32_t seed0,
                            uint32_t seed1, uint64_t noise_seed)
{
    if (T == 0u) {
        return;
    }
    tokens[0] = seed0 % MTP_TEST_VOCAB;
    if (T == 1u) {
        return;
    }
    tokens[1] = seed1 % MTP_TEST_VOCAB;
    uint64_t rng = noise_seed ? noise_seed : 1u;
    for (size_t i = 2; i < T; i++) {
        uint32_t step = 1u;
        uint64_t r = wubu_flex_splitmix64(&rng);
        if ((r & 31u) == 0u) {
            step = 1u + (uint32_t)((r >> 8) % (MTP_TEST_VOCAB - 1u));
        }
        tokens[i] = (tokens[i - 2u] + step) % MTP_TEST_VOCAB;
    }
}

static int lag2_teacher_logits(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                               float *logits_out)
{
    (void)ctx;
    uint32_t pred = n_tokens >= 2u ? (tokens[n_tokens - 2u] + 1u) % MTP_TEST_VOCAB : 0u;
    for (uint32_t v = 0; v < MTP_TEST_VOCAB; v++) {
        logits_out[v] = 0.0f;
    }
    logits_out[pred] = 5.0f;
    return 0;
}

typedef struct {
    const WuBuMtp *mtp;
    uint32_t vocab;
    double *hidden;
} MtpHeadCtx;

/* Head 0 of the trained WuBuMtp: predict tokens[t+1] from the causal hidden
 * state at position t.  Mirrors mtp_compute() without touching gradients. */
static int mtp_head0_logits(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                            float *logits_out)
{
    const MtpHeadCtx *hc = (const MtpHeadCtx *)ctx;
    const WuBuMtp *m = hc->mtp;
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size;
    size_t d = cfg->d_model;
    size_t W = cfg->context_window;
    if (n_tokens == 0u || V != hc->vocab) {
        return -1;
    }
    size_t t = (size_t)n_tokens - 1u;
    double *h = hc->hidden;
    const double *e_cur = m->embed + (size_t)(tokens[t] % V) * d;
    for (size_t j = 0; j < d; j++) {
        h[j] = e_cur[j];
    }
    size_t wmax = (W < t) ? W : t;
    for (size_t w = 1u; w <= wmax; w++) {
        const double *e_prev = m->embed + (size_t)(tokens[t - w] % V) * d;
        const double *cw = m->ctx_w + (w - 1u) * d;
        for (size_t j = 0; j < d; j++) {
            h[j] += cw[j] * e_prev[j];
        }
    }
    for (size_t v = 0; v < V; v++) {
        const double *row = m->w_head + v * d;
        double z = m->b_head[v];
        for (size_t j = 0; j < d; j++) {
            z += row[j] * h[j];
        }
        logits_out[v] = (float)z;
    }
    return 0;
}

static void test_real_mtp_draft_exactness(void)
{
    WuBuMtpCfg mcfg;
    wubu_mtp_default_cfg(&mcfg);
    mcfg.vocab_size = MTP_TEST_VOCAB;
    mcfg.d_model = 16u;
    mcfg.n_heads = 2u;
    mcfg.context_window = 2u;
    mcfg.init_std = 0.05;

    WuBuMtp mtp;
    int init_rc = wubu_mtp_init(&mtp, &mcfg, 777u);
    CHECK(init_rc == 0, "WuBuMtp draft init");
    if (init_rc != 0) {
        return;
    }

    size_t T = 256u;
    uint32_t *tokens = (uint32_t *)calloc(T, sizeof(uint32_t));
    if (!tokens) {
        wubu_mtp_destroy(&mtp);
        CHECK(0, "WuBuMtp draft token alloc");
        return;
    }
    gen_lag2_stream(tokens, T, 0u, 8u, 0x51u);

    double loss = 0.0;
    int train_ok = 1;
    for (int step = 0; step < 90; step++) {
        if (wubu_mtp_loss_and_grad(&mtp, tokens, T, &loss, NULL) != 0 ||
            wubu_mtp_adam_step(&mtp, 0.05, 0.9, 0.999, 1e-9, 1e-4) != 0) {
            train_ok = 0;
            break;
        }
    }
    CHECK(train_ok, "WuBuMtp draft trains on lag-2 stream");
    CHECK(isfinite(loss), "WuBuMtp training loss finite");
    free(tokens);

    MtpHeadCtx hc;
    memset(&hc, 0, sizeof(hc));
    hc.mtp = &mtp;
    hc.vocab = MTP_TEST_VOCAB;
    hc.hidden = (double *)calloc(mcfg.d_model, sizeof(double));
    if (!hc.hidden) {
        wubu_mtp_destroy(&mtp);
        CHECK(0, "WuBuMtp draft hidden scratch alloc");
        return;
    }

    WuBuFlexModel target;
    memset(&target, 0, sizeof(target));
    target.vocab = MTP_TEST_VOCAB;
    target.next_logits = lag2_teacher_logits;

    WuBuMtpSpecConfig cfg;
    wubu_mtp_spec_config_default(&cfg);
    cfg.max_new_tokens = 12u;
    cfg.n_draft = 4u;
    cfg.greedy = 1u;
    cfg.draft_logits = mtp_head0_logits;
    cfg.draft_ctx = &hc;

    uint32_t prompts_matched = 0u;
    uint64_t accepted_total = 0u;
    uint64_t passes_total = 0u;
    const uint32_t prompts = 32u;
    for (uint32_t p = 0; p < prompts; p++) {
        uint32_t prompt[4] = { (p * 3u) % MTP_TEST_VOCAB,
                               (p * 5u + 1u) % MTP_TEST_VOCAB,
                               (p * 7u + 2u) % MTP_TEST_VOCAB,
                               (p * 11u + 4u) % MTP_TEST_VOCAB };
        uint32_t ref[12];
        uint32_t got[12];
        int ref_n = verifier_only_greedy(&target, prompt, 4u, 12u, ref);
        uint32_t got_n = 0u;
        WuBuMtpSpecStats st;
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, 500u + p);
        int rc = wubu_mtp_spec_decode(&target, prompt, 4u, &cfg, &rng,
                                      got, 12u, &got_n, &st);
        int same = (rc == 0 && ref_n == (int)got_n && got_n == 12u);
        for (uint32_t i = 0; same && i < got_n; i++) {
            same = (ref[i] == got[i]);
        }
        if (same) {
            prompts_matched++;
        }
        accepted_total += st.accepted_tokens;
        passes_total += st.verifier_passes;
    }
    double acc_per_pass = passes_total > 0u
        ? (double)accepted_total / (double)passes_total : 0.0;
    printf("[metric] mtp_real_draft prompts=%u exact_match=%.4f accepted_per_pass=%.3f\n",
           prompts, (double)prompts_matched / (double)prompts, acc_per_pass);
    CHECK(prompts_matched == prompts, "real WuBuMtp draft greedy decode is verifier-exact");
    CHECK(acc_per_pass > 0.0, "real WuBuMtp draft yields accepted tokens");

    free(hc.hidden);
    wubu_mtp_destroy(&mtp);
}

/* ======================================================================== */
/* 4. MLA latent-KV budget and KV cache layouts                            */
/* ======================================================================== */

static void test_mla_kv_budget(void)
{
    WuBuMlaKvBudgetConfig cfg;
    wubu_mla_kv_budget_config_default(&cfg);
    cfg.n_layers = 4u;
    cfg.n_heads = 8u;
    cfg.d_head = 64u;
    cfg.d_latent = 64u;
    cfg.d_rope = 16u;
    cfg.max_seq = 512u;
    cfg.bytes_per_elem = 4u;

    WuBuMlaKvBudget b;
    int rc = wubu_mla_kv_budget(&cfg, &b);
    CHECK(rc == 0, "MLA KV budget computed");
    CHECK_NEAR(b.compression_ratio, 12.8, 1e-6, "MLA KV compression ratio 12.8");
    CHECK(b.compression_ratio >= 2.0, "MLA KV compression ratio >= 2.0");
    CHECK(b.full_bytes_per_token == 2ull * 8u * 64u * 4u * 4u,
          "MLA full per-token bytes");
    CHECK(b.latent_bytes_per_token == (64ull + 16ull) * 4u * 4u,
          "MLA latent per-token bytes");
    CHECK(b.full_total_bytes == b.full_bytes_per_token * 512u,
          "MLA full total bytes");
    CHECK(b.latent_total_bytes == b.latent_bytes_per_token * 512u,
          "MLA latent total bytes");
    CHECK(b.saved_total_bytes == b.full_total_bytes - b.latent_total_bytes,
          "MLA saved bytes");

    /* Degenerate budgets fail loudly. */
    WuBuMlaKvBudgetConfig bad = cfg;
    bad.n_heads = 0u;
    CHECK(wubu_mla_kv_budget(&bad, &b) != 0, "MLA budget rejects zero heads");
    bad = cfg;
    bad.d_latent = 0u;
    CHECK(wubu_mla_kv_budget(&bad, &b) != 0, "MLA budget rejects zero latent");
    bad = cfg;
    bad.max_seq = 0u;
    CHECK(wubu_mla_kv_budget(&bad, &b) != 0, "MLA budget rejects zero seq");

    /* Full vs latent cache allocation sizes obey the budget. */
    WuBuFlexKvCacheConfig ccfg;
    wubu_flex_kv_cache_config_default(&ccfg);
    ccfg.n_layers = 2u;
    ccfg.n_heads = 4u;
    ccfg.d_head = 32u;
    ccfg.d_latent = 32u;
    ccfg.d_rope = 8u;
    ccfg.cap_tokens = 128u;
    ccfg.bytes_per_elem = 4u;

    WuBuFlexKvCache full;
    WuBuFlexKvCache latent;
    ccfg.latent_kv = 0u;
    int full_rc = wubu_flex_kv_cache_init(&full, &ccfg);
    ccfg.latent_kv = 1u;
    int latent_rc = wubu_flex_kv_cache_init(&latent, &ccfg);
    CHECK(full_rc == 0 && latent_rc == 0, "KV caches allocate");
    if (full_rc == 0 && latent_rc == 0) {
        CHECK(full.bytes > latent.bytes, "latent KV cache smaller than full KV");
        CHECK(full.latent_kv == 0u && latent.latent_kv == 1u, "KV cache mode flags");
        double ratio = (double)full.bytes / (double)latent.bytes;
        CHECK_NEAR(ratio, 6.4, 1e-6, "KV cache allocation ratio matches budget");
    }
    wubu_flex_kv_cache_free(&full);
    wubu_flex_kv_cache_free(&latent);

    /* Invalid cache config (zero cap) fails loudly. */
    WuBuFlexKvCache bad_cache;
    ccfg.cap_tokens = 0u;
    CHECK(wubu_flex_kv_cache_init(&bad_cache, &ccfg) != 0,
          "KV cache rejects zero capacity");

    /* Budget accounting inside the speculative decoder. */
    WuBuFlexModel model;
    memset(&model, 0, sizeof(model));
    model.vocab = SYNTH_VOCAB;
    model.next_logits = synth_target_logits;
    SynthDraftCtx dctx;
    dctx.wrong_every = 5u;
    WuBuMtpSpecConfig scfg;
    wubu_mtp_spec_config_default(&scfg);
    scfg.max_new_tokens = 8u;
    scfg.n_draft = 4u;
    scfg.greedy = 1u;
    scfg.draft_logits = synth_draft_logits;
    scfg.draft_ctx = &dctx;
    scfg.mla_kv = &cfg;
    uint32_t prompt[4] = { 1u, 2u, 3u, 4u };
    uint32_t out[8];
    uint32_t out_len = 0u;
    WuBuMtpSpecStats st;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 17u);
    int drc = wubu_mtp_spec_decode(&model, prompt, 4u, &scfg, &rng,
                                   out, 8u, &out_len, &st);
    CHECK(drc == 0 && out_len == 8u, "MTP decoder with MLA budget completes");
    CHECK_NEAR(st.kv_compression_ratio, 12.8, 1e-6,
               "MTP decoder reports MLA compression ratio");
    CHECK(st.latent_kv_bytes > 0u && st.latent_kv_bytes < st.full_kv_bytes,
          "MTP decoder reports latent KV savings");
    CHECK(st.n_processed_tokens == 12u, "MTP decoder processed token count");
}

/* ======================================================================== */
/* 5. Argument validation and stochastic mode                              */
/* ======================================================================== */

static void test_decoder_edges(void)
{
    WuBuFlexModel model;
    memset(&model, 0, sizeof(model));
    model.vocab = SYNTH_VOCAB;
    model.next_logits = synth_target_logits;
    SynthDraftCtx dctx;
    dctx.wrong_every = 4u;

    WuBuMtpSpecConfig cfg;
    wubu_mtp_spec_config_default(&cfg);
    cfg.draft_logits = synth_draft_logits;
    cfg.draft_ctx = &dctx;

    uint32_t prompt[3] = { 0u, 1u, 2u };
    uint32_t out[8];
    uint32_t out_len = 0u;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 42u);

    WuBuMtpSpecConfig bad = cfg;
    bad.n_draft = 0u;
    CHECK(wubu_mtp_spec_decode(&model, prompt, 3u, &bad, &rng, out, 8u,
                               &out_len, NULL) != 0,
          "MTP decoder rejects zero draft count");
    bad = cfg;
    bad.n_draft = WUBU_MTP_DRAFT_MAX + 1u;
    CHECK(wubu_mtp_spec_decode(&model, prompt, 3u, &bad, &rng, out, 8u,
                               &out_len, NULL) != 0,
          "MTP decoder rejects oversized draft count");

    WuBuMtpSpecConfig zero = cfg;
    zero.max_new_tokens = 0u;
    CHECK(wubu_mtp_spec_decode(&model, prompt, 3u, &zero, &rng, out, 8u,
                               &out_len, NULL) == 0 && out_len == 0u,
          "MTP decoder handles zero max_new_tokens");

    /* Stochastic mode goes through the lossless wubu_speculative_verify path. */
    WuBuMtpSpecConfig stoch = cfg;
    stoch.max_new_tokens = 8u;
    stoch.n_draft = 3u;
    stoch.greedy = 0u;
    WuBuMtpSpecStats st;
    int rc = wubu_mtp_spec_decode(&model, prompt, 3u, &stoch, &rng, out, 8u,
                                  &out_len, &st);
    CHECK(rc == 0 && out_len == 8u, "MTP stochastic decode completes");
    CHECK(isfinite(st.acceptance_rate) && st.verifier_passes > 0u,
          "MTP stochastic stats finite");

    /* Fallback draft = target itself: every drafted token must be accepted. */
    WuBuMtpSpecConfig self = cfg;
    self.max_new_tokens = 8u;
    self.n_draft = 4u;
    self.greedy = 1u;
    self.draft_logits = NULL;
    self.draft_ctx = NULL;
    WuBuMtpSpecStats sst;
    rc = wubu_mtp_spec_decode(&model, prompt, 3u, &self, &rng, out, 8u,
                              &out_len, &sst);
    CHECK(rc == 0 && out_len == 8u, "MTP self-draft decode completes");
    CHECK(sst.accepted_per_pass >= 3.0, "self-draft accepts every draft token");

    /* Stop token halts generation right after emission. */
    WuBuMtpSpecConfig stop = cfg;
    stop.max_new_tokens = 8u;
    stop.n_draft = 2u;
    stop.greedy = 1u;
    stop.has_stop_token = 1u;
    stop.stop_token = 0u;
    uint32_t stop_out[8];
    uint32_t stop_len = 0u;
    rc = wubu_mtp_spec_decode(&model, prompt, 3u, &stop, &rng,
                              stop_out, 8u, &stop_len, NULL);
    CHECK(rc == 0 && stop_len <= 8u, "MTP stop-token decode completes");
    if (stop_len > 0u) {
        int found = 0;
        for (uint32_t i = 0; i < stop_len; i++) {
            if (stop_out[i] == 0u) {
                found = 1;
                CHECK(i + 1u == stop_len, "stop token is the final emitted token");
            }
        }
        (void)found;
    }
}

/* ======================================================================== */
/* 6. Gate benchmark modes                                                  */
/* ======================================================================== */

#define BENCH_CTX_CAP 4096u

typedef struct {
    WuBuModel *model;
    uint32_t   active_loops;
    uint8_t    bytes[BENCH_CTX_CAP];
} BenchModelCtx;

static int bench_next_logits(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                             float *logits_out)
{
    BenchModelCtx *bc = (BenchModelCtx *)ctx;
    uint32_t n = n_tokens;
    if (n == 0u) {
        bc->bytes[0] = (uint8_t)'\n';
        n = 1u;
    } else {
        if (n > BENCH_CTX_CAP) {
            return -1;
        }
        for (uint32_t i = 0; i < n; i++) {
            bc->bytes[i] = (uint8_t)(tokens[i] & 0xFFu);
        }
    }
    if (wubu_seq_logits(bc->model, bc->bytes, (size_t)n, bc->active_loops,
                        logits_out) != 0) {
        return -1;
    }
    return 0;
}

static int bench_greedy(const BenchModelCtx *bc, const uint32_t *prompt,
                        uint32_t prompt_len, uint32_t max_new, uint32_t *out)
{
    uint32_t ids[BENCH_CTX_CAP];
    if (prompt_len + max_new > BENCH_CTX_CAP) {
        return -1;
    }
    memcpy(ids, prompt, (size_t)prompt_len * sizeof(uint32_t));
    uint32_t total = prompt_len;
    float logits[WUBU_MODEL_VOCAB];
    for (uint32_t step = 0; step < max_new; step++) {
        if (bench_next_logits((void *)bc, ids, total, logits) != 0) {
            return -1;
        }
        uint32_t tok = 0u;
        if (wubu_argmax(logits, WUBU_MODEL_VOCAB, &tok) != 0) {
            return -1;
        }
        out[step] = tok;
        ids[total++] = tok;
    }
    return (int)max_new;
}

static int train_mtp_bytes(WuBuMtp *mtp, const uint8_t *corpus, size_t len,
                           uint32_t steps, uint32_t window)
{
    if (!mtp || !corpus || len == 0u || window == 0u) {
        return -1;
    }
    if ((size_t)window > len) {
        window = (uint32_t)len;
    }
    uint32_t *toks = (uint32_t *)calloc(window, sizeof(uint32_t));
    if (!toks) {
        return -1;
    }
    size_t span = len - (size_t)window + 1u;
    size_t offset = 0u;
    double loss = 0.0;
    int ok = 0;
    for (uint32_t step = 0; step < steps; step++) {
        for (uint32_t i = 0; i < window; i++) {
            toks[i] = (uint32_t)corpus[offset + (size_t)i];
        }
        if (wubu_mtp_loss_and_grad(mtp, toks, window, &loss, NULL) != 0 ||
            wubu_mtp_adam_step(mtp, 0.05, 0.9, 0.999, 1e-9, 1e-4) != 0) {
            break;
        }
        offset = (offset + 53u) % span;
        if (step + 1u == steps) {
            ok = 1;
        }
    }
    free(toks);
    return ok ? 0 : -1;
}

static uint8_t *read_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz <= 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static int run_bench(const char *model_path, const char *corpus_path,
                     uint32_t prompt_count, uint32_t max_new,
                     uint32_t draft_tokens, uint32_t mtp_steps,
                     const char *json_out)
{
    size_t corpus_len = 0u;
    uint8_t *corpus = read_file(corpus_path, &corpus_len);
    if (!corpus) {
        fprintf(stderr, "test_mtp_spec: cannot read corpus %s\n", corpus_path);
        return 1;
    }
    WuBuModel model;
    memset(&model, 0, sizeof(model));
    if (wubu_load(&model, model_path) != 0) {
        fprintf(stderr, "test_mtp_spec: cannot load model %s\n", model_path);
        free(corpus);
        return 1;
    }

    WuBuMtpCfg mcfg;
    wubu_mtp_default_cfg(&mcfg);
    mcfg.vocab_size = WUBU_MODEL_VOCAB;
    mcfg.d_model = 16u;
    mcfg.n_heads = 3u;
    mcfg.context_window = 4u;
    mcfg.init_std = 0.05;

    WuBuMtp mtp;
    if (wubu_mtp_init(&mtp, &mcfg, 2026u) != 0) {
        fprintf(stderr, "test_mtp_spec: WuBuMtp init failed\n");
        wubu_free(&model);
        free(corpus);
        return 1;
    }
    uint32_t window = corpus_len >= 128u ? 128u : (uint32_t)corpus_len;
    int trc = train_mtp_bytes(&mtp, corpus, corpus_len, mtp_steps, window);
    if (trc != 0) {
        fprintf(stderr, "test_mtp_spec: WuBuMtp training failed\n");
        wubu_mtp_destroy(&mtp);
        wubu_free(&model);
        free(corpus);
        return 1;
    }

    MtpHeadCtx hc;
    memset(&hc, 0, sizeof(hc));
    hc.mtp = &mtp;
    hc.vocab = WUBU_MODEL_VOCAB;
    hc.hidden = (double *)calloc(mcfg.d_model, sizeof(double));
    if (!hc.hidden) {
        wubu_mtp_destroy(&mtp);
        wubu_free(&model);
        free(corpus);
        return 1;
    }

    BenchModelCtx bc;
    memset(&bc, 0, sizeof(bc));
    bc.model = &model;
    bc.active_loops = 1u;

    WuBuFlexModel fm;
    memset(&fm, 0, sizeof(fm));
    fm.vocab = WUBU_MODEL_VOCAB;
    fm.max_ctx = 0u;
    fm.ctx = &bc;
    fm.next_logits = bench_next_logits;

    /* Derive the MLA latent-KV budget from the loaded model config. */
    WuBuMlaKvBudgetConfig kb;
    memset(&kb, 0, sizeof(kb));
    kb.n_layers = model.cfg.n_layers;
    kb.n_heads = model.cfg.n_heads;
    kb.d_head = model.cfg.n_heads ? (model.cfg.d_model / model.cfg.n_heads) : model.cfg.d_model;
    kb.d_latent = model.cfg.mla_rank ? model.cfg.mla_rank : model.cfg.d_model;
    uint32_t dh = kb.d_head ? kb.d_head : 1u;
    uint32_t rope = model.cfg.mla_rope_dim;
    if (rope == 0u) {
        rope = (kb.d_latent / 2u) & ~1u;
        if (rope < 2u) {
            rope = 2u;
        }
    }
    if (rope > dh) {
        rope = dh;
    }
    if ((rope & 1u) != 0u) {
        rope &= ~1u;
    }
    kb.d_rope = rope;
    kb.max_seq = model.cfg.ctx_len ? model.cfg.ctx_len : 64u;
    kb.bytes_per_elem = (uint32_t)sizeof(float);

    WuBuMtpSpecConfig scfg;
    wubu_mtp_spec_config_default(&scfg);
    scfg.max_new_tokens = max_new;
    scfg.n_draft = draft_tokens;
    scfg.greedy = 1u;
    scfg.draft_logits = mtp_head0_logits;
    scfg.draft_ctx = &hc;
    scfg.mla_kv = &kb;

    static const uint32_t prompt_len = 8u;
    uint32_t prompts_matched = 0u;
    uint64_t total_passes = 0u;
    uint64_t total_drafts = 0u;
    uint64_t total_accepted = 0u;
    uint64_t total_emitted = 0u;
    uint64_t total_target_calls = 0u;
    uint32_t dense_compression_valid = 0u;
    double compression = 0.0;
    uint64_t full_kv_bytes = 0u;
    uint64_t latent_kv_bytes = 0u;
    uint32_t processed_tokens = 0u;

    uint32_t *prompt = (uint32_t *)calloc(prompt_len, sizeof(uint32_t));
    uint32_t *ref = (uint32_t *)calloc(max_new, sizeof(uint32_t));
    uint32_t *got = (uint32_t *)calloc(max_new, sizeof(uint32_t));
    if (!prompt || !ref || !got) {
        free(prompt);
        free(ref);
        free(got);
        free(hc.hidden);
        wubu_mtp_destroy(&mtp);
        wubu_free(&model);
        free(corpus);
        return 1;
    }

    size_t span = corpus_len > prompt_len ? corpus_len - prompt_len : 1u;
    for (uint32_t p = 0; p < prompt_count; p++) {
        size_t off = ((size_t)p * 37u + 11u) % span;
        for (uint32_t i = 0; i < prompt_len; i++) {
            prompt[i] = (uint32_t)corpus[off + i];
        }
        int ref_n = bench_greedy(&bc, prompt, prompt_len, max_new, ref);
        WuBuMtpSpecStats st;
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, 1000u + p);
        uint32_t got_n = 0u;
        int rc = wubu_mtp_spec_decode(&fm, prompt, prompt_len, &scfg, &rng,
                                      got, max_new, &got_n, &st);
        int same = (rc == 0 && ref_n == (int)got_n && got_n == max_new);
        for (uint32_t i = 0; same && i < got_n; i++) {
            same = (ref[i] == got[i]);
        }
        if (same) {
            prompts_matched++;
        }
        total_passes += st.verifier_passes;
        total_drafts += st.draft_tokens;
        total_accepted += st.accepted_tokens;
        total_emitted += st.emitted_tokens;
        total_target_calls += st.target_calls;
        if (st.n_processed_tokens > processed_tokens) {
            processed_tokens = st.n_processed_tokens;
        }
        if (st.kv_compression_ratio > 0.0) {
            compression = st.kv_compression_ratio;
            full_kv_bytes = st.full_kv_bytes;
            latent_kv_bytes = st.latent_kv_bytes;
            dense_compression_valid = 1u;
        }
    }

    double exact_match = prompt_count > 0u
        ? (double)prompts_matched / (double)prompt_count : 0.0;
    double accepted_per_pass = total_passes > 0u
        ? (double)total_accepted / (double)total_passes : 0.0;
    double acceptance_rate = total_drafts > 0u
        ? (double)total_accepted / (double)total_drafts : 0.0;
    double speedup = total_passes > 0u
        ? (double)total_emitted / (double)total_passes : 0.0;
    (void)dense_compression_valid;

    printf("[metric] mtp_spec_bench prompts=%u matched=%u exact_match=%.4f "
           "accepted_per_pass=%.4f acceptance_rate=%.4f speedup=%.4f "
           "kv_compression=%.4f\n",
           prompt_count, prompts_matched, exact_match, accepted_per_pass,
           acceptance_rate, speedup, compression);

    if (json_out) {
        FILE *fp = fopen(json_out, "w");
        if (!fp) {
            fprintf(stderr, "test_mtp_spec: cannot open json_out %s\n", json_out);
        } else {
            fprintf(fp,
                    "{\n"
                    "  \"schema\": \"wubu.mtp_spec.bench\",\n"
                    "  \"prompts\": %u,\n"
                    "  \"prompts_matched\": %u,\n"
                    "  \"exact_match\": %.9f,\n"
                    "  \"accepted_per_pass\": %.9f,\n"
                    "  \"acceptance_rate\": %.9f,\n"
                    "  \"speedup\": %.9f,\n"
                    "  \"draft_tokens\": %llu,\n"
                    "  \"accepted_tokens\": %llu,\n"
                    "  \"verifier_passes\": %llu,\n"
                    "  \"emitted_tokens\": %llu,\n"
                    "  \"target_calls\": %llu,\n"
                    "  \"mla_kv_compression\": %.9f,\n"
                    "  \"full_kv_bytes\": %llu,\n"
                    "  \"latent_kv_bytes\": %llu,\n"
                    "  \"processed_tokens\": %u,\n"
                    "  \"mtp_steps\": %u,\n"
                    "  \"draft_tokens_per_pass\": %u,\n"
                    "  \"max_new_tokens\": %u\n"
                    "}\n",
                    prompt_count, prompts_matched, exact_match, accepted_per_pass,
                    acceptance_rate, speedup,
                    (unsigned long long)total_drafts,
                    (unsigned long long)total_accepted,
                    (unsigned long long)total_passes,
                    (unsigned long long)total_emitted,
                    (unsigned long long)total_target_calls,
                    compression,
                    (unsigned long long)full_kv_bytes,
                    (unsigned long long)latent_kv_bytes,
                    processed_tokens, mtp_steps, draft_tokens, max_new);
            fclose(fp);
        }
    }

    free(prompt);
    free(ref);
    free(got);
    free(hc.hidden);
    wubu_mtp_destroy(&mtp);
    wubu_free(&model);
    free(corpus);
    return 0;
}

static long read_peak_rss_kb(void)
{
#if defined(__unix__) || defined(__APPLE__)
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[256];
        long kb = -1;
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "VmHWM:", 6) == 0) {
                long val = 0;
                if (sscanf(line + 6, "%ld", &val) == 1) {
                    kb = val;
                }
                break;
            }
        }
        fclose(fp);
        if (kb > 0) {
            return kb;
        }
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return ru.ru_maxrss;
    }
#endif
    return 0;
}

static int run_kv_rss(const char *mode, const char *json_out)
{
    uint8_t latent = (strcmp(mode, "latent") == 0) ? 1u : 0u;
    WuBuFlexKvCacheConfig cfg;
    wubu_flex_kv_cache_config_default(&cfg);
    cfg.n_layers = 8u;
    cfg.n_heads = 8u;
    cfg.d_head = 64u;
    cfg.d_latent = 64u;
    cfg.d_rope = 16u;
    cfg.cap_tokens = 2048u;
    cfg.bytes_per_elem = 4u;
    cfg.latent_kv = latent;

    WuBuFlexKvCache cache;
    int rc = wubu_flex_kv_cache_init(&cache, &cfg);
    if (rc != 0) {
        fprintf(stderr, "test_mtp_spec: KV cache init failed (%d)\n", rc);
        return 1;
    }
    long peak_kb = read_peak_rss_kb();
    printf("[metric] kv_rss mode=%s cache_bytes=%zu peak_rss_kb=%ld\n",
           latent ? "latent" : "full", cache.bytes, peak_kb);
    if (json_out) {
        FILE *fp = fopen(json_out, "w");
        if (!fp) {
            fprintf(stderr, "test_mtp_spec: cannot open json_out %s\n", json_out);
        } else {
            fprintf(fp,
                    "{\n"
                    "  \"schema\": \"wubu.mtp_spec.kv_rss\",\n"
                    "  \"mode\": \"%s\",\n"
                    "  \"cache_bytes\": %zu,\n"
                    "  \"peak_rss_kb\": %ld\n"
                    "}\n",
                    latent ? "latent" : "full", cache.bytes, peak_kb);
            fclose(fp);
        }
    }
    wubu_flex_kv_cache_free(&cache);
    return 0;
}

/* ======================================================================== */
/* Self-test driver                                                         */
/* ======================================================================== */

static int run_self_tests(void)
{
    test_greedy_verify_mechanics();
    test_mtp_synth_exactness();
    test_real_mtp_draft_exactness();
    test_mla_kv_budget();
    test_decoder_edges();
    printf("[test_mtp_spec] focused=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) {
            const char *model_path = NULL;
            const char *corpus_path = NULL;
            const char *json_out = NULL;
            uint32_t prompts = 64u;
            uint32_t max_new = 16u;
            uint32_t drafts = 4u;
            uint32_t mtp_steps = 120u;
            for (int j = i + 1; j < argc; j++) {
                if (strcmp(argv[j], "--model") == 0 && j + 1 < argc) {
                    model_path = argv[++j];
                } else if (strcmp(argv[j], "--corpus") == 0 && j + 1 < argc) {
                    corpus_path = argv[++j];
                } else if (strcmp(argv[j], "--prompts") == 0 && j + 1 < argc) {
                    prompts = (uint32_t)strtoul(argv[++j], NULL, 10);
                } else if (strcmp(argv[j], "--max-new") == 0 && j + 1 < argc) {
                    max_new = (uint32_t)strtoul(argv[++j], NULL, 10);
                } else if (strcmp(argv[j], "--draft-tokens") == 0 && j + 1 < argc) {
                    drafts = (uint32_t)strtoul(argv[++j], NULL, 10);
                } else if (strcmp(argv[j], "--mtp-steps") == 0 && j + 1 < argc) {
                    mtp_steps = (uint32_t)strtoul(argv[++j], NULL, 10);
                } else if (strcmp(argv[j], "--json-out") == 0 && j + 1 < argc) {
                    json_out = argv[++j];
                }
            }
            if (!model_path || !corpus_path) {
                fprintf(stderr, "test_mtp_spec: --bench needs --model and --corpus\n");
                return 2;
            }
            return run_bench(model_path, corpus_path, prompts, max_new,
                             drafts, mtp_steps, json_out);
        }
        if (strcmp(argv[i], "--kv-rss") == 0 && i + 1 < argc) {
            const char *mode = argv[i + 1];
            const char *json_out = NULL;
            for (int j = i + 2; j < argc; j++) {
                if (strcmp(argv[j], "--json-out") == 0 && j + 1 < argc) {
                    json_out = argv[++j];
                }
            }
            return run_kv_rss(mode, json_out);
        }
    }
    return run_self_tests();
}
