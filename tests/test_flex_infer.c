/*
 * test_flex_infer.c -- Deterministic gates for WuBu flexible multi-mode
 * inference & decoding.
 *
 * Pure C11, builds clean under -O2 -Wall -Wextra -Werror and under
 * -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror.
 */
#include "wubu_flex_infer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= tol) {                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

/* ======================================================================== */
/* Strict JSON validator (independent of the grammar implementation)        */
/* ======================================================================== */

typedef struct {
    const char *s;
    uint32_t n;
    uint32_t pos;
} JsonView;

static void jv_ws(JsonView *v)
{
    while (v->pos < v->n) {
        char c = v->s[v->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            v->pos++;
        } else {
            break;
        }
    }
}

static int jv_string(JsonView *v)
{
    if (v->pos >= v->n || v->s[v->pos] != '"') {
        return 0;
    }
    v->pos++;
    while (v->pos < v->n) {
        unsigned char c = (unsigned char)v->s[v->pos++];
        if (c == '"') {
            return 1;
        }
        if (c < 0x20u) {
            return 0;
        }
        if (c == '\\') {
            if (v->pos >= v->n) {
                return 0;
            }
            char e = v->s[v->pos++];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' ||
                e == 'n' || e == 'r' || e == 't') {
                continue;
            }
            if (e == 'u') {
                for (int i = 0; i < 4; i++) {
                    if (v->pos >= v->n) {
                        return 0;
                    }
                    char h = v->s[v->pos++];
                    int ok = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') ||
                             (h >= 'A' && h <= 'F');
                    if (!ok) {
                        return 0;
                    }
                }
                continue;
            }
            return 0;
        }
    }
    return 0;
}

static int jv_number(JsonView *v)
{
    if (v->pos < v->n && v->s[v->pos] == '-') {
        v->pos++;
    }
    if (v->pos >= v->n) {
        return 0;
    }
    if (v->s[v->pos] == '0') {
        v->pos++;
    } else if (v->s[v->pos] >= '1' && v->s[v->pos] <= '9') {
        v->pos++;
        while (v->pos < v->n && v->s[v->pos] >= '0' && v->s[v->pos] <= '9') {
            v->pos++;
        }
    } else {
        return 0;
    }
    if (v->pos < v->n && v->s[v->pos] == '.') {
        v->pos++;
        uint32_t digits = 0;
        while (v->pos < v->n && v->s[v->pos] >= '0' && v->s[v->pos] <= '9') {
            v->pos++;
            digits++;
        }
        if (digits == 0) {
            return 0;
        }
    }
    if (v->pos < v->n && (v->s[v->pos] == 'e' || v->s[v->pos] == 'E')) {
        v->pos++;
        if (v->pos < v->n && (v->s[v->pos] == '+' || v->s[v->pos] == '-')) {
            v->pos++;
        }
        uint32_t digits = 0;
        while (v->pos < v->n && v->s[v->pos] >= '0' && v->s[v->pos] <= '9') {
            v->pos++;
            digits++;
        }
        if (digits == 0) {
            return 0;
        }
    }
    return 1;
}

static int jv_value(JsonView *v, int depth);

static int jv_array(JsonView *v, int depth)
{
    if (v->pos >= v->n || v->s[v->pos] != '[') {
        return 0;
    }
    v->pos++;
    jv_ws(v);
    if (v->pos < v->n && v->s[v->pos] == ']') {
        v->pos++;
        return 1;
    }
    for (;;) {
        if (!jv_value(v, depth + 1)) {
            return 0;
        }
        jv_ws(v);
        if (v->pos >= v->n) {
            return 0;
        }
        if (v->s[v->pos] == ',') {
            v->pos++;
            jv_ws(v);
            continue;
        }
        if (v->s[v->pos] == ']') {
            v->pos++;
            return 1;
        }
        return 0;
    }
}

static int jv_object(JsonView *v, int depth)
{
    if (v->pos >= v->n || v->s[v->pos] != '{') {
        return 0;
    }
    v->pos++;
    jv_ws(v);
    if (v->pos < v->n && v->s[v->pos] == '}') {
        v->pos++;
        return 1;
    }
    for (;;) {
        if (!jv_string(v)) {
            return 0;
        }
        jv_ws(v);
        if (v->pos >= v->n || v->s[v->pos] != ':') {
            return 0;
        }
        v->pos++;
        jv_ws(v);
        if (!jv_value(v, depth + 1)) {
            return 0;
        }
        jv_ws(v);
        if (v->pos >= v->n) {
            return 0;
        }
        if (v->s[v->pos] == ',') {
            v->pos++;
            jv_ws(v);
            continue;
        }
        if (v->s[v->pos] == '}') {
            v->pos++;
            return 1;
        }
        return 0;
    }
}

static int jv_literal(JsonView *v, const char *lit)
{
    size_t len = strlen(lit);
    if (v->pos + len > v->n) {
        return 0;
    }
    if (memcmp(v->s + v->pos, lit, len) != 0) {
        return 0;
    }
    v->pos += (uint32_t)len;
    return 1;
}

static int jv_value(JsonView *v, int depth)
{
    if (depth > 64) {
        return 0;
    }
    jv_ws(v);
    if (v->pos >= v->n) {
        return 0;
    }
    char c = v->s[v->pos];
    if (c == '{') {
        return jv_object(v, depth);
    }
    if (c == '[') {
        return jv_array(v, depth);
    }
    if (c == '"') {
        return jv_string(v);
    }
    if (c == 't') {
        return jv_literal(v, "true");
    }
    if (c == 'f') {
        return jv_literal(v, "false");
    }
    if (c == 'n') {
        return jv_literal(v, "null");
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return jv_number(v);
    }
    return 0;
}

static int json_is_valid(const char *s, uint32_t n)
{
    JsonView v;
    v.s = s;
    v.n = n;
    v.pos = 0;
    jv_ws(&v);
    if (!jv_value(&v, 0)) {
        return 0;
    }
    jv_ws(&v);
    return v.pos == v.n;
}

/* ======================================================================== */
/* Helpers                                                                  */
/* ======================================================================== */

static void fill_random_logits(float *logits, uint32_t vocab, WuBuRng *rng)
{
    for (uint32_t i = 0; i < vocab; i++) {
        logits[i] = (float)(wubu_rng_f64(rng) * 6.0 - 3.0);
    }
}

static void test_rng_and_math(void)
{
    WuBuRng rng;
    wubu_rng_seed(&rng, 12345u);
    double sum = 0.0;
    for (int i = 0; i < 1000; i++) {
        double u = wubu_rng_f64(&rng);
        CHECK(u >= 0.0 && u < 1.0, "rng f64 in [0,1)");
        sum += u;
    }
    CHECK_NEAR(sum / 1000.0, 0.5, 0.05, "rng uniform mean");

    float logits[8] = {3.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f};
    float probs[8];
    CHECK(wubu_softmax(logits, 8u, 1.0f, probs) == 0, "softmax ok");
    double psum = 0.0;
    for (int i = 0; i < 8; i++) {
        psum += (double)probs[i];
    }
    CHECK_NEAR(psum, 1.0, 1e-5, "softmax sums to 1");
    CHECK(wubu_entropy_bits(probs, 8u) > 0.0, "entropy positive");
    uint32_t am = 0u;
    CHECK(wubu_argmax(logits, 8u, &am) == 0 && am == 0u, "argmax top token");

    float p2[8] = {0.0f};
    p2[0] = 0.5f;
    p2[1] = 0.5f;
    CHECK_NEAR(wubu_total_variation(probs, p2, 8u), 0.5 * 1.0, 0.5, "TV bounded");

    /* Poincare ball roundtrips. */
    float tangent[4] = {0.25f, -0.15f, 0.10f, 0.30f};
    float ball_pt[4];
    float back[4];
    CHECK(wubu_poincare_exp0(tangent, 4u, 1.0f, ball_pt) == 0, "exp0 ok");
    CHECK(wubu_poincare_norm(ball_pt, 4u) < 1.0, "ball point inside ball");
    CHECK(wubu_poincare_log0(ball_pt, 4u, 1.0f, back) == 0, "log0 ok");
    for (int i = 0; i < 4; i++) {
        CHECK_NEAR(back[i], tangent[i], 1e-4, "exp0/log0 roundtrip");
    }
    float a[4] = {0.1f, -0.2f, 0.05f, 0.2f};
    float b[4] = {-0.05f, 0.15f, 0.2f, -0.1f};
    float sum_ab[4];
    float neg_a[4];
    float inv[4];
    CHECK(wubu_poincare_mobius_add(a, b, 4u, 1.0f, sum_ab) == 0, "mobius add ok");
    for (int i = 0; i < 4; i++) {
        neg_a[i] = -a[i];
    }
    CHECK(wubu_poincare_mobius_add(neg_a, sum_ab, 4u, 1.0f, inv) == 0, "mobius inverse ok");
    for (int i = 0; i < 4; i++) {
        CHECK_NEAR(inv[i], b[i], 1e-4, "mobius inverse matches b");
    }
    double d1 = 0.0, d2 = 0.0;
    CHECK(wubu_poincare_distance(ball_pt, a, 4u, 1.0f, &d1) == 0, "distance ok");
    CHECK(wubu_poincare_distance(a, ball_pt, 4u, 1.0f, &d2) == 0, "distance symmetric ok");
    CHECK_NEAR(d1, d2, 1e-6, "geodesic distance symmetry");
    double dself = 0.0;
    CHECK(wubu_poincare_distance(a, a, 4u, 1.0f, &dself) == 0, "self distance ok");
    CHECK_NEAR(dself, 0.0, 1e-9, "self distance zero");

    /* Frechet mean of symmetric ball points near origin. */
    float pts[16] = {
        0.10f, 0.00f, 0.00f, 0.10f,
       -0.10f, 0.00f, 0.00f,-0.10f,
        0.00f, 0.10f,-0.10f, 0.00f,
        0.00f,-0.10f, 0.10f, 0.00f
    };
    float mean[4];
    CHECK(wubu_poincare_frechet_mean(pts, 4u, 4u, 1.0f, 100u, 1.0f, mean) == 0,
          "frechet mean ok");
    for (int i = 0; i < 4; i++) {
        CHECK_NEAR(mean[i], 0.0, 1e-3, "frechet mean near origin");
    }
}

static void test_sampler_suite(void)
{
    WuBuRng rng;
    wubu_rng_seed(&rng, 777u);
    float logits[8] = {3.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f};
    WuBuSamplerConfig cfg;
    WuBuSampleInfo info;

    /* Greedy */
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_GREEDY;
    uint32_t tok = 99u;
    CHECK(wubu_sample_logits(logits, 8u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, &info) == 0,
          "greedy sample ok");
    CHECK(tok == 0u && info.greedy == 1u, "greedy picks argmax");

    /* Temperature effect */
    float p_hot[8], p_cold[8];
    CHECK(wubu_softmax(logits, 8u, 2.0f, p_hot) == 0, "softmax hot");
    CHECK(wubu_softmax(logits, 8u, 0.2f, p_cold) == 0, "softmax cold");
    CHECK(p_cold[0] > p_hot[0] + 0.2f, "low temperature sharpens distribution");

    /* Top-k */
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_STOCHASTIC;
    cfg.temperature = 1.0f;
    cfg.top_k = 3u;
    cfg.top_p = 1.0f;
    cfg.min_p = 0.0f;
    cfg.typical_p = 1.0f;
    int outside = 0;
    for (int i = 0; i < 2000; i++) {
        CHECK(wubu_sample_logits(logits, 8u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, &info) == 0,
              "top-k sample ok");
        if (tok >= 3u) {
            outside++;
        }
    }
    CHECK(outside == 0, "top-k keeps samples inside top 3");

    /* Top-p nucleus */
    float base_probs[8];
    CHECK(wubu_softmax(logits, 8u, 1.0f, base_probs) == 0, "softmax base");
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_STOCHASTIC;
    cfg.temperature = 1.0f;
    cfg.top_k = 0u;
    cfg.top_p = 0.75f;
    cfg.min_p = 0.0f;
    cfg.typical_p = 1.0f;
    double cum = 0.0;
    uint32_t nucleus = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        cum += (double)base_probs[i];
        nucleus = i + 1u;
        if (cum >= 0.75) {
            break;
        }
    }
    int nucleus_out = 0;
    for (int i = 0; i < 2000; i++) {
        CHECK(wubu_sample_logits(logits, 8u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, &info) == 0,
              "top-p sample ok");
        if (tok >= nucleus) {
            nucleus_out++;
        }
    }
    CHECK(nucleus_out == 0, "top-p respects nucleus");

    /* Min-p */
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_STOCHASTIC;
    cfg.temperature = 1.0f;
    cfg.top_k = 0u;
    cfg.top_p = 1.0f;
    cfg.min_p = 0.10f;
    cfg.typical_p = 1.0f;
    double th = 0.10 * (double)base_probs[0];
    int minp_out = 0;
    for (int i = 0; i < 2000; i++) {
        CHECK(wubu_sample_logits(logits, 8u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, &info) == 0,
              "min-p sample ok");
        if ((double)base_probs[tok] < th) {
            minp_out++;
        }
    }
    CHECK(minp_out == 0, "min-p respects relative threshold");

    /* Typical-p */
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_STOCHASTIC;
    cfg.temperature = 1.0f;
    cfg.top_k = 0u;
    cfg.top_p = 1.0f;
    cfg.min_p = 0.0f;
    cfg.typical_p = 0.8f;
    double hnats = wubu_entropy_nats(base_probs, 8u);
    uint8_t typical_keep[8] = {0};
    double shifts[8];
    for (int i = 0; i < 8; i++) {
        shifts[i] = fabs(-log((double)base_probs[i]) - hnats);
    }
    uint8_t used[8] = {0};
    double tcum = 0.0;
    for (int step = 0; step < 8; step++) {
        int bi = -1;
        for (int i = 0; i < 8; i++) {
            if (!used[i] && (bi < 0 || shifts[i] < shifts[bi])) {
                bi = i;
            }
        }
        used[bi] = 1u;
        typical_keep[bi] = 1u;
        tcum += (double)base_probs[bi];
        if (tcum >= 0.8) {
            break;
        }
    }
    int typical_out = 0;
    for (int i = 0; i < 2000; i++) {
        CHECK(wubu_sample_logits(logits, 8u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, &info) == 0,
              "typical-p sample ok");
        if (!typical_keep[tok]) {
            typical_out++;
        }
    }
    CHECK(typical_out == 0, "typical-p respects locally typical set");

    /* Repetition penalty */
    float rep_logits[8] = {1.0f, 1.0f, 5.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    uint32_t hist[3] = {2u, 2u, 2u};
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_GREEDY;
    cfg.repetition_penalty = 100.0f;
    CHECK(wubu_sample_logits(rep_logits, 8u, &cfg, hist, 3u, NULL, &rng, NULL, &tok, &info) == 0,
          "repetition penalty sample ok");
    CHECK(tok != 2u, "repetition penalty suppresses repeated token");

    /* Frequency + presence penalties */
    float fp_logits[8] = {0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_GREEDY;
    cfg.frequency_penalty = 0.2f;
    CHECK(wubu_sample_logits(fp_logits, 8u, &cfg, hist, 3u, NULL, &rng, NULL, &tok, &info) == 0,
          "frequency penalty sample ok");
    CHECK(tok != 2u, "frequency penalty applied");
    uint32_t hist0[3] = {0u, 0u, 0u};
    CHECK(wubu_sample_logits(fp_logits, 8u, &cfg, hist0, 3u, NULL, &rng, NULL, &tok, &info) == 0,
          "frequency penalty token0 sample ok");
    CHECK(tok != 0u, "frequency penalty suppresses token 0");
    cfg.frequency_penalty = 0.0f;
    cfg.presence_penalty = 1.0f;
    CHECK(wubu_sample_logits(fp_logits, 8u, &cfg, hist0, 3u, NULL, &rng, NULL, &tok, &info) == 0,
          "presence penalty sample ok");
    CHECK(tok != 0u, "presence penalty suppresses repeated token");

    /* DRY */
    float dry_logits[8] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t dry_hist[5] = {1u, 2u, 3u, 1u, 2u};
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_GREEDY;
    cfg.dry_multiplier = 2.0f;
    cfg.dry_base = 2.0f;
    cfg.dry_allowed_length = 2u;
    cfg.dry_max_exponent = 4u;
    CHECK(wubu_sample_logits(dry_logits, 8u, &cfg, dry_hist, 5u, NULL, &rng, NULL, &tok, &info) == 0,
          "DRY sample ok");
    CHECK(tok != 3u, "DRY penalizes n-gram continuation");

    /* Mirostat v2 target-surprise tracking over 500 steps. */
    float zipf[64];
    for (int i = 0; i < 64; i++) {
        zipf[i] = -logf((float)(i + 1));
    }
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_MIROSTAT;
    cfg.temperature = 1.0f;
    cfg.mirostat_tau = 3.0f;
    cfg.mirostat_eta = 0.5f;
    cfg.mirostat_max_surprise = 32.0f;
    WuBuMirostatState mst;
    wubu_mirostat_init(&mst, &cfg);
    double surprise_sum = 0.0;
    uint32_t msteps = 500u;
    for (uint32_t i = 0; i < msteps; i++) {
        CHECK(wubu_sample_logits(zipf, 64u, &cfg, NULL, 0u, &mst, &rng, NULL, &tok, &info) == 0,
              "mirostat sample ok");
        surprise_sum += (double)info.surprise_bits;
    }
    double mean_surprise = surprise_sum / (double)msteps;
    double rel_err = fabs(mean_surprise - (double)cfg.mirostat_tau) / (double)cfg.mirostat_tau;
    printf("[metric] mirostat_v2 mean_surprise=%.4f target=%.2f rel_err=%.2f%%\n",
           mean_surprise, cfg.mirostat_tau, rel_err * 100.0);
    CHECK(rel_err <= 0.15, "Mirostat v2 tracks target surprise within 15%");
}

/* ======================================================================== */
/* CFG / JSON grammar constrained decoding gate                             */
/* ======================================================================== */

typedef struct {
    WuBuRng rng;
    uint32_t vocab;
} RandomModelCtx;

static int random_logits_cb(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                            float *logits_out)
{
    RandomModelCtx *rc = (RandomModelCtx *)ctx;
    (void)tokens;
    (void)n_tokens;
    fill_random_logits(logits_out, rc->vocab, &rc->rng);
    return 0;
}

static void test_cfg_and_json_gate(void)
{
    /* Generic CFG mask/transition check for language "ab". */
    uint8_t allowed[6] = {1u, 0u, 0u, 1u, 0u, 0u};
    uint32_t next_state[6] = {1u, UINT32_MAX, UINT32_MAX, 2u, UINT32_MAX, UINT32_MAX};
    WuBuCfgGrammar cg;
    wubu_cfg_grammar_init(&cg, 2u, 3u, 0u, 2u, allowed, next_state);
    uint8_t cmask[2];
    CHECK(wubu_cfg_grammar_mask(&cg, cmask) == 1u && cmask[0] == 1u && cmask[1] == 0u,
          "CFG start mask allows only 'a'");
    CHECK(wubu_cfg_grammar_accept(&cg, 0u) == 0, "CFG accepts 'a'");
    CHECK(wubu_cfg_grammar_mask(&cg, cmask) == 1u && cmask[1] == 1u,
          "CFG second mask allows only 'b'");
    CHECK(wubu_cfg_grammar_accept(&cg, 1u) == 0 && cg.state == 2u, "CFG reaches accept state");
    CHECK(wubu_cfg_grammar_mask(&cg, cmask) == 0u, "CFG accept state has empty mask");

    /* JSON grammar rejects clearly invalid bytes at start. */
    WuBuJsonGrammar jg;
    CHECK(wubu_json_grammar_init(&jg, 256u, 6u) == 0, "JSON grammar init");
    uint8_t jmask[256];
    CHECK(wubu_json_grammar_mask(&jg, jmask) > 0, "JSON start mask non-empty");
    CHECK(jmask[(uint8_t)'}'] == 0u, "JSON start rejects '}'");
    CHECK(jmask[(uint8_t)'{'] == 1u, "JSON start allows '{'");
    CHECK(wubu_json_grammar_accept(&jg, (uint32_t)'}') != 0, "JSON rejects invalid start token");
    wubu_json_grammar_free(&jg);

    /* Full engine JSON generation under random logits: 64 trials, require 64 valid. */
    RandomModelCtx mctx;
    mctx.vocab = 256u;
    wubu_rng_seed(&mctx.rng, 123u);

    WuBuFlexModel model;
    memset(&model, 0, sizeof(model));
    model.vocab = 256u;
    model.max_ctx = 0u;
    model.ctx = &mctx;
    model.next_logits = random_logits_cb;

    WuBuFlexEngine engine;
    wubu_flex_engine_init(&engine, &model);
    wubu_sampler_config_default(&engine.gen.sampler);
    engine.gen.sampler.kind = WUBU_SAMPLE_STOCHASTIC;
    engine.gen.sampler.temperature = 1.0f;
    engine.gen.sampler.top_k = 0u;
    engine.gen.sampler.top_p = 1.0f;
    engine.gen.sampler.min_p = 0.0f;
    engine.gen.sampler.typical_p = 1.0f;
    engine.gen.sampler.repetition_penalty = 1.0f;
    engine.gen.sampler.frequency_penalty = 0.0f;
    engine.gen.sampler.presence_penalty = 0.0f;
    engine.gen.sampler.dry_multiplier = 0.0f;
    engine.gen.max_new_tokens = 4096u;
    engine.gen.has_stop_token = 0u;
    engine.grammar_max_depth = 6u;

    uint32_t valid_count = 0u;
    uint32_t trials = 64u;
    uint32_t *tokens = (uint32_t *)malloc(4096u * sizeof(uint32_t));
    char *buf = (char *)malloc(4097u);
    for (uint32_t trial = 0; trial < trials; trial++) {
        wubu_rng_seed(&mctx.rng, 100000u + (uint64_t)trial * 7919u);
        WuBuRng gen_rng;
        wubu_rng_seed(&gen_rng, 500000u + (uint64_t)trial * 104729u);
        uint32_t n_out = 0u;
        WuBuGenStats gstats;
        int rc = wubu_flex_engine_generate(&engine, WUBU_FLEX_MODE_STRUCTURED_JSON,
                                           NULL, 0u, &gen_rng,
                                           tokens, 4096u, &n_out, &gstats);
        if (rc != 0 || n_out == 0u || n_out >= 4096u) {
            continue;
        }
        int ok = 1;
        for (uint32_t i = 0; i < n_out; i++) {
            if (tokens[i] > 255u) {
                ok = 0;
                break;
            }
            buf[i] = (char)(uint8_t)tokens[i];
        }
        buf[n_out] = '\0';
        if (ok && json_is_valid(buf, n_out)) {
            valid_count++;
        } else {
            fprintf(stderr, "invalid JSON trial %u (len=%u): %s\n", trial, n_out, buf);
        }
    }
    printf("[metric] cfg_json_constrained valid=%u/%u\n", valid_count, trials);
    CHECK(valid_count == trials, "CFG/JSON constrained decoding 64/64 valid under random logits");
    free(tokens);
    free(buf);

    /* Tool-call structured generation. */
    wubu_rng_seed(&mctx.rng, 424242u);
    WuBuRng tool_rng;
    wubu_rng_seed(&tool_rng, 777777u);
    WuBuToolCallConfig tcfg;
    tcfg.max_new_tokens = 2048u;
    tcfg.max_depth = 6u;
    wubu_sampler_config_default(&tcfg.sampler);
    tcfg.sampler.kind = WUBU_SAMPLE_STOCHASTIC;
    tcfg.sampler.temperature = 1.0f;
    tcfg.sampler.top_k = 0u;
    tcfg.sampler.top_p = 1.0f;
    tcfg.sampler.min_p = 0.0f;
    tcfg.sampler.typical_p = 1.0f;
    tcfg.sampler.repetition_penalty = 1.0f;
    tcfg.sampler.dry_multiplier = 0.0f;
    char json[4096];
    uint32_t json_len = 0u;
    WuBuGenStats tstats;
    int trc = wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tcfg, &tool_rng,
                                  json, sizeof(json), &json_len, &tstats);
    CHECK(trc == 0 && json_len > 0u, "tool-call generation succeeded");
    CHECK(json_is_valid(json, json_len) == 1, "tool-call JSON valid");
    CHECK(strstr(json, "\"tool\":\"search_web\"") != NULL, "tool-call contains tool name");
    CHECK(strstr(json, "\"arguments\":") != NULL, "tool-call contains arguments");
    wubu_flex_engine_free(&engine);
}

/* ======================================================================== */
/* Speculative decoding gate                                                */
/* ======================================================================== */

static void test_speculative_gate(void)
{
    const uint32_t vocab = 8u;
    float p[8] = {0.35f, 0.25f, 0.15f, 0.10f, 0.07f, 0.04f, 0.025f, 0.015f};
    float q[8];
    double qsum = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        q[i] = p[i] * ((i % 2u) ? 0.90f : 1.10f);
        qsum += (double)q[i];
    }
    for (uint32_t i = 0; i < vocab; i++) {
        q[i] = (float)((double)q[i] / qsum);
    }

    /* Total-variation gate over 20,000 draws (n_draft = 1). */
    const uint32_t total_draws = 20000u;
    uint64_t counts[8] = {0};
    WuBuRng rng;
    wubu_rng_seed(&rng, 314159u);
    float target_single[16];
    for (uint32_t i = 0; i < vocab; i++) {
        target_single[i] = p[i];
        target_single[vocab + i] = p[i];
    }
    for (uint32_t trial = 0; trial < total_draws; trial++) {
        uint32_t out[4];
        uint32_t n_out = 0u;
        WuBuSpecStats st;
        memset(&st, 0, sizeof(st));
        if (wubu_speculative_verify(q, target_single, 1u, vocab, &rng,
                                    out, 4u, &n_out, &st) != 0 || n_out == 0u) {
            CHECK(0, "speculative verify draw failed");
            return;
        }
        counts[out[0]]++;
    }
    double tv = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        double emp = (double)counts[i] / (double)total_draws;
        tv += fabs(emp - (double)p[i]);
    }
    tv *= 0.5;
    printf("[metric] speculative TV=%.5f draws=%u\n", tv, total_draws);
    CHECK(tv < 0.02, "speculative distribution within TV 0.02 of exact target");

    /* Acceptance speedup with 4 draft tokens over 4000 verify calls. */
    float draft4[32];
    float target5[40];
    for (uint32_t k = 0; k < 4u; k++) {
        for (uint32_t i = 0; i < vocab; i++) {
            draft4[k * vocab + i] = q[i];
        }
    }
    for (uint32_t k = 0; k < 5u; k++) {
        for (uint32_t i = 0; i < vocab; i++) {
            target5[k * vocab + i] = p[i];
        }
    }
    WuBuSpecStats acc_stats;
    memset(&acc_stats, 0, sizeof(acc_stats));
    const uint32_t n_calls = 4000u;
    uint32_t out[8];
    uint32_t n_out = 0u;
    for (uint32_t call = 0; call < n_calls; call++) {
        if (wubu_speculative_verify(draft4, target5, 4u, vocab, &rng,
                                    out, 8u, &n_out, &acc_stats) != 0) {
            CHECK(0, "speculative speedup call failed");
            return;
        }
    }
    printf("[metric] speculative acceptance=%.4f speedup=%.3fx over %u calls\n",
           acc_stats.acceptance_rate, acc_stats.speedup, n_calls);
    CHECK(acc_stats.speedup >= 2.0, "speculative decoding speedup >= 2.0x");
}

/* ======================================================================== */
/* Masked diffusion / rectified-flow canvas gate                            */
/* ======================================================================== */

typedef struct {
    const uint32_t *target;
    uint32_t n;
    uint32_t vocab;
} DiffusionOracle;

static void diffusion_oracle_fn(const uint32_t *grid, uint32_t n_pos,
                                uint32_t step, uint32_t steps,
                                void *ctx, float *logits_out)
{
    (void)grid;
    (void)steps;
    const DiffusionOracle *o = (const DiffusionOracle *)ctx;
    for (uint32_t pos = 0; pos < n_pos; pos++) {
        for (uint32_t tok = 0; tok < o->vocab; tok++) {
            float base = -4.0f - 0.01f * (float)((pos * 7u + tok * 13u) % 5u);
            logits_out[(size_t)pos * o->vocab + tok] = base;
        }
        uint32_t truth = o->target[pos];
        logits_out[(size_t)pos * o->vocab + truth] =
            3.0f + 0.2f * (float)step + 0.05f * (float)(pos % 5u);
    }
}

typedef struct {
    float target[48];
    uint32_t n;
} FlowTarget;

static void flow_velocity_fn(const float *x, uint32_t n, float t, void *ctx, float *v_out)
{
    const FlowTarget *ft = (const FlowTarget *)ctx;
    double denom = 1.0 - (double)t;
    if (denom < 1.0e-3) {
        denom = 1.0e-3;
    }
    for (uint32_t i = 0; i < n; i++) {
        v_out[i] = (float)(((double)ft->target[i] - (double)x[i]) / denom);
    }
    (void)ft;
}

static void test_diffusion_gate(void)
{
    const uint32_t vocab = 32u;
    const uint32_t n_pos = 64u;
    const uint32_t mask_token = 31u;
    uint32_t target[64];
    uint32_t grid[64];
    for (uint32_t i = 0; i < n_pos; i++) {
        target[i] = (i * 7u + 3u) % 31u;
        grid[i] = mask_token;
    }
    DiffusionOracle oracle;
    oracle.target = target;
    oracle.n = n_pos;
    oracle.vocab = vocab;

    WuBuDiffusionConfig dcfg;
    memset(&dcfg, 0, sizeof(dcfg));
    dcfg.vocab = vocab;
    dcfg.steps = 6u;
    dcfg.mask_token = mask_token;
    dcfg.unmask_fraction = 0.25f;
    dcfg.min_unmask = 1u;
    dcfg.temperature = 0.0f;
    dcfg.confidence_mode = 1u;

    WuBuRng rng;
    wubu_rng_seed(&rng, 2024u);
    WuBuDiffusionStats dstats;
    CHECK(wubu_diffusion_unmask(&dcfg, grid, n_pos, diffusion_oracle_fn, &oracle,
                                &rng, grid, &dstats) == 0, "diffusion unmask ok");
    uint32_t correct = 0u;
    for (uint32_t i = 0; i < n_pos; i++) {
        if (grid[i] == target[i]) {
            correct++;
        }
    }
    double acc = (double)correct / (double)n_pos;
    printf("[metric] masked_diffusion accuracy=%.4f steps=%u remaining=%u\n",
           acc, dstats.steps_used, dstats.remaining_masked);
    CHECK(acc >= 0.98, "masked diffusion reconstruction >= 98%");
    CHECK(dstats.steps_used <= 8u && dstats.remaining_masked == 0u,
          "masked diffusion completes in <= 8 steps");

    /* Rectified-flow RGB canvas refinement. */
    const uint32_t n_rgb = 48u; /* 16 pixels x 3 channels */
    float x_init[48];
    float x_out[48];
    FlowTarget ft;
    ft.n = n_rgb;
    for (uint32_t i = 0; i < n_rgb; i++) {
        ft.target[i] = (float)(((int)(i * 37u % 200u) - 100) / 100.0);
        x_init[i] = 0.5f * (((i % 2u) == 0u) ? 1.0f : -1.0f);
    }
    double rmse = 0.0;
    CHECK(wubu_rectified_flow_integrate(x_init, n_rgb, 6u, flow_velocity_fn, &ft,
                                        x_out, &rmse) == 0, "rectified flow integrate ok");
    double max_err = 0.0;
    for (uint32_t i = 0; i < n_rgb; i++) {
        double e = fabs((double)x_out[i] - (double)ft.target[i]);
        if (e > max_err) {
            max_err = e;
        }
    }
    printf("[metric] rectified_flow_canvas max_err=%.6g steps=6\n", max_err);
    CHECK(max_err < 1.0e-3, "rectified-flow RGB canvas exact reconstruction");
}

/* ======================================================================== */
/* Adaptive looped-ball pondering gate                                      */
/* ======================================================================== */

typedef struct {
    uint32_t vocab;
    uint32_t hidden_dim;
    uint32_t max_loops;
    uint32_t easy_limit;
} PonderCtx;

static void ponder_cb(const WuBuPonderInput *in, void *ctx, float *hidden_out, float *logits_out)
{
    const PonderCtx *pc = (const PonderCtx *)ctx;
    int easy = in->token < pc->easy_limit;
    int peaked = easy || (in->loop == pc->max_loops);
    uint32_t target = in->token % pc->vocab;
    for (uint32_t i = 0; i < pc->vocab; i++) {
        logits_out[i] = 0.0f;
    }
    if (peaked) {
        logits_out[target] = 12.0f;
    }
    float hv = easy ? 1.0f : (float)in->loop * 0.5f;
    for (uint32_t i = 0; i < pc->hidden_dim; i++) {
        hidden_out[i] = hv + 0.001f * (float)i;
    }
}

static void test_pondering_gate(void)
{
    WuBuPonderConfig pcfg;
    pcfg.max_loops = 4u;
    pcfg.min_loops = 1u;
    pcfg.entropy_tol_bits = 0.5f;
    pcfg.delta_tol = 1.0e-4f;
    pcfg.hidden_dim = 8u;
    PonderCtx pctx;
    pctx.vocab = 16u;
    pctx.hidden_dim = 8u;
    pctx.max_loops = 4u;
    pctx.easy_limit = 96u;

    WuBuRng rng;
    wubu_rng_seed(&rng, 555u);
    uint32_t total_tokens = 128u;
    uint32_t total_loops = 0u;
    uint32_t hard_ok = 0u;
    uint32_t hard_total = 0u;
    uint32_t easy_loops = 0u;
    for (uint32_t i = 0; i < total_tokens; i++) {
        uint32_t out = 0u;
        WuBuPonderStats pstats;
        if (wubu_ponder_decode(&pcfg, i, pctx.vocab, NULL, 0u, ponder_cb, &pctx,
                               &rng, &out, &pstats) != 0) {
            CHECK(0, "ponder decode failed");
            return;
        }
        total_loops += pstats.loops_used;
        if (i < pctx.easy_limit) {
            easy_loops += pstats.loops_used;
        } else {
            hard_total++;
            if (out == (i % pctx.vocab)) {
                hard_ok++;
            }
        }
    }
    double baseline = (double)total_tokens * (double)pcfg.max_loops;
    double reduction = baseline / (double)total_loops;
    double hard_acc = hard_total > 0u ? (double)hard_ok / (double)hard_total : 0.0;
    printf("[metric] pondering compute_reduction=%.3fx total_loops=%u hard_accuracy=%.4f\n",
           reduction, total_loops, hard_acc);
    CHECK(reduction >= 2.0, "pondering compute reduction >= 2.0x on easy tokens");
    CHECK(hard_ok == hard_total && hard_total > 0u, "pondering 100% accuracy on hard tokens");
    CHECK(easy_loops == pctx.easy_limit, "easy tokens exit after 1 loop");
}

/* ======================================================================== */
/* Test-time compute: beam search, hyperbolic MCTS, Best-of-N, reranking    */
/* ======================================================================== */

typedef struct {
    const uint32_t *target;
    uint32_t len;
    uint32_t vocab;
} BeamCtx;

static void beam_fn(void *ctx, const uint32_t *seq, uint32_t len, float *logits_out)
{
    const BeamCtx *bc = (const BeamCtx *)ctx;
    for (uint32_t i = 0; i < bc->vocab; i++) {
        logits_out[i] = 0.0f;
    }
    int match = (len <= bc->len);
    for (uint32_t i = 0; i < len && match; i++) {
        if (seq[i] != bc->target[i]) {
            match = 0;
        }
    }
    if (match && len < bc->len) {
        logits_out[bc->target[len]] = 12.0f;
    }
}

static void test_beam_search(void)
{
    const uint32_t vocab = 8u;
    uint32_t target[4] = {1u, 3u, 5u, 7u};
    BeamCtx bc;
    bc.target = target;
    bc.len = 4u;
    bc.vocab = vocab;
    WuBuBeamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab = vocab;
    cfg.max_len = 4u;
    cfg.beam_width = 4u;
    cfg.length_penalty = 0.0f;
    cfg.has_eos = 0u;
    cfg.temperature = 1.0f;
    uint32_t out[8];
    uint32_t out_len = 0u;
    double score = 0.0;
    CHECK(wubu_beam_search(&cfg, NULL, 0u, beam_fn, &bc, out, 8u, &out_len, &score) == 0,
          "beam search runs");
    CHECK(out_len == 4u, "beam search produced 4 tokens");
    int match = (out_len == 4u);
    for (uint32_t i = 0; i < out_len && match; i++) {
        if (out[i] != target[i]) {
            match = 0;
        }
    }
    CHECK(match, "beam search recovers optimal sequence");
    printf("[metric] beam_search score=%.6f len=%u\n", score, out_len);
}

static float mcts_reward_fn(const uint32_t *actions, uint32_t depth, void *ctx)
{
    (void)ctx;
    if (depth >= 2u && actions[0] == 1u && actions[1] == 2u) {
        return 1.0f;
    }
    return 0.0f;
}

static void test_hyperbolic_mcts(void)
{
    WuBuMctsConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_actions = 3u;
    cfg.max_depth = 2u;
    cfg.n_sims = 400u;
    cfg.exploration = 0.5f;
    cfg.curvature = 1.0f;
    cfg.discount = 1.0f;
    cfg.seed = 42u;
    uint32_t best[4];
    uint32_t best_len = 0u;
    float best_reward = 0.0f;
    WuBuMctsStats stats;
    CHECK(wubu_hyperbolic_mcts(&cfg, mcts_reward_fn, NULL, best, &best_len,
                               &best_reward, &stats) == 0, "hyperbolic MCTS runs");
    CHECK(best_reward >= 0.99f, "hyperbolic MCTS finds optimal reward");
    CHECK(best_len >= 2u && best[0] == 1u && best[1] == 2u, "hyperbolic MCTS finds optimal action path");
    CHECK(stats.nodes_allocated > 1u && stats.mean_hyperbolic_radius > 0.0,
          "hyperbolic MCTS explores ball radius");
    printf("[metric] hyperbolic_mcts best_reward=%.3f nodes=%u mean_radius=%.4f\n",
           best_reward, stats.nodes_allocated, stats.mean_hyperbolic_radius);
}

static void test_best_of_n_consensus(void)
{
    const uint32_t dim = 4u;
    const uint32_t n = 10u;
    float target[4] = {0.3f, -0.2f, 0.1f, 0.25f};
    float cands[40];
    float scores[10];
    const double pi = 3.14159265358979323846;
    for (uint32_t c = 0; c < n; c++) {
        for (uint32_t d = 0; d < dim; d++) {
            if (c == 0u) {
                cands[c * dim + d] = target[d];
            } else {
                double angle = 2.0 * pi * (double)(c - 1u) / (double)(n - 1u) +
                               0.7 * (double)d;
                cands[c * dim + d] = (float)((double)target[d] + 0.75 * cos(angle + 0.4 * (double)d));
            }
        }
        scores[c] = 1.5f + 0.02f * (float)c;
    }
    WuBuGeoConfig geo;
    wubu_geo_config_default(&geo);
    geo.curvature = 1.0f;
    geo.tangent_beta = 0.5f;
    geo.distance_weight = 1.0f;
    geo.base_weight = 0.1f;
    WuBuConsensusConfig ccfg;
    ccfg.n_candidates = n;
    ccfg.dim = dim;
    ccfg.max_iters = 80u;
    ccfg.step = 1.0f;
    WuBuConsensusResult res;
    CHECK(wubu_best_of_n_consensus(cands, scores, n, dim, &geo, &ccfg, &res) == 0,
          "best-of-N consensus runs");
    CHECK(res.best_index == 0u, "best-of-N consensus selects central optimal candidate");
    printf("[metric] best_of_n_consensus best_index=%u best_dist=%.5f\n",
           res.best_index, res.best_distance);
}

static void test_geodesic_reranker_mrr(void)
{
    const uint32_t n_queries = 50u;
    const uint32_t n_cands = 10u;
    const uint32_t dim = 4u;
    WuBuGeoConfig geo;
    wubu_geo_config_default(&geo);
    geo.curvature = 1.0f;
    geo.tangent_beta = 0.5f;
    geo.distance_weight = 1.0f;
    geo.base_weight = 0.02f;
    double mrr = 0.0;
    uint32_t top1 = 0u;
    for (uint32_t qi = 0; qi < n_queries; qi++) {
        float query[4];
        for (uint32_t d = 0; d < dim; d++) {
            query[d] = 0.3f * sinf(0.37f * (float)(qi + 1u) * (float)(d + 1u));
        }
        uint32_t rel = (qi * 3u) % n_cands;
        float cands[10 * 4];
        float base[10];
        for (uint32_t c = 0; c < n_cands; c++) {
            if (c == rel) {
                for (uint32_t d = 0; d < dim; d++) {
                    cands[c * dim + d] = (float)((double)query[d] + 0.02 * sin((double)(d + 1u)));
                }
                base[c] = 0.0f;
            } else {
                for (uint32_t d = 0; d < dim; d++) {
                    double angle = 2.0 * 3.14159265358979323846 *
                                   (double)((c + qi) % n_cands) / (double)n_cands +
                                   0.5 * (double)d;
                    cands[c * dim + d] = (float)((double)query[d] + 0.8 * cos(angle));
                }
                base[c] = 0.5f + 0.01f * (float)c;
            }
        }
        uint32_t order[10];
        float rscores[10];
        CHECK(wubu_geodesic_rerank(query, cands, base, n_cands, dim, &geo,
                                   order, rscores) == 0, "geodesic rerank runs");
        uint32_t rank = n_cands;
        for (uint32_t r = 0; r < n_cands; r++) {
            if (order[r] == rel) {
                rank = r;
                break;
            }
        }
        mrr += 1.0 / (double)(rank + 1u);
        if (rank == 0u) {
            top1++;
        }
    }
    mrr /= (double)n_queries;
    printf("[metric] geodesic_rerank MRR=%.4f top1=%u/%u\n", mrr, top1, n_queries);
    CHECK(mrr >= 0.95, "geodesic reranker MRR >= 0.95");
}

/* ======================================================================== */
/* Usage modes: streaming chat, FIM, CanvasGPT, Omni dispatcher             */
/* ======================================================================== */

typedef struct {
    uint32_t count;
    uint32_t tokens[64];
} StreamSink;

static void stream_sink_cb(void *ctx, uint32_t token, const WuBuSampleInfo *info)
{
    (void)info;
    StreamSink *s = (StreamSink *)ctx;
    if (s->count < 64u) {
        s->tokens[s->count++] = token;
    }
}

static int counting_model_cb(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                             float *logits_out)
{
    (void)ctx;
    (void)tokens;
    for (uint32_t i = 0; i < 8u; i++) {
        logits_out[i] = 0.0f;
    }
    logits_out[n_tokens % 8u] = 10.0f;
    return 0;
}

static void test_streaming_chat_and_completion(void)
{
    WuBuFlexModel model;
    memset(&model, 0, sizeof(model));
    model.vocab = 8u;
    model.max_ctx = 0u;
    model.next_logits = counting_model_cb;

    WuBuFlexEngine engine;
    CHECK(wubu_flex_engine_init(&engine, &model) == 0, "engine init");
    engine.gen.max_new_tokens = 4u;
    engine.gen.sampler.kind = WUBU_SAMPLE_GREEDY;
    StreamSink sink;
    memset(&sink, 0, sizeof(sink));
    engine.gen.stream_fn = stream_sink_cb;
    engine.gen.stream_ctx = &sink;

    const uint32_t prompt[2] = {7u, 7u};
    uint32_t out[16];
    uint32_t out_len = 0u;
    WuBuGenStats stats;
    CHECK(wubu_flex_engine_generate(&engine, WUBU_FLEX_MODE_STREAM_CHAT,
                                    prompt, 2u, NULL, out, 16u, &out_len, &stats) < 0,
          "engine requires rng");
    WuBuRng rng;
    wubu_rng_seed(&rng, 1u);
    CHECK(wubu_flex_engine_generate(&engine, WUBU_FLEX_MODE_STREAM_CHAT,
                                    prompt, 2u, &rng, out, 16u, &out_len, &stats) == 0,
          "streaming chat generate ok");
    CHECK(out_len == 4u, "streaming chat produced 4 tokens");
    CHECK(sink.count == 4u, "streaming callback invoked per token");
    CHECK(out[0] == 2u && out[1] == 3u && out[2] == 4u && out[3] == 5u,
          "streaming chat follows model logits");

    /* Stop token handling. */
    memset(&sink, 0, sizeof(sink));
    engine.gen.max_new_tokens = 8u;
    engine.gen.has_stop_token = 1u;
    engine.gen.stop_token = 3u;
    const uint32_t p0[1] = {0u};
    CHECK(wubu_flex_engine_generate(&engine, WUBU_FLEX_MODE_COMPLETION,
                                    p0, 1u, &rng, out, 16u, &out_len, &stats) == 0,
          "completion with stop token ok");
    CHECK(out_len == 3u && out[out_len - 1u] == 3u, "stop token terminates generation");

    /* Ponder engine mode. */
    PonderCtx pctx;
    memset(&pctx, 0, sizeof(pctx));
    pctx.vocab = 8u;
    pctx.hidden_dim = 8u;
    pctx.max_loops = 3u;
    pctx.easy_limit = 96u;
    engine.ponder_fn = ponder_cb;
    engine.ponder_ctx = &pctx;
    engine.ponder.max_loops = 3u;
    engine.ponder.min_loops = 1u;
    engine.ponder.entropy_tol_bits = 0.5f;
    engine.ponder.delta_tol = 1.0e-4f;
    engine.ponder.hidden_dim = 8u;
    engine.gen.max_new_tokens = 3u;
    engine.gen.has_stop_token = 0u;
    const uint32_t p4[1] = {4u};
    CHECK(wubu_flex_engine_generate(&engine, WUBU_FLEX_MODE_PONDER,
                                    p4, 1u, &rng, out, 16u, &out_len, &stats) == 0,
          "engine ponder generate ok");
    CHECK(out_len == 3u && stats.n_ponder_loops == 3u, "engine ponder loops tracked");
    wubu_flex_engine_free(&engine);
}

typedef struct {
    uint32_t vocab;
} FimCtx;

static int fim_masked_logits_cb(void *ctx, const uint32_t *seq, uint32_t n_tokens,
                                const uint8_t *masked, float *logits_out)
{
    const FimCtx *fc = (const FimCtx *)ctx;
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        float *row = logits_out + (size_t)pos * fc->vocab;
        for (uint32_t t = 0; t < fc->vocab; t++) {
            row[t] = 0.0f;
        }
        if (!masked[pos]) {
            continue;
        }
        int found = 0;
        uint32_t target = 0u;
        if (pos > 0u && !masked[pos - 1u] && seq[pos - 1u] + 1u < fc->vocab) {
            target = seq[pos - 1u] + 1u;
            found = 1;
        } else if (pos + 1u < n_tokens && !masked[pos + 1u] && seq[pos + 1u] > 0u) {
            target = seq[pos + 1u] - 1u;
            found = 1;
        }
        if (found) {
            row[target] = 12.0f;
        }
    }
    return 0;
}

static void test_fim_usage(void)
{
    WuBuFlexModel model;
    memset(&model, 0, sizeof(model));
    model.vocab = 16u;
    FimCtx fctx;
    fctx.vocab = 16u;
    model.ctx = &fctx;
    model.masked_logits = fim_masked_logits_cb;

    const uint32_t prefix[4] = {1u, 2u, 3u, 4u};
    const uint32_t suffix[3] = {8u, 9u, 10u};
    uint32_t infill[3] = {0u, 0u, 0u};
    WuBuFimConfig cfg;
    cfg.steps = 4u;
    cfg.mask_token = 15u;
    cfg.confidence_threshold = 0.9f;
    WuBuFimStats stats;
    CHECK(wubu_flex_fim(&model, prefix, 4u, suffix, 3u, 3u, &cfg, infill, &stats) == 0,
          "FIM bidirectional infill ok");
    CHECK(stats.filled == 3u && stats.steps_used <= 4u, "FIM fills all slots within step budget");
    CHECK(infill[0] == 5u && infill[1] == 6u && infill[2] == 7u,
          "FIM recovers exact middle using prefix and suffix");
    printf("[metric] fim filled=%u steps=%u\n", stats.filled, stats.steps_used);
}

static void test_canvas_ops(void)
{
    WuBuCanvas2D canvas;
    CHECK(wubu_canvas_init(&canvas, 8u, 8u, 64u) == 0, "canvas init");
    uint32_t patch[4] = {1u, 2u, 3u, 4u};
    CHECK(wubu_canvas_put_patch(&canvas, 1u, 1u, 2u, 2u, patch) == 0, "canvas put patch");
    CHECK(canvas.cursor_x == 1u && canvas.cursor_y == 1u, "put patch moves cursor");
    uint32_t got[4] = {0};
    CHECK(wubu_canvas_get_patch(&canvas, 1u, 1u, 2u, 2u, got) == 0, "canvas get patch");
    CHECK(got[0] == 1u && got[1] == 2u && got[2] == 3u && got[3] == 4u,
          "canvas patch readback matches");

    WuBuCanvasOpDesc op;
    memset(&op, 0, sizeof(op));
    op.op = WUBU_CANVAS_OP_MOVE_CURSOR;
    op.dx = 2;
    op.dy = 3;
    CHECK(wubu_canvas_apply(&canvas, &op) == 0, "move cursor");
    CHECK(canvas.cursor_x == 3u && canvas.cursor_y == 4u, "cursor moved");
    op.op = WUBU_CANVAS_OP_PUT;
    op.x = 3u;
    op.y = 4u;
    op.token = 9u;
    CHECK(wubu_canvas_apply(&canvas, &op) == 0, "put at cursor");
    op.op = WUBU_CANVAS_OP_FILL_ROW;
    op.x = 0u;
    op.y = 0u;
    op.w = 5u;
    op.token = 2u;
    CHECK(wubu_canvas_apply(&canvas, &op) == 0, "fill row");
    op.op = WUBU_CANVAS_OP_COPY;
    op.src_x = 1u;
    op.src_y = 1u;
    op.x = 5u;
    op.y = 5u;
    op.w = 2u;
    op.h = 2u;
    CHECK(wubu_canvas_apply(&canvas, &op) == 0, "copy region");
    uint32_t cp[4] = {0};
    CHECK(wubu_canvas_get_patch(&canvas, 5u, 5u, 2u, 2u, cp) == 0, "read copied region");
    CHECK(cp[0] == 1u && cp[1] == 2u && cp[2] == 3u && cp[3] == 4u,
          "copied region matches source");
    uint64_t h1 = wubu_canvas_hash(&canvas);
    op.op = WUBU_CANVAS_OP_ERASE;
    op.x = 5u;
    op.y = 5u;
    CHECK(wubu_canvas_apply(&canvas, &op) == 0, "erase cell");
    uint64_t h2 = wubu_canvas_hash(&canvas);
    CHECK(h1 != h2, "canvas hash changes after edit");
    CHECK(h2 == wubu_canvas_hash(&canvas), "canvas hash deterministic");
    wubu_canvas_free(&canvas);
}

typedef struct {
    uint32_t quant_levels;
} AudioHandlerCtx;

static int omni_text_handler(void *ctx, const void *payload, uint32_t n_bytes,
                             uint32_t *tokens_out, uint32_t token_cap, uint32_t *n_out)
{
    (void)ctx;
    if (n_bytes > token_cap) {
        return -1;
    }
    *n_out = wubu_omni_encode_text((const uint8_t *)payload, n_bytes, tokens_out);
    return 0;
}

static int omni_audio_handler(void *ctx, const void *payload, uint32_t n_bytes,
                              uint32_t *tokens_out, uint32_t token_cap, uint32_t *n_out)
{
    AudioHandlerCtx *ac = (AudioHandlerCtx *)ctx;
    uint32_t n_samples = n_bytes / (uint32_t)sizeof(float);
    if (n_samples > token_cap) {
        return -1;
    }
    *n_out = wubu_omni_encode_zephyr_audio((const float *)payload, n_samples,
                                           ac->quant_levels, tokens_out);
    return 0;
}

static int omni_rgb_handler(void *ctx, const void *payload, uint32_t n_bytes,
                            uint32_t *tokens_out, uint32_t token_cap, uint32_t *n_out)
{
    (void)ctx;
    uint32_t n_pixels = n_bytes / 3u;
    if (n_pixels > token_cap) {
        return -1;
    }
    *n_out = wubu_omni_encode_rgb((const uint8_t *)payload, n_pixels, tokens_out);
    return 0;
}

static void test_omni_dispatcher(void)
{
    WuBuOmniDispatcher disp;
    CHECK(wubu_omni_dispatcher_init(&disp, 256u) == 0, "omni dispatcher init");
    AudioHandlerCtx ac;
    ac.quant_levels = 256u;
    CHECK(wubu_omni_dispatcher_register(&disp, WUBU_FLEX_MOD_TEXT, omni_text_handler, NULL) == 0,
          "register text handler");
    CHECK(wubu_omni_dispatcher_register(&disp, WUBU_FLEX_MOD_ZEPHYR_AUDIO,
                                        omni_audio_handler, &ac) == 0,
          "register audio handler");
    CHECK(wubu_omni_dispatcher_register(&disp, WUBU_FLEX_MOD_PIXEL_RGB,
                                        omni_rgb_handler, NULL) == 0,
          "register rgb handler");
    CHECK(wubu_omni_dispatcher_register(&disp, WUBU_FLEX_MOD_VIDEO,
                                        omni_rgb_handler, NULL) == 0,
          "register video handler");

    uint32_t tokens[256];
    uint32_t nt = 0u;
    WuBuOmniDispatchStats stats;

    const char *text = "WuBu";
    CHECK(wubu_omni_dispatcher_dispatch(&disp, WUBU_FLEX_MOD_TEXT, text, 4u,
                                        tokens, 256u, &nt, &stats) == 0, "dispatch text");
    CHECK(nt == 4u && tokens[0] == 'W' && tokens[3] == 'u', "text tokens roundtrip");
    CHECK(stats.modality == WUBU_FLEX_MOD_TEXT && stats.checksum != 0u, "text dispatch stats");
    uint8_t text_back[8];
    CHECK(wubu_omni_decode_text(tokens, nt, text_back) == 4u &&
          memcmp(text_back, text, 4u) == 0, "text decode roundtrip");

    float audio[16];
    for (uint32_t i = 0; i < 16u; i++) {
        audio[i] = sinf(0.4f * (float)i);
    }
    CHECK(wubu_omni_dispatcher_dispatch(&disp, WUBU_FLEX_MOD_ZEPHYR_AUDIO,
                                        audio, (uint32_t)sizeof(audio),
                                        tokens, 256u, &nt, &stats) == 0, "dispatch audio");
    CHECK(nt == 16u, "audio token count");
    float audio_back[16];
    CHECK(wubu_omni_decode_zephyr_audio(tokens, nt, 256u, audio_back) == 16u, "audio decode");
    double max_audio_err = 0.0;
    for (uint32_t i = 0; i < 16u; i++) {
        double e = fabs((double)audio[i] - (double)audio_back[i]);
        if (e > max_audio_err) {
            max_audio_err = e;
        }
    }
    CHECK(max_audio_err <= 1.0 / 255.0 + 1e-6, "audio roundtrip within quantization error");
    printf("[metric] omni zephyr_audio max_err=%.6f tokens=%u\n", max_audio_err, nt);

    uint8_t rgb[15];
    for (uint32_t i = 0; i < 15u; i++) {
        rgb[i] = (uint8_t)(i * 17u + 3u);
    }
    CHECK(wubu_omni_dispatcher_dispatch(&disp, WUBU_FLEX_MOD_PIXEL_RGB,
                                        rgb, 15u, tokens, 256u, &nt, &stats) == 0,
          "dispatch rgb");
    CHECK(nt == 5u, "rgb token count");
    uint8_t rgb_back[15];
    CHECK(wubu_omni_decode_rgb(tokens, nt, rgb_back) == 5u && memcmp(rgb_back, rgb, 15u) == 0,
          "rgb decode exact");

    uint8_t video[18];
    for (uint32_t i = 0; i < 18u; i++) {
        video[i] = (uint8_t)(i * 11u + 5u);
    }
    CHECK(wubu_omni_dispatcher_dispatch(&disp, WUBU_FLEX_MOD_VIDEO,
                                        video, 18u, tokens, 256u, &nt, &stats) == 0,
          "dispatch video");
    CHECK(nt == 6u, "video token count");
    CHECK(disp.dispatch_count[WUBU_FLEX_MOD_TEXT] == 1u &&
          disp.dispatch_count[WUBU_FLEX_MOD_VIDEO] == 1u, "dispatcher per-modality counters");

    /* Direct codec: video encoder (2 frames x 3 pixels). */
    uint32_t vtok[16];
    uint32_t vn = wubu_omni_encode_video(video, 2u, 3u, vtok);
    CHECK(vn == 6u, "video encoder token count");
}

static void test_engine_mode_names(void)
{
    const char *seen[WUBU_FLEX_MODE_COUNT];
    for (int m = 0; m < (int)WUBU_FLEX_MODE_COUNT; m++) {
        const char *name = wubu_flex_mode_name((WuBuFlexMode)m);
        CHECK(name != NULL && strcmp(name, "unknown") != 0, "mode has a name");
        seen[m] = name;
        for (int p = 0; p < m; p++) {
            CHECK(strcmp(seen[p], name) != 0, "mode names are unique");
        }
    }
}

int main(void)
{
    printf("=== WuBu Flexible Inference & Decoding Gate Suite ===\n");
    test_rng_and_math();
    test_sampler_suite();
    test_cfg_and_json_gate();
    test_speculative_gate();
    test_diffusion_gate();
    test_pondering_gate();
    test_beam_search();
    test_hyperbolic_mcts();
    test_best_of_n_consensus();
    test_geodesic_reranker_mrr();
    test_streaming_chat_and_completion();
    test_fim_usage();
    test_canvas_ops();
    test_omni_dispatcher();
    test_engine_mode_names();
    printf("=== WuBu Flexible Inference Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}


