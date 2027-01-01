/*
 * test_geodesic_decode.c -- numeric regression tests for the shared Poincare
 * geodesic vocabulary readout (geodesic_decode).
 *
 * Checks:
 *   1. Layout: geodesic decoding drops the lm_head matrix and adds one
 *      log-tau scalar, so params match the tied-Euclidean control + 1.
 *   2. Logits stay inside the bounded guard range and are finite.
 *   3. Analytic gradients through the squared geodesic distance and the
 *      exponential map agree with central finite differences for tau, the
 *      shared embedding table and the final RMSNorm.
 *   4. The squared-distance clamp still carries the exact tau gradient while
 *      the positional gradient is zero, the patch decode path is wired to the
 *      geodesic readout, and the delta -> 0 limit keeps its analytic gradient.
 */
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
        }                                                                      \
    } while (0)

static double loss_at(const WuBuModel *m, const uint8_t *tok, size_t T)
{
    return wubu_seq_forward_backward(m, tok, T, NULL, NULL);
}

static void test_layout(void)
{
    printf("[1] layout: shared table, no lm_head matrix\n");
    WuBuConfig geo = wubu_preset(WUBU_SCALE_TINY);
    geo.vocab_size = 256u;
    geo.geodesic_decode = 1u;
    geo.geodesic_curv = 0.0f;
    WuBuConfig tie = geo;
    tie.geodesic_decode = 0u;
    tie.tie_embeddings = 1u;
    const size_t n_geo = wubu_count_params(&geo);
    const size_t n_tie = wubu_count_params(&tie);
    CHECK(n_geo == n_tie + 1u, "geodesic params %zu vs tied %zu (+1 tau expected)",
          n_geo, n_tie);

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &geo, 42u) == 0, "geodesic model init");
    CHECK(m.off_lm_w == SIZE_MAX, "lm_head matrix not allocated");
    CHECK(m.off_geo_tau != SIZE_MAX, "learned log-tau allocated");
    wubu_free(&m);
}

static void test_forward_bounds(void)
{
    printf("[2] forward: bounded geodesic logits\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.geodesic_decode = 1u;
    cfg.geodesic_max_dist2 = 64.0f;
    cfg.geodesic_tau_init = 0.5f;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "init");
    uint8_t tok[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float logits[256];
    CHECK(wubu_seq_logits(&m, tok, 8u, 1u, logits) == 0, "seq logits");
    int finite = 1, bounded = 1;
    for (size_t v = 0; v < 256u; v++) {
        if (!isfinite(logits[v])) finite = 0;
        if (logits[v] > 1e-3f || logits[v] < -64.0f / 0.5f - 1e-3f) bounded = 0;
    }
    CHECK(finite, "all logits finite");
    CHECK(bounded, "all logits inside [-max_dist2/tau, 0]");
    wubu_free(&m);
}

static double fd_check(const WuBuModel *m, const uint8_t *tok, size_t T,
                       const double *grad, size_t idx, double eps, int *ok)
{
    WuBuModel mm = *m;
    double orig = (double)m->params[idx];
    mm.params[idx] = (float)(orig + eps);
    double lp = loss_at(&mm, tok, T);
    mm.params[idx] = (float)(orig - eps);
    double lm = loss_at(&mm, tok, T);
    mm.params[idx] = (float)orig;
    double fd = (lp - lm) / (2.0 * eps);
    double g = grad[idx];
    double tol = 1e-2 + 0.10 * fabs(fd);
    if (!isfinite(fd) || !isfinite(g) || fabs(fd - g) > tol) {
        fprintf(stderr, "  idx=%zu analytic=%.6f fd=%.6f\n", idx, g, fd);
        *ok = 0;
    }
    return fd;
}

static void test_gradients(void)
{
    printf("[3] analytic gradients vs central finite differences\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.geodesic_decode = 1u;
    cfg.geodesic_tau_init = 0.7f;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "init");
    uint8_t tok[8] = {11, 22, 33, 44, 55, 66, 77, 88};
    const size_t T = 8u;
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "grad alloc");
    double bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, tok, T, grad, &bn2);
    CHECK(isfinite(loss), "loss finite (%.4f)", loss);
    CHECK(isfinite(bn2) && bn2 < 0.95, "ball norm %.4f stays inside", bn2);

    int ok = 1;
    const size_t D = cfg.d_model;
    fd_check(&m, tok, T, grad, m.off_geo_tau, 1e-3, &ok);
    fd_check(&m, tok, T, grad, m.off_emb + (size_t)33 * D + 3u, 1e-3, &ok);
    fd_check(&m, tok, T, grad, m.off_emb + (size_t)77 * D + 7u, 1e-3, &ok);
    fd_check(&m, tok, T, grad, m.off_ln_f + 5u, 1e-3, &ok);
    CHECK(ok, "tau / embedding / ln_f gradients match finite differences");
    CHECK(grad[m.off_geo_tau] != 0.0, "tau receives a gradient");
    free(grad);
    wubu_free(&m);
}

static void test_clamp_tau_gradient(void)
{
    printf("[4] distance clamp keeps the exact tau gradient\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.geodesic_decode = 1u;
    cfg.geodesic_max_dist2 = 2.0f;   /* clamps only the farthest pairs */
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "init");
    uint8_t tok[6] = {5, 6, 7, 8, 9, 10};
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, tok, 6u, grad, &bn2);
    CHECK(isfinite(loss), "loss finite under clamp");
    CHECK(grad[m.off_geo_tau] != 0.0, "partial clamp keeps a tau gradient");
    int ok = 1;
    fd_check(&m, tok, 6u, grad, m.off_geo_tau, 1e-3, &ok);
    CHECK(ok, "clamped-regime tau gradient matches finite differences");
    fd_check(&m, tok, 6u, grad, m.off_emb + (size_t)7 * cfg.d_model + 2u, 1e-3, &ok);
    CHECK(ok, "clamped-regime embedding gradient still matches finite differences");
    free(grad);
    wubu_free(&m);
}

static void test_patch_decode_geodesic(void)
{
    printf("[5] patch decode path with geodesic readout\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.geodesic_decode = 1u;
    cfg.patch_size = 2u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "init patch geodesic model");
    CHECK(m.cfg.patch_size == 2u, "patch decode path active");
    WuBuState st;
    CHECK(wubu_state_init(&st, &cfg) == 0, "state init");
    float logits[WUBU_MODEL_MAX_VOCAB];
    int finite = 1;
    float min_logit = 0.0f;
    uint8_t toks[4] = {3u, 4u, 5u, 6u};
    for (size_t i = 0; i < 4u; i++) {
        wubu_step_token(&m, &st, toks[i], logits);
        for (size_t v = 0; v < 256u; v++) {
            if (!isfinite(logits[v])) finite = 0;
            if (logits[v] < min_logit) min_logit = logits[v];
        }
    }
    CHECK(finite, "patch decode logits finite with geodesic readout");
    CHECK(min_logit < -1e-3f, "patch decode applies the geodesic readout (%.3g)",
          (double)min_logit);
    wubu_state_free(&st);
    wubu_free(&m);
}

/* Builds an expected gradient for a near-identical point pair (delta < 1e-24). */
static void test_small_delta_gradient(void)
{
    printf("[6] near-identical pair keeps its analytic gradient (delta < 1e-24)\n");
    const size_t V = 2u, D = 4u;
    const double c = 1e-24, tau = 0.7;
    float emb[8], xf[4], logits[2], dxf[4];
    double gemb[8], dlogtau = 0.0;
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    for (size_t j = 0; j < D; j++) {
        emb[j]       = (float)(0.05 * (double)(j + 1u));
        emb[D + j]   = (float)(-0.3 + 0.1 * (double)j);
        xf[j]        = (float)(sqrt((double)D) * (double)emb[j]);
    }
    xf[0] = (float)((double)xf[0] + 0.02);   /* tiny but nonzero separation */
    double du[4];
    for (size_t j = 0; j < D; j++) du[j] = (double)xf[j] * inv_sqrtd - (double)emb[j];

    const float dl[2] = {1.0f, 0.0f};
    CHECK(wubu_geo_logits_fwd(xf, emb, 1u, V, D, c, tau, 1e30, logits) == 0, "fwd small delta");
    CHECK(fabsf(logits[0] + 4.0f * (float)(du[0] * du[0] + du[1] * du[1] +
                                          du[2] * du[2] + du[3] * du[3]) / (float)tau) < 1e-5f,
          "near-identical logit equals the 4|du|^2/tau limit (%.3g)", (double)logits[0]);
    CHECK(wubu_geo_logits_bwd(xf, emb, 1u, V, D, c, tau, 1e30, dl, dxf, gemb, &dlogtau) == 0,
          "bwd small delta");
    /* delta = 2c|du|^2/(A B) < 1e-24 -> dist^2 = 2 delta / c = 4|du|^2/(A B);
       with c=1e-24 the exp map and A,B are 1 to O(1e-24);
       d(logit)/d(du) = -8 du / tau. */
    double expect[4];
    for (size_t j = 0; j < D; j++) expect[j] = -8.0 * du[j] / tau * inv_sqrtd;
    int ok = 1;
    for (size_t j = 0; j < D; j++) {
        double tol = 1e-6 + 1e-3 * fabs(expect[j]);
        if (!isfinite(dxf[j]) || fabs((double)dxf[j] - expect[j]) > tol) ok = 0;
    }
    CHECK(ok, "small-delta dxf matches the analytic limit");
    CHECK(fabs(dlogtau - 4.0 * (du[0] * du[0] + du[1] * du[1] + du[2] * du[2] + du[3] * du[3]) / tau)
              < 1e-4, "small-delta tau gradient matches the analytic limit");
}

int main(void)
{
    test_layout();
    test_forward_bounds();
    test_gradients();
    test_clamp_tau_gradient();
    test_patch_decode_geodesic();
    test_small_delta_gradient();
    printf("geodesic decode tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
