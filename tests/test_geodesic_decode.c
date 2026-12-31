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
 *   4. The squared-distance clamp zeroes gradients in the clamped regime.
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

static void test_clamp_zero_grad(void)
{
    printf("[4] distance clamp yields zero gradient for clamped logits\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.geodesic_decode = 1u;
    cfg.geodesic_max_dist2 = 1e-6f;   /* forces every squared distance to clamp */
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "init");
    uint8_t tok[6] = {5, 6, 7, 8, 9, 10};
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, tok, 6u, grad, &bn2);
    CHECK(isfinite(loss), "loss finite under clamp");
    CHECK(grad[m.off_geo_tau] == 0.0, "clamped logits give zero tau gradient");
    int ok = 1;
    fd_check(&m, tok, 6u, grad, m.off_emb + (size_t)7 * cfg.d_model + 2u, 1e-3, &ok);
    CHECK(ok, "clamped-regime gradient still matches finite differences");
    free(grad);
    wubu_free(&m);
}

int main(void)
{
    test_layout();
    test_forward_bounds();
    test_gradients();
    test_clamp_zero_grad();
    printf("geodesic decode tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
