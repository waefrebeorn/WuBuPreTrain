/*
 * test_nemo_opt_ns_scale.c -- strict scale-invariance regression for
 * wubu_nemo_newton_schulz (NeMo Emerging-Optimizers issue #229).
 *
 * Confirmed weakness: the normalization prelude used 1 / (||G||_F + eps) with
 * the default ns_eps = 1e-7.  Any input whose Frobenius norm fell below that
 * floor was normalized far outside the Newton-Schulz iteration's tuned
 * singularity band, so the polar iteration silently returned a non-orthogonal
 * matrix (no error, no NaN -- a silent fallback).  Small gradient blocks near
 * convergence therefore lost their Muon orthogonalization.
 *
 * Numeric contract enforced here:
 *   1. For the default ns_eps, the polar factor is orthogonal to < 1e-6 for
 *      input norms spanning 1 down to 1e-12, independent of input scale.
 *   2. Outputs at every scale match the unit-scale polar factor (scale
 *      invariance, max abs diff < 1e-9).
 *   3. A single Muon step is invariant to a positive rescaling of the
 *      Euclidean gradient (end-to-end use of the orthogonalizer).
 *   4. Below the configured floor the map is a documented no-op (unchanged
 *      output); NaN input still fails loudly with -3.
 *
 * Pure C11; builds under -Werror and ASan+UBSan+LSan.
 */
#include "wubu_nemo_opt.h"
#include "wubu_riemann_opt.h"

#include <math.h>
#include <stdint.h>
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

static void fill_matrix(double *A, size_t n, double scale)
{
    uint64_t state = 0x1234567ULL;
    for (size_t i = 0; i < n * n; i++) {
        state = state * 1103515245ULL + 12345ULL;
        double r = (double)((state >> 8) & 0xFFFFu) / 32767.5 - 1.0;
        A[i] = r * scale;
    }
}

static double max_abs_diff(const double *a, const double *b, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > worst) worst = d;
    }
    return worst;
}

static int test_polar_scale_invariance(void)
{
    enum { N = 8 };
    const int steps = 16;
    const double a = 1.5, b = -0.5, c = 0.0;

    WuBuNemoMuonCfg cfg;
    wubu_nemo_muon_cfg_default(&cfg);

    double base[N * N], ref[N * N], work[N * N];
    fill_matrix(base, N, 1.0);
    memcpy(ref, base, sizeof(ref));
    int rc = wubu_nemo_newton_schulz(ref, N, N, steps, a, b, c, cfg.ns_eps);
    CHECK(rc == 0, "unit-norm Newton-Schulz returns 0");
    double ref_resid = wubu_nemo_ortho_residual(ref, N, N);
    CHECK(ref_resid < 1e-6, "unit-norm polar residual < 1e-6");

    static const double scales[] = { 1.0, 1e-3, 1e-6, 1e-9, 1e-12 };
    double worst_resid = ref_resid;
    double worst_diff = 0.0;
    for (size_t s = 0; s < sizeof(scales) / sizeof(scales[0]); s++) {
        for (size_t i = 0; i < (size_t)(N * N); i++) work[i] = base[i] * scales[s];
        int r = wubu_nemo_newton_schulz(work, N, N, steps, a, b, c, cfg.ns_eps);
        double resid = wubu_nemo_ortho_residual(work, N, N);
        double diff = max_abs_diff(work, ref, (size_t)(N * N));
        if (resid > worst_resid) worst_resid = resid;
        if (diff > worst_diff) worst_diff = diff;
        CHECK(r == 0, "small-norm Newton-Schulz returns 0");
        CHECK(resid < 1e-6, "small-norm polar residual < 1e-6");
    }
    CHECK(worst_diff < 1e-9, "polar factor is scale invariant (max abs diff < 1e-9)");
    CHECK(fabs(wubu_nemo_spectral_norm(ref, N, N, 16) - 1.0) < 1e-6,
          "polar factor spectral norm == 1");

    /* Below the configured floor the map is a documented no-op. */
    double tiny[N * N];
    fill_matrix(tiny, N, 1e-20);
    double tiny0[N * N];
    memcpy(tiny0, tiny, sizeof(tiny0));
    int noop = wubu_nemo_newton_schulz(tiny, N, N, steps, a, b, c, cfg.ns_eps);
    CHECK(noop == 0, "below-floor input returns 0");
    CHECK(memcmp(tiny, tiny0, sizeof(tiny)) == 0,
          "below-floor input is left unchanged (no silent degeneration)");

    /* NaN must still fail loudly. */
    double bad[N * N];
    fill_matrix(bad, N, 1.0);
    bad[3] = NAN;
    CHECK(wubu_nemo_newton_schulz(bad, N, N, steps, a, b, c, cfg.ns_eps) == -3,
          "NaN input rejected with -3");

    printf("[metric] ns_scale_invariance worst_resid=%.3e worst_diff=%.3e\n",
           worst_resid, worst_diff);
    return 0;
}

static int test_muon_step_gradient_scale_invariance(void)
{
    const size_t rows = 4u, cols = 4u, n = rows * cols;
    const double c = 0.05;

    WuBuNemoMuonCfg cfg;
    wubu_nemo_muon_cfg_default(&cfg);
    cfg.ns_steps = 16;
    cfg.ball_margin = 0.12;
    cfg.ball_closure_max = 0.85;
    cfg.max_tangent_norm = 1.0;
    cfg.use_holo = 0;

    WuBuNemoMuon s1, s2;
    if (wubu_nemo_muon_init(&s1, &cfg, rows, cols) != 0) return -1;
    if (wubu_nemo_muon_init(&s2, &cfg, rows, cols) != 0) {
        wubu_nemo_muon_destroy(&s1);
        return -1;
    }

    double X1[16], X2[16], g1[16], g2[16];
    for (size_t i = 0; i < n; i++) {
        X1[i] = 0.02 * sin(0.3 * (double)(i + 1u));
        X2[i] = X1[i];
        g1[i] = 1e-4 * cos(0.5 * (double)(i + 1u));
        g2[i] = g1[i] * 1e-9;
    }

    int rc1 = wubu_nemo_muon_step(&s1, c, X1, g1, 0.08, NULL);
    int rc2 = wubu_nemo_muon_step(&s2, c, X2, g2, 0.08, NULL);
    CHECK(rc1 == 0 && rc2 == 0, "both scaled-gradient Muon steps succeed");

    double diff = max_abs_diff(X1, X2, n);
    CHECK(diff < 1e-9, "Muon step is invariant to positive gradient scaling");

    printf("[metric] muon_step_scale_invariance max_diff=%.3e\n", diff);
    wubu_nemo_muon_destroy(&s1);
    wubu_nemo_muon_destroy(&s2);
    return 0;
}

int main(void)
{
    test_polar_scale_invariance();
    test_muon_step_gradient_scale_invariance();
    printf("[summary] pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}
