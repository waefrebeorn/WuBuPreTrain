/*
 * test_plato_absorb_frechet.c -- Regression tests for the hyperbolic
 * Frechet (Karcher) mean: line-searched convergence, monotone dispersion and
 * first-order optimality on dispersed Poincare-ball point sets.
 */
#include "wubu_plato_absorb.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static uint64_t rng_next(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double rng_unit(uint64_t *state)
{
    return (double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double sqnorm(const double *x, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t j = 0u; j < dim; j++) s += x[j] * x[j];
    return s;
}

static double dispersion(const double *pts, size_t n, uint32_t dim,
                         const double *m, double c, double eps)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = wubu_absorb_dist(pts + i * dim, m, dim, c, eps);
        if (!(d >= 0.0)) return -1.0;
        s += d * d;
    }
    return s;
}

/* Independent log_m(y) built from the public Mobius addition. */
static int log_map_at(const double *m, const double *y, uint32_t dim,
                      double c, double eps, double *out)
{
    double *negm = (double *)malloc((size_t)dim * sizeof(double));
    double *diff = (double *)malloc((size_t)dim * sizeof(double));
    if (!negm || !diff) {
        free(negm);
        free(diff);
        return -1;
    }
    for (uint32_t j = 0u; j < dim; j++) negm[j] = -m[j];
    int rc = wubu_absorb_mobius_add(negm, y, dim, c, 1.0 - eps, eps, diff);
    if (rc != 0) {
        free(negm);
        free(diff);
        return -1;
    }
    double dn = sqrt(sqnorm(diff, dim));
    if (dn <= eps) {
        for (uint32_t j = 0u; j < dim; j++) out[j] = 0.0;
        free(negm);
        free(diff);
        return 0;
    }
    double A = 1.0 - c * sqnorm(m, dim);
    if (A < eps) A = eps;
    double lambda = 2.0 / A;
    double arg = sqrt(c) * dn;
    if (arg > 1.0 - eps) arg = 1.0 - eps;
    double coeff = (2.0 / (sqrt(c) * lambda)) * atanh(arg) / dn;
    for (uint32_t j = 0u; j < dim; j++) out[j] = coeff * diff[j];
    free(negm);
    free(diff);
    return 0;
}

/* Independent exp_m(v) built from the public Mobius addition. */
static int exp_map_at(const double *m, const double *v, uint32_t dim, double c,
                      double eps, double *out)
{
    double *u = (double *)malloc((size_t)dim * sizeof(double));
    if (!u) return -1;
    double vn = sqrt(sqnorm(v, dim));
    if (vn <= 0.0) {
        memcpy(out, m, (size_t)dim * sizeof(double));
        free(u);
        return 0;
    }
    double A = 1.0 - c * sqnorm(m, dim);
    if (A < eps) A = eps;
    double lambda = 2.0 / A;
    double arg = sqrt(c) * lambda * vn * 0.5;
    double coeff = (arg < eps) ? (lambda * 0.5)
                               : (tanh(arg) / (sqrt(c) * vn));
    for (uint32_t j = 0u; j < dim; j++) u[j] = coeff * v[j];
    int rc = wubu_absorb_mobius_add(m, u, dim, c, 1.0 - eps, eps, out);
    free(u);
    return rc;
}

static int mean_log(const double *pts, size_t n, uint32_t dim,
                    const double *m, double c, double eps,
                    double *mean_out)
{
    double *lg = (double *)malloc((size_t)dim * sizeof(double));
    if (!lg) return -1;
    for (uint32_t j = 0u; j < dim; j++) mean_out[j] = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (log_map_at(m, pts + i * dim, dim, c, eps, lg) != 0) {
            free(lg);
            return -1;
        }
        for (uint32_t j = 0u; j < dim; j++) mean_out[j] += lg[j];
    }
    for (uint32_t j = 0u; j < dim; j++) mean_out[j] /= (double)n;
    free(lg);
    return 0;
}

static double mean_log_norm(const double *pts, size_t n, uint32_t dim,
                            const double *m, double c, double eps)
{
    double *acc = (double *)malloc((size_t)dim * sizeof(double));
    if (!acc) return -1.0;
    double v = -1.0;
    if (mean_log(pts, n, dim, m, c, eps, acc) == 0)
        v = sqrt(sqnorm(acc, dim));
    free(acc);
    return v;
}

/* Independent damped gradient-descent oracle (step 0.25, 2000 iterations). */
static int oracle_mean(const double *pts, size_t n, uint32_t dim, double c,
                       double eps, double *out)
{
    double *m = (double *)malloc((size_t)dim * sizeof(double));
    double *acc = (double *)malloc((size_t)dim * sizeof(double));
    double *step = (double *)malloc((size_t)dim * sizeof(double));
    double *mn = (double *)malloc((size_t)dim * sizeof(double));
    if (!m || !acc || !step || !mn) {
        free(m); free(acc); free(step); free(mn);
        return -1;
    }
    for (uint32_t j = 0u; j < dim; j++) {
        m[j] = 0.0;
        for (size_t i = 0u; i < n; i++) m[j] += pts[i * dim + j];
        m[j] /= (double)n;
    }
    if (wubu_absorb_clamp(m, dim, c, 1.0 - eps, eps) != 0) {
        free(m); free(acc); free(step); free(mn);
        return -1;
    }
    for (int it = 0; it < 2000; it++) {
        if (mean_log(pts, n, dim, m, c, eps, acc) != 0) {
            free(m); free(acc); free(step); free(mn);
            return -1;
        }
        for (uint32_t j = 0u; j < dim; j++) step[j] = 0.25 * acc[j];
        if (exp_map_at(m, step, dim, c, eps, mn) != 0) {
            free(m); free(acc); free(step); free(mn);
            return -1;
        }
        memcpy(m, mn, (size_t)dim * sizeof(double));
    }
    memcpy(out, m, (size_t)dim * sizeof(double));
    free(m); free(acc); free(step); free(mn);
    return 0;
}

/* Recreate the historical unit-step Karcher flow to show the regression is gone. */
static int undamped_mean(const double *pts, size_t n, uint32_t dim, double c,
                         double eps, double *out)
{
    double *m = (double *)malloc((size_t)dim * sizeof(double));
    double *acc = (double *)malloc((size_t)dim * sizeof(double));
    double *mn = (double *)malloc((size_t)dim * sizeof(double));
    if (!m || !acc || !mn) {
        free(m); free(acc); free(mn);
        return -1;
    }
    for (uint32_t j = 0u; j < dim; j++) {
        m[j] = 0.0;
        for (size_t i = 0u; i < n; i++) m[j] += pts[i * dim + j];
        m[j] /= (double)n;
    }
    if (wubu_absorb_clamp(m, dim, c, 1.0 - eps, eps) != 0) {
        free(m); free(acc); free(mn);
        return -1;
    }
    for (int it = 0; it < 64; it++) {
        if (mean_log(pts, n, dim, m, c, eps, acc) != 0) {
            free(m); free(acc); free(mn);
            return -1;
        }
        if (exp_map_at(m, acc, dim, c, eps, mn) != 0) {
            free(m); free(acc); free(mn);
            return -1;
        }
        memcpy(m, mn, (size_t)dim * sizeof(double));
    }
    memcpy(out, m, (size_t)dim * sizeof(double));
    free(m); free(acc); free(mn);
    return 0;
}

static void fill_dispersed(double *pts, size_t *n_out, uint32_t *dim_out,
                           double c, double ratio, double eps, int mode)
{
    size_t n = 4u;
    uint32_t dim = 4u;
    double v[4][4] = {
        { 1.5, 0.0, 0.0, 0.0 },
        { 0.0, 1.5, 0.0, 0.0 },
        { 0.0, 0.0, -1.5, 0.0 },
        { 0.0, 0.0, 0.0, 1.5 }
    };
    if (mode == 1) {
        /* A second near-boundary configuration with no orthogonal symmetry. */
        double w[4][4] = {
            { 1.2, 0.6, 0.0, 0.0 },
            { 0.0, 1.1, 0.7, 0.0 },
            { 0.6, 0.0, -1.2, 0.3 },
            { 0.2, 0.4, 0.5, -1.1 }
        };
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) v[i][j] = w[i][j];
    }
    for (size_t i = 0u; i < n; i++)
        (void)wubu_absorb_exp0(v[i], dim, c, ratio, eps, pts + i * dim);
    *n_out = n;
    *dim_out = dim;
}

static void test_dispersed_convergence(void)
{
    printf("[Frechet 1] dispersed tetrahedron converges to the Karcher minimizer\n");
    const double eps = 1e-12;
    double curvatures[3] = { 0.25, 1.0, 2.5 };
    double ratios[2] = { 0.5, 0.85 };

    for (int ci = 0; ci < 3; ci++) {
        for (int ri = 0; ri < 2; ri++) {
            double c = curvatures[ci];
            double ratio = ratios[ri];
            double pts[16];
            size_t n = 0u;
            uint32_t dim = 0u;
            fill_dispersed(pts, &n, &dim, c, ratio, eps, 0);

            double mean[4];
            memset(mean, 0, sizeof(mean));
            CHECK(wubu_absorb_frechet_mean(pts, n, dim, c, eps, 64u, mean) == 0,
                  "frechet mean succeeds c=%.2f ratio=%.2f", c, ratio);

            double d_mean = dispersion(pts, n, dim, mean, c, eps);
            CHECK(d_mean >= 0.0 && isfinite(d_mean),
                  "dispersion finite c=%.2f ratio=%.2f", c, ratio);
            CHECK(c * sqnorm(mean, dim) <= ratio * ratio + 1e-9,
                  "mean interior c=%.2f ratio=%.2f bn2=%.9f", c, ratio,
                  c * sqnorm(mean, dim));

            /* First-order optimality of the Karcher objective. */
            double gl = mean_log_norm(pts, n, dim, mean, c, eps);
            CHECK(gl >= 0.0 && gl <= 1e-7,
                  "mean log stationarity c=%.2f ratio=%.2f |grad|=%.3e",
                  c, ratio, gl);

            /* Independent damped oracle agrees. */
            double oracle[4];
            CHECK(oracle_mean(pts, n, dim, c, eps, oracle) == 0,
                  "oracle mean c=%.2f ratio=%.2f", c, ratio);
            double d_oracle = dispersion(pts, n, dim, oracle, c, eps);
            CHECK(fabs(d_mean - d_oracle) <= 1e-6 * (1.0 + d_oracle),
                  "oracle agreement c=%.2f ratio=%.2f mean=%.9f oracle=%.9f",
                  c, ratio, d_mean, d_oracle);

            /* Must beat a plain clamped Euclidean mean. */
            double euc[4];
            for (uint32_t j = 0u; j < dim; j++) {
                euc[j] = 0.0;
                for (size_t i = 0u; i < n; i++) euc[j] += pts[i * dim + j];
                euc[j] /= (double)n;
            }
            (void)wubu_absorb_clamp(euc, dim, c, 1.0 - eps, eps);
            double d_euc = dispersion(pts, n, dim, euc, c, eps);
            CHECK(d_mean <= d_euc + 1e-9,
                  "beats euclidean mean c=%.2f ratio=%.2f mean=%.9f euc=%.9f",
                  c, ratio, d_mean, d_euc);

            /* And must beat the historical unit-step iterate. */
            double und[4];
            CHECK(undamped_mean(pts, n, dim, c, eps, und) == 0,
                  "undamped reference c=%.2f ratio=%.2f", c, ratio);
            double d_und = dispersion(pts, n, dim, und, c, eps);
            CHECK(d_mean <= d_und + 1e-9,
                  "monotone vs undamped c=%.2f ratio=%.2f mean=%.9f undamped=%.9f",
                  c, ratio, d_mean, d_und);
        }
    }
}

static void test_canonical_numeric_regression(void)
{
    printf("[Frechet 2] canonical tetrahedron numeric regression\n");
    const double c = 1.0, ratio = 0.85, eps = 1e-12;
    double pts[16];
    size_t n = 0u;
    uint32_t dim = 0u;
    fill_dispersed(pts, &n, &dim, c, ratio, eps, 0);

    double mean[4];
    CHECK(wubu_absorb_frechet_mean(pts, n, dim, c, eps, 64u, mean) == 0,
          "canonical mean succeeds");
    double d_mean = dispersion(pts, n, dim, mean, c, eps);
    double d_und = 0.0;
    double und[4];
    CHECK(undamped_mean(pts, n, dim, c, eps, und) == 0, "canonical undamped");
    d_und = dispersion(pts, n, dim, und, c, eps);

    /* Measured before: 39.249696 (undamped). After: 22.479634. */
    CHECK(d_mean <= 22.55,
          "canonical dispersion %.6f <= 22.55 (was %.6f)", d_mean, d_und);
    CHECK(d_mean < d_und - 10.0,
          "canonical beats undamped by >10 (%.6f vs %.6f)", d_mean, d_und);
}

static void test_monotone_iterates(void)
{
    printf("[Frechet 3] dispersion is non-increasing with iteration budget\n");
    const double c = 1.0, ratio = 0.85, eps = 1e-12;
    double pts[16];
    size_t n = 0u;
    uint32_t dim = 0u;
    fill_dispersed(pts, &n, &dim, c, ratio, eps, 1);

    double prev = HUGE_VAL;
    size_t budgets[7] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u };
    for (size_t b = 0u; b < 7u; b++) {
        double mean[4];
        CHECK(wubu_absorb_frechet_mean(pts, n, dim, c, eps, budgets[b], mean) == 0,
              "iter budget %zu succeeds", budgets[b]);
        double d = dispersion(pts, n, dim, mean, c, eps);
        CHECK(isfinite(d) && d >= 0.0, "iter budget %zu finite", budgets[b]);
        CHECK(d <= prev + 1e-12,
              "iter budget %zu monotone %.9f <= %.9f", budgets[b], d, prev);
        prev = d;
    }
}

static void test_degenerate_and_invalid(void)
{
    printf("[Frechet 4] degenerate inputs and invalid arguments\n");
    const double c = 1.0, ratio = 0.85, eps = 1e-12;
    const uint32_t dim = 4u;

    double dup[2 * 4];
    double v[4] = { 0.3, -0.2, 0.15, 0.25 };
    (void)wubu_absorb_exp0(v, dim, c, ratio, eps, dup);
    memcpy(dup + dim, dup, (size_t)dim * sizeof(double));
    double mean[4];
    CHECK(wubu_absorb_frechet_mean(dup, 2u, dim, c, eps, 32u, mean) == 0,
          "duplicate points mean succeeds");
    double err = 0.0;
    for (uint32_t j = 0u; j < dim; j++) err += fabs(mean[j] - dup[j]);
    CHECK(err < 1e-8, "duplicate points collapse err=%.3e", err);

    CHECK(wubu_absorb_frechet_mean(dup, 1u, dim, c, eps, 8u, mean) == 0,
          "single point mean succeeds");
    err = 0.0;
    for (uint32_t j = 0u; j < dim; j++) err += fabs(mean[j] - dup[j]);
    CHECK(err < 1e-12, "single point preserved err=%.3e", err);

    CHECK(wubu_absorb_frechet_mean(NULL, 2u, dim, c, eps, 8u, mean) == -1,
          "NULL points rejected");
    CHECK(wubu_absorb_frechet_mean(dup, 2u, dim, c, eps, 8u, NULL) == -1,
          "NULL output rejected");
    CHECK(wubu_absorb_frechet_mean(dup, 0u, dim, c, eps, 8u, mean) == -1,
          "zero n rejected");
    CHECK(wubu_absorb_frechet_mean(dup, 2u, 0u, c, eps, 8u, mean) == -1,
          "zero dim rejected");
    CHECK(wubu_absorb_frechet_mean(dup, 2u, dim, 0.0, eps, 8u, mean) == -1,
          "zero curvature rejected");
    CHECK(wubu_absorb_frechet_mean(dup, 2u, dim, c, 0.0, 8u, mean) == -1,
          "zero eps rejected");
    CHECK(wubu_absorb_frechet_mean(dup, 2u, dim, c, 1.0, 8u, mean) == -1,
          "eps >= 1 rejected");
    CHECK(wubu_absorb_frechet_mean(dup, 2u, dim, c, eps, 0u, mean) == -1,
          "zero iterations rejected");

    double nanpts[8];
    memcpy(nanpts, dup, sizeof(nanpts));
    nanpts[5] = NAN;
    CHECK(wubu_absorb_frechet_mean(nanpts, 2u, dim, c, eps, 8u, mean) == -1,
          "NaN point rejected");
}

static void test_random_fuzz(void)
{
    printf("[Frechet 5] randomized dispersion/stationarity fuzz\n");
    const double eps = 1e-12;
    uint64_t rng = UINT64_C(0xD15EA5E5ABCDEF01);
    int finite_ok = 1;
    int interior_ok = 1;
    int stationarity_ok = 1;
    int beats_euc_ok = 1;
    int cases = 0;

    for (size_t iter = 0u; iter < 40u; iter++) {
        uint32_t dim = (uint32_t)(2u + (iter % 5u));
        size_t n = 2u + (iter % 7u);
        double c = (iter % 3u == 0u) ? 0.25
                 : (iter % 3u == 1u) ? 1.0 : 2.0;
        double ratio = (iter % 2u == 0u) ? 0.85 : 0.6;
        double pts[64];
        for (size_t i = 0u; i < n; i++) {
            double raw[8];
            for (uint32_t j = 0u; j < dim; j++) {
                raw[j] = 2.0 * (rng_unit(&rng) - 0.5);
            }
            (void)wubu_absorb_exp0(raw, dim, c, ratio, eps,
                                   pts + i * dim);
        }
        double mean[8];
        if (wubu_absorb_frechet_mean(pts, n, dim, c, eps, 512u, mean) != 0) {
            finite_ok = 0;
            continue;
        }
        double d = dispersion(pts, n, dim, mean, c, eps);
        if (!isfinite(d)) finite_ok = 0;
        if (c * sqnorm(mean, dim) > ratio * ratio + 1e-9) interior_ok = 0;
        double gl = mean_log_norm(pts, n, dim, mean, c, eps);
        if (!(gl >= 0.0 && gl <= 1e-6)) stationarity_ok = 0;

        double euc[8];
        for (uint32_t j = 0u; j < dim; j++) {
            euc[j] = 0.0;
            for (size_t i = 0u; i < n; i++) euc[j] += pts[i * dim + j];
            euc[j] /= (double)n;
        }
        (void)wubu_absorb_clamp(euc, dim, c, 1.0 - eps, eps);
        double d_euc = dispersion(pts, n, dim, euc, c, eps);
        if (d > d_euc + 1e-9) beats_euc_ok = 0;
        cases++;
    }
    CHECK(cases == 40, "fuzz cases=%d", cases);
    CHECK(finite_ok, "fuzz means finite");
    CHECK(interior_ok, "fuzz means interior");
    CHECK(stationarity_ok, "fuzz means stationary");
    CHECK(beats_euc_ok, "fuzz means beat euclidean mean");
}

int main(void)
{
    test_dispersed_convergence();
    test_canonical_numeric_regression();
    test_monotone_iterates();
    test_degenerate_and_invalid();
    test_random_fuzz();

    printf("\n=== Plato Absorb Frechet Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
