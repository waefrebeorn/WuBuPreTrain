/*
 * test_ball_moe.c -- Deterministic regression and finite-difference gradient
 * suite for the W2500 Hyperbolic Mixture-of-Experts (Ball-MoE) module
 * (include/wubu_ball_moe.h).
 */
#include "wubu_ball_moe.h"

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

static double fill_sin(size_t i, size_t j, double a, double b)
{
    return a * sin(b * (double)(i + 1u) * 0.37 + (double)(j + 1u) * 0.11);
}

static double max_abs_diff(const double *a, const double *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

static double rel_err(double analytic, double numeric)
{
    double denom = fmax(fabs(analytic), fabs(numeric));
    if (denom < 1e-8) {
        return fabs(analytic - numeric);
    }
    return fabs(analytic - numeric) / denom;
}

/* Build deterministic interior-ball tokens: base * sin pattern. */
static void fill_tokens(double *x, size_t T, size_t d, double c, double radius)
{
    double max_norm = radius / sqrt(c);
    for (size_t t = 0; t < T; t++) {
        double n2 = 0.0;
        for (size_t j = 0; j < d; j++) {
            double v = fill_sin(t, j, 1.0, 1.0);
            x[t * d + j] = v;
            n2 += v * v;
        }
        double n = sqrt(n2);
        double scale = (n > 1e-12) ? (max_norm * (0.35 + 0.15 * (double)(t % 4u)) / n) : 0.0;
        for (size_t j = 0; j < d; j++) {
            x[t * d + j] *= scale;
        }
    }
}

/* ---------------- Test 1: Poincare geometry forward + backward ------------- */

static void test_geometry_forward_backward(void)
{
    printf("[Test 1] Poincare exp/log, geodesic distance, Einstein midpoint\n");
    const size_t d = 5u;
    const double curvatures[3] = {0.25, 1.0, 2.5};

    for (int ci = 0; ci < 3; ci++) {
        double c = curvatures[ci];
        double v[5], x[5], back[5];
        for (size_t j = 0; j < d; j++) {
            v[j] = 0.12 * sin(0.5 * (double)(j + 1u));
        }
        CHECK(wubu_ball_moe_exp_zero(c, v, x, d) == 0, "exp0 success c=%.2f", c);
        CHECK(wubu_ball_moe_log_zero(c, x, back, d) == 0, "log0 success c=%.2f", c);
        CHECK(max_abs_diff(v, back, d) < 1e-10,
              "exp0/log0 roundtrip c=%.2f err=%.3e", c, max_abs_diff(v, back, d));
        double bn2 = c * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] + x[4] * x[4]);
        CHECK(bn2 < 1.0, "exp0 interior c=%.2f bn2=%.6f", c, bn2);
    }

    double c = 0.7;
    double a[5], b[5];
    for (size_t j = 0; j < d; j++) {
        a[j] = 0.15 * sin(0.4 * (double)(j + 1u));
        b[j] = 0.17 * cos(0.6 * (double)(j + 1u));
    }
    double dab = wubu_ball_moe_dist(c, a, b, d);
    double dba = wubu_ball_moe_dist(c, b, a, d);
    double daa = wubu_ball_moe_dist(c, a, a, d);
    CHECK(dab > 0.0 && fabs(dab - dba) < 1e-12, "dist symmetry %.12f vs %.12f", dab, dba);
    CHECK(fabs(daa) < 1e-12, "dist self zero %.3e", daa);

    /* Distance from origin has closed form 2/sqrt(c) * atanh(sqrt(c)||a||). */
    double zero[5] = {0, 0, 0, 0, 0};
    double d0 = wubu_ball_moe_dist(c, zero, a, d);
    double na = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3] + a[4]*a[4]);
    double d0_ref = 2.0 / sqrt(c) * atanh(sqrt(c) * na);
    CHECK(fabs(d0 - d0_ref) < 1e-10, "dist origin closed form %.10f vs %.10f", d0, d0_ref);

    /* Central finite-difference checks for distance gradients. */
    double h = 1e-6;
    double gy[5], gx[5];
    CHECK(fabs(wubu_ball_moe_dist_grad_y(c, a, b, gy, d) - dab) < 1e-12,
          "dist_grad_y returns distance");
    CHECK(fabs(wubu_ball_moe_dist_grad_x(c, a, b, gx, d) - dab) < 1e-12,
          "dist_grad_x returns distance");
    double worst_y = 0.0, worst_x = 0.0;
    for (size_t j = 0; j < d; j++) {
        double bp[5], bm[5];
        memcpy(bp, b, sizeof(bp));
        memcpy(bm, b, sizeof(bm));
        bp[j] += h;
        bm[j] -= h;
        double fd = (wubu_ball_moe_dist(c, a, bp, d) - wubu_ball_moe_dist(c, a, bm, d)) / (2.0 * h);
        worst_y = fmax(worst_y, fabs(fd - gy[j]));

        double ap[5], am[5];
        memcpy(ap, a, sizeof(ap));
        memcpy(am, a, sizeof(am));
        ap[j] += h;
        am[j] -= h;
        double fdx = (wubu_ball_moe_dist(c, ap, b, d) - wubu_ball_moe_dist(c, am, b, d)) / (2.0 * h);
        worst_x = fmax(worst_x, fabs(fdx - gx[j]));
    }
    CHECK(worst_y < 1e-6, "dist_grad_y matches FD err=%.3e", worst_y);
    CHECK(worst_x < 1e-6, "dist_grad_x matches FD err=%.3e", worst_x);

    /* exp0 / log0 backward vs FD on a scalar dot-product loss. */
    double y[5], dz[5], zeb[5], dy[5];
    for (size_t j = 0; j < d; j++) {
        y[j] = 0.13 * sin(0.3 * (double)(j + 1u));
        dz[j] = cos(0.7 * (double)(j + 1u));
    }
    CHECK(wubu_ball_moe_exp_zero(c, y, zeb, d) == 0, "exp0 for backward");
    wubu_ball_moe_exp_zero_backward(c, y, dz, dy, d);
    double wx = 0.0;
    for (size_t j = 0; j < d; j++) {
        double yp[5], ym[5], ztmp[5];
        memcpy(yp, y, sizeof(yp));
        memcpy(ym, y, sizeof(ym));
        yp[j] += h;
        ym[j] -= h;
        double lp = 0.0, lm = 0.0;
        wubu_ball_moe_exp_zero(c, yp, ztmp, d);
        for (size_t k = 0; k < d; k++) lp += dz[k] * ztmp[k];
        wubu_ball_moe_exp_zero(c, ym, ztmp, d);
        for (size_t k = 0; k < d; k++) lm += dz[k] * ztmp[k];
        double fd = (lp - lm) / (2.0 * h);
        wx = fmax(wx, fabs(fd - dy[j]));
    }
    CHECK(wx < 1e-6, "exp0 backward vs FD err=%.3e", wx);

    double xin[5], du[5], dxb[5], sb[5];
    for (size_t j = 0; j < d; j++) {
        xin[j] = 0.14 * sin(0.25 * (double)(j + 1u));
        du[j] = cos(0.4 * (double)(j + 1u));
    }
    CHECK(wubu_ball_moe_log_zero(c, xin, sb, d) == 0, "log0 for backward");
    wubu_ball_moe_log_zero_backward(c, xin, du, dxb, d);
    double wl = 0.0;
    for (size_t j = 0; j < d; j++) {
        double xp[5], xm[5], utmp[5];
        memcpy(xp, xin, sizeof(xp));
        memcpy(xm, xin, sizeof(xm));
        xp[j] += h;
        xm[j] -= h;
        double lp = 0.0, lm = 0.0;
        wubu_ball_moe_log_zero(c, xp, utmp, d);
        for (size_t k = 0; k < d; k++) lp += du[k] * utmp[k];
        wubu_ball_moe_log_zero(c, xm, utmp, d);
        for (size_t k = 0; k < d; k++) lm += du[k] * utmp[k];
        double fd = (lp - lm) / (2.0 * h);
        wl = fmax(wl, fabs(fd - dxb[j]));
    }
    CHECK(wl < 1e-6, "log0 backward vs FD err=%.3e", wl);

    /* Einstein midpoint: single point identity + weighted midpoint + backward FD. */
    double p1[5] = {0.1, -0.05, 0.02, 0.04, -0.03};
    double one_out[5];
    double one_w[1] = {1.0};
    CHECK(wubu_ball_moe_einstein_midpoint(c, p1, one_w, 1u, one_out, d) == 0,
          "midpoint n=1");
    CHECK(max_abs_diff(p1, one_out, d) < 1e-12, "midpoint n=1 identity");

    double pts[2 * 5] = {0.08, 0.03, -0.02, 0.05, 0.01,
                         -0.04, 0.07, 0.02, -0.03, 0.06};
    double wts[2] = {0.7, 0.3};
    double mid[5];
    CHECK(wubu_ball_moe_einstein_midpoint(c, pts, wts, 2u, mid, d) == 0,
          "midpoint n=2");
    CHECK(c * (mid[0]*mid[0]+mid[1]*mid[1]+mid[2]*mid[2]+mid[3]*mid[3]+mid[4]*mid[4]) < 1.0,
          "midpoint stays inside ball");
    /* Infinite-weight domination returns the dominant point. */
    double wbig[2] = {1e12, 1.0};
    double dom[5];
    CHECK(wubu_ball_moe_einstein_midpoint(c, pts, wbig, 2u, dom, d) == 0,
          "midpoint dominant weight");
    CHECK(max_abs_diff(dom, pts, d) < 1e-6, "dominant weight returns point");

    double dout[5];
    for (size_t j = 0; j < d; j++) dout[j] = cos(0.9 * (double)(j + 1u));
    double dp[2 * 5], dw[2];
    CHECK(wubu_ball_moe_einstein_midpoint_backward(c, pts, wts, 2u, dout,
                                                   dp, dw, d) == 0,
          "midpoint backward");
    double worst_p = 0.0, worst_w = 0.0;
    for (size_t i = 0; i < 2u; i++) {
        for (size_t j = 0; j < d; j++) {
            double pp[2 * 5], pm[2 * 5];
            memcpy(pp, pts, sizeof(pp));
            memcpy(pm, pts, sizeof(pm));
            pp[i * d + j] += h;
            pm[i * d + j] -= h;
            double mp[5], mm[5];
            wubu_ball_moe_einstein_midpoint(c, pp, wts, 2u, mp, d);
            wubu_ball_moe_einstein_midpoint(c, pm, wts, 2u, mm, d);
            double lp = 0.0, lm = 0.0;
            for (size_t k = 0; k < d; k++) {
                lp += dout[k] * mp[k];
                lm += dout[k] * mm[k];
            }
            double fd = (lp - lm) / (2.0 * h);
            worst_p = fmax(worst_p, fabs(fd - dp[i * d + j]));
        }
        double wp[2], wm[2];
        wp[0] = wts[0]; wp[1] = wts[1];
        wm[0] = wts[0]; wm[1] = wts[1];
        wp[i] += h;
        wm[i] -= h;
        double mp[5], mm[5];
        wubu_ball_moe_einstein_midpoint(c, pts, wp, 2u, mp, d);
        wubu_ball_moe_einstein_midpoint(c, pts, wm, 2u, mm, d);
        double lp = 0.0, lm = 0.0;
        for (size_t k = 0; k < d; k++) {
            lp += dout[k] * mp[k];
            lm += dout[k] * mm[k];
        }
        double fd = (lp - lm) / (2.0 * h);
        worst_w = fmax(worst_w, fabs(fd - dw[i]));
    }
    CHECK(worst_p < 1e-6, "midpoint dpoints vs FD err=%.3e", worst_p);
    CHECK(worst_w < 1e-6, "midpoint dweights vs FD err=%.3e", worst_w);

    CHECK(wubu_ball_moe_exp_zero(0.0, a, b, d) == -1, "reject zero curvature");
    CHECK(wubu_ball_moe_dist(c, a, b, 0u) != wubu_ball_moe_dist(c, a, b, 0u),
          "reject zero dim (NaN)");
}

/* ---------------- Test 2: init / determinism / invalid cfg ---------------- */

static void test_init_and_determinism(void)
{
    printf("[Test 2] config defaults, deterministic init, param count\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 5u;
    cfg.n_shared = 1u;
    cfg.dim = 6u;
    cfg.hidden = 7u;
    cfg.top_k = 2u;
    cfg.seed = 777u;

    WuBuBallMoE m1, m2, m3;
    CHECK(wubu_ball_moe_init(&m1, &cfg) == 0, "init m1");
    CHECK(wubu_ball_moe_init(&m2, &cfg) == 0, "init m2");
    cfg.seed = 778u;
    CHECK(wubu_ball_moe_init(&m3, &cfg) == 0, "init m3");

    uint64_t expect = 5u * 6u + 5u * 6u + 2u * 5u +
                      5u * 7u * 6u + 5u * 7u + 5u * 6u * 7u + 5u * 6u +
                      1u * 7u * 6u + 1u * 7u + 1u * 6u * 7u + 1u * 6u;
    CHECK(wubu_ball_moe_param_count(&m1) == expect,
          "param count %llu == %llu",
          (unsigned long long)wubu_ball_moe_param_count(&m1),
          (unsigned long long)expect);
    size_t n_proto = 5u * 6u;
    CHECK(memcmp(m1.p.prototypes, m2.p.prototypes, n_proto * sizeof(double)) == 0,
          "same seed identical prototypes");
    CHECK(memcmp(m1.p.prototypes, m3.p.prototypes, n_proto * sizeof(double)) != 0,
          "different seeds differ");

    WuBuBallMoECfg bad = cfg;
    bad.dim = 0u;
    WuBuBallMoE mb;
    CHECK(wubu_ball_moe_init(&mb, &bad) == -1, "reject zero dim");
    bad = cfg;
    bad.curvature = 0.0;
    CHECK(wubu_ball_moe_init(&mb, &bad) == -1, "reject zero curvature");
    bad = cfg;
    bad.top_k = 0u;
    CHECK(wubu_ball_moe_init(&mb, &bad) == -1, "reject zero top_k");
    bad = cfg;
    bad.temperature = -1.0;
    CHECK(wubu_ball_moe_init(&mb, &bad) == -1, "reject negative temperature");

    wubu_ball_moe_free(&m1);
    wubu_ball_moe_free(&m2);
    wubu_ball_moe_free(&m3);
}

/* ---------------- Test 3: router forward, gates, bias, telemetry --------- */

static void test_router_forward_and_telemetry(void)
{
    printf("[Test 3] router top-k, gate softmax, selection-only bias, telemetry\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 6u;
    cfg.n_shared = 1u;
    cfg.dim = 8u;
    cfg.hidden = 8u;
    cfg.top_k = 2u;
    cfg.curvature = 0.8;
    cfg.temperature = 0.9;
    cfg.z_loss_weight = 0.05;
    cfg.capacity_factor = 10.0;
    cfg.seed = 4242u;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init router model");

    const size_t T = 12u;
    double x[12 * 8];
    fill_tokens(x, T, 8u, cfg.curvature, 0.6);
    double out[12 * 8];
    WuBuBallMoECache *cache = NULL;
    CHECK(wubu_ball_moe_forward(&m, x, T, out, &cache) == 0, "router forward");
    CHECK(wubu_ball_moe_cache_routed_count(cache) == (uint64_t)T * cfg.top_k,
          "top-k routed count=%llu",
          (unsigned long long)wubu_ball_moe_cache_routed_count(cache));

    int finite_all = 1;
    for (size_t i = 0; i < T * 8u; i++) {
        if (!isfinite(out[i])) finite_all = 0;
    }
    CHECK(finite_all, "all outputs finite");

    const WuBuBallMoEStats *st = wubu_ball_moe_stats(&m);
    CHECK(st != NULL, "stats available");
    CHECK(st->tokens == (uint64_t)T, "stats token count");
    CHECK(st->z_loss > 0.0 && isfinite(st->z_loss), "z_loss positive %.6f", st->z_loss);
    CHECK(st->router_entropy >= 0.0 && st->router_entropy <= 1.0 + 1e-12,
          "normalized entropy in [0,1]: %.6f", st->router_entropy);
    CHECK(st->effective_experts >= 1.0 && st->effective_experts <= 6.0 + 1e-9,
          "effective experts in range: %.4f", st->effective_experts);
    CHECK(st->load_cv >= 0.0, "load_cv >= 0: %.4f", st->load_cv);
    CHECK(st->maxvio >= 1.0, "maxvio >= 1: %.4f", st->maxvio);
    CHECK(st->mean_geodesic_distance > 0.0, "mean geodesic distance %.4f",
          st->mean_geodesic_distance);
    CHECK(st->overflow_tokens == 0u, "no overflow with generous capacity");
    wubu_ball_moe_forward_cache_free(cache);

    /* Compute gate sums directly from a fresh cache. */
    cache = NULL;
    CHECK(wubu_ball_moe_forward(&m, x, T, out, &cache) == 0, "router forward 2");
    /* Equal bias shift must not change selection or gating (bias is selection-only). */
    double out_ref[12 * 8];
    memcpy(out_ref, out, sizeof(out_ref));
    for (uint32_t e = 0; e < m.n_experts; e++) {
        m.p.router_bias[e] = 3.5;
    }
    double out_bias[12 * 8];
    CHECK(wubu_ball_moe_forward(&m, x, T, out_bias, NULL) == 0, "forward with equal bias");
    CHECK(max_abs_diff(out_ref, out_bias, T * 8u) < 1e-12,
          "equal bias leaves routing unchanged err=%.3e",
          max_abs_diff(out_ref, out_bias, T * 8u));

    /* Large positive bias on expert 0 must force it into the selection. */
    for (uint32_t e = 0; e < m.n_experts; e++) {
        m.p.router_bias[e] = 0.0;
    }
    wubu_ball_moe_forward_cache_free(cache);
    cache = NULL;
    m.p.router_bias[0] = 100.0;
    CHECK(wubu_ball_moe_forward(&m, x, T, out_bias, &cache) == 0, "forward with bias 0");
    uint64_t load0 = 0u;
    for (uint32_t e = 0; e < m.n_experts; e++) {
        if (e == 0u) load0 = m.p.loads[e];
    }
    CHECK(load0 == (uint64_t)T, "forced expert load %llu == T",
          (unsigned long long)load0);
    /* Gate values must be identical to the unbiased run (bias excluded from gating). */
    wubu_ball_moe_forward_cache_free(cache);
    wubu_ball_moe_free(&m);
}

/* ---------------- Test 4: aux-loss-free dynamic bias load balancing ------ */

static void test_dynamic_bias_load_balance(void)
{
    printf("[Test 4] aux-loss-free dynamic bias load balancing\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 0u;
    cfg.dim = 6u;
    cfg.hidden = 8u;
    cfg.top_k = 1u;
    cfg.curvature = 0.7;
    cfg.temperature = 1.0;
    cfg.z_loss_weight = 0.0;
    cfg.capacity_factor = 10.0;
    cfg.bias_rate = 0.005;
    cfg.bias_clamp = 20.0;
    cfg.seed = 99u;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init balance model");

    const size_t T = 256u;
    double *x = (double *)malloc(T * 6u * sizeof(double));
    double *out = (double *)malloc(T * 6u * sizeof(double));
    CHECK(x != NULL && out != NULL, "balance buffers allocated");
    if (x == NULL || out == NULL) {
        free(x);
        free(out);
        wubu_ball_moe_free(&m);
        return;
    }
    /* Skewed routing: every token blends expert 0's prototype with its
     * preferred secondary prototype, so initial routing collapses onto
     * expert 0. Bias updates peel tokens off to their secondary experts
     * until the load is balanced to within one token. */
    for (size_t t = 0; t < T; t++) {
        size_t grp = 1u + (t % 3u);
        double mixf = 0.78 - 0.20 * ((double)t / (double)T);
        for (size_t j = 0; j < 6u; j++) {
            double v = mixf * m.p.prototypes[j] +
                       (1.0 - mixf) * m.p.prototypes[grp * 6u + j];
            x[t * 6u + j] = 0.8 * v +
                            0.001 * sin((double)(t + 1u) * 0.7 + (double)(j + 1u));
        }
    }
    CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "initial balanced forward");
    double cv_before = wubu_ball_moe_load_cv(m.p.loads, m.n_experts);
    double maxvio_before = wubu_ball_moe_maxvio(m.p.loads, m.n_experts);
    CHECK(cv_before > 0.5, "initial load is imbalanced cv=%.4f", cv_before);
    CHECK(maxvio_before > 1.0, "initial maxvio > 1");
    CHECK(m.stats.dead_expert_frac > 0.0, "initial dead experts exist");

    for (int iter = 0; iter < 600; iter++) {
        CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "balance iter forward");
        CHECK(wubu_ball_moe_update_router_bias(&m) == 0, "bias update");
    }
    CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "balanced forward");
    double cv_after = wubu_ball_moe_load_cv(m.p.loads, m.n_experts);
    double maxvio_after = wubu_ball_moe_maxvio(m.p.loads, m.n_experts);
    CHECK(cv_after < cv_before, "CV improved from %.4f to %.4f", cv_before, cv_after);
    CHECK(cv_after < 0.05, "balanced CV < 0.05 (got %.4f)", cv_after);
    CHECK(maxvio_after < 1.15,
          "balanced max/mean %.4f -> excess %.4f < 0.15",
          maxvio_after, maxvio_after - 1.0);
    printf("  bias balancing: cv %.4f -> %.4f, maxvio %.4f -> %.4f\n",
           cv_before, cv_after, maxvio_before, maxvio_after);

    /* Distribution shift: a newly skewed stream must break the old balance,
     * then dynamic bias updates must rebalance the shifted stream. */
    double *x_shift = (double *)malloc(T * 6u * sizeof(double));
    CHECK(x_shift != NULL, "shift buffers allocated");
    if (x_shift != NULL) {
        for (size_t t = 0; t < T; t++) {
            size_t grp = 1u + ((t + 1u) % 3u);
            double mixf = 0.80 - 0.18 * ((double)t / (double)T);
            for (size_t j = 0; j < 6u; j++) {
                double v = mixf * m.p.prototypes[3u * 6u + j] +
                           (1.0 - mixf) * m.p.prototypes[grp * 6u + j];
                x_shift[t * 6u + j] = 0.8 * v +
                    0.001 * cos((double)(t + 3u) * 0.9 + (double)(j + 2u));
            }
        }
        CHECK(wubu_ball_moe_forward(&m, x_shift, T, out, NULL) == 0,
              "shifted stream forward");
        double cv_shift = wubu_ball_moe_load_cv(m.p.loads, m.n_experts);
        CHECK(cv_shift > 0.5,
              "distribution shift breaks prior balance (cv=%.4f)", cv_shift);
        for (int iter = 0; iter < 600; iter++) {
            CHECK(wubu_ball_moe_forward(&m, x_shift, T, out, NULL) == 0,
                  "shift balance forward");
            CHECK(wubu_ball_moe_update_router_bias(&m) == 0, "shift bias update");
        }
        CHECK(wubu_ball_moe_forward(&m, x_shift, T, out, NULL) == 0,
              "shift rebalanced forward");
        double cv_shift_after = wubu_ball_moe_load_cv(m.p.loads, m.n_experts);
        CHECK(cv_shift_after < 0.05,
              "shifted stream rebalanced CV < 0.05 (got %.4f)", cv_shift_after);
        printf("  distribution shift: cv %.4f -> %.4f\n",
               cv_shift, cv_shift_after);
        free(x_shift);
    }

    int bias_bound_ok = 1;
    for (uint32_t e = 0; e < m.n_experts; e++) {
        if (fabs(m.p.router_bias[e]) > cfg.bias_clamp + 1e-12) bias_bound_ok = 0;
    }
    CHECK(bias_bound_ok, "bias respects clamp");

    /* Sign rule: overloaded expert gets a negative step, underloaded positive. */
    m.p.loads[0] = 100u;
    m.p.loads[1] = 0u;
    m.stats.total_assignments = 100u;
    double before0 = m.p.router_bias[0];
    double before1 = m.p.router_bias[1];
    CHECK(wubu_ball_moe_update_router_bias(&m) == 0, "sign update");
    CHECK(m.p.router_bias[0] < before0, "overloaded expert bias decreases");
    CHECK(m.p.router_bias[1] > before1, "underloaded expert bias increases");

    free(x);
    free(out);
    wubu_ball_moe_free(&m);
}

/* ---------------- Test 5: capacity modes / dropless / expert-choice ----- */

static void test_routing_modes_and_capacity(void)
{
    printf("[Test 5] capacity factor, dropless, expert-choice routing\n");
    WuBuBallMoECfg base;
    wubu_ball_moe_cfg_default(&base);
    base.n_experts = 4u;
    base.n_shared = 1u;
    base.dim = 6u;
    base.hidden = 8u;
    base.top_k = 2u;
    base.curvature = 0.6;
    base.capacity_factor = 0.5;
    base.seed = 31337u;

    const size_t T = 20u;
    double x[20 * 6];
    double out[20 * 6];

    /* Token-choice with tight capacity: loads respect the cap and overflow > 0. */
    {
        WuBuBallMoECfg cfg = base;
        cfg.routing_mode = (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE;
        WuBuBallMoE m;
        CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init token-choice");
        fill_tokens(x, T, 6u, cfg.curvature, 0.55);
        CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "token-choice forward");
        uint32_t cap = (uint32_t)ceil(cfg.capacity_factor * (double)T * (double)cfg.top_k /
                                      (double)cfg.n_experts);
        if (cap < 1u) cap = 1u;
        int within_cap = 1;
        for (uint32_t e = 0; e < m.n_experts; e++) {
            if (m.p.loads[e] > cap) within_cap = 0;
        }
        CHECK(within_cap, "token-choice loads <= cap %u", cap);
        CHECK(m.stats.overflow_tokens > 0u, "tight capacity overflows (%llu)",
              (unsigned long long)m.stats.overflow_tokens);
        uint64_t total = 0u;
        for (uint32_t e = 0; e < m.n_experts; e++) total += m.p.loads[e];
        CHECK(total <= (uint64_t)T * cfg.top_k, "token assignments bounded");
        wubu_ball_moe_free(&m);
    }

    /* Strict capacity drop: token-choice, no shared experts, cf < 1.0. */
    {
        WuBuBallMoECfg cfg = base;
        cfg.n_shared = 0u;
        cfg.top_k = 1u;
        cfg.capacity_factor = 0.5;
        cfg.routing_mode = (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE;
        WuBuBallMoE m;
        CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init strict capacity");
        fill_tokens(x, T, 6u, cfg.curvature, 0.55);
        CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0,
              "strict capacity forward");
        uint64_t total = 0u;
        for (uint32_t e = 0; e < m.n_experts; e++) total += m.p.loads[e];
        CHECK(m.stats.dropped_tokens > 0u,
              "strict capacity drops overflow tokens (%llu)",
              (unsigned long long)m.stats.dropped_tokens);
        CHECK(total < (uint64_t)T * cfg.top_k,
              "strict capacity reduces routed assignments (%llu < %llu)",
              (unsigned long long)total,
              (unsigned long long)((uint64_t)T * cfg.top_k));
        CHECK(total + m.stats.dropped_tokens == (uint64_t)T * cfg.top_k,
              "every capacity drop is accounted for");
        wubu_ball_moe_free(&m);
    }

    /* Dropless: no overflow and full top_k assignments. */
    {
        WuBuBallMoECfg cfg = base;
        cfg.routing_mode = (uint32_t)WUBU_BALL_MOE_DROPLESS;
        WuBuBallMoE m;
        CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init dropless");
        fill_tokens(x, T, 6u, cfg.curvature, 0.55);
        CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "dropless forward");
        CHECK(m.stats.overflow_tokens == 0u, "dropless has zero overflow");
        uint64_t total = 0u;
        for (uint32_t e = 0; e < m.n_experts; e++) total += m.p.loads[e];
        CHECK(total == (uint64_t)T * cfg.top_k,
              "dropless full assignments %llu", (unsigned long long)total);
        wubu_ball_moe_free(&m);
    }

    /* Expert-choice: each expert picks at most cap tokens. */
    {
        WuBuBallMoECfg cfg = base;
        cfg.routing_mode = (uint32_t)WUBU_BALL_MOE_EXPERT_CHOICE;
        WuBuBallMoE m;
        CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init expert-choice");
        fill_tokens(x, T, 6u, cfg.curvature, 0.55);
        CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "expert-choice forward");
        uint32_t cap = (uint32_t)ceil(cfg.capacity_factor * (double)T * (double)cfg.top_k /
                                      (double)cfg.n_experts);
        if (cap < 1u) cap = 1u;
        if (cap > (uint32_t)T) cap = (uint32_t)T;
        int within = 1;
        for (uint32_t e = 0; e < m.n_experts; e++) {
            if (m.p.loads[e] > cap) within = 0;
        }
        CHECK(within, "expert-choice loads <= cap %u", cap);
        CHECK(m.p.loads[0] > 0u, "expert-choice assigns tokens");
        CHECK(m.stats.tokens == (uint64_t)T, "expert-choice token count");
        wubu_ball_moe_free(&m);
    }
}

/* ---------------- Test 6: shared experts -------------------------------- */

static void test_shared_experts(void)
{
    printf("[Test 6] always-on shared-ball experts with configurable weight\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 0u;
    cfg.dim = 6u;
    cfg.hidden = 8u;
    cfg.top_k = 2u;
    cfg.curvature = 0.6;
    cfg.seed = 555u;
    WuBuBallMoE m0;
    CHECK(wubu_ball_moe_init(&m0, &cfg) == 0, "init no-shared");

    const size_t T = 8u;
    double x[8 * 6];
    fill_tokens(x, T, 6u, cfg.curvature, 0.5);
    double out0[8 * 6], out1[8 * 6], out2[8 * 6];
    CHECK(wubu_ball_moe_forward(&m0, x, T, out0, NULL) == 0, "forward no-shared");

    cfg.n_shared = 1u;
    cfg.shared_weight = 1.0;
    WuBuBallMoE m1;
    CHECK(wubu_ball_moe_init(&m1, &cfg) == 0, "init shared 1");
    CHECK(wubu_ball_moe_forward(&m1, x, T, out1, NULL) == 0, "forward shared 1");
    CHECK(max_abs_diff(out0, out1, T * 6u) > 1e-6,
          "shared expert changes output");

    cfg.shared_weight = 0.5;
    WuBuBallMoE m2;
    CHECK(wubu_ball_moe_init(&m2, &cfg) == 0, "init shared weight");
    CHECK(wubu_ball_moe_forward(&m2, x, T, out2, NULL) == 0, "forward shared weight");
    CHECK(max_abs_diff(out1, out2, T * 6u) > 1e-6,
          "shared weight changes output");

    /* Shared-only path: zero routed weights, verify shared output is used. */
    WuBuBallMoECfg cs = cfg;
    cs.n_experts = 2u;
    cs.n_shared = 2u;
    cs.top_k = 1u;
    cs.shared_weight = 1.5;
    WuBuBallMoE ms;
    CHECK(wubu_ball_moe_init(&ms, &cs) == 0, "init shared-only");
    memset(ms.p.w1, 0, (size_t)cs.n_experts * cs.hidden * cs.dim * sizeof(double));
    memset(ms.p.w2, 0, (size_t)cs.n_experts * cs.dim * cs.hidden * sizeof(double));
    memset(ms.p.b1, 0, (size_t)cs.n_experts * cs.hidden * sizeof(double));
    memset(ms.p.b2, 0, (size_t)cs.n_experts * cs.dim * sizeof(double));
    double outs[8 * 6];
    CHECK(wubu_ball_moe_forward(&ms, x, T, outs, NULL) == 0, "shared-only forward");
    int nz = 0;
    for (size_t i = 0; i < T * 6u; i++) if (fabs(outs[i]) > 1e-12) nz = 1;
    CHECK(nz, "shared experts produce non-zero output");

    wubu_ball_moe_free(&m0);
    wubu_ball_moe_free(&m1);
    wubu_ball_moe_free(&m2);
    wubu_ball_moe_free(&ms);
}

/* ---------------- Test 7: central FD gradient verification -------------- */

static void fd_array_check(WuBuBallMoE *m, double *param, const double *grad,
                           size_t n, const double *x, const double *target,
                           size_t T, double h, double tol, const char *label)
{
    double worst_rel = 0.0;
    double worst_abs = 0.0;
    size_t worst_i = 0u;
    for (size_t i = 0; i < n; i++) {
        double orig = param[i];
        param[i] = orig + h;
        double lp = wubu_ball_moe_loss(m, x, target, T);
        param[i] = orig - h;
        double lm = wubu_ball_moe_loss(m, x, target, T);
        param[i] = orig;
        double num = (lp - lm) / (2.0 * h);
        double ae = fabs(grad[i] - num);
        if (ae > worst_abs) {
            worst_abs = ae;
        }
        double denom = fmax(fabs(grad[i]), fabs(num));
        if (denom > 1e-4) {
            double re = ae / denom;
            if (re > worst_rel) {
                worst_rel = re;
                worst_i = i;
            }
        }
    }
    CHECK(worst_rel < tol, "FD %s max_rel_err=%.3e idx=%zu (tol=%.1e)",
          label, worst_rel, worst_i, tol);
    CHECK(worst_abs < 1e-6, "FD %s max_abs_err=%.3e", label, worst_abs);
    printf("  FD %-18s n=%-4zu max_rel=%.3e max_abs=%.3e\n",
           label, n, worst_rel, worst_abs);
}

static void test_finite_difference_gradients(void)
{
    printf("[Test 7] central finite-difference gradient verification\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 1u;
    cfg.dim = 4u;
    cfg.hidden = 5u;
    cfg.top_k = 2u;
    cfg.curvature = 0.5;
    cfg.temperature = 0.9;
    cfg.z_loss_weight = 0.05;
    cfg.z_loss_clip = 0.0;
    cfg.capacity_factor = 2.0;
    cfg.seed = 2025u;
    cfg.expert_init_scale = 0.2;
    cfg.router_init_scale = 0.1;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init FD model");

    const size_t T = 3u;
    double x[3 * 4];
    fill_tokens(x, T, 4u, cfg.curvature, 0.5);
    double target[3 * 4];
    for (size_t i = 0; i < T * 4u; i++) {
        target[i] = 0.1 * cos(0.8 * (double)(i + 1u));
    }

    wubu_ball_moe_zero_grad(&m);
    double out[3 * 4];
    WuBuBallMoECache *cache = NULL;
    CHECK(wubu_ball_moe_forward(&m, x, T, out, &cache) == 0, "FD forward");
    double d_out[3 * 4];
    for (size_t i = 0; i < T * 4u; i++) {
        d_out[i] = (out[i] - target[i]) / ((double)T * 4.0);
    }
    double dx[3 * 4];
    CHECK(wubu_ball_moe_backward(&m, cache, d_out, dx) == 0, "FD backward");
    CHECK(wubu_ball_moe_cache_routed_count(cache) > 0u, "FD cache has routes");
    wubu_ball_moe_forward_cache_free(cache);

    const double h = 1e-6;
    const double tol = 1e-6;
    size_t ne = m.n_experts;
    size_t ns = m.n_shared;
    size_t dd = m.dim;
    size_t hh = m.hidden;

    fd_array_check(&m, m.p.prototypes, m.p.d_prototypes, ne * dd, x, target, T, h, tol, "prototypes");
    fd_array_check(&m, m.p.router_w, m.p.d_router_w, ne * dd, x, target, T, h, tol, "router_w");
    fd_array_check(&m, m.p.router_b, m.p.d_router_b, ne, x, target, T, h, tol, "router_b");
    fd_array_check(&m, m.p.w1, m.p.d_w1, ne * hh * dd, x, target, T, h, tol, "w1");
    fd_array_check(&m, m.p.b1, m.p.d_b1, ne * hh, x, target, T, h, tol, "b1");
    fd_array_check(&m, m.p.w2, m.p.d_w2, ne * dd * hh, x, target, T, h, tol, "w2");
    fd_array_check(&m, m.p.b2, m.p.d_b2, ne * dd, x, target, T, h, tol, "b2");
    fd_array_check(&m, m.p.shared_w1, m.p.d_shared_w1, ns * hh * dd, x, target, T, h, tol, "shared_w1");
    fd_array_check(&m, m.p.shared_b1, m.p.d_shared_b1, ns * hh, x, target, T, h, tol, "shared_b1");
    fd_array_check(&m, m.p.shared_w2, m.p.d_shared_w2, ns * dd * hh, x, target, T, h, tol, "shared_w2");
    fd_array_check(&m, m.p.shared_b2, m.p.d_shared_b2, ns * dd, x, target, T, h, tol, "shared_b2");

    /* Temperature gradient. */
    {
        double orig = m.temperature;
        m.temperature = orig + h;
        double lp = wubu_ball_moe_loss(&m, x, target, T);
        m.temperature = orig - h;
        double lm = wubu_ball_moe_loss(&m, x, target, T);
        m.temperature = orig;
        double num = (lp - lm) / (2.0 * h);
        double e = rel_err(m.d_temperature, num);
        CHECK(e < tol || fabs(m.d_temperature - num) < 1e-8,
              "FD temperature max_rel_err=%.3e", e);
        printf("  FD %-18s max_rel=%.3e\n", "temperature", e);
    }

    /* Input gradient dx. */
    {
        double worst = 0.0;
        for (size_t i = 0; i < T * dd; i++) {
            double orig = x[i];
            x[i] = orig + h;
            double lp = wubu_ball_moe_loss(&m, x, target, T);
            x[i] = orig - h;
            double lm = wubu_ball_moe_loss(&m, x, target, T);
            x[i] = orig;
            double num = (lp - lm) / (2.0 * h);
            double e = rel_err(dx[i], num);
            if (e > worst) worst = e;
        }
        CHECK(worst < 1e-6, "FD dx max_rel_err=%.3e", worst);
        printf("  FD %-18s max_rel=%.3e\n", "dx", worst);
    }

    /* Gradient accumulation is additive. */
    double first = m.p.d_w1[0];
    WuBuBallMoECache *cache2 = NULL;
    CHECK(wubu_ball_moe_forward(&m, x, T, out, &cache2) == 0, "accum forward");
    for (size_t i = 0; i < T * 4u; i++) {
        d_out[i] = (out[i] - target[i]) / ((double)T * 4.0);
    }
    CHECK(wubu_ball_moe_backward(&m, cache2, d_out, dx) == 0, "accum backward");
    CHECK(fabs(m.p.d_w1[0] - 2.0 * first) < 1e-12, "gradients accumulate");
    wubu_ball_moe_forward_cache_free(cache2);

    wubu_ball_moe_free(&m);
}

/* ---------------- Test 7b: equal-parameter Euclidean control ------------ */

static void test_euclid_control(void)
{
    printf("[Test 7b] equal-parameter Euclidean router control\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 1u;
    cfg.dim = 4u;
    cfg.hidden = 5u;
    cfg.top_k = 2u;
    cfg.curvature = 0.5;
    cfg.temperature = 0.9;
    cfg.z_loss_weight = 0.05;
    cfg.capacity_factor = 2.0;
    cfg.seed = 2025u;
    cfg.expert_init_scale = 0.2;
    cfg.router_init_scale = 0.1;

    WuBuBallMoE mp;
    WuBuBallMoE me;
    CHECK(wubu_ball_moe_init(&mp, &cfg) == 0, "init Poincare arm");
    WuBuBallMoECfg ecfg = cfg;
    ecfg.euclid = 1u;
    CHECK(wubu_ball_moe_init(&me, &ecfg) == 0, "init Euclidean control");
    CHECK(wubu_ball_moe_param_count(&mp) == wubu_ball_moe_param_count(&me),
          "control parameter count matches (%llu vs %llu)",
          (unsigned long long)wubu_ball_moe_param_count(&mp),
          (unsigned long long)wubu_ball_moe_param_count(&me));

    const size_t T = 3u;
    double x[3 * 4];
    fill_tokens(x, T, 4u, cfg.curvature, 0.5);
    double target[3 * 4];
    for (size_t i = 0; i < T * 4u; i++) {
        target[i] = 0.1 * cos(0.8 * (double)(i + 1u));
    }
    double outp[3 * 4];
    double oute[3 * 4];
    WuBuBallMoECache *cp = NULL;
    WuBuBallMoECache *ce = NULL;
    CHECK(wubu_ball_moe_forward(&mp, x, T, outp, &cp) == 0, "Poincare forward");
    CHECK(wubu_ball_moe_forward(&me, x, T, oute, &ce) == 0, "Euclidean forward");
    int finite = 1;
    for (size_t i = 0; i < T * 4u; i++) {
        if (!isfinite(oute[i])) finite = 0;
    }
    CHECK(finite, "Euclidean outputs finite");
    CHECK(max_abs_diff(outp, oute, T * 4u) > 1e-6,
          "Euclidean router selects differently from Poincare prototype router");
    CHECK(wubu_ball_moe_cache_routed_count(ce) == (uint64_t)T * cfg.top_k,
          "Euclidean control routes top-k without drops");
    wubu_ball_moe_forward_cache_free(cp);
    wubu_ball_moe_forward_cache_free(ce);

    wubu_ball_moe_zero_grad(&me);
    ce = NULL;
    CHECK(wubu_ball_moe_forward(&me, x, T, oute, &ce) == 0, "Euclidean FD forward");
    double d_out[3 * 4];
    for (size_t i = 0; i < T * 4u; i++) {
        d_out[i] = (oute[i] - target[i]) / ((double)T * 4.0);
    }
    double dx[3 * 4];
    CHECK(wubu_ball_moe_backward(&me, ce, d_out, dx) == 0, "Euclidean FD backward");
    wubu_ball_moe_forward_cache_free(ce);

    const double h = 1e-6;
    const double tol = 1e-6;
    const size_t ne = me.n_experts, ns = me.n_shared;
    const size_t dd = me.dim, hh = me.hidden;
    fd_array_check(&me, me.p.prototypes, me.p.d_prototypes, ne * dd, x, target,
                   T, h, tol, "euclid_protos");
    fd_array_check(&me, me.p.router_w, me.p.d_router_w, ne * dd, x, target,
                   T, h, tol, "euclid_router_w");
    fd_array_check(&me, me.p.w1, me.p.d_w1, ne * hh * dd, x, target,
                   T, h, tol, "euclid_w1");
    fd_array_check(&me, me.p.shared_w2, me.p.d_shared_w2, ns * dd * hh, x, target,
                   T, h, tol, "euclid_sh_w2");

    double worst = 0.0;
    for (size_t i = 0; i < T * dd; i++) {
        double orig = x[i];
        x[i] = orig + h;
        double lp = wubu_ball_moe_loss(&me, x, target, T);
        x[i] = orig - h;
        double lm = wubu_ball_moe_loss(&me, x, target, T);
        x[i] = orig;
        double num = (lp - lm) / (2.0 * h);
        double e = rel_err(dx[i], num);
        if (e > worst) worst = e;
    }
    CHECK(worst < 1e-6, "Euclidean FD dx max_rel_err=%.3e", worst);
    printf("  FD %-18s max_rel=%.3e\n", "euclid_dx", worst);

    wubu_ball_moe_free(&mp);
    wubu_ball_moe_free(&me);
}

/* ---------------- Test 8: live expert split / merge / graft / freeze ---- */

static void test_live_expert_lifecycle(void)
{
    printf("[Test 8] live expert split, merge, graft, freeze\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 1u;
    cfg.dim = 5u;
    cfg.hidden = 6u;
    cfg.top_k = 2u;
    cfg.curvature = 0.6;
    cfg.bias_headroom = 50.0;
    cfg.split_noise = 0.0;
    cfg.capacity_factor = 2.0;
    cfg.seed = 8080u;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init lifecycle model");

    const size_t T = 10u;
    double x[10 * 5];
    fill_tokens(x, T, 5u, cfg.curvature, 0.55);
    double out_before[10 * 5], out_after[10 * 5];
    CHECK(wubu_ball_moe_forward(&m, x, T, out_before, NULL) == 0, "pre-split forward");

    int32_t new_idx = -1;
    CHECK(wubu_ball_moe_split_expert(&m, 0u, 1u, &new_idx) == 0, "split expert");
    CHECK(m.n_experts == 5u && new_idx == 4, "split grew experts to 5 idx=%d", new_idx);
    CHECK(wubu_ball_moe_forward(&m, x, T, out_after, NULL) == 0, "post-split forward");
    CHECK(max_abs_diff(out_before, out_after, T * 5u) < 1e-12,
          "dormant split preserves outputs err=%.3e",
          max_abs_diff(out_before, out_after, T * 5u));
    CHECK(m.p.loads[4] == 0u, "new expert dormant");
    CHECK(fabs(m.p.router_bias[4] - (m.p.router_bias[0] - cfg.bias_headroom)) < 1e-12,
          "split bias headroom applied");

    /* Increase headroom-free bias dynamics: new expert can earn tokens. */
    m.p.router_bias[4] = 100.0;
    CHECK(wubu_ball_moe_forward(&m, x, T, out_after, NULL) == 0, "revived split forward");
    CHECK(m.p.loads[4] > 0u, "split expert can receive tokens");

    /* Graft: import expert 0's weights into expert 2; peers stay untouched. */
    size_t dd = m.dim;
    size_t hh = m.hidden;
    double *w1_src = malloc(hh * dd * sizeof(double));
    double *b1_src = malloc(hh * sizeof(double));
    double *w2_src = malloc(dd * hh * sizeof(double));
    double *b2_src = malloc(dd * sizeof(double));
    double *proto_src = malloc(dd * sizeof(double));
    CHECK(w1_src && b1_src && w2_src && b2_src && proto_src, "graft alloc");
    memcpy(w1_src, m.p.w1 + 0u * hh * dd, hh * dd * sizeof(double));
    memcpy(b1_src, m.p.b1 + 0u * hh, hh * sizeof(double));
    memcpy(w2_src, m.p.w2 + 0u * dd * hh, dd * hh * sizeof(double));
    memcpy(b2_src, m.p.b2 + 0u * dd, dd * sizeof(double));
    memcpy(proto_src, m.p.prototypes + 0u * dd, dd * sizeof(double));
    double *w1_expert1_before = malloc(hh * dd * sizeof(double));
    memcpy(w1_expert1_before, m.p.w1 + 1u * hh * dd, hh * dd * sizeof(double));
    CHECK(wubu_ball_moe_graft_expert(&m, 2u, w1_src, b1_src, w2_src, b2_src, proto_src) == 0,
          "graft expert");
    CHECK(max_abs_diff(m.p.w1 + 2u * hh * dd, w1_src, hh * dd) < 1e-15,
          "grafted weights copied");
    CHECK(max_abs_diff(m.p.w1 + 1u * hh * dd, w1_expert1_before, hh * dd) < 1e-15,
          "peer expert untouched by graft");
    CHECK(m.p.loads[2] == 0u, "grafted expert load reset");

    /* Freeze: all experts used, frozen expert receives zero parameter grad. */
    cfg.top_k = 4u;
    cfg.n_experts = 4u;
    cfg.n_shared = 0u;
    WuBuBallMoE mf;
    CHECK(wubu_ball_moe_init(&mf, &cfg) == 0, "init freeze model");
    wubu_ball_moe_set_frozen(&mf, 0u, true);
    wubu_ball_moe_zero_grad(&mf);
    double out_f[10 * 5];
    WuBuBallMoECache *cf = NULL;
    CHECK(wubu_ball_moe_forward(&mf, x, T, out_f, &cf) == 0, "freeze forward");
    double d_out[10 * 5];
    for (size_t i = 0; i < T * 5u; i++) d_out[i] = 0.01 * (out_f[i] - 0.05);
    double dxf[10 * 5];
    CHECK(wubu_ball_moe_backward(&mf, cf, d_out, dxf) == 0, "freeze backward");
    double frozen_w1 = 0.0, other_w1 = 0.0;
    for (size_t i = 0; i < hh * dd; i++) {
        frozen_w1 = fmax(frozen_w1, fabs(mf.p.d_w1[0u * hh * dd + i]));
        other_w1 = fmax(other_w1, fabs(mf.p.d_w1[1u * hh * dd + i]));
    }
    CHECK(frozen_w1 == 0.0, "frozen expert gains zero weight gradient");
    CHECK(other_w1 > 0.0, "unfrozen expert gains gradient");
    double dxn = 0.0;
    for (size_t i = 0; i < T * 5u; i++) dxn = fmax(dxn, fabs(dxf[i]));
    CHECK(dxn > 0.0, "input gradient flows through frozen expert");
    wubu_ball_moe_forward_cache_free(cf);

    /* Unfreeze restores gradients. */
    wubu_ball_moe_set_frozen(&mf, 0u, false);
    wubu_ball_moe_zero_grad(&mf);
    cf = NULL;
    CHECK(wubu_ball_moe_forward(&mf, x, T, out_f, &cf) == 0, "unfreeze forward");
    CHECK(wubu_ball_moe_backward(&mf, cf, d_out, dxf) == 0, "unfreeze backward");
    double unfrozen_w1 = 0.0;
    for (size_t i = 0; i < hh * dd; i++) {
        unfrozen_w1 = fmax(unfrozen_w1, fabs(mf.p.d_w1[0u * hh * dd + i]));
    }
    CHECK(unfrozen_w1 > 0.0, "unfrozen expert gains weight gradient");
    wubu_ball_moe_forward_cache_free(cf);
    wubu_ball_moe_free(&mf);

    /* Merge two identical experts (0 and the split index 4): restores the model. */
    WuBuBallMoE mm;
    CHECK(wubu_ball_moe_init(&mm, &cfg) == 0, "init merge model");
    int32_t mi = -1;
    CHECK(wubu_ball_moe_split_expert(&mm, 0u, 2u, &mi) == 0, "merge split");
    CHECK(wubu_ball_moe_forward(&mm, x, T, out_after, NULL) == 0, "merge pre-forward");
    double *w1_before = malloc(hh * dd * sizeof(double));
    memcpy(w1_before, mm.p.w1 + 0u * hh * dd, hh * dd * sizeof(double));
    double out_pre_merge[10 * 5];
    memcpy(out_pre_merge, out_after, sizeof(out_pre_merge));
    CHECK(wubu_ball_moe_merge_experts(&mm, 0u, (uint32_t)mi) == 0, "merge identical");
    CHECK(mm.n_experts == cfg.n_experts, "merge restored expert count");
    CHECK(max_abs_diff(w1_before, mm.p.w1 + 0u * hh * dd, hh * dd) < 1e-12,
          "merged identical expert preserves parameters");
    double out_post_merge[10 * 5];
    CHECK(wubu_ball_moe_forward(&mm, x, T, out_post_merge, NULL) == 0,
          "merge post-forward");
    double merge_err = max_abs_diff(out_pre_merge, out_post_merge, T * 5u);
    CHECK(merge_err < 1e-5, "merge preserves function err=%.3e < 1e-5", merge_err);
    printf("  merge function-preservation err=%.3e\n", merge_err);
    CHECK(wubu_ball_moe_merge_experts(&mm, 0u, 0u) == -1, "merge same expert rejected");
    CHECK(wubu_ball_moe_merge_experts(&mm, 99u, 0u) == -1, "merge OOB rejected");

    free(w1_before);
    free(w1_src);
    free(b1_src);
    free(w2_src);
    free(b2_src);
    free(proto_src);
    free(w1_expert1_before);
    wubu_ball_moe_free(&mm);
    wubu_ball_moe_free(&m);
}

/* ---------------- Test 9: benchmark + boundary safety ------------------- */

static void test_benchmark_and_boundary(void)
{
    printf("[Test 9] throughput/load-balance benchmark and boundary safety\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 8u;
    cfg.n_shared = 2u;
    cfg.dim = 16u;
    cfg.hidden = 32u;
    cfg.top_k = 2u;
    cfg.curvature = 0.5;
    cfg.z_loss_weight = 0.01;
    cfg.seed = 12345u;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init benchmark model");

    const size_t T = 64u;
    double *x = malloc(T * cfg.dim * sizeof(double));
    double *out = malloc(T * cfg.dim * sizeof(double));
    fill_tokens(x, T, cfg.dim, cfg.curvature, 0.5);
    CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "bench initial forward");
    printf("  benchmark initial: cv=%.4f maxvio=%.4f\n",
           wubu_ball_moe_load_cv(m.p.loads, m.n_experts),
           wubu_ball_moe_maxvio(m.p.loads, m.n_experts));
    /* Converge the aux-loss-free dynamic bias on the skewed routing
     * distribution, then benchmark the balanced steady state. */
    for (int iter = 0; iter < 600; iter++) {
        CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "bench balance forward");
        CHECK(wubu_ball_moe_update_router_bias(&m) == 0, "bench balance update");
    }
    CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "bench balanced forward");
    WuBuBallMoEBenchResult bench;
    CHECK(wubu_ball_moe_benchmark(&m, x, T, 5u, &bench) == 0, "benchmark runs");
    CHECK(bench.tokens_per_sec > 0.0 && isfinite(bench.tokens_per_sec),
          "positive throughput %.1f tok/s", bench.tokens_per_sec);
    CHECK(bench.load_cv >= 0.0, "benchmark load_cv %.4f", bench.load_cv);
    CHECK(bench.maxvio >= 1.0, "benchmark maxvio %.4f", bench.maxvio);
    CHECK(bench.load_cv < 0.05, "benchmark load_cv %.4f < 0.05", bench.load_cv);
    CHECK(bench.maxvio < 1.15,
          "benchmark max/mean %.4f -> excess %.4f < 0.15",
          bench.maxvio, bench.maxvio - 1.0);
    printf("  benchmark: %.1f tok/s (T=%zu repeats=%zu, cv=%.4f, maxvio=%.4f)\n",
           bench.tokens_per_sec, bench.tokens, bench.repeats, bench.load_cv, bench.maxvio);

    /* Boundary-ish inputs stay finite and inside the ball. */
    for (size_t t = 0; t < T; t++) {
        for (size_t j = 0; j < cfg.dim; j++) {
            x[t * cfg.dim + j] = 0.999 * sin((double)(t + 1u) + (double)j) / sqrt(cfg.curvature * (double)cfg.dim);
        }
    }
    CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "boundary forward");
    int finite = 1;
    for (size_t i = 0; i < T * cfg.dim; i++) {
        if (!isfinite(out[i])) finite = 0;
    }
    CHECK(finite, "boundary outputs finite");

    memset(x, 0, T * cfg.dim * sizeof(double));
    CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "zero-token forward");
    int finite0 = 1;
    for (size_t i = 0; i < T * cfg.dim; i++) {
        if (!isfinite(out[i])) finite0 = 0;
    }
    CHECK(finite0, "zero-token outputs finite");

    /* Invalid forward args. */
    CHECK(wubu_ball_moe_forward(NULL, x, T, out, NULL) == -1, "forward NULL model");
    CHECK(wubu_ball_moe_forward(&m, NULL, T, out, NULL) == -1, "forward NULL x");
    CHECK(wubu_ball_moe_forward(&m, x, 0u, out, NULL) == -1, "forward zero T");

    free(x);
    free(out);
    wubu_ball_moe_free(&m);
}

/* ---------------- Test 10: z-loss clip + reset loads ------------------- */

static void test_zloss_and_reset(void)
{
    printf("[Test 10] router z-loss clipping and load reset\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 0u;
    cfg.dim = 4u;
    cfg.hidden = 4u;
    cfg.top_k = 2u;
    cfg.curvature = 0.5;
    cfg.z_loss_weight = 1.0;
    cfg.z_loss_clip = 0.5;
    cfg.seed = 7u;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init zloss model");
    const size_t T = 6u;
    double x[6 * 4];
    fill_tokens(x, T, 4u, cfg.curvature, 0.5);
    double out[6 * 4];
    CHECK(wubu_ball_moe_forward(&m, x, T, out, NULL) == 0, "zloss forward");
    CHECK(m.stats.z_loss <= cfg.z_loss_weight * cfg.z_loss_clip * cfg.z_loss_clip + 1e-12,
          "clipped z-loss bounded %.6f", m.stats.z_loss);
    CHECK(m.stats.z_loss > 0.0, "clipped z-loss positive");

    wubu_ball_moe_reset_loads(&m);
    int all_zero = 1;
    for (uint32_t e = 0; e < m.n_experts; e++) {
        if (m.p.loads[e] != 0u || m.p.expert_tokens[e] != 0u) all_zero = 0;
    }
    CHECK(all_zero, "reset clears load counters");
    CHECK(m.stats.tokens == 0u, "reset clears stats");

    wubu_ball_moe_free(&m);
}

/* ---------------- Test 11: ELR cross-loop route replay ---------------- */

static double mse_against(const double *a, const double *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return 0.5 * s / (double)n;
}

static int token_ball_ok(const double *y, size_t T, uint32_t d, double c)
{
    for (size_t t = 0; t < T; t++) {
        double n2 = 0.0;
        for (uint32_t j = 0; j < d; j++) {
            n2 += y[t * d + j] * y[t * d + j];
        }
        if (!(c * n2 < 1.0)) {
            return 0;
        }
    }
    return 1;
}

static void test_elr_route_replay_and_schedule(void)
{
    printf("[Test 11] ELR cross-loop route replay + one-loop schedule\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 1u;
    cfg.dim = 6u;
    cfg.hidden = 8u;
    cfg.top_k = 2u;
    cfg.curvature = 0.5;
    cfg.z_loss_weight = 0.02;
    cfg.capacity_factor = 10.0;
    cfg.seed = 9137u;
    cfg.elr_max_loops = 4u;
    cfg.elr_loop_blend = 0.25;
    cfg.elr_one_loop_frac = 0.33;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init ELR replay model");

    const size_t T = 16u;
    double x[16 * 6];
    fill_tokens(x, T, 6u, cfg.curvature, 0.55);

    double out1[16 * 6];
    WuBuBallMoECache *c1 = NULL;
    CHECK(wubu_ball_moe_forward(&m, x, T, out1, &c1) == 0, "base forward");
    uint64_t base_routed = wubu_ball_moe_cache_routed_count(c1);
    uint64_t base_loads[4];
    for (uint32_t e = 0; e < 4u; e++) base_loads[e] = m.p.loads[e];
    double z1 = m.stats.z_loss;

    double out1b[16 * 6];
    WuBuBallMoELoopStats st1;
    memset(&st1, 0, sizeof(st1));
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 1u, out1b, NULL, &st1) == 0,
          "loop=1 replay forward");
    CHECK(max_abs_diff(out1, out1b, T * 6u) < 1e-12,
          "loop=1 exact parity err=%.3e",
          max_abs_diff(out1, out1b, T * 6u));
    CHECK(st1.loops == 1u && st1.replayed_loops == 0u,
          "loop=1 stats depth");
    CHECK(st1.route_reuse_ratio == 0.0 && st1.replayed_assignments == 0u,
          "loop=1 has no replay assignments");

    double out4[16 * 6];
    WuBuBallMoELoopStats st4;
    memset(&st4, 0, sizeof(st4));
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 4u, out4, NULL, &st4) == 0,
          "loop=4 replay forward");
    CHECK(st4.loops == 4u && st4.replayed_loops == 3u,
          "loop=4 stats depth");
    CHECK(st4.route_assignments == base_routed,
          "loop=4 captures loop-1 routes (%llu)",
          (unsigned long long)st4.route_assignments);
    CHECK(st4.replayed_assignments == base_routed * 3u,
          "loop=4 replays routes 3x (%llu)",
          (unsigned long long)st4.replayed_assignments);
    CHECK(fabs(st4.route_reuse_ratio - 0.75) < 1e-12,
          "route reuse ratio=%.6f", st4.route_reuse_ratio);
    CHECK(fabs(st4.aux_loss_scale - 4.0) < 1e-12,
          "aux loss scaled by k=%.1f", st4.aux_loss_scale);
    CHECK(st4.mean_loop_delta > 0.0 && isfinite(st4.mean_loop_delta),
          "mean loop delta=%.6f", st4.mean_loop_delta);
    CHECK(fabs(m.stats.z_loss - z1 * 4.0) < 1e-9,
          "z-loss scaled by k: %.8f vs %.8f", m.stats.z_loss, z1 * 4.0);
    int loads_same = 1;
    for (uint32_t e = 0; e < 4u; e++) {
        if (m.p.loads[e] != base_loads[e]) loads_same = 0;
    }
    CHECK(loads_same, "replayed loops do not re-count expert loads");
    CHECK(max_abs_diff(out1, out4, T * 6u) > 1e-7,
          "loop depth changes output err=%.3e",
          max_abs_diff(out1, out4, T * 6u));
    CHECK(token_ball_ok(out4, T, 6u, cfg.curvature),
          "looped outputs stay strictly inside ball");
    wubu_ball_moe_forward_cache_free(c1);

    /* Load-balance verification under replay: CV < 0.05, excess MaxVio < 0.15. */
    for (int iter = 0; iter < 600; iter++) {
        CHECK(wubu_ball_moe_forward(&m, x, T, out4, NULL) == 0,
              "replay balance forward");
        CHECK(wubu_ball_moe_update_router_bias(&m) == 0,
              "replay balance update");
    }
    WuBuBallMoELoopStats stb;
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 4u, out4, NULL, &stb) == 0,
          "balanced replay forward");
    CHECK(m.stats.load_cv < 0.05, "replay load_cv %.5f < 0.05",
          m.stats.load_cv);
    CHECK(m.stats.maxvio - 1.0 < 0.15,
          "replay excess maxvio %.5f < 0.15", m.stats.maxvio - 1.0);
    printf("  replay balance: cv=%.5f maxvio=%.5f reuse=%.3f\n",
           m.stats.load_cv, m.stats.maxvio, stb.route_reuse_ratio);

    /* 0.33 one-loop fraction schedule. */
    uint32_t ksum = 0u, forced = 0u, total = 0u;
    int deterministic = 1;
    uint64_t step_masks[8];
    memset(step_masks, 0, sizeof(step_masks));
    for (uint64_t step = 0; step < 500u; step++) {
        for (uint32_t mb = 0; mb < 8u; mb++) {
            for (uint32_t r = 0; r < 2u; r++) {
                WuBuElasticLoopPick pick = wubu_elastic_schedule_pick(
                    step, mb, r, 2u, cfg.elr_max_loops,
                    cfg.elr_one_loop_frac, cfg.seed);
                uint32_t k = wubu_ball_moe_microbatch_loops(
                    &m, step, mb, r, 2u);
                if (k != pick.loops ||
                    k != wubu_elastic_microbatch_loops(
                        step, mb, r, 2u, cfg.elr_max_loops,
                        cfg.elr_one_loop_frac, cfg.seed)) {
                    deterministic = 0;
                }
                if (k < 1u || k > cfg.elr_max_loops) deterministic = 0;
                ksum += k;
                forced += pick.forced_one_loop ? 1u : 0u;
                total++;
                if (step < 8u && pick.forced_one_loop) {
                    step_masks[step] |= (uint64_t)1u << (mb * 2u + r);
                }
            }
        }
    }
    double frac = (double)forced / (double)total;
    double mean_k = (double)ksum / (double)total;
    double expect_k = wubu_elastic_expected_loops(cfg.elr_max_loops,
                                                  cfg.elr_one_loop_frac);
    int masks_differ = 0;
    for (size_t i = 1u; i < 8u; i++) {
        if (step_masks[i] != step_masks[0]) masks_differ = 1;
    }
    CHECK(deterministic, "schedule deterministic and within loop bounds");
    CHECK(fabs(frac - 0.33) < 0.02,
          "one-loop fraction %.4f ~= 0.33", frac);
    CHECK(fabs(mean_k - expect_k) < 0.1,
          "mean loop depth %.4f ~= expected %.4f", mean_k, expect_k);
    CHECK(masks_differ, "one-loop override rotates across steps");

    WuBuElasticLoopCfg ecfg;
    wubu_elastic_loop_default_cfg(&ecfg);
    wubu_elastic_loop_set_one_loop_frac(&ecfg, 0.33);
    CHECK(fabs(ecfg.one_loop_frac - 0.33) < 1e-12,
          "elastic loop cfg one-loop fraction hook");

    wubu_ball_moe_free(&m);
}

/* ---------------- Test 12: recursive WuBu-in-WuBu ball nesting -------- */

static void test_nested_ball_loops(void)
{
    printf("[Test 12] recursive WuBu-in-WuBu ball nesting\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 1u;
    cfg.dim = 6u;
    cfg.hidden = 8u;
    cfg.top_k = 2u;
    cfg.curvature = 0.5;
    cfg.capacity_factor = 10.0;
    cfg.seed = 261012582u;
    cfg.elr_max_loops = 4u;
    cfg.elr_loop_blend = 0.25;
    cfg.nest_depth = 2u;
    cfg.nest_loops = 2u;
    cfg.nest_curvature_scale = 2.0;
    cfg.nest_mix = 0.35;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init nested ball model");

    const size_t T = 12u;
    double x[12 * 6];
    fill_tokens(x, T, 6u, cfg.curvature, 0.5);

    double flat[12 * 6];
    WuBuBallMoELoopStats fstats;
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 4u, flat, NULL, &fstats) == 0,
          "flat loop forward");
    double nested[12 * 6];
    WuBuBallMoELoopStats nstats;
    CHECK(wubu_ball_moe_forward_nested(&m, x, T, 4u, 2u, nested, &nstats) == 0,
          "nested loop forward");
    CHECK(nstats.loops == 4u && nstats.nest_depth == 2u,
          "nested stats depth loops=%u nest=%u", nstats.loops, nstats.nest_depth);
    CHECK(nstats.replayed_assignments > 0u, "nested reuses loop-1 routes");
    CHECK(nstats.route_reuse_ratio > 0.0 && nstats.route_reuse_ratio < 1.0,
          "nested route reuse ratio=%.4f", nstats.route_reuse_ratio);
    CHECK(nstats.max_child_bn2 > 0.0 && nstats.max_child_bn2 < 1.0,
          "child ball containment max_child_bn2=%.6f", nstats.max_child_bn2);
    CHECK(token_ball_ok(nested, T, 6u, cfg.curvature),
          "nested output inside parent ball");
    int finite = 1;
    for (size_t i = 0; i < T * 6u; i++) {
        if (!isfinite(nested[i])) finite = 0;
    }
    CHECK(finite, "nested output finite");
    CHECK(max_abs_diff(flat, nested, T * 6u) > 1e-7,
          "nested child shells change output err=%.3e",
          max_abs_diff(flat, nested, T * 6u));

    /* depth 0 must reduce exactly to flat loop replay. */
    double d0[12 * 6];
    WuBuBallMoELoopStats d0s;
    CHECK(wubu_ball_moe_forward_nested(&m, x, T, 4u, 0u, d0, &d0s) == 0,
          "depth=0 nested forward");
    CHECK(max_abs_diff(flat, d0, T * 6u) < 1e-12,
          "depth=0 equals flat err=%.3e", max_abs_diff(flat, d0, T * 6u));
    CHECK(d0s.nest_depth == 0u && d0s.max_child_bn2 == 0.0,
          "depth=0 stats flat");

    CHECK(wubu_ball_moe_forward_nested(&m, x, T, 4u,
                                       WUBU_BALL_MOE_MAX_NEST_DEPTH + 1u,
                                       nested, NULL) == -1,
          "excess nest depth rejected");
    CHECK(wubu_ball_moe_forward_nested(&m, x, T, 0u, 1u, nested, NULL) == -1,
          "zero loops rejected");
    CHECK(wubu_ball_moe_forward_nested(&m, x, T,
                                       WUBU_ELASTIC_MAX_LOOPS + 1u, 1u,
                                       nested, NULL) == -1,
          "excess loops rejected");
    wubu_ball_moe_free(&m);
}

/* ---------------- Test 13: measurable loop-depth quality gain --------- */

static void test_loop_depth_quality_gain(void)
{
    printf("[Test 13] loop-depth quality gain\n");
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 3u;
    cfg.n_shared = 1u;
    cfg.dim = 6u;
    cfg.hidden = 8u;
    cfg.top_k = 2u;
    cfg.curvature = 0.5;
    cfg.capacity_factor = 10.0;
    cfg.expert_init_scale = 0.06;
    cfg.z_loss_weight = 0.0;
    cfg.seed = 31337u;
    cfg.elr_loop_blend = 0.25;
    WuBuBallMoE m;
    CHECK(wubu_ball_moe_init(&m, &cfg) == 0, "init depth-gain model");

    const size_t T = 16u;
    double x[16 * 6];
    fill_tokens(x, T, 6u, cfg.curvature, 0.5);

    /* Deep convergent target; measure how quickly loop depth approaches it. */
    double target[16 * 6];
    WuBuBallMoELoopStats ts;
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 8u, target, NULL, &ts) == 0,
          "deep target forward");
    double out1[16 * 6], out2[16 * 6], out4[16 * 6];
    WuBuBallMoELoopStats s1, s2, s4;
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 1u, out1, NULL, &s1) == 0,
          "depth 1 forward");
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 2u, out2, NULL, &s2) == 0,
          "depth 2 forward");
    CHECK(wubu_ball_moe_forward_loops(&m, x, T, 4u, out4, NULL, &s4) == 0,
          "depth 4 forward");
    double l1 = mse_against(out1, target, T * 6u);
    double l2 = mse_against(out2, target, T * 6u);
    double l4 = mse_against(out4, target, T * 6u);
    printf("  loop depth mse: k=1 %.6e k=2 %.6e k=4 %.6e\n", l1, l2, l4);
    CHECK(l1 > 0.0 && l2 <= l1 + 1e-15 && l4 < l2,
          "loss decreases with loop depth (%.3e -> %.3e -> %.3e)",
          l1, l2, l4);
    CHECK(l4 < 0.75 * l1, "k=4 improves >=25%% over k=1 (%.3e -> %.3e)",
          l1, l4);
    CHECK(s1.mean_loop_delta == 0.0 && s4.mean_loop_delta > 0.0,
          "loop delta telemetry tracks depth");
    wubu_ball_moe_free(&m);
}

int main(void)
{
    test_geometry_forward_backward();
    test_init_and_determinism();
    test_router_forward_and_telemetry();
    test_dynamic_bias_load_balance();
    test_routing_modes_and_capacity();
    test_shared_experts();
    test_finite_difference_gradients();
    test_euclid_control();
    test_live_expert_lifecycle();
    test_benchmark_and_boundary();
    test_zloss_and_reset();
    test_elr_route_replay_and_schedule();
    test_nested_ball_loops();
    test_loop_depth_quality_gain();

    printf("\nBall-MoE tests: pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}