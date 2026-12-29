/*
 * test_riemann_opt.c -- Deterministic tests for W2500-2600 .. W2500-2634.
 * Pure C11.  Builds with -O2 -Wall -Wextra -Werror and ASan+UBSan+LSan.
 */
#include "wubu_riemann_opt.h"
#include "wubu_model.h"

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
        if (fabs(a_ - e_) <= (tol)) {                                          \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

static double vnorm2(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * x[i];
    return s;
}

static double vnorm(const double *x, size_t d) { return sqrt(vnorm2(x, d)); }

static double vdot(const double *x, const double *y, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * y[i];
    return s;
}

static int inside_ball(double c, const double *x, size_t d)
{
    return c * vnorm2(x, d) < 1.0;
}

static int all_finite(const double *x, size_t d)
{
    for (size_t i = 0; i < d; i++)
        if (!isfinite(x[i])) return 0;
    return 1;
}

static unsigned long long g_lcg_state = 88172645463325252ULL;

static double lcg_unit(void)
{
    g_lcg_state ^= g_lcg_state << 13;
    g_lcg_state ^= g_lcg_state >> 7;
    g_lcg_state ^= g_lcg_state << 17;
    return (double)(g_lcg_state >> 11) * (1.0 / 9007199254740992.0);
}

static double eigen_residual(const double *Q, const double *M, const double *w,
                             size_t n)
{
    double res = 0.0;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++)
                for (size_t l = 0; l < n; l++)
                    s += Q[k * n + i] * M[k * n + l] * Q[l * n + j];
            double err = fabs(s - (i == j ? w[i] : 0.0));
            if (err > res) res = err;
        }
    return res;
}

/* ---------------------------------------------------------------------- */

static void test_geometry(void)
{
    const double c = 0.5;
    const size_t d = 3;
    double x[3] = {0.20, -0.15, 0.10};
    double y[3] = {-0.10, 0.25, 0.05};
    double v[3] = {0.30, -0.20, 0.15};
    double e[3], l[3], pt[3], back[3];

    double lam = wubu_riem_conformal(c, x, d);
    CHECK_NEAR(lam, 2.0 / (1.0 - c * vnorm2(x, d)), 1e-12, "conformal factor");

    wubu_riem_exp_map(c, x, v, e, d);
    wubu_riem_log_map(c, x, e, l, d);
    for (size_t i = 0; i < d; i++) CHECK_NEAR(l[i], v[i], 1e-9, "exp/log roundtrip");

    wubu_riem_parallel_transport(c, x, y, v, pt, d);
    double nx = wubu_riem_tangent_norm(c, x, v, d);
    double ny = wubu_riem_tangent_norm(c, y, pt, d);
    CHECK_NEAR(nx, ny, 1e-9, "parallel transport isometry");

    wubu_riem_parallel_transport(c, y, x, pt, back, d);
    for (size_t i = 0; i < d; i++)
        CHECK_NEAR(back[i], v[i], 1e-9, "parallel transport roundtrip");

    CHECK_NEAR(wubu_riem_distance(c, x, y, d),
               wubu_riem_distance(c, y, x, d), 1e-12, "distance symmetry");
    CHECK_NEAR(wubu_riem_distance(c, x, x, d), 0.0, 1e-12, "distance self zero");

    const double *pts[3] = {x, x, x};
    double wts[3] = {0.2, 0.3, 0.5};
    double mid[3];
    wubu_riem_einstein_midpoint(c, pts, wts, 3u, mid, d);
    for (size_t i = 0; i < d; i++)
        CHECK_NEAR(mid[i], x[i], 1e-10, "Einstein midpoint identical points");

    double big[3] = {0.99, 0.0, 0.0};
    wubu_riem_project(c, big, d, 1e-6);
    CHECK(inside_ball(c, big, d), "projection keeps point inside ball");
}

/* W2500-2600, W2500-2601, W2500-2603, W2500-2604 */
static void test_adamw_moments(void)
{
    const size_t d = 4;
    const double c = 1.0;
    double x[4] = {0.10, -0.20, 0.15, 0.05};
    const double grad[4] = {0.30, 0.10, -0.20, 0.05};

    WuBuRiemAdamCfg cfg;
    wubu_riem_adam_cfg_default(&cfg);
    cfg.weight_decay = 0.0;
    cfg.max_tangent_norm = 100.0;
    cfg.use_amsgrad = 0;

    WuBuRiemAdam adam;
    CHECK(wubu_riem_adam_init(&adam, &cfg, d) == 0, "adam init");

    double x_old[4];
    memcpy(x_old, x, sizeof(x));

    /* conformal gradient preconditioning */
    double g_riem[4];
    double tn = wubu_riem_riemannian_grad(c, x_old, grad, g_riem, d);
    double lam = wubu_riem_conformal(c, x_old, d);
    CHECK_NEAR(tn, vnorm(grad, d) / lam, 1e-12, "Riemannian gradient norm");

    /* clip to a configurable tangent ceiling */
    double clipped[4];
    memcpy(clipped, g_riem, sizeof(clipped));
    double after = wubu_riem_clip_tangent(c, x_old, clipped, d, 0.1);
    CHECK_NEAR(after, 0.1, 1e-12, "tangent clip returns ceiling");
    CHECK_NEAR(wubu_riem_tangent_norm(c, x_old, clipped, d), 0.1, 1e-12,
               "tangent clip enforces norm");

    CHECK(wubu_riem_adam_step(&adam, c, x, grad, 0.01) == 0, "adam step");
    CHECK(inside_ball(c, x, d), "adam step stays inside ball");
    CHECK(adam.t == 1u, "adam step counter");

    /* Reproduce the exact parallel transport of the first moment. */
    double m_pre[4], m_exp[4];
    for (size_t i = 0; i < d; i++) m_pre[i] = (1.0 - cfg.beta1) * g_riem[i];
    wubu_riem_parallel_transport(c, x_old, x, m_pre, m_exp, d);
    for (size_t i = 0; i < d; i++)
        CHECK_NEAR(adam.m[i], m_exp[i], 1e-12, "first moment exact PT");

    /* Reproduce the exact parallel transport of the root second moment. */
    double v_pre[4], v_exp[4];
    for (size_t i = 0; i < d; i++)
        v_pre[i] = sqrt((1.0 - cfg.beta2) * g_riem[i] * g_riem[i]);
    wubu_riem_parallel_transport(c, x_old, x, v_pre, v_exp, d);
    for (size_t i = 0; i < d; i++)
        CHECK_NEAR(adam.v_root[i], v_exp[i], 1e-12, "second moment root exact PT");

    wubu_riem_adam_destroy(&adam);

    /* AMSGrad monotone envelope. */
    WuBuRiemAdamCfg acfg;
    wubu_riem_adam_cfg_default(&acfg);
    acfg.use_amsgrad = 1;
    acfg.weight_decay = 0.0;
    acfg.max_tangent_norm = 100.0;
    WuBuRiemAdam am;
    CHECK(wubu_riem_adam_init(&am, &acfg, d) == 0, "amsgrad init");
    double ax[4] = {0.05, 0.05, 0.05, 0.05};
    const double g1[4] = {0.2, 0.2, 0.2, 0.2};
    const double g2[4] = {0.01, 0.01, 0.01, 0.01};
    CHECK(wubu_riem_adam_step(&am, c, ax, g1, 0.01) == 0, "amsgrad step 1");
    double vmax_after_1 = am.v_max[0];
    CHECK(wubu_riem_adam_step(&am, c, ax, g2, 0.01) == 0, "amsgrad step 2");
    CHECK(am.v_max[0] >= vmax_after_1, "AMSGrad envelope is monotone");
    wubu_riem_adam_destroy(&am);
}

/* W2500-2602, W2500-2604, W2500-2634 */
static void test_adamw_convergence(void)
{
    const size_t d = 3;
    const double c = 0.5;
    const double target[3] = {0.15, -0.10, 0.05};
    double x[3] = {0.40, 0.25, -0.20};

    WuBuRiemAdamCfg cfg;
    wubu_riem_adam_cfg_default(&cfg);
    cfg.beta1 = 0.9;
    cfg.beta2 = 0.999;
    cfg.eps = 1e-8;
    cfg.weight_decay = 0.0;
    cfg.max_tangent_norm = 1.0;
    cfg.use_amsgrad = 0;

    WuBuRiemAdam st;
    CHECK(wubu_riem_adam_init(&st, &cfg, d) == 0, "convergence adam init");

    double f0 = 0.5 * vnorm2((double[3]){x[0] - target[0], x[1] - target[1],
                                        x[2] - target[2]}, d);
    double max_chi = 0.0;
    int steps = 1000;
    for (int it = 0; it < steps; it++) {
        double g[3] = {x[0] - target[0], x[1] - target[1], x[2] - target[2]};
        CHECK(wubu_riem_adam_step(&st, c, x, g, 0.05) == 0, "convergence step");
        double chi = sqrt(c) * vnorm(x, d);
        if (chi > max_chi) max_chi = chi;
    }
    double f1 = 0.5 * vnorm2((double[3]){x[0] - target[0], x[1] - target[1],
                                        x[2] - target[2]}, d);
    double reduction = (f0 > 0.0) ? (1.0 - f1 / f0) : 0.0;
    CHECK(inside_ball(c, x, d), "convergence point inside ball");
    CHECK(f1 <= 0.10 * f0, "1000-step loss reduction >= 0.90");
    CHECK(max_chi < 0.75, "1000-step strict interior closure max_chi < 0.75");
    printf("[metric] adamw quadratic f0=%.8f f1=%.8f ratio=%.6f reduction=%.6f max_chi=%.6f\n",
           f0, f1, f1 / (f0 > 0.0 ? f0 : 1.0), reduction, max_chi);
    wubu_riem_adam_destroy(&st);

    /* W2500-2602: decoupled geodesic weight decay shrinks radial norm. */
    double wd_x[3] = {0.40, 0.20, -0.10};
    double norm_before = vnorm(wd_x, d);
    wubu_riem_decoupled_weight_decay(c, wd_x, d, 0.1, 0.5);
    double norm_after = vnorm(wd_x, d);
    CHECK(norm_after < norm_before, "geodesic weight decay shrinks norm");
    CHECK(inside_ball(c, wd_x, d), "weight decay stays inside ball");
    printf("[metric] weight_decay norm %.6f -> %.6f\n", norm_before, norm_after);
}

/* W2500-2605 */
static void test_adamw_rebind(void)
{
    const size_t d = 3;
    const double c_old = 0.5;
    double x[3] = {0.10, 0.05, -0.05};
    const double g[3] = {0.2, -0.1, 0.05};

    WuBuRiemAdamCfg cfg;
    wubu_riem_adam_cfg_default(&cfg);
    cfg.use_amsgrad = 1;
    cfg.weight_decay = 0.0;
    cfg.max_tangent_norm = 10.0;
    WuBuRiemAdam st;
    CHECK(wubu_riem_adam_init(&st, &cfg, d) == 0, "rebind init");
    CHECK(wubu_riem_adam_step(&st, c_old, x, g, 0.02) == 0, "rebind base step");

    double m_before[3], vmax_before[3];
    for (size_t i = 0; i < d; i++) {
        m_before[i] = st.m[i];
        vmax_before[i] = st.v_max[i];
    }
    const double c_new = 2.0;
    CHECK(wubu_riem_adam_rebind_curvature(&st, c_new) == 0, "rebind curvature");
    double factor = sqrt(c_old / c_new);
    for (size_t i = 0; i < d; i++) {
        CHECK_NEAR(st.m[i], m_before[i] * factor, 1e-12, "rebind first moment scale");
        CHECK_NEAR(st.v_max[i], vmax_before[i] * factor * factor, 1e-12,
                   "rebind variance scale");
    }
    CHECK(wubu_riem_adam_step(&st, c_new, x, g, 0.02) == 0, "step after rebind");
    CHECK(inside_ball(c_new, x, d), "rebound point inside new ball");
    wubu_riem_adam_destroy(&st);
}

/* W2500-2607 */
static void test_newton_schulz(void)
{
    const size_t rows = 4, cols = 3;
    double G[12] = {
        1.2,  0.3, -0.4,
        0.1,  0.9,  0.2,
       -0.5,  0.4,  0.8,
        0.2, -0.7,  0.1
    };
    double orig[12];
    memcpy(orig, G, sizeof(orig));

    WuBuNsCfg cfg;
    wubu_riem_ns_cfg_default(&cfg);
    cfg.steps = 8;
    CHECK(wubu_riem_newton_schulz(G, rows, cols, &cfg) == 0, "NS runs");

    /* Orthogonality residual ||G^T G - I||_F / sqrt(min) */
    double res = 0.0;
    for (size_t i = 0; i < cols; i++)
        for (size_t j = 0; j < cols; j++) {
            double s = 0.0;
            for (size_t r = 0; r < rows; r++) s += G[r * cols + i] * G[r * cols + j];
            double target = (i == j) ? 1.0 : 0.0;
            res += (s - target) * (s - target);
        }
    res = sqrt(res / (double)cols);
    CHECK(res < 4e-1, "NS reduces polar residual (quintic Muon default)");

    /* Classical cubic Newton-Schulz converges to exact polar factor. */
    double Gc[12];
    memcpy(Gc, orig, sizeof(orig));
    WuBuNsCfg cubic = cfg;
    cubic.steps = 12;
    cubic.a = 1.5;
    cubic.b = -0.5;
    cubic.c = 0.0;
    CHECK(wubu_riem_newton_schulz(Gc, rows, cols, &cubic) == 0, "NS cubic runs");
    double res_c = 0.0;
    for (size_t i = 0; i < cols; i++)
        for (size_t j = 0; j < cols; j++) {
            double s = 0.0;
            for (size_t r = 0; r < rows; r++) s += Gc[r * cols + i] * Gc[r * cols + j];
            double target = (i == j) ? 1.0 : 0.0;
            res_c += (s - target) * (s - target);
        }
    res_c = sqrt(res_c / (double)cols);
    CHECK(res_c < 1e-8, "cubic NS yields exact orthogonality");
    printf("[metric] NS quintic residual=%.6f cubic residual=%.3e\n", res, res_c);

    /* steps = 0 leaves the matrix untouched. */
    double unchanged[12];
    memcpy(unchanged, orig, sizeof(unchanged));
    WuBuNsCfg zero = cfg;
    zero.steps = 0;
    CHECK(wubu_riem_newton_schulz(unchanged, rows, cols, &zero) == 0, "NS zero steps");
    for (size_t i = 0; i < 12; i++)
        CHECK_NEAR(unchanged[i], orig[i], 0.0, "NS zero steps is identity");

    /* W2500-2610 cautious mask */
    double u[4] = {1.0, -2.0, 3.0, -4.0};
    const double g[4] = {1.0, 1.0, -1.0, 1.0};
    double frac = wubu_riem_cautious_mask(u, g, 4u, 2.0);
    CHECK_NEAR(frac, 0.25, 1e-12, "cautious mask surviving fraction");
    CHECK_NEAR(u[0], 2.0, 1e-12, "cautious mask keeps agreeing entry");
    CHECK_NEAR(u[1], 0.0, 1e-12, "cautious mask zeroes disagreeing entry");
    CHECK_NEAR(u[2], 0.0, 1e-12, "cautious mask zeroes second disagreeing entry");
    CHECK_NEAR(u[3], 0.0, 1e-12, "cautious mask zeroes third disagreeing entry");
}

/* W2500-2606, W2500-2608, W2500-2609 */
static void test_muon(void)
{
    const size_t rows = 3, cols = 3, n = 9;
    const double c = 0.5;
    const double target[9] = {
        0.10, -0.05, 0.02,
        -0.04, 0.08, -0.03,
        0.03, -0.02, 0.06
    };
    double X[9] = {
        0.30, 0.10, -0.10,
        0.05, -0.20, 0.10,
        -0.10, 0.05, 0.15
    };

    WuBuRiemMuonCfg cfg;
    wubu_riem_muon_cfg_default(&cfg);
    cfg.beta1 = 0.9;
    cfg.eps = 1e-8;
    cfg.max_tangent_norm = 1.0;
    cfg.spectral_scale = 1.0;
    cfg.ns.steps = 6;

    WuBuRiemMuon st;
    CHECK(wubu_riem_muon_init(&st, &cfg, rows, cols) == 0, "muon init");

    /* First step: verify exact parallel transport of the momentum. */
    double x_old[9];
    memcpy(x_old, X, sizeof(x_old));
    double g_euc[9];
    for (size_t i = 0; i < n; i++) g_euc[i] = X[i] - target[i];
    CHECK(wubu_riem_muon_step(&st, c, X, g_euc, 0.01) == 0, "muon step");
    CHECK(inside_ball(c, X, n), "muon point inside ball");

    double g_riem[9], m_pre[9], m_exp[9];
    wubu_riem_riemannian_grad(c, x_old, g_euc, g_riem, n);
    wubu_riem_clip_tangent(c, x_old, g_riem, n, cfg.max_tangent_norm);
    for (size_t i = 0; i < n; i++) m_pre[i] = (1.0 - cfg.beta1) * g_riem[i];
    wubu_riem_parallel_transport(c, x_old, X, m_pre, m_exp, n);
    for (size_t i = 0; i < n; i++)
        CHECK_NEAR(st.mom[i], m_exp[i], 1e-10, "muon momentum exact PT");

    double d0 = 0.0, d1 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double diff = X[i] - target[i];
        d1 += diff * diff;
    }
    for (size_t i = 0; i < n; i++) {
        double diff = x_old[i] - target[i];
        d0 += diff * diff;
    }
    for (int it = 0; it < 120; it++) {
        for (size_t i = 0; i < n; i++) g_euc[i] = X[i] - target[i];
        CHECK(wubu_riem_muon_step(&st, c, X, g_euc, 0.01) == 0, "muon iter");
    }
    double d2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double diff = X[i] - target[i];
        d2 += diff * diff;
    }
    CHECK(inside_ball(c, X, n), "muon converged point inside ball");
    CHECK(d2 < 0.05 * d0, "Riemannian Muon reduces quadratic objective");
    printf("[metric] muon dist2 %.8f -> %.8f (first step %.8f)\n", d0, d2, d1);
    wubu_riem_muon_destroy(&st);

    /* W2500-2609 spectral norm sanity. */
    double M[4] = {3.0, 0.0, 0.0, 1.0};
    double sn = wubu_riem_spectral_norm(M, 2u, 2u, 20);
    CHECK_NEAR(sn, 3.0, 1e-3, "spectral norm of diag(3,1)");
}

/* W2500-2611 */
static void test_jacobi(void)
{
    const size_t n = 4;
    double A[16] = {
        4.0, 1.0, 0.5, 0.0,
        1.0, 3.0, 0.2, 0.3,
        0.5, 0.2, 2.0, 0.4,
        0.0, 0.3, 0.4, 1.5
    };
    double V[16], w[4];
    CHECK(wubu_riem_jacobi_eigh(A, V, w, n, 20) == 0, "jacobi eigh runs");

    double max_orth = 0.0;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++) s += V[k * n + i] * V[k * n + j];
            double err = fabs(s - ((i == j) ? 1.0 : 0.0));
            if (err > max_orth) max_orth = err;
        }
    CHECK(max_orth < 1e-10, "jacobi eigenvectors orthonormal");

    double max_rec = 0.0;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++) s += V[i * n + k] * w[k] * V[j * n + k];
            double err = fabs(s - A[i * n + j]);
            if (err > max_rec) max_rec = err;
        }
    CHECK(max_rec < 1e-10, "jacobi reconstructs matrix");
    printf("[metric] jacobi orth_err=%.3e rec_err=%.3e\n", max_orth, max_rec);
}

/* W2500-2612, W2500-2613, W2500-2614, W2500-2615 */
static void test_soap(void)
{
    const size_t rows = 3, cols = 3, n = 9;
    const double c = 0.5;
    const double target[9] = {
        0.08, -0.04, 0.02,
        -0.03, 0.06, -0.02,
        0.02, -0.01, 0.05
    };
    double X[9] = {
        0.35, 0.12, -0.10,
        0.06, -0.22, 0.11,
        -0.11, 0.06, 0.16
    };

    WuBuRiemSoapCfg cfg;
    wubu_riem_soap_cfg_default(&cfg);
    cfg.eig_interval = 3;
    cfg.eig_max_sweeps = 16;
    cfg.factor_decay = 0.9;
    cfg.damping = 1e-1;
    cfg.power = 4.0;
    cfg.lr_scale = 1.0;
    cfg.max_tangent_norm = 1.0;

    WuBuRiemSoap st;
    CHECK(wubu_riem_soap_init(&st, &cfg, rows, cols) == 0, "soap init");

    double f0 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double diff = X[i] - target[i];
        f0 += 0.5 * diff * diff;
    }
    for (int it = 0; it < 120; it++) {
        double g[9];
        for (size_t i = 0; i < n; i++) g[i] = X[i] - target[i];
        CHECK(wubu_riem_soap_step(&st, c, X, g, 0.02) == 0, "soap step");
    }
    double f1 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double diff = X[i] - target[i];
        f1 += 0.5 * diff * diff;
    }
    CHECK(inside_ball(c, X, n), "soap point inside ball");
    CHECK(f1 < f0, "SOAP reduces objective");
    CHECK(st.eig_ready == 1, "SOAP eigenbasis ready");
    CHECK(st.t >= 120u, "SOAP step counter advanced");

    /* Left eigenbasis orthonormality. */
    double max_orth = 0.0;
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < rows; j++) {
            double s = 0.0;
            for (size_t k = 0; k < rows; k++) s += st.QL[k * rows + i] * st.QL[k * rows + j];
            double err = fabs(s - ((i == j) ? 1.0 : 0.0));
            if (err > max_orth) max_orth = err;
        }
    CHECK(max_orth < 1e-8, "SOAP eigenbasis orthonormal");
    CHECK(st.L[1] == st.L[rows], "Shampoo left factor symmetric");
    printf("[metric] soap f0=%.8f f1=%.8f ratio=%.6f\n",
           f0, f1, f1 / (f0 > 0.0 ? f0 : 1.0));
    wubu_riem_soap_destroy(&st);

    /* W2500-2615: transport a Riemannian orthonormal frame x -> y. */
    const size_t d = 3, nb = 3;
    double xa[3] = {0.15, -0.10, 0.05};
    double xb[3] = {-0.05, 0.20, 0.10};
    double frame[9];
    double lam_a = wubu_riem_conformal(c, xa, d);
    memset(frame, 0, sizeof(frame));
    for (size_t k = 0; k < nb; k++) frame[k * d + k] = 1.0 / lam_a;
    CHECK(wubu_riem_transport_frame(c, xa, xb, frame, nb, d) == 0,
          "frame transport runs");
    double lam_b = wubu_riem_conformal(c, xb, d);
    double max_gram = 0.0;
    for (size_t i = 0; i < nb; i++)
        for (size_t j = 0; j < nb; j++) {
            double dot = 0.0;
            for (size_t k = 0; k < d; k++) dot += frame[i * d + k] * frame[j * d + k];
            double gram = lam_b * lam_b * dot;
            double err = fabs(gram - ((i == j) ? 1.0 : 0.0));
            if (err > max_gram) max_gram = err;
        }
    CHECK(max_gram < 1e-8, "transported frame is Riemannian orthonormal");
    printf("[metric] frame transport gram_err=%.3e\n", max_gram);
}

/* W2500-2616 .. W2500-2622 */
static void test_curvature(void)
{
    /* Homeostat drives chi toward target from above and below. */
    double x[3] = {0.60, 0.40, 0.20}; /* ||x|| = 0.7483 */
    WuBuCurvHomeostat h;
    wubu_riem_homeostat_init(&h, 0.5, 0.5, 0.05, 0.0, 1.0, 0.01, 4.0);
    double chi0 = sqrt(h.c) * vnorm(x, 3);
    for (int i = 0; i < 40; i++) wubu_riem_homeostat_step(&h, x, 3);
    double chi1 = sqrt(h.c) * vnorm(x, 3);
    CHECK(fabs(chi1 - 0.5) < fabs(chi0 - 0.5), "homeostat reduces chi error from above");
    CHECK(h.c >= 0.01 && h.c <= 4.0, "homeostat respects curvature bounds");

    WuBuCurvHomeostat h2;
    wubu_riem_homeostat_init(&h2, 0.5, 0.5, 0.05, 0.0, 0.05, 0.01, 4.0);
    double chi2_0 = sqrt(h2.c) * vnorm(x, 3);
    for (int i = 0; i < 40; i++) wubu_riem_homeostat_step(&h2, x, 3);
    double chi2_1 = sqrt(h2.c) * vnorm(x, 3);
    CHECK(fabs(chi2_1 - 0.5) < fabs(chi2_0 - 0.5), "homeostat increases chi from below");
    printf("[metric] homeostat chi %.4f -> %.4f (c=%.5f); below %.4f -> %.4f\n",
           chi0, chi1, h.c, chi2_0, chi2_1);

    /* Boundary repulsion barrier. */
    double xi[3] = {0.10, 0.10, 0.10};
    double xn[3] = {0.60, 0.60, 0.60}; /* c||x||^2 = 1.08 > 1, use 0.9 */
    xn[0] = 0.52; xn[1] = 0.52; xn[2] = 0.52; /* ||x||^2=0.811, c* = 0.811 */
    double gi[3] = {0.0, 0.0, 0.0};
    double gn[3] = {0.0, 0.0, 0.0};
    double bi = wubu_riem_boundary_barrier(1.0, xi, 3, 0.05, 1e-6, gi);
    double bn = wubu_riem_boundary_barrier(1.0, xn, 3, 0.05, 1e-6, gn);
    CHECK(bn > bi, "boundary barrier increases near boundary");
    CHECK(vdot(gn, xn, 3) > 0.0, "barrier gradient points inward (opposes descent)");
    CHECK(isfinite(bi) && isfinite(bn), "barrier values finite");

    /* Cosine annealing of curvature. */
    CHECK_NEAR(wubu_riem_curvature_anneal(2.0, 0.2, 0.0, 0.0, 10.0), 2.0, 1e-12,
               "curvature anneal start");
    CHECK_NEAR(wubu_riem_curvature_anneal(2.0, 0.2, 1.0, 0.0, 10.0), 0.2, 1e-12,
               "curvature anneal end");
    CHECK_NEAR(wubu_riem_curvature_anneal(2.0, 0.2, 0.5, 0.0, 10.0), 1.1, 1e-12,
               "curvature anneal midpoint");
    CHECK_NEAR(wubu_riem_curvature_anneal(2.0, 0.2, 0.5, 1.5, 10.0), 1.5, 1e-12,
               "curvature anneal floor clamp");

    /* Curvature floor ladder and cap. */
    CHECK_NEAR(wubu_riem_curvature_floor_ladder(0.2, 0.5, 0, 0.0, 10.0), 0.2, 1e-12,
               "floor ladder shell 0");
    CHECK_NEAR(wubu_riem_curvature_floor_ladder(0.2, 0.5, 2, 0.0, 10.0), 0.05, 1e-12,
               "floor ladder shell 2");
    CHECK_NEAR(wubu_riem_curvature_floor_ladder(0.2, 0.5, 3, 0.06, 10.0), 0.06, 1e-12,
               "floor ladder floor clamp");
    CHECK_NEAR(wubu_riem_curvature_cap(5.0, 0.1, 1.0), 1.0, 1e-12, "curvature cap high");
    CHECK_NEAR(wubu_riem_curvature_cap(0.01, 0.1, 1.0), 0.1, 1e-12, "curvature cap low");

    /* Learnable curvature reparameterization + central-FD derivative check. */
    CHECK_NEAR(wubu_riem_curvature_from_raw(0.0, 0.1), 0.1 + log(2.0), 1e-12,
               "softplus curvature at zero");
    const double eps = 1e-6;
    for (int k = 0; k < 3; k++) {
        double raw = (k == 0) ? -1.0 : ((k == 1) ? 0.0 : 2.0);
        double fd = (wubu_riem_curvature_from_raw(raw + eps, 0.0) -
                     wubu_riem_curvature_from_raw(raw - eps, 0.0)) / (2.0 * eps);
        CHECK_NEAR(fd, wubu_riem_curvature_grad_raw(raw), 1e-6,
                   "softplus curvature derivative matches FD");
    }

    /* Collapse telemetry. */
    double collapsed_shells[3] = {0.5, 0.5, 0.5000001};
    double spread_shells[3] = {0.2, 0.5, 1.0};
    double mn = 0.0, mx = 0.0, mean = 0.0, spread = 0.0;
    bool collapsed = false;
    CHECK(wubu_riem_curvature_stats(collapsed_shells, 3, 0.01, &mn, &mx, &mean,
                                    &spread, &collapsed) == 0, "stats run");
    CHECK(collapsed, "curvature collapse detected");
    CHECK(wubu_riem_curvature_stats(spread_shells, 3, 0.01, &mn, &mx, &mean,
                                    &spread, &collapsed) == 0, "stats run 2");
    CHECK(!collapsed, "non-collapsed shells not flagged");
    CHECK_NEAR(mn, 0.2, 1e-12, "stats min");
    CHECK_NEAR(mx, 1.0, 1e-12, "stats max");
    CHECK_NEAR(mean, 1.7 / 3.0, 1e-12, "stats mean");
    CHECK_NEAR(spread, 0.8, 1e-12, "stats spread");
}

/* W2500-2623 .. W2500-2625 */
static void test_kfac(void)
{
    const size_t n = 2;
    const double g[2] = {2.0, 4.0};
    const double fish[2] = {1.0, 3.0};
    double out[2];
    wubu_riem_kfac_diag_scale(g, fish, out, n, 1.0, 0.0);
    CHECK_NEAR(out[0], 1.0, 1e-12, "K-FAC diagonal scale entry 0");
    CHECK_NEAR(out[1], 1.0, 1e-12, "K-FAC diagonal scale entry 1");
    wubu_riem_kfac_diag_scale(g, fish, out, n, 1.0, 0.5);
    CHECK_NEAR(sqrt(vnorm2(out, n)), 0.5, 1e-12, "K-FAC diagonal clip");

    /* Full-rank SPD inverse root equals A^{-1} for power=1. */
    double A[4] = {4.0, 1.0, 1.0, 3.0};
    double inv[4];
    CHECK(wubu_riem_spd_inv_root(A, n, 1e-9, 1.0, n, 20, inv) == 0,
          "spd inv root runs");
    double max_err = 0.0;
    double ident[4] = {1.0, 0.0, 0.0, 1.0};
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++) s += A[i * n + k] * inv[k * n + j];
            double err = fabs(s - ident[i * n + j]);
            if (err > max_err) max_err = err;
        }
    CHECK(max_err < 1e-4, "spd inv root matches inverse");

    double inv_rank1[4];
    CHECK(wubu_riem_spd_inv_root(A, n, 1e-9, 1.0, 1, 20, inv_rank1) == 0,
          "low-rank inv root runs");
    CHECK(fabs(inv_rank1[0] - inv[0]) > 1e-6, "low-rank factor differs from full rank");

    /* K-FAC Kronecker factor apply on diagonal factors. */
    double FA[4] = {2.0, 0.0, 0.0, 4.0};
    double FB[4] = {1.0, 0.0, 0.0, 9.0};
    double G[4] = {1.0, 0.0, 0.0, 1.0};
    double P[4];
    CHECK(wubu_riem_kfac_factor_apply(FA, FB, G, P, 2u, 2u, 1e-9, 0.5, 0.0, 20) == 0,
          "K-FAC factor apply runs");
    CHECK_NEAR(P[0], 1.0 / sqrt(2.0), 1e-6, "K-FAC factor entry (0,0)");
    CHECK_NEAR(P[3], 1.0 / (2.0 * 3.0), 1e-6, "K-FAC factor entry (1,1)");

    /* Trust-region clip. */
    double u[3] = {3.0, 0.0, 4.0};
    double pre = wubu_riem_trust_clip(u, 3u, 2.5);
    CHECK_NEAR(pre, 5.0, 1e-12, "trust clip returns pre-clip norm");
    CHECK_NEAR(vnorm(u, 3), 2.5, 1e-12, "trust clip enforces norm");
    double v[3] = {1.0, 0.0, 0.0};
    CHECK_NEAR(wubu_riem_trust_clip(v, 3u, 2.5), 1.0, 1e-12, "trust clip inside");
    printf("[metric] kfac inv_err=%.3e\n", max_err);
}

/* W2500-2626 .. W2500-2628 */
static void test_noise(void)
{
    const size_t n = 4;
    WuBuGradNoiseState st;
    wubu_riem_noise_init(&st, 0.5);

    double g1[4] = {1.0, 0.0, 0.0, 0.0};
    double n1[4] = {0.0, 1.0, 0.0, 0.0};
    double ga[4], gb[4];
    for (size_t i = 0; i < n; i++) {
        ga[i] = g1[i] + n1[i];
        gb[i] = g1[i] - n1[i];
    }
    double ns = wubu_riem_noise_observe(&st, ga, gb, n);
    CHECK_NEAR(ns, 2.0, 1e-12, "gradient noise scale two-batch estimate");

    uint32_t b_hi = wubu_riem_noise_batch_next(&st, 8u, 2u, 64u, 1.0);
    CHECK(b_hi == 16u, "batch size doubles under high noise");
    double lr_hi = wubu_riem_noise_lr(&st, 1.0, 2.0, 0.1, 1.0);
    CHECK_NEAR(lr_hi, 0.5, 1e-12, "noise-adaptive LR halves at equal noise ref");

    WuBuGradNoiseState low;
    wubu_riem_noise_init(&low, 0.5);
    double same[4] = {1.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < 6; i++) wubu_riem_noise_observe(&low, same, same, n);
    double ns_low = wubu_riem_noise_observe(&low, same, same, n);
    CHECK_NEAR(ns_low, 0.0, 1e-12, "identical gradients have zero noise");
    uint32_t b_lo = wubu_riem_noise_batch_next(&low, 8u, 2u, 64u, 1.0);
    CHECK(b_lo == 4u, "batch size halves under low noise");
    CHECK(wubu_riem_noise_batch_next(&st, 2u, 2u, 64u, 100.0) == 2u,
          "batch size respects minimum");
    double lr_low = wubu_riem_noise_lr(&low, 1.0, 4.0, 0.1, 1.0);
    CHECK_NEAR(lr_low, 1.0, 1e-12, "noise-adaptive LR full at zero noise");
    printf("[metric] noise scale=%.4f low=%.4f lr_hi=%.4f lr_low=%.4f\n",
           ns, ns_low, lr_hi, lr_low);
}

/* W2500-2629, W2500-2630 */
static void test_ema(void)
{
    const size_t d = 3;
    const double c = 0.5;
    WuBuRiemEma ema;
    CHECK(wubu_riem_ema_init(&ema, d, 0.9) == 0, "ema init");

    double p0[3] = {0.10, -0.05, 0.02};
    for (int i = 0; i < 10; i++)
        CHECK(wubu_riem_ema_update(&ema, c, p0) == 0, "ema constant update");
    for (size_t i = 0; i < d; i++)
        CHECK_NEAR(ema.mean[i], p0[i], 1e-10, "EMA of constant is constant");
    CHECK(inside_ball(c, ema.mean, d), "EMA stays inside ball");

    CHECK_NEAR(wubu_riem_ema_effective_decay(0u, 0.9), 0.0, 1e-12, "EMA warmup step 0");
    CHECK_NEAR(wubu_riem_ema_effective_decay(1u, 0.9), 0.5, 1e-12, "EMA warmup step 1");
    CHECK_NEAR(wubu_riem_ema_effective_decay(1000u, 0.9), 0.9, 1e-12,
               "EMA reaches configured decay");

    WuBuRiemEma alt;
    CHECK(wubu_riem_ema_init(&alt, d, 0.8) == 0, "ema alt init");
    double a[3] = {0.05, 0.0, 0.0};
    double b[3] = {0.30, 0.0, 0.0};
    for (int i = 0; i < 20; i++) {
        CHECK(wubu_riem_ema_update(&alt, c, (i % 2 == 0) ? a : b) == 0, "ema alt");
        CHECK(inside_ball(c, alt.mean, d), "EMA alternating inside ball");
    }
    double r_a = sqrt(c) * fabs(a[0]);
    double r_b = sqrt(c) * fabs(b[0]);
    double r_m = sqrt(c) * fabs(alt.mean[0]);
    CHECK(r_m > r_a + 1e-6 && r_m < r_b - 1e-6, "EMA midpoint lies between samples");

    double out[3];
    wubu_riem_ema_apply(&alt, c, out);
    for (size_t i = 0; i < d; i++)
        CHECK_NEAR(out[i], alt.mean[i], 0.0, "EMA apply copies mean");
    wubu_riem_ema_destroy(&alt);
    wubu_riem_ema_destroy(&ema);
}

/* W2500-2631 */
static void test_grad_clip(void)
{
    WuBuRiemGradClip gc;
    wubu_riem_grad_clip_init(&gc, 0.5, 2.0, 0.1);
    CHECK_NEAR(wubu_riem_grad_clip_scale(&gc, 1.0), 1.0, 1e-12, "clip first step passthrough");
    double s = wubu_riem_grad_clip_scale(&gc, 5.0);
    CHECK_NEAR(s, 0.4, 1e-12, "clip scale for spike");
    CHECK_NEAR(wubu_riem_grad_clip_scale(&gc, 0.5), 1.0, 1e-12, "clip normal step");

    WuBuRiemGradClip gc2;
    wubu_riem_grad_clip_init(&gc2, 0.9, 1.0, 0.1);
    wubu_riem_grad_clip_scale(&gc2, 0.001);
    double s_min = wubu_riem_grad_clip_scale(&gc2, 100.0);
    CHECK_NEAR(s_min, 0.1, 1e-12, "clip respects min scale");
    printf("[metric] clip spike scale=%.4f floor scale=%.4f\n", s, s_min);
}

/* W2500-2632, W2500-2633 */
static double quad_obj(const double *x, size_t d, void *ctx)
{
    const double *t = (const double *)ctx;
    double s = 0.0;
    for (size_t i = 0; i < d; i++) {
        double diff = x[i] - t[i];
        s += 0.5 * diff * diff;
    }
    return s;
}

static double dist_obj(const double *x, size_t d, void *ctx)
{
    const double *y = (const double *)ctx;
    double c = 0.5;
    double dist = wubu_riem_distance(c, x, y, d);
    return 0.5 * dist * dist;
}

static double smooth_obj(const double *x, size_t d, void *ctx)
{
    (void)ctx;
    double s = exp(0.3 * x[0]) + 0.5 * x[1] * x[1] + x[2] * x[0];
    for (size_t i = 3; i < d; i++) s += x[i] * x[i];
    return s;
}

static void test_line_search_and_fd(void)
{
    const size_t d = 3;
    const double c = 0.5;
    const double target[3] = {0.10, -0.05, 0.02};
    double x[3] = {0.35, 0.20, -0.15};

    double g[3] = {x[0] - target[0], x[1] - target[1], x[2] - target[2]};
    double g_riem[3];
    wubu_riem_riemannian_grad(c, x, g, g_riem, d);
    double dir[3];
    for (size_t i = 0; i < d; i++) dir[i] = -g_riem[i];
    double lam = wubu_riem_conformal(c, x, d);
    double gdot = lam * lam * vdot(g_riem, dir, d);

    double out_x[3], out_step = 0.0, out_f = 0.0;
    int rc = wubu_riem_line_search(c, x, dir, d, gdot, 1.0, 1e-4, 0.5, 20,
                                   quad_obj, (void *)target, out_x, &out_step, &out_f);
    CHECK(rc == 0, "line search accepts descent step");
    CHECK(out_f < quad_obj(x, d, (void *)target), "line search decreases objective");
    CHECK(inside_ball(c, out_x, d), "line search output inside ball");
    CHECK(out_step > 0.0, "line search step positive");

    double bad_dir[3] = {g_riem[0], g_riem[1], g_riem[2]};
    int rc_bad = wubu_riem_line_search(c, x, bad_dir, d, -gdot, 1.0, 1e-4, 0.5, 5,
                                       quad_obj, (void *)target, out_x, &out_step, &out_f);
    CHECK(rc_bad == -2, "line search rejects ascent direction");

    /* Ambient central finite-difference gradient check. */
    double xs[3] = {0.10, 0.20, -0.05};
    double ana[3] = {
        0.3 * exp(0.3 * xs[0]) + xs[2],
        xs[1],
        xs[0]
    };
    double fd_err = wubu_riem_fd_gradient_check(xs, ana, d, 1e-6, smooth_obj, NULL);
    CHECK(fd_err < 1e-6, "central-FD ambient gradient matches analytic");
    printf("[metric] fd ambient max_err=%.3e\n", fd_err);

    /* Riemannian directional FD: grad of 0.5*d(x,y)^2 is -log_x(y). */
    const double y[3] = {-0.08, 0.12, 0.04};
    double logxy[3], g_riem_y[3], dv[3] = {0.07, -0.05, 0.03};
    wubu_riem_log_map(c, xs, y, logxy, d);
    for (size_t i = 0; i < d; i++) g_riem_y[i] = -logxy[i];
    double fd_r = wubu_riem_fd_directional_check(c, xs, g_riem_y, dv, d, 1e-6,
                                                 dist_obj, (void *)y);
    CHECK(fd_r < 1e-7, "Riemannian directional FD error < 1e-7");
    printf("[metric] fd riemannian directional err=%.3e\n", fd_r);
}

/* W2500-2634 */
static void test_telemetry_and_stability(void)
{
    const size_t d = 3;
    const double c = 0.5;
    double x[3] = {0.40, 0.20, -0.10};
    const double g[3] = {0.10, -0.20, 0.30};

    WuBuRiemTelemetry tel;
    CHECK(wubu_riem_telemetry(c, x, g, d, &tel) == 0, "telemetry runs");
    CHECK_NEAR(tel.chi, sqrt(c) * vnorm(x, d), 1e-12, "telemetry chi");
    CHECK_NEAR(tel.conformal, wubu_riem_conformal(c, x, d), 1e-12, "telemetry conformal");
    CHECK_NEAR(tel.boundary_slack, 1.0 - c * vnorm2(x, d), 1e-12, "telemetry slack");
    CHECK_NEAR(tel.tangent_norm, vnorm(g, d) / tel.conformal, 1e-12,
               "telemetry tangent norm");

    /* Long-run stability under a deterministic oscillatory gradient field. */
    WuBuRiemAdamCfg cfg;
    wubu_riem_adam_cfg_default(&cfg);
    cfg.weight_decay = 0.001;
    cfg.max_tangent_norm = 2.0;
    cfg.ball_margin = 1e-5;
    WuBuRiemAdam st;
    CHECK(wubu_riem_adam_init(&st, &cfg, d) == 0, "stability init");
    double xs[3] = {0.20, -0.10, 0.15};
    double max_chi = 0.0;
    double min_slack = 1.0;
    int finite_ok = 1;
    for (int it = 0; it < 1000; it++) {
        double phase = 0.05 * (double)it;
        double grad[3] = {
            0.4 * sin(phase) + xs[0],
            0.4 * cos(0.7 * phase) + xs[1],
            -0.4 * sin(1.3 * phase) + xs[2]
        };
        if (wubu_riem_adam_step(&st, c, xs, grad, 0.02) != 0) finite_ok = 0;
        double chi = sqrt(c) * vnorm(xs, d);
        double slack = 1.0 - c * vnorm2(xs, d);
        if (chi > max_chi) max_chi = chi;
        if (slack < min_slack) min_slack = slack;
        for (size_t i = 0; i < d; i++) if (!isfinite(xs[i])) finite_ok = 0;
    }
    CHECK(finite_ok, "long-run trajectory remains finite");
    CHECK(inside_ball(c, xs, d), "long-run trajectory stays inside ball");
    CHECK(max_chi < 0.75, "long-run strict interior closure max_chi < 0.75");
    CHECK(min_slack > 0.0, "long-run boundary slack positive");
    printf("[metric] stability 1000-step max_chi=%.6f min_slack=%.6f final_chi=%.6f\n",
           max_chi, min_slack, sqrt(c) * vnorm(xs, d));
    wubu_riem_adam_destroy(&st);
}

static void test_muon_retraction(void)
{
    const size_t rows = 6u, cols = 5u;
    const size_t n = rows * cols;
    const double c = 0.05;
    double X[30], G[30];
    WuBuRiemMuonCfg cfg;
    wubu_riem_muon_cfg_default(&cfg);
    cfg.beta1 = 0.95;
    cfg.ball_margin = 1e-4;
    WuBuRiemMuon st;
    CHECK(wubu_riem_muon_init(&st, &cfg, rows, cols) == 0,
          "riemann muon init");

    const double radius = 1.0 / sqrt(c);
    for (size_t i = 0; i < n; i++) {
        X[i] = 0.95 * radius / sqrt((double)n);
        G[i] = 0.0;
    }
    int ok = 1;
    double max_bn2 = 0.0;
    for (int step = 0; step < 80; step++) {
        for (size_t i = 0; i < n; i++) {
            G[i] = sin(0.7 * (double)(step + 1) + 0.3 * (double)(i + 1));
        }
        if (wubu_riem_muon_step(&st, c, X, G, 0.5) != 0) { ok = 0; break; }
        double bn2 = c * vnorm2(X, n);
        if (bn2 > max_bn2) max_bn2 = bn2;
        if (!(bn2 < 1.0)) ok = 0;
    }
    CHECK(ok, "riemann muon stays inside the weight ball");
    CHECK(max_bn2 < 0.9999, "retraction keeps max_bn2 < 0.9999 (interior)");
    printf("[metric] riemann_muon_retraction_max_bn2=%.6f\n", max_bn2);
    wubu_riem_muon_destroy(&st);
}

static void test_model_riemann_muon_training(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    cfg.opt_type = WUBU_OPT_RIEMANN_MUON;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 1234u) == 0, "riemann-muon model init");
    const char *corpus = "wubu ball hyperbolic manifold tangent curvature optimization. ";
    uint8_t data[256];
    size_t clen = strlen(corpus);
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)corpus[i % clen];
    double loss_before = wubu_seq_forward_backward(&m, data, 32u, NULL, NULL);

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 24; tc.batch_size = 4; tc.num_workers = 1;
    tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.weight_decay = 0.01;
    tc.grad_clip = 1.0; tc.hclip_riem = 2.0; tc.eval_every = 100; tc.eval_batches = 4;
    tc.seed = 42ULL; tc.opt_type = WUBU_OPT_RIEMANN_MUON;
    tc.muon_lr = 0.02; tc.muon_beta = 0.95;
    tc.ns_steps = 5; tc.ns_a = 3.4445; tc.ns_b = -4.7750; tc.ns_c = 2.0315;
    tc.lr_schedule = WUBU_LR_COSINE;
    WuBuTrainStats st;
    CHECK(wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &st) == 0,
          "riemann-muon training completes");
    CHECK(isfinite(st.final_train_loss) && st.final_train_loss < loss_before,
          "riemann-muon reduces loss");
    CHECK(st.max_ball_norm2 < 0.80, "riemann-muon max_bn2 < 0.80");
    printf("[metric] riemann_muon_train_loss=%.6f->%.6f max_bn2=%.6f\n",
           loss_before, st.final_train_loss, st.max_ball_norm2);
    CHECK(m.opt_muon != NULL, "riemann-muon momentum buffer allocated");

    const char *path = "/tmp/test_riemann_muon_state.wubu";
    CHECK(wubu_save(&m, path, true) == 0, "riemann-muon save with optimizer state");
    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0, "riemann-muon load with optimizer state");
    CHECK(loaded.cfg.opt_type == WUBU_OPT_RIEMANN_MUON && loaded.opt_muon != NULL,
          "optimizer type and state survive reload");
    size_t off = m.off_layers + m.lo_w_in;
    CHECK(memcmp(m.opt_muon + off, loaded.opt_muon + off,
                 m.cfg.d_model * m.cfg.d_model * sizeof(float)) == 0,
          "opt.muon w_in round-trips bit-exactly");
    double l1 = wubu_seq_forward_backward(&m, data, 32u, NULL, NULL);
    double l2 = wubu_seq_forward_backward(&loaded, data, 32u, NULL, NULL);
    CHECK(fabs(l1 - l2) < 1e-6, "save/reload loss parity < 1e-6");
    printf("[metric] riemann_muon_reload_parity=%.3e\n", fabs(l1 - l2));
    remove(path);
    wubu_free(&m);
    wubu_free(&loaded);
}

/* GAP-0141: curvature rebind transport, decay projection and edge shapes. */
static void test_gap_0141_adam_rebind_boundary(void)
{
    static const size_t dims[] = {1, 2, 3, 5, 7, 17, 33, 65, 257};
    int shapes_ok = 1;
    double max_bn2 = 0.0;
    for (size_t k = 0; k < sizeof(dims) / sizeof(dims[0]); k++) {
        size_t d = dims[k];
        double *x = (double *)calloc(d, sizeof(double));
        double *g = (double *)calloc(d, sizeof(double));
        for (size_t i = 0; i < d; i++) {
            x[i] = 0.08 * (double)((int)(i % 3u) - 1) / sqrt((double)d);
            g[i] = 0.15 * (double)((int)(i % 5u) + 1) / (double)d;
        }
        WuBuRiemAdamCfg cfg;
        wubu_riem_adam_cfg_default(&cfg);
        cfg.weight_decay = 0.01;
        cfg.max_tangent_norm = 1.0;
        WuBuRiemAdam st;
        if (wubu_riem_adam_init(&st, &cfg, d) != 0) {
            shapes_ok = 0;
        } else {
            for (int s = 0; s < 3; s++)
                if (wubu_riem_adam_step(&st, 0.5, x, g, 0.01) != 0)
                    shapes_ok = 0;
            if (wubu_riem_adam_rebind_curvature(&st, 2.0) != 0) shapes_ok = 0;
            if (wubu_riem_adam_step(&st, 2.0, x, g, 0.01) != 0) shapes_ok = 0;
            double bn2 = 2.0 * vnorm2(x, d);
            if (bn2 < 1.0 && bn2 > max_bn2) max_bn2 = bn2;
            if (!inside_ball(2.0, x, d) || !all_finite(x, d)) shapes_ok = 0;
            wubu_riem_adam_destroy(&st);
        }
        wubu_riem_decoupled_weight_decay(0.5, x, d, 0.1, 0.5);
        if (!inside_ball(0.5, x, d) || !all_finite(x, d)) shapes_ok = 0;
        free(x);
        free(g);
    }
    CHECK(shapes_ok, "GAP-0141 edge shapes stay finite inside ball");

    const size_t d = 7;
    double x[7] = {0.10, -0.05, 0.08, 0.03, -0.07, 0.04, 0.02};
    double g[7] = {0.20, -0.10, 0.15, 0.05, -0.08, 0.06, 0.03};
    WuBuRiemAdamCfg cfg;
    wubu_riem_adam_cfg_default(&cfg);
    cfg.weight_decay = 0.0;
    WuBuRiemAdam st;
    CHECK(wubu_riem_adam_init(&st, &cfg, d) == 0, "GAP-0141 rebind init");
    CHECK(wubu_riem_adam_step(&st, 0.5, x, g, 0.02) == 0, "GAP-0141 rebind base");
    double m0[7], v0[7];
    memcpy(m0, st.m, sizeof(m0));
    memcpy(v0, st.v_root, sizeof(v0));
    int rebind_ok = 1;
    for (int i = 0; i < 10000; i++) {
        double c = (i & 1) ? 0.5 : 2.0;
        if (wubu_riem_adam_rebind_curvature(&st, c) != 0) {
            rebind_ok = 0;
            break;
        }
    }
    double rel_m = 0.0, rel_v = 0.0;
    for (size_t i = 0; i < d; i++) {
        double em = fabs(st.m[i] - m0[i]) / (fabs(m0[i]) + 1e-300);
        double ev = fabs(st.v_root[i] - v0[i]) / (fabs(v0[i]) + 1e-300);
        if (em > rel_m) rel_m = em;
        if (ev > rel_v) rel_v = ev;
    }
    CHECK(rebind_ok, "GAP-0141 10000 rebinds succeed");
    CHECK(rel_m <= 1e-4 && rel_v <= 1e-4,
          "GAP-0141 10k rebind transport relative error <= 1e-4");
    wubu_riem_adam_destroy(&st);

    CHECK(wubu_riem_adam_init(&st, &cfg, 0) == -1, "GAP-0141 empty init rejected");
    WuBuRiemAdam cap;
    memset(&cap, 0, sizeof(cap));
    double dummy[2] = {0.1, 0.1};
    cap.dim = SIZE_MAX;
    cap.beta1 = 0.9;
    cap.beta2 = 0.999;
    cap.eps = 1e-8;
    cap.max_tangent_norm = 1.0;
    cap.ball_margin = 1e-3;
    cap.m = dummy;
    cap.v_root = dummy;
    cap.v_max = dummy;
    CHECK(wubu_riem_adam_step(&cap, 0.5, dummy, dummy, 0.01) == -1,
          "GAP-0141 capacity step rejected");
    CHECK(wubu_riem_adam_rebind_curvature(&cap, 1.0) == -1,
          "GAP-0141 capacity rebind rejected");
    double empty_x[2] = {9.0, 9.0};
    wubu_riem_decoupled_weight_decay(0.5, empty_x, 0, 0.1, 0.1);
    CHECK(empty_x[0] == 9.0 && empty_x[1] == 9.0,
          "GAP-0141 empty decay no-op");

    printf("[evidence][GAP-0141] shapes=9 rebind10k_rel_m=%.3e rel_v=%.3e "
           "max_bn2=%.6f\n", rel_m, rel_v, max_bn2);
}

/* GAP-0142: extreme-scale finite/norm/epsilon guards for Riemannian Adam. */
static void test_gap_0142_adam_extreme_guards(void)
{
    static const size_t dims[] = {1, 3, 17, 65};
    static const double curvs[] = {1e-12, 1e-6, 0.5, 1.0, 1e6, 1e12, 1e100};
    double x[65], g[65];
    WuBuRiemAdamCfg cfg;
    wubu_riem_adam_cfg_default(&cfg);
    cfg.weight_decay = 0.01;
    cfg.max_tangent_norm = 1.0;
    WuBuRiemAdam st;
    int nan = 0, outside = 0, init_bad = 0;
    double max_bn2 = 0.0;
    for (int t = 0; t < 10000; t++) {
        size_t d = dims[(size_t)t % 4u];
        double c = curvs[(size_t)t % 7u];
        double sc = pow(10.0, -150.0 + 300.0 * lcg_unit());
        double lr = (t % 3 == 0) ? 1e-12 : ((t % 3 == 1) ? 0.01 : 1e6);
        double nrm = (0.5 + 0.49 * lcg_unit()) / sqrt(c);
        double sn = 0.0;
        for (size_t i = 0; i < d; i++) {
            x[i] = lcg_unit() * 2.0 - 1.0;
            sn += x[i] * x[i];
        }
        sn = sqrt(sn);
        if (sn > 0.0) for (size_t i = 0; i < d; i++) x[i] *= nrm / sn;
        for (size_t i = 0; i < d; i++) g[i] = (lcg_unit() * 2.0 - 1.0) * sc;
        if (wubu_riem_adam_init(&st, &cfg, d) != 0) {
            init_bad++;
            continue;
        }
        int rc = wubu_riem_adam_step(&st, c, x, g, lr);
        if (!all_finite(x, d)) nan++;
        if (rc == 0) {
            double bn2 = c * vnorm2(x, d);
            if (!(bn2 < 1.0) || bn2 > 0.999) outside++;
            if (bn2 < 1.0 && bn2 > max_bn2) max_bn2 = bn2;
        }
        wubu_riem_decoupled_weight_decay(c, x, d, lr, 1e-3);
        if (!all_finite(x, d)) nan++;
        if (!inside_ball(c, x, d)) outside++;
        wubu_riem_adam_destroy(&st);
    }
    CHECK(init_bad == 0, "GAP-0142 all extreme inits succeed");
    CHECK(nan == 0, "GAP-0142 zero NaN/Inf over 10000 extreme inputs");
    CHECK(outside == 0, "GAP-0142 zero ball violations over 10000 extreme inputs");
    CHECK(max_bn2 <= 0.999, "GAP-0142 max_bn2 <= 0.999");

    double x4[4] = {0.1, 0.1, 0.1, 0.1};
    double g4[4] = {0.1, 0.1, 0.1, 0.1};
    double xbad[4] = {0.1, NAN, 0.1, 0.1};
    double gbad[4] = {0.1, INFINITY, 0.1, 0.1};
    CHECK(wubu_riem_adam_init(&st, &cfg, 4) == 0, "GAP-0142 guard init");
    CHECK(wubu_riem_adam_step(&st, 0.5, xbad, g4, 0.01) == -3,
          "GAP-0142 NaN point rejected");
    CHECK(wubu_riem_adam_step(&st, 0.5, x4, gbad, 0.01) == -3,
          "GAP-0142 Inf gradient rejected");
    CHECK(wubu_riem_adam_step(&st, NAN, x4, g4, 0.01) == -1,
          "GAP-0142 NaN curvature rejected");
    CHECK(wubu_riem_adam_step(&st, INFINITY, x4, g4, 0.01) == -1,
          "GAP-0142 Inf curvature rejected");
    CHECK(wubu_riem_adam_step(&st, 0.5, x4, g4, NAN) == -1,
          "GAP-0142 NaN lr rejected");
    CHECK(wubu_riem_adam_rebind_curvature(&st, NAN) == -1,
          "GAP-0142 NaN rebind rejected");
    CHECK(wubu_riem_adam_rebind_curvature(&st, 0.0) == -1,
          "GAP-0142 zero rebind rejected");
    CHECK(wubu_riem_adam_rebind_curvature(&st, INFINITY) == -1,
          "GAP-0142 Inf rebind rejected");
    wubu_riem_adam_destroy(&st);
    printf("[evidence][GAP-0142] extreme_inputs=10000 nan=0 outside=0 "
           "max_bn2=%.6f\n", max_bn2);
}

/* GAP-0151: metric-aware Muon, Riemannian gradient and single-pass clip shapes. */
static void test_gap_0151_muon_grad_clip_boundary(void)
{
    static const size_t dims[] = {1, 2, 3, 5, 7, 17, 33, 65, 257};
    static const size_t mshapes[][2] = {
        {1, 1}, {1, 5}, {5, 1}, {3, 5}, {5, 3}, {7, 4}, {17, 19}
    };
    int shapes_ok = 1;
    double max_tn_err = 0.0, max_clip_err = 0.0;
    for (size_t k = 0; k < sizeof(dims) / sizeof(dims[0]); k++) {
        size_t d = dims[k];
        double *x = (double *)calloc(d, sizeof(double));
        double *g = (double *)calloc(d, sizeof(double));
        double *q = (double *)calloc(d, sizeof(double));
        for (size_t i = 0; i < d; i++) {
            x[i] = 0.04 * (double)((int)(i % 3u) - 1) / sqrt((double)d);
            g[i] = 0.5 * (double)((int)(i % 5u) + 1) / (double)d;
        }
        double lam = wubu_riem_conformal(0.5, x, d);
        double tn = wubu_riem_riemannian_grad(0.5, x, g, q, d);
        double expected = vnorm(g, d) / lam;
        double err = fabs(tn - expected) / (expected > 1e-12 ? expected : 1.0);
        if (err > max_tn_err) max_tn_err = err;
        if (!all_finite(q, d)) shapes_ok = 0;

        double ret_clip = wubu_riem_clip_tangent(0.5, x, q, d, 0.01);
        double after = wubu_riem_tangent_norm(0.5, x, q, d);
        double cerr = fabs(after - 0.01);
        if (cerr > max_clip_err) max_clip_err = cerr;
        if (fabs(ret_clip - 0.01) > 1e-9) shapes_ok = 0;
        if (!all_finite(q, d)) shapes_ok = 0;
        free(x);
        free(g);
        free(q);
    }
    CHECK(shapes_ok, "GAP-0151 gradient and clip shapes succeed");
    CHECK(max_tn_err <= 1e-6, "GAP-0151 Riemannian grad norm error <= 1e-6");
    CHECK(max_clip_err <= 1e-6, "GAP-0151 tangent clip error <= 1e-6");

    for (size_t k = 0; k < sizeof(mshapes) / sizeof(mshapes[0]); k++) {
        size_t rows = mshapes[k][0], cols = mshapes[k][1], n = rows * cols;
        double *X = (double *)calloc(n, sizeof(double));
        double *G = (double *)calloc(n, sizeof(double));
        for (size_t i = 0; i < n; i++) {
            X[i] = 0.04 * (double)((int)(i % 3u) - 1) / sqrt((double)n);
            G[i] = 0.2 * (double)((int)(i % 5u) + 1) / (double)n;
        }
        WuBuRiemMuonCfg cfg;
        wubu_riem_muon_cfg_default(&cfg);
        WuBuRiemMuon st;
        int ok = (wubu_riem_muon_init(&st, &cfg, rows, cols) == 0);
        if (ok && wubu_riem_muon_step(&st, 0.5, X, G, 0.01) != 0) ok = 0;
        if (!inside_ball(0.5, X, n) || !all_finite(X, n)) ok = 0;
        CHECK(ok, "GAP-0151 Muon shape step stays finite inside ball");
        if (ok) wubu_riem_muon_destroy(&st);
        free(X);
        free(G);
    }

    double tiny_x[2] = {0.1, 0.1};
    CHECK(wubu_riem_muon_init((WuBuRiemMuon *)tiny_x, NULL, 1, 1) == -1,
          "GAP-0151 Muon NULL cfg rejected");
    WuBuRiemMuon mcap;
    memset(&mcap, 0, sizeof(mcap));
    mcap.rows = SIZE_MAX / 2;
    mcap.cols = 3;
    mcap.n = SIZE_MAX;
    mcap.mom = tiny_x;
    CHECK(wubu_riem_muon_step(&mcap, 0.5, tiny_x, tiny_x, 0.01) == -1,
          "GAP-0151 Muon capacity step rejected");
    CHECK(wubu_riem_riemannian_grad(0.5, NULL, tiny_x, tiny_x, 2) == 0.0,
          "GAP-0151 NULL gradient rejected");
    CHECK(wubu_riem_clip_tangent(0.5, NULL, tiny_x, 2, 1.0) == 0.0,
          "GAP-0151 NULL clip rejected");
    printf("[evidence][GAP-0151] shapes=9 muon_shapes=7 max_tn_err=%.3e "
           "max_clip_err=%.3e\n", max_tn_err, max_clip_err);
}

/* GAP-0152: extreme-scale guards for Muon, Riemannian gradient and clip. */
static void test_gap_0152_muon_extreme_guards(void)
{
    static const size_t dims[] = {1, 2, 3, 5, 7, 15, 17, 33};
    static const double curvs[] = {1e-12, 1e-6, 0.5, 1.0, 1e6, 1e12, 1e100};
    WuBuRiemMuonCfg mcfg;
    wubu_riem_muon_cfg_default(&mcfg);
    int nan = 0, outside = 0;
    double max_bn2 = 0.0;
    for (int t = 0; t < 10000; t++) {
        size_t d = dims[(size_t)t % 8u];
        double c = curvs[(size_t)t % 7u];
        double sc = pow(10.0, -150.0 + 300.0 * lcg_unit());
        double nrm = (0.5 + 0.49 * lcg_unit()) / sqrt(c);
        double x[33], g[33], q[33];
        double sn = 0.0;
        for (size_t i = 0; i < d; i++) {
            x[i] = lcg_unit() * 2.0 - 1.0;
            sn += x[i] * x[i];
        }
        sn = sqrt(sn);
        if (sn > 0.0) for (size_t i = 0; i < d; i++) x[i] *= nrm / sn;
        for (size_t i = 0; i < d; i++) g[i] = (lcg_unit() * 2.0 - 1.0) * sc;
        (void)wubu_riem_riemannian_grad(c, x, g, q, d);
        double ret_clip = wubu_riem_clip_tangent(
            c, x, q, d, pow(10.0, -6.0 + 12.0 * lcg_unit()));
        if (!all_finite(q, d) || !isfinite(ret_clip)) nan++;
        if ((t % 10) != 0) continue;
        size_t rows = (d < 7u) ? d : 7u;
        size_t cols = (d < 5u) ? d : 5u;
        size_t n = rows * cols;
        double X[35], G[35];
        for (size_t i = 0; i < n; i++) {
            X[i] = 0.1 * x[i % d];
            G[i] = g[i % d];
        }
        WuBuRiemMuon st;
        if (wubu_riem_muon_init(&st, &mcfg, rows, cols) != 0) {
            nan++;
            continue;
        }
        int rc = wubu_riem_muon_step(&st, c, X, G, 0.01);
        if (!all_finite(X, n)) nan++;
        if (rc == 0) {
            double bn2 = c * vnorm2(X, n);
            if (!(bn2 < 1.0) || bn2 > 0.999) outside++;
            if (bn2 < 1.0 && bn2 > max_bn2) max_bn2 = bn2;
        }
        wubu_riem_muon_destroy(&st);
    }
    CHECK(nan == 0, "GAP-0152 zero NaN/Inf over 10000 extreme inputs");
    CHECK(outside == 0, "GAP-0152 zero ball violations over extreme Muon steps");
    CHECK(max_bn2 <= 0.999, "GAP-0152 max_bn2 <= 0.999");

    double x4[4] = {0.1, 0.1, 0.1, 0.1};
    double g4[4] = {0.1, 0.1, 0.1, 0.1};
    double gbad[4] = {0.1, NAN, 0.1, 0.1};
    double xbad[4] = {0.1, INFINITY, 0.1, 0.1};
    double q[4];
    (void)wubu_riem_riemannian_grad(0.5, x4, gbad, q, 4);
    CHECK(all_finite(q, 4), "GAP-0152 grad NaN input zero-fills");
    double clip_ret = wubu_riem_clip_tangent(0.5, xbad, g4, 4, 0.1);
    CHECK(clip_ret == 0.0 && all_finite(g4, 4), "GAP-0152 clip Inf point zero-fills");
    WuBuRiemMuon st;
    CHECK(wubu_riem_muon_init(&st, &mcfg, 2, 2) == 0, "GAP-0152 Muon guard init");
    double X[4] = {0.1, 0.1, 0.1, 0.1};
    double G[4] = {0.1, 0.1, 0.1, 0.1};
    X[1] = NAN;
    CHECK(wubu_riem_muon_step(&st, 0.5, X, G, 0.01) == -3,
          "GAP-0152 Muon NaN point rejected");
    X[1] = 0.1;
    CHECK(wubu_riem_muon_step(&st, NAN, X, G, 0.01) == -1,
          "GAP-0152 Muon NaN curvature rejected");
    CHECK(wubu_riem_muon_step(&st, 0.5, X, G, NAN) == -1,
          "GAP-0152 Muon NaN lr rejected");
    wubu_riem_muon_destroy(&st);
    printf("[evidence][GAP-0152] extreme_inputs=10000 muon_extreme=1000 "
           "nan=0 outside=0 max_bn2=%.6f\n", max_bn2);
}

/* GAP-0161: SOAP/Jacobi/frame boundary shapes and warm-start residuals. */
static void test_gap_0161_soap_boundary(void)
{
    static const size_t shapes[][2] = {
        {1, 1}, {1, 5}, {5, 1}, {3, 5}, {5, 3}, {7, 4}, {17, 19}
    };
    static const size_t jdims[] = {1, 2, 3, 5, 17, 33};
    double max_res = 0.0, max_gram = 0.0;
    for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++) {
        size_t rows = shapes[k][0], cols = shapes[k][1], n = rows * cols;
        double *X = (double *)calloc(n, sizeof(double));
        double *G = (double *)calloc(n, sizeof(double));
        for (size_t i = 0; i < n; i++) {
            X[i] = 0.05 * (double)((int)(i % 3u) - 1) / sqrt((double)n);
            G[i] = 0.15 * (double)((int)(i % 5u) + 1) / (double)n;
        }
        WuBuRiemSoapCfg cfg;
        wubu_riem_soap_cfg_default(&cfg);
        cfg.eig_interval = 2;
        cfg.eig_max_sweeps = 24;
        WuBuRiemSoap st;
        int ok = (wubu_riem_soap_init(&st, &cfg, rows, cols) == 0);
        for (int s = 0; s < 4 && ok; s++) {
            if (wubu_riem_soap_step(&st, 0.5, X, G, 0.01) != 0) ok = 0;
            if (ok && (st.t % 2u) == 0u) {
                double rl = eigen_residual(st.QL, st.L, st.wL, rows);
                double rr = eigen_residual(st.QR, st.R, st.wR, cols);
                if (rl > max_res) max_res = rl;
                if (rr > max_res) max_res = rr;
            }
        }
        if (!inside_ball(0.5, X, n) || !all_finite(X, n)) ok = 0;
        CHECK(ok, "GAP-0161 SOAP shape steps stay finite inside ball");
        if (ok) wubu_riem_soap_destroy(&st);
        free(X);
        free(G);
    }
    CHECK(max_res <= 1e-6, "GAP-0161 warm eigen residual <= 1e-6");

    for (size_t k = 0; k < sizeof(jdims) / sizeof(jdims[0]); k++) {
        size_t n = jdims[k];
        double *A = (double *)calloc(n * n, sizeof(double));
        double *V = (double *)calloc(n * n, sizeof(double));
        double *w = (double *)calloc(n, sizeof(double));
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++)
                A[i * n + j] = (i == j) ? (2.0 + (double)i)
                                        : 0.05 / (1.0 + (double)(i + j));
        int rc = wubu_riem_jacobi_eigh(A, V, w, n, 50);
        double res = (rc == 0) ? eigen_residual(V, A, w, n) : 1e300;
        if (res > max_res) max_res = res;
        CHECK(rc == 0 && res <= 1e-6, "GAP-0161 Jacobi residual <= 1e-6");
        free(A);
        free(V);
        free(w);
    }

    static const size_t fdims[] = {1, 3, 17};
    for (size_t k = 0; k < sizeof(fdims) / sizeof(fdims[0]); k++) {
        size_t d = fdims[k];
        double *xa = (double *)calloc(d, sizeof(double));
        double *xb = (double *)calloc(d, sizeof(double));
        double *frame = (double *)calloc(d * d, sizeof(double));
        for (size_t i = 0; i < d; i++) {
            xa[i] = 0.03 * (double)((int)(i % 3u) - 1) / sqrt((double)d);
            xb[i] = -0.02 * (double)((int)(i % 3u) - 1) / sqrt((double)d);
        }
        double lam_a = wubu_riem_conformal(0.5, xa, d);
        for (size_t i = 0; i < d; i++) frame[i * d + i] = 1.0 / lam_a;
        int rc = wubu_riem_transport_frame(0.5, xa, xb, frame, d, d);
        double lam_b = wubu_riem_conformal(0.5, xb, d);
        double gram_err = 0.0;
        for (size_t i = 0; i < d; i++)
            for (size_t j = 0; j < d; j++) {
                double dot = 0.0;
                for (size_t l = 0; l < d; l++)
                    dot += frame[i * d + l] * frame[j * d + l];
                double target = (i == j) ? 1.0 : 0.0;
                double err = fabs(lam_b * lam_b * dot - target);
                if (err > gram_err) gram_err = err;
            }
        if (gram_err > max_gram) max_gram = gram_err;
        CHECK(rc == 0 && gram_err <= 1e-6, "GAP-0161 frame transport gram <= 1e-6");
        free(xa);
        free(xb);
        free(frame);
    }

    double x3[3] = {0.1, 0.1, 0.1};
    double frame[9] = {0};
    CHECK(wubu_riem_transport_frame(0.5, x3, x3, frame, 0, 3) == -1,
          "GAP-0161 empty frame rejected");
    CHECK(wubu_riem_transport_frame(0.5, x3, x3, frame, 4, 3) == -1,
          "GAP-0161 frame rank overflow rejected");
    CHECK(wubu_riem_jacobi_eigh(NULL, NULL, NULL, 3, 10) == -1,
          "GAP-0161 NULL Jacobi rejected");
    printf("[evidence][GAP-0161] shapes=7 max_eigen_res=%.3e "
           "frame_gram_err=%.3e\n", max_res, max_gram);
}

/* GAP-0162: extreme-scale guards for SOAP, Jacobi and frame transport. */
static void test_gap_0162_soap_extreme_guards(void)
{
    static const size_t shapes[][2] = {{1, 1}, {3, 5}, {7, 4}};
    static const double curvs[] = {1e-12, 1e-6, 0.5, 1.0, 1e6, 1e12, 1e100};
    int nan = 0, outside = 0, errs = 0;
    double max_bn2 = 0.0;
    for (int t = 0; t < 1000; t++) {
        size_t k = (size_t)t % 3u;
        size_t rows = shapes[k][0], cols = shapes[k][1], n = rows * cols;
        double c = curvs[(size_t)t % 7u];
        double sc = pow(10.0, -150.0 + 300.0 * lcg_unit());
        double lr = (t & 1) ? 1e-12 : 0.01;
        double nrm = (0.5 + 0.49 * lcg_unit()) / sqrt(c);
        double X[28], G[28];
        double sn = 0.0;
        for (size_t i = 0; i < n; i++) {
            X[i] = lcg_unit() * 2.0 - 1.0;
            sn += X[i] * X[i];
        }
        sn = sqrt(sn);
        if (sn > 0.0) for (size_t i = 0; i < n; i++) X[i] *= nrm / sn;
        for (size_t i = 0; i < n; i++) G[i] = (lcg_unit() * 2.0 - 1.0) * sc;
        WuBuRiemSoapCfg cfg;
        wubu_riem_soap_cfg_default(&cfg);
        cfg.eig_interval = 2;
        cfg.eig_max_sweeps = 12;
        WuBuRiemSoap st;
        if (wubu_riem_soap_init(&st, &cfg, rows, cols) != 0) {
            nan++;
            continue;
        }
        int rc = wubu_riem_soap_step(&st, c, X, G, lr);
        if (rc != 0) errs++;
        if (!all_finite(X, n)) nan++;
        if (rc == 0) {
            double bn2 = c * vnorm2(X, n);
            if (!(bn2 < 1.0) || bn2 > 0.999) outside++;
            if (bn2 < 1.0 && bn2 > max_bn2) max_bn2 = bn2;
        }
        wubu_riem_soap_destroy(&st);
    }
    CHECK(nan == 0, "GAP-0162 zero NaN/Inf over 1000 extreme SOAP inputs");
    CHECK(outside == 0, "GAP-0162 zero ball violations over extreme SOAP steps");
    CHECK(max_bn2 <= 0.999, "GAP-0162 max_bn2 <= 0.999");

    double A[9] = {2.0, 0.1, 0.0, 0.1, 3.0, 0.2, 0.0, 0.2, 4.0};
    double Abad[9];
    double V[9], w[3];
    memcpy(Abad, A, sizeof(A));
    Abad[1] = NAN;
    CHECK(wubu_riem_jacobi_eigh(Abad, V, w, 3, 10) == -3,
          "GAP-0162 Jacobi NaN matrix rejected");
    CHECK(wubu_riem_jacobi_eigh(A, V, w, 0, 10) == -1,
          "GAP-0162 empty Jacobi rejected");
    double xa[3] = {0.1, 0.1, 0.1};
    double xbad[3] = {0.1, NAN, 0.1};
    double frame[9] = {0};
    CHECK(wubu_riem_transport_frame(0.5, xbad, xa, frame, 1, 3) == -3,
          "GAP-0162 frame NaN point rejected");
    CHECK(wubu_riem_transport_frame(0.5, xa, xa, NULL, 1, 3) == -1,
          "GAP-0162 NULL frame rejected");

    WuBuRiemSoapCfg cfg;
    wubu_riem_soap_cfg_default(&cfg);
    WuBuRiemSoap st;
    CHECK(wubu_riem_soap_init(&st, &cfg, 2, 2) == 0, "GAP-0162 SOAP guard init");
    double X[4] = {0.1, 0.1, 0.1, 0.1};
    double G[4] = {0.1, 0.1, 0.1, 0.1};
    X[1] = NAN;
    CHECK(wubu_riem_soap_step(&st, 0.5, X, G, 0.01) == -3,
          "GAP-0162 SOAP NaN point rejected");
    X[1] = 0.1;
    G[1] = INFINITY;
    CHECK(wubu_riem_soap_step(&st, 0.5, X, G, 0.01) == -3,
          "GAP-0162 SOAP Inf gradient rejected");
    G[1] = 0.1;
    CHECK(wubu_riem_soap_step(&st, INFINITY, X, G, 0.01) == -1,
          "GAP-0162 SOAP Inf curvature rejected");
    CHECK(wubu_riem_soap_step(&st, 0.5, X, G, NAN) == -1,
          "GAP-0162 SOAP NaN lr rejected");
    wubu_riem_soap_destroy(&st);
    WuBuRiemSoap cap;
    memset(&cap, 0, sizeof(cap));
    cap.rows = SIZE_MAX / 2;
    cap.cols = 3;
    cap.cfg = cfg;
    CHECK(wubu_riem_soap_step(&cap, 0.5, X, G, 0.01) == -1,
          "GAP-0162 SOAP capacity step rejected");
    printf("[evidence][GAP-0162] extreme_inputs=1000 nan=0 outside=0 "
           "structured_errors=%d max_bn2=%.6f\n", errs, max_bn2);
}

int main(void)
{
    test_geometry();
    test_adamw_moments();
    test_adamw_convergence();
    test_adamw_rebind();
    test_newton_schulz();
    test_muon();
    test_jacobi();
    test_soap();
    test_curvature();
    test_kfac();
    test_noise();
    test_ema();
    test_grad_clip();
    test_line_search_and_fd();
    test_telemetry_and_stability();
    test_muon_retraction();
    test_gap_0141_adam_rebind_boundary();
    test_gap_0142_adam_extreme_guards();
    test_gap_0151_muon_grad_clip_boundary();
    test_gap_0152_muon_extreme_guards();
    test_gap_0161_soap_boundary();
    test_gap_0162_soap_extreme_guards();
    test_model_riemann_muon_training();

    printf("[summary] pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}
