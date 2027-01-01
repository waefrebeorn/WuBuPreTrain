/*
 * test_wubu_conformal_opt.c -- Deterministic checks for the WuBuMath
 * test_wubu_lrsched.c and test_wubu_hclip.c properties in the live optimizer:
 *   - warmup + cosine schedule from wubu_lr_warmup_cosine
 *   - per-parameter conformal LR damping (origin, half-radius, 0.95-radius)
 *   - boundary-invariant conformal tangent clipping (same Euclidean gradient
 *     at origin and near the boundary ends with Riemannian norm <= max)
 *   - the disabled configuration matches the legacy AdamW path bit-for-bit.
 */
#include "wubu_riemann_opt.h"
#include "wubu_model.h"
#include "wubu_opt.h"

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

static void test_lr_schedule(void)
{
    const int tw = 100, tt = 1000;
    const double emax = 0.01, emin = 0.0001;
    double l0 = wubu_lr_warmup_cosine(0, tw, tt, emax, emin);
    double l50 = wubu_lr_warmup_cosine(50, tw, tt, emax, emin);
    double l100 = wubu_lr_warmup_cosine(tw, tw, tt, emax, emin);
    CHECK(l0 > 0.0 && l0 < emax, "warmup step 0 is below lr_max");
    CHECK(l50 > l0 && l50 < l100, "warmup ramps toward lr_max");
    CHECK(fabs(l100 - emax) < 1e-6, "warmup reaches lr_max at T_warmup");

    double prev = emax;
    int mono = 1;
    for (int t = tw; t <= tt; t += 50) {
        double l = wubu_lr_warmup_cosine(t, tw, tt, emax, emin);
        if (l > prev + 1e-7) mono = 0;
        prev = l;
    }
    CHECK(mono, "cosine decay is monotone after warmup");
    CHECK(wubu_lr_warmup_cosine(tt, tw, tt, emax, emin) <= emin + 1e-9,
          "cosine decays to lr_min");
}

static void test_conformal_lr_scale(void)
{
    const double c = 1.0;
    const double r_half = 0.5 / sqrt(c);
    const double r_near = 0.95 / sqrt(c);
    const double exp1 = 1.0;
    const double exp2 = 2.0;

    CHECK(fabs(wubu_riem_conformal_lr_scale(c, 0.0, exp1) - 1.0) < 1e-12,
          "origin conformal LR scale is 1 (normalized at lambda(0))");
    double half1 = wubu_riem_conformal_lr_scale(c, r_half, exp1);
    double near1 = wubu_riem_conformal_lr_scale(c, r_near, exp1);
    CHECK(fabs(half1 - 0.75) < 1e-12, "half-radius scale is 1-0.25");
    CHECK(fabs(near1 - 0.0975) < 1e-12, "0.95-radius scale is 1-0.9025");
    CHECK(near1 < half1 && half1 < 1.0,
          "boundary point gets strictly smaller LR than origin and half-radius");
    double half2 = wubu_riem_conformal_lr_scale(c, r_half, exp2);
    double near2 = wubu_riem_conformal_lr_scale(c, r_near, exp2);
    CHECK(fabs(half2 - 0.75 * 0.75) < 1e-12, "exponent 2 squares the scale");
    CHECK(near2 < near1 && half2 < half1, "larger exponent damps more");
    CHECK(wubu_riem_conformal_lr_scale(c, 0.0, 0.0) == 1.0,
          "exponent 0 disables the scale");

    /* Combined with the scheduled LR: origin keeps the schedule, the
     * boundary point gets a strictly smaller effective LR at the same step. */
    double sched = wubu_lr_warmup_cosine(500, 100, 1000, 0.01, 0.0001);
    double lr_origin = sched * wubu_riem_conformal_lr_scale(c, 0.0, exp1);
    double lr_near = sched * wubu_riem_conformal_lr_scale(c, r_near, exp1);
    CHECK(fabs(lr_origin - sched) < 1e-15, "origin effective LR equals schedule");
    CHECK(lr_near < lr_origin, "boundary effective LR is damped");
}

static void test_boundary_invariant_clip(void)
{
    const double c = 1.0;
    const size_t d = 8u;
    const double max_norm = 1.0;
    const double radii[3] = {0.0, 0.5, 0.95};

    /* Per-coordinate (1-D ball) clip: same Euclidean gradient at origin,
     * half-radius and 0.95-radius ends with Riemannian norm <= max. */
    for (int k = 0; k < 3; k++) {
        double x = radii[k] / sqrt(c);
        double g = 10.0;
        double worst = wubu_riem_clip_tangent_coords(c, &x, &g, 1u, max_norm);
        double lam = 2.0 / (1.0 - c * radii[k] * radii[k]);
        double rn = fabs(g) / lam;
        CHECK(rn <= max_norm + 1e-9,
              "per-coord post-clip Riemannian norm is <= max_tangent_norm");
        CHECK(worst <= max_norm + 1e-9, "returned worst norm is bounded");
        if (radii[k] == 0.0)
            CHECK(fabs(g - 2.0 * max_norm) < 1e-9,
                  "origin gradient is clipped to |g| = max*lambda(0)");
        if (radii[k] == 0.5)
            CHECK(fabs(rn - max_norm) < 1e-9,
                  "half-radius gradient is clipped to the bound");
        if (radii[k] == 0.95)
            CHECK(fabs(g - 10.0) < 1e-12,
                  "boundary gradient needs no clip (|g|/lambda <= max)");
    }

    /* Vector-level property mirroring WuBuMath test_wubu_hclip.c: the same
     * Euclidean gradient vector evaluated at a point of radius 0, 0.5 or 0.95
     * is clipped inside the same Riemannian norm bound. */
    for (int k = 0; k < 3; k++) {
        double x[d], g[d];
        for (size_t i = 0; i < d; i++) {
            x[i] = (radii[k] / sqrt(c)) / sqrt((double)d);
            g[i] = 10.0;
        }
        double post = wubu_riem_clip_tangent(c, x, g, d, max_norm);
        CHECK(post <= max_norm + 1e-9,
              "vector tangent clip leaves Riemannian norm <= max");
        double lam = 2.0 / (1.0 - c * radii[k] * radii[k]);
        double gn = 0.0;
        for (size_t i = 0; i < d; i++) gn += g[i] * g[i];
        gn = sqrt(gn) * lam;
        CHECK(gn <= max_norm + 1e-9,
              "vector clip invariant holds in Riemannian coordinates");
    }
}

static void tiny_model_params(WuBuModel *m, size_t idx, double x)
{
    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (m->opt_m) memset(m->opt_m, 0, m->n_params * sizeof(float));
    if (m->opt_v) memset(m->opt_v, 0, m->n_params * sizeof(float));
    memset(m->params, 0, m->n_params * sizeof(float));
    m->params[idx] = (float)x;
    m->step = 1u;
}

static void test_out_of_ball_floor(void)
{
    const double c = 0.05;
    const double floor = 0.05;
    CHECK(fabs(wubu_riem_conformal_lr_scale_min(c, 10.0, 1.0, floor) - floor)
              < 1e-12,
          "out-of-ball conformal factor clamps to the configured floor");

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    cfg.riem_embed_adam = 0u;
    cfg.euclidean_mode = 0u;
    WuBuModel m0, mo;
    CHECK(wubu_init(&m0, &cfg, 17u) == 0, "model init floor origin");
    CHECK(wubu_init(&mo, &cfg, 17u) == 0, "model init floor outside ball");
    if (g_fail > 0) return;

    const size_t idx = m0.off_emb + 5u;
    tiny_model_params(&m0, idx, 0.0);
    tiny_model_params(&mo, idx, 10.0); /* outside ball: 10 > sqrt(1/c) */
    double *grad = (double *)calloc(m0.n_params, sizeof(double));
    if (!grad) { g_fail++; return; }
    grad[idx] = 0.1;
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    ac.weight_decay = 0.0;
    ac.conformal_lr_floor = floor;

    wubu_model_adamw_update_conformal(&m0, grad, 0.01, 1.0, &ac, false, false,
                                      1.0, 1.0, false, 1.0, 100.0);
    wubu_model_adamw_update_conformal(&mo, grad, 0.01, 1.0, &ac, false, false,
                                      1.0, 1.0, false, 1.0, 100.0);
    double d0 = (double)m0.params[idx] - 0.0;
    double d_out = (double)mo.params[idx] - 10.0;
    CHECK(d_out < 0.0, "out-of-ball parameter still moves (not frozen)");
    CHECK(fabs(d_out / d0 - floor) < 1e-3,
          "out-of-ball update uses the configured LR floor");
    free(grad);
    wubu_free(&m0);
    wubu_free(&mo);
}

static void test_live_cpu_update_path(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    /* The AdamW-segment conformal terms; RiemAdam rows use their own
     * metric-aware retraction path. */
    cfg.riem_embed_adam = 0u;
    cfg.euclidean_mode = 0u;
    double c = (cfg.c_min_base > 0.0f) ? (double)cfg.c_min_base : 0.05;
    WuBuModel m0, mh, mn;
    CHECK(wubu_init(&m0, &cfg, 17u) == 0, "model init origin");
    CHECK(wubu_init(&mh, &cfg, 17u) == 0, "model init half-radius");
    CHECK(wubu_init(&mn, &cfg, 17u) == 0, "model init 0.95-radius");
    if (g_fail > 0) return;

    const size_t idx = m0.off_emb + 5u;
    const double r_half = 0.5 / sqrt(c);
    const double r_near = 0.95 / sqrt(c);
    tiny_model_params(&m0, idx, 0.0);
    tiny_model_params(&mh, idx, r_half);
    tiny_model_params(&mn, idx, r_near);

    double *grad = (double *)calloc(m0.n_params, sizeof(double));
    if (!grad) { g_fail++; return; }
    grad[idx] = 0.1;
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    ac.weight_decay = 0.0;
    const double lr = 0.01;
    const double exp = 1.0;
    const double big_max = 100.0;

    wubu_model_adamw_update_conformal(&m0, grad, lr, 1.0, &ac, false, false,
                                      1.0, 1.0, false, exp, big_max);
    wubu_model_adamw_update_conformal(&mh, grad, lr, 1.0, &ac, false, false,
                                      1.0, 1.0, false, exp, big_max);
    wubu_model_adamw_update_conformal(&mn, grad, lr, 1.0, &ac, false, false,
                                      1.0, 1.0, false, exp, big_max);

    double d0 = (double)m0.params[idx] - 0.0;
    double dh = (double)mh.params[idx] - r_half;
    double dn = (double)mn.params[idx] - r_near;
    double f_half = wubu_riem_conformal_lr_scale_min(c, r_half, exp, 0.0);
    double f_near = wubu_riem_conformal_lr_scale_min(c, r_near, exp, 0.0);
    CHECK(d0 < 0.0, "origin parameter moves opposite the gradient");
    CHECK(fabs(dh / d0 - f_half) < 1e-3,
          "live half-radius update matches the library conformal factor");
    CHECK(fabs(dn / d0 - f_near) < 1e-3,
          "live 0.95-radius update matches the library conformal factor");

    /* Boundary-invariant clip in the live update path: opt_m holds
     * (1-beta1) * g_clipped, so the clipped Euclidean gradient can be
     * recovered and its Riemannian norm checked at every radius. */
    WuBuModel mc0, mcn;
    CHECK(wubu_init(&mc0, &cfg, 17u) == 0, "model init clip origin");
    CHECK(wubu_init(&mcn, &cfg, 17u) == 0, "model init clip near");
    if (g_fail == 0) {
        tiny_model_params(&mc0, idx, 0.0);
        tiny_model_params(&mcn, idx, r_near);
        double *bhuge = (double *)calloc(m0.n_params, sizeof(double));
        if (bhuge) {
            bhuge[idx] = 10.0;
            const double max_tn = 1.0;
            wubu_model_adamw_update_conformal(&mc0, bhuge, 0.0, 1.0, &ac, false,
                                              false, 1.0, 1.0, false, 0.0, max_tn);
            wubu_model_adamw_update_conformal(&mcn, bhuge, 0.0, 1.0, &ac, false,
                                              false, 1.0, 1.0, false, 0.0, max_tn);
            double g_clip0 = (double)mc0.opt_m[idx] / (1.0 - ac.beta1);
            double g_clipn = (double)mcn.opt_m[idx] / (1.0 - ac.beta1);
            double rn0 = fabs(g_clip0) * (1.0 - 0.0) * 0.5;
            double rnn = fabs(g_clipn) * (1.0 - c * r_near * r_near) * 0.5;
            CHECK(rn0 <= max_tn + 1e-6, "live origin clipped grad satisfies bound");
            CHECK(rnn <= max_tn + 1e-6, "live boundary grad satisfies bound");
            CHECK(fabs(g_clip0 - 2.0 * max_tn) < 1e-3,
                  "origin gradient clipped to max*lambda(0)");
            free(bhuge);
        } else {
            g_fail++;
        }
    }

    /* Disabled conformal terms reproduce the legacy update bit-for-bit. */
    WuBuModel ma, mb;
    CHECK(wubu_init(&ma, &cfg, 17u) == 0, "model init legacy A");
    CHECK(wubu_init(&mb, &cfg, 17u) == 0, "model init legacy B");
    if (g_fail == 0) {
        tiny_model_params(&ma, idx, 0.25);
        tiny_model_params(&mb, idx, 0.25);
        double gsmall = 0.05;
        double *g2 = (double *)calloc(ma.n_params, sizeof(double));
        if (g2) {
            g2[idx] = gsmall;
            /* Independent analytic reference for one AdamW step at step=1,
             * embedding segment (no weight decay): m_hat = g, v_hat = g^2,
             * so p_new = p - lr * g / (|g| + eps) = p - lr for g > 0. */
            const double lr_legacy = 1e-3;
            double expect_legacy = 0.25 - lr_legacy;
            wubu_model_adamw_update(&ma, g2, lr_legacy, 1.0, &ac, false, false,
                                    1.0, 1.0, false);
            wubu_model_adamw_update_conformal(&mb, g2, lr_legacy, 1.0, &ac,
                                              false, false, 1.0, 1.0, false,
                                              0.0, 0.0);
            CHECK(fabs((double)ma.params[idx] - expect_legacy) < 1e-6,
                  "legacy update matches the independent AdamW reference");
            CHECK(memcmp(ma.params, mb.params, ma.n_params * sizeof(float)) == 0,
                  "disabled conformal terms leave the legacy update unchanged");
            CHECK(memcmp(ma.opt_m, mb.opt_m, ma.n_params * sizeof(float)) == 0,
                  "disabled conformal terms leave the legacy moments unchanged");
            free(g2);
        } else {
            g_fail++;
        }
    }

    free(grad);
    wubu_free(&m0); wubu_free(&mh); wubu_free(&mn);
    wubu_free(&mc0); wubu_free(&mcn);
    wubu_free(&ma); wubu_free(&mb);
}

int main(void)
{
    printf("=== Conformal LR / Boundary Clip Tests ===\n");
    test_lr_schedule();
    test_conformal_lr_scale();
    test_boundary_invariant_clip();
    test_live_cpu_update_path();
    test_out_of_ball_floor();
    printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);
    printf("METRIC conformal_opt_pass=%d conformal_opt_fail=%d\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
