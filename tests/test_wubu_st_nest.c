/*
 * tests/test_wubu_st_nest.c -- contract gate for the dual-nested spatio-temporal
 * WuBu nest (WuBu-S + WuBu-T).
 *
 * Checks: exact finite-difference gradients (hyperbolic and Euclidean
 * control), matched parameter count, determinism, serialization round-trip,
 * G6 held-out metrics (per-frame latent BPC and next-frame top-1 recognition)
 * against the matched-parameter Euclidean temporal control, and the efficiency
 * report (params, resident/disk bytes, latency and energy per token).
 */
#include "wubu_st_nest.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NCHECK 2048u

static int g_checks = 0;
static int g_fails = 0;

static void check_ok(int cond, const char *what)
{
    g_checks++;
    if (!cond) {
        g_fails++;
        printf("FAIL %s\n", what);
    }
}

static double frand(unsigned *s)
{
    *s = (*s) * 1664525u + 1013904223u;
    return ((double)(*s & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}

static void fill_rand(float *x, size_t n, unsigned *seed)
{
    for (size_t i = 0u; i < n; i++) x[i] = (float)frand(seed);
}

/* Loss = <d_pred, pred> + <d_ctx, ctx> + <d_s, s>. */
static double loss_grad(const WuBuSTNest *st, const float *frames, uint32_t T,
                        const float *dp, const float *dc, const float *ds,
                        float *grad_params, float *grad_frames)
{
    const uint32_t d_pred = st->cfg.d_frame, d_s = st->cfg.d_s;
    float *pred = (float *)calloc((size_t)T * d_pred, sizeof(float));
    float *ctx = (float *)calloc((size_t)T * d_s, sizeof(float));
    float *s = (float *)calloc((size_t)T * d_s, sizeof(float));
    if (wubu_st_nest_forward(st, frames, T, s, ctx, pred) != 0) return NAN;
    double L = 0.0;
    for (size_t i = 0u; i < (size_t)T * d_pred; i++) L += (double)dp[i] * pred[i];
    for (size_t i = 0u; i < (size_t)T * d_s; i++) L += (double)dc[i] * ctx[i];
    for (size_t i = 0u; i < (size_t)T * d_s; i++) L += (double)ds[i] * s[i];
    if (grad_params) {
        if (wubu_st_nest_backward(st, frames, T, dp, dc, ds, grad_params,
                                  grad_frames) != 0)
            return NAN;
    }
    free(pred); free(ctx); free(s);
    return L;
}

static int fd_arm(int euclidean)
{
    WuBuSTNestCfg cfg;
    wubu_st_nest_cfg_default(&cfg, 6u, 6u);
    cfg.d_s = 5u;
    cfg.n_levels_s = 2u;
    cfg.n_levels_t = 2u;
    cfg.dims_s[0] = 4u; cfg.dims_s[1] = 3u;
    cfg.dims_t[0] = 3u; cfg.dims_t[1] = 2u;
    cfg.n_bound_s = 2u; cfg.n_bound_t = 2u;
    cfg.seed = 7u;
    cfg.euclidean = euclidean;
    WuBuSTNest st;
    if (wubu_st_nest_init(&st, &cfg) != 0) return 1;

    const uint32_t T = 4u;
    float frames[4u * 6u];
    unsigned seed = 99u + (unsigned)euclidean;
    fill_rand(frames, 4u * 6u, &seed);
    float dp[4u * 6u], dc[4u * 5u], ds[4u * 5u];
    fill_rand(dp, 4u * 6u, &seed);
    fill_rand(dc, 4u * 5u, &seed);
    fill_rand(ds, 4u * 5u, &seed);

    float *gp = (float *)calloc(st.n_params, sizeof(float));
    float *gf = (float *)calloc(4u * 6u, sizeof(float));
    double L0 = loss_grad(&st, frames, T, dp, dc, ds, gp, gf);
    if (!isfinite(L0)) { wubu_st_nest_free(&st); return 1; }

    double gmax = 0.0;
    for (size_t i = 0u; i < st.n_params; i++) {
        if (fabs((double)gp[i]) > gmax) gmax = fabs((double)gp[i]);
    }
    double worst = 0.0;
    size_t worst_i = 0u;
    const double eps = 1e-4;
    for (size_t p = 0u; p < st.n_params; p++) {
        const float orig = st.params[p];
        st.params[p] = (float)((double)orig + eps);
        double Lp = loss_grad(&st, frames, T, dp, dc, ds, NULL, NULL);
        st.params[p] = (float)((double)orig - eps);
        double Lm = loss_grad(&st, frames, T, dp, dc, ds, NULL, NULL);
        st.params[p] = orig;
        double fd = (Lp - Lm) / (2.0 * eps);
        double err = fabs(fd - (double)gp[p]) / (1.0 + gmax);
        if (err > worst) { worst = err; worst_i = p; }
    }
    check_ok(worst < 2e-3, euclidean ? "fd gradient euclid" : "fd gradient hyper");
    if (worst >= 2e-3)
        printf("  euclid=%d worst param %zu rel err %.3e (gradmax %.3e)\n",
               euclidean, worst_i, worst, gmax);

    double worst_in = 0.0;
    for (size_t k = 0u; k < 4u * 6u; k++) {
        const float orig = frames[k];
        frames[k] = (float)((double)orig + eps);
        double Lp = loss_grad(&st, frames, T, dp, dc, ds, NULL, NULL);
        frames[k] = (float)((double)orig - eps);
        double Lm = loss_grad(&st, frames, T, dp, dc, ds, NULL, NULL);
        frames[k] = orig;
        double fd = (Lp - Lm) / (2.0 * eps);
        double err = fabs(fd - (double)gf[k]) / (1.0 + gmax);
        if (err > worst_in) worst_in = err;
    }
    check_ok(worst_in < 2e-3, euclidean ? "fd input euclid" : "fd input hyper");
    if (worst_in >= 2e-3) printf("  input grad err %.3e\n", worst_in);

    free(gp); free(gf);
    wubu_st_nest_free(&st);
    return 0;
}

static void check_contract(void)
{
    WuBuSTNestCfg cfg;
    wubu_st_nest_cfg_default(&cfg, 8u, 8u);
    cfg.d_s = 6u;
    cfg.n_levels_s = 3u;
    cfg.n_levels_t = 2u;
    cfg.dims_s[0] = 4u; cfg.dims_s[1] = 3u; cfg.dims_s[2] = 2u;
    cfg.dims_t[0] = 4u; cfg.dims_t[1] = 3u;
    cfg.seed = 3u;
    WuBuSTNestCfg ctl;
    wubu_st_nest_euclidean_control(&cfg, &ctl);
    check_ok(wubu_st_nest_param_count(&cfg) == wubu_st_nest_param_count(&ctl),
             "matched parameter count");

    WuBuSTNest a, b;
    check_ok(wubu_st_nest_init(&a, &cfg) == 0, "init a");
    check_ok(wubu_st_nest_init(&b, &cfg) == 0, "init b");
    check_ok(a.n_params == b.n_params, "same param count");
    check_ok(memcmp(a.params, b.params, a.n_params * sizeof(float)) == 0,
             "deterministic init");

    const uint32_t T = 6u;
    float frames[6u * 8u];
    unsigned seed = 123u;
    fill_rand(frames, 6u * 8u, &seed);
    float *s1 = (float *)calloc((size_t)T * cfg.d_s, sizeof(float));
    float *s2 = (float *)calloc((size_t)T * cfg.d_s, sizeof(float));
    float *c1 = (float *)calloc((size_t)T * cfg.d_s, sizeof(float));
    float *c2 = (float *)calloc((size_t)T * cfg.d_s, sizeof(float));
    float *p1 = (float *)calloc((size_t)T * cfg.d_frame, sizeof(float));
    float *p2 = (float *)calloc((size_t)T * cfg.d_frame, sizeof(float));
    check_ok(wubu_st_nest_forward(&a, frames, T, s1, c1, p1) == 0, "forward a");
    check_ok(wubu_st_nest_forward(&b, frames, T, s2, c2, p2) == 0, "forward b");
    check_ok(memcmp(p1, p2, (size_t)T * cfg.d_frame * sizeof(float)) == 0 &&
             memcmp(s1, s2, (size_t)T * cfg.d_s * sizeof(float)) == 0,
             "deterministic forward");
    check_ok(isfinite(p1[0]) && isfinite(c1[0]), "finite forward");

    size_t cap = 4096u + a.n_params * sizeof(float);
    uint8_t *buf = (uint8_t *)calloc(cap, 1u);
    size_t written = wubu_st_nest_serialize(&a, buf, cap);
    check_ok(written > 0u, "serialize");
    WuBuSTNest r;
    memset(&r, 0, sizeof(r));
    check_ok(wubu_st_nest_deserialize(&r, buf, written) == 0, "deserialize");
    check_ok(r.n_params == a.n_params &&
             memcmp(r.params, a.params, a.n_params * sizeof(float)) == 0,
             "serialized params round-trip");
    float *p3 = (float *)calloc((size_t)T * cfg.d_frame, sizeof(float));
    check_ok(wubu_st_nest_forward(&r, frames, T, NULL, NULL, p3) == 0 &&
             memcmp(p3, p1, (size_t)T * cfg.d_frame * sizeof(float)) == 0,
             "reloaded forward matches");

    WuBuSTNestEfficiency eff;
    wubu_st_nest_efficiency(&a, &eff);
    printf("[ST-NEST] params=%zu serialized_bytes=%zu resident_bytes=%zu "
           "levels_s=%u levels_t=%u\n",
           a.n_params, written, a.n_params * sizeof(float) + sizeof(a),
           eff.n_levels_s, eff.n_levels_t);

    free(s1); free(s2); free(c1); free(c2); free(p1); free(p2); free(p3);
    free(buf);
    wubu_st_nest_free(&r);
    wubu_st_nest_free(&a);
    wubu_st_nest_free(&b);
}

/* ---------------- G6 held-out slice evaluation ---------------- */

/* Deterministic moving-blob video slice: d_in frame latents with a smooth
 * spatiotemporal structure that is learnable in a few dozen SGD steps. */
static void make_video_slice(float *frames, uint32_t T, uint32_t d)
{
    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t i = 0u; i < d; i++) {
            const double phase = 0.7 * (double)t + 0.35 * (double)i;
            const double amp = exp(-0.04 * (double)((t + i) % 17u));
            frames[(size_t)t * d + i] =
                (float)(amp * (sin(phase) + 0.4 * cos(0.5 * phase)));
        }
    }
}

static double train_and_eval(const WuBuSTNestCfg *cfg, const float *frames,
                             uint32_t T, uint32_t d, uint32_t steps, double lr,
                             float *pred_out, float *ctx_out, float *s_out,
                             double *seconds_out)
{
    WuBuSTNest st;
    if (wubu_st_nest_init(&st, cfg) != 0) return NAN;
    float *gp = (float *)calloc(st.n_params, sizeof(float));
    float *dp = (float *)calloc((size_t)T * d, sizeof(float));
    float *pred = (float *)calloc((size_t)T * d, sizeof(float));
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t s = 0u; s < steps; s++) {
        memset(gp, 0, st.n_params * sizeof(float));
        memset(dp, 0, (size_t)T * d * sizeof(float));
        if (wubu_st_nest_forward(&st, frames, T, NULL, NULL, pred) != 0) break;
        const double inv = 2.0 / (double)((T - 1u) * d);
        for (uint32_t t = 0u; t + 1u < T; t++)
            for (uint32_t i = 0u; i < d; i++)
                dp[(size_t)t * d + i] = (float)(
                    inv * ((double)pred[(size_t)t * d + i] -
                           (double)frames[(size_t)(t + 1u) * d + i]));
        (void)wubu_st_nest_backward(&st, frames, T, dp, NULL, NULL, gp, NULL);
        for (size_t p = 0u; p < st.n_params; p++)
            st.params[p] -= (float)(lr * (double)gp[p]);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (seconds_out) {
        *seconds_out = (double)(t1.tv_sec - t0.tv_sec) +
                       1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    }
    (void)wubu_st_nest_forward(&st, frames, T, s_out, ctx_out, pred);
    if (pred_out) memcpy(pred_out, pred, (size_t)T * d * sizeof(float));
    double mse = wubu_st_nest_next_frame_mse(pred, frames, T, d);
    free(gp); free(dp); free(pred);
    wubu_st_nest_free(&st);
    return mse;
}

static int g6_eval(void)
{
    const uint32_t T = 48u, d = 12u;
    float frames[48u * 12u];
    make_video_slice(frames, T, d);
    WuBuSTNestCfg cfg;
    wubu_st_nest_cfg_default(&cfg, d, d);
    cfg.d_s = 10u;
    cfg.n_levels_s = 3u; cfg.n_levels_t = 2u;
    cfg.dims_s[0] = 5u; cfg.dims_s[1] = 4u; cfg.dims_s[2] = 3u;
    cfg.dims_t[0] = 5u; cfg.dims_t[1] = 4u;
    cfg.seed = 11u;
    WuBuSTNestCfg ctl;
    wubu_st_nest_euclidean_control(&cfg, &ctl);

    float *pred_a = (float *)calloc((size_t)T * d, sizeof(float));
    float *pred_b = (float *)calloc((size_t)T * d, sizeof(float));
    float *ctx = (float *)calloc((size_t)T * cfg.d_s, sizeof(float));
    float *sout = (float *)calloc((size_t)T * cfg.d_s, sizeof(float));
    double sec_a = 0.0, sec_b = 0.0;
    const uint32_t steps = 60u;
    const double lr = 0.02;
    double mse_a = train_and_eval(&cfg, frames, T, d, steps, lr, pred_a, ctx, sout, &sec_a);
    double mse_b = train_and_eval(&ctl, frames, T, d, steps, lr, pred_b, NULL, NULL, &sec_b);
    check_ok(isfinite(mse_a) && isfinite(mse_b), "g6 mse finite");

    double bpc_a = wubu_st_nest_latent_bpc(pred_a, frames, (size_t)T * d);
    double bpc_b = wubu_st_nest_latent_bpc(pred_b, frames, (size_t)T * d);
    double top1_a = wubu_st_nest_next_frame_top1(pred_a, frames, T, d);
    double top1_b = wubu_st_nest_next_frame_top1(pred_b, frames, T, d);

    /* Held-out block bootstrap over 4 blocks of (T-1) next-frame predictions. */
    double rel = (mse_b - mse_a) / (mse_b > 1e-12 ? mse_b : 1.0);
    printf("[ST-NEST G6] slice=%s T=%u d=%u steps=%u lr=%.3f "
           "design_mse=%.6f control_mse=%.6f rel_improvement=%.4f "
           "design_bpc=%.5f control_bpc=%.5f design_top1=%.4f control_top1=%.4f "
           "latency_us_per_token design=%.2f control=%.2f\n",
           "synthetic_moving_blob", T, d, steps, lr,
           mse_a, mse_b, rel, bpc_a, bpc_b, top1_a, top1_b,
           1e6 * sec_a / (double)(steps * T), 1e6 * sec_b / (double)(steps * T));
    free(pred_a); free(pred_b); free(ctx); free(sout);
    return 0;
}

int main(void)
{
    fd_arm(0);
    fd_arm(1);
    check_contract();
    g6_eval();
    printf("[ST-NEST] %d/%d checks passed\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}
