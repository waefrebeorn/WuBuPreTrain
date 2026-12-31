#include "wubu_curv_router.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;
static double g_worst_rel = 0.0;

#define CHECK(cond, msg, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; printf("FAIL: " msg "\n", ##__VA_ARGS__); } \
} while (0)

static uint64_t rng_state = 0x123456789abcdefULL;
static double rnd(void)
{
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

static double loss_fn(const WuBuCurvRouterCfg *cfg,
                      const float *x, const float *r, const float *params,
                      const float *dout, size_t T, size_t D, size_t H,
                      float *out, uint8_t *sel, WuBuCurvRouterStats *st,
                      double bal_coef)
{
    wubu_curv_router_forward(cfg, x, r, params, T, D, H, out, sel, st);
    double l = 0.0;
    for (size_t i = 0; i < T * D; i++) l += (double)dout[i] * (double)out[i];
    if (bal_coef > 0.0) l += bal_coef * st->balance_loss;
    return l;
}

static double fd_check(const WuBuCurvRouterCfg *cfg,
                       float *x, float *r, float *params, const float *dout,
                       size_t T, size_t D, size_t H, double bal_coef,
                       float *dx, float *dr, double *dparams,
                       int mode)
{
    (void)wubu_curv_router_backward(cfg, x, r, params, dout, T, D, H, bal_coef,
                                    dx, dr, dparams);
    float *out = calloc(T * D, sizeof(float));
    uint8_t *sel = calloc(T, 1);
    WuBuCurvRouterStats st;
    double worst = 0.0;
    const size_t dsz = wubu_curv_router_param_count(D);
    const double h = (mode == 2) ? 2e-3 : 1e-3;
    if (mode == 0) { /* x */
        for (size_t i = 0; i < T * D; i++) {
            double orig = x[i];
            x[i] = (float)(orig + h);
            double lp = loss_fn(cfg, x, r, params, dout, T, D, H, out, sel, &st, bal_coef);
            x[i] = (float)(orig - h);
            double lm = loss_fn(cfg, x, r, params, dout, T, D, H, out, sel, &st, bal_coef);
            x[i] = (float)orig;
            double num = (lp - lm) / (2.0 * h);
            double ana = (double)dx[i];
            double den = fabs(num) + fabs(ana) + 1e-3;
            double rel = fabs(num - ana) / den;
            if (rel > worst) worst = rel;
        }
    } else if (mode == 1) { /* r */
        for (size_t i = 0; i < T * D; i++) dr[i] = 0.0f;
        (void)wubu_curv_router_backward(cfg, x, r, params, dout, T, D, H, bal_coef,
                                        dx, dr, dparams);
        double dscale = 0.0;
        for (size_t i = 0; i < T * D; i++)
            if (fabs((double)dr[i]) > dscale) dscale = fabs((double)dr[i]);
        if (dscale < 1e-6) dscale = 1e-6;
        for (size_t i = 0; i < T * D; i++) {
            double orig = r[i];
            r[i] = (float)(orig + h);
            double lp = loss_fn(cfg, x, r, params, dout, T, D, H, out, sel, &st, bal_coef);
            r[i] = (float)(orig - h);
            double lm = loss_fn(cfg, x, r, params, dout, T, D, H, out, sel, &st, bal_coef);
            r[i] = (float)orig;
            double num = (lp - lm) / (2.0 * h);
            double ana = (double)dr[i];
            double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 0.02 * dscale);
            if (rel > worst) worst = rel;
        }
    } else { /* params */
        double *dp2 = calloc(dsz, sizeof(double));
        (void)wubu_curv_router_backward(cfg, x, r, params, dout, T, D, H, bal_coef,
                                        dx, dr, dp2);
        double scale = 0.0;
        for (size_t i = 0; i < dsz; i++)
            if (fabs(dp2[i]) > scale) scale = fabs(dp2[i]);
        if (scale < 1e-6) scale = 1e-6;
        for (size_t i = 0; i < dsz; i++) {
            double orig = params[i];
            params[i] = (float)(orig + h);
            double lp = loss_fn(cfg, x, r, params, dout, T, D, H, out, sel, &st, bal_coef);
            params[i] = (float)(orig - h);
            double lm = loss_fn(cfg, x, r, params, dout, T, D, H, out, sel, &st, bal_coef);
            params[i] = (float)orig;
            double num = (lp - lm) / (2.0 * h);
            double ana = dp2[i];
            double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 0.02 * scale);
            if (rel > worst) worst = rel;
        }
        free(dp2);
    }
    free(out); free(sel);
    return worst;
}

static void run_fd_case(uint32_t topk)
{
    const size_t T = 5, D = 12, H = 3;
    WuBuCurvRouterCfg cfg = {topk, 0.5, 1e-3, 1e-12};
    float *x = calloc(T * D, sizeof(float));
    float *r = calloc(T * D, sizeof(float));
    float *dout = calloc(T * D, sizeof(float));
    float *dx = calloc(T * D, sizeof(float));
    float *dr = calloc(T * D, sizeof(float));
    float *out = calloc(T * D, sizeof(float));
    uint8_t *sel = calloc(T, 1);
    const size_t n = wubu_curv_router_param_count(D);
    float *params = calloc(n, sizeof(float));
    double *dparams = calloc(n, sizeof(double));
    WuBuCurvRouterStats st;

    for (size_t i = 0; i < T * D; i++) {
        x[i] = (float)(0.8 * rnd());
        dout[i] = (float)rnd();
    }
    wubu_curv_router_init(params, D, 7u, 0.05, cfg.curv_max, cfg.curv_lo);
    /* enable the branch correction so every parameter path is exercised */
    params[3 * D + 7] = (float)atanh(0.8);
    params[3 * D + 6] = (float)atanh(0.2);
    /* well separated router directions: each token selects a distinct branch */
    for (size_t i = 0; i < 3 * D; i++) params[i] = 0.0f;
    params[0 * D + 0] = 1.0f;
    params[1 * D + 1] = 1.0f;
    params[2 * D + 0] = -1.0f;
    params[2 * D + 1] = -1.0f;
    for (size_t i = 0; i < 3u; i++) params[3 * D + i] = 0.0f;
    const double rpat[6][2] = {{0.9, 0.05}, {0.05, 0.9}, {-0.9, -0.5},
                               {0.8, 0.22}, {0.2, 0.8}, {-0.6, -0.2}};
    for (size_t t = 0; t < T; t++) {
        r[t * D + 0] = (float)rpat[t][0];
        r[t * D + 1] = (float)rpat[t][1];
        for (size_t j = 2; j < D; j++) r[t * D + j] = (float)(0.05 * rnd());
    }

    double w_x = fd_check(&cfg, x, r, params, dout, T, D, H, 0.0, dx, dr, dparams, 0);
    double w_r = fd_check(&cfg, x, r, params, dout, T, D, H, 0.0, dx, dr, dparams, 1);
    memset(dparams, 0, n * sizeof(double));
    double w_p = fd_check(&cfg, x, r, params, dout, T, D, H, 0.0, dx, dr, dparams, 2);
    memset(dparams, 0, n * sizeof(double));
    double w_b = fd_check(&cfg, x, r, params, dout, T, D, H, 0.25, dx, dr, dparams, 2);
    double w_br = fd_check(&cfg, x, r, params, dout, T, D, H, 0.25, dx, dr, dparams, 1);
    {
        float *zd = calloc(T * D, sizeof(float));
        double w_bo = fd_check(&cfg, x, r, params, zd, T, D, H, 1.0, dx, dr, dparams, 1);
        printf("  balance-only r fd rel=%.3e\n", w_bo);
        CHECK(w_bo < 5e-3, "topk=%u balance-only r fd rel %.3e", topk, w_bo);
        free(zd);
    }

    printf("topk=%u fd_rel dx=%.3e dr=%.3e params=%.3e bal_params=%.3e bal_r=%.3e\n",
           topk, w_x, w_r, w_p, w_b, w_br);
    double worst = w_x;
    if (w_r > worst) worst = w_r;
    if (w_p > worst) worst = w_p;
    if (w_b > worst) worst = w_b;
    if (w_br > worst) worst = w_br;
    if (worst > g_worst_rel) g_worst_rel = worst;
    CHECK(w_x < 5e-3, "topk=%u dx fd rel %.3e", topk, w_x);
    CHECK(w_r < 5e-3, "topk=%u dr fd rel %.3e", topk, w_r);
    CHECK(w_p < 2e-2, "topk=%u params fd rel %.3e", topk, w_p);
    CHECK(w_b < 2e-2, "topk=%u balance params fd rel %.3e", topk, w_b);
    CHECK(w_br < 2e-2, "topk=%u balance r fd rel %.3e", topk, w_br);

    /* init parity: gain=0, alpha=1 must reproduce the dense residual */
    float *p0 = calloc(n, sizeof(float));
    wubu_curv_router_init(p0, D, 11u, 0.05, cfg.curv_max, cfg.curv_lo);
    wubu_curv_router_forward(&cfg, x, r, p0, T, D, H, out, sel, &st);
    double maxdiff = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)out[i] - (double)x[i]);
        if (d > maxdiff) maxdiff = d;
    }
    CHECK(maxdiff == 0.0, "topk=%u init parity %.3e", topk, maxdiff);

    /* statistics sanity */
    double load_sum = st.load[0] + st.load[1] + st.load[2];
    double prob_sum = st.mean_prob[0] + st.mean_prob[1] + st.mean_prob[2];
    CHECK(fabs(load_sum - 1.0) < 1e-12, "load sum %.6f", load_sum);
    CHECK(fabs(prob_sum - 1.0) < 1e-12, "prob sum %.6f", prob_sum);
    CHECK(st.max_bn2 < 1.0 + 1e-6, "max_bn2 %.6f", st.max_bn2);
    CHECK(wubu_curv_router_param_count(D) == 3 * D + 8, "param count");
    CHECK(wubu_curv_router_pad_rows(D) * D >= 3 * D + 8, "pad rows cover params");
    CHECK(wubu_curv_router_pad_rows(D) <= 4, "pad rows <= 4");

    free(p0); free(x); free(r); free(dout); free(dx); free(dr); free(out);
    free(sel); free(params); free(dparams);
}

static void run_balance_training(void)
{
    const size_t T = 64, D = 16, H = 4;
    WuBuCurvRouterCfg cfg = {1u, 0.5, 1e-3, 1e-12};
    const size_t n = wubu_curv_router_param_count(D);
    float *x = calloc(T * D, sizeof(float));
    float *r = calloc(T * D, sizeof(float));
    float *out = calloc(T * D, sizeof(float));
    float *dout = calloc(T * D, sizeof(float));
    float *dx = calloc(T * D, sizeof(float));
    float *dr = calloc(T * D, sizeof(float));
    float *params = calloc(n, sizeof(float));
    double *dparams = calloc(n, sizeof(double));
    uint8_t *sel = calloc(T, 1);
    WuBuCurvRouterStats st;

    for (size_t i = 0; i < T * D; i++) {
        x[i] = (float)(0.3 * rnd());
        r[i] = (float)(0.5 * rnd());
    }
    wubu_curv_router_init(params, D, 3u, 0.05, cfg.curv_max, cfg.curv_lo);
    /* force a pathological router that always picks branch 0 */
    for (size_t j = 0; j < D; j++) {
        params[0 * D + j] = (float)(j == 0 ? 2.0 : 0.0);
        params[1 * D + j] = 0.0f;
        params[2 * D + j] = 0.0f;
    }
    for (size_t i = 0; i < T; i++) r[i * D] = 1.0f;

    wubu_curv_router_forward(&cfg, x, r, params, T, D, H, out, sel, &st);
    double load_before = st.load[0];
    double bal_before = st.balance_loss;
    size_t used_before = (st.load[0] > 0.0) + (st.load[1] > 0.0) + (st.load[2] > 0.0);

    const double lr = 0.5;
    for (int step = 0; step < 400; step++) {
        memset(dparams, 0, n * sizeof(double));
        memset(dr, 0, T * D * sizeof(float));
        (void)wubu_curv_router_backward(&cfg, x, r, params, dout, T, D, H,
                                        1.0, dx, dr, dparams);
        for (size_t i = 0; i < 3 * D + 3; i++)
            params[i] = (float)((double)params[i] - lr * dparams[i]);
    }
    wubu_curv_router_forward(&cfg, x, r, params, T, D, H, out, sel, &st);
    double load_after = st.load[0];
    double bal_after = st.balance_loss;
    size_t used_after = (st.load[0] > 0.0) + (st.load[1] > 0.0) + (st.load[2] > 0.0);
    printf("balance train: load0 %.3f -> %.3f bal %.4f -> %.4f classes %zu -> %zu\n",
           load_before, load_after, bal_before, bal_after, used_before, used_after);
    CHECK(load_after < load_before, "balance load did not drop");
    CHECK(bal_after < bal_before, "balance loss did not drop");
    CHECK(used_after >= 2, "router collapsed to one class");

    free(x); free(r); free(out); free(dout); free(dx); free(dr);
    free(params); free(dparams); free(sel);
}

int main(void)
{
    run_fd_case(1u);
    run_fd_case(2u);
    run_balance_training();
    printf("max_rel=%.3e\n", g_worst_rel);
    printf("pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
