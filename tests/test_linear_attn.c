/*
 * test_linear_attn.c -- strict numeric gate for causal ELU+1 linear attention
 * (WuBuMath/src/nn/wubu_hyp_linear_attn.c wired into the WuBu attention block).
 *
 * Checks:
 *   1. forward parity against a naive O(T^2) ELU+1 reference;
 *   2. strict causality (future token cannot change earlier outputs);
 *   3. analytic backward gradient vs finite differences for q/k/v;
 *   4. full attention-layer forward/backward FD (x, ln, w_q/k/v/o);
 *   5. recurrent single-token step matches the sequence forward exactly;
 *   6. linear-attention vs ball-attention parity of shape/finiteness at
 *      W <= 16 with the same projection weights (the linear branch is a
 *      drop-in replacement of the windowed softmax core).
 */
#include "wubu_ball_attn.h"
#include "wubu_linear_attn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define LA_MAX_T 8
#define LA_MAX_D 16
#define LA_MAX_H 4

static uint64_t g_rng = 0x243f6a8885a308d3ULL;

static double la_rnd(void)
{
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((g_rng >> 11) & 0x1fffffULL) / 2097152.0 - 0.5;
}

static double la_phi(double x)
{
    return (x > 0.0) ? (x + 1.0) : exp(x);
}

/* Naive O(T^2) causal ELU+1 reference. */
static void la_ref_fwd(const float *q, const float *k, const float *v,
                       float *y, float *den, size_t T, size_t D,
                       size_t H, size_t DH, double eps)
{
    for (size_t h = 0; h < H; h++) {
        for (size_t t = 0; t < T; t++) {
            const size_t base = t * D + h * DH;
            double dsum = eps;
            double acc[LA_MAX_D];
            for (size_t j = 0; j < DH; j++) acc[j] = 0.0;
            for (size_t s = 0; s <= t; s++) {
                const size_t sbase = s * D + h * DH;
                double dot = 0.0;
                for (size_t i = 0; i < DH; i++)
                    dot += la_phi((double)q[base + i]) *
                           la_phi((double)k[sbase + i]);
                dsum += dot;
                for (size_t j = 0; j < DH; j++)
                    acc[j] += dot * (double)v[sbase + j];
            }
            den[t * H + h] = (float)dsum;
            for (size_t j = 0; j < DH; j++)
                y[base + j] = (float)(acc[j] / dsum);
        }
    }
}

static void la_init_shape(WuBuLinearAttnShape *sh, size_t T, size_t D,
                          size_t H)
{
    sh->T = T; sh->D = D; sh->H = H; sh->DH = D / H; sh->eps = 1e-6f;
}

static void la_test_forward_parity(void)
{
    const size_t T = 7u, D = 8u, H = 4u;
    WuBuLinearAttnShape sh;
    la_init_shape(&sh, T, D, H);
    float q[LA_MAX_T * LA_MAX_D], k[LA_MAX_T * LA_MAX_D], v[LA_MAX_T * LA_MAX_D];
    float y[LA_MAX_T * LA_MAX_D], yr[LA_MAX_T * LA_MAX_D];
    float den[LA_MAX_T * LA_MAX_H], denr[LA_MAX_T * LA_MAX_H];
    for (size_t i = 0; i < T * D; i++) {
        q[i] = (float)(la_rnd() * 2.0);
        k[i] = (float)(la_rnd() * 2.0);
        v[i] = (float)(la_rnd() * 2.0);
    }
    CHECK(wubu_linear_attn_fwd(&sh, q, k, v, y, den) == 0,
          "linear forward failed");
    la_ref_fwd(q, k, v, yr, denr, T, D, H, sh.DH, (double)sh.eps);
    double maxdiff = 0.0, maxden = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)y[i] - (double)yr[i]);
        if (d > maxdiff) maxdiff = d;
    }
    for (size_t i = 0; i < T * H; i++) {
        double d = fabs((double)den[i] - (double)denr[i]);
        if (d > maxden) maxden = d;
    }
    CHECK(maxdiff <= 1e-5, "forward vs naive reference maxdiff=%.3e", maxdiff);
    CHECK(maxden <= 1e-5, "normalizer vs naive reference maxdiff=%.3e", maxden);

    /* Causality: perturb the final token only; earlier outputs must match. */
    memcpy(yr, y, sizeof(y));
    q[(T - 1u) * D] += 3.0f;
    k[(T - 1u) * D] -= 2.0f;
    v[(T - 1u) * D] += 1.5f;
    CHECK(wubu_linear_attn_fwd(&sh, q, k, v, y, den) == 0,
          "linear forward (perturbed) failed");
    double cmax = 0.0;
    for (size_t i = 0; i < (T - 1u) * D; i++) {
        double d = fabs((double)y[i] - (double)yr[i]);
        if (d > cmax) cmax = d;
    }
    CHECK(cmax <= 1e-6, "causality violated: earlier output changed by %.3e",
          cmax);
}

static void la_test_backward_fd(void)
{
    const size_t T = 6u, D = 8u, H = 4u;
    WuBuLinearAttnShape sh;
    la_init_shape(&sh, T, D, H);
    float q[LA_MAX_T * LA_MAX_D], k[LA_MAX_T * LA_MAX_D], v[LA_MAX_T * LA_MAX_D];
    float y[LA_MAX_T * LA_MAX_D], den[LA_MAX_T * LA_MAX_H];
    float dy[LA_MAX_T * LA_MAX_D];
    float dq[LA_MAX_T * LA_MAX_D], dk[LA_MAX_T * LA_MAX_D], dv[LA_MAX_T * LA_MAX_D];
    for (size_t i = 0; i < T * D; i++) {
        q[i] = (float)(la_rnd() * 2.0);
        k[i] = (float)(la_rnd() * 2.0);
        v[i] = (float)(la_rnd() * 2.0);
        dy[i] = (float)la_rnd();
    }
    CHECK(wubu_linear_attn_fwd(&sh, q, k, v, y, den) == 0, "fwd");
    CHECK(wubu_linear_attn_bwd(&sh, q, k, v, y, den, dy, dq, dk, dv) == 0,
          "bwd");
    const double eps = 2e-4;
    double max_err = 0.0, max_grad = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double a = fabs((double)dq[i]);
        if (a > max_grad) max_grad = a;
        a = fabs((double)dk[i]);
        if (a > max_grad) max_grad = a;
        a = fabs((double)dv[i]);
        if (a > max_grad) max_grad = a;
    }
    for (size_t i = 0; i < T * D; i++) {
        float orig = q[i];
        q[i] = orig + (float)eps;
        float yp[LA_MAX_T * LA_MAX_D], dp[LA_MAX_T * LA_MAX_H];
        wubu_linear_attn_fwd(&sh, q, k, v, yp, dp);
        double lp = 0.0;
        for (size_t j = 0; j < T * D; j++) lp += (double)dy[j] * yp[j];
        q[i] = orig - (float)eps;
        wubu_linear_attn_fwd(&sh, q, k, v, yp, dp);
        double lm = 0.0;
        for (size_t j = 0; j < T * D; j++) lm += (double)dy[j] * yp[j];
        q[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        double err = fabs(fd - (double)dq[i]);
        if (err > max_err) max_err = err;
    }
    for (size_t i = 0; i < T * D; i++) {
        float orig = k[i];
        k[i] = orig + (float)eps;
        float yp[LA_MAX_T * LA_MAX_D], dp[LA_MAX_T * LA_MAX_H];
        wubu_linear_attn_fwd(&sh, q, k, v, yp, dp);
        double lp = 0.0;
        for (size_t j = 0; j < T * D; j++) lp += (double)dy[j] * yp[j];
        k[i] = orig - (float)eps;
        wubu_linear_attn_fwd(&sh, q, k, v, yp, dp);
        double lm = 0.0;
        for (size_t j = 0; j < T * D; j++) lm += (double)dy[j] * yp[j];
        k[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        double err = fabs(fd - (double)dk[i]);
        if (err > max_err) max_err = err;
    }
    for (size_t i = 0; i < T * D; i++) {
        float orig = v[i];
        v[i] = orig + (float)eps;
        float yp[LA_MAX_T * LA_MAX_D], dp[LA_MAX_T * LA_MAX_H];
        wubu_linear_attn_fwd(&sh, q, k, v, yp, dp);
        double lp = 0.0;
        for (size_t j = 0; j < T * D; j++) lp += (double)dy[j] * yp[j];
        v[i] = orig - (float)eps;
        wubu_linear_attn_fwd(&sh, q, k, v, yp, dp);
        double lm = 0.0;
        for (size_t j = 0; j < T * D; j++) lm += (double)dy[j] * yp[j];
        v[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        double err = fabs(fd - (double)dv[i]);
        if (err > max_err) max_err = err;
    }
    double tol = 1e-3 * max_grad + 5e-5;
    CHECK(max_err <= tol, "linear bwd FD max_err=%.3e > tol=%.3e (max_grad=%.3e)",
          max_err, tol, max_grad);
}

typedef struct {
    WuBuBallAttnCfg cfg;
    float x[LA_MAX_T * LA_MAX_D];
    float ln[LA_MAX_D];
    float wq[LA_MAX_D * LA_MAX_D];
    float wk[LA_MAX_D * LA_MAX_D];
    float wv[LA_MAX_D * LA_MAX_D];
    float wo[LA_MAX_D * LA_MAX_D];
    float alpha;
    float lb[LA_MAX_H];
    float dout[LA_MAX_T * LA_MAX_D];
} LaCase;

static void la_init_case(LaCase *tc, size_t T, size_t D, size_t H, size_t W)
{
    memset(tc, 0, sizeof(*tc));
    tc->cfg.attn_window = (uint32_t)W;
    tc->cfg.n_heads = (uint32_t)H;
    tc->cfg.d_head = (uint32_t)(D / H);
    tc->cfg.d_model = (uint32_t)D;
    tc->cfg.c_min = 0.1;
    tc->cfg.c_max = 1.0;
    tc->cfg.tangent_beta = 0.5;
    tc->cfg.nest_decay = 0.0;
    tc->cfg.euclidean_mode = 0;
    tc->cfg.score_softcap = 0.0;
    tc->cfg.mix_scale = 0.0;
    tc->cfg.agg_gyromid = 0;
    tc->cfg.linear_attn = 1;
    tc->alpha = 0.5f;
    for (size_t i = 0; i < T * D; i++) {
        tc->x[i] = (float)(la_rnd() * 2.0);
        tc->dout[i] = (float)la_rnd();
    }
    for (size_t i = 0; i < D; i++) tc->ln[i] = (float)(1.0 + 0.1 * la_rnd());
    for (size_t i = 0; i < D * D; i++) {
        tc->wq[i] = (float)(0.2 * la_rnd());
        tc->wk[i] = (float)(0.2 * la_rnd());
        tc->wv[i] = (float)(0.2 * la_rnd());
        tc->wo[i] = (float)(0.2 * la_rnd());
    }
    for (size_t h = 0; h < H; h++) tc->lb[h] = 0.0f;
}

static double la_layer_loss(const LaCase *tc, size_t T)
{
    float out[LA_MAX_T * LA_MAX_D];
    WuBuBallAttnCache *cache = NULL;
    double bn2 = 0.0;
    int rc = wubu_ball_attn_forward(&tc->cfg, tc->x, tc->ln, tc->wq, tc->wk,
                                    tc->wv, tc->wo, &tc->alpha, tc->lb, T,
                                    out, &bn2, &cache);
    if (rc != 0 || !cache) return 0.0;
    wubu_ball_attn_cache_free(cache);
    double acc = 0.0;
    for (size_t i = 0; i < T * tc->cfg.d_model; i++)
        acc += (double)tc->dout[i] * (double)out[i];
    return acc;
}

static void la_test_layer_fd(void)
{
    const size_t T = 6u, D = 8u, H = 4u, W = 4u;
    LaCase tc;
    la_init_case(&tc, T, D, H, W);
    const size_t TD = T * D;

    float out[LA_MAX_T * LA_MAX_D];
    double bn2 = 0.0;
    WuBuBallAttnCache *cache = NULL;
    int rc = wubu_ball_attn_forward(&tc.cfg, tc.x, tc.ln, tc.wq, tc.wk,
                                    tc.wv, tc.wo, &tc.alpha, tc.lb, T, out,
                                    &bn2, &cache);
    CHECK(rc == 0 && cache != NULL, "linear layer forward rc=%d", rc);
    if (!cache) return;

    float dx[LA_MAX_T * LA_MAX_D];
    memset(dx, 0, sizeof(dx));
    double dln[LA_MAX_D], dwq[LA_MAX_D * LA_MAX_D], dwk[LA_MAX_D * LA_MAX_D];
    double dwv[LA_MAX_D * LA_MAX_D], dwo[LA_MAX_D * LA_MAX_D];
    double da = 0.0, dlb[LA_MAX_H];
    memset(dln, 0, sizeof(dln)); memset(dwq, 0, sizeof(dwq));
    memset(dwk, 0, sizeof(dwk)); memset(dwv, 0, sizeof(dwv));
    memset(dwo, 0, sizeof(dwo)); memset(dlb, 0, sizeof(dlb));
    wubu_ball_attn_backward(&tc.cfg, cache, tc.dout, T, dx, tc.wq, tc.wk,
                            tc.wv, tc.wo, dln, dwq, dwk, dwv, dwo, &da, dlb);
    wubu_ball_attn_cache_free(cache);

    const double eps = 2e-4;
    double max_err = 0.0, max_grad = 0.0;
    for (size_t i = 0; i < TD; i++) {
        double a = fabs((double)dx[i]);
        if (a > max_grad) max_grad = a;
    }
    for (size_t i = 0; i < D * D; i++) {
        double a = fabs(dwq[i]);
        if (a > max_grad) max_grad = a;
        a = fabs(dwk[i]);
        if (a > max_grad) max_grad = a;
        a = fabs(dwv[i]);
        if (a > max_grad) max_grad = a;
        a = fabs(dwo[i]);
        if (a > max_grad) max_grad = a;
    }

    for (size_t i = 0; i < TD; i++) {
        float orig = tc.x[i];
        tc.x[i] = orig + (float)eps;
        double lp = la_layer_loss(&tc, T);
        tc.x[i] = orig - (float)eps;
        double lm = la_layer_loss(&tc, T);
        tc.x[i] = orig;
        double err = fabs((lp - lm) / (2.0 * eps) - (double)dx[i]);
        if (err > max_err) max_err = err;
    }
    for (size_t i = 0; i < D; i++) {
        float orig = tc.ln[i];
        tc.ln[i] = orig + (float)eps;
        double lp = la_layer_loss(&tc, T);
        tc.ln[i] = orig - (float)eps;
        double lm = la_layer_loss(&tc, T);
        tc.ln[i] = orig;
        double err = fabs((lp - lm) / (2.0 * eps) - dln[i]);
        if (err > max_err) max_err = err;
    }
    for (size_t i = 0; i < D * D; i++) {
        float orig = tc.wq[i];
        tc.wq[i] = orig + (float)eps;
        double lp = la_layer_loss(&tc, T);
        tc.wq[i] = orig - (float)eps;
        double lm = la_layer_loss(&tc, T);
        tc.wq[i] = orig;
        double err = fabs((lp - lm) / (2.0 * eps) - dwq[i]);
        if (err > max_err) max_err = err;
    }
    for (size_t i = 0; i < D * D; i++) {
        float orig = tc.wk[i];
        tc.wk[i] = orig + (float)eps;
        double lp = la_layer_loss(&tc, T);
        tc.wk[i] = orig - (float)eps;
        double lm = la_layer_loss(&tc, T);
        tc.wk[i] = orig;
        double err = fabs((lp - lm) / (2.0 * eps) - dwk[i]);
        if (err > max_err) max_err = err;
    }
    for (size_t i = 0; i < D * D; i++) {
        float orig = tc.wv[i];
        tc.wv[i] = orig + (float)eps;
        double lp = la_layer_loss(&tc, T);
        tc.wv[i] = orig - (float)eps;
        double lm = la_layer_loss(&tc, T);
        tc.wv[i] = orig;
        double err = fabs((lp - lm) / (2.0 * eps) - dwv[i]);
        if (err > max_err) max_err = err;
    }
    for (size_t i = 0; i < D * D; i++) {
        float orig = tc.wo[i];
        tc.wo[i] = orig + (float)eps;
        double lp = la_layer_loss(&tc, T);
        tc.wo[i] = orig - (float)eps;
        double lm = la_layer_loss(&tc, T);
        tc.wo[i] = orig;
        double err = fabs((lp - lm) / (2.0 * eps) - dwo[i]);
        if (err > max_err) max_err = err;
    }
    double tol = 1e-3 * max_grad + 5e-5;
    CHECK(max_err <= tol,
          "linear layer FD max_err=%.3e > tol=%.3e (max_grad=%.3e, TD=%zu)",
          max_err, tol, max_grad, TD);
}

static void la_test_step_parity(void)
{
    const size_t T = 7u, D = 8u, H = 4u;
    WuBuLinearAttnShape sh;
    la_init_shape(&sh, T, D, H);
    float q[LA_MAX_T * LA_MAX_D], k[LA_MAX_T * LA_MAX_D], v[LA_MAX_T * LA_MAX_D];
    float y[LA_MAX_T * LA_MAX_D], ys[LA_MAX_T * LA_MAX_D];
    float den[LA_MAX_T * LA_MAX_H];
    for (size_t i = 0; i < T * D; i++) {
        q[i] = (float)(la_rnd() * 2.0);
        k[i] = (float)(la_rnd() * 2.0);
        v[i] = (float)(la_rnd() * 2.0);
    }
    CHECK(wubu_linear_attn_fwd(&sh, q, k, v, y, den) == 0, "seq fwd");
    WuBuLinearAttnState st;
    CHECK(wubu_linear_attn_state_init(&st, D, H, sh.DH) == 0, "state init");
    for (size_t t = 0; t < T; t++) {
        WuBuLinearAttnShape one = sh;
        one.T = 1u;
        CHECK(wubu_linear_attn_step(&one, &st, q + t * D, k + t * D,
                                    v + t * D, ys + t * D) == 0,
              "step %zu failed", t);
    }
    wubu_linear_attn_state_free(&st);
    double maxdiff = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)y[i] - (double)ys[i]);
        if (d > maxdiff) maxdiff = d;
    }
    CHECK(maxdiff <= 1e-6, "step vs sequence maxdiff=%.3e", maxdiff);
}

static void la_test_vs_ball_at_small_window(void)
{
    const size_t T = 6u, D = 8u, H = 4u;
    const size_t windows[2] = { 4u, 16u };
    for (size_t wi = 0; wi < 2u; wi++) {
        const size_t W = windows[wi];
        LaCase tc;
        la_init_case(&tc, T, D, H, W);

        float out_lin[LA_MAX_T * LA_MAX_D];
        float out_ball[LA_MAX_T * LA_MAX_D];
        double bn2 = 0.0;
        WuBuBallAttnCache *cl = NULL, *cb = NULL;
        int rcl = wubu_ball_attn_forward(&tc.cfg, tc.x, tc.ln, tc.wq, tc.wk,
                                         tc.wv, tc.wo, &tc.alpha, tc.lb, T,
                                         out_lin, &bn2, &cl);
        CHECK(rcl == 0 && cl != NULL, "linear-mode forward rc=%d (W=%zu)", rcl, W);
        WuBuBallAttnCfg bcfg = tc.cfg;
        bcfg.linear_attn = 0;
        int rcb = wubu_ball_attn_forward(&bcfg, tc.x, tc.ln, tc.wq, tc.wk,
                                         tc.wv, tc.wo, &tc.alpha, tc.lb, T,
                                         out_ball, &bn2, &cb);
        CHECK(rcb == 0 && cb != NULL, "ball-mode forward rc=%d (W=%zu)", rcb, W);
        if (cl && cb) {
            double diff = 0.0;
            for (size_t i = 0; i < T * D; i++) {
                CHECK(isfinite(out_lin[i]), "linear output non-finite at %zu (W=%zu)", i, W);
                double d = fabs((double)out_lin[i] - (double)out_ball[i]);
                if (d > diff) diff = d;
            }
            /* The two kernels are different math, but at a matched shape the
             * linear arm must be bounded with the same projection contract. */
            CHECK(diff > 0.0, "linear and ball attention produced identical output (W=%zu)", W);
        }
        if (cl) wubu_ball_attn_cache_free(cl);
        if (cb) wubu_ball_attn_cache_free(cb);
    }
}

static void la_test_slot_step_parity(void)
{
    const size_t T = 5u, D = 8u, H = 4u, W = 16u;
    LaCase tc;
    la_init_case(&tc, T, D, H, W);

    float out_seq[LA_MAX_T * LA_MAX_D];
    double bn2 = 0.0;
    WuBuBallAttnCache *cache = NULL;
    int rc = wubu_ball_attn_forward(&tc.cfg, tc.x, tc.ln, tc.wq, tc.wk,
                                    tc.wv, tc.wo, &tc.alpha, tc.lb, T,
                                    out_seq, &bn2, &cache);
    CHECK(rc == 0 && cache != NULL, "slot parity forward rc=%d", rc);
    if (cache) wubu_ball_attn_cache_free(cache);

    WuBuBallAttnSlotState st;
    CHECK(wubu_ball_attn_slot_init(&st, &tc.cfg) == 0, "slot init");
    float out_step[LA_MAX_T * LA_MAX_D];
    for (size_t t = 0; t < T; t++) {
        double sbn2 = 0.0;
        int src = wubu_ball_attn_step(&tc.cfg, &st, tc.x + t * D, tc.ln,
                                      tc.wq, tc.wk, tc.wv, tc.wo,
                                      &tc.alpha, tc.lb,
                                      out_step + t * D, &sbn2);
        CHECK(src == 0, "slot step %zu failed rc=%d", t, src);
    }
    wubu_ball_attn_slot_free(&st);
    double maxdiff = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)out_seq[i] - (double)out_step[i]);
        if (d > maxdiff) maxdiff = d;
    }
    CHECK(maxdiff <= 1e-4, "linear slot step vs sequence maxdiff=%.3e", maxdiff);
}

int main(void)
{
    la_test_forward_parity();
    la_test_backward_fd();
    la_test_layer_fd();
    la_test_step_parity();
    la_test_vs_ball_at_small_window();
    la_test_slot_step_parity();
    printf("test_linear_attn: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}