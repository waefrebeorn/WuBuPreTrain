/*
 * test_ball_attn.c -- strict numeric regression suite for Poincare ball
 * attention (windowed, span-masked and incremental step paths).
 *
 * Guards the feature-parity contract between the three forward paths:
 *   GQA (kv_groups), differential attention (attn_diff/diff_lambda),
 *   output mix_scale, QK-norm/qk_scale and score softcap must behave
 *   identically whether attention is evaluated over the causal window, over
 *   an explicit span mask, or token-by-token in the recurrent step path.
 * Also runs the module's in-file self-test (boundaries, guards, FD oracles,
 * SIMD parity, 1,000-case fuzz) and independent finite-difference gradient
 * checks for every configurable feature.
 */
#include "wubu_ball_attn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define TB_MAX_D 16
#define TB_MAX_T 8
#define TB_MAX_H 4

static uint64_t g_rng = 0xfeedfacecafebeefULL;

static uint64_t tb_rng_next(void)
{
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return g_rng;
}

static double tb_rng_sym(void)
{
    return (double)((tb_rng_next() >> 11) & 0x1fffffULL) / 2097152.0 - 0.5;
}

typedef struct {
    WuBuBallAttnCfg cfg;
    size_t T;
    float x[TB_MAX_T * TB_MAX_D];
    float ln[TB_MAX_D];
    float wq[TB_MAX_D * TB_MAX_D];
    float wk[TB_MAX_D * TB_MAX_D];
    float wv[TB_MAX_D * TB_MAX_D];
    float wo[TB_MAX_D * TB_MAX_D];
    float lb[TB_MAX_H];
    float alpha;
    float qks[TB_MAX_H];
    float dl[TB_MAX_H / 2u];
    float dout[TB_MAX_T * TB_MAX_D];
    uint8_t mask[TB_MAX_T * TB_MAX_T];
} TbCase;

typedef struct {
    const char *name;
    int gqa;
    int diff;
    int mix;
    int qkn;
    int softcap;
    int hyp;
    int hop;
} TbFeatures;

static const TbFeatures TB_FEATURES[] = {
    { "plain",   0, 0, 0, 0, 0, 0, 0 },
    { "gqa",     1, 0, 0, 0, 0, 0, 0 },
    { "diff",    0, 1, 0, 0, 0, 0, 0 },
    { "mix",     0, 0, 1, 0, 0, 0, 0 },
    { "qk_norm", 0, 0, 0, 1, 0, 0, 0 },
    { "softcap", 0, 0, 0, 0, 1, 0, 0 },
    { "hyp",     0, 0, 0, 0, 0, 1, 0 },
    { "all",     1, 1, 1, 1, 1, 1, 0 },
};

static void tb_init_case(TbCase *tc, size_t D, size_t H, size_t DH, size_t W,
                         size_t T)
{
    memset(tc, 0, sizeof(*tc));
    tc->T = T;
    tc->cfg.attn_window = (uint32_t)W;
    tc->cfg.n_heads = (uint32_t)H;
    tc->cfg.d_head = (uint32_t)DH;
    tc->cfg.d_model = (uint32_t)D;
    tc->cfg.c_min = 0.05;
    tc->cfg.c_max = 4.0;
    tc->cfg.tangent_beta = 0.1;
    tc->cfg.nest_decay = 0.5;
    for (size_t i = 0; i < T * D; i++) {
        tc->x[i] = 0.35f * (float)tb_rng_sym();
        tc->dout[i] = 0.2f * (float)tb_rng_sym();
    }
    for (size_t i = 0; i < D; i++) {
        tc->ln[i] = 1.0f + 0.1f * (float)tb_rng_sym();
    }
    for (size_t i = 0; i < D * D; i++) {
        tc->wq[i] = 0.18f * (float)tb_rng_sym();
        tc->wk[i] = 0.18f * (float)tb_rng_sym();
        tc->wv[i] = 0.18f * (float)tb_rng_sym();
        tc->wo[i] = 0.18f * (float)tb_rng_sym();
    }
    for (size_t h = 0; h < H; h++) {
        tc->lb[h] = 0.2f * (float)tb_rng_sym();
        tc->qks[h] = 1.0f + 0.2f * (float)tb_rng_sym();
    }
    for (size_t g = 0; g < H / 2u; g++) {
        tc->dl[g] = -1.4f + 0.3f * (float)tb_rng_sym();
    }
    tc->alpha = 0.25f;
    for (size_t t = 0; t < T; t++) {
        for (size_t s = 0; s < T; s++) {
            tc->mask[t * T + s] = (uint8_t)(s <= t || (t == 4u && s == 5u));
        }
    }
}

static void tb_apply_features(TbCase *tc, const TbFeatures *f, int euc)
{
    tc->cfg.euclidean_mode = euc;
    tc->cfg.kv_groups = f->gqa ? 2u : 0u;
    tc->cfg.attn_diff = f->diff;
    tc->cfg.diff_lambda = f->diff ? tc->dl : NULL;
    tc->cfg.mix_scale = f->mix ? 0.7 : 0.0;
    tc->cfg.qk_norm = f->qkn;
    tc->cfg.qk_scale = f->qkn ? tc->qks : NULL;
    tc->cfg.score_softcap = f->softcap ? 2.0 : 0.0;
    tc->cfg.hyp_evict = f->hyp;
    tc->cfg.hop_hops = f->hop ? 2u : 0u;
    tc->cfg.hop_edge_window = f->hop ? 1u : 0u;
    tc->cfg.hop_tau = f->hop ? 0.5 : 0.0;
    tc->cfg.hop_geo_scale = f->hop ? 0.3 : 0.0;
    tc->cfg.hop_ball_limit = f->hop ? 0.05 : 0.0;
}

static double tb_objective(TbCase *tc, int masked, const uint8_t *mask)
{
    float out[TB_MAX_T * TB_MAX_D];
    double bn2 = 0.0;
    WuBuBallAttnCache *cache = NULL;
    int rc;
    if (masked) {
        rc = wubu_ball_attn_forward_masked_cached(
            &tc->cfg, tc->x, tc->ln, tc->wq, tc->wk, tc->wv, tc->wo,
            &tc->alpha, tc->lb, mask, tc->T, out, &bn2, &cache);
    } else {
        rc = wubu_ball_attn_forward(
            &tc->cfg, tc->x, tc->ln, tc->wq, tc->wk, tc->wv, tc->wo,
            &tc->alpha, tc->lb, tc->T, out, &bn2, NULL);
    }
    if (cache) wubu_ball_attn_cache_free(cache);
    if (rc != 0) return NAN;
    double sum = 0.0;
    for (size_t i = 0; i < tc->T * tc->cfg.d_model; i++)
        sum += (double)out[i] * (double)tc->dout[i];
    return sum;
}

/* Central-difference check of one float parameter array. */
static void tb_fd_array(TbCase *tc, float *vals, const double *anal, size_t n,
                        double eps, int masked, const uint8_t *mask,
                        double *max_err, int *checks)
{
    for (size_t i = 0; i < n; i++) {
        float orig = vals[i];
        vals[i] = orig + (float)eps;
        double fp = tb_objective(tc, masked, mask);
        vals[i] = orig - (float)eps;
        double fm = tb_objective(tc, masked, mask);
        vals[i] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - anal[i]);
        if (err > *max_err) *max_err = err;
        (*checks)++;
    }
}

static void tb_fd_scalar(TbCase *tc, double *val, double anal, double eps,
                         int masked, const uint8_t *mask, double *max_err,
                         int *checks)
{
    double orig = *val;
    *val = orig + eps;
    double fp = tb_objective(tc, masked, mask);
    *val = orig - eps;
    double fm = tb_objective(tc, masked, mask);
    *val = orig;
    double fd = (fp - fm) / (2.0 * eps);
    double err = fabs(fd - anal);
    if (err > *max_err) *max_err = err;
    (*checks)++;
}

static void tb_run_fd(const char *name, const TbFeatures *f, int masked,
                      size_t W, const uint8_t *mask)
{
    const size_t D = 8u, H = 4u, DH = 2u, T = 6u;
    TbCase tc;
    tb_init_case(&tc, D, H, DH, W, T);
    tb_apply_features(&tc, f, 0);
    const size_t TD = T * D;

    double dqk[TB_MAX_H] = {0};
    double ddl[TB_MAX_H / 2u] = {0};
    double dmix = 0.0;
    if (f->qkn) tc.cfg.d_qk_scale = dqk;
    if (f->diff) tc.cfg.d_diff_lambda = ddl;
    if (f->mix) tc.cfg.d_mix_scale = &dmix;

    float dx[TB_MAX_T * TB_MAX_D] = {0};
    double dln[TB_MAX_D] = {0};
    double dwq[TB_MAX_D * TB_MAX_D] = {0};
    double dwk[TB_MAX_D * TB_MAX_D] = {0};
    double dwv[TB_MAX_D * TB_MAX_D] = {0};
    double dwo[TB_MAX_D * TB_MAX_D] = {0};
    double dlb[TB_MAX_H] = {0};
    double da = 0.0;

    WuBuBallAttnCache *cache = NULL;
    float out[TB_MAX_T * TB_MAX_D];
    int rc;
    if (masked) {
        rc = wubu_ball_attn_forward_masked_cached(
            &tc.cfg, tc.x, tc.ln, tc.wq, tc.wk, tc.wv, tc.wo,
            &tc.alpha, tc.lb, mask, T, out, NULL, &cache);
    } else {
        rc = wubu_ball_attn_forward(
            &tc.cfg, tc.x, tc.ln, tc.wq, tc.wk, tc.wv, tc.wo,
            &tc.alpha, tc.lb, T, out, NULL, &cache);
    }
    CHECK(rc == 0 && cache != NULL, "%s forward failed rc=%d", name, rc);
    if (rc != 0 || !cache) return;

    if (masked) {
        wubu_ball_attn_backward_masked(
            &tc.cfg, cache, mask, tc.dout, T, dx, tc.wq, tc.wk, tc.wv, tc.wo,
            dln, dwq, dwk, dwv, dwo, &da, dlb);
    } else {
        wubu_ball_attn_backward(
            &tc.cfg, cache, tc.dout, T, dx, tc.wq, tc.wk, tc.wv, tc.wo,
            dln, dwq, dwk, dwv, dwo, &da, dlb);
    }
    wubu_ball_attn_cache_free(cache);

    double eps = 2e-4;
    double max_err = 0.0;
    double max_grad = 0.0;
    int checks = 0;
    for (size_t i = 0; i < TD; i++) {
        if (fabs((double)dx[i]) > max_grad) max_grad = fabs((double)dx[i]);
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
    double dxd[TB_MAX_T * TB_MAX_D];
    for (size_t i = 0; i < TD; i++) dxd[i] = (double)dx[i];
    tb_fd_array(&tc, tc.x, dxd, TD, eps, masked, mask, &max_err, &checks);
    tb_fd_array(&tc, tc.ln, dln, D, eps, masked, mask, &max_err, &checks);
    tb_fd_array(&tc, tc.wq, dwq, D * D, eps, masked, mask, &max_err, &checks);
    tb_fd_array(&tc, tc.wk, dwk, D * D, eps, masked, mask, &max_err, &checks);
    tb_fd_array(&tc, tc.wv, dwv, D * D, eps, masked, mask, &max_err, &checks);
    tb_fd_array(&tc, tc.wo, dwo, D * D, eps, masked, mask, &max_err, &checks);
    tb_fd_array(&tc, &tc.alpha, &da, 1u, eps, masked, mask, &max_err, &checks);
    tb_fd_array(&tc, tc.lb, dlb, H, eps, masked, mask, &max_err, &checks);
    if (f->qkn) {
        tb_fd_array(&tc, tc.qks, dqk, H, eps, masked, mask, &max_err, &checks);
    }
    if (f->diff) {
        tb_fd_array(&tc, tc.dl, ddl, H / 2u, eps, masked, mask, &max_err, &checks);
    }
    if (f->mix) {
        tb_fd_scalar(&tc, &tc.cfg.mix_scale, dmix, eps, masked, mask,
                     &max_err, &checks);
    }

    double tol = 1e-3 * max_grad + 5e-5;
    CHECK(max_err <= tol,
          "%s gradient FD max_err=%.3e > tol=%.3e (max_grad=%.3e, checks=%d)",
          name, max_err, tol, max_grad, checks);
}

static void tb_test_feature_parity(const TbFeatures *f)
{
    const size_t D = 16u, H = 4u, DH = 4u, T = 6u;
    TbCase tc;
    tb_init_case(&tc, D, H, DH, T, T);
    tb_apply_features(&tc, f, 0);
    uint8_t causal[TB_MAX_T * TB_MAX_T];
    memset(causal, 0, sizeof(causal));
    for (size_t t = 0; t < T; t++)
        for (size_t s = 0; s <= t; s++) causal[t * T + s] = 1u;

    float out_f[TB_MAX_T * TB_MAX_D] = {0};
    float out_m[TB_MAX_T * TB_MAX_D] = {0};
    float out_s[TB_MAX_T * TB_MAX_D] = {0};
    WuBuBallAttnCache *cache = NULL;
    int r1 = wubu_ball_attn_forward(&tc.cfg, tc.x, tc.ln, tc.wq, tc.wk,
                                    tc.wv, tc.wo, &tc.alpha, tc.lb, T,
                                    out_f, NULL, NULL);
    int r2 = wubu_ball_attn_forward_masked_cached(
        &tc.cfg, tc.x, tc.ln, tc.wq, tc.wk, tc.wv, tc.wo,
        &tc.alpha, tc.lb, causal, T, out_m, NULL, &cache);
    if (cache) wubu_ball_attn_cache_free(cache);
    CHECK(r1 == 0 && r2 == 0, "parity %s forward rc=%d/%d", f->name, r1, r2);
    if (r1 != 0 || r2 != 0) return;

    double md = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)out_f[i] - (double)out_m[i]);
        if (d > md) md = d;
    }
    CHECK(md <= 1e-6,
          "masked vs windowed parity %s maxdiff=%.6g (expected <= 1e-6)",
          f->name, md);

    WuBuBallAttnSlotState st;
    CHECK(wubu_ball_attn_slot_init(&st, &tc.cfg) == 0, "slot_init %s", f->name);
    int s_ok = 1;
    for (size_t t = 0; t < T; t++) {
        if (wubu_ball_attn_step(&tc.cfg, &st, tc.x + t * D, tc.ln, tc.wq,
                                tc.wk, tc.wv, tc.wo, &tc.alpha, tc.lb,
                                out_s + t * D, NULL) != 0) {
            s_ok = 0;
        }
    }
    wubu_ball_attn_slot_free(&st);
    CHECK(s_ok, "step %s failed", f->name);

    double ms = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)out_f[i] - (double)out_s[i]);
        if (d > ms) ms = d;
    }
    CHECK(ms <= 2e-4,
          "step vs windowed parity %s maxdiff=%.6g (expected <= 2e-4)",
          f->name, ms);
}

/* Independent Euclidean GQA oracle: H query heads share kv_groups K/V heads,
 * head h reads KV head (h / (H / kv_groups)). */
static void tb_test_euclid_gqa_oracle(void)
{
    const size_t D = 8u, H = 4u, DH = 2u, T = 5u, W = 5u, KV = 2u;
    TbCase tc;
    tb_init_case(&tc, D, H, DH, W, T);
    tc.cfg.euclidean_mode = 1;
    tc.cfg.kv_groups = (uint32_t)KV;

    float out[TB_MAX_T * TB_MAX_D] = {0};
    int rc = wubu_ball_attn_forward_masked(
        &tc.cfg, tc.x, tc.ln, tc.wq, tc.wk, tc.wv, tc.wo,
        &tc.alpha, tc.lb, NULL, T, out, NULL);
    CHECK(rc == 0, "euclid GQA oracle forward rc=%d", rc);
    if (rc != 0) return;

    double xn[TB_MAX_T * TB_MAX_D];
    double uq[TB_MAX_T * TB_MAX_D], uk[TB_MAX_T * TB_MAX_D], uv[TB_MAX_T * TB_MAX_D];
    double ref[TB_MAX_T * TB_MAX_D];
    for (size_t t = 0; t < T; t++) {
        double ss = 0.0;
        for (size_t d = 0; d < D; d++)
            ss += (double)tc.x[t * D + d] * (double)tc.x[t * D + d];
        double rr = 1.0 / sqrt(ss / (double)D + 1e-5);
        for (size_t d = 0; d < D; d++)
            xn[t * D + d] = (double)tc.x[t * D + d] * rr * (double)tc.ln[d];
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t o = 0; o < D; o++) {
            double sq = 0.0, sk = 0.0, sv = 0.0;
            for (size_t d = 0; d < D; d++) {
                sq += (double)tc.wq[o * D + d] * xn[t * D + d];
                sk += (double)tc.wk[o * D + d] * xn[t * D + d];
                sv += (double)tc.wv[o * D + d] * xn[t * D + d];
            }
            uq[t * D + o] = sq;
            uk[t * D + o] = sk;
            uv[t * D + o] = sv;
        }
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            size_t kh = (h * KV) / H;
            double beta = exp((double)tc.lb[h]);
            double inv = 1.0 / sqrt((double)DH);
            double scores[TB_MAX_T];
            double mx = -1e30;
            for (size_t s = 0; s <= t; s++) {
                double dot = 0.0;
                for (size_t j = 0; j < DH; j++)
                    dot += uq[t * D + h * DH + j] * uk[s * D + kh * DH + j];
                scores[s] = beta * dot * inv;
                if (scores[s] > mx) mx = scores[s];
            }
            double sum = 0.0;
            for (size_t s = 0; s <= t; s++) {
                scores[s] = exp(scores[s] - mx);
                sum += scores[s];
            }
            for (size_t j = 0; j < DH; j++) {
                double acc = 0.0;
                for (size_t s = 0; s <= t; s++)
                    acc += (scores[s] / sum) * uv[s * D + kh * DH + j];
                ref[t * D + h * DH + j] = acc;
            }
        }
    }
    double md = 0.0;
    for (size_t t = 0; t < T; t++) {
        for (size_t o = 0; o < D; o++) {
            double acc = 0.0;
            for (size_t d = 0; d < D; d++)
                acc += (double)tc.wo[o * D + d] * ref[t * D + d];
            double d = fabs(acc - (double)out[t * D + o]);
            if (d > md) md = d;
        }
    }
    CHECK(md <= 1e-5, "euclid GQA oracle maxdiff=%.6g (expected <= 1e-5)", md);
}

int main(void)
{
    int st_fails = wubu_ball_attn_self_test();
    CHECK(st_fails == 0, "wubu_ball_attn_self_test returned %d", st_fails);

    tb_test_euclid_gqa_oracle();

    for (size_t i = 0; i < sizeof(TB_FEATURES) / sizeof(TB_FEATURES[0]); i++) {
        tb_test_feature_parity(&TB_FEATURES[i]);
    }

    const size_t n_feat = sizeof(TB_FEATURES) / sizeof(TB_FEATURES[0]);
    for (size_t i = 0; i < n_feat; i++) {
        char name[64];
        snprintf(name, sizeof(name), "windowed-%s", TB_FEATURES[i].name);
        tb_run_fd(name, &TB_FEATURES[i], 0, 3u, NULL);
    }
    {
        TbCase mask_case;
        tb_init_case(&mask_case, 8u, 4u, 2u, 3u, 6u);
        uint8_t mask[TB_MAX_T * TB_MAX_T];
        memcpy(mask, mask_case.mask, sizeof(mask));
        for (size_t i = 0; i < n_feat; i++) {
            char name[64];
            snprintf(name, sizeof(name), "masked-%s", TB_FEATURES[i].name);
            tb_run_fd(name, &TB_FEATURES[i], 1, 3u, mask);
        }
    }
    {
        static const TbFeatures hop_feat = {
            "hop", 0, 0, 0, 0, 0, 0, 1
        };
        tb_run_fd("windowed-hop", &hop_feat, 0, 3u, NULL);
        TbCase mask_case;
        tb_init_case(&mask_case, 8u, 4u, 2u, 3u, 6u);
        uint8_t mask[TB_MAX_T * TB_MAX_T];
        memcpy(mask, mask_case.mask, sizeof(mask));
        tb_run_fd("masked-hop", &hop_feat, 1, 3u, mask);
    }

    printf("test_ball_attn: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}