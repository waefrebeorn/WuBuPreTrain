/*
 * test_ball_attn_agg.c -- ball attention value aggregation gate.
 *
 * Guards the exact weighted gyromidpoint aggregation (owner math from
 * WuBuMath/src/math/wubu_hattention.c and wubu_hmha.c, docs/MATH_GAP_MAP.md)
 * against the tangent log_0 control:
 *   - a single value aggregates to itself identically in both modes;
 *   - mixed values separate the two modes (the config switch is live);
 *   - analytic backward matches central finite differences for both modes;
 *   - the recurrent step path matches the windowed forward for both modes;
 *   - attn_agg is on (gyromid) by default and round-trips through a checkpoint.
 */
#include "wubu_ball_attn.h"
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                 \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                    ##__VA_ARGS__);                                           \
        }                                                                     \
    } while (0)

#define TA_MAX_D 12
#define TA_MAX_T 8
#define TA_MAX_H 4

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static uint64_t ta_next(void)
{
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return g_rng;
}

static double ta_sym(void)
{
    return (double)((ta_next() >> 11) & 0x1fffffULL) / 2097152.0 - 0.5;
}

typedef struct {
    WuBuBallAttnCfg cfg;
    size_t T;
    float x[TA_MAX_T * TA_MAX_D];
    float ln[TA_MAX_D];
    float wq[TA_MAX_D * TA_MAX_D];
    float wk[TA_MAX_D * TA_MAX_D];
    float wv[TA_MAX_D * TA_MAX_D];
    float wo[TA_MAX_D * TA_MAX_D];
    float lb[TA_MAX_H];
    float alpha;
    float dout[TA_MAX_T * TA_MAX_D];
} TaCase;

static void ta_init_case(TaCase *tc, size_t D, size_t H, size_t DH, size_t W,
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
        tc->x[i] = 0.35f * (float)ta_sym();
        tc->dout[i] = 0.2f * (float)ta_sym();
    }
    for (size_t i = 0; i < D; i++) tc->ln[i] = 1.0f + 0.1f * (float)ta_sym();
    for (size_t i = 0; i < D * D; i++) {
        tc->wq[i] = 0.18f * (float)ta_sym();
        tc->wk[i] = 0.18f * (float)ta_sym();
        tc->wv[i] = 0.18f * (float)ta_sym();
        tc->wo[i] = 0.18f * (float)ta_sym();
    }
    for (size_t h = 0; h < H; h++) tc->lb[h] = 0.2f * (float)ta_sym();
    tc->alpha = 0.25f;
}

static double ta_objective(TaCase *tc)
{
    float out[TA_MAX_T * TA_MAX_D];
    double bn2 = 0.0;
    if (wubu_ball_attn_forward(&tc->cfg, tc->x, tc->ln, tc->wq, tc->wk,
                               tc->wv, tc->wo, &tc->alpha, tc->lb, tc->T,
                               out, &bn2, NULL) != 0)
        return NAN;
    double sum = 0.0;
    for (size_t i = 0; i < tc->T * tc->cfg.d_model; i++)
        sum += (double)out[i] * (double)tc->dout[i];
    return sum;
}

static void ta_fd_array(TaCase *tc, float *vals, const double *anal, size_t n,
                        double *max_err, int *checks)
{
    const double eps = 2e-4;
    for (size_t i = 0; i < n; i++) {
        float orig = vals[i];
        vals[i] = orig + (float)eps;
        double fp = ta_objective(tc);
        vals[i] = orig - (float)eps;
        double fm = ta_objective(tc);
        vals[i] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - anal[i]);
        if (err > *max_err) *max_err = err;
        (*checks)++;
    }
}

static void ta_test_fd(const char *name, int gyromid)
{
    const size_t D = 8u, H = 4u, DH = 2u, T = 6u, W = 3u;
    const size_t TD = T * D;
    TaCase tc;
    ta_init_case(&tc, D, H, DH, W, T);
    tc.cfg.agg_gyromid = gyromid;

    float dx[TA_MAX_T * TA_MAX_D] = {0};
    double dln[TA_MAX_D] = {0};
    double dwq[TA_MAX_D * TA_MAX_D] = {0};
    double dwk[TA_MAX_D * TA_MAX_D] = {0};
    double dwv[TA_MAX_D * TA_MAX_D] = {0};
    double dwo[TA_MAX_D * TA_MAX_D] = {0};
    double dlb[TA_MAX_H] = {0};
    double da = 0.0;
    float out[TA_MAX_T * TA_MAX_D];
    WuBuBallAttnCache *cache = NULL;
    int rc = wubu_ball_attn_forward(&tc.cfg, tc.x, tc.ln, tc.wq, tc.wk, tc.wv,
                                    tc.wo, &tc.alpha, tc.lb, T, out, NULL,
                                    &cache);
    CHECK(rc == 0 && cache != NULL, "%s forward rc=%d", name, rc);
    if (rc != 0 || !cache) return;
    wubu_ball_attn_backward(&tc.cfg, cache, tc.dout, T, dx, tc.wq, tc.wk,
                            tc.wv, tc.wo, dln, dwq, dwk, dwv, dwo, &da, dlb);
    wubu_ball_attn_cache_free(cache);

    double dxd[TA_MAX_T * TA_MAX_D];
    for (size_t i = 0; i < TD; i++) dxd[i] = (double)dx[i];
    double max_grad = 0.0;
    for (size_t i = 0; i < TD; i++)
        if (fabs((double)dx[i]) > max_grad) max_grad = fabs((double)dx[i]);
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
    double max_err = 0.0;
    int checks = 0;
    ta_fd_array(&tc, tc.x, dxd, TD, &max_err, &checks);
    ta_fd_array(&tc, tc.ln, dln, D, &max_err, &checks);
    ta_fd_array(&tc, tc.wq, dwq, D * D, &max_err, &checks);
    ta_fd_array(&tc, tc.wk, dwk, D * D, &max_err, &checks);
    ta_fd_array(&tc, tc.wv, dwv, D * D, &max_err, &checks);
    ta_fd_array(&tc, tc.wo, dwo, D * D, &max_err, &checks);
    ta_fd_array(&tc, &tc.alpha, &da, 1u, &max_err, &checks);
    ta_fd_array(&tc, tc.lb, dlb, H, &max_err, &checks);
    double tol = 1e-3 * max_grad + 5e-5;
    CHECK(max_err <= tol,
          "%s FD gradient max_err=%.3e > tol=%.3e (max_grad=%.3e, checks=%d)",
          name, max_err, tol, max_grad, checks);
}

static void ta_forward_both(TaCase *tc, int gyromid, float *out, double *bn2)
{
    tc->cfg.agg_gyromid = gyromid;
    int rc = wubu_ball_attn_forward(&tc->cfg, tc->x, tc->ln, tc->wq, tc->wk,
                                    tc->wv, tc->wo, &tc->alpha, tc->lb, tc->T,
                                    out, bn2, NULL);
    CHECK(rc == 0, "forward gyromid=%d rc=%d", gyromid, rc);
}

static void ta_test_identity_and_separation(void)
{
    const size_t D = 8u, H = 4u, DH = 2u;
    TaCase tc1;
    ta_init_case(&tc1, D, H, DH, 1u, 1u);
    float a1[TA_MAX_D], b1[TA_MAX_D];
    double bn1 = 0.0, bn1b = 0.0;
    ta_forward_both(&tc1, 1, a1, &bn1);
    ta_forward_both(&tc1, 0, b1, &bn1b);
    double md1 = 0.0;
    for (size_t i = 0; i < D; i++) {
        double d = fabs((double)a1[i] - (double)b1[i]);
        if (d > md1) md1 = d;
    }
    CHECK(md1 <= 1e-6, "single-value aggregation identity maxdiff=%.3e", md1);
    CHECK(bn1 < 1.0 && bn1 >= 0.0 && isfinite(bn1),
          "single-value gyromid max_bn2=%.6f on-ball", bn1);

    TaCase tc;
    ta_init_case(&tc, D, H, DH, 3u, 6u);
    float ga[TA_MAX_T * TA_MAX_D], ta[TA_MAX_T * TA_MAX_D];
    double bng = 0.0, bnt = 0.0;
    ta_forward_both(&tc, 1, ga, &bng);
    ta_forward_both(&tc, 0, ta, &bnt);
    double md = 0.0;
    for (size_t i = 0; i < 6u * D; i++) {
        double d = fabs((double)ga[i] - (double)ta[i]);
        if (d > md) md = d;
    }
    CHECK(md > 1e-4, "gyromid and tangent aggregations separate maxdiff=%.3e", md);
    CHECK(bng < 1.0 && isfinite(bng), "gyromid max_bn2=%.6f < 1", bng);
    CHECK(bnt < 1.0 && isfinite(bnt), "tangent max_bn2=%.6f < 1", bnt);
}

static void ta_test_step_parity(int gyromid)
{
    const size_t D = 8u, H = 4u, DH = 2u, T = 6u, W = 3u;
    TaCase tc;
    ta_init_case(&tc, D, H, DH, W, T);
    tc.cfg.agg_gyromid = gyromid;
    float out_f[TA_MAX_T * TA_MAX_D] = {0};
    float out_s[TA_MAX_T * TA_MAX_D] = {0};
    int rc = wubu_ball_attn_forward(&tc.cfg, tc.x, tc.ln, tc.wq, tc.wk, tc.wv,
                                    tc.wo, &tc.alpha, tc.lb, T, out_f, NULL,
                                    NULL);
    CHECK(rc == 0, "step-parity forward gyromid=%d rc=%d", gyromid, rc);
    WuBuBallAttnSlotState st;
    CHECK(wubu_ball_attn_slot_init(&st, &tc.cfg) == 0,
          "slot_init gyromid=%d", gyromid);
    int s_ok = 1;
    for (size_t t = 0; t < T; t++) {
        if (wubu_ball_attn_step(&tc.cfg, &st, tc.x + t * D, tc.ln, tc.wq,
                                tc.wk, tc.wv, tc.wo, &tc.alpha, tc.lb,
                                out_s + t * D, NULL) != 0)
            s_ok = 0;
    }
    wubu_ball_attn_slot_free(&st);
    CHECK(s_ok, "step path gyromid=%d failed", gyromid);
    double ms = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)out_f[i] - (double)out_s[i]);
        if (d > ms) ms = d;
    }
    CHECK(ms <= 2e-4, "step vs windowed parity gyromid=%d maxdiff=%.6g",
          gyromid, ms);
}

static WuBuConfig ta_model_cfg(uint32_t agg)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 16u;
    cfg.attn_window = 4u;
    cfg.attn_agg = agg;
    return cfg;
}

static void ta_test_default_and_checkpoint(void)
{
    WuBuConfig def = wubu_preset(WUBU_SCALE_BASE);
    CHECK(def.attn_agg == 1u,
          "preset default attn_agg=%u (expected gyromid 1)", def.attn_agg);

    WuBuConfig g = ta_model_cfg(1u), t = ta_model_cfg(0u);
    CHECK(wubu_config_fingerprint(&g) != wubu_config_fingerprint(&t),
          "fingerprints separate gyromid and tangent arms");

    const char *path = "/tmp/test_ball_attn_agg.wubu";
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &t, 42u) == 0, "tangent model init");
    CHECK(wubu_save(&m, path, false) == 0, "tangent checkpoint save");
    wubu_free(&m);

    WuBuModel rd;
    memset(&rd, 0, sizeof(rd));
    int rc = wubu_load(&rd, path);
    CHECK(rc == 0, "tangent checkpoint load rc=%d", rc);
    if (rc == 0) {
        CHECK(rd.cfg.attn_agg == 0u, "tangent round-trip attn_agg=%u (expected 0)",
              rd.cfg.attn_agg);
        wubu_free(&rd);
    }

    WuBuModel mg;
    memset(&mg, 0, sizeof(mg));
    CHECK(wubu_init(&mg, &g, 42u) == 0, "gyromid model init");
    CHECK(wubu_save(&mg, path, false) == 0, "gyromid checkpoint save");
    wubu_free(&mg);
    WuBuModel rg;
    memset(&rg, 0, sizeof(rg));
    rc = wubu_load(&rg, path);
    CHECK(rc == 0, "gyromid checkpoint load rc=%d", rc);
    if (rc == 0) {
        CHECK(rg.cfg.attn_agg == 1u, "gyromid round-trip attn_agg=%u (expected 1)",
              rg.cfg.attn_agg);
        wubu_free(&rg);
    }
    remove(path);
}

int main(void)
{
    ta_test_identity_and_separation();
    ta_test_fd("gyromid", 1);
    ta_test_fd("tangent", 0);
    ta_test_step_parity(1);
    ta_test_step_parity(0);
    ta_test_default_and_checkpoint();
    printf("test_ball_attn_agg: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
