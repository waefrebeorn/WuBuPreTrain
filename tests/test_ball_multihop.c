/*
 * test_ball_multihop.c -- deterministic multi-hop propagation and gradient
 * regression for causal windowed-graph attention.
 */
#include "wubu_ball_attn.h"
#include "wubu_multihop.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) g_pass++; \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static void run_hop(const WuBuMultihopCfg *cfg, const float *x, size_t T, size_t D,
                    float *out, double *self_mass, double *neighbor_mass)
{
    CHECK(wubu_multihop_forward(cfg, x, T, D, out, NULL,
                                self_mass, neighbor_mass) == 0,
          "forward failed");
}

static double objective(const WuBuMultihopCfg *cfg, const float *x, size_t T,
                        size_t D, const float *d_out)
{
    float out[64];
    WuBuMultihopCache *cache = NULL;
    if (wubu_multihop_forward(cfg, x, T, D, out, &cache, NULL, NULL) != 0) {
        wubu_multihop_cache_free(cache);
        return NAN;
    }
    double sum = 0.0;
    for (size_t i = 0; i < T * D; i++) sum += (double)out[i] * d_out[i];
    wubu_multihop_cache_free(cache);
    return sum;
}

static void test_two_hop_propagation(void)
{
    enum { T = 5, D = 3 };
    float x[T * D];
    for (int i = 0; i < T * D; i++) x[i] = 0.0f;
    x[0 * D + 0] = 0.9f;
    x[2 * D + 0] = 0.7f;
    x[3 * D + 0] = 0.1f;
    x[4 * D + 0] = 0.2f;
    WuBuMultihopCfg one = { 1u, 1u, 0.5, 0.0, 0.0 };
    WuBuMultihopCfg two = { 2u, 1u, 0.5, 0.0, 0.0 };
    float o1[T * D], o2[T * D], xp[T * D];
    memcpy(xp, x, sizeof(x));
    run_hop(&one, x, T, D, o1, NULL, NULL);
    run_hop(&two, x, T, D, o2, NULL, NULL);
    xp[2 * D + 0] = 2.0f;
    float o1p[T * D], o2p[T * D];
    run_hop(&one, xp, T, D, o1p, NULL, NULL);
    run_hop(&two, xp, T, D, o2p, NULL, NULL);
    CHECK(fabsf(o1[4 * D + 0] - o1p[4 * D + 0]) < 1e-7f,
          "1-hop output should not depend on 2-hop source: %.8g -> %.8g",
          o1[4 * D + 0], o1p[4 * D + 0]);
    CHECK(fabsf(o2[4 * D + 0] - o2p[4 * D + 0]) > 1e-4f,
          "2-hop output should propagate 2-hop source: %.8g -> %.8g",
          o2[4 * D + 0], o2p[4 * D + 0]);
    CHECK(fabsf(o2[4 * D + 0] - x[4 * D + 0]) > 1e-4f,
          "2-hop output should not remain self-dominated at tau=0.5");
}

static void test_self_dominance_small_tau(void)
{
    enum { T = 4, D = 2 };
    float x[T * D] = { 0.1f, 0.0f, 0.9f, 0.0f, 0.2f, 0.0f, 0.8f, 0.0f };
    float out[T * D];
    WuBuMultihopCfg tiny = { 4u, 1u, 0.01, 1.0, 0.0 };
    double self_mass = 0.0, neighbor_mass = 1.0;
    run_hop(&tiny, x, T, D, out, &self_mass, &neighbor_mass);
    CHECK(self_mass > 0.999, "small tau self mass %.8g", self_mass);
    CHECK(neighbor_mass < 1e-6, "small tau neighbor mass %.8g", neighbor_mass);
    for (size_t i = 0; i < T * D; i++)
        CHECK(fabsf(out[i] - x[i]) < 1e-5f, "self-dominant mismatch at %zu", i);
}

static void test_on_ball_and_finite(void)
{
    enum { T = 6, D = 4 };
    float x[T * D];
    for (int i = 0; i < T * D; i++) x[i] = (float)(i + 1) * 1.5f;
    float out[T * D];
    WuBuMultihopCfg cfg = { 2u, 1u, 0.7, 0.2, 0.5 };
    run_hop(&cfg, x, T, D, out, NULL, NULL);
    for (size_t t = 0; t < T; t++) {
        double n2 = 0.0;
        for (size_t d = 0; d < D; d++) {
            CHECK(isfinite(out[t * D + d]), "non-finite output");
            n2 += (double)out[t * D + d] * (double)out[t * D + d];
        }
        CHECK(sqrt(n2) < 0.5 + 1e-6, "row %zu not on ball: %.8g", t, sqrt(n2));
    }
}

static void test_gradients(void)
{
    enum { T = 4, D = 3 };
    float x[T * D], d_out[T * D];
    for (int i = 0; i < T * D; i++) {
        x[i] = 0.2f * sinf((float)i * 1.7f);
        d_out[i] = 0.1f * cosf((float)i * 0.9f);
    }
    WuBuMultihopCfg cfg = { 2u, 1u, 0.6, 0.3, 0.0 };
    float out[T * D], dx[T * D];
    memset(dx, 0, sizeof(dx));
    WuBuMultihopCache *cache = NULL;
    CHECK(wubu_multihop_forward(&cfg, x, T, D, out, &cache, NULL, NULL) == 0,
          "cache forward");
    wubu_multihop_backward(&cfg, cache, d_out, T, dx);
    wubu_multihop_cache_free(cache);
    const float eps = 1e-3f;
    double max_err = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        float orig = x[i];
        x[i] = orig + eps;
        double fp = objective(&cfg, x, T, D, d_out);
        x[i] = orig - eps;
        double fm = objective(&cfg, x, T, D, d_out);
        x[i] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - (double)dx[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 2e-3, "finite-difference max error %.8g", max_err);
}

static void test_gradients_contraction(void)
{
    enum { T = 4, D = 3 };
    float x[T * D], d_out[T * D];
    for (int i = 0; i < T * D; i++) {
        x[i] = 1.5f * sinf((float)i * 1.7f);
        d_out[i] = 0.3f * cosf((float)i * 0.9f);
    }
    WuBuMultihopCfg cfg = { 2u, 1u, 0.6, 0.3, 0.4 };
    float out[T * D], dx[T * D];
    memset(dx, 0, sizeof(dx));
    WuBuMultihopCache *cache = NULL;
    CHECK(wubu_multihop_forward(&cfg, x, T, D, out, &cache, NULL, NULL) == 0,
          "contraction cache forward");
    int clamped = 0;
    for (size_t t = 0; t < T; t++) {
        double n2 = 0.0;
        for (size_t d = 0; d < D; d++)
            n2 += (double)out[t * D + d] * (double)out[t * D + d];
        if (fabs(sqrt(n2) - 0.999 * 0.4) < 1e-4) clamped++;
    }
    CHECK(clamped == T, "expected every row to clamp, got %d/%d", clamped, T);
    wubu_multihop_backward(&cfg, cache, d_out, T, dx);
    wubu_multihop_cache_free(cache);
    const float eps = 1e-3f;
    double max_err = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        float orig = x[i];
        x[i] = orig + eps;
        double fp = objective(&cfg, x, T, D, d_out);
        x[i] = orig - eps;
        double fm = objective(&cfg, x, T, D, d_out);
        x[i] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - (double)dx[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 2e-3, "contraction FD max error %.8g", max_err);
}

static void test_ball_attention_wiring(void)
{
    enum { T = 8, D = 8, H = 2, DH = 4 };
    float x[T * D], ln[D], wq[D * D], wk[D * D], wv[D * D], wo[D * D], lb[H];
    float alpha = 0.25f, out[T * D], dout[T * D], dx[T * D];
    for (int i = 0; i < T * D; i++) {
        x[i] = 0.1f * sinf((float)i * 0.7f);
        dout[i] = 0.1f * cosf((float)i * 0.3f);
        dx[i] = 0.0f;
    }
    for (int i = 0; i < D; i++) ln[i] = 1.0f;
    for (int i = 0; i < D * D; i++) {
        wq[i] = 0.05f * sinf((float)i * 0.5f);
        wk[i] = 0.05f * cosf((float)i * 0.4f);
        wv[i] = 0.05f * sinf((float)i * 0.3f);
        wo[i] = 0.05f * cosf((float)i * 0.2f);
    }
    for (int i = 0; i < H; i++) lb[i] = 0.0f;
    WuBuBallAttnCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.attn_window = T;
    cfg.n_heads = H;
    cfg.d_head = DH;
    cfg.d_model = D;
    cfg.c_min = 0.05;
    cfg.c_max = 4.0;
    cfg.tangent_beta = 0.1;
    cfg.nest_decay = 0.0;
    cfg.hop_hops = 2;
    cfg.hop_edge_window = 1;
    cfg.hop_tau = 0.5;
    cfg.hop_geo_scale = 0.0;
    cfg.hop_ball_limit = 0.5;
    double bn2 = 0.0;
    WuBuBallAttnCache *cache = NULL;
    CHECK(wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha, lb,
                                 T, out, &bn2, &cache) == 0,
          "ball attention hop forward");
    CHECK(cache != NULL, "hop cache missing");
    double dwq[D * D], dwk[D * D], dwv[D * D], dwo[D * D], dln[D], da = 0.0, dlb[H];
    memset(dwq, 0, sizeof(dwq)); memset(dwk, 0, sizeof(dwk));
    memset(dwv, 0, sizeof(dwv)); memset(dwo, 0, sizeof(dwo));
    memset(dln, 0, sizeof(dln)); memset(dlb, 0, sizeof(dlb));
    wubu_ball_attn_backward(&cfg, cache, dout, T, dx, wq, wk, wv, wo,
                            dln, dwq, dwk, dwv, dwo, &da, dlb);
    wubu_ball_attn_cache_free(cache);
    int finite = 1;
    for (int i = 0; i < T * D; i++) finite &= isfinite(out[i]) && isfinite(dx[i]);
    CHECK(finite, "hop ball attention produced non-finite values");
    double gnorm = 0.0;
    for (int i = 0; i < D * D; i++) gnorm += fabs(dwq[i]) + fabs(dwk[i]) + fabs(dwv[i]) + fabs(dwo[i]);
    CHECK(gnorm > 1e-8, "hop attention backward is dead: %.8g", gnorm);
}

int main(void)
{
    test_two_hop_propagation();
    test_self_dominance_small_tau();
    test_on_ball_and_finite();
    test_gradients();
    test_gradients_contraction();
    test_ball_attention_wiring();
    printf("%s ball_multihop: %d passed, %d failed\n",
           g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
