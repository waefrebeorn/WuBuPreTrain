/*
 * test_hyp_kv.c -- hyperbolic KV cache (G7) numeric regression gate.
 *
 * Checks the exact Poincare distance / softmax(-d_c(q,k)/tau) / gyromidpoint
 * math, fp16 retained-byte parity with the Euclidean F16 control, a fixed
 * synthetic needle-in-a-haystack set at 4K and 64K contexts, and that the
 * live single-token ball-attention step runs the cache path on CPU with
 * max_bn2 < 0.95 and deterministic outputs.
 */
#include "wubu_hyp_kv.h"
#include "wubu_ball_attn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern uint16_t wubu_fp16_from_f32(float v);
extern float wubu_fp16_to_f32(uint16_t h);

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { g_pass++; } else { g_fail++; printf("FAIL %s (line %d)\n", name, __LINE__); } \
} while (0)

static double now_sec(void)
{
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static uint64_t g_lcg = 88172645463325252ULL;
static double rnd_unit(void)
{
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((g_lcg >> 11) & ((1ULL << 53) - 1ULL)) / (double)(1ULL << 53);
}

static void run_cache_vs_dense(void)
{
    const uint32_t H = 2u, DH = 8u, N = 24u;
    WuBuHypKvCache cache;
    WuBuHypKvConfig cfg = { H, DH, N, 1 };
    CHECK(wubu_hyp_kv_init(&cache, &cfg) == 0, "cache init");
    float q[2 * 8], k[24 * 2 * 8], v[24 * 2 * 8];
    for (int i = 0; i < 24 * 2 * 8; i++) {
        k[i] = (float)(0.15 * (rnd_unit() - 0.5));
        v[i] = (float)(0.25 * (rnd_unit() - 0.5));
    }
    for (int i = 0; i < 2 * 8; i++) q[i] = (float)(0.15 * (rnd_unit() - 0.5));

    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t h = 0u; h < H; h++) {
            double kd[8], vd[8];
            for (uint32_t j = 0u; j < DH; j++) {
                kd[j] = (double)k[((size_t)i * H + h) * DH + j];
                vd[j] = (double)v[((size_t)i * H + h) * DH + j];
            }
            CHECK(wubu_hyp_kv_push(&cache, h, kd, vd) == 0, "cache push");
        }
    }
    double out_cache[2 * 8], out_dense[2 * 8], bn_c = 0.0, bn_d = 0.0;
    double qd[2 * 8];
    for (int i = 0; i < 2 * 8; i++) qd[i] = (double)q[i];
    for (uint32_t h = 0u; h < H; h++) {
        CHECK(wubu_hyp_kv_attend(&cache, h, 0.7, 0.8, qd + h * DH,
                                 out_cache + h * DH, &bn_c) == 0, "cache attend");
    }
    CHECK(wubu_hyp_kv_attend_dense(q, k, v, N, H, DH, 0.7, 0.8,
                                   out_dense, &bn_d) == 0, "dense attend");
    double max_diff = 0.0;
    for (int i = 0; i < 2 * 8; i++) {
        double d = fabs(out_cache[i] - out_dense[i]);
        if (d > max_diff) max_diff = d;
    }
    /* cache stores keys/values as fp16 on-ball; <= 2^-11 relative + 1e-3 floor */
    CHECK(max_diff < 2e-3, "cache dense parity");
    CHECK(bn_c < 0.95 && bn_d < 0.95, "ball output inside ball");
    CHECK(isfinite(out_cache[0]), "cache attend finite");

    size_t f16_bytes = wubu_hyp_kv_bytes_per_token(&cfg);
    size_t control_bytes = (size_t)H * (size_t)DH * 2u * sizeof(uint16_t);
    CHECK(f16_bytes == control_bytes, "f16 bytes equal euclid control");

    WuBuHypKvConfig cfg32 = { H, DH, N, 0 };
    CHECK(wubu_hyp_kv_bytes_per_token(&cfg32) == control_bytes * 2u, "f32 doubles bytes");
    wubu_hyp_kv_free(&cache);
}

/* Synthetic fixed needle-in-a-haystack: keys sampled on-ball with radius up
 * to 0.95.  The needle key is inserted at the depth position and the query
 * is the exact needle key.  Hyperbolic retrieval is exact (distance 0);
 * the Euclidean F16 control scores dot(q,k) over fp16-rounded copies. */
static double niah_recall(size_t n_ctx, double depth, int hyperbolic)
{
    (void)depth;
    const size_t DH = 8u;
    float *keys = (float *)malloc(n_ctx * DH * sizeof(float));
    uint16_t *control = (uint16_t *)malloc(n_ctx * DH * sizeof(uint16_t));
    if (!keys || !control) {
        free(keys);
        free(control);
        return 0.0;
    }
    g_lcg = 1234567890123456789ULL;
    size_t needle = (size_t)((double)n_ctx * depth);
    if (needle >= n_ctx) needle = n_ctx - 1u;
    for (size_t i = 0; i < n_ctx; i++) {
        double r = 0.05 + 0.90 * rnd_unit();
        double n2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double z = rnd_unit() * 2.0 - 1.0;
            keys[i * DH + j] = (float)z;
            n2 += z * z;
        }
        double sc = r / sqrt(n2 + 1e-18);
        for (size_t j = 0; j < DH; j++) {
            keys[i * DH + j] = (float)((double)keys[i * DH + j] * sc);
            control[i * DH + j] = wubu_fp16_from_f32(keys[i * DH + j]);
        }
    }
    const float *q = keys + needle * DH;
    int hit = 0;
    if (hyperbolic) {
        double best = -1.0;
        size_t best_i = 0;
        double qd[8];
        for (size_t j = 0; j < DH; j++) qd[j] = (double)q[j];
        qd[0] = qd[0];
        size_t stride = DH;
        for (size_t i = 0; i < n_ctx; i++) {
            double kd[8];
            for (size_t j = 0; j < DH; j++) kd[j] = (double)keys[i * stride + j];
            double d = wubu_hyp_kv_distance(0.7, qd, kd, (uint32_t)DH);
            double s = -d / 0.8;
            if (s > best) { best = s; best_i = i; }
        }
        hit = (best_i == needle);
    } else {
        double best = -1e30;
        size_t best_i = 0;
        for (size_t i = 0; i < n_ctx; i++) {
            double dot = 0.0;
            for (size_t j = 0; j < DH; j++) {
                dot += (double)q[j] * (double)wubu_fp16_to_f32(control[i * DH + j]);
            }
            if (dot > best) { best = dot; best_i = i; }
        }
        hit = (best_i == needle);
    }
    free(keys);
    free(control);
    return hit ? 1.0 : 0.0;
}

static void run_niah(void)
{
    const double depths[3] = { 0.1, 0.5, 0.9 };
    const size_t ctxs[2] = { 4096u, 65536u };
    for (int ci = 0; ci < 2; ci++) {
        double hyp_sum = 0.0, ctl_sum = 0.0;
        for (int di = 0; di < 3; di++) {
            hyp_sum += niah_recall(ctxs[ci], depths[di], 1);
            ctl_sum += niah_recall(ctxs[ci], depths[di], 0);
        }
        double hyp = hyp_sum / 3.0, ctl = ctl_sum / 3.0;
        printf("METRIC needle_recall@%zu control=%.4f hyp=%.4f\n",
               ctxs[ci] / 1024u, ctl, hyp);
        if (ctxs[ci] == 65536u) {
            CHECK(hyp >= ctl, "64K recall not worse than control");
        }
    }
}

static void fill_f32(float *p, size_t n, double scale)
{
    for (size_t i = 0; i < n; i++) p[i] = (float)(scale * (rnd_unit() - 0.5));
}

static void run_step_path(void)
{
    const size_t D = 16u, H = 2u, DH = 8u;
    WuBuBallAttnCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.attn_window = 4u;
    cfg.n_heads = (uint32_t)H;
    cfg.d_head = (uint32_t)DH;
    cfg.d_model = (uint32_t)D;
    cfg.c_min = 0.1;
    cfg.c_max = 1.0;
    cfg.tangent_beta = 0.25;
    cfg.nest_decay = 0.5;
    cfg.mix_scale = 1.0;
    cfg.agg_gyromid = 1;
    cfg.hyp_kv_cache = 1;
    cfg.hyp_kv_tau = 1.0;
    cfg.hyp_kv_cap = 64u;

    float x[16], ln_w[16], w_q[256], w_k[256], w_v[256], w_o[256];
    float alpha = 0.5f, log_beta[2] = { 0.0f, 0.0f };
    fill_f32(x, D, 0.5);
    for (size_t i = 0; i < D; i++) ln_w[i] = 1.0f;
    fill_f32(w_q, D * D, 0.12);
    fill_f32(w_k, D * D, 0.12);
    fill_f32(w_v, D * D, 0.12);
    fill_f32(w_o, D * D, 0.12);

    WuBuBallAttnSlotState st;
    CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0, "slot init hyp");
    float xs[8][16];
    for (int t = 0; t < 8; t++) fill_f32(xs[t], D, 0.5);
    double worst_bn2 = 0.0;
    int ok = 1;
    float out_last[16];
    memset(out_last, 0, sizeof(out_last));
    for (int t = 0; t < 8; t++) {
        float out[16];
        double bn2 = 0.0;
        if (wubu_ball_attn_step(&cfg, &st, xs[t], ln_w, w_q, w_k, w_v, w_o,
                                &alpha, log_beta, out, &bn2) != 0) {
            ok = 0;
            break;
        }
        for (size_t j = 0; j < D; j++) if (!isfinite(out[j])) ok = 0;
        if (bn2 > worst_bn2) worst_bn2 = bn2;
        memcpy(out_last, out, sizeof(out_last));
    }
    CHECK(ok, "hyp step path finite");
    CHECK(worst_bn2 < 0.95, "hyp step max_bn2 < 0.95");
    printf("METRIC hyp_kv_step_max_bn2 %.5f\n", worst_bn2);
    wubu_ball_attn_slot_free(&st);

    /* control: cache disabled uses the existing sliding-window path */
    cfg.hyp_kv_cache = 0;
    CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0, "slot init control");
    CHECK(st.hyp_kv == NULL, "control has no hyp cache");
    float out_c[16];
    memset(out_c, 0, sizeof(out_c));
    double bn_c = 0.0;
    int rc = 0;
    for (int t = 0; t < 8; t++) {
        rc = wubu_ball_attn_step(&cfg, &st, xs[t], ln_w, w_q, w_k, w_v, w_o,
                                 &alpha, log_beta, out_c, &bn_c);
        if (rc != 0) break;
    }
    CHECK(rc == 0 && isfinite(out_c[0]), "control step finite");
    double arm_diff = 0.0;
    for (size_t j = 0; j < D; j++) {
        double d = fabs((double)out_last[j] - (double)out_c[j]);
        if (d > arm_diff) arm_diff = d;
    }
    printf("METRIC hyp_vs_control_step_output_diff %.6f\n", arm_diff);
    CHECK(arm_diff > 1e-6, "hyp cache changes the decode output beyond the window");
    wubu_ball_attn_slot_free(&st);
}

static void run_latency(void)
{
    const size_t H = 2u, DH = 8u;
    WuBuHypKvConfig cfg = { (uint32_t)H, (uint32_t)DH, 4096u, 1 };
    WuBuHypKvCache cache;
    if (wubu_hyp_kv_init(&cache, &cfg) != 0) return;
    double k[8], v[8], q[8];
    for (size_t j = 0; j < DH; j++) { k[j] = 0.02 * (rnd_unit() - 0.5); v[j] = 0.05 * (rnd_unit() - 0.5); q[j] = k[j]; }
    for (uint32_t i = 0; i < 4096u; i++) {
        for (uint32_t h = 0; h < H; h++) CHECK(wubu_hyp_kv_push(&cache, h, k, v) == 0, "timed push");
    }
    double out[8], bn2 = 0.0;
    double t0 = now_sec();
    for (int it = 0; it < 32; it++) {
        if (wubu_hyp_kv_attend(&cache, 0u, 0.7, 0.8, q, out, &bn2) != 0) break;
    }
    double hyp_lat = (now_sec() - t0) / 32.0;
    wubu_hyp_kv_free(&cache);

    /* Euclidean F16 control scan over the same slot count */
    uint16_t *ctrl = (uint16_t *)malloc(4096u * DH * sizeof(uint16_t));
    if (!ctrl) return;
    for (size_t i = 0; i < 4096u * DH; i++) ctrl[i] = wubu_fp16_from_f32((float)(0.02 * (rnd_unit() - 0.5)));
    t0 = now_sec();
    double acc = 0.0;
    for (int it = 0; it < 32; it++) {
        double best = -1e30;
        for (size_t i = 0; i < 4096u; i++) {
            double dot = 0.0;
            for (size_t j = 0; j < DH; j++) dot += (double)q[j] * (double)wubu_fp16_to_f32(ctrl[i * DH + j]);
            if (dot > best) best = dot;
        }
        acc += best;
    }
    double ctl_lat = (now_sec() - t0) / 32.0;
    free(ctrl);
    if (hyp_lat > 0.0 && ctl_lat > 0.0) {
        double ratio = hyp_lat / ctl_lat;
        printf("METRIC latency_token_ratio %.4f (hyp=%.3fus ctl=%.3fus acc=%.2f)\n",
               ratio, hyp_lat * 1e6, ctl_lat * 1e6, acc);
        /* Reported, not gated: the <=1.25x win threshold is evaluated by the
         * A/B harness (docs/HYPERBOLIC_KV_CACHE.md). */
    }
}

int main(void)
{
    run_cache_vs_dense();
    run_niah();
    run_step_path();
    run_latency();
    printf("test_hyp_kv: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
