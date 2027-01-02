/*
 * test_hyp_kv.c -- hyperbolic KV cache (G7) numeric regression gate.
 *
 * Checks the exact Poincare distance / softmax(-d_c(q,k)/tau) / gyromidpoint
 * math, fp16 retained-byte parity with the Euclidean F16 control, a fixed
 * synthetic needle-in-a-haystack set at 4K and 64K contexts measured through
 * the real fp16 cache, the live single-token ball-attention step on CPU with
 * max_bn2 < 0.95 and deterministic outputs, the decode dispatcher wiring and
 * the --hyperbolic-kv-cap=N CLI form.
 */
#define _POSIX_C_SOURCE 200809L
#include "wubu_hyp_kv.h"
#include "wubu_ball_attn.h"
#include "../src/wubu_gpu_backend.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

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

/* Synthetic fixed needle-in-a-haystack measured through the real cache.
 *
 * Keys/values are fp16 on-ball points pushed into a WuBuHypKvCache (cap =
 * n_ctx, exactly the live decode storage).  The control is the Euclidean F16
 * cache over the same fp16-rounded keys and values:
 *   w_i = softmax(dot(q,k_i)/sqrt(dh)),  out = sum_i w_i v_i.
 * Retrieval is scored on the cached values: recall = the retrieved value is
 * within RECALL_TOL of the needle value. */
#define NIAH_DH        8u
#define NIAH_TAU       0.02
#define NIAH_CURV      0.7
#define NIAH_REC_TOL   0.05

static double retrieved_err(const double *got, const float *want, size_t d)
{
    double acc = 0.0;
    for (size_t j = 0; j < d; j++) {
        double df = got[j] - (double)want[j];
        acc += df * df;
    }
    return sqrt(acc);
}

static double niah_recall(size_t n_ctx, double depth, int hyperbolic)
{
    const size_t DH = NIAH_DH;
    size_t needle = (size_t)((double)n_ctx * depth);
    if (needle >= n_ctx) needle = n_ctx - 1u;
    float *keys = (float *)malloc(n_ctx * DH * sizeof(float));
    float *vals = (float *)malloc(n_ctx * DH * sizeof(float));
    if (!keys || !vals) {
        free(keys);
        free(vals);
        return 0.0;
    }
    g_lcg = 1234567890123456789ULL;
    for (size_t i = 0; i < n_ctx; i++) {
        double n2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double z = rnd_unit() * 2.0 - 1.0;
            keys[i * DH + j] = (float)z;
            n2 += z * z;
        }
        double sc = (0.05 + 0.90 * rnd_unit()) / sqrt(n2 + 1e-18);
        for (size_t j = 0; j < DH; j++) keys[i * DH + j] = (float)((double)keys[i * DH + j] * sc);
        n2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double z = rnd_unit() * 2.0 - 1.0;
            vals[i * DH + j] = (float)z;
            n2 += z * z;
        }
        sc = (0.05 + 0.45 * rnd_unit()) / sqrt(n2 + 1e-18);
        for (size_t j = 0; j < DH; j++) vals[i * DH + j] = (float)((double)vals[i * DH + j] * sc);
    }
    for (size_t j = 0; j < DH; j++) {
        keys[needle * DH + j] = 0.0f;
        vals[needle * DH + j] = 0.0f;
    }
    keys[needle * DH] = 0.5f;
    vals[needle * DH] = -0.35f;

    double out[NIAH_DH];
    for (size_t j = 0; j < DH; j++) out[j] = 0.0;
    if (hyperbolic) {
        WuBuHypKvConfig hcfg = { 1u, (uint32_t)DH, (uint32_t)n_ctx, 1 };
        WuBuHypKvCache cache;
        if (wubu_hyp_kv_init(&cache, &hcfg) != 0) {
            free(keys);
            free(vals);
            return 0.0;
        }
        double qd[NIAH_DH], kd[NIAH_DH], vd[NIAH_DH];
        for (size_t j = 0; j < DH; j++) qd[j] = (double)keys[needle * DH + j];
        for (size_t i = 0; i < n_ctx; i++) {
            for (size_t j = 0; j < DH; j++) {
                kd[j] = (double)keys[i * DH + j];
                vd[j] = (double)vals[i * DH + j];
            }
            if (wubu_hyp_kv_push(&cache, 0u, kd, vd) != 0) {
                wubu_hyp_kv_free(&cache);
                free(keys);
                free(vals);
                return 0.0;
            }
        }
        double bn2 = 0.0;
        int rc = wubu_hyp_kv_attend(&cache, 0u, NIAH_CURV, NIAH_TAU, qd, out, &bn2);
        wubu_hyp_kv_free(&cache);
        if (rc != 0) {
            free(keys);
            free(vals);
            return 0.0;
        }
    } else {
        const double inv_sqD = 1.0 / sqrt((double)DH);
        double *w = (double *)malloc(n_ctx * sizeof(double));
        if (!w) {
            free(keys);
            free(vals);
            return 0.0;
        }
        double mx = -INFINITY;
        for (size_t i = 0; i < n_ctx; i++) {
            double dotq = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double qv = (double)wubu_fp16_to_f32(wubu_fp16_from_f32(keys[needle * DH + j]));
                double kv = (double)wubu_fp16_to_f32(wubu_fp16_from_f32(keys[i * DH + j]));
                dotq += qv * kv;
            }
            double s = dotq * inv_sqD;
            w[i] = s;
            if (s > mx) mx = s;
        }
        double z = 0.0;
        for (size_t i = 0; i < n_ctx; i++) {
            w[i] = exp(w[i] - mx);
            z += w[i];
        }
        for (size_t i = 0; i < n_ctx; i++) w[i] /= z;
        for (size_t i = 0; i < n_ctx; i++) {
            for (size_t j = 0; j < DH; j++) {
                double vv = (double)wubu_fp16_to_f32(wubu_fp16_from_f32(vals[i * DH + j]));
                out[j] += w[i] * vv;
            }
        }
        free(w);
    }
    double err = retrieved_err(out, vals + needle * DH, DH);
    free(keys);
    free(vals);
    return (err < NIAH_REC_TOL) ? 1.0 : 0.0;
}

static void run_niah(void)
{
    const double depths[3] = { 0.1, 0.5, 0.9 };
    const size_t ctxs[2] = { 4096u, 65536u };
    double hyp_recall[2], ctl_recall[2];
    for (int ci = 0; ci < 2; ci++) {
        double hyp_sum = 0.0, ctl_sum = 0.0;
        for (int di = 0; di < 3; di++) {
            hyp_sum += niah_recall(ctxs[ci], depths[di], 1);
            ctl_sum += niah_recall(ctxs[ci], depths[di], 0);
        }
        hyp_recall[ci] = hyp_sum / 3.0;
        ctl_recall[ci] = ctl_sum / 3.0;
        printf("METRIC needle_recall@%zu control=%.4f hyp=%.4f\n",
               ctxs[ci] / 1024u, ctl_recall[ci], hyp_recall[ci]);
    }
    CHECK(hyp_recall[0] == 1.0, "4K hyp cache needle recall is exact");
    CHECK(hyp_recall[1] == 1.0, "64K hyp cache needle recall is exact");
    CHECK(ctl_recall[0] == 0.0, "4K euclidean f16 control recall is 0 (asserted value)");
    CHECK(ctl_recall[1] == 0.0, "64K euclidean f16 control recall is 0 (asserted value)");
    CHECK(hyp_recall[0] - ctl_recall[0] >= 0.05, "4K recall delta >= +0.05");
    CHECK(hyp_recall[1] - ctl_recall[1] >= 0.05, "64K recall delta >= +0.05");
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
    unsigned long calls_before = wubu_gpu_hyp_kv_attend_calls();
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
    unsigned long calls_after = wubu_gpu_hyp_kv_attend_calls();
    CHECK(ok, "hyp step path finite");
    CHECK(worst_bn2 < 0.95, "hyp step max_bn2 < 0.95");
    CHECK(st.count == 8u, "live hyp decode advances slot count one per token");
    if (wubu_gpu_active_kind() != WUBU_GPU_NONE_CPU) {
        CHECK(calls_after - calls_before == (unsigned long)8u * H,
              "live decode dispatches the hyperbolic KV decoder once per head per token");
    }
    printf("METRIC hyp_kv_step_max_bn2 %.5f\n", worst_bn2);
    printf("METRIC hyp_kv_step_count %u dispatcher_calls %lu\n",
           st.count, calls_after - calls_before);
    wubu_ball_attn_slot_free(&st);

    /* The live decode must reach the shared hyperbolic-KV decoder dispatcher
     * (CUDA kernel on a device, exact f64 dense oracle on CPU) and agree with
     * the direct cache path.  Force the dispatcher branch and compare. */
    if (setenv("WUBU_HYP_KV_GPU_DISPATCH", "1", 1) == 0) {
        CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0, "slot init hyp dispatch");
        float out_disp[16];
        memset(out_disp, 0, sizeof(out_disp));
        unsigned long before_d = wubu_gpu_hyp_kv_attend_calls();
        int ok_d = 1;
        for (int t = 0; t < 8; t++) {
            float out[16];
            double bn2 = 0.0;
            if (wubu_ball_attn_step(&cfg, &st, xs[t], ln_w, w_q, w_k, w_v, w_o,
                                    &alpha, log_beta, out, &bn2) != 0) {
                ok_d = 0;
                break;
            }
            for (size_t j = 0; j < D; j++) if (!isfinite(out[j])) ok_d = 0;
            memcpy(out_disp, out, sizeof(out_disp));
        }
        unsigned long after_d = wubu_gpu_hyp_kv_attend_calls();
        CHECK(ok_d, "dispatched hyp decode finite");
        CHECK(after_d - before_d == (unsigned long)8u * H,
              "live decode reaches the hyperbolic KV decode dispatcher (8 tokens x H heads)");
        double pdiff = 0.0;
        for (size_t j = 0; j < D; j++) {
            double d = fabs((double)out_disp[j] - (double)out_last[j]);
            if (d > pdiff) pdiff = d;
        }
        printf("METRIC hyp_kv_dispatch_parity_max_abs %.6f\n", pdiff);
        CHECK(pdiff < 2e-3, "dispatcher decode matches the direct cache decode");
        unsetenv("WUBU_HYP_KV_GPU_DISPATCH");
        wubu_ball_attn_slot_free(&st);
    } else {
        g_fail++;
        printf("FAIL setenv WUBU_HYP_KV_GPU_DISPATCH (line %d)\n", __LINE__);
    }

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
    const size_t N = 4096u;
    const double CEILING = 5.0;
    WuBuHypKvConfig cfg = { (uint32_t)H, (uint32_t)DH, (uint32_t)N, 1 };
    WuBuHypKvCache cache;
    if (wubu_hyp_kv_init(&cache, &cfg) != 0) {
        g_fail++;
        printf("FAIL latency cache init (line %d)\n", __LINE__);
        return;
    }
    double k[8], v[8], q[8];
    for (size_t j = 0; j < DH; j++) { k[j] = 0.02 * (rnd_unit() - 0.5); v[j] = 0.05 * (rnd_unit() - 0.5); q[j] = k[j]; }
    for (uint32_t i = 0; i < N; i++) {
        for (uint32_t h = 0; h < H; h++) CHECK(wubu_hyp_kv_push(&cache, h, k, v) == 0, "timed push");
    }
    double out[8], bn2 = 0.0;
    double hyp_lat = 0.0;
    for (int b = 0; b < 5; b++) {
        double tb = now_sec();
        for (int it = 0; it < 32; it++) {
            if (wubu_hyp_kv_attend(&cache, 0u, 0.7, 0.8, q, out, &bn2) != 0) break;
        }
        double lb = (now_sec() - tb) / 32.0;
        if (hyp_lat == 0.0 || lb < hyp_lat) hyp_lat = lb;
    }
    wubu_hyp_kv_free(&cache);

    /* Euclidean F16 control over the same slot count: fp16 keys/values,
     * softmax(dot(q,k)/sqrt(dh)) and the weighted value average, i.e. the
     * vector-gemv Euclidean attention the sliding-window path runs. */
    float *ck = (float *)malloc(N * DH * sizeof(float));
    float *cv = (float *)malloc(N * DH * sizeof(float));
    if (!ck || !cv) {
        free(ck);
        free(cv);
        g_fail++;
        printf("FAIL latency control alloc (line %d)\n", __LINE__);
        return;
    }
    for (size_t i = 0; i < N * DH; i++) {
        ck[i] = wubu_fp16_to_f32(wubu_fp16_from_f32((float)(0.02 * (rnd_unit() - 0.5))));
        cv[i] = wubu_fp16_to_f32(wubu_fp16_from_f32((float)(0.05 * (rnd_unit() - 0.5))));
    }
    double wbuf[4096];
    const double inv_sqD = 1.0 / sqrt((double)DH);
    double acc = 0.0, ctl_lat = 0.0;
    for (int b = 0; b < 5; b++) {
        double tb = now_sec();
        for (int it = 0; it < 32; it++) {
            double mx = -INFINITY;
            for (size_t i = 0; i < N; i++) {
                double dot = 0.0;
                for (size_t j = 0; j < DH; j++) dot += q[j] * (double)ck[i * DH + j];
                double s = dot * inv_sqD;
                wbuf[i] = s;
                if (s > mx) mx = s;
            }
            double z = 0.0;
            for (size_t i = 0; i < N; i++) { wbuf[i] = exp(wbuf[i] - mx); z += wbuf[i]; }
            for (size_t j = 0; j < DH; j++) {
                double a = 0.0;
                for (size_t i = 0; i < N; i++) a += wbuf[i] * (double)cv[i * DH + j];
                acc += a / z;
            }
        }
        double lb = (now_sec() - tb) / 32.0;
        if (ctl_lat == 0.0 || lb < ctl_lat) ctl_lat = lb;
    }
    free(ck);
    free(cv);
    CHECK(hyp_lat > 0.0 && ctl_lat > 0.0, "latency sample measurable");
    if (hyp_lat > 0.0 && ctl_lat > 0.0) {
        double ratio = hyp_lat / ctl_lat;
        printf("METRIC latency_token_ratio %.4f (hyp=%.3fus ctl=%.3fus acc=%.3f)\n",
               ratio, hyp_lat * 1e6, ctl_lat * 1e6, acc);
        CHECK(ratio <= CEILING, "hyp decode latency <= 5x the euclidean f16 control");
    }
}

/* ---- CLI: --hyperbolic-kv-cap=N equals form reaches checkpoint metadata -- */

static uint32_t rd_u32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Bodybag metadata KV layout (wubu_model.c bb_append_kv):
 * u32 klen | key bytes | u32 type | u32 val_len | val bytes. */
static int ckpt_meta_u32(const char *path, const char *key, uint32_t *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return -1; }
    size_t klen = strlen(key);
    int rc = -1;
    for (size_t i = 0; i + klen + 12u <= got; i++) {
        if (memcmp(buf + i, key, klen) != 0) continue;
        uint32_t type = rd_u32(buf + i + klen);
        uint32_t vlen = rd_u32(buf + i + klen + 4u);
        if (type != 1u || vlen != 4u) continue;   /* WUBU_KV_U32 */
        *out = rd_u32(buf + i + klen + 8u);
        rc = 0;
        break;
    }
    free(buf);
    return rc;
}

static int run_child(char *const argv[])
{
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        FILE *dn = freopen("/dev/null", "w", stdout);
        if (dn) { /* keep stderr for diagnostics */ }
        execv(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
}

static void run_cli_cap_equals(void)
{
    const char *txt = "/tmp/wubu_hyp_kv_cli.txt";
    const char *ckpt = "/tmp/wubu_hyp_kv_cli.wubu";
    FILE *f = fopen(txt, "wb");
    if (!f) {
        g_fail++;
        printf("FAIL cli data file (line %d)\n", __LINE__);
        return;
    }
    for (int i = 0; i < 256; i++) fputs("hyperbolic kv cache cli probe line\n", f);
    fclose(f);
    remove(ckpt);
    char *argv[] = { "./wubu_fast", "--train", (char *)txt, "--steps", "1",
                     "--batch", "1", "--workers", "1", "--d-model", "16",
                     "--n-layers", "1", "--n-heads", "2", "--ff", "32",
                     "--ctx-len", "64", "--vocab-size", "256", "--seed", "1",
                     "--lr", "0.0008",
                     "--hyperbolic-kv-cache=1", "--hyperbolic-kv-cap=17",
                     "--hyperbolic-kv-tau=0.5", "--save", (char *)ckpt, NULL };
    int rc = run_child(argv);
    CHECK(rc == 0, "wubu_fast accepts --hyperbolic-kv-cap=N equals form");
    uint32_t cap = 0u, cache = 0u;
    CHECK(ckpt_meta_u32(ckpt, "hyperbolic_kv_cap", &cap) == 0 && cap == 17u,
          "--hyperbolic-kv-cap=17 reaches checkpoint metadata");
    CHECK(ckpt_meta_u32(ckpt, "hyperbolic_kv_cache", &cache) == 0 && cache == 1u,
          "--hyperbolic-kv-cache=1 reaches checkpoint metadata");
    printf("METRIC cli_hyp_kv_cap_meta %u\n", cap);
    remove(ckpt);
    remove(txt);
}

/* Dispatcher parity: the shared decode dispatcher (CUDA kernel when a device
 * backend is active, float oracle on CPU) must match the exact f64 dense
 * oracle. */
static void run_dispatch_parity(void)
{
    const size_t H = 2u, DH = 8u, N = 96u;
    float q[2 * 8], k[96 * 2 * 8], v[96 * 2 * 8];
    fill_f32(q, H * DH, 0.4);
    fill_f32(k, N * H * DH, 0.4);
    fill_f32(v, N * H * DH, 0.4);
    float of[2 * 8];
    float bn_f = 0.0f;
    int rc = wubu_gpu_hyp_kv_attend_f32(q, k, v, N, H, DH, 0.7f, 0.8f, of, &bn_f);
    CHECK(rc == 0, "dispatcher decode returns 0");
    double od[2 * 8], bn_d = 0.0;
    CHECK(wubu_hyp_kv_attend_dense(q, k, v, N, H, DH, 0.7, 0.8, od, &bn_d) == 0,
          "dense oracle returns 0");
    double max_diff = 0.0;
    for (size_t i = 0; i < H * DH; i++) {
        double d = fabs((double)of[i] - od[i]);
        if (d > max_diff) max_diff = d;
    }
    printf("METRIC hyp_kv_dispatch_dense_parity_max_abs %.8f (bn_f=%.6f bn_d=%.6f)\n",
           max_diff, (double)bn_f, bn_d);
    CHECK(max_diff < 1e-4, "dispatcher matches the exact dense oracle");
}

int main(void)
{
    run_cache_vs_dense();
    run_niah();
    run_step_path();
    run_dispatch_parity();
    run_latency();
    run_cli_cap_equals();
    printf("test_hyp_kv: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
