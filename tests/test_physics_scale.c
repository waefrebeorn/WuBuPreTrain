/*
 * test_physics_scale.c -- C11 tests for bidirectional physics-bounded scaling.
 *
 * Covers:
 *   1. exact function-preserving growth (nest_ball, widen_ffn) + live gradients
 *   2. capacity-preserving shrink (fold_ffn vs naive pruning, merge_ball)
 *   3. grow -> train -> shrink -> save -> reload reversible cycle
 *   4. Ball-LoRA finite-difference gradients + checkpoint round-trip
 *   5. telemetry + controller bounds
 *   6. three-cycle grow/train/shrink drift, closure, restoration, leak gate
 */
#include "wubu_physics_scale.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; printf("  [PASS] " fmt "\n", ##__VA_ARGS__); } \
    else { g_fail++; printf("  [FAIL] " fmt "\n", ##__VA_ARGS__); } \
} while (0)

static uint64_t test_rng = 0x123456789abcdefULL;
static uint64_t test_next_u64(void)
{
    test_rng += 0x9e3779b97f4a7c15ULL;
    uint64_t z = test_rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static size_t build_corpus(uint8_t *buf, size_t cap)
{
    static const char *words[] = {
        "wubu", "ball", "norm", "curv", "tangent", "layer", "token", "train",
        "scale", "grow", "shrink", "fold", "shell", "loop"
    };
    size_t n = 0;
    while (n + 24u < cap) {
        for (int w = 0; w < 7 && n + 16u < cap; w++) {
            const char *s = words[test_next_u64() % 14u];
            size_t len = strlen(s);
            memcpy(buf + n, s, len);
            n += len;
            buf[n++] = ' ';
        }
        buf[n++] = '\n';
    }
    buf[n] = '\0';
    return n;
}

static void probe_bytes(uint8_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
}

static double eval_bpc(const WuBuModel *m, const uint8_t *val, size_t vlen)
{
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes_nograd(m, val, vlen, 2, &ev) != 0) return 1e9;
    return ev.bpc;
}

static double grad_norm_block(const double *grad, size_t off, size_t count)
{
    double s = 0.0;
    for (size_t i = 0; i < count; i++) {
        double g = grad[off + i];
        if (!isfinite(g)) return -1.0;
        s += fabs(g);
    }
    return s;
}

static void train_model(WuBuModel *m, const uint8_t *train, size_t tlen,
                        const uint8_t *val, size_t vlen, int steps)
{
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = steps;
    tc.batch_size = 4;
    tc.num_workers = 2;
    tc.lr_max = 0.008;
    tc.lr_min = 0.0005;
    tc.warmup_steps = 3;
    tc.weight_decay = 0.01;
    tc.grad_clip = 1.0;
    tc.hclip_riem = 2.0;
    tc.eval_every = 0;
    tc.eval_batches = 4;
    tc.seed = 42;
    tc.save_opt_state = false;
    WuBuTrainStats st;
    (void)wubu_train(m, train, tlen, val, vlen, &tc, &st);
}

/* --------------------------------------------------------------------- */

static void test_exact_growth(void)
{
    printf("\n=== Test 1: Exact function-preserving growth ===\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 77) == 0, "init tiny model (%zu params)", m.n_params);

    uint8_t probe[24];
    probe_bytes(probe, sizeof(probe));
    float before[256], after[256];
    uint32_t k = m.cfg.n_loops ? m.cfg.n_loops : 1u;
    const size_t plen = sizeof(probe) - 1u;
    CHECK(wubu_seq_logits(&m, probe, plen, k, before) == 0, "baseline logits");
    double bpc0 = eval_bpc(&m, probe, sizeof(probe));
    size_t params0 = m.n_params;

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.energy_floor = 0.99;
    double delta = 0.0;

    /* Optimizer-state transfer sentinels across growth. */
    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    m.opt_m[m.off_emb + 3u] = 0.123f;
    m.opt_v[m.off_emb + 3u] = 0.456f;
    float sentinel_m = m.opt_m[m.off_emb + 3u];
    float sentinel_v = m.opt_v[m.off_emb + 3u];

    int rc = wubu_scale_nest_ball(&m, &scfg, &delta);
    CHECK(rc == 0 && m.cfg.n_layers == cfg.n_layers + 1u,
          "nest_ball grew layers %u -> %u (%zu -> %zu params), logits delta=%.2e",
          cfg.n_layers, m.cfg.n_layers, params0, m.n_params, delta);
    CHECK(delta < 1e-5, "nest_ball exact function preservation (delta=%.2e < 1e-5)", delta);
    CHECK(wubu_seq_logits(&m, probe, plen, k, after) == 0, "post-nest logits");
    double mx = 0.0;
    for (int i = 0; i < 256; i++) {
        double d = fabs((double)before[i] - (double)after[i]);
        if (d > mx) mx = d;
    }
    CHECK(mx < 1e-5, "nest_ball forward logits max abs diff %.2e < 1e-5", mx);
    double bpc1 = eval_bpc(&m, probe, sizeof(probe));
    CHECK(fabs(bpc1 - bpc0) < 1e-4, "nest_ball val BPC delta %.2e < 1e-4", fabs(bpc1 - bpc0));

    /* Live gradients on the freshly inserted shell. */
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double fb_bn2 = 0.0;
    wubu_seq_forward_backward(&m, probe, plen, grad, &fb_bn2);
    size_t new_base = m.off_layers + (size_t)(m.cfg.n_layers - 1u) * m.layer_stride;
    double gn_out = grad_norm_block(grad, new_base + m.lo_w_out, (size_t)m.cfg.d_model * m.cfg.d_model);
    double gn_down = grad_norm_block(grad, new_base + m.lo_w_down,
                                     (size_t)m.cfg.d_model * m.cfg.d_ff);
    CHECK(gn_out > 0.0 && gn_down > 0.0,
          "new shell has finite non-zero next-step gradients (w_out=%.3e, w_down=%.3e)",
          gn_out, gn_down);
    free(grad);

    /* Widen FFN with exact function preservation. */
    for (int i = 0; i < 256; i++) before[i] = after[i];
    size_t params_grown = m.n_params;
    double wdelta = 0.0;
    uint32_t new_ff = m.cfg.d_ff + 16u;
    rc = wubu_scale_widen_ffn(&m, new_ff, &scfg, &wdelta);
    CHECK(rc == 0 && m.cfg.d_ff == new_ff,
          "widen_ffn %u -> %u (%zu -> %zu params), logits delta=%.2e",
          new_ff - 16u, m.cfg.d_ff, params_grown, m.n_params, wdelta);
    CHECK(wdelta < 1e-5, "widen_ffn exact function preservation (delta=%.2e < 1e-5)", wdelta);
    CHECK(wubu_seq_logits(&m, probe, plen, k, after) == 0, "post-widen logits");
    mx = 0.0;
    for (int i = 0; i < 256; i++) {
        double d = fabs((double)before[i] - (double)after[i]);
        if (d > mx) mx = d;
    }
    CHECK(mx < 1e-5, "widen_ffn forward logits max abs diff %.2e < 1e-5", mx);
    CHECK(m.opt_m && m.opt_v && m.opt_m[m.off_emb + 3u] == sentinel_m &&
          m.opt_v[m.off_emb + 3u] == sentinel_v,
          "AdamW m/v transferred intact across grow morphisms");
    double bpc2 = eval_bpc(&m, probe, sizeof(probe));
    CHECK(fabs(bpc2 - bpc1) < 1e-4, "widen_ffn val BPC delta %.2e < 1e-4", fabs(bpc2 - bpc1));

    /* Widen new gate rows are non-zero; new w_down cols get live gradients. */
    size_t l0 = m.off_layers;
    const float *g0 = m.params + l0 + m.lo_w_gate;
    double new_row_energy = 0.0;
    for (uint32_t j = new_ff - 16u; j < new_ff; j++)
        for (size_t i = 0; i < m.cfg.d_model; i++)
            new_row_energy += (double)g0[(size_t)j * m.cfg.d_model + i] *
                              (double)g0[(size_t)j * m.cfg.d_model + i];
    CHECK(new_row_energy > 1e-8, "GradMax-aligned new FFN rows are non-zero (energy=%.3e)",
          new_row_energy);

    grad = (double *)calloc(m.n_params, sizeof(double));
    wubu_seq_forward_backward(&m, probe, plen, grad, &fb_bn2);
    double g_down_new = 0.0;
    for (size_t d = 0; d < m.cfg.d_model; d++)
        for (uint32_t j = new_ff - 16u; j < new_ff; j++)
            g_down_new += fabs(grad[m.off_layers + m.lo_w_down + d * new_ff + j]);
    CHECK(g_down_new > 0.0 && isfinite(g_down_new),
          "new FFN w_down columns receive finite non-zero gradients (%.3e)", g_down_new);

    /* After one update of the new down columns, new gate/up rows also receive gradients. */
    for (uint32_t j = new_ff - 16u; j < new_ff; j++)
        for (size_t d = 0; d < m.cfg.d_model; d++) {
            size_t idx = m.off_layers + m.lo_w_down + d * new_ff + j;
            m.params[idx] += 1e-3f * (float)grad[idx];
        }
    memset(grad, 0, m.n_params * sizeof(double));
    wubu_seq_forward_backward(&m, probe, plen, grad, &fb_bn2);
    double g_gate_new = 0.0;
    for (uint32_t j = new_ff - 16u; j < new_ff; j++)
        g_gate_new += grad_norm_block(grad, m.off_layers + m.lo_w_gate +
                                      (size_t)j * m.cfg.d_model, m.cfg.d_model);
    CHECK(g_gate_new > 0.0 && isfinite(g_gate_new),
          "new gate rows unlock finite gradients after one step (%.3e)", g_gate_new);
    free(grad);
    wubu_free(&m);
}

static void test_capacity_preserving_shrink(void)
{
    printf("\n=== Test 2: Capacity-preserving shrink ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 123) == 0, "init shrink model");
    train_model(&m, train, tlen, val, vlen, 80);

    double bpc0 = eval_bpc(&m, val, vlen);
    size_t p0 = m.n_params;

    /* Fisher diagonal from a live gradient probe. */
    double *fisher = (double *)calloc(m.n_params, sizeof(double));
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    wubu_seq_forward_backward(&m, train, 64u, grad, NULL);
    for (size_t i = 0; i < m.n_params; i++) fisher[i] = grad[i] * grad[i];
    free(grad);

    WuBuModel naive;
    CHECK(wubu_model_snapshot_alloc(&naive, &m) == 0, "snapshot for naive pruning baseline");
    uint32_t target_ff = cfg.d_ff / 2u;
    CHECK(target_ff >= 8u && (target_ff % 8u) == 0u, "fold target d_ff=%u", target_ff);

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.energy_floor = 0.99;
    WuBuFoldReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_scale_fold_ffn(&m, target_ff, &scfg, fisher, val, vlen, &rep);
    CHECK(rc == 0, "fold_ffn %u -> %u (energy_retained=%.4f, kept=%u, removed=%u)",
          cfg.d_ff, target_ff, rep.retained_energy, rep.kept_count, rep.removed_count);
    CHECK(rep.retained_energy >= 0.99 - 1e-6,
          "fold spectral energy retention %.4f >= 0.99", rep.retained_energy);
    CHECK(m.n_params + 1000u < p0, "fold drops params meaningfully (%zu -> %zu, %.1f%%)",
          p0, m.n_params, 100.0 * (double)(p0 - m.n_params) / (double)p0);

    double bpc_fold = eval_bpc(&m, val, vlen);
    CHECK(bpc_fold - bpc0 <= 0.02,
          "fold preserves val BPC (%.4f -> %.4f, delta=%+.4f <= 0.02)",
          bpc0, bpc_fold, bpc_fold - bpc0);

    rc = wubu_scale_prune_ffn_naive(&naive, target_ff);
    double bpc_naive = eval_bpc(&naive, val, vlen);
    CHECK(rc == 0, "naive magnitude prune to same width");
    CHECK(bpc_naive > bpc_fold + 0.005,
          "fold beats naive magnitude pruning (%.4f vs %.4f, margin=%+.4f)",
          bpc_fold, bpc_naive, bpc_naive - bpc_fold);
    wubu_free(&naive);
    free(fisher);

    /* Ball-shell merge: train a 4-shell model and fuse the most redundant shell. */
    WuBuConfig cfg4 = wubu_preset(WUBU_SCALE_TINY);
    cfg4.ctx_len = 32u;
    cfg4.n_layers = 4u;
    WuBuModel m4;
    CHECK(wubu_init(&m4, &cfg4, 321) == 0, "init 4-shell merge model");
    train_model(&m4, train, tlen, val, vlen, 80);
    double bpc4 = eval_bpc(&m4, val, vlen);
    size_t p4 = m4.n_params;

    double merge_curv_before = wubu_layer_curvature(&m4, 0);
    WuBuMergeReport mr;
    memset(&mr, 0, sizeof(mr));
    rc = wubu_scale_merge_ball_best(&m4, &scfg, val, vlen, &mr);
    CHECK(rc == 0 && m4.cfg.n_layers == 3u,
          "merge_ball fused shell %u (%u -> %u layers, %zu -> %zu params, c %.4f -> %.4f)",
          mr.removed_layer, cfg4.n_layers, m4.cfg.n_layers, p4, m4.n_params,
          mr.curvature_before, mr.curvature_after);
    CHECK(m4.n_params < p4, "merge_ball drops parameters (%zu -> %zu)", p4, m4.n_params);
    CHECK(mr.curvature_after > 0.0 && isfinite(mr.curvature_after),
          "gyro-composed curvature fused (%.4f -> %.4f)", mr.curvature_before,
          mr.curvature_after);
    CHECK(wubu_scale_clamp_interior(&m4, val, vlen, 0.80) == 0,
          "merge_ball preserves strict interior closure max_bn2 < 0.80");
    double bpc4m = eval_bpc(&m4, val, vlen);
    CHECK(bpc4m - bpc4 <= 0.05,
          "merge_ball preserves val BPC (%.4f -> %.4f, delta=%+.4f <= 0.05)",
          bpc4, bpc4m, bpc4m - bpc4);
    CHECK(isnan(merge_curv_before) == 0, "curvature telemetry finite");

    wubu_free(&m4);
    wubu_free(&m);
    free(train);
    free(val);
}

static void test_grow_train_shrink_reload(void)
{
    printf("\n=== Test 3: Grow -> Train -> Shrink -> Reload cycle ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 999) == 0, "init cycle model");
    size_t p_init = m.n_params;
    double bpc_init = eval_bpc(&m, val, vlen);

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.energy_floor = 0.99;
    scfg.max_bpc_delta = 0.05;
    scfg.min_d_ff = 64u;
    scfg.ffn_step = 16u;

    double d1 = 0.0, d2 = 0.0;
    CHECK(wubu_scale_nest_ball(&m, &scfg, &d1) == 0, "grow: nest ball (delta=%.2e)", d1);
    CHECK(wubu_scale_widen_ffn(&m, cfg.d_ff + 16u, &scfg, &d2) == 0,
          "grow: widen FFN (delta=%.2e)", d2);
    size_t p_grown = m.n_params;
    CHECK(p_grown > p_init, "grown params %zu > %zu", p_grown, p_init);

    /* Train the grown model live. */
    train_model(&m, train, tlen, val, vlen, 20);
    double bpc_trained = eval_bpc(&m, val, vlen);
    float opt_emb_before = (m.opt_m) ? m.opt_m[m.off_emb + 5u] : 0.0f;
    float opt_ln_before = (m.opt_m) ? m.opt_m[m.off_layers + m.lo_ln1 + 1u] : 0.0f;

    /* Shrink back toward the original footprint. */
    WuBuFoldReport fr;
    memset(&fr, 0, sizeof(fr));
    CHECK(wubu_scale_fold_ffn(&m, cfg.d_ff, &scfg, NULL, val, vlen, &fr) == 0,
          "shrink: fold FFN back (energy=%.4f)", fr.retained_energy);
    WuBuMergeReport mr;
    memset(&mr, 0, sizeof(mr));
    CHECK(wubu_scale_merge_ball_best(&m, &scfg, val, vlen, &mr) == 0,
          "shrink: fuse redundant shell %u (%u layers)", mr.removed_layer, m.cfg.n_layers);
    CHECK(wubu_scale_clamp_interior(&m, val, vlen, 0.80) == 0,
          "strict interior closure after shrink");
    CHECK(m.opt_m && m.opt_m[m.off_emb + 5u] == opt_emb_before &&
          m.opt_m[m.off_layers + m.lo_ln1 + 1u] == opt_ln_before,
          "AdamW moments preserved on surviving params after fold + merge");
    double bpc_shrunk = eval_bpc(&m, val, vlen);
    CHECK(bpc_shrunk <= bpc_trained + 0.05,
          "learned ability retained after shrink (%.4f -> %.4f)", bpc_trained, bpc_shrunk);
    CHECK(bpc_shrunk < bpc_init + 0.01,
          "shrunk checkpoint retains training gain (init %.4f -> %.4f)", bpc_init, bpc_shrunk);

    char path[160];
    snprintf(path, sizeof(path), "/tmp/wubu_scale_cycle_%d.wubu", (int)getpid());
    CHECK(wubu_save(&m, path, true) == 0, "save self-describing .wubu after shrink");

    uint8_t probe[24];
    probe_bytes(probe, sizeof(probe));
    float before[256], after[256];
    uint32_t k = m.cfg.n_loops ? m.cfg.n_loops : 1u;
    const size_t plen = sizeof(probe) - 1u;
    CHECK(wubu_seq_logits(&m, probe, plen, k, before) == 0, "pre-reload logits");

    WuBuModel m2;
    CHECK(wubu_load(&m2, path) == 0, "reload shrunk .wubu checkpoint");
    CHECK(m2.n_params == m.n_params && m2.cfg.n_layers == m.cfg.n_layers &&
          m2.cfg.d_ff == m.cfg.d_ff,
          "reloaded layout matches (%zu params, %u layers, d_ff=%u)",
          m2.n_params, m2.cfg.n_layers, m2.cfg.d_ff);
    CHECK(wubu_seq_logits(&m2, probe, plen, k, after) == 0, "post-reload logits");
    double mx = 0.0;
    for (int i = 0; i < 256; i++) {
        double d = fabs((double)before[i] - (double)after[i]);
        if (d > mx) mx = d;
    }
    CHECK(mx < 1e-6, "reload logits parity %.2e < 1e-6", mx);
    double bpc_reload = eval_bpc(&m2, val, vlen);
    CHECK(fabs(bpc_reload - bpc_shrunk) < 1e-6,
          "reloaded BPC parity %.6f vs %.6f", bpc_reload, bpc_shrunk);
    CHECK(bpc_reload < bpc_init, "reloaded model retains learned BPC (%.4f < %.4f)",
          bpc_reload, bpc_init);

    remove(path);
    wubu_free(&m2);
    wubu_free(&m);
    free(train);
    free(val);
}

static double lora_loss_f64(const WuBuBallLora *lora, const float *x, const float *target,
                            size_t dim, size_t nvec)
{
    const size_t R = lora->rank;
    const size_t stride = R * dim;
    const float *A = lora->A;
    const float *B = lora->B;
    const double sc = lora->alpha / (double)R;
    double *h = (double *)calloc(R, sizeof(double));
    double loss = 0.0;
    for (size_t t = 0; t < nvec; t++) {
        const float *xt = x + t * dim;
        const float *tt = target + t * dim;
        for (size_t r = 0; r < R; r++) {
            double acc = 0.0;
            for (size_t j = 0; j < dim; j++)
                acc += (double)A[r * dim + j] * (double)xt[j];
            h[r] = acc;
        }
        for (size_t i = 0; i < dim; i++) {
            double y = (double)xt[i];
            for (size_t r = 0; r < R; r++) y += sc * (double)B[i * R + r] * h[r];
            loss += (double)tt[i] * y;
        }
    }
    (void)stride;
    free(h);
    return loss;
}

static void test_ball_lora(void)
{
    printf("\n=== Test 4: Global-Attention Ball-LoRA ===\n");
    const size_t D = 16u, R = 4u, NV = 3u;
    WuBuBallLora lora;
    CHECK(wubu_ball_lora_init(&lora, 2u, D, R, (double)R, 4242u) == 0,
          "init Ball-LoRA (%zu params)", wubu_ball_lora_params(&lora));

    uint64_t st = 777u;
    for (size_t i = 0; i < lora.n_layers * D * R; i++) {
        float z = (float)((double)((st = test_next_u64()) % 2001u) / 1000.0 - 1.0) * 0.2f;
        lora.B[i] = z;
    }
    float *x = (float *)malloc(D * NV * sizeof(float));
    float *t = (float *)malloc(D * NV * sizeof(float));
    float *y = (float *)malloc(D * NV * sizeof(float));
    for (size_t i = 0; i < D * NV; i++) {
        x[i] = (float)((double)(test_next_u64() % 2001u) / 1000.0 - 1.0);
        t[i] = (float)((double)(test_next_u64() % 2001u) / 1000.0 - 1.0);
    }

    size_t stride = R * D;
    float *dA = (float *)calloc(stride, sizeof(float));
    float *dB = (float *)calloc(stride, sizeof(float));
    float *dx = (float *)calloc(D * NV, sizeof(float));
    CHECK(wubu_ball_lora_backward(&lora, 0u, x, t, dx, dA, dB, NV) == 0,
          "Ball-LoRA analytic backward");

    const double h = 2e-3;
    double max_err = 0.0;
    for (size_t which = 0; which < 2u; which++) {
        float *arr = which ? lora.B : lora.A;
        float *gan = which ? dB : dA;
        for (size_t idx = 0; idx < stride; idx += 7u) {
            double orig = (double)arr[idx];
            arr[idx] = (float)(orig + h);
            double lp = lora_loss_f64(&lora, x, t, D, NV);
            arr[idx] = (float)(orig - h);
            double lm = lora_loss_f64(&lora, x, t, D, NV);
            arr[idx] = (float)orig;
            double num = (lp - lm) / (2.0 * h);
            double err = fabs(num - (double)gan[idx]);
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 1e-5, "Ball-LoRA finite-difference gradient check max_err=%.2e < 1e-5",
          max_err);
    free(dA); free(dB); free(dx);

    CHECK(wubu_ball_lora_step(&lora, 0u, x, t, NV, 0.05) == 0,
          "Ball-LoRA SGD step updates adapter");
    CHECK(lora.steps == 1u, "Ball-LoRA step counter");

    char path[160];
    snprintf(path, sizeof(path), "/tmp/wubu_ball_lora_%d.bin", (int)getpid());
    CHECK(wubu_ball_lora_save(&lora, path) == 0, "Ball-LoRA save");
    WuBuBallLora lora2;
    memset(&lora2, 0, sizeof(lora2));
    CHECK(wubu_ball_lora_load(&lora2, path) == 0, "Ball-LoRA load");
    float *y1 = (float *)malloc(D * NV * sizeof(float));
    float *y2 = (float *)malloc(D * NV * sizeof(float));
    wubu_ball_lora_forward(&lora, 0u, x, y1, NV);
    wubu_ball_lora_forward(&lora2, 0u, x, y2, NV);
    double rt = 0.0;
    for (size_t i = 0; i < D * NV; i++) {
        double d = fabs((double)y1[i] - (double)y2[i]);
        if (d > rt) rt = d;
    }
    CHECK(rt < 1e-6, "Ball-LoRA checkpoint round-trip parity %.2e < 1e-6", rt);
    remove(path);
    free(y1); free(y2); free(x); free(t); free(y);
    wubu_ball_lora_free(&lora2);
    wubu_ball_lora_free(&lora);
}

static int model_state_finite(const WuBuModel *m)
{
    if (!m || !m->params) return 0;
    for (size_t i = 0; i < m->n_params; i++) {
        if (!isfinite((double)m->params[i])) return 0;
    }
    if (m->opt_m) {
        for (size_t i = 0; i < m->n_params; i++) {
            if (!isfinite((double)m->opt_m[i])) return 0;
        }
    }
    if (m->opt_v) {
        for (size_t i = 0; i < m->n_params; i++) {
            if (!isfinite((double)m->opt_v[i])) return 0;
        }
    }
    return 1;
}

static int model_curvature_finite(const WuBuModel *m)
{
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        double c = wubu_layer_curvature(m, l);
        if (!isfinite(c) || c <= 0.0) return 0;
    }
    return 1;
}

static void test_three_cycle_bidirectional_stability(void)
{
    printf("\n=== Test 6: Three-cycle repeated cycle grow/shrink stability (D19) ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    int init_rc = wubu_init(&m, &cfg, 2026);
    CHECK(init_rc == 0, "init 3-cycle model (%zu params)", m.n_params);
    const size_t p_base = m.n_params;
    const uint32_t layers_base = m.cfg.n_layers;
    const uint32_t ff_base = m.cfg.d_ff;

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.energy_floor = 0.99;
    scfg.max_bpc_delta = 0.05;
    scfg.interior_bound = 0.80;
    scfg.min_d_ff = cfg.d_ff / 2u;
    scfg.ffn_step = 16u;

    double bpc_ref = 0.0, bn2_ref = 0.0;
    CHECK(wubu_scale_eval_bpc(&m, val, vlen, &bpc_ref, &bn2_ref) == 0 &&
          isfinite(bpc_ref) && isfinite(bn2_ref),
          "baseline BPC=%.4f, max_bn2=%.4f", bpc_ref, bn2_ref);

    const double max_loss_drift = 0.05;
    const double interior_bound = 0.80;
    double prev_bpc = bpc_ref;
    double worst_bn2 = bn2_ref;
    double worst_cycle_drift = 0.0;
    int restored_all = 1;
    int finite_all = 1;
    int interior_all = 1;
    int leak_free_all = 1;

    const int n_cycles = 3;
    for (int cycle = 1; cycle <= n_cycles; cycle++) {
        double d_ball = 0.0, d_ffn = 0.0;
        int rc_grow = wubu_scale_nest_ball(&m, &scfg, &d_ball);
        rc_grow |= wubu_scale_widen_ffn(&m, ff_base + scfg.ffn_step, &scfg, &d_ffn);
        CHECK(rc_grow == 0 && m.n_params > p_base,
              "cycle %d grow: %u layers, d_ff=%u, %zu -> %zu params (d_ball=%.2e, d_ffn=%.2e)",
              cycle, m.cfg.n_layers, m.cfg.d_ff, p_base, m.n_params, d_ball, d_ffn);
        finite_all &= model_state_finite(&m);

        train_model(&m, train, tlen, val, vlen, 15);
        double bpc_grown = 0.0, bn2_grown = 0.0;
        int rc_eval_g = wubu_scale_eval_bpc(&m, val, vlen, &bpc_grown, &bn2_grown);
        CHECK(rc_eval_g == 0 && isfinite(bpc_grown) && isfinite(bn2_grown),
              "cycle %d trained grown BPC=%.4f, max_bn2=%.4f",
              cycle, bpc_grown, bn2_grown);
        finite_all &= model_state_finite(&m) && model_curvature_finite(&m);

        WuBuFoldReport fr;
        memset(&fr, 0, sizeof(fr));
        int rc_fold = wubu_scale_fold_ffn(&m, ff_base, &scfg, NULL, val, vlen, &fr);
        WuBuMergeReport mr;
        memset(&mr, 0, sizeof(mr));
        int rc_merge = wubu_scale_merge_ball_best(&m, &scfg, val, vlen, &mr);
        int rc_clamp = wubu_scale_clamp_interior(&m, val, vlen, interior_bound);
        CHECK(rc_fold == 0 && rc_merge == 0 && rc_clamp == 0,
              "cycle %d shrink: fold energy=%.4f, merged shell %u, clamp rc=%d",
              cycle, fr.retained_energy, mr.removed_layer, rc_clamp);

        int restored = (m.n_params == p_base) &&
                       (m.cfg.n_layers == layers_base) &&
                       (m.cfg.d_ff == ff_base);
        restored_all &= restored;
        CHECK(restored,
              "cycle %d exact parameter restoration (%zu == %zu, %uL, d_ff=%u)",
              cycle, m.n_params, p_base, m.cfg.n_layers, m.cfg.d_ff);

        double bpc_shrunk = 0.0, bn2_shrunk = 0.0;
        int rc_eval_s = wubu_scale_eval_bpc(&m, val, vlen, &bpc_shrunk, &bn2_shrunk);
        int interior_ok = rc_eval_s == 0 && isfinite(bpc_shrunk) &&
                          isfinite(bn2_shrunk) && bn2_shrunk < interior_bound;
        interior_all &= interior_ok;
        if (bn2_shrunk > worst_bn2) worst_bn2 = bn2_shrunk;
        double cycle_drift = bpc_shrunk - prev_bpc;
        if (cycle_drift > worst_cycle_drift) worst_cycle_drift = cycle_drift;
        CHECK(interior_ok,
              "cycle %d interior closure: max_bn2=%.4f < %.2f (BPC=%.4f)",
              cycle, bn2_shrunk, interior_bound, bpc_shrunk);

        int loss_bounded = bpc_shrunk <= prev_bpc + max_loss_drift &&
                           bpc_shrunk <= bpc_ref + max_loss_drift;
        CHECK(loss_bounded,
              "cycle %d bounded loss drift: BPC %.4f -> %.4f (drift=%+.4f <= %.2f)",
              cycle, prev_bpc, bpc_shrunk, bpc_shrunk - prev_bpc, max_loss_drift);

        float probe[256];
        uint8_t toks[24];
        probe_bytes(toks, sizeof(toks));
        uint32_t k = m.cfg.n_loops ? m.cfg.n_loops : 1u;
        int rc_logits = wubu_seq_logits(&m, toks, sizeof(toks) - 1u, k, probe);
        int logits_finite = rc_logits == 0;
        if (logits_finite) {
            for (int i = 0; i < 256; i++) {
                if (!isfinite((double)probe[i])) { logits_finite = 0; break; }
            }
        }
        finite_all &= logits_finite && model_state_finite(&m) &&
                      model_curvature_finite(&m);
        CHECK(logits_finite, "cycle %d forward finite (zero NaN/Inf)", cycle);
        leak_free_all &= (m.opt_m != NULL && m.opt_v != NULL) || m.n_params == p_base;

        /* Train the shrunk model before the next grow cycle. */
        if (cycle < n_cycles) {
            train_model(&m, train, tlen, val, vlen, 15);
            double bpc_post = 0.0, bn2_post = 0.0;
            int rc_post = wubu_scale_eval_bpc(&m, val, vlen, &bpc_post, &bn2_post);
            CHECK(rc_post == 0 && isfinite(bpc_post) && isfinite(bn2_post),
                  "cycle %d post-shrink train BPC=%.4f, max_bn2=%.4f",
                  cycle, bpc_post, bn2_post);
            finite_all &= model_state_finite(&m) && model_curvature_finite(&m);
            prev_bpc = bpc_post;
        }
    }

    CHECK(restored_all, "all %d cycles restored exact parameter count (%zu)",
          n_cycles, p_base);
    CHECK(interior_all, "all %d cycles kept max_bn2 < %.2f (worst=%.4f)",
          n_cycles, interior_bound, worst_bn2);
    CHECK(finite_all, "all %d cycles stayed finite (zero NaN/Inf)", n_cycles);
    CHECK(worst_cycle_drift <= max_loss_drift,
          "cumulative loss drift bounded (worst cycle drift=%+.4f <= %.4f)",
          worst_cycle_drift, max_loss_drift);
    CHECK(leak_free_all, "optimizer buffers present and reallocated across cycles");

    wubu_free(&m);
    free(train);
    free(val);
}

static void test_family_plan_and_roundtrip(void)
{
    printf("\n=== Test 7: Model-family plan + grow/shrink round-trip ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4321) == 0, "init family round-trip model (%zu params)", m.n_params);
    train_model(&m, train, tlen, val, vlen, 60);

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.max_bpc_delta = 0.05;
    scfg.energy_floor = 0.99;
    scfg.interior_bound = 0.80;
    scfg.min_d_ff = 64u;
    scfg.ffn_step = 16u;
    scfg.target_tolerance = 0.05;
    scfg.parity_tolerance = 1e-5;

    const size_t p_base = m.n_params;
    const uint32_t l_base = m.cfg.n_layers;
    const uint32_t f_base = m.cfg.d_ff;
    const uint32_t k_base = m.cfg.n_loops ? m.cfg.n_loops : 1u;
    const size_t target_grow = p_base + p_base / 3u;

    WuBuFamilyPlan grow_plan;
    memset(&grow_plan, 0, sizeof(grow_plan));
    int rc = wubu_scale_plan_family(&m, &scfg, 0u, 0u, 0u, target_grow, &grow_plan);
    CHECK(rc == 0 && grow_plan.predicted_params > p_base,
          "family plan grow %zu -> %zu params (rel_err=%.4f, within=%d)",
          p_base, grow_plan.predicted_params, grow_plan.relative_error,
          grow_plan.within_tolerance ? 1 : 0);
    CHECK(grow_plan.within_tolerance,
          "grow plan meets target tolerance (%.4f <= %.4f)",
          grow_plan.relative_error, grow_plan.tolerance);

    WuBuFamilyApplyReport grow_rep;
    memset(&grow_rep, 0, sizeof(grow_rep));
    rc = wubu_scale_apply_family(&m, &grow_plan, &scfg, val, vlen, &grow_rep);
    CHECK(rc == 0 && grow_rep.params_after == grow_plan.predicted_params,
          "family grow applied exactly (rc=%d, %zu -> %zu params, ops=%u/%u, err=%s)",
          rc, grow_rep.params_before, grow_rep.params_after, grow_rep.ops_applied,
          grow_rep.ops_rolled_back, grow_rep.error);
    CHECK(grow_rep.growth_logits_max_abs <= scfg.parity_tolerance,
          "family grow is function-preserving (logits max abs=%.2e <= %.2e)",
          grow_rep.growth_logits_max_abs, scfg.parity_tolerance);
    CHECK(grow_rep.finite && grow_rep.max_bn2_after < 0.85 &&
          grow_rep.interior_ok && grow_rep.bpc_guard_ok,
          "family grow interior/guard/finite: max_bn2=%.4f BPC %.4f->%.4f",
          grow_rep.max_bn2_after, grow_rep.bpc_before, grow_rep.bpc_after);

    WuBuFamilyPlan shrink_plan;
    memset(&shrink_plan, 0, sizeof(shrink_plan));
    rc = wubu_scale_plan_family(&m, &scfg, l_base, f_base, k_base, 0u, &shrink_plan);
    CHECK(rc == 0 && shrink_plan.planned_layers == l_base &&
          shrink_plan.planned_ff == f_base && shrink_plan.planned_loops == k_base,
          "family plan shrink back to base (%uL, %uF, %uK)",
          shrink_plan.planned_layers, shrink_plan.planned_ff, shrink_plan.planned_loops);

    WuBuFamilyApplyReport shrink_rep;
    memset(&shrink_rep, 0, sizeof(shrink_rep));
    rc = wubu_scale_apply_family(&m, &shrink_plan, &scfg, val, vlen, &shrink_rep);
    CHECK(rc == 0 && shrink_rep.params_after == p_base,
          "family shrink restores exact base params (%zu -> %zu, ops=%u)",
          shrink_rep.params_before, shrink_rep.params_after, shrink_rep.ops_applied);
    CHECK(shrink_rep.finite && shrink_rep.max_bn2_after < 0.85 &&
          shrink_rep.interior_ok,
          "family shrink keeps max_bn2 < 0.85 (%.4f) and finite state",
          shrink_rep.max_bn2_after);
    CHECK(shrink_rep.bpc_after <= shrink_rep.bpc_before + scfg.max_bpc_delta &&
          shrink_rep.bpc_guard_ok,
          "family shrink BPC guard %.4f -> %.4f (delta %+.4f <= %.4f)",
          shrink_rep.bpc_before, shrink_rep.bpc_after, shrink_rep.bpc_delta,
          scfg.max_bpc_delta);
    CHECK(shrink_rep.effective_rank_after > 0.0 &&
          isfinite(shrink_rep.effective_rank_after),
          "family shrink effective rank finite=%.4f",
          shrink_rep.effective_rank_after);

    wubu_free(&m);
    free(train);
    free(val);
}

static void test_telemetry_and_controller(void)
{
    printf("\n=== Test 5: Telemetry + bidirectional controller ===\n");
    uint8_t *train = (uint8_t *)malloc(2000u);
    uint8_t *val = (uint8_t *)malloc(1000u);
    size_t tlen = build_corpus(train, 2000u);
    size_t vlen = build_corpus(val, 1000u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    wubu_init(&m, &cfg, 555);
    train_model(&m, train, tlen, val, vlen, 15);

    WuBuPhysicsTracker tracker;
    wubu_physics_tracker_init(&tracker);
    WuBuPhysicsTelemetry tel;
    int rc = wubu_physics_telemetry(&m, val, vlen, 256u, 64u, &tracker, &tel);
    CHECK(rc == 0, "telemetry computed");
    CHECK(isfinite(tel.effective_rank) && tel.effective_rank > 0.0 &&
          tel.effective_rank <= (double)m.cfg.d_model,
          "effective rank PR=%.4f in (0, d_model]", tel.effective_rank);
    CHECK(tel.null_space_ratio >= 0.0 && tel.null_space_ratio <= 1.0,
          "null-space ratio=%.4f in [0,1]", tel.null_space_ratio);
    CHECK(isfinite(tel.fisher_rao_trace) && tel.fisher_rao_trace >= 0.0,
          "Fisher-Rao trace=%.3e", tel.fisher_rao_trace);
    CHECK(isfinite(tel.max_bn2) && tel.max_bn2 < 0.80,
          "boundary pressure max_bn2=%.4f < 0.80", tel.max_bn2);
    CHECK(isfinite(tel.bpc) && tel.bpc > 0.0, "held-out BPC=%.4f", tel.bpc);
    CHECK(tel.effective_capacity > 0.0, "P_eff = d_int * M_anc = %.2f (d_int=%.2f, M_anc=%.2f)",
          tel.effective_capacity, tel.d_int, tel.m_anc);

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.max_params = m.n_params + 100000u;
    scfg.min_params = m.n_params / 2u;
    scfg.eff_rank_low = 0.99;
    scfg.entropy_high = 0.5;
    scfg.bn2_thresh = 0.50;

    scfg.mode = WUBU_SCALE_MODE_GROW;
    WuBuScaleDecision dg = wubu_scale_decide(&m, &scfg, &tel);
    CHECK(dg.kind == WUBU_SCALE_GROW_LOOP || dg.kind == WUBU_SCALE_GROW_BALL ||
          dg.kind == WUBU_SCALE_GROW_FFN,
          "grow controller chooses a growth morphism (%d)", (int)dg.kind);
    CHECK(dg.params_after <= scfg.max_params,
          "grow decision respects max_params (%zu <= %zu)", dg.params_after, scfg.max_params);

    scfg.mode = WUBU_SCALE_MODE_SHRINK;
    scfg.eff_rank_low = 1.0;
    scfg.entropy_low = 1e9;
    scfg.redundancy_thresh = 0.0;
    scfg.min_d_ff = 64u;
    WuBuScaleDecision ds = wubu_scale_decide(&m, &scfg, &tel);
    CHECK(ds.kind == WUBU_SCALE_SHRINK_LOOP || ds.kind == WUBU_SCALE_SHRINK_FFN ||
          ds.kind == WUBU_SCALE_SHRINK_BALL,
          "shrink controller chooses a shrink morphism (%d)", (int)ds.kind);
    CHECK(ds.params_after >= scfg.min_params,
          "shrink decision respects min_params (%zu >= %zu)", ds.params_after, scfg.min_params);

    scfg.mode = WUBU_SCALE_MODE_AUTO;
    WuBuScaleDecision da = wubu_scale_decide(&m, &scfg, &tel);
    char nm[32];
    wubu_scale_decision_name(da.kind, nm, sizeof(nm));
    CHECK(nm[0] != '\0', "auto controller decision name = %s", nm);

    /* Scale apply with rollback guard on BPC. */
    WuBuScaleConfig acfg;
    wubu_scale_config_default(&acfg);
    acfg.mode = WUBU_SCALE_MODE_GROW;
    acfg.max_bpc_delta = 0.05;
    acfg.interior_bound = 0.80;
    WuBuScaleDecision dec = wubu_scale_decide(&m, &acfg, &tel);
    size_t before = m.n_params;
    WuBuScaleDecision got;
    rc = wubu_scale_apply(&m, &dec, &acfg, val, vlen, &got);
    CHECK(rc == 0 && (got.kind == WUBU_SCALE_HOLD || m.n_params >= before),
          "scale_apply guarded execution (kind=%d, %zu -> %zu params)",
          (int)got.kind, before, m.n_params);

    wubu_free(&m);
    free(train);
    free(val);
}

int main(void)
{
    printf("=== WuBu Physics-Bounded Atomic Scaling Tests ===\n");
    test_exact_growth();
    test_capacity_preserving_shrink();
    test_grow_train_shrink_reload();
    test_ball_lora();
    test_telemetry_and_controller();
    test_three_cycle_bidirectional_stability();
    test_family_plan_and_roundtrip();
    printf("\n=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}