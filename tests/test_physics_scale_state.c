/*
 * test_physics_scale_state.c -- optimizer/EMA state continuity across morphisms.
 *
 * The scaling morphisms rebuild the parameter store with a layout-aware copy.
 * This suite pins the documented contract that surviving optimizer state
 * (AdamW m/v, Muon buffer, EMA shadow) is transferred across every growth and
 * shrink morphism, that newly created parameters start from a coherent state,
 * and that EMA-evaluated held-out BPC does not collapse after a scaling event.
 */
#include "wubu_physics_scale.h"
#include "wubu_model.h"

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

static uint64_t test_rng = 0x9e3779b97f4a7c15ULL;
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

static double eval_bpc(const WuBuModel *m, const uint8_t *val, size_t vlen)
{
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes_nograd(m, val, vlen, 2, &ev) != 0) return 1e9;
    return ev.bpc;
}

/* Mirrors the training loop's EMA evaluation (eval_bytes_with_ema). */
static double eval_bpc_ema(WuBuModel *m, const uint8_t *val, size_t vlen)
{
    if (!m->ema_params || m->ema_steps == 0u) return eval_bpc(m, val, vlen);
    float *saved = m->params;
    m->params = m->ema_params;
    double bpc = eval_bpc(m, val, vlen);
    m->params = saved;
    return bpc;
}

static void train_model(WuBuModel *m, const uint8_t *train, size_t tlen,
                        const uint8_t *val, size_t vlen, int steps,
                        double ema_decay)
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
    tc.ema_decay = ema_decay;
    WuBuTrainStats st;
    (void)wubu_train(m, train, tlen, val, vlen, &tc, &st);
}

static double block_l1(const float *buf, size_t off, size_t count)
{
    double s = 0.0;
    for (size_t i = 0; i < count; i++) {
        double v = (double)buf[off + i];
        if (!isfinite(v)) return -1.0;
        s += fabs(v);
    }
    return s;
}

static void seed_muon_state(WuBuModel *m)
{
    free(m->opt_muon);
    m->opt_muon = (float *)calloc(m->n_params, sizeof(float));
    for (size_t i = 0; i < m->n_params; i++)
        m->opt_muon[i] = (float)(0.25 * ((double)((test_next_u64() % 2001u)) / 1000.0 - 1.0));
}

static void test_growth_preserves_ema_and_muon(void)
{
    printf("\n=== Test 1: EMA + Muon state across growth ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 3141) == 0, "init tiny model (%zu params)", m.n_params);
    train_model(&m, train, tlen, val, vlen, 12, 0.9);
    CHECK(m.ema_params != NULL && m.ema_steps > 0u,
          "training created EMA shadow (steps=%llu)", (unsigned long long)m.ema_steps);
    seed_muon_state(&m);

    const size_t D = (size_t)m.cfg.d_model;
    const size_t F0 = (size_t)m.cfg.d_ff;
    const size_t emb_off = m.off_emb, emb_n = (size_t)m.cfg.vocab_size * D;
    const size_t l0_off = m.off_layers;
    double ema_emb0 = block_l1(m.ema_params, emb_off, emb_n);
    double muon_emb0 = block_l1(m.opt_muon, emb_off, emb_n);
    double ema_bpc0 = eval_bpc_ema(&m, val, vlen);
    uint64_t ema_steps0 = m.ema_steps;

    double d_ball = 0.0;
    int rc = wubu_scale_nest_ball(&m, NULL, &d_ball);
    CHECK(rc == 0 && m.ema_params != NULL, "nest_ball succeeded (delta=%.2e)", d_ball);
    CHECK(m.ema_steps == ema_steps0, "EMA step counter preserved (%llu)",
          (unsigned long long)m.ema_steps);
    CHECK(fabs(block_l1(m.ema_params, emb_off, emb_n) - ema_emb0) < 1e-6,
          "nest_ball preserves embedding EMA (%.6f vs %.6f)",
          block_l1(m.ema_params, emb_off, emb_n), ema_emb0);
    CHECK(fabs(block_l1(m.opt_muon, emb_off, emb_n) - muon_emb0) < 1e-6,
          "nest_ball preserves embedding Muon state (%.6f vs %.6f)",
          block_l1(m.opt_muon, emb_off, emb_n), muon_emb0);
    double ema_bpc1 = eval_bpc_ema(&m, val, vlen);
    CHECK(fabs(ema_bpc1 - ema_bpc0) < 1e-4,
          "nest_ball EMA-evaluated BPC unchanged (%.4f -> %.4f, delta=%.2e)",
          ema_bpc0, ema_bpc1, fabs(ema_bpc1 - ema_bpc0));
    {
        size_t nb = m.off_layers + (size_t)(m.cfg.n_layers - 1u) * m.layer_stride;
        double shell_ema = block_l1(m.ema_params, nb + m.lo_w_gate, F0 * D);
        double shell_muon = block_l1(m.opt_muon, nb + m.lo_w_gate, F0 * D);
        CHECK(shell_ema > 0.0, "new shell EMA is not zero-collapsed (L1=%.4f)", shell_ema);
        CHECK(shell_muon == 0.0, "new shell Muon state starts at zero (L1=%.4f)", shell_muon);
    }

    double ema_bpc_grow0 = ema_bpc1;
    double muon_l0_out = block_l1(m.opt_muon, l0_off + m.lo_w_out, D * D);
    double muon_l0_gate = block_l1(m.opt_muon, l0_off + m.lo_w_gate, F0 * D);
    double d_ffn = 0.0;
    rc = wubu_scale_widen_ffn(&m, (uint32_t)(F0 + 16u), NULL, &d_ffn);
    CHECK(rc == 0, "widen_ffn succeeded (delta=%.2e)", d_ffn);
    CHECK(fabs(block_l1(m.opt_muon, l0_off + m.lo_w_out, D * D) - muon_l0_out) < 1e-6 &&
          fabs(block_l1(m.opt_muon, l0_off + m.lo_w_gate, F0 * D) - muon_l0_gate) < 1e-6,
          "widen_ffn preserves layer-0 Muon state on surviving blocks");
    double ema_bpc_grow1 = eval_bpc_ema(&m, val, vlen);
    CHECK(fabs(ema_bpc_grow1 - ema_bpc_grow0) < 1e-4,
          "widen_ffn EMA-evaluated BPC unchanged (%.4f -> %.4f, delta=%.2e)",
          ema_bpc_grow0, ema_bpc_grow1, fabs(ema_bpc_grow1 - ema_bpc_grow0));

    wubu_free(&m);
    free(train);
    free(val);
}

static void test_shrink_preserves_ema_and_muon(void)
{
    printf("\n=== Test 2: EMA + Muon state across shrink ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 4u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 2718) == 0, "init 4-shell model (%zu params)", m.n_params);
    train_model(&m, train, tlen, val, vlen, 12, 0.9);
    CHECK(m.ema_params != NULL && m.ema_steps > 0u, "EMA shadow present");
    seed_muon_state(&m);

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.energy_floor = 0.90;
    scfg.max_bpc_delta = 0.05;

    const size_t D = (size_t)m.cfg.d_model;
    const size_t peak_ff = m.cfg.d_ff / 2u;
    const size_t l0 = m.off_layers;
    const uint32_t f0_full = m.cfg.d_ff;
    double *ema_rows = (double *)malloc((size_t)f0_full * sizeof(double));
    double *muon_rows = (double *)malloc((size_t)f0_full * sizeof(double));
    for (uint32_t j = 0; j < f0_full; j++) {
        ema_rows[j] = block_l1(m.ema_params, l0 + m.lo_w_gate + (size_t)j * D, D);
        muon_rows[j] = block_l1(m.opt_muon, l0 + m.lo_w_gate + (size_t)j * D, D);
    }
    double ema_bpc0 = eval_bpc_ema(&m, val, vlen);

    WuBuFoldReport fr;
    memset(&fr, 0, sizeof(fr));
    int rc = wubu_scale_fold_ffn(&m, (uint32_t)peak_ff, &scfg, NULL, val, vlen, &fr);
    CHECK(rc == 0 && m.ema_params != NULL,
          "fold_ffn %u -> %zu (energy=%.4f)", cfg.d_ff, peak_ff, fr.retained_energy);
    int ema_kept_ok = 1, muon_kept_ok = 1;
    uint8_t *used_e = (uint8_t *)calloc((size_t)f0_full, 1u);
    uint8_t *used_m = (uint8_t *)calloc((size_t)f0_full, 1u);
    for (uint32_t k = 0; k < peak_ff; k++) {
        double ev = block_l1(m.ema_params, l0 + m.lo_w_gate + (size_t)k * D, D);
        double mv = block_l1(m.opt_muon, l0 + m.lo_w_gate + (size_t)k * D, D);
        int found_e = 0, found_m = 0;
        for (uint32_t j = 0; j < f0_full; j++) {
            if (!found_e && !used_e[j] && fabs(ema_rows[j] - ev) < 1e-6) {
                found_e = 1; used_e[j] = 1u;
            }
            if (!found_m && !used_m[j] && fabs(muon_rows[j] - mv) < 1e-6) {
                found_m = 1; used_m[j] = 1u;
            }
        }
        if (!found_e) ema_kept_ok = 0;
        if (!found_m) muon_kept_ok = 0;
    }
    CHECK(ema_kept_ok, "fold_ffn preserves EMA of kept gate rows");
    CHECK(muon_kept_ok, "fold_ffn preserves Muon state of kept gate rows");
    free(used_e); free(used_m); free(ema_rows); free(muon_rows);
    CHECK(block_l1(m.ema_params, l0 + m.lo_w_down, peak_ff * D) > 0.0,
          "fold_ffn refit w_down has non-zero EMA shadow");
    double ema_bpc1 = eval_bpc_ema(&m, val, vlen);
    CHECK(isfinite(ema_bpc1) && ema_bpc1 < ema_bpc0 + 0.5,
          "fold_ffn keeps EMA-evaluated BPC sane (%.4f -> %.4f)", ema_bpc0, ema_bpc1);

    /* merge_ball must carry EMA/Muon for the surviving shells. */
    {
        uint32_t nl = m.cfg.n_layers;
        double ema_old[WUBU_MODEL_MAX_LAYERS];
        double muon_old[WUBU_MODEL_MAX_LAYERS];
        for (uint32_t l = 0; l < nl; l++) {
            ema_old[l] = block_l1(m.ema_params, m.off_layers + (size_t)l * m.layer_stride,
                                  m.layer_stride);
            muon_old[l] = block_l1(m.opt_muon, m.off_layers + (size_t)l * m.layer_stride,
                                   m.layer_stride);
        }
        WuBuMergeReport mr;
        memset(&mr, 0, sizeof(mr));
        rc = wubu_scale_merge_ball_best(&m, &scfg, val, vlen, &mr);
        CHECK(rc == 0, "merge_ball_best fused shell %u (%u -> %u layers)",
              mr.removed_layer, nl, m.cfg.n_layers);
        int ema_ok = 1, muon_ok = 1;
        for (uint32_t l = 0; l < m.cfg.n_layers; l++) {
            uint32_t src = (l < mr.removed_layer) ? l : (l + 1u);
            double e = block_l1(m.ema_params, m.off_layers + (size_t)l * m.layer_stride,
                                m.layer_stride);
            double u = block_l1(m.opt_muon, m.off_layers + (size_t)l * m.layer_stride,
                                m.layer_stride);
            /* The parent of the removed shell absorbs projections, so allow a
             * small delta on that single surviving layer. */
            uint32_t parent = (mr.removed_layer > 0u) ? (mr.removed_layer - 1u) : 0u;
            if (l != parent && fabs(e - ema_old[src]) > 1e-3) ema_ok = 0;
            if (l != parent && fabs(u - muon_old[src]) > 1e-3) muon_ok = 0;
        }
        CHECK(ema_ok, "merge_ball preserves surviving-layer EMA");
        CHECK(muon_ok, "merge_ball preserves surviving-layer Muon state");
    }
    CHECK(m.ema_steps > 0u, "merge_ball preserves ema_steps");

    wubu_free(&m);
    free(train);
    free(val);
}

static void test_fold_resets_refit_down_moments(void)
{
    printf("\n=== Test 3: Fold resets stale moments on refit W_down ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 1618) == 0, "init fold model");
    train_model(&m, train, tlen, val, vlen, 12, 0.9);

    /* Non-zero AdamW moments on the layer-0 w_down block. */
    for (size_t i = 0; i < m.n_params; i++) {
        m.opt_m[i] = 0.5f;
        m.opt_v[i] = 0.25f;
    }

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.energy_floor = 0.90;
    uint32_t peak_ff = cfg.d_ff / 2u;
    WuBuFoldReport fr;
    memset(&fr, 0, sizeof(fr));
    int rc = wubu_scale_fold_ffn(&m, peak_ff, &scfg, NULL, val, vlen, &fr);
    CHECK(rc == 0, "fold succeeded (energy=%.4f)", fr.retained_energy);

    size_t db = m.off_layers + m.lo_w_down;
    double m_down = block_l1(m.opt_m, db, (size_t)peak_ff * m.cfg.d_model);
    double v_down = block_l1(m.opt_v, db, (size_t)peak_ff * m.cfg.d_model);
    CHECK(m_down == 0.0 && v_down == 0.0,
          "refit W_down moments reset (opt_m L1=%.3f, opt_v L1=%.3f)", m_down, v_down);
    /* Kept gate rows keep their carried moments. */
    double m_gate = block_l1(m.opt_m, m.off_layers + m.lo_w_gate,
                             (size_t)peak_ff * m.cfg.d_model);
    CHECK(m_gate > 0.0, "kept gate moments preserved (L1=%.3f)", m_gate);

    wubu_free(&m);
    free(train);
    free(val);
}

static void test_apply_preserves_ema(void)
{
    printf("\n=== Test 4: Guarded wubu_scale_apply preserves EMA ===\n");
    uint8_t *train = (uint8_t *)malloc(2500u);
    uint8_t *val = (uint8_t *)malloc(1200u);
    size_t tlen = build_corpus(train, 2500u);
    size_t vlen = build_corpus(val, 1200u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4242) == 0, "init apply model");
    train_model(&m, train, tlen, val, vlen, 12, 0.9);
    seed_muon_state(&m);
    double ema_bpc0 = eval_bpc_ema(&m, val, vlen);
    double muon_emb0 = block_l1(m.opt_muon, m.off_emb, (size_t)m.cfg.vocab_size * m.cfg.d_model);

    WuBuScaleConfig acfg;
    wubu_scale_config_default(&acfg);
    acfg.mode = WUBU_SCALE_MODE_GROW;
    acfg.max_bpc_delta = 0.05;
    acfg.logit_parity_tol = 1e-4;
    acfg.interior_bound = 0.80;
    acfg.ffn_step = 16u;

    WuBuScaleDecision dec;
    memset(&dec, 0, sizeof(dec));
    dec.kind = WUBU_SCALE_GROW_FFN;
    dec.target_ffn = cfg.d_ff + 16u;
    WuBuScaleDecision eff;
    memset(&eff, 0, sizeof(eff));
    int rc = wubu_scale_apply(&m, &dec, &acfg, val, vlen, &eff);
    CHECK(rc == 0 && eff.kind == WUBU_SCALE_GROW_FFN && m.cfg.d_ff == dec.target_ffn,
          "scale_apply applied GROW_FFN (%u -> %u)", cfg.d_ff, m.cfg.d_ff);
    double ema_bpc1 = eval_bpc_ema(&m, val, vlen);
    CHECK(fabs(ema_bpc1 - ema_bpc0) < 1e-4,
          "scale_apply keeps EMA-evaluated BPC exact (%.4f -> %.4f)",
          ema_bpc0, ema_bpc1);
    CHECK(fabs(block_l1(m.opt_muon, m.off_emb, (size_t)m.cfg.vocab_size * m.cfg.d_model)
               - muon_emb0) < 1e-6,
          "scale_apply preserves Muon state");

    /* A rejected morphism rolls back to the snapshot, EMA included. */
    WuBuScaleDecision bad;
    memset(&bad, 0, sizeof(bad));
    bad.kind = WUBU_SCALE_SHRINK_FFN;
    bad.target_ffn = 4u;
    memset(&eff, 0, sizeof(eff));
    rc = wubu_scale_apply(&m, &bad, &acfg, val, vlen, &eff);
    CHECK(rc == 0 && eff.kind == WUBU_SCALE_HOLD,
          "invalid shrink rejected and reported as HOLD (rc=%d)", rc);
    double ema_bpc2 = eval_bpc_ema(&m, val, vlen);
    CHECK(fabs(ema_bpc2 - ema_bpc1) < 1e-6,
          "rollback restores EMA shadow (%.4f -> %.4f)", ema_bpc1, ema_bpc2);

    wubu_free(&m);
    free(train);
    free(val);
}

int main(void)
{
    printf("=== WuBu Physics-Scale Optimizer/EMA State Tests ===\n");
    test_growth_preserves_ema_and_muon();
    test_shrink_preserves_ema_and_muon();
    test_fold_resets_refit_down_moments();
    test_apply_preserves_ema();
    printf("\n=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}