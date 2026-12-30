/*
 * test_physics_bidir_live.c -- Live bidirectional physics-bounded scaling.
 *
 * Exercises the code paths that the live `wubu_fast --physics-scale` loop uses:
 *   1. telemetry -> controller -> guarded apply for grow and shrink
 *   2. exact logit parity for growth morphisms (max_logit_delta < 1e-4)
 *   3. BPC continuity across a grow -> train -> shrink round-trip
 *   4. loss-curvature stall grow and loss-degradation shrink triggers
 *   5. live JSON telemetry (params, FLOPs, peak RSS, max_bn2)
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

static uint64_t test_rng = 0x51ed270b9a1c3d4fULL;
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
    size_t n = 0u;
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
    tc.seed = 91;
    tc.save_opt_state = false;
    WuBuTrainStats st;
    (void)wubu_train(m, train, tlen, val, vlen, &tc, &st);
}

static double probe_logit_delta(const WuBuModel *before, const WuBuModel *after,
                                const uint8_t *probe, size_t n)
{
    double delta = 0.0;
    if (wubu_scale_logits_delta(before, after, probe, n, &delta) != 0) return 1e9;
    return delta;
}

static void disable_all_triggers(WuBuScaleConfig *cfg)
{
    cfg->eff_rank_high = 2.0;
    cfg->eff_rank_low = -1.0;
    cfg->bn2_thresh = 2.0;
    cfg->entropy_high = 1e9;
    cfg->entropy_low = -1e9;
    cfg->fisher_high = 0.0;
    cfg->fisher_low = 0.0;
    cfg->redundancy_thresh = 2.0;
    cfg->stall_curv_vel = 0.0;
    cfg->stall_bpc_slope = 0.0;
    cfg->degrade_bpc_slope = 0.0;
}

static void test_live_grow_shrink_roundtrip(void)
{
    printf("\n=== Test 1: Live grow -> shrink round-trip parity + BPC continuity ===\n");
    uint8_t *train = (uint8_t *)malloc(4000u);
    uint8_t *val = (uint8_t *)malloc(2048u);
    size_t tlen = build_corpus(train, 4000u);
    size_t vlen = build_corpus(val, 2048u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4242) == 0, "init tiny model (%zu params)", m.n_params);
    train_model(&m, train, tlen, val, vlen, 12);

    const size_t params0 = m.n_params;
    const uint32_t ff0 = m.cfg.d_ff;
    WuBuPhysicsTracker tracker;
    wubu_physics_tracker_init(&tracker);
    WuBuPhysicsTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    CHECK(wubu_physics_telemetry(&m, val, vlen, 256u, 64u, &tracker, &tel) == 0,
          "live telemetry computed (eff_rank=%.4f, bpc=%.4f, max_bn2=%.4f)",
          tel.effective_rank_fraction, tel.bpc, tel.max_bn2);

    size_t probe_n = (size_t)m.cfg.ctx_len;
    if (probe_n > vlen) probe_n = vlen;
    uint8_t probe[64];
    for (size_t i = 0u; i < probe_n; i++) probe[i] = val[i];
    double bpc0 = 0.0, bn2_0 = 0.0;
    CHECK(wubu_scale_eval_bpc(&m, val, vlen, &bpc0, &bn2_0) == 0,
          "baseline BPC=%.4f max_bn2=%.4f", bpc0, bn2_0);

    /* ---- Grow through the real controller (effective-rank saturation). ---- */
    WuBuScaleConfig gcfg;
    wubu_scale_config_default(&gcfg);
    disable_all_triggers(&gcfg);
    gcfg.mode = WUBU_SCALE_MODE_AUTO;
    gcfg.eff_rank_high = 0.0;
    gcfg.max_params = params0 + 200000u;
    gcfg.min_params = params0 / 2u;
    gcfg.ffn_step = 16u;
    gcfg.max_bpc_delta = 0.05;
    WuBuScaleDecision gdec = wubu_scale_decide(&m, &gcfg, &tel);
    CHECK(gdec.kind == WUBU_SCALE_GROW_FFN,
          "controller chooses GROW_FFN on rank saturation (kind=%d)", (int)gdec.kind);

    WuBuModel snap;
    CHECK(wubu_model_snapshot_alloc(&snap, &m) == 0, "snapshot before growth");
    WuBuScaleDecision geff;
    CHECK(wubu_scale_apply(&m, &gdec, &gcfg, val, vlen, &geff) == 0,
          "guarded grow apply");
    double grow_delta = probe_logit_delta(&snap, &m, probe, probe_n);
    wubu_model_snapshot_free(&snap);
    CHECK(geff.kind == WUBU_SCALE_GROW_FFN && m.n_params > params0,
          "grow applied: %zu -> %zu params, d_ff %u -> %u",
          params0, m.n_params, ff0, m.cfg.d_ff);
    CHECK(grow_delta < 1e-4,
          "grow logit parity: max_logit_delta=%.3e < 1e-4", grow_delta);
    double bpc_grown = 0.0, bn2_grown = 0.0;
    CHECK(wubu_scale_eval_bpc(&m, val, vlen, &bpc_grown, &bn2_grown) == 0,
          "post-grow BPC=%.4f max_bn2=%.4f", bpc_grown, bn2_grown);
    CHECK(fabs(bpc_grown - bpc0) < 1e-4,
          "grow BPC continuity: %.4f -> %.4f (delta=%.2e)",
          bpc0, bpc_grown, fabs(bpc_grown - bpc0));

    /* ---- Train the grown model, then shrink it back through the controller. ---- */
    train_model(&m, train, tlen, val, vlen, 10);
    double bpc_mid = 0.0, bn2_mid = 0.0;
    CHECK(wubu_scale_eval_bpc(&m, val, vlen, &bpc_mid, &bn2_mid) == 0,
          "trained grown BPC=%.4f max_bn2=%.4f", bpc_mid, bn2_mid);
    CHECK(isfinite(bpc_mid) && bpc_mid <= bpc_grown + 0.05,
          "grown training did not blow up BPC (%.4f -> %.4f)", bpc_grown, bpc_mid);

    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    disable_all_triggers(&scfg);
    scfg.mode = WUBU_SCALE_MODE_SHRINK;
    scfg.eff_rank_low = 1.0;
    scfg.ffn_step = 16u;
    scfg.min_d_ff = 64u;
    scfg.max_bpc_delta = 0.05;
    WuBuScaleDecision sdec = wubu_scale_decide(&m, &scfg, &tel);
    CHECK(sdec.kind == WUBU_SCALE_SHRINK_FFN,
          "controller chooses SHRINK_FFN on low effective rank (kind=%d)", (int)sdec.kind);
    WuBuScaleDecision seff;
    CHECK(wubu_scale_apply(&m, &sdec, &scfg, val, vlen, &seff) == 0,
          "guarded shrink apply");
    double bpc_shrunk = 0.0, bn2_shrunk = 0.0;
    CHECK(wubu_scale_eval_bpc(&m, val, vlen, &bpc_shrunk, &bn2_shrunk) == 0,
          "post-shrink BPC=%.4f max_bn2=%.4f", bpc_shrunk, bn2_shrunk);
    CHECK(m.n_params == params0 && m.cfg.d_ff == ff0,
          "shrink restored exact width/params (%zu == %zu, d_ff=%u)",
          m.n_params, params0, m.cfg.d_ff);
    CHECK(bpc_shrunk <= bpc_mid + 0.05,
          "shrink BPC continuity: %.4f -> %.4f (bound %.2f)",
          bpc_mid, bpc_shrunk, 0.05);
    CHECK(bn2_shrunk < 0.80, "shrunk interior closure max_bn2=%.4f < 0.80", bn2_shrunk);

    wubu_free(&m);
    free(train);
    free(val);
}

static void test_nest_ball_live_parity(void)
{
    printf("\n=== Test 2: Live ball nesting parity through guarded apply ===\n");
    uint8_t *train = (uint8_t *)malloc(3000u);
    uint8_t *val = (uint8_t *)malloc(1024u);
    size_t tlen = build_corpus(train, 3000u);
    size_t vlen = build_corpus(val, 1024u);

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 31337) == 0, "init model (%zu params)", m.n_params);
    train_model(&m, train, tlen, val, vlen, 8);

    WuBuPhysicsTracker tracker;
    wubu_physics_tracker_init(&tracker);
    WuBuPhysicsTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    CHECK(wubu_physics_telemetry(&m, val, vlen, 256u, 64u, &tracker, &tel) == 0,
          "telemetry computed");
    tel.max_bn2 = 0.95;

    WuBuScaleConfig bcfg;
    wubu_scale_config_default(&bcfg);
    disable_all_triggers(&bcfg);
    bcfg.mode = WUBU_SCALE_MODE_GROW;
    bcfg.bn2_thresh = 0.60;
    bcfg.max_params = m.n_params + 500000u;
    bcfg.max_bpc_delta = 0.05;
    bcfg.ball_step = 1u;
    WuBuScaleDecision dec = wubu_scale_decide(&m, &bcfg, &tel);
    CHECK(dec.kind == WUBU_SCALE_GROW_BALL,
          "controller chooses GROW_BALL on boundary pressure (kind=%d)", (int)dec.kind);

    const uint32_t layers0 = m.cfg.n_layers;
    WuBuModel snap;
    CHECK(wubu_model_snapshot_alloc(&snap, &m) == 0, "snapshot before nest");
    WuBuScaleDecision eff;
    CHECK(wubu_scale_apply(&m, &dec, &bcfg, val, vlen, &eff) == 0,
          "guarded nest_ball apply");
    size_t n = (size_t)m.cfg.ctx_len;
    if (n > vlen) n = vlen;
    double delta = probe_logit_delta(&snap, &m, val, n);
    wubu_model_snapshot_free(&snap);
    CHECK(eff.kind == WUBU_SCALE_GROW_BALL && m.cfg.n_layers == layers0 + 1u,
          "ball shell nested %u -> %u layers (%zu params)",
          layers0, m.cfg.n_layers, m.n_params);
    CHECK(delta < 1e-4, "nest_ball logit parity: max_logit_delta=%.3e < 1e-4", delta);

    wubu_free(&m);
    free(train);
    free(val);
}

static void test_stall_and_degrade_triggers(void)
{
    printf("\n=== Test 3: Loss-curvature stall + loss degradation triggers ===\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 32u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 2026) == 0, "init model (%zu params)", m.n_params);

    WuBuPhysicsTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.effective_rank_fraction = 0.1;
    tel.null_space_ratio = 0.9;
    tel.fisher_rao_trace = 1e-6;
    tel.max_bn2 = 0.1;
    tel.curvature_velocity = 1e-3;
    tel.bpc = 2.0;
    tel.bpc_slope = 0.0;
    tel.entropy = 0.1;
    tel.shell_redundancy = 0.0;

    WuBuScaleConfig cfg_g;
    wubu_scale_config_default(&cfg_g);
    disable_all_triggers(&cfg_g);
    cfg_g.mode = WUBU_SCALE_MODE_AUTO;
    cfg_g.stall_curv_vel = 1e-4;
    cfg_g.stall_bpc_slope = 1e-3;
    cfg_g.ffn_step = 16u;
    cfg_g.max_params = m.n_params + 200000u;
    WuBuScaleDecision d = wubu_scale_decide(&m, &cfg_g, &tel);
    CHECK(d.kind == WUBU_SCALE_GROW_FFN &&
          strstr(d.reason, "stall") != NULL,
          "loss-curvature stall triggers growth (%s)", d.reason);

    WuBuScaleConfig cfg_s;
    wubu_scale_config_default(&cfg_s);
    disable_all_triggers(&cfg_s);
    cfg_s.mode = WUBU_SCALE_MODE_AUTO;
    cfg_s.degrade_bpc_slope = 0.10;
    cfg_s.ffn_step = 16u;
    cfg_s.min_d_ff = 64u;
    WuBuPhysicsTelemetry tel_bad = tel;
    tel_bad.bpc_slope = 0.50;
    tel_bad.curvature_velocity = 0.0;
    WuBuScaleDecision ds = wubu_scale_decide(&m, &cfg_s, &tel_bad);
    CHECK(ds.kind == WUBU_SCALE_SHRINK_FFN &&
          strstr(ds.reason, "degradation") != NULL,
          "loss degradation triggers shrink (%s)", ds.reason);

    wubu_free(&m);
}

static void test_flops_and_rss(void)
{
    printf("\n=== Test 4: FLOPs estimator + peak RSS ===\n");
    WuBuConfig a = wubu_preset(WUBU_SCALE_TINY);
    a.attn_window = 64u;
    a.n_loops = 1u;
    WuBuConfig b = a;
    b.d_ff *= 2u;
    WuBuConfig c = a;
    c.n_layers *= 2u;
    WuBuConfig k = a;
    k.n_loops = 2u;

    double fa = wubu_scale_estimate_flops_per_token(&a);
    double fb = wubu_scale_estimate_flops_per_token(&b);
    double fc = wubu_scale_estimate_flops_per_token(&c);
    double fk = wubu_scale_estimate_flops_per_token(&k);
    CHECK(fa > 0.0 && isfinite(fa), "tiny FLOPs/token = %.1f", fa);
    CHECK(fb > fa, "wider FFN raises FLOPs (%.1f -> %.1f)", fa, fb);
    CHECK(fc > fa, "more layers raise FLOPs (%.1f -> %.1f)", fa, fc);
    double emb = 3.0 * 2.0 * (double)a.vocab_size * (double)a.d_model;
    CHECK(fabs((fk - emb) - 2.0 * (fa - emb)) < 1.0,
          "loop depth doubles the layer FLOPs (%.1f -> %.1f)", fa, fk);

    size_t rss = wubu_process_peak_rss_bytes();
    CHECK(rss > 0u, "peak RSS measured: %zu bytes (%.1f MiB)",
          rss, (double)rss / (1024.0 * 1024.0));
}

static int file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 0; }
    long n = ftell(fp);
    if (n < 0) { fclose(fp); return 0; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)n + 1u);
    if (!buf) { fclose(fp); return 0; }
    size_t got = fread(buf, 1u, (size_t)n, fp);
    fclose(fp);
    buf[got] = '\0';
    int ok = (strstr(buf, needle) != NULL);
    free(buf);
    return ok;
}

static void test_json_telemetry(void)
{
    printf("\n=== Test 5: Live JSON telemetry ===");
    printf("\n");
    WuBuScaleSummary sum;
    memset(&sum, 0, sizeof(sum));
    sum.params_start = 107842u;
    sum.params_final = 120130u;
    sum.tokens = 10240u;
    sum.flops_per_token = 466944.0;
    sum.flops_total = 4309647360.0;
    sum.peak_rss_bytes = 26759168u;
    sum.max_bn2 = 0.4774;
    sum.max_logit_delta = 0.0;
    sum.bpc_start = 5.0639;
    sum.bpc_final = 4.0119;
    sum.grow_events = 1u;

    WuBuScaleEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.step = 10u;
    snprintf(ev.kind, sizeof(ev.kind), "GROW_FFN");
    ev.params_before = 107842u;
    ev.params_after = 110914u;
    ev.max_logit_delta = 0.0;
    ev.bpc_before = 5.0639;
    ev.bpc_after = 5.0639;
    ev.max_bn2 = 0.4774;
    ev.effective_rank_fraction = 0.0295;
    ev.null_space_ratio = 0.9705;
    ev.fisher_rao_trace = 4.763e-5;
    ev.entropy = 5.098;
    ev.loops = 1u;
    snprintf(ev.reason, sizeof(ev.reason), "capacity saturated -> widen FFN \"quote\"");

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_scale_json_%ld.json", (long)getpid());
    int rc = wubu_scale_write_json(path, "auto", &sum, &ev, 1u);
    CHECK(rc == 0, "JSON telemetry written to %s", path);
    CHECK(file_contains(path, "\"schema\": \"wubu.physics_scale.live/1\""),
          "schema field present");
    CHECK(file_contains(path, "\"params_start\": 107842"), "params_start present");
    CHECK(file_contains(path, "\"params_final\": 120130"), "params_final present");
    CHECK(file_contains(path, "\"flops_total\": 4309647360.000000"), "flops_total present");
    CHECK(file_contains(path, "\"peak_rss_bytes\": 26759168"), "peak_rss_bytes present");
    CHECK(file_contains(path, "\"max_bn2\": 0.477400"), "max_bn2 present");
    CHECK(file_contains(path, "\"max_logit_delta\": 0.000000000e+00"),
          "max_logit_delta present");
    CHECK(file_contains(path, "\"kind\": \"GROW_FFN\""), "event kind present");
    CHECK(file_contains(path, "\\\"quote\\\""), "reason escaped as valid JSON");
    (void)remove(path);
}

int main(void)
{
    printf("=== WuBu Live Bidirectional Physics-Scale Tests ===\n");
    test_live_grow_shrink_roundtrip();
    test_nest_ball_live_parity();
    test_stall_and_degrade_triggers();
    test_flops_and_rss();
    test_json_telemetry();
    printf("\n=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
