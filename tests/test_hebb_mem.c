/*
 * test_hebb_mem.c -- strict numeric checks for the bounded Poincare-ball
 * Hebbian fast-weight memory and the SHA-256 update-provenance chain.
 */
#include "wubu_hebb_mem.h"
#include "wubu_continual_train.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; printf("  [PASS] " fmt "\n", ##__VA_ARGS__); } \
    else { g_fail++; printf("  [FAIL] " fmt "\n", ##__VA_ARGS__); } \
} while (0)

static const char *const k_support_ctx[] = {
    "alpha alpha", "beta beta", "gamma gamma", "delta delta",
    "aleph aleph", "beth beth", "gimel gimel", "daleth daleth"
};
static const uint32_t k_support_tgt[] = { 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
static const char *const k_independent_ctx[] = {
    "one two", "red green", "north south", "summer winter",
    "plato aristotle", "coffee tea", "river stone", "paper ink"
};

static int argmax_scores(const double *scores, uint32_t vocab, uint32_t *out)
{
    if (!scores || !out || vocab == 0u) return -1;
    uint32_t best = 0u;
    for (uint32_t i = 1u; i < vocab; i++)
        if (scores[i] > scores[best]) best = i;
    *out = best;
    return 0;
}

static int test_ball_and_gate(void)
{
    WuBuHebbCfg cfg;
    wubu_hebb_default_cfg(&cfg);
    cfg.n_feat = 32u;
    cfg.vocab = 16u;
    cfg.lr = 0.5;
    cfg.decay = 0.01;
    cfg.gate = 1.0;
    cfg.ball_radius = 0.90;
    cfg.seed = 7u;
    WuBuHebbMem *mem = wubu_hebb_new(&cfg);
    CHECK(mem != NULL, "memory allocation");
    if (!mem) return 1;

    for (uint32_t i = 0u; i < 512u; i++) {
        char ctx[64];
        snprintf(ctx, sizeof(ctx), "support token %u", i % 17u);
        (void)wubu_hebb_learn(mem, (const uint8_t *)ctx, strlen(ctx),
                              (uint32_t)(i % cfg.vocab));
    }
    double max_norm = 0.0, mean_norm = 0.0;
    wubu_hebb_norms(mem, &max_norm, &mean_norm);
    CHECK(max_norm < cfg.ball_radius, "ball bound max_norm %.6f < R %.6f",
          max_norm, cfg.ball_radius);
    CHECK(isfinite(mean_norm) && mean_norm <= max_norm,
          "finite mean norm %.6f <= max %.6f", mean_norm, max_norm);

    double before[16], after[16];
    wubu_hebb_read(mem, (const uint8_t *)"gate probe", 10u, before, cfg.vocab);
    CHECK(wubu_hebb_learn_gated(mem, (const uint8_t *)"gate probe", 10u, 3u, 0.0) == 0,
          "zero-gate write accepted");
    wubu_hebb_read(mem, (const uint8_t *)"gate probe", 10u, after, cfg.vocab);
    double d = 0.0;
    for (uint32_t v = 0u; v < cfg.vocab; v++) d += fabs(before[v] - after[v]);
    CHECK(d == 0.0, "gate=0 leaves all scores unchanged (delta %.3g)", d);

    wubu_hebb_free(mem);
    return 0;
}

static void build_support_memory(WuBuHebbMem *mem, uint32_t passes)
{
    for (uint32_t p = 0u; p < passes; p++) {
        for (size_t i = 0u; i < sizeof(k_support_ctx) / sizeof(k_support_ctx[0]); i++) {
            const char *ctx = k_support_ctx[i];
            (void)wubu_hebb_learn(mem, (const uint8_t *)ctx, strlen(ctx),
                                  k_support_tgt[i]);
        }
    }
}

static int test_support_vs_independent(void)
{
    WuBuHebbCfg cfg;
    wubu_hebb_default_cfg(&cfg);
    cfg.n_feat = 64u;
    cfg.vocab = 256u;
    cfg.lr = 0.4;
    cfg.decay = 0.02;
    cfg.gate = 1.0;
    cfg.ball_radius = 0.95;
    cfg.seed = 11u;
    WuBuHebbMem *mem = wubu_hebb_new(&cfg);
    CHECK(mem != NULL, "memory allocation for recall split");
    if (!mem) return 1;

    build_support_memory(mem, 32u);
    double scores[256];
    uint32_t support_hits = 0u;
    for (size_t i = 0u; i < sizeof(k_support_ctx) / sizeof(k_support_ctx[0]); i++) {
        wubu_hebb_read(mem, (const uint8_t *)k_support_ctx[i],
                       strlen(k_support_ctx[i]), scores, 256u);
        uint32_t pred = 0u;
        argmax_scores(scores, 256u, &pred);
        if (pred == k_support_tgt[i]) support_hits++;
    }
    uint32_t independent_hits = 0u;
    for (size_t i = 0u; i < sizeof(k_independent_ctx) / sizeof(k_independent_ctx[0]); i++) {
        wubu_hebb_read(mem, (const uint8_t *)k_independent_ctx[i],
                       strlen(k_independent_ctx[i]), scores, 256u);
        uint32_t pred = 0u;
        argmax_scores(scores, 256u, &pred);
        if (pred == k_support_tgt[i % (sizeof(k_support_tgt) / sizeof(k_support_tgt[0]))])
            independent_hits++;
    }
    printf("  [MEASURE] support recall %u/8 independent recall %u/8\n",
           support_hits, independent_hits);
    CHECK(support_hits == 8u, "support recall %u/8", support_hits);
    CHECK(independent_hits <= 2u, "independent recall not inflated (%u/8)",
          independent_hits);

    /* Persistence round-trip must preserve the association. */
    const char *path = "/tmp/wubu_hebb_mem_roundtrip.bin";
    CHECK(wubu_hebb_save(mem, path) == 0, "save sidecar");
    WuBuHebbMem *loaded = wubu_hebb_new(&cfg);
    CHECK(loaded != NULL && wubu_hebb_load(loaded, path) == 0,
          "load sidecar back inside the ball");
    if (loaded) {
        double a[256], b[256];
        wubu_hebb_read(mem, (const uint8_t *)k_support_ctx[0],
                       strlen(k_support_ctx[0]), a, 256u);
        wubu_hebb_read(loaded, (const uint8_t *)k_support_ctx[0],
                       strlen(k_support_ctx[0]), b, 256u);
        double diff = 0.0;
        for (uint32_t v = 0u; v < 256u; v++) diff += fabs(a[v] - b[v]);
        CHECK(diff < 1e-12, "sidecar round-trip exact (diff %.3g)", diff);
        wubu_hebb_free(loaded);
    }
    remove(path);
    wubu_hebb_free(mem);
    return 0;
}

static int test_sin_bounded_state(void)
{
    double s_clip = 0.0, s_sin = 0.0;
    const double gain = 1.7, bias = 0.3, drive = 2.4;
    double max_clip = 0.0, max_sin = 0.0;
    for (int i = 0; i < 1000; i++) {
        s_clip = s_clip + 0.1 * (drive - s_clip);
        if (s_clip > 1.0) s_clip = 1.0;
        if (s_clip < -1.0) s_clip = -1.0;
        s_sin = wubu_hebb_sin_state_step(s_sin, gain, bias + 0.05 * drive);
        if (fabs(s_clip) > max_clip) max_clip = fabs(s_clip);
        if (fabs(s_sin) > max_sin) max_sin = fabs(s_sin);
    }
    CHECK(max_clip <= 1.0 + 1e-12, "clip bound max_clip %.6f", max_clip);
    CHECK(max_sin <= 1.0 + 1e-12, "sin bound max_sin %.6f", max_sin);
    double x = 1e9;
    CHECK(fabs(wubu_hebb_sin_state_step(x, gain, bias)) <= 1.0,
          "sin step bounds a huge input");
    CHECK(wubu_hebb_sin_state_step(0.0, NAN, 0.0) == 0.0,
          "sin step fails closed on non-finite gain");
    return 0;
}

static int test_chain(void)
{
    WuBuChainLedger *log = wubu_chain_new();
    CHECK(log != NULL, "ledger allocation");
    if (!log) return 1;
    for (uint32_t i = 0u; i < 3u; i++) {
        WuBuChainRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.interaction_id = i + 1u;
        rec.state_before = 100u + i;
        rec.state_after = 200u + i;
        rec.admitted = 1u;
        rec.committed = i % 2u;
        rec.rolled_back = 1u - rec.committed;
        rec.target_bpc_before = 1.5 + 0.1 * i;
        rec.target_bpc_after = 1.4 + 0.1 * i;
        CHECK(wubu_chain_append(log, &rec) == 0, "append row %u", i);
    }
    CHECK(wubu_chain_verify(log) == 1, "genesis chain verifies");
    CHECK(wubu_chain_len(log) == 3u, "chain length 3");

    const char *path = "/tmp/wubu_chain_test.jsonl";
    CHECK(wubu_chain_write_jsonl(log, path) == 0, "write jsonl");
    WuBuChainLedger *loaded = wubu_chain_new();
    CHECK(loaded && wubu_chain_load_jsonl(loaded, path) == 0 &&
          wubu_chain_len(loaded) == 3u && wubu_chain_verify(loaded) == 1,
          "jsonl round-trip verifies");

    FILE *fp = fopen(path, "r+");
    if (fp) {
        char buf[2048];
        size_t n = fread(buf, 1, sizeof(buf) - 1u, fp);
        buf[n] = '\0';
        char *hit = strstr(buf, "\"committed\":0");
        if (hit) {
            hit[12] = '1';
            fseek(fp, 0, SEEK_SET);
            fwrite(buf, 1, n, fp);
        }
        fclose(fp);
    }
    WuBuChainLedger *tampered = wubu_chain_new();
    CHECK(tampered && wubu_chain_load_jsonl(tampered, path) != 0,
          "edited jsonl row is rejected");
    remove(path);
    wubu_chain_free(tampered);
    wubu_chain_free(loaded);
    wubu_chain_free(log);
    return 0;
}

static int test_continual_integration(void)
{
    static const char *const canary =
        "held-out canary: alpha beta gamma delta alpha beta gamma delta\n"
        "held-out canary: gamma delta alpha beta delta gamma beta alpha\n"
        "held-out canary: alpha gamma beta delta beta delta alpha gamma\n"
        "held-out canary: delta beta gamma alpha gamma alpha delta beta\n";
    static const char *const payload =
        "interaction: teach the sequence alpha beta gamma delta alpha beta gamma delta";
    static const char *const response =
        "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta";
    WuBuConfig mc = wubu_preset(WUBU_SCALE_TINY);
    mc.ctx_len = 32u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &mc, 1000u) == 0, "continual integration model init");
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    cfg.scale_enabled = false;
    cfg.adapt_steps = 2u;
    cfg.lr = 0.004;
    cfg.kl_anchor = 0.5;
    cfg.max_kl = 1.0;
    cfg.min_target_gain = 1e-4;
    cfg.max_canary_regression = 0.0;
    cfg.max_bn2_ceiling = 0.80;
    cfg.hebb_enabled = true;
    cfg.hebb_cfg.n_feat = 32u;
    cfg.hebb_cfg.lr = 0.4;
    cfg.hebb_cfg.decay = 0.02;
    cfg.hebb_cfg.gate = 1.0;
    cfg.hebb_cfg.ball_radius = 0.90;
    cfg.hebb_cfg.ctx_window = 8u;

    WuBuContinualInteraction inter;
    memset(&inter, 0, sizeof(inter));
    inter.payload = payload;
    inter.payload_len = strlen(payload);
    inter.response = response;
    inter.response_len = strlen(response);
    inter.reward = 1.0;
    inter.reward_verified = true;
    inter.interaction_id = 42u;
    WuBuContinualSession sess;
    wubu_continual_session_init(&sess);
    const char *path = "/tmp/wubu_hebb_ledger_int.jsonl";
    char apath[512];
    snprintf(apath, sizeof(apath), "%s.anchor", path);
    remove(path);
    remove(apath);
    CHECK(wubu_continual_session_set_ledger(&sess, path) == 0,
          "attach ledger path");
    WuBuContinualResult res;
    memset(&res, 0, sizeof(res));
    int rc = wubu_continual_interact(&m, &cfg, &inter,
                                     (const uint8_t *)canary, strlen(canary),
                                     NULL, 0u, &sess, &res);
    CHECK(rc == WUBU_CONTINUAL_TRAIN_OK && res.committed,
          "verified interaction committed (%s)", res.reason);
    CHECK(sess.chain != NULL && wubu_chain_len(sess.chain) == 1u &&
          wubu_chain_verify(sess.chain) == 1,
          "continual interaction appended a verifying chain row");
    CHECK(sess.hebb != NULL, "committed interaction populated fast weights");
    if (sess.hebb) {
        double maxn = 0.0;
        wubu_hebb_norms(sess.hebb, &maxn, NULL);
        CHECK(maxn < cfg.hebb_cfg.ball_radius,
              "committed fast weights bounded (%.6f < %.6f)",
              maxn, cfg.hebb_cfg.ball_radius);
    }
    WuBuChainLedger *loaded = wubu_chain_new();
    CHECK(loaded && wubu_chain_load_jsonl(loaded, path) == 0 &&
          wubu_chain_verify(loaded) == 1,
          "ledger file round-trips and verifies");
    wubu_chain_free(loaded);
    wubu_continual_session_free(&sess);
    wubu_free(&m);
    remove(path);
    remove(apath);
    return 0;
}

static int test_oja_rule(void)
{
    WuBuHebbCfg cfg;
    wubu_hebb_default_cfg(&cfg);
    cfg.n_feat = 8u;
    cfg.vocab = 4u;
    cfg.lr = 0.5;
    cfg.decay = 0.25;
    cfg.gate = 1.0;
    cfg.ball_radius = 1.0;
    cfg.seed = 3u;
    WuBuHebbMem *mem = wubu_hebb_new(&cfg);
    CHECK(mem != NULL, "oja memory allocation");
    if (!mem) return 1;
    const char *ctx = "oja probe";
    size_t n = strlen(ctx);
    CHECK(wubu_hebb_learn_gated(mem, (const uint8_t *)ctx, n, 0u, 1.0) == 0,
          "oja first write");
    CHECK(wubu_hebb_learn_gated(mem, (const uint8_t *)ctx, n, 0u, 0.5) == 0,
          "oja second write");
    double scores[4];
    wubu_hebb_read(mem, (const uint8_t *)ctx, n, scores, 4u);
    /* u1 = 0.5 x; u2 = 0.75*0.5 x + 0.25*(x - 0.25*0.5 x) = 0.59375 x */
    const double expect = 0.59375;
    CHECK(fabs(scores[0] - expect) < 1e-9,
          "documented Oja update score %.9f == %.9f", scores[0], expect);
    wubu_hebb_free(mem);
    return 0;
}

static int test_sidecar_bind_load(void)
{
    WuBuHebbCfg hcfg;
    wubu_hebb_default_cfg(&hcfg);
    hcfg.n_feat = 16u;
    hcfg.lr = 0.4;
    hcfg.decay = 0.02;
    hcfg.gate = 1.0;
    hcfg.ball_radius = 0.90;
    hcfg.ctx_window = 8u;
    const char *path = "/tmp/wubu_hebb_bind_sidecar.bin";
    remove(path);

    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    cfg.scale_enabled = false;
    cfg.hebb_enabled = true;
    cfg.hebb_cfg = hcfg;
    cfg.hebb_path = path;

    WuBuContinualSession s1;
    wubu_continual_session_init(&s1);
    CHECK(wubu_continual_session_bind_hebb(&s1, &cfg, 256u) ==
          WUBU_CONTINUAL_TRAIN_OK && s1.hebb != NULL,
          "bind creates fresh fast weights when sidecar is absent");
    const char *ctx = "resume context";
    size_t n = strlen(ctx);
    if (s1.hebb) {
        for (int i = 0; i < 6; i++)
            (void)wubu_hebb_learn_gated(s1.hebb, (const uint8_t *)ctx, n,
                                       (uint32_t)'x', 1.0);
        CHECK(wubu_hebb_save(s1.hebb, path) == 0, "save sidecar for resume");
    }
    double before[256];
    if (s1.hebb) wubu_hebb_read(s1.hebb, (const uint8_t *)ctx, n, before, 256u);
    wubu_continual_session_free(&s1);

    WuBuContinualSession s2;
    wubu_continual_session_init(&s2);
    CHECK(wubu_continual_session_bind_hebb(&s2, &cfg, 256u) ==
          WUBU_CONTINUAL_TRAIN_OK && s2.hebb != NULL,
          "bind loads existing sidecar");
    if (s2.hebb) {
        double after[256];
        wubu_hebb_read(s2.hebb, (const uint8_t *)ctx, n, after, 256u);
        double diff = 0.0;
        for (uint32_t v = 0; v < 256u; v++) diff += fabs(before[v] - after[v]);
        CHECK(diff < 1e-12, "resumed sidecar preserves association (diff %.3g)", diff);
        CHECK(after[(uint32_t)'x'] > 0.05,
              "resumed sidecar readout is non-trivial (%.6f)", after[(uint32_t)'x']);
    }
    wubu_continual_session_free(&s2);
    remove(path);

    const char *bad_path = "/tmp/wubu_hebb_bind_corrupt.bin";
    FILE *fp = fopen(bad_path, "wb");
    if (fp) {
        fputs("not a hebb sidecar", fp);
        fclose(fp);
    }
    WuBuContinualSession s3;
    cfg.hebb_path = bad_path;
    wubu_continual_session_init(&s3);
    CHECK(wubu_continual_session_bind_hebb(&s3, &cfg, 256u) !=
          WUBU_CONTINUAL_TRAIN_OK,
          "corrupt sidecar is rejected fail-closed");
    wubu_continual_session_free(&s3);
    remove(bad_path);
    return 0;
}

static int rewrite_first_lines(const char *path, int keep)
{
    FILE *in = fopen(path, "r");
    if (!in) return -1;
    char lines[64][1024];
    int n = 0;
    while (n < 64 && fgets(lines[n], sizeof(lines[n]), in)) n++;
    fclose(in);
    FILE *out = fopen(path, "w");
    if (!out) return -1;
    for (int i = 0; i < keep && i < n; i++) fputs(lines[i], out);
    fclose(out);
    return 0;
}

static int test_ledger_anchor(void)
{
    const char *path = "/tmp/wubu_chain_anchor_test.jsonl";
    char apath[512];
    snprintf(apath, sizeof(apath), "%s.anchor", path);
    remove(path);
    remove(apath);

    WuBuChainLedger *log = wubu_chain_new();
    CHECK(log != NULL, "anchor chain allocation");
    if (!log) return 1;
    for (uint32_t i = 0u; i < 3u; i++) {
        WuBuChainRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.interaction_id = i + 1u;
        rec.admitted = 1u;
        rec.committed = 1u;
        CHECK(wubu_chain_append(log, &rec) == 0, "anchor append row %u", i);
    }
    CHECK(wubu_chain_write_jsonl(log, path) == 0, "anchor write jsonl");
    CHECK(wubu_chain_write_anchor(log, path) == 0, "anchor write sidecar");

    WuBuContinualSession s;
    wubu_continual_session_init(&s);
    CHECK(wubu_continual_session_set_ledger(&s, path) ==
          WUBU_CONTINUAL_TRAIN_OK, "full anchored ledger loads");
    wubu_continual_session_free(&s);

    CHECK(rewrite_first_lines(path, 2) == 0, "truncate ledger to 2 rows");
    wubu_continual_session_init(&s);
    CHECK(wubu_continual_session_set_ledger(&s, path) !=
          WUBU_CONTINUAL_TRAIN_OK,
          "truncated ledger rejected by external anchor");
    wubu_continual_session_free(&s);

    CHECK(rewrite_first_lines(path, 0) == 0, "empty ledger file");
    wubu_continual_session_init(&s);
    CHECK(wubu_continual_session_set_ledger(&s, path) !=
          WUBU_CONTINUAL_TRAIN_OK,
          "emptied ledger rejected by external anchor");
    wubu_continual_session_free(&s);

    wubu_chain_free(log);
    remove(path);
    remove(apath);
    return 0;
}

static int test_continual_write_roundtrip(void)
{
    static const char *const canary =
        "held-out canary: alpha beta gamma delta alpha beta gamma delta\n"
        "held-out canary: gamma delta alpha beta delta gamma beta alpha\n"
        "held-out canary: alpha gamma beta delta beta delta alpha gamma\n"
        "held-out canary: delta beta gamma alpha gamma alpha delta beta\n";
    static const char *const payload =
        "interaction: teach the sequence alpha beta gamma delta alpha beta gamma";
    static const char *const response =
        "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta";
    WuBuConfig mc = wubu_preset(WUBU_SCALE_TINY);
    mc.ctx_len = 32u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &mc, 1000u) == 0, "sidecar roundtrip model init");
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    cfg.scale_enabled = false;
    cfg.adapt_steps = 2u;
    cfg.lr = 0.004;
    cfg.kl_anchor = 0.5;
    cfg.max_kl = 1.0;
    cfg.min_target_gain = 1e-4;
    cfg.max_canary_regression = 0.0;
    cfg.max_bn2_ceiling = 0.80;
    cfg.hebb_enabled = true;
    cfg.hebb_cfg.n_feat = 32u;
    cfg.hebb_cfg.lr = 0.4;
    cfg.hebb_cfg.decay = 0.02;
    cfg.hebb_cfg.gate = 1.0;
    cfg.hebb_cfg.ball_radius = 0.90;
    cfg.hebb_cfg.ctx_window = 8u;
    const char *hpath = "/tmp/wubu_hebb_resume.bin";
    remove(hpath);
    cfg.hebb_path = hpath;

    WuBuContinualInteraction inter;
    memset(&inter, 0, sizeof(inter));
    inter.payload = payload;
    inter.payload_len = strlen(payload);
    inter.response = response;
    inter.response_len = strlen(response);
    inter.reward = 1.0;
    inter.reward_verified = true;
    inter.interaction_id = 907u;

    WuBuContinualSession s1;
    wubu_continual_session_init(&s1);
    CHECK(wubu_continual_session_bind_hebb(&s1, &cfg, m.cfg.vocab_size) ==
          WUBU_CONTINUAL_TRAIN_OK, "bind before first interaction");
    WuBuContinualResult r1;
    memset(&r1, 0, sizeof(r1));
    int rc1 = wubu_continual_interact(&m, &cfg, &inter,
                                      (const uint8_t *)canary, strlen(canary),
                                      NULL, 0u, &s1, &r1);
    CHECK(rc1 == WUBU_CONTINUAL_TRAIN_OK && r1.committed,
          "first interaction commits (%s)", r1.reason);
    CHECK(s1.hebb != NULL, "first interaction has fast weights");
    if (s1.hebb) {
        double s[256];
        wubu_hebb_read(s1.hebb, (const uint8_t *)payload, strlen(payload), s, 256u);
        CHECK(s[(uint32_t)'a'] > 0.0 || s[(uint32_t)'b'] > 0.0,
              "first interaction wrote associations");
    }
    wubu_continual_session_free(&s1);

    WuBuContinualSession s2;
    wubu_continual_session_init(&s2);
    CHECK(wubu_continual_session_bind_hebb(&s2, &cfg, m.cfg.vocab_size) ==
          WUBU_CONTINUAL_TRAIN_OK && s2.hebb != NULL,
          "second session loads persisted sidecar");
    if (s2.hebb) {
        double s[256];
        wubu_hebb_read(s2.hebb, (const uint8_t *)payload, strlen(payload), s, 256u);
        CHECK(s[(uint32_t)'a'] > 0.0 || s[(uint32_t)'b'] > 0.0,
              "persisted associations survive session restart");
    }
    wubu_continual_session_free(&s2);
    wubu_free(&m);
    remove(hpath);
    return 0;
}

static int test_ledger_error_propagation(void)
{
    static const char *const canary =
        "held-out canary: alpha beta gamma delta alpha beta gamma delta\n"
        "held-out canary: gamma delta alpha beta delta gamma beta alpha\n"
        "held-out canary: alpha gamma beta delta beta delta alpha gamma\n"
        "held-out canary: delta beta gamma alpha gamma alpha delta beta\n";
    static const char *const payload =
        "interaction: teach the sequence alpha beta gamma delta alpha beta gamma";
    static const char *const response =
        "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta";
    WuBuConfig mc = wubu_preset(WUBU_SCALE_TINY);
    mc.ctx_len = 32u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &mc, 1000u) == 0, "ledger-error model init");
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    cfg.scale_enabled = false;
    cfg.adapt_steps = 2u;
    cfg.lr = 0.004;
    cfg.kl_anchor = 0.5;
    cfg.max_kl = 1.0;
    cfg.min_target_gain = 1e-4;
    cfg.max_canary_regression = 0.0;
    cfg.max_bn2_ceiling = 0.80;
    WuBuContinualInteraction inter;
    memset(&inter, 0, sizeof(inter));
    inter.payload = payload;
    inter.payload_len = strlen(payload);
    inter.response = response;
    inter.response_len = strlen(response);
    inter.reward = 1.0;
    inter.reward_verified = true;
    inter.interaction_id = 908u;
    WuBuContinualSession sess;
    wubu_continual_session_init(&sess);
    const char *bad_path = "/tmp/wubu_no_such_dir_xyz/ledger.jsonl";
    CHECK(wubu_continual_session_set_ledger(&sess, bad_path) ==
          WUBU_CONTINUAL_TRAIN_OK, "accept unwritable ledger path for test");
    WuBuContinualResult res;
    memset(&res, 0, sizeof(res));
    int rc = wubu_continual_interact(&m, &cfg, &inter,
                                     (const uint8_t *)canary, strlen(canary),
                                     NULL, 0u, &sess, &res);
    CHECK(rc != WUBU_CONTINUAL_TRAIN_OK,
          "unwritable ledger fails the interaction (rc=%d)", rc);
    wubu_continual_session_free(&sess);
    wubu_free(&m);
    return 0;
}

static int test_live_readout_hook(void *user, const uint8_t *ctx, size_t ctx_len,
                                  double gain, float *logits, uint32_t vocab)
{
    return wubu_continual_session_hebb_bias(
        (const WuBuContinualSession *)user, ctx, ctx_len, gain, logits, vocab);
}

static int test_live_readout_wired(void)
{
    WuBuConfig mc = wubu_preset(WUBU_SCALE_TINY);
    mc.ctx_len = 16u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &mc, 1003u) == 0, "live readout model init");
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    cfg.scale_enabled = false;
    cfg.hebb_enabled = true;
    cfg.hebb_cfg.n_feat = 16u;
    cfg.hebb_cfg.lr = 0.4;
    cfg.hebb_cfg.decay = 0.02;
    cfg.hebb_cfg.gate = 1.0;
    cfg.hebb_cfg.ball_radius = 0.90;
    cfg.hebb_cfg.ctx_window = 8u;
    const char *hpath = "/tmp/wubu_hebb_live_readout.bin";
    remove(hpath);
    cfg.hebb_path = hpath;
    WuBuContinualSession sess;
    wubu_continual_session_init(&sess);
    CHECK(wubu_continual_session_bind_hebb(&sess, &cfg, m.cfg.vocab_size) ==
          WUBU_CONTINUAL_TRAIN_OK, "bind live readout memory");
    if (sess.hebb) {
        for (int i = 0; i < 8; i++)
            (void)wubu_hebb_learn_gated(sess.hebb,
                                       (const uint8_t *)"ROMEO:\n", 7u,
                                       (uint32_t)'A', 1.0);
    }
    uint8_t buf[17];
    const char *pat = "ROMEO:\n";
    for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)pat[i % 7u];
    WuBuEvalStats e0, e1;
    int rc0 = wubu_eval_bytes_ex(&m, buf, sizeof(buf), 1, 0u, 0u, &e0);
    CHECK(rc0 == 0, "baseline eval succeeds");
    wubu_model_set_logit_bias(&m, test_live_readout_hook, &sess,
                              1000.0, cfg.hebb_cfg.ctx_window);
    int rc1 = wubu_eval_bytes_ex(&m, buf, sizeof(buf), 1, 0u, 0u, &e1);
    CHECK(rc1 == 0, "biased eval succeeds");
    CHECK(fabs(e1.bpc - e0.bpc) > 1e-6,
          "live decoder eval changes with Hebb readout (%.6f -> %.6f)",
          e0.bpc, e1.bpc);
    wubu_model_set_logit_bias(&m, NULL, NULL, 0.0, 0u);
    wubu_continual_session_free(&sess);
    wubu_free(&m);
    remove(hpath);
    return 0;
}

int main(void)
{
    printf("[test_hebb_mem]\n");
    test_ball_and_gate();
    test_support_vs_independent();
    test_sin_bounded_state();
    test_chain();
    test_oja_rule();
    test_sidecar_bind_load();
    test_ledger_anchor();
    test_continual_integration();
    test_continual_write_roundtrip();
    test_ledger_error_propagation();
    test_live_readout_wired();
    printf("PASS %d FAIL %d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
