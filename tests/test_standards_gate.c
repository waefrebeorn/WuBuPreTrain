/*
 * test_standards_gate.c -- Strict numeric engineering standards gate for WuBu.
 *
 * Covers the frontier engineering standards that are independent of any
 * particular benchmark score:
 *   1. Numerical stability sweep (NaN/Inf guard, subnormal parameter sweep,
 *      extreme token bytes, curvature/tangent configuration sweep).
 *   2. Bit-exact determinism of forward logits and gradients.
 *   3. Repeated init/forward/free and train cycles under ASan/UBSan/LSan.
 *   4. Checkpoint round-trip bit-exactness (parameters + logits).
 *   5. scripts/wubu_qwen_eval.py --self-test verification.
 */
#include "wubu_model.h"
#include "wubu_opt.h"
#include "wubu_bench.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static int all_finite_f(const float *values, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) return 0;
    }
    return 1;
}

static int all_finite_d(const double *values, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) return 0;
    }
    return 1;
}

static void fill_tokens(uint8_t *tokens, size_t count, uint64_t seed)
{
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < count; i++) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        uint64_t value = state * 0x2545F4914F6CDD1DULL;
        tokens[i] = (uint8_t)(value >> 56);
    }
}

static WuBuConfig tiny_config(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    return cfg;
}

/* ------------------------------------------------------------------ */
/* 1. Numerical stability sweep                                       */
/* ------------------------------------------------------------------ */
static void test_numerical_stability(void)
{
    printf("[standards] 1. Numerical stability: NaN/Inf/subnormal sweep\n");
    WuBuConfig cfg = tiny_config();
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 99112233ULL) == 0, "stability model init");

    uint8_t tokens[32];
    fill_tokens(tokens, sizeof(tokens), 4242ULL);
    /* Pin extreme byte values to stress the full vocabulary range. */
    tokens[0] = 0x00u;
    tokens[1] = 0xFFu;
    tokens[2] = 0x80u;
    tokens[3] = 0x7Fu;
    const size_t seq_len = 24u;

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "stability grad allocation");
    if (grad != NULL) {
        double max_bn2 = 1.0;
        double loss = wubu_seq_forward_backward(&m, tokens, seq_len, grad, &max_bn2);
        CHECK(isfinite(loss) && loss > 0.0, "baseline loss finite (%.6f)", loss);
        CHECK(isfinite(max_bn2) && max_bn2 >= 0.0 && max_bn2 < 1.0,
              "baseline ball interior (max_bn2=%.6f)", max_bn2);
        CHECK(all_finite_d(grad, m.n_params), "baseline gradients finite");

        float logits[256];
        CHECK(wubu_seq_logits(&m, tokens, seq_len, 1u, logits) == 0,
              "baseline seq_logits");
        CHECK(all_finite_f(logits, 256u), "baseline logits finite");

        /* Subnormal parameter sweep: no NaN/Inf may be produced by underflow. */
        size_t mutated = 0;
        for (size_t i = 0; i < m.n_params; i += 37u) {
            float original = m.params[i];
            float sign = (original < 0.0f) ? -1.0f : 1.0f;
            m.params[i] = sign * (float)FLT_TRUE_MIN;
            mutated++;
        }
        CHECK(mutated > 0, "subnormal sweep mutated parameters");
        max_bn2 = 1.0;
        loss = wubu_seq_forward_backward(&m, tokens, seq_len, grad, &max_bn2);
        CHECK(isfinite(loss) && loss > 0.0, "subnormal-param loss finite (%.6f)", loss);
        CHECK(isfinite(max_bn2) && max_bn2 < 1.0,
              "subnormal-param ball interior (max_bn2=%.6f)", max_bn2);
        CHECK(all_finite_d(grad, m.n_params), "subnormal-param gradients finite");
        CHECK(wubu_seq_logits(&m, tokens, seq_len, 1u, logits) == 0 &&
              all_finite_f(logits, 256u), "subnormal-param logits finite");

        /* Curvature / tangent lift configuration sweep. */
        const float c_min_sweep[] = { 1e-5f, 1e-3f, 0.05f, 0.5f, 2.0f };
        const float beta_sweep[]  = { 0.05f, 0.55f, 0.95f };
        int sweep_ok = 1;
        for (size_t ci = 0; ci < sizeof(c_min_sweep) / sizeof(c_min_sweep[0]); ci++) {
            for (size_t bi = 0; bi < sizeof(beta_sweep) / sizeof(beta_sweep[0]); bi++) {
                WuBuConfig sweep_cfg = tiny_config();
                sweep_cfg.c_min_base = c_min_sweep[ci];
                sweep_cfg.tangent_beta = beta_sweep[bi];
                WuBuModel sm;
                if (wubu_init(&sm, &sweep_cfg, 777ULL + ci * 31u + bi) != 0) {
                    sweep_ok = 0;
                    continue;
                }
                double s_bn2 = 1.0;
                double s_loss = wubu_seq_forward_backward(
                    &sm, tokens, seq_len, NULL, &s_bn2);
                double c0 = wubu_layer_curvature(&sm, 0);
                if (!isfinite(s_loss) || !isfinite(s_bn2) ||
                    s_bn2 < 0.0 || s_bn2 >= 1.0 || !isfinite(c0)) {
                    sweep_ok = 0;
                }
                wubu_free(&sm);
            }
        }
        CHECK(sweep_ok, "curvature/tangent configuration sweep stayed finite and interior");
    }
    free(grad);
    wubu_free(&m);
}

/* ------------------------------------------------------------------ */
/* 2. Bit-exact determinism                                            */
/* ------------------------------------------------------------------ */
static void test_bit_exact_determinism(void)
{
    printf("[standards] 2. Bit-exact determinism of forward logits + gradients\n");
    WuBuConfig cfg = tiny_config();
    WuBuModel a, b;
    CHECK(wubu_init(&a, &cfg, 20261225ULL) == 0, "determinism model A init");
    CHECK(wubu_init(&b, &cfg, 20261225ULL) == 0, "determinism model B init");
    CHECK(a.n_params == b.n_params && a.n_params > 0, "same-seed models share parameter count");
    CHECK(memcmp(a.params, b.params, a.n_params * sizeof(float)) == 0,
          "same-seed models produce bit-identical initial parameters");

    uint8_t tokens[32];
    fill_tokens(tokens, sizeof(tokens), 77ULL);
    const size_t seq_len = 24u;
    double *grad_a = (double *)calloc(a.n_params, sizeof(double));
    double *grad_b = (double *)calloc(b.n_params, sizeof(double));
    double *grad_repeat = (double *)calloc(a.n_params, sizeof(double));
    CHECK(grad_a && grad_b && grad_repeat, "determinism gradient buffers");
    if (grad_a && grad_b && grad_repeat) {
        double bn2_a = 0.0, bn2_b = 0.0, bn2_r = 0.0;
        double loss_a = wubu_seq_forward_backward(&a, tokens, seq_len, grad_a, &bn2_a);
        double loss_b = wubu_seq_forward_backward(&b, tokens, seq_len, grad_b, &bn2_b);
        double loss_r = wubu_seq_forward_backward(&a, tokens, seq_len, grad_repeat, &bn2_r);
        CHECK(loss_a == loss_b && loss_a == loss_r,
              "loss bit-identical across models/repeats (%.17g)", loss_a);
        CHECK(memcmp(grad_a, grad_b, a.n_params * sizeof(double)) == 0,
              "gradients bit-identical across same-seed models");
        CHECK(memcmp(grad_a, grad_repeat, a.n_params * sizeof(double)) == 0,
              "gradients bit-identical across repeated calls");
        CHECK(bn2_a == bn2_b && bn2_a == bn2_r, "ball norm bit-identical");

        float logits_a[256], logits_b[256], logits_r[256];
        int rc_a = wubu_seq_logits(&a, tokens, seq_len, 1u, logits_a);
        int rc_b = wubu_seq_logits(&b, tokens, seq_len, 1u, logits_b);
        int rc_r = wubu_seq_logits(&a, tokens, seq_len, 1u, logits_r);
        CHECK(rc_a == 0 && rc_b == 0 && rc_r == 0, "determinism seq_logits calls");
        CHECK(memcmp(logits_a, logits_b, sizeof(logits_a)) == 0,
              "logits bit-identical across same-seed models");
        CHECK(memcmp(logits_a, logits_r, sizeof(logits_a)) == 0,
              "logits bit-identical across repeated calls");
    }
    free(grad_a);
    free(grad_b);
    free(grad_repeat);
    wubu_free(&a);
    wubu_free(&b);
}

/* ------------------------------------------------------------------ */
/* 3. Memory-leak / ASan cleanliness cycles                            */
/* ------------------------------------------------------------------ */
static void test_memory_hygiene(void)
{
    printf("[standards] 3. Memory hygiene under repeated init/forward/free/train cycles\n");
    uint8_t tokens[24];
    fill_tokens(tokens, sizeof(tokens), 31337ULL);
    const size_t seq_len = 16u;
    const char *text =
        "WuBu hyperbolic geometry scales cleanly across shells. "
        "WuBu hyperbolic geometry scales cleanly across shells. ";

    int cycles_ok = 0;
    for (int cycle = 0; cycle < 6; cycle++) {
        WuBuConfig cfg = tiny_config();
        WuBuModel m;
        if (wubu_init(&m, &cfg, 555ULL + (uint64_t)cycle) != 0) continue;
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(&m, tokens, seq_len, NULL, &bn2);
        if (!isfinite(loss) || !isfinite(bn2)) {
            wubu_free(&m);
            continue;
        }
        if (cycle % 2 == 0) {
            WuBuTrainConfig tcfg;
            memset(&tcfg, 0, sizeof(tcfg));
            tcfg.steps = 1;
            tcfg.batch_size = 2;
            tcfg.num_workers = 1;
            tcfg.lr_max = 1e-3;
            tcfg.grad_clip = 1.0;
            tcfg.seed = 42ULL;
            if (wubu_train(&m, (const uint8_t *)text, strlen(text),
                           (const uint8_t *)text, strlen(text), &tcfg, NULL) != 0) {
                wubu_free(&m);
                continue;
            }
        }
        wubu_free(&m);
        cycles_ok++;
    }
    CHECK(cycles_ok == 6, "6 init/forward/free/train cycles completed cleanly (%d)", cycles_ok);
}

/* ------------------------------------------------------------------ */
/* 4. Checkpoint round-trip bit-exactness                              */
/* ------------------------------------------------------------------ */
static void test_checkpoint_roundtrip(void)
{
    printf("[standards] 4. Checkpoint round-trip bit-exactness\n");
    WuBuConfig cfg = tiny_config();
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 8675309ULL) == 0, "round-trip model init");

    uint8_t tokens[20];
    fill_tokens(tokens, sizeof(tokens), 101ULL);
    const size_t seq_len = 16u;
    float logits_before[256];
    CHECK(wubu_seq_logits(&m, tokens, seq_len, 1u, logits_before) == 0,
          "round-trip pre-save logits");

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_standards_gate_roundtrip_%ld.wubu",
             (long)getpid());
    unlink(path);
    CHECK(wubu_save(&m, path, false) == 0, "round-trip save");

    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0, "round-trip load");
    CHECK(loaded.n_params == m.n_params, "round-trip parameter count (%zu vs %zu)",
          loaded.n_params, m.n_params);
    CHECK(memcmp(loaded.params, m.params, m.n_params * sizeof(float)) == 0,
          "round-trip parameters bit-identical");
    CHECK(wubu_config_fingerprint(&loaded.cfg) == wubu_config_fingerprint(&m.cfg),
          "round-trip config fingerprint identical");

    float logits_after[256];
    CHECK(wubu_seq_logits(&loaded, tokens, seq_len, 1u, logits_after) == 0,
          "round-trip post-load logits");
    CHECK(memcmp(logits_before, logits_after, sizeof(logits_before)) == 0,
          "round-trip logits bit-identical");

    wubu_free(&loaded);
    wubu_free(&m);
    unlink(path);
    char journal[280];
    snprintf(journal, sizeof(journal), "%s.journal", path);
    unlink(journal);
}

/* ------------------------------------------------------------------ */
/* 5. Qwen-standard harness self-test                                  */
/* ------------------------------------------------------------------ */
static void test_qwen_harness_self_test(void)
{
    printf("[standards] 5. wubu_qwen_eval.py --self-test verification\n");
    const char *script = "scripts/wubu_qwen_eval.py";
    CHECK(access(script, R_OK) == 0, "qwen eval harness script present");

    char out_path[256];
    char err_path[256];
    snprintf(out_path, sizeof(out_path),
             "/tmp/wubu_standards_gate_qwen_selftest_%ld.json", (long)getpid());
    snprintf(err_path, sizeof(err_path),
             "/tmp/wubu_standards_gate_qwen_selftest_%ld.err", (long)getpid());
    char command[768];
    snprintf(command, sizeof(command),
             "python3 %s --self-test > '%s' 2>'%s'",
             script, out_path, err_path);
    int rc = system(command);
    CHECK(rc == 0, "wubu_qwen_eval.py --self-test exited 0 (rc=%d)", rc);

    FILE *handle = fopen(out_path, "r");
    int passed_marker = 0;
    if (handle != NULL) {
        char buffer[4096];
        size_t nread = fread(buffer, 1, sizeof(buffer) - 1u, handle);
        buffer[nread] = '\0';
        passed_marker = (strstr(buffer, "\"self_test\": \"PASS\"") != NULL);
        fclose(handle);
    }
    CHECK(passed_marker, "qwen eval self-test output reports self_test PASS");
    unlink(out_path);
    unlink(err_path);
}

int main(void)
{
    printf("=== WuBu Numeric Engineering Standards Gate ===\n");
    test_numerical_stability();
    test_bit_exact_determinism();
    test_memory_hygiene();
    test_checkpoint_roundtrip();
    test_qwen_harness_self_test();
    printf("\n=== Standards Gate Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
