/*
 * test_sdft.c -- strict numeric regression for WuBu on-policy
 * self-distillation (SDFT / iSDFT) and the in-context-learning probe.
 *
 * Checks:
 *   1. reverse KL(student || teacher) gradient strictly decreases the loss
 *      when descended on the model parameters, and the position mask gates it.
 *   2. closed-form iSDFT exponential tilt hits the teacher-information budget
 *      E_Q[log(T/P)] == rho * KL(T || P) for several rho, and is identity at
 *      rho = 1.
 *   3. ICL-strength probe returns a finite teacher-minus-student NLL gap.
 *   4. --continual-update sdft / isdft run through the gated interaction path
 *      and the ICL probe auto-falls back to SFT below the threshold.
 */
#include "wubu_continual_train.h"
#include "wubu_model.h"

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

static const char *const k_canary_text =
    "held-out canary: alpha beta gamma delta alpha beta gamma delta\n"
    "held-out canary: gamma delta alpha beta delta gamma beta alpha\n"
    "held-out canary: alpha gamma beta delta beta delta alpha gamma\n"
    "held-out canary: delta beta gamma alpha gamma alpha delta beta\n"
    "held-out canary: alpha beta gamma delta alpha beta gamma delta\n"
    "held-out canary: beta gamma delta alpha delta alpha gamma beta\n"
    "held-out canary: gamma beta alpha delta alpha delta beta gamma\n"
    "held-out canary: delta alpha beta gamma gamma beta alpha delta\n";

static const char *const k_payload =
    "pattern: alpha beta gamma delta alpha beta gamma delta";
static const char *const k_response =
    "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta";

static void init_tiny(WuBuModel *m, uint64_t seed)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 64u;
    memset(m, 0, sizeof(*m));
    if (wubu_init(m, &cfg, seed) != 0) {
        fprintf(stderr, "FATAL: tiny model init failed for seed %llu\n",
                (unsigned long long)seed);
        exit(2);
    }
}

static int test_reverse_kl_descent(void)
{
    printf("\n=== Test 1: reverse KL(student||teacher) descends + mask gates ===\n");
    WuBuModel m;
    init_tiny(&m, 2024u);
    const size_t V = (size_t)m.cfg.vocab_size;
    const uint32_t loops = (m.cfg.n_loops > 0u) ? (uint32_t)m.cfg.n_loops : 1u;
    uint8_t tokens[12];
    for (size_t i = 0u; i < sizeof(tokens); i++)
        tokens[i] = (uint8_t)(33u + (i * 7u) % 50u);

    const size_t T = 8u;
    float *student = (float *)calloc(T * V, sizeof(float));
    float *teacher = (float *)calloc(T * V, sizeof(float));
    if (!student || !teacher ||
        wubu_seq_logits_all(&m, tokens, T, loops, student) != 0) {
        free(student); free(teacher);
        CHECK(0, "setup: student logits unavailable");
        return -1;
    }
    for (size_t i = 0u; i < T * V; i++)
        teacher[i] = student[i] + 0.35f * sinf((float)i * 0.7f);

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double *grad2 = (double *)calloc(m.n_params, sizeof(double));
    if (!grad || !grad2) {
        free(student); free(teacher); free(grad); free(grad2);
        CHECK(0, "setup: grad allocation failed");
        return -1;
    }
    double kl_before = wubu_seq_reverse_kl_grad(
        &m, tokens, T, loops, teacher, NULL, 1.0, grad, NULL, NULL);
    CHECK(isfinite(kl_before) && kl_before > 0.0,
          "reverse KL finite and positive: %.6f", kl_before);

    double gn = 0.0;
    for (size_t i = 0u; i < m.n_params; i++) gn += grad[i] * grad[i];
    gn = sqrt(gn);
    CHECK(gn > 0.0, "reverse KL gradient non-zero (|g|=%.6e)", gn);
    if (gn > 0.0) {
        float *orig = (float *)malloc(m.n_params * sizeof(float));
        if (!orig) {
            free(student); free(teacher); free(grad); free(grad2);
            CHECK(0, "setup: param backup allocation failed");
            return -1;
        }
        memcpy(orig, m.params, m.n_params * sizeof(float));
        double lr = 0.002 / gn;
        double kl_after = kl_before;
        for (int attempt = 0; attempt < 24; attempt++) {
            memcpy(m.params, orig, m.n_params * sizeof(float));
            for (size_t i = 0u; i < m.n_params; i++)
                m.params[i] = (float)((double)orig[i] - lr * grad[i]);
            kl_after = wubu_seq_reverse_kl_grad(
                &m, tokens, T, loops, teacher, NULL, 1.0, grad2, NULL, NULL);
            if (kl_after < kl_before) break;
            lr *= 0.5;
        }
        free(orig);
        CHECK(kl_after < kl_before,
              "descent one step: %.6f -> %.6f", kl_before, kl_after);
    }

    uint8_t zero_mask[16];
    memset(zero_mask, 0, sizeof(zero_mask));
    double kl_masked = wubu_seq_reverse_kl_grad(
        &m, tokens, T, loops, teacher, zero_mask, 1.0, grad2, NULL, NULL);
    CHECK(kl_masked == 0.0,
          "empty position mask gives zero reverse KL (%.6f)", kl_masked);

    free(student); free(teacher); free(grad); free(grad2);
    return 0;
}

static double row_kl_tp(const double *logp, const double *logt, size_t V,
                        double *out_info, const double *qsoft)
{
    double kl_tp = 0.0, info = 0.0;
    for (size_t v = 0u; v < V; v++) {
        double pt = exp(logt[v]);
        double eta = logt[v] - logp[v];
        kl_tp += pt * eta;
        if (qsoft) info += qsoft[v] * eta;
    }
    if (out_info) *out_info = info;
    return kl_tp;
}

static int test_isdft_target(void)
{
    printf("\n=== Test 2: iSDFT exponential tilt hits teacher-information budget ===\n");
    enum { V = 5, T = 3 };
    const float student[T * V] = {
        0.2f, 0.1f, -0.3f, 0.5f, 0.0f,
        -0.4f, 0.3f, 0.2f, 0.1f, -0.2f,
        0.6f, -0.1f, 0.0f, 0.2f, 0.3f,
    };
    const float teacher[T * V] = {
        -0.2f, 0.6f, 0.1f, -0.4f, 0.5f,
        0.1f, 0.0f, 0.4f, -0.3f, 0.2f,
        -0.5f, 0.4f, 0.6f, 0.1f, -0.2f,
    };
    const uint8_t mask[T] = {1u, 0u, 1u};
    const double rhos[3] = {0.25, 0.5, 1.0};
    float q[T * V];
    double lam = 0.0;

    for (int ri = 0; ri < 3; ri++) {
        double rho = rhos[ri];
        int rc = wubu_continual_isdft_target(
            student, teacher, mask, T, V, rho, 64u, q, &lam);
        CHECK(rc == WUBU_CONTINUAL_TRAIN_OK,
              "rho=%.2f target built (rc=%d)", rho, rc);
        if (rc != WUBU_CONTINUAL_TRAIN_OK) continue;

        int masked_identity = 1;
        for (size_t v = 0u; v < V; v++)
            if (q[1u * V + v] != student[1u * V + v]) masked_identity = 0;
        CHECK(masked_identity, "rho=%.2f masked row equals student", rho);
        CHECK(lam >= 0.0 && lam <= 1.0,
              "rho=%.2f mean tilt in [0,1]: %.4f", rho, lam);

        for (size_t t = 0u; t < T; t++) {
            if (!mask[t]) continue;
            double logp[V], logt[V], qsoft[V];
            double mxp = student[t * V], mxt = teacher[t * V];
            for (size_t v = 0u; v < V; v++) {
                if (student[t * V + v] > mxp) mxp = student[t * V + v];
                if (teacher[t * V + v] > mxt) mxt = teacher[t * V + v];
            }
            double sp = 0.0, st = 0.0, sq = 0.0, mq = q[t * V];
            for (size_t v = 0u; v < V; v++) {
                sp += exp(student[t * V + v] - mxp);
                st += exp(teacher[t * V + v] - mxt);
                if (q[t * V + v] > mq) mq = q[t * V + v];
            }
            for (size_t v = 0u; v < V; v++) {
                logp[v] = student[t * V + v] - mxp - log(sp);
                logt[v] = teacher[t * V + v] - mxt - log(st);
                qsoft[v] = exp(q[t * V + v] - mq);
                sq += qsoft[v];
            }
            for (size_t v = 0u; v < V; v++) qsoft[v] /= sq;
            double info = 0.0;
            double kl_tp = row_kl_tp(logp, logt, V, &info, qsoft);
            double want = rho * kl_tp;
            CHECK(fabs(info - want) < 2e-3,
                  "rho=%.2f t=%zu info %.6f == budget %.6f",
                  rho, t, info, want);
        }
    }
    return 0;
}

static int test_icl_probe(void)
{
    printf("\n=== Test 3: ICL-strength probe on held-out demo tail ===\n");
    WuBuModel m;
    init_tiny(&m, 5150u);
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    const char *prompt = "pattern complete: ";
    const char *demo = "a b c d a b c d\na b c d a b c d\n";
    double gap = 0.0, sn = 0.0, tn = 0.0;
    int rc = wubu_continual_icl_probe(
        &m, &cfg, (const uint8_t *)prompt, strlen(prompt),
        (const uint8_t *)demo, strlen(demo), &gap, &sn, &tn);
    CHECK(rc == WUBU_CONTINUAL_TRAIN_OK,
          "probe returns OK (rc=%d)", rc);
    CHECK(isfinite(gap) && isfinite(sn) && isfinite(tn),
          "probe finite: student=%.6f teacher=%.6f gap=%.6f", sn, tn, gap);
    CHECK(fabs((sn - tn) - gap) < 1e-12,
          "gap equals student_nll - teacher_nll");
    wubu_free(&m);
    return 0;
}

static int run_mode_interaction(bool isdft, bool expect_fallback)
{
    WuBuModel m;
    init_tiny(&m, 7777u);
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    cfg.scale_enabled = false;
    cfg.update_mode = isdft ? WUBU_CONTINUAL_UPDATE_ISDFT
                            : WUBU_CONTINUAL_UPDATE_SDFT;
    cfg.icl_probe_enabled = expect_fallback;
    if (expect_fallback) cfg.icl_gap_threshold = 1e9;
    cfg.sdft_max_tokens = 6u;
    cfg.adapt_steps = 1u;

    WuBuContinualSession sess;
    wubu_continual_session_init(&sess);
    WuBuContinualInteraction inter;
    memset(&inter, 0, sizeof(inter));
    inter.payload = k_payload;
    inter.payload_len = strlen(k_payload);
    inter.response = k_response;
    inter.response_len = strlen(k_response);
    inter.reward = 1.0;
    inter.reward_verified = true;
    inter.interaction_id = 11u;
    WuBuContinualResult res;
    memset(&res, 0, sizeof(res));
    int rc = wubu_continual_interact(
        &m, &cfg, &inter, (const uint8_t *)k_canary_text,
        strlen(k_canary_text), NULL, 0u, &sess, &res);
    CHECK(rc == WUBU_CONTINUAL_TRAIN_OK,
          "mode=%s interaction returns OK (rc=%d)", isdft ? "isdft" : "sdft", rc);
    CHECK(res.admitted, "interaction admitted");
    int budget_ok = 1;
    for (size_t i = 0u; i < m.n_params; i++)
        if (!isfinite((double)m.params[i])) budget_ok = 0;
    CHECK(budget_ok, "weights remain finite after shadow update/rollback");
    if (expect_fallback) {
        CHECK(res.icl_probe_evaluated, "ICL probe evaluated");
        CHECK(!res.icl_probe_passed,
              "ICL gap %.6f below threshold 1e9", res.icl_gap);
        CHECK(res.update_mode_used == WUBU_CONTINUAL_UPDATE_SFT,
              "auto-fallback to SFT (used=%d)", res.update_mode_used);
    } else {
        CHECK(res.update_mode_used ==
                  (isdft ? WUBU_CONTINUAL_UPDATE_ISDFT
                         : WUBU_CONTINUAL_UPDATE_SDFT),
              "update mode %d applied", res.update_mode_used);
        CHECK(res.sdft_sampled_tokens == cfg.sdft_max_tokens,
              "sampled %zu on-policy tokens", res.sdft_sampled_tokens);
        CHECK(isfinite(res.sdft_reverse_kl),
              "self-distillation KL finite: %.6f", res.sdft_reverse_kl);
    }
    wubu_free(&m);
    return 0;
}

static int test_gated_modes(void)
{
    printf("\n=== Test 4: SDFT/iSDFT wired through gated interaction + fallback ===\n");
    run_mode_interaction(false, false);
    run_mode_interaction(true, false);
    run_mode_interaction(false, true);
    run_mode_interaction(true, true);
    return 0;
}

static int test_enabled_default(void)
{
    printf("\n=== Test 5: ALL DESIGNS ON default (iSDFT with ICL probe) ===\n");
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    CHECK(cfg.update_mode == WUBU_CONTINUAL_UPDATE_ISDFT,
          "default update_mode is iSDFT (got %d)", cfg.update_mode);
    CHECK(cfg.icl_probe_enabled,
          "default runs the ICL-strength probe");
    CHECK(cfg.icl_gap_threshold > 0.0 && isfinite(cfg.icl_gap_threshold),
          "default ICL threshold is positive (%.6f)", cfg.icl_gap_threshold);
    CHECK(cfg.sdft_max_tokens >= 2u, "default sdft_max_tokens=%zu",
          cfg.sdft_max_tokens);
    CHECK(cfg.isdft_rho > 0.0 && cfg.isdft_rho <= 1.0,
          "default isdft_rho=%.6f", cfg.isdft_rho);
    return 0;
}

int main(void)
{
    test_reverse_kl_descent();
    test_isdft_target();
    test_icl_probe();
    test_gated_modes();
    test_enabled_default();
    printf("\nSDFT TESTS: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
