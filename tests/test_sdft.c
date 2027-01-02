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
        if (rho == 1.0) {
            double max_target_diff = 0.0;
            for (size_t t = 0u; t < T; t++) {
                if (!mask[t]) continue;
                for (size_t v = 0u; v < V; v++) {
                    double d = fabs((double)q[t * V + v] -
                                    (double)teacher[t * V + v]);
                    if (d > max_target_diff) max_target_diff = d;
                }
            }
            CHECK(fabs(lam - 1.0) < 1e-4,
                  "rho=1.00 mean tilt == 1 (teacher endpoint): %.9f", lam);
            CHECK(max_target_diff < 2e-3,
                  "rho=1.00 target equals teacher logits (max diff %.3e)",
                  max_target_diff);
        }
    }
    return 0;
}

static double ref_tail_nll(const WuBuModel *m,
                           const uint8_t *ctx, size_t ctx_len,
                           const uint8_t *tail, size_t tail_len)
{
    size_t cap = (size_t)m->cfg.ctx_len;
    const size_t V = (size_t)m->cfg.vocab_size;
    const uint32_t loops = (m->cfg.n_loops > 0u) ? (uint32_t)m->cfg.n_loops : 1u;
    size_t tail_use = tail_len;
    if (tail_use >= cap) tail_use = cap - 1u;
    size_t ctx_use = ctx_len;
    if (ctx_use + tail_use + 1u > cap)
        ctx_use = (cap > tail_use + 1u) ? cap - tail_use - 1u : 0u;
    size_t total = ctx_use + tail_use;
    if (total < 2u) return NAN;
    uint8_t *seq = (uint8_t *)malloc(total);
    float *logits = (float *)malloc((total - 1u) * V * sizeof(float));
    if (!seq || !logits) {
        free(seq); free(logits);
        return NAN;
    }
    memcpy(seq, ctx + (ctx_len - ctx_use), ctx_use);
    memcpy(seq + ctx_use, tail, tail_use);
    double nll = NAN;
    if (wubu_seq_logits_all(m, seq, total - 1u, loops, logits) == 0) {
        double sum_nll = 0.0;
        size_t n_pred = 0u;
        for (size_t j = 0u; j < tail_use; j++) {
            size_t pos_idx = ctx_use + j;
            if (pos_idx == 0u) continue;
            const float *row = logits + (pos_idx - 1u) * V;
            double mx = row[0];
            for (size_t v = 1u; v < V; v++)
                if ((double)row[v] > mx) mx = (double)row[v];
            double sum = 0.0;
            for (size_t v = 0u; v < V; v++)
                sum += exp((double)row[v] - mx);
            size_t tok = (size_t)tail[j] < V ? (size_t)tail[j] : 0u;
            sum_nll -= ((double)row[tok] - mx - log(sum));
            n_pred++;
        }
        if (n_pred > 0u) nll = sum_nll / (double)n_pred;
    }
    free(seq);
    free(logits);
    return nll;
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
    CHECK(isfinite(gap) && isfinite(sn) && isfinite(tn) &&
          sn > 0.0 && tn > 0.0,
          "probe finite positive NLLs: student=%.6f teacher=%.6f gap=%.6f",
          sn, tn, gap);
    /* The demonstration prefix must actually change the teacher prediction:
     * the teacher NLL differs from the no-demo student NLL. */
    CHECK(fabs(sn - tn) > 1e-7,
          "demo changes teacher NLL: student=%.6f teacher=%.6f diff=%.6f",
          sn, tn, sn - tn);
    /* Independent cross-entropy recomputation of both contexts. */
    size_t prompt_len = strlen(prompt);
    size_t demo_len = strlen(demo);
    size_t split = demo_len / 2u;
    if (split == 0u) split = 1u;
    if (split >= demo_len) split = demo_len - 1u;
    uint8_t *tctx = (uint8_t *)malloc(prompt_len + split);
    CHECK(tctx != NULL, "reference context allocation");
    if (tctx) {
        memcpy(tctx, prompt, prompt_len);
        memcpy(tctx + prompt_len, demo, split);
        double sn_ref = ref_tail_nll(
            &m, (const uint8_t *)prompt, prompt_len,
            (const uint8_t *)demo + split, demo_len - split);
        double tn_ref = ref_tail_nll(
            &m, tctx, prompt_len + split,
            (const uint8_t *)demo + split, demo_len - split);
        CHECK(fabs(sn - sn_ref) < 1e-6,
              "student NLL matches independent CE: %.6f vs %.6f", sn, sn_ref);
        CHECK(fabs(tn - tn_ref) < 1e-6,
              "teacher NLL matches independent CE: %.6f vs %.6f", tn, tn_ref);
        /* Sign/threshold contract used by the gate: gap = student - teacher,
         * so a positive gap means the demo-conditioned teacher beats the
         * student; the gate passes exactly when gap >= threshold. */
        double measured = sn_ref - tn_ref;
        CHECK(fabs(gap - measured) < 1e-6,
              "gap equals independent student-teacher NLL diff: %.6f vs %.6f",
              gap, measured);
        CHECK((gap >= 0.0) == (sn >= tn),
              "gap sign consistent with student-teacher ordering");
        CHECK((gap >= cfg.icl_gap_threshold) ==
                  (measured >= cfg.icl_gap_threshold),
              "threshold comparison agrees with independent gap "
              "(gap=%.6f threshold=%.6f)", gap, cfg.icl_gap_threshold);
        free(tctx);
    }
    wubu_free(&m);
    return 0;
}

/* probe_case: 0 = probe disabled, 1 = probe enabled and passing with a
 * realistic threshold (just below the measured gap), 2 = probe enabled and
 * failing with a realistic threshold (just above the measured gap),
 * 3 = default threshold (whichever branch it selects, the recorded result
 * must agree with the measured gap). */
static int run_mode_interaction(bool isdft, int probe_case)
{
    WuBuModel m;
    init_tiny(&m, 7777u);
    WuBuContinualCfg cfg;
    wubu_continual_train_default_cfg(&cfg);
    cfg.scale_enabled = false;
    cfg.update_mode = isdft ? WUBU_CONTINUAL_UPDATE_ISDFT
                            : WUBU_CONTINUAL_UPDATE_SDFT;
    cfg.sdft_max_tokens = 6u;
    cfg.adapt_steps = 1u;

    double measured_gap = 0.0;
    if (probe_case != 0) {
        int prc = wubu_continual_icl_probe(
            &m, &cfg, (const uint8_t *)k_payload, strlen(k_payload),
            (const uint8_t *)k_response, strlen(k_response),
            &measured_gap, NULL, NULL);
        CHECK(prc == WUBU_CONTINUAL_TRAIN_OK,
              "pre-measured ICL gap rc=%d gap=%.6f", prc, measured_gap);
        cfg.icl_probe_enabled = true;
        if (probe_case == 1) cfg.icl_gap_threshold = measured_gap - 0.01;
        else if (probe_case == 2) cfg.icl_gap_threshold = measured_gap + 0.01;
        /* probe_case 3 keeps the default realistic threshold. */
    } else {
        cfg.icl_probe_enabled = false;
    }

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
          "mode=%s probe_case=%d interaction returns OK (rc=%d)",
          isdft ? "isdft" : "sdft", probe_case, rc);
    CHECK(res.admitted, "interaction admitted");
    int budget_ok = 1;
    for (size_t i = 0u; i < m.n_params; i++)
        if (!isfinite((double)m.params[i])) budget_ok = 0;
    CHECK(budget_ok, "weights remain finite after shadow update/rollback");

    if (probe_case == 0) {
        CHECK(!res.icl_probe_evaluated, "ICL probe disabled");
        CHECK(res.update_mode_used ==
                  (isdft ? WUBU_CONTINUAL_UPDATE_ISDFT
                         : WUBU_CONTINUAL_UPDATE_SDFT),
              "update mode %d applied", res.update_mode_used);
        CHECK(res.sdft_sampled_tokens == cfg.sdft_max_tokens,
              "sampled %zu on-policy tokens", res.sdft_sampled_tokens);
        CHECK(isfinite(res.sdft_reverse_kl),
              "self-distillation KL finite: %.6f", res.sdft_reverse_kl);
    } else {
        CHECK(res.icl_probe_evaluated, "ICL probe evaluated");
        CHECK(fabs(res.icl_gap - measured_gap) < 1e-12,
              "in-loop probe gap %.9f matches pre-measured %.9f",
              res.icl_gap, measured_gap);
        int expect_pass = (res.icl_gap >= cfg.icl_gap_threshold);
        CHECK(res.icl_probe_passed == expect_pass,
              "probe pass flag %d matches gap %.6f vs threshold %.6f",
              (int)res.icl_probe_passed, res.icl_gap,
              cfg.icl_gap_threshold);
        if (probe_case == 1) {
            CHECK(res.icl_probe_passed,
                  "probe passes realistic threshold %.6f < gap %.6f",
                  cfg.icl_gap_threshold, res.icl_gap);
        }
        if (probe_case == 2) {
            CHECK(!res.icl_probe_passed,
                  "probe fails realistic threshold %.6f > gap %.6f",
                  cfg.icl_gap_threshold, res.icl_gap);
        }
        if (expect_pass) {
            CHECK(res.update_mode_used ==
                      (isdft ? WUBU_CONTINUAL_UPDATE_ISDFT
                             : WUBU_CONTINUAL_UPDATE_SDFT),
                  "probe pass keeps update mode %d", res.update_mode_used);
            CHECK(res.sdft_sampled_tokens == cfg.sdft_max_tokens,
                  "sampled %zu on-policy tokens", res.sdft_sampled_tokens);
            CHECK(isfinite(res.sdft_reverse_kl),
                  "self-distillation KL finite: %.6f",
                  res.sdft_reverse_kl);
        } else {
            CHECK(res.update_mode_used == WUBU_CONTINUAL_UPDATE_SFT,
                  "auto-fallback to SFT (used=%d)", res.update_mode_used);
        }
    }
    wubu_free(&m);
    return 0;
}

static int test_gated_modes(void)
{
    printf("\n=== Test 4: SDFT/iSDFT wired through gated interaction + fallback ===\n");
    run_mode_interaction(false, 0);
    run_mode_interaction(true, 0);
    run_mode_interaction(false, 1);
    run_mode_interaction(true, 1);
    run_mode_interaction(false, 2);
    run_mode_interaction(true, 2);
    run_mode_interaction(false, 3);
    run_mode_interaction(true, 3);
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

static int test_temperature_scaling(void)
{
    printf("\n=== Test 6: reverse-KL loss matches temperature-scaled gradient ===\n");
    WuBuModel m;
    init_tiny(&m, 9091u);
    const size_t V = (size_t)m.cfg.vocab_size;
    const uint32_t loops = (m.cfg.n_loops > 0u) ? (uint32_t)m.cfg.n_loops : 1u;
    uint8_t tokens[12];
    for (size_t i = 0u; i < sizeof(tokens); i++)
        tokens[i] = (uint8_t)(17u + (i * 5u) % 60u);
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
        teacher[i] = student[i] + 0.3f * sinf((float)i * 0.37f + 0.5f);

    const double temp = 2.5;
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) {
        free(student); free(teacher);
        CHECK(0, "setup: grad allocation failed");
        return -1;
    }
    double out_kl = 0.0;
    double loss = wubu_seq_reverse_kl_grad(
        &m, tokens, T, loops, teacher, NULL, temp, grad, NULL, &out_kl);
    CHECK(isfinite(loss) && loss > 0.0,
          "temperature-scaled reverse-KL loss finite: %.6f", loss);

    /* Independent reference: mean KL(softmax(z_s/T) || softmax(z_t/T)). */
    double invT = 1.0 / temp;
    double ref_kl = 0.0;
    for (size_t t = 0u; t < T; t++) {
        double zs[1024], zt[1024];
        double max_s = -1e300, max_t = -1e300;
        for (size_t v = 0u; v < V && v < 1024u; v++) {
            zs[v] = (double)student[t * V + v] * invT;
            zt[v] = (double)teacher[t * V + v] * invT;
            if (zs[v] > max_s) max_s = zs[v];
            if (zt[v] > max_t) max_t = zt[v];
        }
        double sum_s = 0.0, sum_t = 0.0;
        for (size_t v = 0u; v < V && v < 1024u; v++) {
            sum_s += exp(zs[v] - max_s);
            sum_t += exp(zt[v] - max_t);
        }
        double kl = 0.0;
        for (size_t v = 0u; v < V && v < 1024u; v++) {
            double lp = zs[v] - max_s - log(sum_s);
            double lq = zt[v] - max_t - log(sum_t);
            kl += exp(lp) * (lp - lq);
        }
        ref_kl += kl;
    }
    ref_kl /= (double)T;
    double want = temp * temp * ref_kl;
    CHECK(fabs(loss - want) < 1e-4,
          "reported loss equals T^2*KL (T=%.2f): got %.6f want %.6f"
          " (unscaled KL %.6f)", temp, loss, want, ref_kl);
    CHECK(fabs(out_kl - want) < 1e-4,
          "reported out_kl equals differentiated loss: %.6f vs %.6f",
          out_kl, want);

    free(student); free(teacher); free(grad);
    return 0;
}

int main(void)
{
    test_reverse_kl_descent();
    test_isdft_target();
    test_icl_probe();
    test_gated_modes();
    test_enabled_default();
    test_temperature_scaling();
    printf("\nSDFT TESTS: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
