/*
 * test_hyper_rl_model.c -- Gradient + held-out regression tests for the live
 * WuBuModel hyper-RL trainer (wubu_hyper_rl_model_train).
 *
 * Guards three properties the existing suite did not cover:
 *   1. wubu_seq_last_token_loss_grad matches central finite differences of the
 *      exact final-token NLL it advertises (the policy-gradient primitive).
 *   2. A training run moves the policy toward the verified-correct digit on a
 *      trained prompt (catches an inverted reward/gradient sign).
 *   3. The KL anchor is measured against the base (temperature 1) policy and
 *      when kl_beta > 0 it holds the policy closer to the frozen reference.
 */
#include "wubu_hyper_rl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_model.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, \
                ##__VA_ARGS__); \
    } \
} while (0)

static int tiny_model(WuBuModel *m, uint64_t seed)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 32u;
    if (wubu_init(m, &cfg, seed) != 0 || !m->params || m->n_params == 0u)
        return -1;
    return 0;
}

static double softmax_nll_at(const float *logits, uint8_t target)
{
    double mx = -1e300;
    for (uint32_t v = 0u; v < WUBU_MODEL_VOCAB; v++) {
        if (!isfinite((double)logits[v])) return NAN;
        if ((double)logits[v] > mx) mx = (double)logits[v];
    }
    double sum = 0.0;
    for (uint32_t v = 0u; v < WUBU_MODEL_VOCAB; v++)
        sum += exp((double)logits[v] - mx);
    if (!(sum > 0.0) || !isfinite(sum)) return NAN;
    return -((double)logits[target] - mx - log(sum));
}

static double last_token_nll(const WuBuModel *m, const uint8_t *toks,
                             size_t n_tokens)
{
    float logits[WUBU_MODEL_VOCAB];
    uint32_t loops = (m->cfg.n_loops > 0u) ? m->cfg.n_loops : 1u;
    if (wubu_seq_logits(m, toks, n_tokens - 1u, loops, logits) != 0)
        return NAN;
    return softmax_nll_at(logits, toks[n_tokens - 1u]);
}

static int prompt_digit_probs(const WuBuModel *m, const char *prompt,
                              double probs_out[10])
{
    size_t len = strlen(prompt);
    if (len == 0u || len >= 512u) return -1;
    uint8_t toks[512];
    for (size_t i = 0u; i < len; i++) toks[i] = (uint8_t)prompt[i];
    float logits[WUBU_MODEL_VOCAB];
    uint32_t loops = (m->cfg.n_loops > 0u) ? m->cfg.n_loops : 1u;
    if (wubu_seq_logits(m, toks, len, loops, logits) != 0) return -1;
    double mx = -1e300;
    for (uint32_t d = 0u; d < 10u; d++) {
        double v = (double)logits[(unsigned char)('0' + d)];
        if (!isfinite(v)) return -1;
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (uint32_t d = 0u; d < 10u; d++) {
        probs_out[d] = exp((double)logits[(unsigned char)('0' + d)] - mx);
        sum += probs_out[d];
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    for (uint32_t d = 0u; d < 10u; d++) probs_out[d] /= sum;
    return 0;
}

static void test_gradient_finite_difference(void)
{
    printf("[Test 1] analytic last-token NLL gradient vs central differences\n");
    WuBuModel m;
    if (tiny_model(&m, 20241217ULL) != 0) {
        CHECK(0, "tiny model init for gradient check");
        return;
    }
    const char *prompt = "3+4=";
    uint8_t toks[8];
    size_t plen = strlen(prompt);
    for (size_t i = 0u; i < plen; i++) toks[i] = (uint8_t)prompt[i];
    toks[plen] = (uint8_t)'7';
    size_t n_tokens = plen + 1u;

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) {
        CHECK(0, "gradient buffer");
        wubu_free(&m);
        return;
    }
    double bn2 = 0.0;
    double loss = wubu_seq_last_token_loss_grad(&m, toks, n_tokens, grad, &bn2);
    CHECK(isfinite(loss) && bn2 >= 0.0, "analytic gradient call succeeds");

    double grad_norm2 = 0.0;
    for (size_t i = 0u; i < m.n_params; i++) grad_norm2 += grad[i] * grad[i];
    CHECK(grad_norm2 > 0.0 && isfinite(grad_norm2),
          "analytic gradient is non-zero (%.6g)", grad_norm2);

    const size_t n_probe = 24u;
    size_t checked = 0u;
    double max_rel = 0.0;
    for (size_t k = 0u; k < n_probe; k++) {
        size_t idx = (k * (m.n_params - 1u)) / (n_probe - 1u);
        double p0 = (double)m.params[idx];
        double h = 1e-3 * (fabs(p0) > 1.0 ? fabs(p0) : 1.0);
        m.params[idx] = (float)(p0 + h);
        double lp = last_token_nll(&m, toks, n_tokens);
        m.params[idx] = (float)(p0 - h);
        double lm = last_token_nll(&m, toks, n_tokens);
        m.params[idx] = (float)p0;
        if (!isfinite(lp) || !isfinite(lm)) continue;
        double fd = (lp - lm) / (2.0 * h);
        double err = fabs(fd - grad[idx]);
        double scale = fmax(1.0, fabs(grad[idx]));
        double rel = err / scale;
        if (rel > max_rel) max_rel = rel;
        checked++;
    }
    CHECK(checked >= 16u, "finite-difference probes evaluated (%zu)", checked);
    CHECK(max_rel <= 5e-2,
          "analytic gradient matches central differences (max rel err %.3e)",
          max_rel);
    free(grad);
    wubu_free(&m);
}

static void test_policy_gradient_direction(void)
{
    printf("[Test 2] training raises the probability of the verified digit\n");
    WuBuModel m;
    if (tiny_model(&m, 777ULL) != 0) {
        CHECK(0, "tiny model init for policy-gradient test");
        return;
    }
    int64_t answer = 0;
    const char *prompt = wubu_hyper_rl_task_prompt(0u, &answer);
    CHECK(prompt != NULL && answer >= 0 && answer < 10,
          "static train prompt available");
    double before[10];
    CHECK(prompt_digit_probs(&m, prompt, before) == 0, "baseline probs");

    WuBuHyperRlModelCfg cfg;
    wubu_hyper_rl_model_default_cfg(&cfg);
    cfg.steps = 64u;
    cfg.group_size = 4u;
    cfg.train_tasks = 8u;
    cfg.heldout_tasks = 8u;
    cfg.lr = 0.002;
    cfg.kl_beta = 0.0;
    cfg.seed = 17ULL;
    WuBuHyperRlModelStats st;
    int rc = wubu_hyper_rl_model_train(&m, &cfg, &st);
    CHECK(rc == 0 && st.finite, "model trainer returns finite stats");
    CHECK(st.disjoint == 1, "train/held-out split disjoint");
    CHECK(st.train_tasks > 0u && st.heldout_tasks > 0u && st.steps_done == 64u,
          "trainer used %u/%u tasks for %u steps", st.train_tasks,
          st.heldout_tasks, st.steps_done);
    CHECK(st.params_changed > 0u, "trainer changed %llu parameters",
          (unsigned long long)st.params_changed);

    double after[10];
    CHECK(prompt_digit_probs(&m, prompt, after) == 0, "post-train probs");
    CHECK(after[answer] > before[answer] + 1e-3,
          "verified digit probability rises (%g -> %g)", before[answer],
          after[answer]);
    wubu_free(&m);
}

static double base_policy_kl(const WuBuModel *m, const WuBuModel *ref)
{
    double kl = 0.0;
    uint32_t n_tasks = (uint32_t)wubu_hyper_rl_task_count();
    for (uint32_t t = 0u; t < n_tasks; t += 2u) {
        int64_t ans = 0;
        const char *prompt = wubu_hyper_rl_task_prompt(t, &ans);
        if (!prompt) continue;
        double p[10], q[10];
        if (prompt_digit_probs(m, prompt, p) != 0 ||
            prompt_digit_probs(ref, prompt, q) != 0)
            continue;
        for (uint32_t d = 0u; d < 10u; d++) {
            double pd = p[d] > 1e-12 ? p[d] : 1e-12;
            double qd = q[d] > 1e-12 ? q[d] : 1e-12;
            kl += qd * (log(qd) - log(pd));
        }
    }
    return kl;
}

static WuBuModel clone_model(const WuBuModel *src)
{
    WuBuModel dst;
    memset(&dst, 0, sizeof(dst));
    dst = *src;
    dst.params = (float *)malloc(src->n_params * sizeof(float));
    if (dst.params) memcpy(dst.params, src->params,
                           src->n_params * sizeof(float));
    dst.borrowed_params = true;
    dst.opt_m = NULL;
    dst.opt_v = NULL;
    dst.opt_muon = NULL;
    dst.ema_params = NULL;
    return dst;
}

static void test_kl_temperature_and_anchor(void)
{
    printf("[Test 3] KL anchor is temperature independent and pulls to ref\n");
    WuBuModel base;
    if (tiny_model(&base, 424242ULL) != 0) {
        CHECK(0, "tiny model init for KL test");
        return;
    }
    WuBuModel ref = clone_model(&base);
    if (!ref.params) {
        CHECK(0, "reference clone");
        wubu_free(&base);
        return;
    }

    WuBuHyperRlModelCfg cfg;
    wubu_hyper_rl_model_default_cfg(&cfg);
    cfg.steps = 1u;
    cfg.group_size = 4u;
    cfg.train_tasks = 8u;
    cfg.heldout_tasks = 8u;
    cfg.lr = 1e-9; /* negligible update: base policy stays at the reference */
    cfg.kl_beta = 0.0;
    cfg.seed = 12345ULL;

    WuBuModel m1 = clone_model(&base);
    WuBuModel m2 = clone_model(&base);
    WuBuHyperRlModelStats s1, s2;
    cfg.temperature = 1.0;
    int rc1 = wubu_hyper_rl_model_train(&m1, &cfg, &s1);
    cfg.temperature = 0.01;
    int rc2 = wubu_hyper_rl_model_train(&m2, &cfg, &s2);
    CHECK(rc1 == 0 && rc2 == 0, "temperature runs succeed");
    CHECK(s1.mean_kl < 1e-6 && s2.mean_kl < 1e-6,
          "reported KL uses the base policy, not roll-out temperature "
          "(T=1: %.3e, T=0.01: %.3e)", s1.mean_kl, s2.mean_kl);

    /* Same seed, one step, kl_beta = 0 vs kl_beta = 0.5: the anchored update
     * must keep the base policy at least as close to the reference. */
    WuBuModel m3 = clone_model(&base);
    WuBuModel m4 = clone_model(&base);
    WuBuHyperRlModelCfg acfg = cfg;
    acfg.temperature = 1.0;
    acfg.steps = 1u;
    acfg.lr = 0.02;
    acfg.kl_beta = 0.0;
    WuBuHyperRlModelStats s3, s4;
    int rc3 = wubu_hyper_rl_model_train(&m3, &acfg, &s3);
    acfg.kl_beta = 0.5;
    int rc4 = wubu_hyper_rl_model_train(&m4, &acfg, &s4);
    double kl_free = base_policy_kl(&m3, &ref);
    double kl_anchored = base_policy_kl(&m4, &ref);
    CHECK(rc3 == 0 && rc4 == 0, "anchor runs succeed");
    CHECK(kl_anchored <= kl_free + 1e-12,
          "kl_beta=0.5 does not increase reference KL (%.6g <= %.6g)",
          kl_anchored, kl_free);

    free(ref.params);
    wubu_free(&m1);
    wubu_free(&m2);
    wubu_free(&m3);
    wubu_free(&m4);
    wubu_free(&base);
}

int main(void)
{
    printf("=== WuBu Hyper-RL model trainer gradient/held-out suite ===\n");
    test_gradient_finite_difference();
    test_policy_gradient_direction();
    test_kl_temperature_and_anchor();
    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
