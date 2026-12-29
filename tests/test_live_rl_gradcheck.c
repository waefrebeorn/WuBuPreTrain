/*
 * test_live_rl_gradcheck.c -- Numeric finite-difference regression test for
 * the live RL policy gradient.
 *
 * The GRPO ratio and k3 KL in wubu_live_rl are defined over the digit
 * restricted policy p_digit = softmax('0'..'9' logits).  The policy gradient
 * must therefore differentiate -log p_digit(action | prompt), not the full
 * vocabulary cross-entropy.  This test central-differences that objective and
 * compares it against wubu_live_rl_digit_policy_grad(), and also proves the
 * uncorrected full-vocabulary gradient is rejected.
 */
#include "wubu_live_rl.h"
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static void digit_probs(const float *logits, double probs[WUBU_LIVE_RL_ACTION_VOCAB])
{
    double mx = (double)logits[(unsigned char)'0'];
    for (uint32_t d = 1u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) {
        double v = (double)logits[(unsigned char)('0' + d)];
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) {
        double e = exp((double)logits[(unsigned char)('0' + d)] - mx);
        probs[d] = e;
        sum += e;
    }
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) probs[d] /= sum;
}

static double neglogp_digit(const WuBuModel *m, const uint8_t *tokens,
                            size_t prefix_len, uint32_t action)
{
    float logits[WUBU_MODEL_VOCAB];
    if (wubu_seq_logits(m, tokens, prefix_len, 1u, logits) != 0) return NAN;
    double p[WUBU_LIVE_RL_ACTION_VOCAB];
    digit_probs(logits, p);
    return -log(p[action]);
}

/* Returns the max relative finite-difference error over every parameter whose
 * gradient is significant, and reports how many parameters were checked. */
static double fd_error(const WuBuModel *m, const uint8_t *tokens,
                       size_t prefix_len, uint32_t action,
                       const double *analytic, size_t *checked_out)
{
    double eps = 1e-3;
    double max_rel = 0.0;
    size_t checked = 0u;
    for (size_t k = 0u; k < m->n_params; k++) {
        float orig = m->params[k];
        m->params[k] = (float)((double)orig + eps);
        double lp = neglogp_digit(m, tokens, prefix_len, action);
        m->params[k] = (float)((double)orig - eps);
        double lm = neglogp_digit(m, tokens, prefix_len, action);
        m->params[k] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        if (!isfinite(fd)) { checked_out[0] = 0u; return INFINITY; }
        if (fabs(fd) < 1e-2 && fabs(analytic[k]) < 1e-2) continue;
        double denom = fabs(fd) > 1e-8 ? fabs(fd) : 1e-8;
        double rel = fabs(fd - (double)analytic[k]) / denom;
        if (rel > max_rel) max_rel = rel;
        checked++;
    }
    *checked_out = checked;
    return max_rel;
}

static void check_one_case(WuBuModel *m, const char *prompt, uint32_t action,
                           bool expect_corrected)
{
    size_t plen = strlen(prompt);
    uint8_t tokens[64];
    if (plen == 0u || plen + 1u >= sizeof(tokens)) { CHECK(0, "bad prompt"); return; }
    memcpy(tokens, prompt, plen);

    double *analytic = (double *)calloc(m->n_params, sizeof(double));
    if (!analytic) { CHECK(0, "gradient alloc"); return; }
    double bn2 = 0.0;
    int rc = wubu_live_rl_digit_policy_grad(m, tokens, plen, action,
                                            analytic, &bn2);
    CHECK(rc == WUBU_LIVE_RL_OK, "digit policy grad returns OK (rc=%d)", rc);
    CHECK(isfinite(bn2) && bn2 >= 0.0, "ball norm finite (%.6f)", bn2);
    if (rc != WUBU_LIVE_RL_OK) { free(analytic); return; }

    size_t checked = 0u;
    double max_rel = fd_error(m, tokens, plen, action, analytic, &checked);
    CHECK(checked >= 50u, "enough significant params checked (%zu)", checked);
    if (expect_corrected) {
        CHECK(max_rel <= 5e-2, "digit policy grad matches finite differences "
              "(max_rel=%.3e, checked=%zu)", max_rel, checked);
    } else {
        CHECK(max_rel > 5e-1, "uncorrected full-vocab gradient is rejected "
              "(max_rel=%.3e)", max_rel);
    }

    if (expect_corrected) {
        /* The full-vocabulary CE gradient is what the pre-fix loop applied; it
         * must not pass the same check, otherwise a regression would go
         * unnoticed. */
        double *naive = (double *)calloc(m->n_params, sizeof(double));
        if (!naive) { CHECK(0, "naive gradient alloc"); free(analytic); return; }
        uint8_t full[64];
        memcpy(full, prompt, plen);
        full[plen] = (uint8_t)('0' + action);
        double bn2_naive = 0.0;
        (void)wubu_seq_last_token_loss_grad(m, full, plen + 1u, naive,
                                            &bn2_naive);
        size_t naive_checked = 0u;
        double naive_rel = fd_error(m, tokens, plen, action, naive,
                                    &naive_checked);
        CHECK(naive_rel > 5e-1, "uncorrected full-vocab CE gradient differs "
              "(max_rel=%.3e)", naive_rel);
        printf("  case '%s' action=%u: digit max_rel=%.3e (%zu params), "
               "full-vocab max_rel=%.3e\n", prompt, action, max_rel, checked,
               naive_rel);
        free(naive);
    }
    free(analytic);
}

int main(void)
{
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 16u;
    mcfg.n_heads = 2u;
    mcfg.d_ff = 32u;
    mcfg.ctx_len = 32u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &mcfg, 7u) != 0 || m.params == NULL) {
        fprintf(stderr, "FAIL: tiny model init\n");
        return 1;
    }

    printf("=== WuBu live RL digit-policy gradient check ===\n");
    check_one_case(&m, "math:3+4=", 7u, true);
    check_one_case(&m, "os:2*3=", 6u, true);

    double *probe = (double *)calloc(m.n_params, sizeof(double));
    if (probe) {
        uint8_t toks[16];
        memcpy(toks, "math:3+4=", 9u);
        double bn2 = 0.0;
        CHECK(wubu_live_rl_digit_policy_grad(&m, toks, 9u, 10u, probe, &bn2) ==
              WUBU_LIVE_RL_ERR_ARG, "action outside digit vocab rejected");
        CHECK(wubu_live_rl_digit_policy_grad(&m, toks, 0u, 1u, probe, &bn2) ==
              WUBU_LIVE_RL_ERR_ARG, "empty prefix rejected");
        free(probe);
    }
    wubu_free(&m);

    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
