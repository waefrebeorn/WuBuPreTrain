/*
 * test_flex_infer_mtp_exact.c -- Strict distributional regression gate for
 * stochastic (non-greedy) MTP speculative decoding.
 *
 * Regression being locked in:
 *   `wubu_mtp_spec_decode` in stochastic mode used to roll its draft chain with
 *   greedy argmax proposals and then verify with `wubu_speculative_verify`,
 *   which re-sampled from the draft rows.  The target rows were therefore
 *   conditioned on the wrong prefix and the emitted sequence was NOT
 *   distributed as the target model (measured TV = 0.163 on a 4-token Markov
 *   model).  Exact speculative decoding requires the draft rows to be
 *   conditioned on the drafted tokens actually rolled forward and verification
 *   to accept/reject those exact proposals.
 *
 * Oracle: a tiny 4-token Markov target and an intentionally different draft
 * model.  The exact two-token joint distribution is available in closed form,
 * so the empirical MTP histogram can be compared to ground truth without
 * reusing any decoder code.  Gate: total-variation distance < 0.02 at
 * N = 120000 draws.
 *
 * Pure C11, builds clean with -Werror and ASan/UBSan/LSan.
 */
#include "wubu_flex_infer.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define PROBE_VOCAB 4u
#define PROBE_DRAWS 120000u
#define PROBE_TV_MAX 0.02

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

/* Target: 0.85 mass on the successor of the last token, 0.05 elsewhere. */
static int probe_target_logits(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                               float *out)
{
    (void)ctx;
    uint32_t last = n_tokens > 0u ? tokens[n_tokens - 1u] % PROBE_VOCAB : 0u;
    uint32_t hot = (last + 1u) % PROBE_VOCAB;
    double theta = 0.85;
    double other = (1.0 - theta) / (double)(PROBE_VOCAB - 1u);
    for (uint32_t i = 0; i < PROBE_VOCAB; i++) {
        double p = (i == hot) ? theta : other;
        out[i] = (float)log(p);
    }
    return 0;
}

/* Draft: 0.70 mass on the successor's successor, 0.10 elsewhere.  Different
 * from the target on purpose so every pass exercises accept and reject. */
static int probe_draft_logits(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                              float *out)
{
    (void)ctx;
    uint32_t last = n_tokens > 0u ? tokens[n_tokens - 1u] % PROBE_VOCAB : 0u;
    uint32_t hot = (last + 2u) % PROBE_VOCAB;
    double theta = 0.70;
    double other = (1.0 - theta) / (double)(PROBE_VOCAB - 1u);
    for (uint32_t i = 0; i < PROBE_VOCAB; i++) {
        double p = (i == hot) ? theta : other;
        out[i] = (float)log(p);
    }
    return 0;
}

/* Closed-form target joint for two tokens after prompt {0}. */
static void probe_exact_joint(double joint[PROBE_VOCAB * PROBE_VOCAB])
{
    const double theta = 0.85;
    const double other = (1.0 - theta) / (double)(PROBE_VOCAB - 1u);
    for (uint32_t first = 0; first < PROBE_VOCAB; first++) {
        double p_first = (first == 1u) ? theta : other;
        uint32_t hot_second = (first + 1u) % PROBE_VOCAB;
        for (uint32_t second = 0; second < PROBE_VOCAB; second++) {
            double p_second = (second == hot_second) ? theta : other;
            joint[first * PROBE_VOCAB + second] = p_first * p_second;
        }
    }
}

static double probe_tv(const double a[PROBE_VOCAB * PROBE_VOCAB],
                       const double b[PROBE_VOCAB * PROBE_VOCAB])
{
    double sum = 0.0;
    for (uint32_t i = 0; i < PROBE_VOCAB * PROBE_VOCAB; i++) {
        sum += fabs(a[i] - b[i]);
    }
    return 0.5 * sum;
}

/* Independent nominal sampler used only to establish the finite-sample noise
 * floor for N draws (a control, never compared against decoder state). */
static void probe_control_hist(double hist[PROBE_VOCAB * PROBE_VOCAB],
                               uint64_t seed)
{
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, seed);
    memset(hist, 0, sizeof(double) * PROBE_VOCAB * PROBE_VOCAB);
    const double theta = 0.85;
    const double other = (1.0 - theta) / (double)(PROBE_VOCAB - 1u);
    for (uint32_t t = 0; t < PROBE_DRAWS; t++) {
        double u = wubu_flex_rng_f64(&rng);
        double acc = 0.0;
        uint32_t first = PROBE_VOCAB - 1u;
        for (uint32_t c = 0; c < PROBE_VOCAB; c++) {
            acc += (c == 1u) ? theta : other;
            if (u < acc) {
                first = c;
                break;
            }
        }
        uint32_t hot_second = (first + 1u) % PROBE_VOCAB;
        u = wubu_flex_rng_f64(&rng);
        acc = 0.0;
        uint32_t second = PROBE_VOCAB - 1u;
        for (uint32_t c = 0; c < PROBE_VOCAB; c++) {
            acc += (c == hot_second) ? theta : other;
            if (u < acc) {
                second = c;
                break;
            }
        }
        hist[first * PROBE_VOCAB + second] += 1.0;
    }
    for (uint32_t i = 0; i < PROBE_VOCAB * PROBE_VOCAB; i++) {
        hist[i] /= (double)PROBE_DRAWS;
    }
}

static void test_stochastic_mtp_matches_target(void)
{
    WuBuFlexModel target;
    memset(&target, 0, sizeof(target));
    target.vocab = PROBE_VOCAB;
    target.next_logits = probe_target_logits;

    double exact[PROBE_VOCAB * PROBE_VOCAB];
    double control[PROBE_VOCAB * PROBE_VOCAB];
    double mtp[PROBE_VOCAB * PROBE_VOCAB];
    probe_exact_joint(exact);
    probe_control_hist(control, 0xC0FFEEu);
    memset(mtp, 0, sizeof(mtp));

    WuBuMtpSpecConfig cfg;
    wubu_mtp_spec_config_default(&cfg);
    cfg.max_new_tokens = 2u;
    cfg.n_draft = 2u;
    cfg.greedy = 0u;
    cfg.draft_logits = probe_draft_logits;
    cfg.draft_ctx = NULL;

    uint32_t prompt[1] = { 0u };
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 0xBADC0DEu);
    WuBuMtpSpecStats stats;
    memset(&stats, 0, sizeof(stats));
    uint64_t accepted_total = 0u;
    uint64_t rejected_total = 0u;
    for (uint32_t t = 0; t < PROBE_DRAWS; t++) {
        uint32_t out[2] = { 0u, 0u };
        uint32_t n = 0u;
        int rc = wubu_mtp_spec_decode(&target, prompt, 1u, &cfg, &rng,
                                      out, 2u, &n, &stats);
        if (rc != 0 || n != 2u) {
            CHECK(0, "stochastic MTP draw succeeds with 2 tokens");
            return;
        }
        accepted_total += stats.accepted_tokens;
        rejected_total += stats.rejected_tokens;
        mtp[out[0] * PROBE_VOCAB + out[1]] += 1.0;
    }
    for (uint32_t i = 0; i < PROBE_VOCAB * PROBE_VOCAB; i++) {
        mtp[i] /= (double)PROBE_DRAWS;
    }

    double tv_control = probe_tv(control, exact);
    double tv_mtp = probe_tv(mtp, exact);
    double accept_rate = (accepted_total + rejected_total) > 0u
        ? (double)accepted_total / (double)(accepted_total + rejected_total) : 0.0;
    printf("[metric] mtp_stochastic_exact draws=%u tv_control=%.5f tv_mtp=%.5f "
           "acceptance=%.4f\n",
           PROBE_DRAWS, tv_control, tv_mtp, accept_rate);
    CHECK(tv_control < PROBE_TV_MAX, "control sampler converges to exact target");
    CHECK(tv_mtp < PROBE_TV_MAX,
          "stochastic MTP output is distributed as the exact target");
    CHECK(accept_rate > 0.0 && accept_rate < 1.0,
          "stochastic MTP exercises both accept and reject paths");
}

static void test_greedy_mtp_matches_target_rollout(void)
{
    WuBuFlexModel target;
    memset(&target, 0, sizeof(target));
    target.vocab = PROBE_VOCAB;
    target.next_logits = probe_target_logits;

    WuBuMtpSpecConfig cfg;
    wubu_mtp_spec_config_default(&cfg);
    cfg.max_new_tokens = 8u;
    cfg.n_draft = 3u;
    cfg.greedy = 1u;
    cfg.draft_logits = probe_draft_logits;
    cfg.draft_ctx = NULL;

    uint32_t matched = 0u;
    const uint32_t trials = 6u;
    for (uint32_t t = 0; t < trials; t++) {
        uint32_t prompt[1] = { t % PROBE_VOCAB };
        uint32_t ref[8];
        uint32_t ref_len = 0u;
        for (uint32_t i = 0; i < 8u; i++) {
            float logits[PROBE_VOCAB];
            uint32_t ctx[9];
            ctx[0] = prompt[0];
            for (uint32_t j = 0; j < i; j++) {
                ctx[1u + j] = ref[j];
            }
            if (probe_target_logits(NULL, ctx, 1u + i, logits) != 0) {
                break;
            }
            float best = logits[0];
            uint32_t best_i = 0u;
            for (uint32_t v = 1u; v < PROBE_VOCAB; v++) {
                if (logits[v] > best) {
                    best = logits[v];
                    best_i = v;
                }
            }
            ref[i] = best_i;
            ref_len++;
        }

        uint32_t got[8];
        uint32_t got_len = 0u;
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, 700u + t);
        WuBuMtpSpecStats stats;
        int rc = wubu_mtp_spec_decode(&target, prompt, 1u, &cfg, &rng,
                                      got, 8u, &got_len, &stats);
        int same = (rc == 0 && got_len == ref_len);
        for (uint32_t i = 0; same && i < got_len; i++) {
            same = (got[i] == ref[i]);
        }
        if (same) {
            matched++;
        }
    }
    printf("[metric] mtp_greedy_exact trials=%u matched=%u\n", trials, matched);
    CHECK(matched == trials, "greedy MTP output matches verifier-only rollout");
}

static void test_stochastic_self_draft_exactness(void)
{
    WuBuFlexModel target;
    memset(&target, 0, sizeof(target));
    target.vocab = PROBE_VOCAB;
    target.next_logits = probe_target_logits;

    WuBuMtpSpecConfig cfg;
    wubu_mtp_spec_config_default(&cfg);
    cfg.max_new_tokens = 2u;
    cfg.n_draft = 2u;
    cfg.greedy = 0u;
    cfg.draft_logits = NULL;
    cfg.draft_ctx = NULL;

    double exact[PROBE_VOCAB * PROBE_VOCAB];
    double mtp[PROBE_VOCAB * PROBE_VOCAB];
    probe_exact_joint(exact);
    memset(mtp, 0, sizeof(mtp));

    uint32_t prompt[1] = { 0u };
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 0x5EEDu);
    WuBuMtpSpecStats stats;
    memset(&stats, 0, sizeof(stats));
    uint64_t accepted_total = 0u;
    uint64_t rejected_total = 0u;
    for (uint32_t t = 0; t < PROBE_DRAWS; t++) {
        uint32_t out[2] = { 0u, 0u };
        uint32_t n = 0u;
        int rc = wubu_mtp_spec_decode(&target, prompt, 1u, &cfg, &rng,
                                      out, 2u, &n, &stats);
        if (rc != 0 || n != 2u) {
            CHECK(0, "self-draft MTP draw succeeds");
            return;
        }
        accepted_total += stats.accepted_tokens;
        rejected_total += stats.rejected_tokens;
        mtp[out[0] * PROBE_VOCAB + out[1]] += 1.0;
    }
    for (uint32_t i = 0; i < PROBE_VOCAB * PROBE_VOCAB; i++) {
        mtp[i] /= (double)PROBE_DRAWS;
    }
    double tv = probe_tv(mtp, exact);
    double accept_rate = (accepted_total + rejected_total) > 0u
        ? (double)accepted_total / (double)(accepted_total + rejected_total) : 0.0;
    printf("[metric] mtp_self_draft draws=%u tv=%.5f acceptance=%.4f\n",
           PROBE_DRAWS, tv, accept_rate);
    CHECK(tv < PROBE_TV_MAX, "self-draft stochastic MTP matches target distribution");
    CHECK(accept_rate == 1.0 && rejected_total == 0u,
          "self-draft accepts every proposal");
}

static void test_mtp_edges(void)
{
    WuBuFlexModel target;
    memset(&target, 0, sizeof(target));
    target.vocab = PROBE_VOCAB;
    target.next_logits = probe_target_logits;

    WuBuMtpSpecConfig cfg;
    wubu_mtp_spec_config_default(&cfg);
    cfg.max_new_tokens = 4u;
    cfg.n_draft = 2u;
    cfg.greedy = 0u;
    cfg.draft_logits = probe_draft_logits;

    uint32_t prompt[1] = { 0u };
    uint32_t out[4];
    uint32_t out_len = 0u;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 11u);

    WuBuMtpSpecConfig bad = cfg;
    bad.n_draft = 0u;
    CHECK(wubu_mtp_spec_decode(&target, prompt, 1u, &bad, &rng, out, 4u,
                               &out_len, NULL) != 0,
          "MTP rejects zero draft count");
    bad = cfg;
    bad.n_draft = WUBU_MTP_DRAFT_MAX + 1u;
    CHECK(wubu_mtp_spec_decode(&target, prompt, 1u, &bad, &rng, out, 4u,
                               &out_len, NULL) != 0,
          "MTP rejects oversized draft count");
    bad = cfg;
    bad.greedy = 0u;
    CHECK(wubu_mtp_spec_decode(&target, prompt, 1u, &bad, NULL, out, 4u,
                               &out_len, NULL) != 0,
          "MTP rejects stochastic mode without RNG");
    /* n_draft is clamped to the output budget rather than overrunning it. */
    CHECK(wubu_mtp_spec_decode(&target, prompt, 1u, &cfg, &rng, out, 1u,
                               &out_len, NULL) == 0 && out_len <= 1u,
          "MTP clamps draft chain to a small out_cap");
}

int main(void)
{
    printf("=== MTP Stochastic Exactness Regression Gate ===\n");
    test_stochastic_mtp_matches_target();
    test_greedy_mtp_matches_target_rollout();
    test_stochastic_self_draft_exactness();
    test_mtp_edges();
    printf("=== MTP Stochastic Exactness Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
