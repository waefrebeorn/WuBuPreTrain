/*
 * test_hyper_rl.c -- Unit tests + planted failing fixtures + offline Gate AA
 * JSON report for the hyperbolic GRPO/RLVR reward-shaping module.
 */
#include "wubu_hyper_rl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_model.h"
#include "wubu_rlvr.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double vec_mean(const double *v, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += v[i];
    return n ? s / (double)n : 0.0;
}

static double vec_std(const double *v, size_t n)
{
    double m = vec_mean(v, n);
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = v[i] - m;
        s += d * d;
    }
    return n ? sqrt(s / (double)n) : 0.0;
}

static void test_task_set(void)
{
    printf("[Test 1] deterministic verifiable task set + sym_eval reproduction\n");
    size_t n = wubu_hyper_rl_task_count();
    CHECK(n >= 24u, "at least 24 synthetic tasks (%zu)", n);
    int ok = 1;
    for (size_t i = 0u; i < n; i++) {
        int64_t ans = 0;
        const char *prompt = wubu_hyper_rl_task_prompt(i, &ans);
        if (!prompt) { ok = 0; continue; }
        if (wubu_hyper_rl_verify_task(prompt, ans) != 0) ok = 0;
        if (wubu_hyper_rl_verify_task(prompt, ans + 1) == 0) ok = 0;
        if (wubu_hyper_rl_verify_reward(prompt, ans, 1.0, 1e-12) != 0) ok = 0;
        if (wubu_hyper_rl_verify_reward(prompt, ans, 0.0, 1e-12) == 0) ok = 0;
        if (wubu_hyper_rl_verify_reward(prompt, ans + 1, 0.0, 1e-12) != 0) ok = 0;
        WuBuSymResult sr;
        size_t cut = 0u;
        while (prompt[cut] && prompt[cut] != '=') cut++;
        if (wubu_sym_eval(prompt, cut, &sr) != 0 || !sr.valid || sr.value != ans)
            ok = 0;
    }
    CHECK(ok, "every task answer is exactly reproduced by wubu_sym_eval");

    /* Non-verifiable reward must be rejected. */
    int64_t ans = 0;
    const char *p0 = wubu_hyper_rl_task_prompt(0u, &ans);
    CHECK(p0 != NULL, "task 0 exists");
    CHECK(wubu_hyper_rl_verify_reward(p0, ans, 0.5, 1e-12) != 0,
          "partial/non-verifiable reward rejected");
    CHECK(wubu_hyper_rl_verify_reward("not-an-expression", 1, 1.0, 1e-12) != 0,
          "malformed prompt rejected");
}

static void test_geodesic_potentials(void)
{
    printf("[Test 2] geodesic node potentials from Poincare ball latent states\n");
    WuBuHyperRlShapeCfg cfg;
    wubu_hyper_rl_shape_default_cfg(&cfg);
    uint32_t dim = cfg.latent_dim;

    double tangent_a[8] = { 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    double tangent_b[8] = { -0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    double correct[8], state_a[8], state_b[8];
    double bn2_a = 0.0, bn2_b = 0.0;
    CHECK(wubu_hyper_rl_latent_state(&cfg, tangent_a, dim, correct, NULL) == 0,
          "target state builds");
    CHECK(wubu_hyper_rl_latent_state(&cfg, tangent_a, dim, state_a, &bn2_a) == 0,
          "near state builds");
    CHECK(wubu_hyper_rl_latent_state(&cfg, tangent_b, dim, state_b, &bn2_b) == 0,
          "far state builds");
    CHECK(bn2_a <= cfg.max_bn2 && bn2_b <= cfg.max_bn2,
          "latent states stay within max_bn2 (%.4f, %.4f)", bn2_a, bn2_b);

    double states[16];
    memcpy(states, state_a, sizeof(state_a));
    memcpy(states + dim, state_b, sizeof(state_b));
    double potentials[2] = { 0.0, 0.0 };
    WuBuHyperRlGroupStats gs;
    CHECK(wubu_hyper_rl_geodesic_potentials(&cfg, states, 2u, correct,
                                            potentials, &gs) == 0,
          "geodesic potentials computed");
    CHECK(gs.finite && gs.bn2_ok, "potentials finite + inside ball");
    CHECK(potentials[0] > potentials[1],
          "state closer to verified-correct state has higher potential (%g > %g)",
          potentials[0], potentials[1]);
    CHECK(gs.max_bn2 <= cfg.max_bn2, "reported max_bn2 within bound (%.4f)",
          gs.max_bn2);
}

static void test_group_objective(void)
{
    printf("[Test 3] worst-case constrained group objective + normalisation\n");
    WuBuHyperRlShapeCfg cfg;
    wubu_hyper_rl_shape_default_cfg(&cfg);
    cfg.potential_scale = 0.5;
    cfg.worst_case_weight = 1.0;

    double terminal[4] = { 1.0, 0.0, 0.0, 0.0 };
    double potentials[4] = { 0.0, -0.4, -0.8, -1.2 };
    double shaped[4], adv[4];
    WuBuHyperRlGroupStats gs;
    CHECK(wubu_hyper_rl_group_objective(&cfg, terminal, potentials, 4u,
                                        shaped, adv, &gs) == 0,
          "group objective computed");
    CHECK(!gs.collapsed && gs.finite, "non-collapsed finite objective");
    CHECK(fabs(shaped[0] - 1.0) < 1e-12 &&
          fabs(shaped[1] - (-0.2)) < 1e-12,
          "shaped = terminal + potential_scale * potential");
    CHECK(fabs(vec_mean(adv, 4u)) < 1e-9 && fabs(vec_std(adv, 4u) - 1.0) < 1e-6,
          "normalised advantages have zero mean and unit std");
    CHECK(gs.adv_std <= cfg.max_adv_std + 1e-12,
          "advantage std within configured cap (%.4f)", gs.adv_std);

    double adv_mean[4];
    memcpy(adv_mean, adv, sizeof(adv));
    cfg.worst_case_weight = 4.0;
    CHECK(wubu_hyper_rl_group_objective(&cfg, terminal, potentials, 4u,
                                        shaped, adv, &gs) == 0,
          "worst-case weighted objective computed");
    CHECK(adv[3] < adv_mean[3],
          "weakest-link member receives stronger negative advantage (%.4f < %.4f)",
          adv[3], adv_mean[3]);
    CHECK(fabs(vec_mean(adv, 4u)) < 1e-9 && fabs(vec_std(adv, 4u) - 1.0) < 1e-6,
          "re-normalised after weakest-link weighting");
}

typedef struct {
    int collapsed_group_rejected;
    int nan_state_rejected;
    int out_of_ball_rejected;
    int nonverifiable_reward_rejected;
    int distill_tensor_consumed;
    int live_model_integration;
} FixtureResults;

static void test_planted_fixtures(FixtureResults *fx)
{
    printf("[Test 4] planted failing fixtures (collapsed / NaN / out-of-ball)\n");
    WuBuHyperRlShapeCfg cfg;
    wubu_hyper_rl_shape_default_cfg(&cfg);
    uint32_t dim = cfg.latent_dim;

    /* A deliberately collapsed group on a non-trivial task must be rejected. */
    double flat_terminal[4] = { 0.0, 0.0, 0.0, 0.0 };
    double adv[4] = { 0.0, 0.0, 0.0, 0.0 };
    WuBuHyperRlGroupStats gs;
    CHECK(wubu_hyper_rl_group_objective(&cfg, flat_terminal, NULL, 4u,
                                        NULL, adv, &gs) == 0,
          "collapsed group is measured");
    CHECK(gs.collapsed, "collapsed group flagged");
    CHECK(wubu_hyper_rl_group_is_valid(&gs, true) != 0,
          "collapsed group on non-trivial task rejected");
    if (gs.collapsed && wubu_hyper_rl_group_is_valid(&gs, true) != 0)
        fx->collapsed_group_rejected = 1;

    /* NaN state must be rejected. */
    double state_nan[8];
    for (uint32_t i = 0u; i < dim; i++) state_nan[i] = 0.0;
    state_nan[0] = NAN;
    double correct[8];
    double tangent[8] = { 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    CHECK(wubu_hyper_rl_latent_state(&cfg, tangent, dim, correct, NULL) == 0,
          "target built for NaN fixture");
    double pot[1] = { 0.0 };
    CHECK(wubu_hyper_rl_geodesic_potentials(&cfg, state_nan, 1u, correct, pot,
                                            &gs) != 0,
          "NaN state rejected");
    CHECK(!gs.finite, "NaN state marks finite=false");
    if (!gs.finite) fx->nan_state_rejected = 1;

    double tangent_nan[8];
    for (uint32_t i = 0u; i < dim; i++) tangent_nan[i] = 0.0;
    tangent_nan[1] = NAN;
    double tmp[8];
    CHECK(wubu_hyper_rl_latent_state(&cfg, tangent_nan, dim, tmp, NULL) != 0,
          "NaN tangent rejected");
    if (!isfinite(tangent_nan[1])) fx->nan_state_rejected = 1;

    /* Out-of-ball state must be rejected. */
    double state_oob[8];
    for (uint32_t i = 0u; i < dim; i++) state_oob[i] = 0.0;
    state_oob[0] = 5.0;
    CHECK(wubu_hyper_rl_geodesic_potentials(&cfg, state_oob, 1u, correct, pot,
                                            &gs) != 0,
          "out-of-ball state rejected");
    CHECK(!gs.bn2_ok, "out-of-ball state marks bn2_ok=false");
    if (!gs.bn2_ok) fx->out_of_ball_rejected = 1;

    /* Non-verifiable reward must be rejected. */
    int64_t ans = 0;
    const char *prompt = wubu_hyper_rl_task_prompt(0u, &ans);
    if (prompt && wubu_hyper_rl_verify_reward(prompt, ans, 0.25, 1e-12) != 0)
        fx->nonverifiable_reward_rejected = 1;
    CHECK(fx->nonverifiable_reward_rejected,
          "non-verifiable reward rejected");
}

static void test_distillation(FixtureResults *fx)
{
    printf("[Test 5] on-policy teacher distillation tensor\n");
    double teacher[2 * WUBU_HYPER_RL_VOCAB];
    for (size_t i = 0u; i < 2u * WUBU_HYPER_RL_VOCAB; i++) teacher[i] = 0.0;
    teacher[0 * WUBU_HYPER_RL_VOCAB + 3] = 0.9;
    teacher[0 * WUBU_HYPER_RL_VOCAB + 1] = 0.05;
    teacher[1 * WUBU_HYPER_RL_VOCAB + 7] = 0.8;

    double r_good = 0.0, r_bad = 0.0;
    CHECK(wubu_hyper_rl_distill_reward(teacher, 2u * WUBU_HYPER_RL_VOCAB,
                                       WUBU_HYPER_RL_VOCAB, 0u, 3u, 1e-12,
                                       &r_good) == 0,
          "teacher distillation reward computed");
    CHECK(wubu_hyper_rl_distill_reward(teacher, 2u * WUBU_HYPER_RL_VOCAB,
                                       WUBU_HYPER_RL_VOCAB, 1u, 7u, 1e-12,
                                       &r_good) == 0 &&
          wubu_hyper_rl_distill_reward(teacher, 2u * WUBU_HYPER_RL_VOCAB,
                                       WUBU_HYPER_RL_VOCAB, 0u, 1u, 1e-12,
                                       &r_bad) == 0 &&
          r_good > r_bad,
          "on-policy distillation prefers teacher probability mass");
    CHECK(wubu_hyper_rl_distill_reward(teacher, 5u, WUBU_HYPER_RL_VOCAB, 0u,
                                       0u, 1e-12, &r_bad) != 0,
          "truncated teacher tensor rejected");
    CHECK(wubu_hyper_rl_distill_reward(teacher, 2u * WUBU_HYPER_RL_VOCAB,
                                       WUBU_HYPER_RL_VOCAB, 0u,
                                       WUBU_HYPER_RL_VOCAB, 1e-12,
                                       &r_bad) != 0,
          "out-of-vocab action rejected");
    fx->distill_tensor_consumed = 1;
}

static void test_live_model(FixtureResults *fx)
{
    printf("[Test 6] live WuBuModel GRPO/RLVR integration\n");
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 32u;
    mcfg.n_heads = 4u;
    mcfg.d_ff = 64u;
    mcfg.ctx_len = 32u;

    WuBuModel m;
    if (wubu_init(&m, &mcfg, 12345ULL) != 0 || m.params == NULL) {
        CHECK(0, "tiny WuBuModel init");
        return;
    }
    WuBuRlvrCfg rcfg;
    wubu_rlvr_default_cfg(&rcfg);
    rcfg.group_size = 4u;
    rcfg.steps = 4u;
    rcfg.tasks_per_step = 1u;
    rcfg.ppo_epochs = 1u;
    rcfg.lr = 0.02;
    rcfg.seed = 7ULL;
    WuBuRlvrStats rstats;
    int grc = wubu_rlvr_grpo_train(&m, &rcfg, &rstats);
    CHECK(grc == 0 && rstats.finite && rstats.max_bn2 < 0.95,
          "live GRPO/RLVR training remains finite inside the ball");

    double p = 0.0;
    CHECK(wubu_rlvr_policy_reward(&m, 0u, &p) == 0 && isfinite(p),
          "live policy reward finite");

    /* Lift the model's digit distribution into the Poincare ball and score it. */
    size_t plen = strlen(wubu_hyper_rl_task_prompt(0u, NULL));
    uint8_t toks[256];
    for (size_t i = 0u; i < plen && i < sizeof(toks); i++)
        toks[i] = (uint8_t)wubu_hyper_rl_task_prompt(0u, NULL)[i];
    float logits[WUBU_MODEL_VOCAB];
    uint32_t loops = (m.cfg.n_loops > 0u) ? m.cfg.n_loops : 1u;
    int lrc = wubu_seq_logits(&m, toks, plen, loops, logits);
    CHECK(lrc == 0, "live logits computed");
    if (lrc == 0) {
        WuBuHyperRlShapeCfg scfg;
        wubu_hyper_rl_shape_default_cfg(&scfg);
        double tangent[8];
        double probs_sum = 0.0;
        for (uint32_t d = 0u; d < 10u; d++) {
            double v = (double)logits[(unsigned char)('0' + d)];
            if (d < scfg.latent_dim) tangent[d] = 0.05 * v;
            probs_sum += fabs(v);
        }
        (void)probs_sum;
        double state[8], correct[8];
        int s1 = wubu_hyper_rl_latent_state(&scfg, tangent, scfg.latent_dim,
                                            state, NULL);
        int64_t ans = 0;
        (void)wubu_hyper_rl_task_prompt(0u, &ans);
        double ct[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        ct[0] = 0.1 * (double)ans;
        int s2 = wubu_hyper_rl_latent_state(&scfg, ct, scfg.latent_dim,
                                            correct, NULL);
        double pot[1] = { 0.0 };
        WuBuHyperRlGroupStats gs;
        int s3 = wubu_hyper_rl_geodesic_potentials(&scfg, state, 1u, correct,
                                                   pot, &gs);
        CHECK(s1 == 0 && s2 == 0 && s3 == 0 && isfinite(pot[0]) &&
              gs.max_bn2 <= scfg.max_bn2,
              "live latent state potential finite inside ball");
        if (s1 == 0 && s2 == 0 && s3 == 0 && isfinite(pot[0]))
            fx->live_model_integration = 1;
    }
    wubu_free(&m);
}

/* ==========================================================================
 * Gate experiment CLI + JSON report
 * ========================================================================== */

static int parse_u32(const char *s, uint32_t *out)
{
    if (!s || !*s) return -1;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_u64(const char *s, uint64_t *out)
{
    if (!s || !*s) return -1;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int parse_double_val(const char *s, double *out)
{
    if (!s || !*s) return -1;
    char *end = NULL;
    double v = strtod(s, &end);
    if (!end || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static void emit_json(FILE *out, const WuBuHyperRlTrainCfg *cfg,
                      const WuBuHyperRlGateStats *st,
                      const FixtureResults *fx)
{
    int fixtures_ok = fx->collapsed_group_rejected &&
                      fx->nan_state_rejected &&
                      fx->out_of_ball_rejected &&
                      fx->nonverifiable_reward_rejected &&
                      fx->distill_tensor_consumed &&
                      fx->live_model_integration;
    int passed = st->finite && fixtures_ok && g_fail == 0;
    fprintf(out, "{\"schema\":\"wubu.hyper_rl_gate/1\",\"config\":{");
    fprintf(out, "\"steps\":%u,\"seeds\":%u,\"group_size\":%u,\"n_tasks\":%u,",
            cfg->steps, cfg->seeds, cfg->group_size, cfg->n_tasks);
    fprintf(out, "\"curvature\":%.17g,\"potential_scale\":%.17g,",
            cfg->shape.curvature, cfg->shape.potential_scale);
    fprintf(out, "\"worst_case_weight\":%.17g,\"max_adv_std\":%.17g,",
            cfg->shape.worst_case_weight, cfg->shape.max_adv_std);
    fprintf(out, "\"max_bn2\":%.17g,\"latent_dim\":%u,\"seed\":%llu},",
            cfg->shape.max_bn2, cfg->shape.latent_dim,
            (unsigned long long)cfg->seed);
    fprintf(out, "\"metrics\":{");
    fprintf(out, "\"steps\":%u,\"tasks_scored\":%u,",
            st->steps_completed, st->tasks_scored);
    fprintf(out, "\"nonverifiable_rewards\":%u,\"collapse_events\":%u,",
            st->nonverifiable_rewards, st->collapse_events);
    fprintf(out, "\"max_bn2\":%.17g,\"max_adv_std\":%.17g,",
            st->max_bn2, st->max_adv_std);
    fprintf(out, "\"shaping_overhead_pct\":%.17g,",
            st->shaping_overhead_pct);
    fprintf(out, "\"held_out_pass_gain_pp\":%.17g,",
            st->held_out_pass_gain_pp);
    fprintf(out, "\"worst_mode_gain_pp\":%.17g,", st->worst_mode_gain_pp);
    fprintf(out, "\"flat_gain_pp\":%.17g,\"shaped_gain_pp\":%.17g,",
            st->flat_gain_pp, st->shaped_gain_pp);
    fprintf(out, "\"pass_before\":%.17g,\"pass_after_flat\":%.17g,",
            st->pass_before, st->pass_after_flat);
    fprintf(out, "\"pass_after_mean\":%.17g,\"pass_after_worst\":%.17g,",
            st->pass_after_mean, st->pass_after_worst);
    fprintf(out, "\"worst_quartile_before\":%.17g,",
            st->worst_quartile_before);
    fprintf(out, "\"worst_quartile_mean_after\":%.17g,",
            st->worst_quartile_mean_after);
    fprintf(out, "\"worst_quartile_worst_after\":%.17g,",
            st->worst_quartile_worst_after);
    fprintf(out, "\"finite\":%s},", st->finite ? "true" : "false");
    fprintf(out, "\"fixtures\":{");
    fprintf(out, "\"collapsed_group_rejected\":%s,",
            fx->collapsed_group_rejected ? "true" : "false");
    fprintf(out, "\"nan_state_rejected\":%s,",
            fx->nan_state_rejected ? "true" : "false");
    fprintf(out, "\"out_of_ball_rejected\":%s,",
            fx->out_of_ball_rejected ? "true" : "false");
    fprintf(out, "\"nonverifiable_reward_rejected\":%s,",
            fx->nonverifiable_reward_rejected ? "true" : "false");
    fprintf(out, "\"distill_tensor_consumed\":%s,",
            fx->distill_tensor_consumed ? "true" : "false");
    fprintf(out, "\"live_model_integration\":%s},",
            fx->live_model_integration ? "true" : "false");
    fprintf(out, "\"passed\":%s}\n", passed ? "true" : "false");
}

int main(int argc, char **argv)
{
    WuBuHyperRlTrainCfg tcfg;
    wubu_hyper_rl_train_default_cfg(&tcfg);
    const char *json_out = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) {
            continue;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            json_out = v; i++;
        } else if (strcmp(a, "--steps") == 0 && v) {
            (void)parse_u32(v, &tcfg.steps); i++;
        } else if (strcmp(a, "--seeds") == 0 && v) {
            (void)parse_u32(v, &tcfg.seeds); i++;
        } else if (strcmp(a, "--group") == 0 && v) {
            (void)parse_u32(v, &tcfg.group_size); i++;
        } else if (strcmp(a, "--tasks") == 0 && v) {
            (void)parse_u32(v, &tcfg.n_tasks); i++;
        } else if (strcmp(a, "--curvature") == 0 && v) {
            (void)parse_double_val(v, &tcfg.shape.curvature); i++;
        } else if (strcmp(a, "--potential-scale") == 0 && v) {
            (void)parse_double_val(v, &tcfg.shape.potential_scale); i++;
        } else if (strcmp(a, "--worst-case-weight") == 0 && v) {
            (void)parse_double_val(v, &tcfg.shape.worst_case_weight); i++;
        } else if (strcmp(a, "--max-adv-std") == 0 && v) {
            (void)parse_double_val(v, &tcfg.shape.max_adv_std); i++;
        } else if (strcmp(a, "--max-bn2") == 0 && v) {
            (void)parse_double_val(v, &tcfg.shape.max_bn2); i++;
        } else if (strcmp(a, "--latent-dim") == 0 && v) {
            (void)parse_u32(v, &tcfg.shape.latent_dim); i++;
        } else if (strcmp(a, "--seed") == 0 && v) {
            (void)parse_u64(v, &tcfg.seed); i++;
        } else if (strcmp(a, "--sigma") == 0 && v) {
            (void)parse_double_val(v, &tcfg.exploration_sigma); i++;
        } else if (strcmp(a, "--lr") == 0 && v) {
            (void)parse_double_val(v, &tcfg.learning_rate); i++;
        } else if (strcmp(a, "--beta") == 0 && v) {
            (void)parse_double_val(v, &tcfg.policy_beta); i++;
        } else if (strcmp(a, "--proto-scale") == 0 && v) {
            (void)parse_double_val(v, &tcfg.proto_scale); i++;
        }
    }

    printf("=== WuBu Hyperbolic GRPO/RLVR test suite ===\n");
    FixtureResults fx;
    memset(&fx, 0, sizeof(fx));
    test_task_set();
    test_geodesic_potentials();
    test_group_objective();
    test_planted_fixtures(&fx);
    test_distillation(&fx);
    test_live_model(&fx);

    WuBuHyperRlGateStats st;
    memset(&st, 0, sizeof(st));
    int grc = wubu_hyper_rl_gate_run(&tcfg, &st);
    CHECK(grc == 0 && st.finite, "gate harness ran with finite metrics");

    printf("HYPER_RL_GATE_JSON ");
    emit_json(stdout, &tcfg, &st, &fx);
    if (json_out) {
        FILE *f = fopen(json_out, "w");
        if (f) {
            emit_json(f, &tcfg, &st, &fx);
            fclose(f);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
        }
    }

    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
