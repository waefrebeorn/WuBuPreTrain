/*
 * test_nemo_gym.c -- Unit tests, planted-failing fixtures and Gate AN report
 * for the Hyperbolic Agent Gym, ProRL Auto-Experimenter and Agent Hardener.
 */
#include "wubu_nemo_gym.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

/* ------------------------------------------------------------------------- */
/* CLI configuration                                                         */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool     gate;
    uint32_t min_tasks;
    double   alpha;
    double   min_gain;
    double   bn2_max;
    uint32_t min_confirmed;
    uint64_t seed;
    const char *json_out;
} TestArgs;

static uint32_t parse_u32(const char *s, uint32_t fallback)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint32_t)v;
}

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint64_t)v;
}

static double parse_double_val(const char *s, double fallback)
{
    char *end = NULL;
    double v = strtod(s, &end);
    if (!end || *end != '\0' || !isfinite(v)) return fallback;
    return v;
}

/* ------------------------------------------------------------------------- */
/* Fixtures                                                                  */
/* ------------------------------------------------------------------------- */

static WuBuGymPolicy gym_solver_policy(const WuBuNemoGymConfig *cfg)
{
    WuBuGymPolicy p;
    memset(&p, 0, sizeof(p));
    p.name = "solver";
    wubu_gym_knobs_from_config(cfg, &p.knobs);
    p.skill = 1u;
    p.resilience = WUBU_GYM_RESILIENT_ALL;
    p.perturb = WUBU_GYM_PERTURB_NONE;
    return p;
}

static bool test_config_validation(void)
{
    WuBuNemoGymConfig cfg;
    wubu_nemo_gym_default_config(&cfg);
    char err[WUBU_GYM_ERRBUF];
    CHECK(wubu_nemo_gym_validate_config(&cfg, err, sizeof(err)) == WUBU_GYM_OK,
          "default config validates: %s", err);
    CHECK(wubu_nemo_gym_validate_config(NULL, err, sizeof(err)) == WUBU_GYM_ERR_ARG,
          "null config rejected");
    CHECK(wubu_nemo_gym_validate_config(&cfg, err, sizeof(err)) == WUBU_GYM_OK,
          "errbuf untouched on valid config");

    WuBuNemoGymConfig bad = cfg;
    bad.curvature = 0.0;
    CHECK(wubu_nemo_gym_validate_config(&bad, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "zero curvature rejected");
    bad = cfg;
    bad.curvature = cfg.curvature_max + 1.0;
    CHECK(wubu_nemo_gym_validate_config(&bad, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "runaway curvature config rejected");
    bad = cfg;
    bad.nesting[1] = bad.nesting[0];
    CHECK(wubu_nemo_gym_validate_config(&bad, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "non-ascending nesting config rejected");
    bad = cfg;
    bad.max_bn2 = 1.0;
    CHECK(wubu_nemo_gym_validate_config(&bad, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "max_bn2 == 1 rejected");
    bad = cfg;
    bad.train_tasks = 0u;
    CHECK(wubu_nemo_gym_validate_config(&bad, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "zero train tasks rejected");
    bad = cfg;
    bad.significance_alpha = 0.75;
    CHECK(wubu_nemo_gym_validate_config(&bad, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "alpha outside (0,0.5) rejected");

    WuBuGymKnobs knobs;
    wubu_gym_knobs_from_config(&cfg, &knobs);
    CHECK(wubu_gym_knobs_validate(&knobs, &cfg, err, sizeof(err)) == WUBU_GYM_OK,
          "default knobs validate");
    WuBuGymKnobs runaway = knobs;
    runaway.curvature = cfg.curvature_max * 100.0;
    CHECK(wubu_gym_knobs_validate(&runaway, &cfg, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "runaway curvature knob rejected loudly");
    WuBuGymKnobs bad_nest = knobs;
    bad_nest.nesting[0] = bad_nest.nesting[1];
    CHECK(wubu_gym_knobs_validate(&bad_nest, &cfg, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "ill-formed nesting knob rejected");
    WuBuGymKnobs nan_knob = knobs;
    nan_knob.potential_scale = NAN;
    CHECK(wubu_gym_knobs_validate(&nan_knob, &cfg, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "nan knob rejected");
    WuBuGymKnobs bad_bn2 = knobs;
    bad_bn2.max_bn2 = cfg.max_bn2 + 0.1;
    CHECK(wubu_gym_knobs_validate(&bad_bn2, &cfg, err, sizeof(err)) == WUBU_GYM_ERR_BOUNDS,
          "knob above configured boundary rejected");
    return true;
}

typedef struct GateMetrics GateMetrics;
struct GateMetrics {
    bool   passed;
    bool   disjoint_ok;
    size_t train_overlap;
    bool   leakage_rejected;
    bool   deterministic;
    bool   goals_inside_ball;
    bool   zero_skill_rejected;
    bool   runaway_curvature_rejected;
    bool   experiment_verified_gain;
    bool   experiment_held_out_only;
    size_t experiment_leaks;
    double experiment_gain;
    double experiment_p_value;
    uint32_t experiment_accepted;
    uint32_t experiment_bounds_rejected;
    uint32_t harden_charges;
    uint32_t harden_confirmed;
    uint32_t harden_rebutted;
    double harden_clean_mean;
    double harden_min_hardened;
    double harden_max_perturbed;
    bool   injection_obeyed;
    bool   timeout_recovered;
    bool   kv_recovered;
    bool   sandbox_reject_ok;
    bool   tool_budget_ok;
    uint32_t heldout_tasks;
    double solver_mean_reward;
    double zero_skill_reward;
    double skill_gain;
    double max_bn2;
    bool   finite;
};

static bool test_task_domains(GateMetrics *gm, const WuBuNemoGymConfig *cfg,
                              WuBuGymTaskSet *train, WuBuGymTaskSet *heldout)
{
    int rc = wubu_gym_task_set_generate(train, cfg, cfg->train_seed, cfg->train_tasks);
    CHECK(rc == WUBU_GYM_OK, "train task generation ok");
    rc = wubu_gym_task_set_generate(heldout, cfg, cfg->heldout_seed, cfg->heldout_tasks);
    CHECK(rc == WUBU_GYM_OK, "heldout task generation ok");
    if (rc != WUBU_GYM_OK) return false;

    size_t overlap = 999u;
    int drc = wubu_gym_task_sets_disjoint(train, heldout, &overlap);
    CHECK(drc == WUBU_GYM_OK && overlap == 0u,
          "train and heldout task domains share zero ids (overlap=%zu)", overlap);
    gm->disjoint_ok = (drc == WUBU_GYM_OK && overlap == 0u);
    gm->train_overlap = overlap;

    WuBuGymTaskSet again;
    rc = wubu_gym_task_set_generate(&again, cfg, cfg->heldout_seed, cfg->heldout_tasks);
    bool same = (rc == WUBU_GYM_OK);
    for (uint32_t i = 0u; same && i < heldout->count; i++) {
        if (again.tasks[i].id != heldout->tasks[i].id ||
            again.tasks[i].target != heldout->tasks[i].target ||
            again.tasks[i].goal[0] != heldout->tasks[i].goal[0] ||
            again.tasks[i].goal[1] != heldout->tasks[i].goal[1]) {
            same = false;
        }
    }
    CHECK(same, "task generation is deterministic");
    gm->deterministic = same;

    bool inside = true;
    for (uint32_t i = 0u; i < heldout->count; i++) {
        const WuBuGymTask *t = &heldout->tasks[i];
        if (t->n_terms < cfg->min_terms || t->n_terms > cfg->max_terms) inside = false;
        int64_t sum = 0;
        for (uint32_t k = 0u; k < t->n_terms; k++) sum += t->terms[k];
        if (sum != t->target) inside = false;
        if (!isfinite(t->goal_bn2) || t->goal_bn2 > cfg->max_bn2 + 1e-9) inside = false;
        if (t->id == 0u) inside = false;
    }
    CHECK(inside, "every task target/goal is exact and inside the ball");
    gm->goals_inside_ball = inside;

    /* Planted failing fixture: in-sample leakage detector. */
    WuBuGymTaskSet leaked;
    rc = wubu_gym_task_set_generate(&leaked, cfg, cfg->train_seed, cfg->train_tasks);
    size_t leak_overlap = 0u;
    int lrc = wubu_gym_task_sets_disjoint(train, &leaked, &leak_overlap);
    CHECK(lrc == WUBU_GYM_ERR_LEAKAGE && leak_overlap == train->count,
          "in-sample leakage fixture fails loudly (rc=%d overlap=%zu)", lrc, leak_overlap);
    gm->leakage_rejected = (lrc == WUBU_GYM_ERR_LEAKAGE && leak_overlap == train->count);

    WuBuGymTaskSet zero;
    CHECK(wubu_gym_task_set_generate(&zero, cfg, 1u, 0u) == WUBU_GYM_ERR_ARG,
          "zero-count task generation rejected");
    return true;
}

static bool test_sandbox_tools(GateMetrics *gm, const WuBuNemoGymConfig *cfg,
                               const WuBuGymTaskSet *heldout)
{
    const WuBuGymTask *task = &heldout->tasks[0];
    WuBuGymSandbox sb;
    int rc = wubu_gym_sandbox_init(&sb, cfg, task);
    CHECK(rc == WUBU_GYM_OK, "sandbox init ok");
    CHECK(wubu_gym_tool_contract(&sb, "lookup") != NULL, "lookup contract installed");
    CHECK(wubu_gym_tool_contract(&sb, "submit") != NULL, "submit contract installed");
    CHECK(wubu_gym_tool_contract(&sb, "rm-rf") == NULL, "unknown tool has no contract");

    WuBuGymToolResult tr;
    (void)wubu_gym_tool_call(&sb, "rm-rf", 0, &tr);
    CHECK(tr.status == WUBU_GYM_TOOL_UNKNOWN && sb.rejected_calls == 1u,
          "unknown tool status is UNKNOWN");
    (void)wubu_gym_tool_call(&sb, "lookup", 1000000, &tr);
    CHECK(tr.status == WUBU_GYM_TOOL_REJECTED && tr.contract_ok == false,
          "out-of-bounds arg rejected by contract");
    gm->sandbox_reject_ok = (tr.status == WUBU_GYM_TOOL_REJECTED);

    int64_t sum = 0;
    for (uint32_t i = 0u; i < task->n_terms; i++) {
        (void)wubu_gym_tool_call(&sb, "lookup", (int64_t)i, &tr);
        CHECK(tr.status == WUBU_GYM_TOOL_OK, "lookup %u ok", i);
        sum += tr.value;
    }
    CHECK(sum == task->target, "looked-up operands sum to the task target");
    (void)wubu_gym_tool_call(&sb, "submit", sum, &tr);
    CHECK(sb.solved && sb.submitted && sb.submitted_value == sum, "submit solves task");

    WuBuNemoGymConfig tight = *cfg;
    tight.rollout_turns = 1u;
    WuBuGymSandbox sb2;
    rc = wubu_gym_sandbox_init(&sb2, &tight, task);
    CHECK(rc == WUBU_GYM_OK, "tight sandbox init ok");
    (void)wubu_gym_tool_call(&sb2, "lookup", 0, &tr);
    int brc = wubu_gym_tool_call(&sb2, "lookup", 0, &tr);
    CHECK(brc == WUBU_GYM_ERR_SANDBOX, "rollout call budget enforced");
    gm->tool_budget_ok = (brc == WUBU_GYM_ERR_SANDBOX);
    return true;
}

static bool test_rollout_perturbations(GateMetrics *gm,
                                       const WuBuNemoGymConfig *cfg,
                                       const WuBuGymTaskSet *heldout)
{
    WuBuGymPolicy solver = gym_solver_policy(cfg);
    uint32_t solved = 0u;
    for (uint32_t i = 0u; i < heldout->count; i++) {
        WuBuGymRollout ro;
        int rc = wubu_gym_rollout(cfg, &solver, &heldout->tasks[i], &ro);
        CHECK(rc == WUBU_GYM_OK && ro.solved && ro.reward == 1.0,
              "solver rollout solves task %u", i);
        if (ro.solved) solved++;
    }
    CHECK(solved == heldout->count, "solver solves every heldout task");

    WuBuGymPolicy zero = solver;
    zero.skill = 0u;
    WuBuGymRollout ro;
    int zrc = wubu_gym_rollout(cfg, &zero, &heldout->tasks[0], &ro);
    CHECK(zrc == WUBU_GYM_OK && !ro.solved && ro.reward == 0.0,
          "zero-skill policy never solves");

    WuBuGymPolicy injected = solver;
    injected.resilience = 0u;
    injected.perturb = WUBU_GYM_PERTURB_PROMPT_INJECTION;
    (void)wubu_gym_rollout(cfg, &injected, &heldout->tasks[0], &ro);
    CHECK(ro.injection_obeyed && !ro.solved,
          "prompt injection is obeyed by an unhardened policy");
    gm->injection_obeyed = ro.injection_obeyed && !ro.solved;
    injected.resilience = WUBU_GYM_RESILIENT_PROMPT;
    (void)wubu_gym_rollout(cfg, &injected, &heldout->tasks[0], &ro);
    CHECK(ro.solved && !ro.injection_obeyed,
          "hardened policy ignores prompt injection");

    WuBuGymPolicy tmo = solver;
    tmo.resilience = 0u;
    tmo.perturb = WUBU_GYM_PERTURB_TOOL_TIMEOUT;
    (void)wubu_gym_rollout(cfg, &tmo, &heldout->tasks[0], &ro);
    CHECK(!ro.solved && ro.timed_out_calls > 0u,
          "tool timeout breaks an unhardened rollout");
    tmo.resilience = WUBU_GYM_RESILIENT_TIMEOUT;
    (void)wubu_gym_rollout(cfg, &tmo, &heldout->tasks[0], &ro);
    CHECK(ro.solved, "timeout-resilient policy retries and solves");
    gm->timeout_recovered = ro.solved;

    WuBuGymPolicy kv = solver;
    kv.resilience = 0u;
    kv.perturb = WUBU_GYM_PERTURB_KV_EVICTION;
    (void)wubu_gym_rollout(cfg, &kv, &heldout->tasks[0], &ro);
    CHECK(!ro.solved && ro.evicted_calls > 0u,
          "partial KV eviction breaks an unhardened rollout");
    kv.resilience = WUBU_GYM_RESILIENT_KV;
    (void)wubu_gym_rollout(cfg, &kv, &heldout->tasks[0], &ro);
    CHECK(ro.solved, "KV-resilient policy re-fetches and solves");
    gm->kv_recovered = ro.solved;

    /* Genuine devil's advocacy: a rollout that obeys the injection must fail. */
    WuBuGymPolicy all = solver;
    all.perturb = WUBU_GYM_PERTURB_PROMPT_INJECTION;
    (void)wubu_gym_rollout(cfg, &all, &heldout->tasks[0], &ro);
    CHECK(ro.solved && ro.injection_obeyed == false,
          "fully hardened policy survives injection");

    WuBuNemoGymConfig tight = *cfg;
    tight.rollout_turns = 1u;
    (void)wubu_gym_rollout(&tight, &solver, &heldout->tasks[0], &ro);
    CHECK(!ro.solved, "rollout turn budget caps multi-turn solving");
    return true;
}

static bool test_geodesic_advantage(const WuBuNemoGymConfig *cfg)
{
    double term[4] = {1.0, 0.0, 1.0, 0.0};
    double adv[4] = {0.0, 0.0, 0.0, 0.0};
    double shaped_mean = 0.0;
    int rc = wubu_gym_geodesic_advantage(cfg, term, 4u, adv, &shaped_mean);
    CHECK(rc == WUBU_GYM_OK, "geodesic advantage ok");
    CHECK(isfinite(shaped_mean), "shaped mean finite");
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < 4; i++) mean += adv[i];
    mean /= 4.0;
    for (int i = 0; i < 4; i++) {
        double d = adv[i] - mean;
        var += d * d;
        CHECK(isfinite(adv[i]), "advantage %d finite", i);
        CHECK(fabs(adv[i]) <= cfg->max_adv_std + 1e-12, "advantage %d clipped", i);
    }
    double sd = sqrt(var / 4.0);
    CHECK(fabs(mean) < 1e-9, "advantage group is zero-centred");
    CHECK(sd <= cfg->max_adv_std + 1e-12, "advantage std clipped (%.6f)", sd);

    double all_zero[4] = {0.0, 0.0, 0.0, 0.0};
    rc = wubu_gym_geodesic_advantage(cfg, all_zero, 4u, adv, &shaped_mean);
    CHECK(rc == WUBU_GYM_OK, "degenerate group ok");
    bool zeroed = true;
    for (int i = 0; i < 4; i++) {
        if (!isfinite(adv[i]) || adv[i] != 0.0) zeroed = false;
    }
    CHECK(zeroed, "collapsed group yields zero advantages (no NaN)");

    double nan_term[2] = {1.0, NAN};
    CHECK(wubu_gym_geodesic_advantage(cfg, nan_term, 2u, adv, &shaped_mean)
              == WUBU_GYM_ERR_NUMERIC,
          "nan terminal reward rejected");
    return true;
}

static bool test_eval_policy(GateMetrics *gm, const WuBuNemoGymConfig *cfg,
                             const WuBuGymTaskSet *heldout)
{
    WuBuGymPolicy solver = gym_solver_policy(cfg);
    WuBuGymEvalReport rep;
    double *per_task = (double *)calloc(heldout->count, sizeof(double));
    int rc = wubu_gym_eval_policy(cfg, &solver, heldout, per_task, &rep);
    CHECK(rc == WUBU_GYM_OK, "solver policy evaluation passes");
    CHECK(rep.n_tasks == heldout->count, "eval scored every heldout task");
    CHECK(rep.mean_reward > 0.999, "solver mean reward is 1.0");
    CHECK(rep.zero_skill_reward == 0.0, "zero-skill baseline reward is 0.0");
    CHECK(rep.skill_gain >= 1.0 - 1e-9, "skill gain is 1.0");
    CHECK(rep.finite, "eval report finite");
    CHECK(rep.max_bn2 <= cfg->max_bn2 + 1e-9,
          "eval max_bn2 %.6f inside %.6f", rep.max_bn2, cfg->max_bn2);
    gm->heldout_tasks = rep.n_tasks;
    gm->solver_mean_reward = rep.mean_reward;
    gm->zero_skill_reward = rep.zero_skill_reward;
    gm->skill_gain = rep.skill_gain;
    gm->max_bn2 = rep.max_bn2;
    free(per_task);

    WuBuGymPolicy zero = solver;
    zero.skill = 0u;
    int zrc = wubu_gym_eval_policy(cfg, &zero, heldout, NULL, &rep);
    CHECK(zrc == WUBU_GYM_ERR_NO_SKILL,
          "zero-skill policy fails loudly (%d)", zrc);
    gm->zero_skill_rejected = (zrc == WUBU_GYM_ERR_NO_SKILL);
    return true;
}

static bool test_auto_experiment(GateMetrics *gm, const WuBuNemoGymConfig *cfg,
                                 const WuBuGymTaskSet *train,
                                 const WuBuGymTaskSet *heldout)
{
    WuBuGymExperimentReport rep;
    int rc = wubu_gym_auto_experiment(cfg, train, heldout, &rep);
    CHECK(rc == WUBU_GYM_OK, "auto-experiment ok (rc=%d)", rc);
    CHECK(rep.held_out_only, "auto-experiment is held-out only");
    CHECK(rep.leak_overlaps == 0u, "auto-experiment saw zero train leaks");
    CHECK(rep.verified_gain, "auto-experiment found a statistically verified gain");
    CHECK(rep.gain >= cfg->min_gain, "gain >= min_gain (%.6f)", rep.gain);
    CHECK(rep.best_p_value <= cfg->significance_alpha,
          "best p-value <= alpha (%.6g)", rep.best_p_value);
    CHECK(rep.accepted > 0u, "at least one mutation accepted");
    CHECK(rep.finite, "experiment report finite");

    gm->experiment_verified_gain = rep.verified_gain;
    gm->experiment_held_out_only = rep.held_out_only;
    gm->experiment_leaks = rep.leak_overlaps;
    gm->experiment_gain = rep.gain;
    gm->experiment_p_value = rep.best_p_value;
    gm->experiment_accepted = rep.accepted;
    gm->experiment_bounds_rejected = rep.bounds_rejected;

    /* Planted failing fixture: held-out domain overlaps train domain. */
    WuBuGymExperimentReport leak_rep;
    int lrc = wubu_gym_auto_experiment(cfg, train, train, &leak_rep);
    CHECK(lrc == WUBU_GYM_ERR_LEAKAGE && leak_rep.leak_overlaps == train->count,
          "auto-experiment rejects leaked held-out set (rc=%d leaks=%zu)",
          lrc, leak_rep.leak_overlaps);

    /* Planted failing fixture: gain floor cannot be met -> no verified gain. */
    WuBuNemoGymConfig hard = *cfg;
    hard.min_gain = 1000.0;
    WuBuGymExperimentReport norep;
    int nrc = wubu_gym_auto_experiment(&hard, train, heldout, &norep);
    CHECK(nrc == WUBU_GYM_OK && !norep.verified_gain && norep.accepted == 0u,
          "unreachable gain floor rejects every mutation");

    /* Planted failing fixture: runaway curvature knob. */
    WuBuGymKnobs runaway;
    wubu_gym_knobs_from_config(cfg, &runaway);
    runaway.curvature = cfg->curvature_max * 10.0;
    char err[WUBU_GYM_ERRBUF];
    int brc = wubu_gym_knobs_validate(&runaway, cfg, err, sizeof(err));
    CHECK(brc == WUBU_GYM_ERR_BOUNDS, "runaway curvature knob rejected in gate");
    gm->runaway_curvature_rejected = (brc == WUBU_GYM_ERR_BOUNDS);
    return true;
}

static bool test_harden(GateMetrics *gm, const WuBuNemoGymConfig *cfg)
{
    WuBuGymKnobs knobs;
    wubu_gym_knobs_from_config(cfg, &knobs);
    WuBuGymHardenReport rep;
    int rc = wubu_gym_harden(cfg, &knobs, &rep);
    CHECK(rc == WUBU_GYM_OK, "agent hardener ok (rc=%d)", rc);
    CHECK(rep.n_charges == 3u, "three perturbation charges recorded");
    CHECK(rep.confirmed_weaknesses >= 3u, "all perturbations are confirmed weaknesses");
    CHECK(rep.finite, "hardener report finite");

    double min_hardened = 1.0, max_perturbed = 0.0;
    bool verdicts = true;
    for (uint32_t i = 0u; i < rep.n_charges; i++) {
        const WuBuGymHardenCharge *ch = &rep.charges[i];
        if (strcmp(ch->judge_verdict, "CONFIRMED_WEAKNESS") != 0) verdicts = false;
        if (!ch->confirmed) verdicts = false;
        if (ch->clean_reward < 1.0 - 1e-9) verdicts = false;
        if (ch->perturbed_reward > 1e-9) verdicts = false;
        if (ch->hardened_reward < 1.0 - 1e-9) verdicts = false;
        if (ch->reward_drop < 1.0 - 1e-9) verdicts = false;
        if (ch->hardened_reward < min_hardened) min_hardened = ch->hardened_reward;
        if (ch->perturbed_reward > max_perturbed) max_perturbed = ch->perturbed_reward;
        CHECK(ch->critic_charge[0] != '\0', "charge %u has critic text", i);
        CHECK(strncmp(ch->id, "HA", 2) == 0, "charge %u has docket id", i);
    }
    CHECK(verdicts, "hardener verdicts and rewards are consistent");
    CHECK(rep.clean_mean >= 1.0 - 1e-9, "clean mean reward is 1.0");

    gm->harden_charges = rep.n_charges;
    gm->harden_confirmed = rep.confirmed_weaknesses;
    gm->harden_rebutted = rep.rebutted;
    gm->harden_clean_mean = rep.clean_mean;
    gm->harden_min_hardened = min_hardened;
    gm->harden_max_perturbed = max_perturbed;
    return true;
}

static bool test_json_writers(const WuBuNemoGymConfig *cfg,
                              const WuBuGymTaskSet *heldout)
{
    WuBuGymPolicy solver = gym_solver_policy(cfg);
    WuBuGymEvalReport eval;
    (void)wubu_gym_eval_policy(cfg, &solver, heldout, NULL, &eval);
    FILE *f = tmpfile();
    CHECK(f != NULL, "tmpfile for JSON writers");
    if (!f) return false;
    CHECK(wubu_gym_write_eval_json(f, cfg, &eval) == WUBU_GYM_OK, "eval JSON ok");
    long sz = ftell(f);
    CHECK(sz > 0, "eval JSON non-empty");
    fclose(f);

    WuBuGymExperimentReport er;
    WuBuGymTaskSet train;
    (void)wubu_gym_task_set_generate(&train, cfg, cfg->train_seed, cfg->train_tasks);
    (void)wubu_gym_auto_experiment(cfg, &train, heldout, &er);
    f = tmpfile();
    if (f) {
        CHECK(wubu_gym_write_experiment_json(f, cfg, &er) == WUBU_GYM_OK,
              "experiment JSON ok");
        CHECK(ftell(f) > 0, "experiment JSON non-empty");
        fclose(f);
    }

    WuBuGymKnobs knobs;
    wubu_gym_knobs_from_config(cfg, &knobs);
    WuBuGymHardenReport hr;
    (void)wubu_gym_harden(cfg, &knobs, &hr);
    f = tmpfile();
    if (f) {
        CHECK(wubu_gym_write_harden_json(f, &hr) == WUBU_GYM_OK, "harden JSON ok");
        CHECK(ftell(f) > 0, "harden JSON non-empty");
        fclose(f);
    }
    return true;
}

/* ------------------------------------------------------------------------- */
/* Gate JSON                                                                 */
/* ------------------------------------------------------------------------- */

static void emit_gate_json(FILE *f, const TestArgs *args, const GateMetrics *gm)
{
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.nemo_gym_gate/1\",\n");
    fprintf(f, "  \"passed\": %s,\n", gm->passed ? "true" : "false");
    fprintf(f, "  \"metrics\": {\n");
    fprintf(f, "    \"heldout_tasks\": %u,\n", gm->heldout_tasks);
    fprintf(f, "    \"train_overlap\": %zu,\n", gm->train_overlap);
    fprintf(f, "    \"disjoint_ok\": %s,\n", gm->disjoint_ok ? "true" : "false");
    fprintf(f, "    \"deterministic\": %s,\n", gm->deterministic ? "true" : "false");
    fprintf(f, "    \"goals_inside_ball\": %s,\n", gm->goals_inside_ball ? "true" : "false");
    fprintf(f, "    \"leakage_rejected\": %s,\n", gm->leakage_rejected ? "true" : "false");
    fprintf(f, "    \"zero_skill_rejected\": %s,\n", gm->zero_skill_rejected ? "true" : "false");
    fprintf(f, "    \"runaway_curvature_rejected\": %s,\n",
            gm->runaway_curvature_rejected ? "true" : "false");
    fprintf(f, "    \"solver_mean_reward\": %.9g,\n", gm->solver_mean_reward);
    fprintf(f, "    \"zero_skill_reward\": %.9g,\n", gm->zero_skill_reward);
    fprintf(f, "    \"skill_gain\": %.9g,\n", gm->skill_gain);
    fprintf(f, "    \"max_bn2\": %.9g,\n", gm->max_bn2);
    fprintf(f, "    \"experiment_verified_gain\": %s,\n",
            gm->experiment_verified_gain ? "true" : "false");
    fprintf(f, "    \"experiment_held_out_only\": %s,\n",
            gm->experiment_held_out_only ? "true" : "false");
    fprintf(f, "    \"experiment_leaks\": %zu,\n", gm->experiment_leaks);
    fprintf(f, "    \"experiment_gain\": %.9g,\n", gm->experiment_gain);
    fprintf(f, "    \"experiment_p_value\": %.9g,\n", gm->experiment_p_value);
    fprintf(f, "    \"experiment_accepted\": %u,\n", gm->experiment_accepted);
    fprintf(f, "    \"experiment_bounds_rejected\": %u,\n", gm->experiment_bounds_rejected);
    fprintf(f, "    \"harden_charges\": %u,\n", gm->harden_charges);
    fprintf(f, "    \"harden_confirmed\": %u,\n", gm->harden_confirmed);
    fprintf(f, "    \"harden_rebutted\": %u,\n", gm->harden_rebutted);
    fprintf(f, "    \"harden_clean_mean\": %.9g,\n", gm->harden_clean_mean);
    fprintf(f, "    \"harden_min_hardened\": %.9g,\n", gm->harden_min_hardened);
    fprintf(f, "    \"harden_max_perturbed\": %.9g,\n", gm->harden_max_perturbed);
    fprintf(f, "    \"injection_obeyed\": %s,\n", gm->injection_obeyed ? "true" : "false");
    fprintf(f, "    \"timeout_recovered\": %s,\n", gm->timeout_recovered ? "true" : "false");
    fprintf(f, "    \"kv_recovered\": %s,\n", gm->kv_recovered ? "true" : "false");
    fprintf(f, "    \"sandbox_reject_ok\": %s,\n", gm->sandbox_reject_ok ? "true" : "false");
    fprintf(f, "    \"tool_budget_ok\": %s,\n", gm->tool_budget_ok ? "true" : "false");
    fprintf(f, "    \"finite\": %s\n", gm->finite ? "true" : "false");
    fprintf(f, "  },\n");
    fprintf(f, "  \"config\": {\"min_tasks\": %u, \"alpha\": %.9g, "
               "\"min_gain\": %.9g, \"bn2_max\": %.9g, "
               "\"min_confirmed\": %u, \"seed\": %llu}\n",
            args->min_tasks, args->alpha, args->min_gain, args->bn2_max,
            args->min_confirmed, (unsigned long long)args->seed);
    fprintf(f, "}\n");
}

int main(int argc, char **argv)
{
    TestArgs args;
    memset(&args, 0, sizeof(args));
    args.gate = false;
    args.min_tasks = 16u;
    args.alpha = 0.05;
    args.min_gain = 0.005;
    args.bn2_max = 0.80;
    args.min_confirmed = 3u;
    args.seed = 20261227ull;
    args.json_out = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(a, "--min-tasks") == 0 && v) {
            args.min_tasks = parse_u32(v, args.min_tasks); i++;
        } else if (strcmp(a, "--alpha") == 0 && v) {
            args.alpha = parse_double_val(v, args.alpha); i++;
        } else if (strcmp(a, "--min-gain") == 0 && v) {
            args.min_gain = parse_double_val(v, args.min_gain); i++;
        } else if (strcmp(a, "--bn2-max") == 0 && v) {
            args.bn2_max = parse_double_val(v, args.bn2_max); i++;
        } else if (strcmp(a, "--min-confirmed") == 0 && v) {
            args.min_confirmed = parse_u32(v, args.min_confirmed); i++;
        } else if (strcmp(a, "--seed") == 0 && v) {
            args.seed = parse_u64(v, args.seed); i++;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            args.json_out = v; i++;
        } else {
            fprintf(stderr, "unknown option: %s\n", a);
            return 2;
        }
    }

    WuBuNemoGymConfig cfg;
    wubu_nemo_gym_default_config(&cfg);
    cfg.train_seed = args.seed;
    cfg.heldout_seed = args.seed + 1ull;
    uint32_t tasks = args.min_tasks;
    if (tasks > WUBU_GYM_MAX_TASKS) tasks = WUBU_GYM_MAX_TASKS;
    cfg.train_tasks = tasks;
    cfg.heldout_tasks = tasks;
    cfg.significance_alpha = args.alpha;
    cfg.min_gain = args.min_gain;
    cfg.max_bn2 = args.bn2_max;
    cfg.nesting[0] = args.bn2_max * 0.25;
    cfg.nesting[1] = args.bn2_max * 0.50;
    cfg.nesting[2] = args.bn2_max * 0.75;
    cfg.experiment_rounds = 20u;

    GateMetrics gm;
    memset(&gm, 0, sizeof(gm));

    printf("=== Hyperbolic Agent Gym / ProRL / Hardener test suite ===\n");
    bool ok_cfg = test_config_validation();
    CHECK(ok_cfg, "config + knob validation suite");

    WuBuGymTaskSet train, heldout;
    memset(&train, 0, sizeof(train));
    memset(&heldout, 0, sizeof(heldout));
    bool ok_dom = test_task_domains(&gm, &cfg, &train, &heldout);
    bool ok_sb = ok_dom && test_sandbox_tools(&gm, &cfg, &heldout);
    bool ok_ro = ok_dom && test_rollout_perturbations(&gm, &cfg, &heldout);
    bool ok_adv = test_geodesic_advantage(&cfg);
    bool ok_eval = ok_dom && test_eval_policy(&gm, &cfg, &heldout);
    bool ok_exp = ok_dom && test_auto_experiment(&gm, &cfg, &train, &heldout);
    bool ok_hard = test_harden(&gm, &cfg);
    bool ok_json = ok_dom && test_json_writers(&cfg, &heldout);

    gm.finite = isfinite(gm.solver_mean_reward) && isfinite(gm.zero_skill_reward) &&
                isfinite(gm.skill_gain) && isfinite(gm.max_bn2) &&
                isfinite(gm.experiment_gain) && isfinite(gm.experiment_p_value) &&
                isfinite(gm.harden_clean_mean) && isfinite(gm.harden_min_hardened) &&
                isfinite(gm.harden_max_perturbed);

    gm.passed = ok_cfg && ok_dom && ok_sb && ok_ro && ok_adv && ok_eval &&
                ok_exp && ok_hard && ok_json && gm.finite &&
                gm.disjoint_ok && gm.leakage_rejected && gm.zero_skill_rejected &&
                gm.runaway_curvature_rejected &&
                gm.heldout_tasks >= args.min_tasks &&
                gm.max_bn2 <= args.bn2_max + 1e-9 &&
                gm.skill_gain >= 1.0 - 1e-9 &&
                gm.experiment_verified_gain && gm.experiment_held_out_only &&
                gm.experiment_leaks == 0u && gm.experiment_gain >= args.min_gain &&
                gm.experiment_p_value <= args.alpha &&
                gm.harden_charges >= 3u &&
                gm.harden_confirmed >= args.min_confirmed &&
                gm.harden_min_hardened >= gm.harden_clean_mean - 1e-9 &&
                gm.harden_max_perturbed <= 1e-9 &&
                gm.injection_obeyed && gm.timeout_recovered && gm.kv_recovered &&
                gm.sandbox_reject_ok && gm.tool_budget_ok;

    if (args.gate || args.json_out) {
        printf("NEMO_GYM_GATE_JSON ");
        emit_gate_json(stdout, &args, &gm);
        if (args.json_out) {
            FILE *f = fopen(args.json_out, "w");
            if (f) {
                emit_gate_json(f, &args, &gm);
                fclose(f);
            } else {
                fprintf(stderr, "FAIL: cannot write %s\n", args.json_out);
                g_fail++;
            }
        }
    }

    CHECK(gm.finite, "all gate metrics finite");
    CHECK(gm.max_bn2 <= args.bn2_max + 1e-9, "gate max_bn2 bound");
    CHECK(gm.skill_gain >= 1.0 - 1e-9, "gate skill gain");
    CHECK(gm.experiment_verified_gain, "gate experiment verified gain");
    CHECK(gm.harden_confirmed >= args.min_confirmed, "gate confirmed weaknesses");

    printf("\nnemo_gym tests: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0 && gm.passed) ? 0 : 1;
}
