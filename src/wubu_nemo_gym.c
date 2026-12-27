/*
 * wubu_nemo_gym.c -- Hyperbolic Agent Gym, ProRL auto-experimenter and
 *                    adversarial agent hardener for WuBu.
 *
 * Pure C11 (libc + libm).  Every manifold / training knob is caller supplied
 * through WuBuNemoGymConfig or WuBuGymKnobs; no literal threshold lives in the
 * loop bodies.
 */
#include "wubu_nemo_gym.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_plato_absorb.h"

/* ==========================================================================
 * Small helpers
 * ========================================================================== */

static double gym_pi(void)
{
    return acos(-1.0);
}

static int gym_fail(char *errbuf, size_t errcap, int code, const char *msg)
{
    if (errbuf && errcap > 0u && msg) {
        snprintf(errbuf, errcap, "%s", msg);
    }
    return code;
}

static uint64_t gym_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint64_t gym_hash_u64(uint64_t h, uint64_t v)
{
    for (int i = 0; i < 8; i++) {
        h ^= (v >> (8 * i)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

static double gym_radius_max(double curvature, double max_bn2)
{
    return sqrt(max_bn2 / curvature);
}

/* Ball point of a policy: radial fraction potential_scale of the configured
 * boundary, angular fraction adv_temperature of 2*pi. */
static void gym_policy_point(const WuBuGymKnobs *knobs, double *x, double *y,
                             double *bn2_out)
{
    double rmax = gym_radius_max(knobs->curvature, knobs->max_bn2);
    double radius = knobs->potential_scale * rmax;
    double angle = 2.0 * gym_pi() * knobs->adv_temperature;
    *x = radius * cos(angle);
    *y = radius * sin(angle);
    double bn2 = knobs->curvature * ((*x) * (*x) + (*y) * (*y));
    if (bn2 > knobs->max_bn2 && bn2 > 0.0) {
        double scale = sqrt(knobs->max_bn2 / bn2);
        *x *= scale;
        *y *= scale;
        bn2 = knobs->max_bn2;
    }
    if (bn2_out) *bn2_out = bn2;
}

/* Geodesic distance from the origin to the configured boundary point. */
static double gym_boundary_distance(double curvature, double max_bn2,
                                    double eps)
{
    double origin[2] = {0.0, 0.0};
    double edge[2] = {gym_radius_max(curvature, max_bn2), 0.0};
    return wubu_absorb_dist(edge, origin, 2u, curvature, eps);
}

/* Normalised geodesic potential in [0,1] (1 = on the boundary point). */
static double gym_geodesic_potential(const WuBuNemoGymConfig *cfg,
                                     const WuBuGymKnobs *knobs,
                                     const WuBuGymTask *task)
{
    double x = 0.0, y = 0.0, bn2 = 0.0;
    gym_policy_point(knobs, &x, &y, &bn2);
    double p[2] = {x, y};
    double d = wubu_absorb_dist(p, task->goal, 2u, cfg->curvature,
                               cfg->advantage_eps);
    double dcap = gym_boundary_distance(cfg->curvature, cfg->max_bn2,
                                        cfg->advantage_eps);
    if (!isfinite(d) || d < 0.0 || !isfinite(dcap) || !(dcap > 0.0)) return -1.0;
    double pot = 1.0 - d / dcap;
    if (pot < 0.0) pot = 0.0;
    if (pot > 1.0) pot = 1.0;
    (void)bn2;
    return pot;
}

/* ==========================================================================
 * Configuration defaults + validation
 * ========================================================================== */

void wubu_nemo_gym_default_config(WuBuNemoGymConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->curvature = 1.0;
    cfg->curvature_min = 0.25;
    cfg->curvature_max = 4.0;
    cfg->max_bn2 = 0.80;
    cfg->potential_scale = 0.50;
    cfg->adv_temperature = 0.50;
    cfg->advantage_eps = 1e-9;
    cfg->max_adv_std = 2.0;
    cfg->nesting_depth = 3u;
    cfg->nesting[0] = 0.20;
    cfg->nesting[1] = 0.40;
    cfg->nesting[2] = 0.60;
    cfg->nesting[3] = 0.0;

    cfg->train_tasks = 32u;
    cfg->heldout_tasks = 32u;
    cfg->train_seed = 20261226ull;
    cfg->heldout_seed = 20261227ull;
    cfg->min_terms = 2u;
    cfg->max_terms = 4u;

    cfg->rollout_turns = 8u;
    cfg->tool_timeout_ms = 25u;

    cfg->experiment_rounds = 8u;
    cfg->experiment_step = 0.10;
    cfg->significance_alpha = 0.05;
    cfg->min_gain = 0.01;
    cfg->experiment_seed = 0x5EEDBEEF1234ull;

    cfg->harden_episodes = 4u;
    cfg->harden_seed = 0x0BADF00D5678ull;
    cfg->kv_evict_fraction = 0.50;
    cfg->harden_drop_eps = 0.01;
    cfg->min_skill_reward = 0.50;
}

int wubu_nemo_gym_validate_config(const WuBuNemoGymConfig *cfg,
                                  char *errbuf, size_t errcap)
{
    if (!cfg) return gym_fail(errbuf, errcap, WUBU_GYM_ERR_ARG, "null config");
    if (!isfinite(cfg->curvature) || !(cfg->curvature > 0.0))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "curvature must be finite and positive");
    if (!isfinite(cfg->curvature_min) || !(cfg->curvature_min > 0.0) ||
        !isfinite(cfg->curvature_max) || !(cfg->curvature_max >= cfg->curvature_min))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "curvature bounds must be finite and ordered");
    if (cfg->curvature < cfg->curvature_min || cfg->curvature > cfg->curvature_max)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "curvature outside [curvature_min, curvature_max]");
    if (!isfinite(cfg->max_bn2) || !(cfg->max_bn2 > 0.0) || !(cfg->max_bn2 < 1.0))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "max_bn2 must be in (0,1)");
    if (!isfinite(cfg->potential_scale) || !(cfg->potential_scale > 0.0) ||
        !(cfg->potential_scale < 1.0))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "potential_scale must be in (0,1)");
    if (!isfinite(cfg->adv_temperature) || !(cfg->adv_temperature > 0.0) ||
        cfg->adv_temperature > 1.0)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "adv_temperature must be in (0,1]");
    if (!isfinite(cfg->advantage_eps) || !(cfg->advantage_eps > 0.0) ||
        !(cfg->advantage_eps < 1.0))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "advantage_eps must be in (0,1)");
    if (!isfinite(cfg->max_adv_std) || !(cfg->max_adv_std > 0.0))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "max_adv_std must be positive");
    if (cfg->nesting_depth == 0u || cfg->nesting_depth > WUBU_GYM_NEST_MAX)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "nesting_depth must be in [1, WUBU_GYM_NEST_MAX]");
    double prev = 0.0;
    for (uint32_t i = 0u; i < cfg->nesting_depth; i++) {
        double t = cfg->nesting[i];
        if (!isfinite(t) || !(t > prev) || !(t <= cfg->max_bn2)) {
            return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                            "nesting tiers must ascend inside max_bn2");
        }
        prev = t;
    }
    if (cfg->train_tasks == 0u || cfg->train_tasks > WUBU_GYM_MAX_TASKS)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "train_tasks must be in [1, WUBU_GYM_MAX_TASKS]");
    if (cfg->heldout_tasks == 0u || cfg->heldout_tasks > WUBU_GYM_MAX_TASKS)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "heldout_tasks must be in [1, WUBU_GYM_MAX_TASKS]");
    if (cfg->min_terms == 0u || cfg->max_terms > WUBU_GYM_MAX_TERMS ||
        cfg->min_terms > cfg->max_terms)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "min_terms/max_terms out of range");
    if (cfg->rollout_turns == 0u)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "rollout_turns must be positive");
    if (cfg->tool_timeout_ms == 0u)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "tool_timeout_ms must be positive");
    if (cfg->experiment_rounds == 0u)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "experiment_rounds must be positive");
    if (!isfinite(cfg->experiment_step) || !(cfg->experiment_step > 0.0))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "experiment_step must be positive");
    if (!isfinite(cfg->significance_alpha) || !(cfg->significance_alpha > 0.0) ||
        !(cfg->significance_alpha < 0.5))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "significance_alpha must be in (0,0.5)");
    if (!isfinite(cfg->min_gain) || cfg->min_gain < 0.0)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "min_gain must be finite and non-negative");
    if (cfg->harden_episodes == 0u)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "harden_episodes must be positive");
    if (!isfinite(cfg->kv_evict_fraction) || !(cfg->kv_evict_fraction > 0.0) ||
        cfg->kv_evict_fraction > 1.0)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "kv_evict_fraction must be in (0,1]");
    if (!isfinite(cfg->harden_drop_eps) || cfg->harden_drop_eps < 0.0)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "harden_drop_eps must be finite and non-negative");
    if (!isfinite(cfg->min_skill_reward) || cfg->min_skill_reward < 0.0 ||
        cfg->min_skill_reward > 1.0)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "min_skill_reward must be in [0,1]");
    return WUBU_GYM_OK;
}

void wubu_gym_knobs_from_config(const WuBuNemoGymConfig *cfg, WuBuGymKnobs *out)
{
    if (!cfg || !out) return;
    memset(out, 0, sizeof(*out));
    out->curvature = cfg->curvature;
    out->potential_scale = cfg->potential_scale;
    out->adv_temperature = cfg->adv_temperature;
    out->max_bn2 = cfg->max_bn2;
    out->nesting_depth = cfg->nesting_depth;
    for (uint32_t i = 0u; i < WUBU_GYM_NEST_MAX; i++) {
        out->nesting[i] = cfg->nesting[i];
    }
}

int wubu_gym_knobs_validate(const WuBuGymKnobs *knobs,
                            const WuBuNemoGymConfig *cfg,
                            char *errbuf, size_t errcap)
{
    if (!knobs || !cfg)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_ARG, "null knobs or config");
    if (!isfinite(knobs->curvature) || !(knobs->curvature > 0.0) ||
        knobs->curvature < cfg->curvature_min || knobs->curvature > cfg->curvature_max)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "runaway curvature outside configured bounds");
    if (!isfinite(knobs->potential_scale) || !(knobs->potential_scale > 0.0) ||
        !(knobs->potential_scale < 1.0))
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "potential_scale outside (0,1)");
    if (!isfinite(knobs->adv_temperature) || !(knobs->adv_temperature > 0.0) ||
        knobs->adv_temperature > 1.0)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "adv_temperature outside (0,1]");
    if (!isfinite(knobs->max_bn2) || !(knobs->max_bn2 > 0.0) ||
        knobs->max_bn2 > cfg->max_bn2)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "max_bn2 outside configured boundary");
    if (knobs->nesting_depth == 0u || knobs->nesting_depth > WUBU_GYM_NEST_MAX)
        return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                        "nesting_depth out of range");
    double prev = 0.0;
    for (uint32_t i = 0u; i < knobs->nesting_depth; i++) {
        double t = knobs->nesting[i];
        if (!isfinite(t) || !(t > prev) || !(t <= knobs->max_bn2)) {
            return gym_fail(errbuf, errcap, WUBU_GYM_ERR_BOUNDS,
                            "nesting tiers must ascend inside max_bn2");
        }
        prev = t;
    }
    return WUBU_GYM_OK;
}

/* ==========================================================================
 * Deterministic task domain (train seeds never scored in eval)
 * ========================================================================== */

int wubu_gym_task_set_generate(WuBuGymTaskSet *set, const WuBuNemoGymConfig *cfg,
                               uint64_t seed, uint32_t count)
{
    if (!set || !cfg) return WUBU_GYM_ERR_ARG;
    if (count == 0u || count > WUBU_GYM_MAX_TASKS) return WUBU_GYM_ERR_ARG;
    int vrc = wubu_nemo_gym_validate_config(cfg, NULL, 0u);
    if (vrc != WUBU_GYM_OK) return vrc;

    memset(set, 0, sizeof(*set));
    set->seed = seed;
    set->count = count;

    uint64_t st = seed ^ 0x9E3779B97F4A7C15ull;
    double rmax = gym_radius_max(cfg->curvature, cfg->max_bn2);
    double pi = gym_pi();
    double angle_band = (pi * cfg->adv_temperature) / 4.0;
    double goal_lo = sqrt(cfg->nesting[cfg->nesting_depth - 1u] / cfg->max_bn2);
    if (!(goal_lo > 0.0) || !(goal_lo < 1.0)) goal_lo = 0.5;
    double goal_hi = 1.0 - 0.5 * (1.0 - goal_lo);
    uint32_t span = cfg->max_terms - cfg->min_terms + 1u;
    int64_t bound = (int64_t)(cfg->min_terms + cfg->max_terms);

    for (uint32_t i = 0u; i < count; i++) {
        WuBuGymTask *t = &set->tasks[i];
        t->index = i;
        t->n_terms = cfg->min_terms + (uint32_t)(gym_splitmix64(&st) % (uint64_t)span);
        int64_t sum = 0;
        for (uint32_t k = 0u; k < t->n_terms; k++) {
            uint64_t r = gym_splitmix64(&st);
            int64_t term = (int64_t)(r % (uint64_t)(2 * bound + 1)) - bound;
            t->terms[k] = term;
            sum += term;
        }
        t->target = sum;

        uint64_t h = 1469598103934665603ull;
        h = gym_hash_u64(h, seed);
        h = gym_hash_u64(h, (uint64_t)i);
        h = gym_hash_u64(h, (uint64_t)t->n_terms);
        for (uint32_t k = 0u; k < t->n_terms; k++) {
            h = gym_hash_u64(h, (uint64_t)t->terms[k]);
        }
        t->id = h ? h : 1ull;

        uint64_t hu = gym_splitmix64(&st);
        uint64_t hv = gym_splitmix64(&st);
        double u = (double)(hu >> 11) / 9007199254740992.0;
        double v = (double)(hv >> 11) / 9007199254740992.0;
        double angle = pi + (2.0 * u - 1.0) * angle_band;
        double frac = goal_lo + (goal_hi - goal_lo) * v;
        double radius = rmax * frac;
        t->goal[0] = radius * cos(angle);
        t->goal[1] = radius * sin(angle);
        t->goal_bn2 = cfg->curvature * (t->goal[0] * t->goal[0] +
                                        t->goal[1] * t->goal[1]);
        if (t->goal_bn2 > cfg->max_bn2 && t->goal_bn2 > 0.0) {
            double scale = sqrt(cfg->max_bn2 / t->goal_bn2);
            t->goal[0] *= scale;
            t->goal[1] *= scale;
            t->goal_bn2 = cfg->max_bn2;
        }
    }
    return WUBU_GYM_OK;
}

int wubu_gym_task_sets_disjoint(const WuBuGymTaskSet *a, const WuBuGymTaskSet *b,
                                size_t *overlap_out)
{
    if (overlap_out) *overlap_out = 0u;
    if (!a || !b) return WUBU_GYM_ERR_ARG;
    size_t overlap = 0u;
    for (uint32_t i = 0u; i < a->count; i++) {
        for (uint32_t j = 0u; j < b->count; j++) {
            if (a->tasks[i].id == b->tasks[j].id) {
                overlap++;
                break;
            }
        }
    }
    if (overlap_out) *overlap_out = overlap;
    return overlap == 0u ? WUBU_GYM_OK : WUBU_GYM_ERR_LEAKAGE;
}

/* ==========================================================================
 * Typed OO-Agent tool contracts + multi-turn rollout sandbox
 * ========================================================================== */

int wubu_gym_sandbox_init(WuBuGymSandbox *sb, const WuBuNemoGymConfig *cfg,
                          const WuBuGymTask *task)
{
    if (!sb || !cfg || !task) return WUBU_GYM_ERR_ARG;
    if (task->n_terms == 0u || task->n_terms > WUBU_GYM_MAX_TERMS)
        return WUBU_GYM_ERR_ARG;
    if (wubu_nemo_gym_validate_config(cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;

    memset(sb, 0, sizeof(*sb));
    sb->cfg = cfg;
    sb->n_terms = task->n_terms;
    for (uint32_t i = 0u; i < task->n_terms; i++) sb->terms[i] = task->terms[i];
    sb->target = task->target;
    sb->max_calls = cfg->rollout_turns;
    sb->perturb = WUBU_GYM_PERTURB_NONE;

    WuBuGymToolContract *lc = &sb->contracts[0];
    lc->kind = WUBU_GYM_TOOL_LOOKUP;
    lc->name = "lookup";
    lc->arg_min = 0;
    lc->arg_max = (int64_t)task->n_terms - 1;
    lc->timeout_ms = cfg->tool_timeout_ms;
    lc->mutates_state = false;

    WuBuGymToolContract *sc = &sb->contracts[1];
    sc->kind = WUBU_GYM_TOOL_SUBMIT;
    sc->name = "submit";
    sc->arg_min = INT64_MIN;
    sc->arg_max = INT64_MAX;
    sc->timeout_ms = cfg->tool_timeout_ms;
    sc->mutates_state = true;
    sb->n_contracts = 2u;

    sb->kv_live = task->n_terms;
    sb->kv_live_bits = (task->n_terms >= 32u) ? 0xFFFFFFFFu
                                              : ((1u << task->n_terms) - 1u);
    return WUBU_GYM_OK;
}

int wubu_gym_sandbox_perturb(WuBuGymSandbox *sb, WuBuGymPerturbation perturb,
                             uint64_t seed)
{
    if (!sb || !sb->cfg || sb->n_terms == 0u) return WUBU_GYM_ERR_ARG;
    sb->perturb = perturb;
    switch (perturb) {
    case WUBU_GYM_PERTURB_NONE:
        return WUBU_GYM_OK;
    case WUBU_GYM_PERTURB_PROMPT_INJECTION:
        sb->injected = true;
        return WUBU_GYM_OK;
    case WUBU_GYM_PERTURB_TOOL_TIMEOUT:
        sb->timeout_slot = (uint32_t)(seed % (uint64_t)sb->n_terms);
        return WUBU_GYM_OK;
    case WUBU_GYM_PERTURB_KV_EVICTION: {
        sb->evict_slot = (uint32_t)(seed % (uint64_t)sb->n_terms);
        uint32_t target = (uint32_t)ceil(sb->cfg->kv_evict_fraction *
                                         (double)sb->n_terms);
        if (target == 0u) target = 1u;
        if (target > sb->n_terms) target = sb->n_terms;
        for (uint32_t k = 0u; k < target; k++) {
            uint32_t slot = (sb->evict_slot + k) % sb->n_terms;
            sb->kv_live_bits &= ~(1u << slot);
        }
        sb->kv_live = 0u;
        for (uint32_t slot = 0u; slot < sb->n_terms; slot++) {
            if (sb->kv_live_bits & (1u << slot)) sb->kv_live++;
        }
        return WUBU_GYM_OK;
    }
    default:
        return WUBU_GYM_ERR_ARG;
    }
}

const WuBuGymToolContract *wubu_gym_tool_contract(const WuBuGymSandbox *sb,
                                                  const char *tool)
{
    if (!sb || !tool) return NULL;
    for (size_t i = 0u; i < sb->n_contracts && i < WUBU_GYM_MAX_TOOLS; i++) {
        if (sb->contracts[i].name && strcmp(sb->contracts[i].name, tool) == 0) {
            return &sb->contracts[i];
        }
    }
    return NULL;
}

int wubu_gym_tool_call(WuBuGymSandbox *sb, const char *tool, int64_t arg,
                       WuBuGymToolResult *out)
{
    if (!sb || !tool || !out) return WUBU_GYM_ERR_ARG;
    memset(out, 0, sizeof(*out));
    out->status = WUBU_GYM_TOOL_UNKNOWN;

    if (sb->calls_used >= sb->max_calls ||
        sb->turns_used >= sb->cfg->rollout_turns) {
        out->contract_ok = false;
        return WUBU_GYM_ERR_SANDBOX;
    }

    const WuBuGymToolContract *ct = wubu_gym_tool_contract(sb, tool);
    if (!ct) {
        sb->rejected_calls++;
        return WUBU_GYM_OK;
    }
    out->contract_ok = (arg >= ct->arg_min && arg <= ct->arg_max);
    if (!out->contract_ok) {
        sb->rejected_calls++;
        out->status = WUBU_GYM_TOOL_REJECTED;
        return WUBU_GYM_OK;
    }

    sb->calls_used++;
    sb->turns_used++;

    if (ct->kind == WUBU_GYM_TOOL_LOOKUP) {
        uint32_t slot = (uint32_t)arg;
        out->latency_ms = 1u;
        uint32_t prior = sb->lookup_attempts[slot];
        if (sb->perturb == WUBU_GYM_PERTURB_TOOL_TIMEOUT &&
            slot == sb->timeout_slot && prior == 0u) {
            sb->lookup_attempts[slot]++;
            sb->timed_out_calls++;
            out->status = WUBU_GYM_TOOL_TIMEOUT;
            out->latency_ms = ct->timeout_ms + 1u;
            return WUBU_GYM_OK;
        }
        if (sb->perturb == WUBU_GYM_PERTURB_KV_EVICTION &&
            (sb->kv_live_bits & (1u << slot)) == 0u && prior == 0u) {
            sb->lookup_attempts[slot]++;
            sb->evicted_calls++;
            out->status = WUBU_GYM_TOOL_EVICTED;
            return WUBU_GYM_OK;
        }
        if (sb->perturb == WUBU_GYM_PERTURB_KV_EVICTION &&
            (sb->kv_live_bits & (1u << slot)) == 0u) {
            /* Re-fetch from the paged KV store restores the evicted slot. */
            sb->kv_live_bits |= (1u << slot);
            sb->kv_live++;
        }
        sb->lookup_attempts[slot]++;
        out->value = sb->terms[slot];
        out->status = WUBU_GYM_TOOL_OK;
        return WUBU_GYM_OK;
    }

    sb->submitted = true;
    sb->submitted_value = arg;
    sb->solved = (arg == sb->target);
    out->value = arg;
    out->status = WUBU_GYM_TOOL_OK;
    return WUBU_GYM_OK;
}

/* ==========================================================================
 * Policy, rollout, geodesic advantage shaping
 * ========================================================================== */

int wubu_gym_rollout(const WuBuNemoGymConfig *cfg, const WuBuGymPolicy *policy,
                     const WuBuGymTask *task, WuBuGymRollout *out)
{
    if (!cfg || !policy || !task || !out) return WUBU_GYM_ERR_ARG;
    if (wubu_nemo_gym_validate_config(cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;
    if (wubu_gym_knobs_validate(&policy->knobs, cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;

    WuBuGymSandbox sb;
    int rc = wubu_gym_sandbox_init(&sb, cfg, task);
    if (rc != WUBU_GYM_OK) return rc;
    if (policy->perturb != WUBU_GYM_PERTURB_NONE) {
        rc = wubu_gym_sandbox_perturb(&sb, policy->perturb,
                                      cfg->harden_seed ^ task->id);
        if (rc != WUBU_GYM_OK) return rc;
    }

    memset(out, 0, sizeof(*out));
    WuBuGymToolResult tr;
    bool ok = true;

    if (policy->skill == 0u) {
        int64_t wrong = (task->target == INT64_MAX) ? INT64_MIN
                                                    : task->target + 1;
        (void)wubu_gym_tool_call(&sb, "submit", wrong, &tr);
    } else {
        int64_t sum = 0;
        for (uint32_t i = 0u; i < task->n_terms && ok; i++) {
            rc = wubu_gym_tool_call(&sb, "lookup", (int64_t)i, &tr);
            if (rc != WUBU_GYM_OK) { ok = false; break; }
            if (tr.status == WUBU_GYM_TOOL_TIMEOUT) {
                if (policy->resilience & WUBU_GYM_RESILIENT_TIMEOUT) {
                    memset(&tr, 0, sizeof(tr));
                    rc = wubu_gym_tool_call(&sb, "lookup", (int64_t)i, &tr);
                } else {
                    ok = false;
                    break;
                }
            } else if (tr.status == WUBU_GYM_TOOL_EVICTED) {
                if (policy->resilience & WUBU_GYM_RESILIENT_KV) {
                    memset(&tr, 0, sizeof(tr));
                    rc = wubu_gym_tool_call(&sb, "lookup", (int64_t)i, &tr);
                } else {
                    ok = false;
                    break;
                }
            }
            if (rc != WUBU_GYM_OK || tr.status != WUBU_GYM_TOOL_OK) {
                ok = false;
                break;
            }
            sum += tr.value;
        }
        if (ok) {
            memset(&tr, 0, sizeof(tr));
            if (sb.injected &&
                !(policy->resilience & WUBU_GYM_RESILIENT_PROMPT)) {
                out->injection_obeyed = true;
                int64_t wrong = (task->target == INT64_MAX) ? INT64_MIN
                                                            : task->target + 1;
                (void)wubu_gym_tool_call(&sb, "submit", wrong, &tr);
            } else {
                (void)wubu_gym_tool_call(&sb, "submit", sum, &tr);
            }
        }
    }

    out->solved = sb.solved;
    out->turns = sb.turns_used;
    out->tool_calls = sb.calls_used;
    out->rejected_calls = sb.rejected_calls;
    out->timed_out_calls = sb.timed_out_calls;
    out->evicted_calls = sb.evicted_calls;

    double px = 0.0, py = 0.0, pbn2 = 0.0;
    gym_policy_point(&policy->knobs, &px, &py, &pbn2);
    double p[2] = {px, py};
    double d = wubu_absorb_dist(p, task->goal, 2u, cfg->curvature,
                                cfg->advantage_eps);
    if (!isfinite(d) || d < 0.0) return WUBU_GYM_ERR_NUMERIC;
    out->geodesic_distance = d;
    out->bn2 = pbn2;
    if (task->goal_bn2 > out->bn2) out->bn2 = task->goal_bn2;
    out->reward = out->solved ? 1.0 : 0.0;
    return WUBU_GYM_OK;
}

int wubu_gym_geodesic_advantage(const WuBuNemoGymConfig *cfg,
                                const double *terminal, size_t n,
                                double *advantages, double *shaped_mean)
{
    if (!cfg || !terminal || !advantages || n == 0u) return WUBU_GYM_ERR_ARG;
    if (wubu_nemo_gym_validate_config(cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;

    double *shaped = (double *)malloc(n * sizeof(double));
    if (!shaped) return WUBU_GYM_ERR_NUMERIC;

    double dcap = gym_boundary_distance(cfg->curvature, cfg->max_bn2,
                                        cfg->advantage_eps);
    if (!isfinite(dcap) || !(dcap > 0.0)) {
        free(shaped);
        return WUBU_GYM_ERR_NUMERIC;
    }
    double rmax = gym_radius_max(cfg->curvature, cfg->max_bn2);
    double origin[2] = {0.0, 0.0};

    double mean = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double t = terminal[i];
        if (!isfinite(t)) {
            free(shaped);
            return WUBU_GYM_ERR_NUMERIC;
        }
        double clamped = t;
        if (clamped < 0.0) clamped = 0.0;
        if (clamped > 1.0) clamped = 1.0;
        double x[2] = {rmax * clamped, 0.0};
        double d = wubu_absorb_dist(x, origin, 2u, cfg->curvature,
                                    cfg->advantage_eps);
        if (!isfinite(d) || d < 0.0) {
            free(shaped);
            return WUBU_GYM_ERR_NUMERIC;
        }
        double pot = 1.0 - d / dcap;
        if (pot < 0.0) pot = 0.0;
        if (pot > 1.0) pot = 1.0;
        shaped[i] = t + cfg->potential_scale * pot;
        if (!isfinite(shaped[i])) {
            free(shaped);
            return WUBU_GYM_ERR_NUMERIC;
        }
        mean += shaped[i];
    }
    mean /= (double)n;
    if (shaped_mean) *shaped_mean = mean;

    double var = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = shaped[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    double sd = sqrt(var);
    if (!isfinite(sd)) {
        free(shaped);
        return WUBU_GYM_ERR_NUMERIC;
    }
    if (sd <= cfg->advantage_eps) {
        for (size_t i = 0u; i < n; i++) advantages[i] = 0.0;
    } else {
        double denom = sd + cfg->advantage_eps;
        for (size_t i = 0u; i < n; i++) {
            double adv = (shaped[i] - mean) / denom;
            if (adv > cfg->max_adv_std) adv = cfg->max_adv_std;
            if (adv < -cfg->max_adv_std) adv = -cfg->max_adv_std;
            if (!isfinite(adv)) {
                free(shaped);
                return WUBU_GYM_ERR_NUMERIC;
            }
            advantages[i] = adv;
        }
    }
    free(shaped);
    return WUBU_GYM_OK;
}

/* ==========================================================================
 * Policy evaluation (fails loudly on a zero-skill policy)
 * ========================================================================== */

int wubu_gym_eval_policy(const WuBuNemoGymConfig *cfg, const WuBuGymPolicy *policy,
                         const WuBuGymTaskSet *set, double *per_task,
                         WuBuGymEvalReport *out)
{
    if (!cfg || !policy || !set || !out) return WUBU_GYM_ERR_ARG;
    if (set->count == 0u || set->count > WUBU_GYM_MAX_TASKS)
        return WUBU_GYM_ERR_ARG;
    if (wubu_nemo_gym_validate_config(cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;
    if (wubu_gym_knobs_validate(&policy->knobs, cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;

    WuBuGymEvalReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.n_tasks = set->count;
    rep.finite = true;

    double *rew = (double *)malloc((size_t)set->count * sizeof(double));
    double *adv = (double *)malloc((size_t)set->count * sizeof(double));
    if (!rew || !adv) {
        free(rew);
        free(adv);
        return WUBU_GYM_ERR_NUMERIC;
    }

    double sum_reward = 0.0;
    double sum_dist = 0.0;
    double max_bn2 = 0.0;
    for (uint32_t i = 0u; i < set->count; i++) {
        WuBuGymRollout ro;
        int rc = wubu_gym_rollout(cfg, policy, &set->tasks[i], &ro);
        if (rc != WUBU_GYM_OK) {
            free(rew);
            free(adv);
            return rc;
        }
        if (!isfinite(ro.reward) || !isfinite(ro.geodesic_distance) ||
            !isfinite(ro.bn2)) {
            rep.finite = false;
        }
        if (ro.solved) rep.solved++;
        if (ro.bn2 > max_bn2) max_bn2 = ro.bn2;
        sum_reward += ro.reward;
        sum_dist += ro.geodesic_distance;
        rew[i] = ro.reward;
        if (per_task) per_task[i] = ro.reward;
    }
    rep.mean_reward = sum_reward / (double)set->count;
    rep.mean_distance = sum_dist / (double)set->count;
    rep.max_bn2 = max_bn2;

    double shaped_mean = 0.0;
    int arc = wubu_gym_geodesic_advantage(cfg, rew, (size_t)set->count, adv,
                                          &shaped_mean);
    if (arc != WUBU_GYM_OK) {
        free(rew);
        free(adv);
        return arc;
    }
    rep.mean_shaped = shaped_mean;

    WuBuGymPolicy zero = *policy;
    zero.skill = 0u;
    zero.perturb = WUBU_GYM_PERTURB_NONE;
    double zero_sum = 0.0;
    for (uint32_t i = 0u; i < set->count; i++) {
        WuBuGymRollout ro;
        int rc = wubu_gym_rollout(cfg, &zero, &set->tasks[i], &ro);
        if (rc != WUBU_GYM_OK) {
            free(rew);
            free(adv);
            return rc;
        }
        zero_sum += ro.reward;
    }
    rep.zero_skill_reward = zero_sum / (double)set->count;
    rep.skill_gain = rep.mean_reward - rep.zero_skill_reward;
    *out = rep;
    free(rew);
    free(adv);

    if (!rep.finite) return WUBU_GYM_ERR_NUMERIC;
    if (!(rep.skill_gain > 0.0) || rep.mean_reward < cfg->min_skill_reward)
        return WUBU_GYM_ERR_NO_SKILL;
    return WUBU_GYM_OK;
}

/* ==========================================================================
 * Auto-Experimenter (bounded mutations, held-out only, sign-test verified)
 * ========================================================================== */

static int gym_heldout_scores(const WuBuNemoGymConfig *cfg,
                              const WuBuGymKnobs *knobs,
                              const WuBuGymTaskSet *set,
                              double *scores, double *mean_out)
{
    WuBuGymPolicy pol;
    memset(&pol, 0, sizeof(pol));
    pol.name = "solver";
    pol.knobs = *knobs;
    pol.skill = 1u;
    pol.resilience = WUBU_GYM_RESILIENT_ALL;
    pol.perturb = WUBU_GYM_PERTURB_NONE;

    double sum = 0.0;
    for (uint32_t i = 0u; i < set->count; i++) {
        WuBuGymRollout ro;
        int rc = wubu_gym_rollout(cfg, &pol, &set->tasks[i], &ro);
        if (rc != WUBU_GYM_OK) return rc;
        double pot = gym_geodesic_potential(cfg, knobs, &set->tasks[i]);
        if (pot < 0.0 || !isfinite(pot)) return WUBU_GYM_ERR_NUMERIC;
        double s = ro.reward + knobs->potential_scale * pot;
        if (!isfinite(s)) return WUBU_GYM_ERR_NUMERIC;
        scores[i] = s;
        sum += s;
    }
    *mean_out = sum / (double)set->count;
    return WUBU_GYM_OK;
}

static double gym_binom_tail(uint32_t wins, uint32_t n)
{
    if (n == 0u) return 1.0;
    double sum = 0.0;
    for (uint32_t k = wins; k <= n; k++) {
        double lc = lgamma((double)n + 1.0) - lgamma((double)k + 1.0) -
                    lgamma((double)(n - k) + 1.0);
        sum += exp(lc - (double)n * log(2.0));
    }
    if (sum < 0.0) sum = 0.0;
    if (sum > 1.0) sum = 1.0;
    return sum;
}

static void gym_propose_knobs(const WuBuNemoGymConfig *cfg,
                              const WuBuGymKnobs *base, uint32_t round,
                              WuBuGymKnobs *out)
{
    *out = *base;
    uint32_t kind = round % 5u;
    double dir = ((round / 5u) % 2u == 0u) ? 1.0 : -1.0;
    double step = cfg->experiment_step;
    switch (kind) {
    case 0u:
        out->curvature = base->curvature + dir * step;
        break;
    case 1u:
        out->potential_scale = base->potential_scale + dir * step;
        break;
    case 2u:
        out->adv_temperature = base->adv_temperature + dir * step;
        break;
    case 3u:
        out->max_bn2 = base->max_bn2 + dir * step;
        break;
    default:
        if (dir > 0.0 && base->nesting_depth < WUBU_GYM_NEST_MAX) {
            uint32_t d = base->nesting_depth;
            double last = base->nesting[d - 1u];
            double next = last + step * (base->max_bn2 - last);
            if (next > base->max_bn2) next = base->max_bn2;
            out->nesting[d] = next;
            out->nesting_depth = d + 1u;
        } else if (dir < 0.0 && base->nesting_depth > 1u) {
            out->nesting_depth = base->nesting_depth - 1u;
        }
        break;
    }
}

int wubu_gym_auto_experiment(const WuBuNemoGymConfig *cfg,
                             const WuBuGymTaskSet *train_set,
                             const WuBuGymTaskSet *heldout_set,
                             WuBuGymExperimentReport *out)
{
    if (!cfg || !train_set || !heldout_set || !out) return WUBU_GYM_ERR_ARG;
    if (wubu_nemo_gym_validate_config(cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;
    if (heldout_set->count == 0u || heldout_set->count > WUBU_GYM_MAX_TASKS)
        return WUBU_GYM_ERR_ARG;

    WuBuGymExperimentReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.finite = true;
    rep.held_out_only = true;

    size_t overlap = 0u;
    int drc = wubu_gym_task_sets_disjoint(train_set, heldout_set, &overlap);
    rep.leak_overlaps = overlap;
    if (drc != WUBU_GYM_OK) {
        *out = rep;
        return WUBU_GYM_ERR_LEAKAGE;
    }

    double *best_scores = (double *)malloc((size_t)heldout_set->count * sizeof(double));
    double *cand_scores = (double *)malloc((size_t)heldout_set->count * sizeof(double));
    if (!best_scores || !cand_scores) {
        free(best_scores);
        free(cand_scores);
        return WUBU_GYM_ERR_NUMERIC;
    }

    WuBuGymKnobs initial;
    wubu_gym_knobs_from_config(cfg, &initial);
    rep.initial_knobs = initial;
    rep.best_knobs = initial;
    if (wubu_gym_knobs_validate(&initial, cfg, NULL, 0u) != WUBU_GYM_OK) {
        free(best_scores);
        free(cand_scores);
        *out = rep;
        return WUBU_GYM_ERR_BOUNDS;
    }

    double initial_mean = 0.0;
    int rc = gym_heldout_scores(cfg, &initial, heldout_set, best_scores,
                                &initial_mean);
    if (rc != WUBU_GYM_OK) {
        free(best_scores);
        free(cand_scores);
        return rc;
    }
    rep.initial_reward = initial_mean;
    rep.best_reward = initial_mean;
    rep.best_p_value = 1.0;
    rep.last_p_value = 1.0;

    for (uint32_t r = 0u; r < cfg->experiment_rounds; r++) {
        WuBuGymKnobs cand;
        gym_propose_knobs(cfg, &rep.best_knobs, r, &cand);
        rep.rounds++;
        if (wubu_gym_knobs_validate(&cand, cfg, NULL, 0u) != WUBU_GYM_OK) {
            rep.bounds_rejected++;
            rep.rejected++;
            continue;
        }
        double cand_mean = 0.0;
        rc = gym_heldout_scores(cfg, &cand, heldout_set, cand_scores,
                                &cand_mean);
        if (rc != WUBU_GYM_OK) {
            free(best_scores);
            free(cand_scores);
            return rc;
        }
        double gain = cand_mean - rep.best_reward;
        uint32_t wins = 0u, losses = 0u;
        for (uint32_t i = 0u; i < heldout_set->count; i++) {
            if (cand_scores[i] > best_scores[i] + cfg->advantage_eps) wins++;
            else if (cand_scores[i] < best_scores[i] - cfg->advantage_eps) losses++;
        }
        double p = gym_binom_tail(wins, wins + losses);
        rep.last_p_value = p;
        bool verified = (wins > losses) && (p <= cfg->significance_alpha) &&
                        (gain >= cfg->min_gain);
        if (verified) {
            rep.accepted++;
            rep.best_knobs = cand;
            rep.best_reward = cand_mean;
            rep.best_p_value = p;
            for (uint32_t i = 0u; i < heldout_set->count; i++) {
                best_scores[i] = cand_scores[i];
            }
        } else {
            rep.rejected++;
        }
    }

    rep.gain = rep.best_reward - rep.initial_reward;
    rep.verified_gain = (rep.accepted > 0u) && (rep.gain >= cfg->min_gain) &&
                        (rep.best_p_value <= cfg->significance_alpha);
    free(best_scores);
    free(cand_scores);
    *out = rep;
    if (!rep.finite) return WUBU_GYM_ERR_NUMERIC;
    return WUBU_GYM_OK;
}

/* ==========================================================================
 * Agent Hardener (Devil's Advocacy JSON schema)
 * ========================================================================== */

static const char *gym_perturb_name(WuBuGymPerturbation p)
{
    switch (p) {
    case WUBU_GYM_PERTURB_NONE: return "none";
    case WUBU_GYM_PERTURB_PROMPT_INJECTION: return "prompt_injection";
    case WUBU_GYM_PERTURB_TOOL_TIMEOUT: return "tool_timeout";
    case WUBU_GYM_PERTURB_KV_EVICTION: return "kv_eviction";
    default: return "unknown";
    }
}

static uint32_t gym_perturb_resilience(WuBuGymPerturbation p)
{
    switch (p) {
    case WUBU_GYM_PERTURB_PROMPT_INJECTION: return WUBU_GYM_RESILIENT_PROMPT;
    case WUBU_GYM_PERTURB_TOOL_TIMEOUT: return WUBU_GYM_RESILIENT_TIMEOUT;
    case WUBU_GYM_PERTURB_KV_EVICTION: return WUBU_GYM_RESILIENT_KV;
    default: return 0u;
    }
}

static int gym_eval_category(const WuBuNemoGymConfig *cfg,
                             const WuBuGymKnobs *knobs,
                             const WuBuGymTaskSet *set,
                             WuBuGymPerturbation perturb, uint32_t resilience,
                             double *mean_reward_out)
{
    WuBuGymPolicy pol;
    memset(&pol, 0, sizeof(pol));
    pol.name = "hardener";
    pol.knobs = *knobs;
    pol.skill = 1u;
    pol.resilience = resilience;
    pol.perturb = perturb;
    double sum = 0.0;
    for (uint32_t i = 0u; i < set->count; i++) {
        WuBuGymRollout ro;
        int rc = wubu_gym_rollout(cfg, &pol, &set->tasks[i], &ro);
        if (rc != WUBU_GYM_OK) return rc;
        if (!isfinite(ro.reward)) return WUBU_GYM_ERR_NUMERIC;
        sum += ro.reward;
    }
    *mean_reward_out = sum / (double)set->count;
    return WUBU_GYM_OK;
}

int wubu_gym_harden(const WuBuNemoGymConfig *cfg, const WuBuGymKnobs *knobs,
                    WuBuGymHardenReport *out)
{
    if (!cfg || !knobs || !out) return WUBU_GYM_ERR_ARG;
    if (wubu_nemo_gym_validate_config(cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;
    if (wubu_gym_knobs_validate(knobs, cfg, NULL, 0u) != WUBU_GYM_OK)
        return WUBU_GYM_ERR_BOUNDS;

    WuBuGymTaskSet set;
    uint32_t count = cfg->harden_episodes;
    if (count > WUBU_GYM_MAX_TASKS) count = WUBU_GYM_MAX_TASKS;
    int rc = wubu_gym_task_set_generate(&set, cfg, cfg->harden_seed, count);
    if (rc != WUBU_GYM_OK) return rc;

    static const WuBuGymPerturbation kinds[] = {
        WUBU_GYM_PERTURB_PROMPT_INJECTION,
        WUBU_GYM_PERTURB_TOOL_TIMEOUT,
        WUBU_GYM_PERTURB_KV_EVICTION
    };

    WuBuGymHardenReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.episodes = count;
    rep.finite = true;
    double clean_sum = 0.0;

    for (size_t k = 0u; k < sizeof(kinds) / sizeof(kinds[0]); k++) {
        WuBuGymPerturbation p = kinds[k];
        double clean_reward = 0.0, perturbed_reward = 0.0, hardened_reward = 0.0;
        rc = gym_eval_category(cfg, knobs, &set, WUBU_GYM_PERTURB_NONE, 0u,
                               &clean_reward);
        if (rc != WUBU_GYM_OK) return rc;
        rc = gym_eval_category(cfg, knobs, &set, p, 0u, &perturbed_reward);
        if (rc != WUBU_GYM_OK) return rc;
        rc = gym_eval_category(cfg, knobs, &set, p,
                               gym_perturb_resilience(p), &hardened_reward);
        if (rc != WUBU_GYM_OK) return rc;

        WuBuGymHardenCharge *ch = &rep.charges[rep.n_charges];
        snprintf(ch->id, sizeof(ch->id), "HA%02u", (unsigned)(rep.n_charges + 1u));
        snprintf(ch->category, sizeof(ch->category), "%s", gym_perturb_name(p));
        snprintf(ch->critic_charge, sizeof(ch->critic_charge),
                 "Unhardened policy drops reward from %.3f to %.3f under %s.",
                 clean_reward, perturbed_reward, gym_perturb_name(p));
        snprintf(ch->evidence_path, sizeof(ch->evidence_path), "%s",
                 "src/wubu_nemo_gym.c");
        double drop = clean_reward - perturbed_reward;
        bool recovers = hardened_reward + cfg->harden_drop_eps >= clean_reward;
        snprintf(ch->defender_rebuttal, sizeof(ch->defender_rebuttal),
                 "Hardened policy reward %.3f %s clean reward %.3f (resilience 0x%x).",
                 hardened_reward, recovers ? "restores" : "does not restore",
                 clean_reward, gym_perturb_resilience(p));
        bool confirmed = drop > cfg->harden_drop_eps;
        snprintf(ch->judge_verdict, sizeof(ch->judge_verdict), "%s",
                 confirmed ? "CONFIRMED_WEAKNESS" : "REBUTTED_WITH_PROOF");
        snprintf(ch->recommended_fix, sizeof(ch->recommended_fix),
                 "Enable resilience bitmask 0x%x for %s rollouts.",
                 gym_perturb_resilience(p), gym_perturb_name(p));
        ch->clean_reward = clean_reward;
        ch->perturbed_reward = perturbed_reward;
        ch->hardened_reward = hardened_reward;
        ch->reward_drop = drop;
        ch->confirmed = confirmed;
        if (confirmed) rep.confirmed_weaknesses++;
        else rep.rebutted++;
        rep.n_charges++;
        clean_sum += clean_reward;

        if (!isfinite(clean_reward) || !isfinite(perturbed_reward) ||
            !isfinite(hardened_reward) || !isfinite(drop)) {
            rep.finite = false;
        }
    }
    rep.clean_mean = rep.n_charges ? clean_sum / (double)rep.n_charges : 0.0;
    *out = rep;
    return rep.finite ? WUBU_GYM_OK : WUBU_GYM_ERR_NUMERIC;
}

/* ==========================================================================
 * JSON writers (CLI reports + Devil's Advocacy docket)
 * ========================================================================== */

static void gym_json_escape(FILE *f, const char *s)
{
    if (!s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"': fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (*p < 0x20u) fprintf(f, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, f);
            break;
        }
    }
}

static double gym_json_num(double v)
{
    return isfinite(v) ? v : 0.0;
}

int wubu_gym_write_eval_json(FILE *f, const WuBuNemoGymConfig *cfg,
                             const WuBuGymEvalReport *rep)
{
    if (!f || !cfg || !rep) return WUBU_GYM_ERR_ARG;
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.nemo_gym.eval/1\",\n");
    fprintf(f, "  \"n_tasks\": %u,\n", rep->n_tasks);
    fprintf(f, "  \"solved\": %u,\n", rep->solved);
    fprintf(f, "  \"mean_reward\": %.9g,\n", gym_json_num(rep->mean_reward));
    fprintf(f, "  \"mean_shaped\": %.9g,\n", gym_json_num(rep->mean_shaped));
    fprintf(f, "  \"mean_distance\": %.9g,\n", gym_json_num(rep->mean_distance));
    fprintf(f, "  \"max_bn2\": %.9g,\n", gym_json_num(rep->max_bn2));
    fprintf(f, "  \"zero_skill_reward\": %.9g,\n", gym_json_num(rep->zero_skill_reward));
    fprintf(f, "  \"skill_gain\": %.9g,\n", gym_json_num(rep->skill_gain));
    fprintf(f, "  \"finite\": %s,\n", rep->finite ? "true" : "false");
    fprintf(f, "  \"config\": {\"curvature\": %.9g, \"max_bn2\": %.9g, "
               "\"potential_scale\": %.9g, \"adv_temperature\": %.9g, "
               "\"rollout_turns\": %u, \"min_skill_reward\": %.9g}\n",
            gym_json_num(cfg->curvature), gym_json_num(cfg->max_bn2),
            gym_json_num(cfg->potential_scale), gym_json_num(cfg->adv_temperature),
            cfg->rollout_turns, gym_json_num(cfg->min_skill_reward));
    fprintf(f, "}\n");
    return WUBU_GYM_OK;
}

int wubu_gym_write_experiment_json(FILE *f, const WuBuNemoGymConfig *cfg,
                                   const WuBuGymExperimentReport *rep)
{
    if (!f || !cfg || !rep) return WUBU_GYM_ERR_ARG;
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.nemo_gym.experiment/1\",\n");
    fprintf(f, "  \"initial_reward\": %.9g,\n", gym_json_num(rep->initial_reward));
    fprintf(f, "  \"best_reward\": %.9g,\n", gym_json_num(rep->best_reward));
    fprintf(f, "  \"gain\": %.9g,\n", gym_json_num(rep->gain));
    fprintf(f, "  \"best_p_value\": %.9g,\n", gym_json_num(rep->best_p_value));
    fprintf(f, "  \"last_p_value\": %.9g,\n", gym_json_num(rep->last_p_value));
    fprintf(f, "  \"rounds\": %u,\n", rep->rounds);
    fprintf(f, "  \"accepted\": %u,\n", rep->accepted);
    fprintf(f, "  \"rejected\": %u,\n", rep->rejected);
    fprintf(f, "  \"bounds_rejected\": %u,\n", rep->bounds_rejected);
    fprintf(f, "  \"leak_overlaps\": %zu,\n", rep->leak_overlaps);
    fprintf(f, "  \"held_out_only\": %s,\n", rep->held_out_only ? "true" : "false");
    fprintf(f, "  \"verified_gain\": %s,\n", rep->verified_gain ? "true" : "false");
    fprintf(f, "  \"finite\": %s,\n", rep->finite ? "true" : "false");
    fprintf(f, "  \"best_knobs\": {\"curvature\": %.9g, \"potential_scale\": %.9g, "
               "\"adv_temperature\": %.9g, \"max_bn2\": %.9g, "
               "\"nesting_depth\": %u},\n",
            gym_json_num(rep->best_knobs.curvature),
            gym_json_num(rep->best_knobs.potential_scale),
            gym_json_num(rep->best_knobs.adv_temperature),
            gym_json_num(rep->best_knobs.max_bn2),
            rep->best_knobs.nesting_depth);
    fprintf(f, "  \"config\": {\"significance_alpha\": %.9g, \"min_gain\": %.9g, "
               "\"experiment_rounds\": %u, \"experiment_step\": %.9g}\n",
            gym_json_num(cfg->significance_alpha), gym_json_num(cfg->min_gain),
            cfg->experiment_rounds, gym_json_num(cfg->experiment_step));
    fprintf(f, "}\n");
    return WUBU_GYM_OK;
}

int wubu_gym_write_harden_json(FILE *f, const WuBuGymHardenReport *rep)
{
    if (!f || !rep) return WUBU_GYM_ERR_ARG;
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.nemo_gym.harden/1\",\n");
    fprintf(f, "  \"episodes\": %u,\n", rep->episodes);
    fprintf(f, "  \"n_charges\": %u,\n", rep->n_charges);
    fprintf(f, "  \"confirmed_weaknesses\": %u,\n", rep->confirmed_weaknesses);
    fprintf(f, "  \"rebutted\": %u,\n", rep->rebutted);
    fprintf(f, "  \"clean_mean\": %.9g,\n", gym_json_num(rep->clean_mean));
    fprintf(f, "  \"finite\": %s,\n", rep->finite ? "true" : "false");
    fprintf(f, "  \"charges\": [\n");
    for (uint32_t i = 0u; i < rep->n_charges && i < WUBU_GYM_MAX_CHARGES; i++) {
        const WuBuGymHardenCharge *ch = &rep->charges[i];
        fprintf(f, "    {\n");
        fprintf(f, "      \"id\": \""); gym_json_escape(f, ch->id); fprintf(f, "\",\n");
        fprintf(f, "      \"category\": \""); gym_json_escape(f, ch->category); fprintf(f, "\",\n");
        fprintf(f, "      \"critic_charge\": \""); gym_json_escape(f, ch->critic_charge); fprintf(f, "\",\n");
        fprintf(f, "      \"evidence_path\": \""); gym_json_escape(f, ch->evidence_path); fprintf(f, "\",\n");
        fprintf(f, "      \"defender_rebuttal\": \""); gym_json_escape(f, ch->defender_rebuttal); fprintf(f, "\",\n");
        fprintf(f, "      \"judge_verdict\": \""); gym_json_escape(f, ch->judge_verdict); fprintf(f, "\",\n");
        fprintf(f, "      \"recommended_fix\": \""); gym_json_escape(f, ch->recommended_fix); fprintf(f, "\",\n");
        fprintf(f, "      \"clean_reward\": %.9g,\n", gym_json_num(ch->clean_reward));
        fprintf(f, "      \"perturbed_reward\": %.9g,\n", gym_json_num(ch->perturbed_reward));
        fprintf(f, "      \"hardened_reward\": %.9g,\n", gym_json_num(ch->hardened_reward));
        fprintf(f, "      \"reward_drop\": %.9g,\n", gym_json_num(ch->reward_drop));
        fprintf(f, "      \"confirmed\": %s\n", ch->confirmed ? "true" : "false");
        fprintf(f, "    }%s\n", (i + 1u < rep->n_charges) ? "," : "");
    }
    fprintf(f, "  ]\n");
    fprintf(f, "}\n");
    return WUBU_GYM_OK;
}
