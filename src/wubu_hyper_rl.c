/*
 * wubu_hyper_rl.c -- Hyperbolic (Poincare-ball) RLVR reward shaping for GRPO.
 */
#include "wubu_hyper_rl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wubu_plato_absorb.h"
#include "wubu_riemann_opt.h"
#include "wubu_rl_curriculum.h"
#include "wubu_rlvr.h"

/* ==========================================================================
 * Deterministic synthetic verifiable task set (exact integer arithmetic)
 * ========================================================================== */

static const char *const HYPER_RL_TASKS[] = {
    "3+4=", "8-5=", "2*3=", "9-6=", "1+5=", "7-2=", "4+3=", "6-4=",
    "2+5=", "8-7=", "5-1=", "9-8=", "3+5=", "6-2=", "7-5=", "4+4=",
    "2+6=", "9-3=", "1+7=", "8-1=", "3*2=", "5+4=", "7-1=", "6-3=",
    "2*4=", "8-4=", "4-1=", "9-5=", "1+8=", "5-2=", "3+6=", "7-6="
};

static size_t hyper_task_table_count(void)
{
    return sizeof(HYPER_RL_TASKS) / sizeof(HYPER_RL_TASKS[0]);
}

/* Evaluate the prompt prefix before '=' with the exact symbolic evaluator. */
static int hyper_task_expected(const char *prompt, int64_t *out_answer)
{
    if (!prompt || !out_answer) return -1;
    size_t len = strlen(prompt);
    size_t cut = len;
    for (size_t i = 0; i < len; i++) {
        if (prompt[i] == '=') { cut = i; break; }
    }
    if (cut == len) return -1;
    while (cut > 0u && (prompt[cut - 1u] == ' ' || prompt[cut - 1u] == '\t')) cut--;
    if (cut == 0u) return -1;
    WuBuSymResult sr;
    if (wubu_sym_eval(prompt, cut, &sr) != 0 || !sr.valid) return -1;
    *out_answer = sr.value;
    return 0;
}

size_t wubu_hyper_rl_task_count(void)
{
    return hyper_task_table_count();
}

const char *wubu_hyper_rl_task_prompt(size_t idx, int64_t *out_answer)
{
    if (idx >= hyper_task_table_count()) return NULL;
    int64_t ans = 0;
    if (hyper_task_expected(HYPER_RL_TASKS[idx], &ans) != 0) return NULL;
    if (out_answer) *out_answer = ans;
    return HYPER_RL_TASKS[idx];
}

int wubu_hyper_rl_verify_task(const char *prompt, int64_t answer)
{
    int64_t expected = 0;
    if (hyper_task_expected(prompt, &expected) != 0) return -1;
    return (expected == answer) ? 0 : -1;
}

int wubu_hyper_rl_verify_reward(const char *prompt, int64_t answer,
                                double reward, double tol)
{
    if (!isfinite(reward) || !isfinite(tol) || tol < 0.0) return -1;
    int64_t expected = 0;
    if (hyper_task_expected(prompt, &expected) != 0) return -1;
    double reproduced = (answer == expected) ? 1.0 : 0.0;
    return (fabs(reward - reproduced) <= tol) ? 0 : -1;
}

/* ==========================================================================
 * Config defaults + validation
 * ========================================================================== */

void wubu_hyper_rl_shape_default_cfg(WuBuHyperRlShapeCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->curvature = 1.0;
    cfg->potential_scale = 0.5;
    cfg->worst_case_weight = 3.0;
    cfg->max_adv_std = 2.0;
    cfg->advantage_eps = 1e-8;
    cfg->max_bn2 = 0.80;
    cfg->max_norm_ratio = 0.88;
    cfg->eps = 1e-12;
    cfg->latent_dim = 8u;
}

static int hyper_shape_valid(const WuBuHyperRlShapeCfg *cfg)
{
    if (!cfg) return 0;
    if (!isfinite(cfg->curvature) || !(cfg->curvature > 0.0)) return 0;
    if (!isfinite(cfg->potential_scale) || cfg->potential_scale < 0.0) return 0;
    if (!isfinite(cfg->worst_case_weight) || cfg->worst_case_weight < 0.0) return 0;
    if (!isfinite(cfg->max_adv_std) || !(cfg->max_adv_std > 0.0)) return 0;
    if (!isfinite(cfg->advantage_eps) || cfg->advantage_eps < 0.0) return 0;
    if (!isfinite(cfg->max_bn2) || !(cfg->max_bn2 > 0.0) || !(cfg->max_bn2 < 1.0)) return 0;
    if (!isfinite(cfg->max_norm_ratio) || !(cfg->max_norm_ratio > 0.0) ||
        !(cfg->max_norm_ratio < 1.0)) return 0;
    if (!isfinite(cfg->eps) || !(cfg->eps > 0.0) || !(cfg->eps < 1.0)) return 0;
    if (cfg->latent_dim == 0u) return 0;
    return 1;
}

static double hyper_vec_bn2(const double *x, uint32_t dim, double c)
{
    double s = 0.0;
    for (uint32_t i = 0u; i < dim; i++) s += x[i] * x[i];
    return c * s;
}

/* ==========================================================================
 * Hyperbolic latent state + geodesic potential dense reward
 * ========================================================================== */

int wubu_hyper_rl_latent_state(const WuBuHyperRlShapeCfg *cfg,
                               const double *tangent, uint32_t dim,
                               double *state_out, double *bn2_out)
{
    if (!cfg || !tangent || !state_out || dim == 0u) return -1;
    if (!hyper_shape_valid(cfg)) return -1;
    if (dim != cfg->latent_dim) return -1;
    for (uint32_t i = 0u; i < dim; i++) {
        if (!isfinite(tangent[i])) return -1;
    }
    if (wubu_absorb_exp0(tangent, dim, cfg->curvature, cfg->max_norm_ratio,
                         cfg->eps, state_out) != 0) {
        return -1;
    }
    /* Interior-boundary projection from the Riemannian optimizer module. */
    double margin = 1.0 - sqrt(cfg->max_bn2);
    if (!(margin > 0.0)) margin = 0.0;
    wubu_riem_project(cfg->curvature, state_out, dim, margin);
    double bn2 = hyper_vec_bn2(state_out, dim, cfg->curvature);
    if (!isfinite(bn2)) return -1;
    if (bn2 > cfg->max_bn2) {
        double norm = sqrt(bn2 / cfg->curvature);
        if (!(norm > 0.0) || !isfinite(norm)) return -1;
        double bounded = sqrt(cfg->max_bn2 / cfg->curvature);
        double scale = bounded / norm;
        for (uint32_t i = 0u; i < dim; i++) state_out[i] *= scale;
        bn2 = hyper_vec_bn2(state_out, dim, cfg->curvature);
        if (!isfinite(bn2) || bn2 > cfg->max_bn2 + 1e-9) return -1;
    }
    if (bn2_out) *bn2_out = bn2;
    return 0;
}

int wubu_hyper_rl_geodesic_potentials(const WuBuHyperRlShapeCfg *cfg,
                                      const double *states, size_t group,
                                      const double *correct_state,
                                      double *potentials_out,
                                      WuBuHyperRlGroupStats *stats)
{
    WuBuHyperRlGroupStats local;
    memset(&local, 0, sizeof(local));
    local.finite = true;
    local.bn2_ok = true;

    if (!cfg || !states || !correct_state || !potentials_out || group == 0u ||
        !hyper_shape_valid(cfg)) {
        local.finite = false;
        if (stats) *stats = local;
        return -1;
    }
    uint32_t dim = cfg->latent_dim;
    for (uint32_t i = 0u; i < dim; i++) {
        if (!isfinite(correct_state[i])) {
            local.finite = false;
            if (stats) *stats = local;
            return -1;
        }
    }
    double correct_bn2 = hyper_vec_bn2(correct_state, dim, cfg->curvature);
    if (!isfinite(correct_bn2)) {
        local.finite = false;
        if (stats) *stats = local;
        return -1;
    }
    local.max_bn2 = correct_bn2;
    if (correct_bn2 > cfg->max_bn2) {
        local.bn2_ok = false;
        if (stats) *stats = local;
        return -1;
    }
    for (size_t g = 0u; g < group; g++) {
        const double *x = states + g * (size_t)dim;
        for (uint32_t i = 0u; i < dim; i++) {
            if (!isfinite(x[i])) {
                local.finite = false;
                if (stats) *stats = local;
                return -1;
            }
        }
        double bn2 = hyper_vec_bn2(x, dim, cfg->curvature);
        if (!isfinite(bn2)) {
            local.finite = false;
            if (stats) *stats = local;
            return -1;
        }
        if (bn2 > local.max_bn2) local.max_bn2 = bn2;
        if (bn2 > cfg->max_bn2) {
            local.bn2_ok = false;
            if (stats) *stats = local;
            return -1;
        }
        double d = wubu_absorb_dist(x, correct_state, dim, cfg->curvature,
                                    cfg->eps);
        if (!isfinite(d) || d < 0.0) {
            local.finite = false;
            if (stats) *stats = local;
            return -1;
        }
        potentials_out[g] = -d;
    }
    if (stats) *stats = local;
    return 0;
}

int wubu_hyper_rl_group_objective(const WuBuHyperRlShapeCfg *cfg,
                                  const double *terminal_rewards,
                                  const double *potentials,
                                  size_t group,
                                  double *shaped_out,
                                  double *adv_out,
                                  WuBuHyperRlGroupStats *stats)
{
    WuBuHyperRlGroupStats local;
    memset(&local, 0, sizeof(local));
    local.finite = true;
    local.bn2_ok = true;

    if (!cfg || !terminal_rewards || !adv_out || group == 0u ||
        !hyper_shape_valid(cfg)) {
        local.finite = false;
        if (stats) *stats = local;
        return -1;
    }

    double *shaped = shaped_out;
    double *owned = NULL;
    if (!shaped) {
        owned = (double *)malloc(group * sizeof(double));
        if (!owned) {
            local.finite = false;
            if (stats) *stats = local;
            return -1;
        }
        shaped = owned;
    }

    for (size_t g = 0u; g < group; g++) {
        double t = terminal_rewards[g];
        if (!isfinite(t)) {
            local.finite = false;
            free(owned);
            if (stats) *stats = local;
            return -1;
        }
        double p = 0.0;
        if (potentials) {
            if (!isfinite(potentials[g])) {
                local.finite = false;
                free(owned);
                if (stats) *stats = local;
                return -1;
            }
            p = cfg->potential_scale * potentials[g];
            if (!isfinite(p)) {
                local.finite = false;
                free(owned);
                if (stats) *stats = local;
                return -1;
            }
        }
        shaped[g] = t + p;
        if (!isfinite(shaped[g])) {
            local.finite = false;
            free(owned);
            if (stats) *stats = local;
            return -1;
        }
    }

    local.raw_min = shaped[0];
    local.raw_max = shaped[0];
    for (size_t g = 1u; g < group; g++) {
        if (shaped[g] < local.raw_min) local.raw_min = shaped[g];
        if (shaped[g] > local.raw_max) local.raw_max = shaped[g];
    }
    double spread = local.raw_max - local.raw_min;
    local.collapsed = (spread <= cfg->eps);

    if (wubu_rlvr_group_advantages(shaped, group, cfg->advantage_eps,
                                   adv_out) != 0) {
        local.finite = false;
        free(owned);
        if (stats) *stats = local;
        return -1;
    }
    for (size_t g = 0u; g < group; g++) {
        if (!isfinite(adv_out[g])) {
            local.finite = false;
            free(owned);
            if (stats) *stats = local;
            return -1;
        }
    }

    /* Weakest-link objective: boost the lowest-reward member and re-normalise
     * advantages inside the group. */
    if (!local.collapsed && cfg->worst_case_weight != 1.0) {
        size_t weakest = 0u;
        for (size_t g = 1u; g < group; g++) {
            if (shaped[g] < shaped[weakest]) weakest = g;
        }
        adv_out[weakest] *= cfg->worst_case_weight;
        double mean = 0.0;
        for (size_t g = 0u; g < group; g++) mean += adv_out[g];
        mean /= (double)group;
        double var = 0.0;
        for (size_t g = 0u; g < group; g++) {
            double d = adv_out[g] - mean;
            var += d * d;
        }
        var /= (double)group;
        double sd = sqrt(var);
        if (isfinite(sd) && sd > cfg->eps) {
            for (size_t g = 0u; g < group; g++) {
                adv_out[g] = (adv_out[g] - mean) / sd;
            }
        }
    }

    /* Cap the normalised advantage standard deviation at the configured bound. */
    double mean = 0.0;
    for (size_t g = 0u; g < group; g++) mean += adv_out[g];
    mean /= (double)group;
    double var = 0.0;
    for (size_t g = 0u; g < group; g++) {
        double d = adv_out[g] - mean;
        var += d * d;
    }
    var /= (double)group;
    double sd = sqrt(var);
    if (!isfinite(sd)) {
        local.finite = false;
        free(owned);
        if (stats) *stats = local;
        return -1;
    }
    if (sd > cfg->max_adv_std && sd > cfg->eps) {
        double scale = cfg->max_adv_std / sd;
        for (size_t g = 0u; g < group; g++) adv_out[g] *= scale;
        sd = cfg->max_adv_std;
    }
    local.adv_mean = mean;
    local.adv_std = sd;

    free(owned);
    if (stats) *stats = local;
    return 0;
}

int wubu_hyper_rl_group_is_valid(const WuBuHyperRlGroupStats *stats,
                                 bool nontrivial)
{
    if (!stats) return -1;
    if (!stats->finite) return -1;
    if (!stats->bn2_ok) return -1;
    if (nontrivial && stats->collapsed) return -1;
    if (!isfinite(stats->adv_mean) || !isfinite(stats->adv_std)) return -1;
    return 0;
}

/* ==========================================================================
 * On-policy distillation term (CoDistill-GRPO)
 * ========================================================================== */

int wubu_hyper_rl_distill_reward(const double *teacher_probs, size_t teacher_len,
                                 uint32_t vocab, size_t task, uint32_t action,
                                 double eps, double *out_reward)
{
    if (!teacher_probs || !out_reward || vocab == 0u) return -1;
    if (!isfinite(eps) || !(eps > 0.0) || !(eps < 1.0)) return -1;
    if (teacher_len < (size_t)vocab) return -1;
    size_t n_tasks = teacher_len / (size_t)vocab;
    if (task >= n_tasks) return -1;
    if (action >= vocab) return -1;
    double q = teacher_probs[task * (size_t)vocab + (size_t)action];
    if (!isfinite(q) || q < 0.0) return -1;
    double r = log(q + eps);
    if (!isfinite(r)) return -1;
    *out_reward = r;
    return 0;
}

/* ==========================================================================
 * Deterministic RNG helpers
 * ========================================================================== */

static uint64_t hyper_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double hyper_uniform01(uint64_t *state)
{
    uint64_t x = hyper_splitmix64(state) >> 11;
    return (double)x * (1.0 / 9007199254740992.0);
}

static double hyper_gaussian01(uint64_t *state)
{
    /* Box-Muller, deterministic. */
    double u1 = hyper_uniform01(state);
    double u2 = hyper_uniform01(state);
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

/* ==========================================================================
 * Offline deterministic gate harness
 * ========================================================================== */

void wubu_hyper_rl_train_default_cfg(WuBuHyperRlTrainCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    wubu_hyper_rl_shape_default_cfg(&cfg->shape);
    cfg->group_size = 8u;
    cfg->steps = 200u;
    cfg->n_tasks = 32u;
    cfg->seeds = 5u;
    cfg->exploration_sigma = 0.6;
    cfg->learning_rate = 0.1;
    cfg->policy_beta = 2.0;
    cfg->proto_scale = 0.8;
    cfg->distill_weight = 0.0;
    cfg->timing_reps = 5u;
    cfg->teacher_probs = NULL;
    cfg->teacher_len = 0u;
    cfg->seed = 0x4859504552524Cull;
}

typedef struct {
    double   max_bn2;
    double   max_adv_std;
    uint32_t collapse_events;
    uint32_t nonverifiable_rewards;
    uint32_t steps_completed;
    int      finite;
} HyperRunDiag;

static void hyper_probs_from_state(const WuBuHyperRlShapeCfg *cfg,
                                   const double *state, const double *protos,
                                   uint32_t dim, uint32_t vocab, double beta,
                                   double *probs_out)
{
    double logits[WUBU_HYPER_RL_VOCAB];
    if (vocab > WUBU_HYPER_RL_VOCAB) vocab = WUBU_HYPER_RL_VOCAB;
    for (uint32_t d = 0u; d < vocab; d++) {
        double dist = wubu_absorb_dist(state, protos + (size_t)d * dim, dim,
                                       cfg->curvature, cfg->eps);
        logits[d] = -beta * dist;
    }
    double mx = logits[0];
    for (uint32_t d = 1u; d < vocab; d++) if (logits[d] > mx) mx = logits[d];
    double sum = 0.0;
    for (uint32_t d = 0u; d < vocab; d++) {
        probs_out[d] = exp(logits[d] - mx);
        sum += probs_out[d];
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (uint32_t d = 0u; d < vocab; d++) probs_out[d] = 1.0 / (double)vocab;
        return;
    }
    for (uint32_t d = 0u; d < vocab; d++) probs_out[d] /= sum;
}

static uint32_t hyper_sample_action(const double *probs, uint32_t vocab,
                                    uint64_t *rng)
{
    double u = hyper_uniform01(rng);
    double acc = 0.0;
    uint32_t a = vocab - 1u;
    for (uint32_t d = 0u; d < vocab; d++) {
        acc += probs[d];
        if (u < acc) { a = d; break; }
    }
    return a;
}

static int hyper_build_protos(const WuBuHyperRlTrainCfg *cfg, double *protos)
{
    uint32_t dim = cfg->shape.latent_dim;
    uint32_t vocab = WUBU_HYPER_RL_VOCAB;
    double *tangent = (double *)malloc((size_t)dim * sizeof(double));
    if (!tangent) return -1;
    uint64_t rng = cfg->seed ^ 0x9E3779B97F4A7C15ull;
    for (uint32_t d = 0u; d < vocab; d++) {
        double norm = 0.0;
        for (uint32_t k = 0u; k < dim; k++) {
            double v = hyper_gaussian01(&rng);
            tangent[k] = v;
            norm += v * v;
        }
        norm = sqrt(norm);
        if (!(norm > cfg->shape.eps)) return -1;
        for (uint32_t k = 0u; k < dim; k++) {
            tangent[k] = tangent[k] / norm * cfg->proto_scale;
        }
        if (wubu_hyper_rl_latent_state(&cfg->shape, tangent, dim,
                                       protos + (size_t)d * dim, NULL) != 0) {
            free(tangent);
            return -1;
        }
    }
    free(tangent);
    return 0;
}

static int hyper_eval_policy(const WuBuHyperRlTrainCfg *cfg,
                             const double *m, const double *protos,
                             const int64_t *answers, uint32_t n_tasks,
                             double *out_pass)
{
    uint32_t dim = cfg->shape.latent_dim;
    uint32_t vocab = WUBU_HYPER_RL_VOCAB;
    double *state = (double *)malloc((size_t)dim * sizeof(double));
    double *probs = (double *)malloc((size_t)vocab * sizeof(double));
    if (!state || !probs) {
        free(state);
        free(probs);
        return -1;
    }
    for (uint32_t t = 0u; t < n_tasks; t++) {
        if (wubu_hyper_rl_latent_state(&cfg->shape, m + (size_t)t * dim, dim,
                                       state, NULL) != 0) {
            free(state);
            free(probs);
            return -1;
        }
        hyper_probs_from_state(&cfg->shape, state, protos, dim, vocab,
                               cfg->policy_beta, probs);
        out_pass[t] = probs[answers[t]];
    }
    free(state);
    free(probs);
    return 0;
}

static int hyper_train_run(const WuBuHyperRlTrainCfg *cfg,
                           const double *protos, const int64_t *answers,
                           uint32_t n_tasks, const double *m_init,
                           double potential_scale, double worst_case_weight,
                           uint64_t seed, double *out_pass,
                           HyperRunDiag *diag)
{
    memset(diag, 0, sizeof(*diag));
    diag->finite = 1;

    uint32_t dim = cfg->shape.latent_dim;
    uint32_t vocab = WUBU_HYPER_RL_VOCAB;
    size_t G = cfg->group_size;
    if (G < 2u || n_tasks == 0u || cfg->steps == 0u) return -1;

    double *m = (double *)malloc((size_t)n_tasks * dim * sizeof(double));
    double *noise = (double *)malloc(G * dim * sizeof(double));
    double *states = (double *)malloc(G * dim * sizeof(double));
    double *rewards = (double *)malloc(G * sizeof(double));
    double *potentials = (double *)malloc(G * sizeof(double));
    double *shaped = (double *)malloc(G * sizeof(double));
    double *adv = (double *)malloc(G * sizeof(double));
    double *probs = (double *)malloc((size_t)vocab * sizeof(double));
    double *tangent = (double *)malloc((size_t)dim * sizeof(double));
    double *state_one = (double *)malloc((size_t)dim * sizeof(double));
    if (!m || !noise || !states || !rewards || !potentials || !shaped ||
        !adv || !probs || !tangent || !state_one) {
        free(m); free(noise); free(states); free(rewards); free(potentials);
        free(shaped); free(adv); free(probs); free(tangent); free(state_one);
        diag->finite = 0;
        return -1;
    }
    memcpy(m, m_init, (size_t)n_tasks * dim * sizeof(double));

    WuBuHyperRlShapeCfg scfg = cfg->shape;
    scfg.potential_scale = potential_scale;
    scfg.worst_case_weight = worst_case_weight;

    uint64_t rng = seed;
    double sigma = cfg->exploration_sigma;
    double lr = cfg->learning_rate;
    if (!(sigma > 0.0) || !isfinite(sigma) || !isfinite(lr)) {
        diag->finite = 0;
        goto cleanup_fail;
    }

    for (uint32_t step = 0u; step < cfg->steps; step++) {
        uint32_t t = step % n_tasks;
        int64_t ans = answers[t];
        const char *prompt = wubu_hyper_rl_task_prompt((size_t)t, NULL);
        if (!prompt) { diag->finite = 0; goto cleanup_fail; }
        const double *correct_state = protos + (size_t)ans * dim;

        for (size_t i = 0u; i < G; i++) {
            for (uint32_t k = 0u; k < dim; k++) {
                double z = hyper_gaussian01(&rng);
                noise[i * (size_t)dim + k] = z;
                tangent[k] = m[(size_t)t * dim + k] + sigma * z;
            }
            double bn2 = 0.0;
            if (wubu_hyper_rl_latent_state(&scfg, tangent, dim,
                                           states + i * (size_t)dim,
                                           &bn2) != 0) {
                diag->finite = 0;
                goto cleanup_fail;
            }
            if (bn2 > diag->max_bn2) diag->max_bn2 = bn2;
            hyper_probs_from_state(&scfg, states + i * (size_t)dim, protos,
                                   dim, vocab, cfg->policy_beta, probs);
            uint32_t action = hyper_sample_action(probs, vocab, &rng);
            double terminal = (action == (uint32_t)ans) ? 1.0 : 0.0;
            if (wubu_hyper_rl_verify_reward(prompt, (int64_t)action, terminal,
                                            1e-12) != 0) {
                diag->nonverifiable_rewards++;
                diag->finite = 0;
                goto cleanup_fail;
            }
            double reward = terminal;
            if (cfg->teacher_probs && cfg->teacher_len > 0u &&
                cfg->distill_weight != 0.0) {
                double distill = 0.0;
                if (wubu_hyper_rl_distill_reward(cfg->teacher_probs,
                                                 cfg->teacher_len, vocab,
                                                 (size_t)t, action,
                                                 scfg.eps, &distill) != 0) {
                    diag->finite = 0;
                    goto cleanup_fail;
                }
                reward += cfg->distill_weight * distill;
                if (!isfinite(reward)) {
                    diag->finite = 0;
                    goto cleanup_fail;
                }
            }
            rewards[i] = reward;
        }

        int use_potentials = (potential_scale > 0.0);
        WuBuHyperRlGroupStats gstats;
        memset(&gstats, 0, sizeof(gstats));
        if (use_potentials) {
            if (wubu_hyper_rl_geodesic_potentials(&scfg, states, G,
                                                  correct_state, potentials,
                                                  &gstats) != 0) {
                diag->finite = 0;
                if (gstats.max_bn2 > diag->max_bn2)
                    diag->max_bn2 = gstats.max_bn2;
                goto cleanup_fail;
            }
            if (gstats.max_bn2 > diag->max_bn2) diag->max_bn2 = gstats.max_bn2;
        }
        WuBuHyperRlGroupStats ostats;
        memset(&ostats, 0, sizeof(ostats));
        if (wubu_hyper_rl_group_objective(&scfg, rewards,
                                          use_potentials ? potentials : NULL,
                                          G, shaped, adv, &ostats) != 0) {
            diag->finite = 0;
            goto cleanup_fail;
        }
        if (ostats.adv_std > diag->max_adv_std)
            diag->max_adv_std = ostats.adv_std;
        if (ostats.collapsed) diag->collapse_events++;

        for (uint32_t k = 0u; k < dim; k++) {
            double g = 0.0;
            for (size_t i = 0u; i < G; i++) {
                g += adv[i] * noise[i * (size_t)dim + k];
            }
            g /= (sigma * (double)G);
            if (!isfinite(g)) {
                diag->finite = 0;
                goto cleanup_fail;
            }
            m[(size_t)t * dim + k] += lr * g;
            if (!isfinite(m[(size_t)t * dim + k])) {
                diag->finite = 0;
                goto cleanup_fail;
            }
        }
        diag->steps_completed++;
    }

    if (hyper_eval_policy(cfg, m, protos, answers, n_tasks, out_pass) != 0) {
        diag->finite = 0;
        goto cleanup_fail;
    }
    /* Validate the evaluated states stay inside the boundary. */
    for (uint32_t t = 0u; t < n_tasks; t++) {
        if (wubu_hyper_rl_latent_state(&scfg, m + (size_t)t * dim, dim,
                                       state_one, NULL) != 0) {
            diag->finite = 0;
            goto cleanup_fail;
        }
    }

    free(m); free(noise); free(states); free(rewards); free(potentials);
    free(shaped); free(adv); free(probs); free(tangent); free(state_one);
    return 0;

cleanup_fail:
    free(m); free(noise); free(states); free(rewards); free(potentials);
    free(shaped); free(adv); free(probs); free(tangent); free(state_one);
    return -1;
}

static double hyper_now_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int wubu_hyper_rl_gate_run(const WuBuHyperRlTrainCfg *cfg,
                           WuBuHyperRlGateStats *out)
{
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (!hyper_shape_valid(&cfg->shape)) return -1;
    if (cfg->group_size < 2u || cfg->steps == 0u || cfg->n_tasks == 0u ||
        cfg->seeds == 0u) {
        return -1;
    }
    if (!isfinite(cfg->exploration_sigma) || !(cfg->exploration_sigma > 0.0) ||
        !isfinite(cfg->learning_rate) || !isfinite(cfg->policy_beta) ||
        !isfinite(cfg->proto_scale) || !(cfg->proto_scale > 0.0)) {
        return -1;
    }

    uint32_t n_total = (uint32_t)wubu_hyper_rl_task_count();
    if (n_total > WUBU_HYPER_RL_TASK_MAX) n_total = WUBU_HYPER_RL_TASK_MAX;
    uint32_t n_tasks = cfg->n_tasks;
    if (n_tasks > n_total) n_tasks = n_total;
    if (n_tasks == 0u) return -1;

    uint32_t dim = cfg->shape.latent_dim;
    uint32_t vocab = WUBU_HYPER_RL_VOCAB;

    int64_t answers[WUBU_HYPER_RL_TASK_MAX];
    for (uint32_t t = 0u; t < n_tasks; t++) {
        int64_t ans = 0;
        const char *prompt = wubu_hyper_rl_task_prompt((size_t)t, &ans);
        if (!prompt || wubu_hyper_rl_verify_task(prompt, ans) != 0) return -1;
        answers[t] = ans;
    }

    double *protos = (double *)malloc((size_t)vocab * dim * sizeof(double));
    double *m_init = (double *)malloc((size_t)n_tasks * dim * sizeof(double));
    double *pass_init = (double *)malloc((size_t)n_tasks * sizeof(double));
    double *pass_flat = (double *)malloc((size_t)n_tasks * sizeof(double));
    double *pass_mean = (double *)malloc((size_t)n_tasks * sizeof(double));
    double *pass_worst = (double *)malloc((size_t)n_tasks * sizeof(double));
    double *pass_timing = (double *)malloc((size_t)n_tasks * sizeof(double));
    size_t *rank = (size_t *)malloc((size_t)n_tasks * sizeof(size_t));
    if (!protos || !m_init || !pass_init || !pass_flat || !pass_mean ||
        !pass_worst || !pass_timing || !rank) {
        free(protos); free(m_init); free(pass_init); free(pass_flat);
        free(pass_mean); free(pass_worst); free(pass_timing); free(rank);
        return -1;
    }
    if (hyper_build_protos(cfg, protos) != 0) {
        free(protos); free(m_init); free(pass_init); free(pass_flat);
        free(pass_mean); free(pass_worst); free(pass_timing); free(rank);
        return -1;
    }

    double sum_held_gain = 0.0;
    double sum_worst_mode_gain = 0.0;
    double sum_flat_gain = 0.0;
    double sum_shaped_gain = 0.0;
    double sum_wq_before = 0.0;
    double sum_wq_mean_after = 0.0;
    double sum_wq_worst_after = 0.0;
    double sum_pass_init = 0.0;
    double sum_pass_flat = 0.0;
    double sum_pass_mean = 0.0;
    double sum_pass_worst = 0.0;
    double sum_overhead = 0.0;
    double max_bn2 = 0.0;
    double max_adv_std = 0.0;
    uint32_t collapse_events = 0u;
    uint32_t nonverifiable = 0u;
    uint32_t tasks_scored = 0u;
    uint32_t steps_completed = 0u;
    int all_finite = 1;

    uint32_t q = n_tasks / 4u;
    if (q == 0u) q = 1u;

    for (uint32_t r = 0u; r < cfg->seeds; r++) {
        uint64_t seed_r = cfg->seed + (uint64_t)r * 0x9E3779B97F4A7C15ull;
        uint64_t init_rng = seed_r ^ 0xD1B54A32D192ED03ull;
        for (uint32_t t = 0u; t < n_tasks; t++) {
            for (uint32_t k = 0u; k < dim; k++) {
                m_init[(size_t)t * dim + k] =
                    0.05 * hyper_gaussian01(&init_rng);
            }
        }
        if (hyper_eval_policy(cfg, m_init, protos, answers, n_tasks,
                              pass_init) != 0) {
            all_finite = 0;
            break;
        }
        for (uint32_t t = 0u; t < n_tasks; t++) rank[t] = (size_t)t;

        HyperRunDiag flat_diag, mean_diag, worst_diag;
        if (hyper_train_run(cfg, protos, answers, n_tasks, m_init, 0.0, 1.0,
                            seed_r, pass_flat, &flat_diag) != 0) {
            all_finite = 0;
            break;
        }
        if (hyper_train_run(cfg, protos, answers, n_tasks, m_init,
                            cfg->shape.potential_scale, 1.0, seed_r,
                            pass_mean, &mean_diag) != 0) {
            all_finite = 0;
            break;
        }
        if (hyper_train_run(cfg, protos, answers, n_tasks, m_init,
                            cfg->shape.potential_scale,
                            cfg->shape.worst_case_weight, seed_r, pass_worst,
                            &worst_diag) != 0) {
            all_finite = 0;
            break;
        }

        /* Same-run wall-clock overhead: best-of-N flat vs shaped training. */
        double flat_time = 0.0, worst_time = 0.0;
        uint32_t reps = cfg->timing_reps > 0u ? cfg->timing_reps : 1u;
        for (uint32_t rep = 0u; rep < reps; rep++) {
            HyperRunDiag td;
            double ta = hyper_now_seconds();
            if (hyper_train_run(cfg, protos, answers, n_tasks, m_init, 0.0,
                                1.0, seed_r, pass_timing, &td) != 0) {
                all_finite = 0;
                break;
            }
            double tb = hyper_now_seconds();
            if (hyper_train_run(cfg, protos, answers, n_tasks, m_init,
                                cfg->shape.potential_scale,
                                cfg->shape.worst_case_weight, seed_r,
                                pass_timing, &td) != 0) {
                all_finite = 0;
                break;
            }
            double tc = hyper_now_seconds();
            double dt_flat = tb - ta;
            double dt_worst = tc - tb;
            if (dt_flat > 0.0 && (flat_time == 0.0 || dt_flat < flat_time))
                flat_time = dt_flat;
            if (dt_worst > 0.0 && (worst_time == 0.0 || dt_worst < worst_time))
                worst_time = dt_worst;
        }
        if (!all_finite) break;
        if (flat_time > 0.0 && worst_time > 0.0) {
            double overhead = (worst_time - flat_time) / flat_time * 100.0;
            if (isfinite(overhead)) sum_overhead += overhead;
        }

        if (flat_diag.max_bn2 > max_bn2) max_bn2 = flat_diag.max_bn2;
        if (mean_diag.max_bn2 > max_bn2) max_bn2 = mean_diag.max_bn2;
        if (worst_diag.max_bn2 > max_bn2) max_bn2 = worst_diag.max_bn2;
        if (flat_diag.max_adv_std > max_adv_std)
            max_adv_std = flat_diag.max_adv_std;
        if (mean_diag.max_adv_std > max_adv_std)
            max_adv_std = mean_diag.max_adv_std;
        if (worst_diag.max_adv_std > max_adv_std)
            max_adv_std = worst_diag.max_adv_std;
        collapse_events += worst_diag.collapse_events;
        nonverifiable += flat_diag.nonverifiable_rewards +
                         mean_diag.nonverifiable_rewards +
                         worst_diag.nonverifiable_rewards;
        if (worst_diag.steps_completed > steps_completed)
            steps_completed = worst_diag.steps_completed;
        tasks_scored += n_tasks;

        /* Hardest quartile: lowest initial pass@1 tasks. */
        for (size_t a = 0u; a < n_tasks; a++) {
            for (size_t b = a + 1u; b < n_tasks; b++) {
                if (pass_init[rank[b]] < pass_init[rank[a]]) {
                    size_t tmp = rank[a];
                    rank[a] = rank[b];
                    rank[b] = tmp;
                }
            }
        }
        double wq_before = 0.0, wq_mean = 0.0, wq_worst = 0.0;
        for (uint32_t i = 0u; i < q; i++) {
            size_t t = rank[i];
            wq_before += pass_init[t];
            wq_mean += pass_mean[t];
            wq_worst += pass_worst[t];
        }
        wq_before /= (double)q;
        wq_mean /= (double)q;
        wq_worst /= (double)q;

        double init_sum = 0.0, flat_sum = 0.0, mean_sum = 0.0, worst_sum = 0.0;
        for (uint32_t t = 0u; t < n_tasks; t++) {
            init_sum += pass_init[t];
            flat_sum += pass_flat[t];
            mean_sum += pass_mean[t];
            worst_sum += pass_worst[t];
        }
        init_sum /= (double)n_tasks;
        flat_sum /= (double)n_tasks;
        mean_sum /= (double)n_tasks;
        worst_sum /= (double)n_tasks;

        sum_held_gain += (worst_sum - flat_sum) * 100.0;
        sum_worst_mode_gain += (wq_worst - wq_mean) * 100.0;
        sum_flat_gain += (flat_sum - init_sum) * 100.0;
        sum_shaped_gain += (worst_sum - init_sum) * 100.0;
        sum_wq_before += wq_before * 100.0;
        sum_wq_mean_after += wq_mean * 100.0;
        sum_wq_worst_after += wq_worst * 100.0;
        sum_pass_init += init_sum;
        sum_pass_flat += flat_sum;
        sum_pass_mean += mean_sum;
        sum_pass_worst += worst_sum;
    }

    double inv_seeds = 1.0 / (double)cfg->seeds;
    out->pass_before = sum_pass_init * inv_seeds;
    out->pass_after_flat = sum_pass_flat * inv_seeds;
    out->pass_after_mean = sum_pass_mean * inv_seeds;
    out->pass_after_worst = sum_pass_worst * inv_seeds;
    out->held_out_pass_gain_pp = sum_held_gain * inv_seeds;
    out->worst_mode_gain_pp = sum_worst_mode_gain * inv_seeds;
    out->flat_gain_pp = sum_flat_gain * inv_seeds;
    out->shaped_gain_pp = sum_shaped_gain * inv_seeds;
    out->worst_quartile_before = sum_wq_before * inv_seeds;
    out->worst_quartile_mean_after = sum_wq_mean_after * inv_seeds;
    out->worst_quartile_worst_after = sum_wq_worst_after * inv_seeds;
    out->max_bn2 = max_bn2;
    out->max_adv_std = max_adv_std;
    out->shaping_overhead_pct = sum_overhead * inv_seeds;
    out->collapse_events = collapse_events;
    out->nonverifiable_rewards = nonverifiable;
    out->tasks_scored = tasks_scored;
    out->steps_completed = steps_completed;
    out->finite = all_finite &&
                  isfinite(out->held_out_pass_gain_pp) &&
                  isfinite(out->worst_mode_gain_pp) &&
                  isfinite(out->flat_gain_pp) &&
                  isfinite(out->shaped_gain_pp) &&
                  isfinite(out->max_bn2) && isfinite(out->max_adv_std) &&
                  isfinite(out->shaping_overhead_pct);

    free(protos); free(m_init); free(pass_init); free(pass_flat);
    free(pass_mean); free(pass_worst); free(pass_timing); free(rank);
    return out->finite ? 0 : -1;
}

/* ==========================================================================
 * Held-out real-model RLVR training + evaluation
 * ========================================================================== */

#define HYPER_MODEL_MAX_SPLIT  512u
#define HYPER_MODEL_TABLE_MAX   64u
#define HYPER_MODEL_DIGITS      10u

typedef struct {
    char    prompt[WUBU_RL_CURRICULUM_PROMPT_MAX];
    int64_t expected;
} HyperModelTask;

void wubu_hyper_rl_model_default_cfg(WuBuHyperRlModelCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    wubu_hyper_rl_shape_default_cfg(&cfg->shape);
    cfg->steps = 8u;
    cfg->group_size = 4u;
    cfg->train_tasks = 0u;
    cfg->heldout_tasks = 0u;
    cfg->lr = 0.0005;
    cfg->grad_clip = 1.0;
    cfg->tangent_scale = 0.05;
    cfg->seed = 0x48595045524D4Full;
    cfg->curriculum = 0u;
    cfg->curriculum_value_max = 9u;
    cfg->train_seed = 0u;
    cfg->heldout_seed = 0u;
    cfg->kl_beta = 0.05;
    cfg->temperature = 1.0;
    cfg->adam_beta1 = 0.9;
    cfg->adam_beta2 = 0.999;
    cfg->adam_eps = 1e-8;
}

static int hyper_model_digit_probs(const float *logits, double *probs,
                                   double *raw_logits)
{
    if (!logits || !probs) return -1;
    double mx = -1e300;
    double vals[HYPER_MODEL_DIGITS];
    for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) {
        double v = (double)logits[(unsigned char)('0' + d)];
        if (!isfinite(v)) return -1;
        vals[d] = v;
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) {
        double e = exp(vals[d] - mx);
        probs[d] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) {
        probs[d] /= sum;
        if (raw_logits) raw_logits[d] = vals[d];
    }
    return 0;
}

/* Softmax over the ten digit logits with a caller-supplied temperature. */
static int hyper_model_digit_probs_temp(const float *logits, double *probs,
                                        double temperature)
{
    if (!(temperature > 0.0) || !isfinite(temperature)) temperature = 1.0;
    double vals[HYPER_MODEL_DIGITS];
    double mx = -1e300;
    for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) {
        double v = (double)logits[(unsigned char)('0' + d)] / temperature;
        if (!isfinite(v)) return -1;
        vals[d] = v;
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) {
        probs[d] = exp(vals[d] - mx);
        sum += probs[d];
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) probs[d] /= sum;
    return 0;
}

static int hyper_model_prompt_logits(const WuBuModel *m, const char *prompt,
                                     float *logits_out)
{
    if (!m || !prompt || !logits_out) return -1;
    size_t plen = strlen(prompt);
    if (plen == 0u || plen >= WUBU_RL_CURRICULUM_PROMPT_MAX) return -1;
    uint8_t toks[WUBU_RL_CURRICULUM_PROMPT_MAX];
    for (size_t i = 0u; i < plen; i++) toks[i] = (uint8_t)prompt[i];
    uint32_t loops = (m->cfg.n_loops > 0u) ? m->cfg.n_loops : 1u;
    return wubu_seq_logits(m, toks, plen, loops, logits_out);
}

/* Map a digit onto one axis of the Poincare ball.  States for different
 * actions are ordered along the axis and the verified-correct state is the
 * state of the expected digit, so the geodesic distance is a graded dense
 * reward (rather than a constant). */
static int hyper_model_digit_state(const WuBuHyperRlShapeCfg *shape,
                                   uint32_t digit, double *tangent,
                                   double *state)
{
    uint32_t dim = shape->latent_dim;
    memset(tangent, 0, (size_t)dim * sizeof(double));
    double frac = (HYPER_MODEL_DIGITS > 1u)
                ? (double)digit / (double)(HYPER_MODEL_DIGITS - 1u) : 0.0;
    tangent[0] = shape->max_norm_ratio * frac;
    return wubu_hyper_rl_latent_state(shape, tangent, dim, state, NULL);
}

static int hyper_model_task_from_curriculum(const WuBuRlCurriculumItem *items,
                                            size_t n, HyperModelTask **out)
{
    if (!items || n == 0u || !out) return -1;
    HyperModelTask *tasks = (HyperModelTask *)calloc(n, sizeof(*tasks));
    if (!tasks) return -1;
    for (size_t i = 0u; i < n; i++) {
        if (items[i].expected < 0 ||
            items[i].expected >= (int64_t)HYPER_MODEL_DIGITS) {
            free(tasks);
            return -1;
        }
        snprintf(tasks[i].prompt, sizeof(tasks[i].prompt), "%s",
                 items[i].prompt);
        tasks[i].expected = items[i].expected;
    }
    *out = tasks;
    return 0;
}

static int hyper_model_build_tasks(const WuBuHyperRlModelCfg *cfg,
                                   HyperModelTask **train_out, size_t *n_train_out,
                                   HyperModelTask **held_out, size_t *n_held_out,
                                   uint32_t *out_overlap)
{
    if (!cfg || !train_out || !n_train_out || !held_out || !n_held_out)
        return -1;
    *train_out = NULL;
    *held_out = NULL;
    *n_train_out = 0u;
    *n_held_out = 0u;
    if (out_overlap) *out_overlap = 0u;

    uint32_t mask = cfg->curriculum & 0x7u;
    if (mask != 0u) {
        WuBuRlCurriculumCfg tcfg, hcfg;
        wubu_rl_curriculum_default_cfg(&tcfg);
        wubu_rl_curriculum_default_cfg(&hcfg);
        uint32_t vmax = cfg->curriculum_value_max
                      ? cfg->curriculum_value_max : 9u;
        tcfg.family_mask = mask;
        hcfg.family_mask = mask;
        tcfg.value_max = vmax;
        hcfg.value_max = vmax;
        uint64_t base = cfg->seed ? cfg->seed : 0x48595045524D4Full;
        tcfg.seed = cfg->train_seed
                  ? cfg->train_seed : (base ^ 0xA5A5A5A5A5A5A5A5ull);
        hcfg.seed = cfg->heldout_seed
                  ? cfg->heldout_seed : (tcfg.seed ^ 0x5A5A5A5A5A5A5A5Aull);
        uint32_t want_train = cfg->train_tasks ? cfg->train_tasks : 64u;
        uint32_t want_held = cfg->heldout_tasks ? cfg->heldout_tasks : 32u;
        if (want_train > WUBU_RL_CURRICULUM_ITEMS_MAX)
            want_train = WUBU_RL_CURRICULUM_ITEMS_MAX;
        if (want_held > WUBU_RL_CURRICULUM_ITEMS_MAX)
            want_held = WUBU_RL_CURRICULUM_ITEMS_MAX;
        if ((mask & WUBU_RL_CURRICULUM_FAMILY_BIT(WUBU_RL_CURRICULUM_D12)) != 0u) {
            want_train &= ~1u;
            want_held &= ~1u;
        }
        if (want_train == 0u || want_held == 0u) return -1;
        tcfg.n_items = want_train;
        hcfg.n_items = want_held;

        WuBuRlCurriculumItem *ti =
            (WuBuRlCurriculumItem *)calloc(want_train, sizeof(*ti));
        WuBuRlCurriculumItem *hi =
            (WuBuRlCurriculumItem *)calloc(want_held, sizeof(*hi));
        if (!ti || !hi) { free(ti); free(hi); return -1; }
        size_t nt = 0u, nh = 0u;
        uint32_t overlap = 0u;
        int rc = wubu_rl_curriculum_build_split(&tcfg, &hcfg,
                                                ti, want_train, &nt,
                                                hi, want_held, &nh, &overlap);
        if (rc != 0 || overlap != 0u) {
            free(ti); free(hi);
            return -1;
        }
        if (hyper_model_task_from_curriculum(ti, nt, train_out) != 0 ||
            hyper_model_task_from_curriculum(hi, nh, held_out) != 0) {
            free(ti); free(hi);
            free(*train_out); free(*held_out);
            *train_out = NULL; *held_out = NULL;
            return -1;
        }
        *n_train_out = nt;
        *n_held_out = nh;
        if (out_overlap) *out_overlap = overlap;
        free(ti);
        free(hi);
        return 0;
    }

    size_t n_tasks = hyper_task_table_count();
    size_t cap_train = cfg->train_tasks ? cfg->train_tasks
                                        : HYPER_MODEL_TABLE_MAX;
    size_t cap_held = cfg->heldout_tasks ? cfg->heldout_tasks
                                         : HYPER_MODEL_TABLE_MAX;
    if (cap_train > HYPER_MODEL_TABLE_MAX) cap_train = HYPER_MODEL_TABLE_MAX;
    if (cap_held > HYPER_MODEL_TABLE_MAX) cap_held = HYPER_MODEL_TABLE_MAX;
    HyperModelTask *tr = (HyperModelTask *)calloc(HYPER_MODEL_TABLE_MAX,
                                                  sizeof(*tr));
    HyperModelTask *ho = (HyperModelTask *)calloc(HYPER_MODEL_TABLE_MAX,
                                                  sizeof(*ho));
    if (!tr || !ho) { free(tr); free(ho); return -1; }
    size_t nt = 0u, nh = 0u;
    for (size_t i = 0u; i < n_tasks; i++) {
        int64_t expected = 0;
        const char *prompt = wubu_hyper_rl_task_prompt(i, &expected);
        if (!prompt || expected < 0 ||
            expected >= (int64_t)HYPER_MODEL_DIGITS) {
            free(tr); free(ho);
            return -1;
        }
        if ((i % 2u) == 0u) {
            if (nt >= cap_train) continue;
            snprintf(tr[nt].prompt, sizeof(tr[nt].prompt), "%s", prompt);
            tr[nt].expected = expected;
            nt++;
        } else {
            if (nh >= cap_held) continue;
            snprintf(ho[nh].prompt, sizeof(ho[nh].prompt), "%s", prompt);
            ho[nh].expected = expected;
            nh++;
        }
    }
    if (nt == 0u || nh == 0u) { free(tr); free(ho); return -1; }
    *train_out = tr;
    *held_out = ho;
    *n_train_out = nt;
    *n_held_out = nh;
    return 0;
}

static int hyper_model_eval_tasks(const WuBuModel *m,
                                  const HyperModelTask *tasks, size_t n,
                                  double *out_pass, double *out_mean_reward,
                                  uint64_t *out_forward_passes)
{
    if (!m || !tasks || n == 0u) return -1;
    uint32_t correct = 0u;
    double reward_sum = 0.0;
    uint64_t fwd = 0u;
    float logits[WUBU_MODEL_VOCAB];
    for (size_t i = 0u; i < n; i++) {
        if (tasks[i].expected < 0 ||
            tasks[i].expected >= (int64_t)HYPER_MODEL_DIGITS) {
            return -1;
        }
        if (hyper_model_prompt_logits(m, tasks[i].prompt, logits) != 0)
            return -1;
        fwd++;
        double probs[HYPER_MODEL_DIGITS];
        if (hyper_model_digit_probs(logits, probs, NULL) != 0) return -1;
        uint32_t best = 0u;
        for (uint32_t d = 1u; d < HYPER_MODEL_DIGITS; d++) {
            if (probs[d] > probs[best]) best = d;
        }
        if ((int64_t)best == tasks[i].expected) correct++;
        reward_sum += probs[tasks[i].expected];
    }
    if (out_pass) *out_pass = (double)correct / (double)n;
    if (out_mean_reward) *out_mean_reward = reward_sum / (double)n;
    if (out_forward_passes) *out_forward_passes = fwd;
    return 0;
}

int wubu_hyper_rl_model_eval(WuBuModel *m, const uint32_t *task_ids, size_t n,
                             double *out_pass, double *out_mean_reward,
                             uint64_t *out_forward_passes)
{
    if (!m || !task_ids || n == 0u) return -1;
    HyperModelTask *tasks = (HyperModelTask *)calloc(n, sizeof(*tasks));
    if (!tasks) return -1;
    int rc = -1;
    for (size_t i = 0u; i < n; i++) {
        int64_t expected = 0;
        const char *prompt = wubu_hyper_rl_task_prompt(task_ids[i], &expected);
        if (!prompt || expected < 0 ||
            expected >= (int64_t)HYPER_MODEL_DIGITS) {
            goto done;
        }
        snprintf(tasks[i].prompt, sizeof(tasks[i].prompt), "%s", prompt);
        tasks[i].expected = expected;
    }
    rc = hyper_model_eval_tasks(m, tasks, n, out_pass, out_mean_reward,
                                out_forward_passes);
done:
    free(tasks);
    return rc;
}

static int hyper_model_adamw_step(WuBuModel *m, const double *grad,
                                  const WuBuHyperRlModelCfg *cfg,
                                  double *out_gnorm)
{
    double gn2 = 0.0;
    for (size_t i = 0u; i < m->n_params; i++) {
        double g = isfinite(grad[i]) ? grad[i] : 0.0;
        gn2 += g * g;
    }
    double gnorm = sqrt(gn2);
    if (out_gnorm) *out_gnorm = gnorm;
    double scale = 1.0;
    if (cfg->grad_clip > 0.0 && gnorm > cfg->grad_clip)
        scale = cfg->grad_clip / gnorm;

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) return -1;

    m->step += 1u;
    const double b1 = cfg->adam_beta1;
    const double b2 = cfg->adam_beta2;
    const double eps = cfg->adam_eps;
    double bc1 = 1.0 - pow(b1, (double)m->step);
    double bc2 = 1.0 - pow(b2, (double)m->step);
    if (bc1 < 1e-30) bc1 = 1.0;
    if (bc2 < 1e-30) bc2 = 1.0;
    for (size_t i = 0u; i < m->n_params; i++) {
        double g = (isfinite(grad[i]) ? grad[i] : 0.0) * scale;
        double mv = b1 * (double)m->opt_m[i] + (1.0 - b1) * g;
        double vv = b2 * (double)m->opt_v[i] + (1.0 - b2) * g * g;
        m->opt_m[i] = (float)mv;
        m->opt_v[i] = (float)vv;
        double mh = mv / bc1;
        double vh = vv / bc2;
        double np = (double)m->params[i] - cfg->lr * mh / (sqrt(vh) + eps);
        if (isfinite(np)) m->params[i] = (float)np;
    }
    return 0;
}

int wubu_hyper_rl_model_train(WuBuModel *m, const WuBuHyperRlModelCfg *cfg,
                              WuBuHyperRlModelStats *out)
{
    if (!m || !cfg || !out) return -1;
    if (!(cfg->lr > 0.0) || !isfinite(cfg->lr)) return -1;
    if (cfg->steps == 0u || cfg->group_size < 2u) return -1;
    if (cfg->shape.latent_dim == 0u || cfg->shape.latent_dim > 64u) return -1;
    if (cfg->group_size > 64u) return -1;
    if (!isfinite(cfg->adam_beta1) || !(cfg->adam_beta1 > 0.0) ||
        !(cfg->adam_beta1 < 1.0) || !isfinite(cfg->adam_beta2) ||
        !(cfg->adam_beta2 > 0.0) || !(cfg->adam_beta2 < 1.0) ||
        !isfinite(cfg->adam_eps) || !(cfg->adam_eps > 0.0)) return -1;
    if (!isfinite(cfg->kl_beta) || cfg->kl_beta < 0.0) return -1;

    memset(out, 0, sizeof(*out));

    HyperModelTask *train = NULL;
    HyperModelTask *held = NULL;
    size_t n_train = 0u, n_held = 0u;
    uint32_t overlap = 0u;
    if (hyper_model_build_tasks(cfg, &train, &n_train, &held, &n_held,
                                &overlap) != 0)
        return -1;
    if (overlap != 0u) {
        free(train); free(held);
        return -1;
    }

    double train_pass_before = 0.0, held_pass_before = 0.0;
    double train_reward_before = 0.0, held_reward_before = 0.0;
    uint64_t fwd = 0u;
    if (hyper_model_eval_tasks(m, train, n_train, &train_pass_before,
                               &train_reward_before, &fwd) != 0 ||
        hyper_model_eval_tasks(m, held, n_held, &held_pass_before,
                               &held_reward_before, &fwd) != 0) {
        free(train); free(held);
        return -1;
    }

    const size_t n_params = m->n_params;
    const uint32_t dim = cfg->shape.latent_dim;
    const size_t G = (size_t)cfg->group_size;

    float *ref_copy = (float *)malloc(n_params * sizeof(float));
    double *grad_total = (double *)calloc(n_params, sizeof(double));
    double *grad = (double *)calloc(n_params, sizeof(double));
    double *tangent = (double *)malloc((size_t)dim * sizeof(double));
    double *states = (double *)malloc(G * (size_t)dim * sizeof(double));
    double *target_state = (double *)malloc((size_t)dim * sizeof(double));
    double *potentials = (double *)malloc(G * sizeof(double));
    double *shaped = (double *)malloc(G * sizeof(double));
    double *adv = (double *)malloc(G * sizeof(double));
    uint32_t *actions = (uint32_t *)malloc(G * sizeof(uint32_t));
    double *ref_probs = (double *)calloc(n_train * HYPER_MODEL_DIGITS,
                                         sizeof(double));
    int rc = -1;
    if (!ref_copy || !grad_total || !grad || !tangent || !states ||
        !target_state || !potentials || !shaped || !adv || !actions ||
        !ref_probs) {
        goto done;
    }
    memcpy(ref_copy, m->params, n_params * sizeof(float));
    WuBuModel ref = *m;
    ref.params = ref_copy;
    ref.borrowed_params = true;
    ref.opt_m = NULL;
    ref.opt_v = NULL;
    ref.opt_muon = NULL;
    ref.ema_params = NULL;

    /* Freeze the reference digit distribution for every training prompt so the
     * KL anchor is exact and cheap. */
    {
        float rlogits[WUBU_MODEL_VOCAB];
        for (size_t t = 0u; t < n_train; t++) {
            if (hyper_model_prompt_logits(&ref, train[t].prompt, rlogits) != 0) {
                goto done;
            }
            fwd++;
            if (hyper_model_digit_probs(rlogits,
                                        ref_probs + t * HYPER_MODEL_DIGITS,
                                        NULL) != 0) {
                goto done;
            }
        }
    }

    uint64_t rng = cfg->seed ? cfg->seed : 0x48595045524D4Full;
    double reward_sum = 0.0, reward_sq = 0.0;
    uint64_t reward_terms = 0u;
    double max_bn2 = 0.0, max_adv_std = 0.0;
    double max_kl = 0.0, kl_sum = 0.0;
    uint64_t kl_terms = 0u;
    uint32_t steps_done = 0u;
    int finite = 1;
    const double eps = cfg->shape.eps > 0.0 ? cfg->shape.eps : 1e-12;
    const double temperature =
        (isfinite(cfg->temperature) && cfg->temperature > 0.0)
        ? cfg->temperature : 1.0;

    for (uint32_t s = 0u; s < cfg->steps && finite; s++) {
        size_t tid = (size_t)(s % n_train);
        const HyperModelTask *task = &train[tid];
        float logits[WUBU_MODEL_VOCAB];
        if (hyper_model_prompt_logits(m, task->prompt, logits) != 0) {
            finite = 0;
            break;
        }
        fwd++;
        double probs[HYPER_MODEL_DIGITS];
        if (hyper_model_digit_probs_temp(logits, probs, temperature) != 0) {
            finite = 0;
            break;
        }
        /* The KL anchor targets the base (temperature 1) policy; temperature
         * only changes the roll-out sampling distribution. */
        double base_probs[HYPER_MODEL_DIGITS];
        if (hyper_model_digit_probs(logits, base_probs, NULL) != 0) {
            finite = 0;
            break;
        }
        const double *q = ref_probs + tid * HYPER_MODEL_DIGITS;

        for (size_t g = 0u; g < G; g++) {
            actions[g] = hyper_sample_action(probs, HYPER_MODEL_DIGITS, &rng);
            potentials[g] = 0.0;
        }

        double terminal[64];
        for (size_t g = 0u; g < G; g++) {
            terminal[g] = (actions[g] == (uint32_t)task->expected) ? 1.0 : 0.0;
            if (hyper_model_digit_state(&cfg->shape, actions[g], tangent,
                                        states + g * (size_t)dim) != 0) {
                finite = 0;
                break;
            }
        }
        if (!finite) break;
        if (hyper_model_digit_state(&cfg->shape, (uint32_t)task->expected,
                                    tangent, target_state) != 0) {
            finite = 0;
            break;
        }

        WuBuHyperRlGroupStats gs;
        memset(&gs, 0, sizeof(gs));
        if (wubu_hyper_rl_geodesic_potentials(&cfg->shape, states, G,
                                              target_state, potentials, &gs) != 0) {
            finite = 0;
            break;
        }
        if (gs.max_bn2 > max_bn2) max_bn2 = gs.max_bn2;
        WuBuHyperRlGroupStats os;
        memset(&os, 0, sizeof(os));
        if (wubu_hyper_rl_group_objective(&cfg->shape, terminal, potentials, G,
                                          shaped, adv, &os) != 0) {
            finite = 0;
            break;
        }
        if (os.max_bn2 > max_bn2) max_bn2 = os.max_bn2;
        if (os.adv_std > max_adv_std) max_adv_std = os.adv_std;
        for (size_t g = 0u; g < G; g++) {
            reward_sum += shaped[g];
            reward_sq += shaped[g] * shaped[g];
            reward_terms++;
        }

        /* Exact KL(reference || policy) on the prompt's base digit
         * distribution (independent of the roll-out sampling temperature). */
        double kl = 0.0;
        for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) {
            double pd = base_probs[d] > eps ? base_probs[d] : eps;
            double qd = q[d] > eps ? q[d] : eps;
            kl += qd * (log(qd) - log(pd));
        }
        if (kl < 0.0) kl = 0.0;
        if (!isfinite(kl)) { finite = 0; break; }
        if (kl > max_kl) max_kl = kl;
        kl_sum += kl;
        kl_terms++;

        /* Advantage-weighted policy gradient plus the k3 KL anchor, both
         * expressed in the NLL-gradient convention consumed by AdamW. */
        double coef[HYPER_MODEL_DIGITS];
        for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) coef[d] = 0.0;
        for (size_t g = 0u; g < G; g++) {
            uint32_t a = actions[g];
            double pa = base_probs[a] > eps ? base_probs[a] : eps;
            double qa = q[a] > eps ? q[a] : eps;
            double kl_coef = (cfg->kl_beta > 0.0)
                           ? -cfg->kl_beta * (1.0 - qa / pa) : 0.0;
            coef[a] += (adv[g] + kl_coef) / (double)G;
        }

        memset(grad_total, 0, n_params * sizeof(double));
        int any_grad = 0;
        size_t plen = strlen(task->prompt);
        if (plen + 1u >= WUBU_RL_CURRICULUM_PROMPT_MAX) {
            finite = 0;
            break;
        }
        uint8_t toks[WUBU_RL_CURRICULUM_PROMPT_MAX];
        for (size_t i = 0u; i < plen; i++) toks[i] = (uint8_t)task->prompt[i];
        for (uint32_t d = 0u; d < HYPER_MODEL_DIGITS; d++) {
            if (fabs(coef[d]) < eps) continue;
            toks[plen] = (uint8_t)('0' + d);
            memset(grad, 0, n_params * sizeof(double));
            double bn2 = 0.0;
            double loss = wubu_seq_last_token_loss_grad(m, toks, plen + 1u,
                                                        grad, &bn2);
            if (!isfinite(loss)) { finite = 0; break; }
            if (bn2 > max_bn2) max_bn2 = bn2;
            for (size_t k = 0u; k < n_params; k++) {
                if (!isfinite(grad[k])) { finite = 0; break; }
                grad_total[k] += coef[d] * grad[k];
            }
            if (!finite) break;
            any_grad = 1;
        }
        if (!finite) break;
        if (any_grad) {
            double gnorm = 0.0;
            if (hyper_model_adamw_step(m, grad_total, cfg, &gnorm) != 0) {
                finite = 0;
                break;
            }
            if (!isfinite(gnorm)) { finite = 0; break; }
        }
        for (size_t i = 0u; i < n_params; i++) {
            if (!isfinite(m->params[i])) { finite = 0; break; }
        }
        if (!finite) break;
        steps_done++;
    }

    double train_pass_after = 0.0, held_pass_after = 0.0;
    double train_reward_after = 0.0, held_reward_after = 0.0;
    if (finite) {
        if (hyper_model_eval_tasks(m, train, n_train, &train_pass_after,
                                   &train_reward_after, &fwd) != 0 ||
            hyper_model_eval_tasks(m, held, n_held, &held_pass_after,
                                   &held_reward_after, &fwd) != 0) {
            finite = 0;
        }
    }

    uint64_t changed = 0u;
    for (size_t i = 0u; i < n_params; i++) {
        if (fabs((double)m->params[i] - (double)ref_copy[i]) > 1e-12) changed++;
    }

    out->train_tasks = (uint32_t)n_train;
    out->heldout_tasks = (uint32_t)n_held;
    out->disjoint = (overlap == 0u) ? 1 : 0;
    out->train_pass_before = train_pass_before;
    out->train_pass_after = train_pass_after;
    out->heldout_pass_before = held_pass_before;
    out->heldout_pass_after = held_pass_after;
    out->heldout_gain_pp = (held_pass_after - held_pass_before) * 100.0;
    out->heldout_reward_before = held_reward_before;
    out->heldout_reward_after = held_reward_after;
    out->group_reward_mean = reward_terms ? (reward_sum / (double)reward_terms) : 0.0;
    double rmean = out->group_reward_mean;
    double rvar = reward_terms
                ? (reward_sq / (double)reward_terms - rmean * rmean) : 0.0;
    out->group_reward_std = (rvar > 0.0) ? sqrt(rvar) : 0.0;
    out->max_bn2 = max_bn2;
    out->max_adv_std = max_adv_std;
    out->max_kl = max_kl;
    out->mean_kl = kl_terms ? (kl_sum / (double)kl_terms) : 0.0;
    out->curriculum_family_mask = cfg->curriculum & 0x7u;
    out->forward_passes = fwd;
    out->steps_done = steps_done;
    out->params_changed = changed;
    out->finite = finite &&
                  isfinite(out->train_pass_before) &&
                  isfinite(out->train_pass_after) &&
                  isfinite(out->heldout_pass_before) &&
                  isfinite(out->heldout_pass_after) &&
                  isfinite(out->heldout_gain_pp) &&
                  isfinite(out->heldout_reward_before) &&
                  isfinite(out->heldout_reward_after) &&
                  isfinite(out->group_reward_mean) &&
                  isfinite(out->group_reward_std) &&
                  isfinite(out->max_bn2) && isfinite(out->max_adv_std) &&
                  isfinite(out->max_kl) && isfinite(out->mean_kl);
    rc = out->finite ? 0 : -1;

done:
    free(ref_copy); free(grad_total); free(grad); free(tangent);
    free(states); free(target_state); free(potentials); free(shaped);
    free(adv); free(actions); free(ref_probs);
    free(train); free(held);
    return rc;
}
