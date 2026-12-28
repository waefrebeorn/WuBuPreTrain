/*
 * wubu_hyper_rl.h -- Hyperbolic (Poincare-ball) RLVR reward shaping for GRPO.
 *
 * Lays geodesic potential shaping (LaPha), the weakest-link worst-case group
 * objective (Weakest Link) and a compact on-policy teacher distillation term
 * (CoDistill-GRPO) on top of the existing RLVR/GRPO, Riemannian-optimizer and
 * Plato-absorption primitives:
 *
 *   wubu_rlvr.h        wubu_sym_eval, wubu_rlvr_group_advantages
 *   wubu_riemann_opt.h wubu_riem_project, Riemannian AdamW / Muon
 *   wubu_plato_absorb.h wubu_absorb_exp0, wubu_absorb_log0, wubu_absorb_dist
 *
 * Pure C11 (libc + libm only).  Timeless naming; no version-coded symbols.
 * Every geometry parameter (curvature, potential scale, boundary bn2, ...)
 * and every training hyperparameter is caller supplied through a config
 * struct; nothing is baked into the manifold or the group objective.
 */
#ifndef WUBU_HYPER_RL_H
#define WUBU_HYPER_RL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_HYPER_RL_TASK_MAX 64u
#define WUBU_HYPER_RL_VOCAB    10u

/* ==========================================================================
 * Shaping / geometry configuration (caller owned)
 * ========================================================================== */

typedef struct {
    double   curvature;          /* Poincare ball curvature c > 0              */
    double   potential_scale;    /* weight of the geodesic potential reward    */
    double   worst_case_weight;  /* multiplier for the weakest group member    */
    double   max_adv_std;        /* cap on normalised group advantage std      */
    double   advantage_eps;      /* group-normalisation denominator epsilon    */
    double   max_bn2;            /* c * ||x||^2 boundary; states above reject  */
    double   max_norm_ratio;     /* interior bound passed to exp0, in (0,1)    */
    double   eps;                /* numerical stability floor                  */
    uint32_t latent_dim;         /* latent state dimension                     */
} WuBuHyperRlShapeCfg;

void wubu_hyper_rl_shape_default_cfg(WuBuHyperRlShapeCfg *cfg);

/* ==========================================================================
 * Deterministic synthetic verifiable task set (exact integer arithmetic)
 * ========================================================================== */

/* Number of exact-integer arithmetic prompts scored by the offline gate. */
size_t      wubu_hyper_rl_task_count(void);
/* Prompt text and exact expected integer answer (via wubu_sym_eval). */
const char *wubu_hyper_rl_task_prompt(size_t idx, int64_t *out_answer);

/* Rejects any prompt whose expected answer is not exactly reproducible by
 * wubu_sym_eval. Returns 0 when verified, -1 otherwise. */
int wubu_hyper_rl_verify_task(const char *prompt, int64_t answer);

/* Rejects any terminal reward a verifier could not reproduce from
 * wubu_sym_eval: reward must equal 1.0 iff the answer matches. */
int wubu_hyper_rl_verify_reward(const char *prompt, int64_t answer,
                                double reward, double tol);

/* ==========================================================================
 * Hyperbolic latent state + geodesic potential dense reward
 * ========================================================================== */

typedef struct {
    bool   finite;      /* every state/reward/advantage was finite            */
    bool   collapsed;   /* zero reward variance inside the group              */
    bool   bn2_ok;      /* |x|_c^2 <= max_bn2 for every input state           */
    double max_bn2;     /* max c * ||x||^2 seen in this call                  */
    double adv_mean;    /* mean of the returned normalised advantages         */
    double adv_std;     /* population std of the returned advantages          */
    double raw_min;     /* min shaped reward                                  */
    double raw_max;     /* max shaped reward                                  */
} WuBuHyperRlGroupStats;

/* exp0 tangent -> ball point, projected under max_bn2; rejects non-finite
 * input and any state that would leave the configured boundary. */
int wubu_hyper_rl_latent_state(const WuBuHyperRlShapeCfg *cfg,
                               const double *tangent, uint32_t dim,
                               double *state_out, double *bn2_out);

/* Node potentials: potentials_out[g] = -d_c(states[g], correct_state).
 * Rejects non-finite coordinates and out-of-ball states. */
int wubu_hyper_rl_geodesic_potentials(const WuBuHyperRlShapeCfg *cfg,
                                      const double *states, size_t group,
                                      const double *correct_state,
                                      double *potentials_out,
                                      WuBuHyperRlGroupStats *stats);

/* Full group objective:
 *   1. shaped[g] = terminal[g] + potential_scale * potential[g]
 *   2. wubu_rlvr_group_advantages normalises inside the group
 *   3. the lowest-reward member is re-weighted by worst_case_weight and the
 *      group is re-normalised (capped at max_adv_std)
 * Reports collapse (zero variance) and boundary violations. */
int wubu_hyper_rl_group_objective(const WuBuHyperRlShapeCfg *cfg,
                                  const double *terminal_rewards,
                                  const double *potentials, /* nullable */
                                  size_t group,
                                  double *shaped_out,        /* nullable */
                                  double *adv_out,
                                  WuBuHyperRlGroupStats *stats);

/* Hard rejection: a group is acceptable only when it is finite, inside the
 * bn2 boundary, and does not collapse to zero variance on a non-trivial task. */
int wubu_hyper_rl_group_is_valid(const WuBuHyperRlGroupStats *stats,
                                 bool nontrivial);

/* ==========================================================================
 * On-policy distillation term (CoDistill-GRPO)
 * ========================================================================== */

/* teacher_probs is a caller-owned [n_tasks, vocab] distribution tensor; the
 * caller supplies it as a pointer + element count and nothing about a file
 * format is hardcoded. Returns the log-probability bonus for `action`. */
int wubu_hyper_rl_distill_reward(const double *teacher_probs, size_t teacher_len,
                                 uint32_t vocab, size_t task, uint32_t action,
                                 double eps, double *out_reward);

/* ==========================================================================
 * Offline deterministic gate harness
 * ========================================================================== */

typedef struct {
    WuBuHyperRlShapeCfg shape;
    uint32_t group_size;
    uint32_t steps;
    uint32_t n_tasks;
    uint32_t seeds;
    double   exploration_sigma;
    double   learning_rate;
    double   policy_beta;
    double   proto_scale;
    double   distill_weight;
    uint32_t timing_reps;
    const double *teacher_probs; /* [n_tasks * vocab], optional */
    size_t   teacher_len;        /* element count; 0 => no teacher */
    uint64_t seed;
} WuBuHyperRlTrainCfg;

void wubu_hyper_rl_train_default_cfg(WuBuHyperRlTrainCfg *cfg);

typedef struct {
    double   pass_before;
    double   pass_after_flat;
    double   pass_after_mean;
    double   pass_after_worst;
    double   held_out_pass_gain_pp; /* worst-mode - flat control            */
    double   worst_mode_gain_pp;    /* worst-mode - mean-mode, hard quartile*/
    double   flat_gain_pp;
    double   shaped_gain_pp;
    double   worst_quartile_before;
    double   worst_quartile_mean_after;
    double   worst_quartile_worst_after;
    double   max_bn2;
    double   max_adv_std;
    double   shaping_overhead_pct;
    uint32_t collapse_events;
    uint32_t nonverifiable_rewards;
    uint32_t tasks_scored;
    uint32_t steps_completed;
    int      finite;
} WuBuHyperRlGateStats;

/* Runs the flat-GRPO control, the geodesic-shaping mean-mode control and the
 * geodesic-shaping + worst-case objective over the synthetic task set. */
int wubu_hyper_rl_gate_run(const WuBuHyperRlTrainCfg *cfg,
                           WuBuHyperRlGateStats *out);

/* ==========================================================================
 * Held-out real-model RLVR training + evaluation
 *
 * Trains a real WuBuModel with geodesic potential shaping and the weakest-link
 * objective. The task table is split into a disjoint train split (even task
 * indices) and held-out split (odd task indices); both are evaluated with a
 * real forward pass, never in-sample latent proxies.
 * ========================================================================== */

typedef struct {
    WuBuHyperRlShapeCfg shape;
    uint32_t steps;
    uint32_t group_size;
    uint32_t train_tasks;     /* 0 = all even-indexed table entries          */
    uint32_t heldout_tasks;   /* 0 = all odd-indexed table entries           */
    double   lr;
    double   grad_clip;
    double   tangent_scale;   /* logit -> tangent scale for the latent state */
    uint64_t seed;
    /* Procedural curriculum source.  Bitmask of WUBU_RL_CURRICULUM_* family
     * bits; 0 keeps the static 32-task table.  Seeds are split so held-out
     * prompts never appear in training. */
    uint32_t curriculum;
    uint32_t curriculum_value_max;
    uint64_t train_seed;      /* 0 => derived from seed                      */
    uint64_t heldout_seed;    /* 0 => derived from seed with split tag       */
    double   kl_beta;         /* KL anchor coefficient to the frozen ref     */
    double   temperature;     /* rollout softmax temperature (<=0 => 1)      */
    double   adam_beta1;
    double   adam_beta2;
    double   adam_eps;
} WuBuHyperRlModelCfg;

typedef struct {
    uint32_t train_tasks;
    uint32_t heldout_tasks;
    int      disjoint;
    double   train_pass_before;
    double   train_pass_after;
    double   heldout_pass_before;
    double   heldout_pass_after;
    double   heldout_gain_pp;
    double   heldout_reward_before;
    double   heldout_reward_after;
    double   group_reward_mean;
    double   group_reward_std;
    double   max_bn2;
    double   max_adv_std;
    double   max_kl;
    double   mean_kl;
    uint32_t curriculum_family_mask;
    uint64_t forward_passes;
    uint32_t steps_done;
    uint64_t params_changed;
    int      finite;
} WuBuHyperRlModelStats;

void wubu_hyper_rl_model_default_cfg(WuBuHyperRlModelCfg *cfg);

/* Train on the even split and score the disjoint odd split before/after with
 * real WuBuModel forward passes. Returns 0 on success. */
int wubu_hyper_rl_model_train(WuBuModel *m, const WuBuHyperRlModelCfg *cfg,
                              WuBuHyperRlModelStats *out);

/* Forward-pass held-out evaluation only (no weight updates). */
int wubu_hyper_rl_model_eval(WuBuModel *m, const uint32_t *task_ids, size_t n,
                             double *out_pass, double *out_mean_reward,
                             uint64_t *out_forward_passes);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_HYPER_RL_H */
