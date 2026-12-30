/*
 * wubu_live_rl.h -- Live verifiable RL post-training loop (GRPO / R1-Zero /
 *                   ProRL / wubuos) over held-out math, code and OS-shell
 *                   tasks with exact verifier rewards, KL / ball-norm
 *                   stability and checkpoint rollback on regression.
 *
 * The module is timeless and config-driven: every tuning value (group size,
 * KL coefficient, learning rate, clip epsilon, ball-norm bound, stabiliser
 * coefficients, task counts, seeds) is carried by a caller-owned config.
 * The exact verifiers reuse wubu_sym_eval() and the WuBuOS trapped tool
 * evaluator, so a reward is always reproducible from the task definition.
 */
#ifndef WUBU_LIVE_RL_H
#define WUBU_LIVE_RL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_model.h"
#include "wubu_os.h"
#include "wubu_rlvr.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_LIVE_RL_DOMAINS        3u
#define WUBU_LIVE_RL_PROMPT_MAX     256u
#define WUBU_LIVE_RL_EXPR_MAX       128u
#define WUBU_LIVE_RL_DIGITS_MAX     18u
#define WUBU_LIVE_RL_ACTION_VOCAB   10u
#define WUBU_LIVE_RL_TASKS_MAX      4096u

/* Domain ids.  They are stable enum values, never version numbers. */
#define WUBU_LIVE_RL_DOMAIN_MATH    0u
#define WUBU_LIVE_RL_DOMAIN_CODE    1u
#define WUBU_LIVE_RL_DOMAIN_OS      2u

#define WUBU_LIVE_RL_OK             (0)
#define WUBU_LIVE_RL_ERR_ARG        (-1)
#define WUBU_LIVE_RL_ERR_NOMEM      (-2)
#define WUBU_LIVE_RL_ERR_VERIFIER   (-3)
#define WUBU_LIVE_RL_ERR_UNSTABLE   (-4)

/* ==========================================================================
 * Task description / suite (train and held-out are always disjoint)
 * ========================================================================== */

typedef struct {
    uint32_t id;                                  /* unique inside its split   */
    uint32_t domain;                              /* WUBU_LIVE_RL_DOMAIN_*     */
    bool     held_out;
    char     prompt[WUBU_LIVE_RL_PROMPT_MAX];     /* model-visible prompt      */
    char     expr[WUBU_LIVE_RL_EXPR_MAX];         /* exact verifier expression */
    int64_t  expected;                            /* exact integer answer      */
    uint32_t n_digits;                            /* digits in expected answer */
    char     digits[WUBU_LIVE_RL_DIGITS_MAX + 1u];/* canonical decimal string  */
} WuBuLiveRlTask;

typedef struct {
    uint32_t train_per_domain;                    /* tasks per train domain    */
    uint32_t heldout_per_domain;                  /* tasks per held-out domain */
    uint32_t operand_max;                         /* largest generated operand */
    uint32_t max_digits;                          /* answer digit budget       */
    uint64_t train_seed;
    uint64_t heldout_seed;
} WuBuLiveRlSuiteCfg;

typedef struct {
    WuBuLiveRlTask *train;
    size_t          n_train;
    WuBuLiveRlTask *held;
    size_t          n_held;
    uint32_t        domain_train[WUBU_LIVE_RL_DOMAINS];
    uint32_t        domain_held[WUBU_LIVE_RL_DOMAINS];
    uint32_t        overlap;                      /* shared prompts (must be 0) */
} WuBuLiveRlSuite;

void wubu_live_rl_default_suite_cfg(WuBuLiveRlSuiteCfg *cfg);
int  wubu_live_rl_suite_build(const WuBuLiveRlSuiteCfg *cfg,
                              WuBuLiveRlSuite *out);
void wubu_live_rl_suite_free(WuBuLiveRlSuite *suite);

/* Exact verifier: parses the integer answer out of a completion, checks it
 * against the exact expected value (symbolic evaluator for math/code, the
 * WuBuOS trapped tool evaluator for OS tasks) and reports the binary exact
 * reward plus the exact digit-match shape. */
int wubu_live_rl_verify(const WuBuLiveRlTask *task, const char *completion,
                        double *out_reward, double *out_exact,
                        double *out_shape, int64_t *out_answer);

/* ==========================================================================
 * Config / reports
 * ========================================================================== */

typedef struct {
    WuBuLiveRlSuiteCfg suite;
    uint32_t group_size;                          /* rollouts per group        */
    uint32_t steps;                               /* optimisation steps        */
    uint32_t tasks_per_step;                      /* train prompts per step    */
    uint32_t ppo_epochs;                          /* clipped passes per step   */
    uint32_t eval_every;                          /* held-out eval interval    */
    uint32_t domain_mask;                         /* bitmask of domains to run */
    double   lr;                                  /* AdamW learning rate       */
    double   beta;                                /* KL penalty coefficient    */
    double   clip_eps;                            /* PPO clipping epsilon      */
    double   advantage_eps;                       /* group-normalise epsilon   */
    double   grad_clip;                           /* global gradient norm clip */
    double   dense_weight;                        /* exact digit-shape weight  */
    double   max_bn2;                             /* ball-norm stability bound */
    double   max_kl;                              /* KL stability bound        */
    double   max_drop_pp;                         /* rollback threshold (pp)   */
    double   adam_beta1;
    double   adam_beta2;
    double   adam_eps;
    uint64_t seed;                                /* rollout RNG seed          */
} WuBuLiveRlCfg;

typedef struct {
    size_t n_tasks;
    size_t n_exact;
    size_t total[WUBU_LIVE_RL_DOMAINS];
    size_t exact[WUBU_LIVE_RL_DOMAINS];
    double accuracy[WUBU_LIVE_RL_DOMAINS];
    double overall_accuracy;
    int    finite;
} WuBuLiveRlEval;

typedef struct {
    uint32_t steps_done;
    uint32_t tasks_used;
    uint32_t rollouts;
    uint32_t rollbacks;
    double   train_reward_before;
    double   train_reward_after;
    double   mean_loss;
    double   mean_kl;
    double   max_kl;
    double   max_bn2;
    double   last_grad_norm;
    double   heldout_before[WUBU_LIVE_RL_DOMAINS];
    double   heldout_after[WUBU_LIVE_RL_DOMAINS];
    double   heldout_overall_before;
    double   heldout_overall_after;
    uint64_t params_changed;
    int      finite;
} WuBuLiveRlStats;

void wubu_live_rl_default_cfg(WuBuLiveRlCfg *cfg);
int  wubu_live_rl_validate_cfg(const WuBuLiveRlCfg *cfg);

/* Greedy exact-answer accuracy over an explicit task list (held-out bench). */
int  wubu_live_rl_evaluate(const WuBuModel *m, const WuBuLiveRlTask *tasks,
                           size_t n_tasks, WuBuLiveRlEval *out);

/* Analytic gradient of the digit-restricted policy log-likelihood for one
 * sampled action:
 *   L(theta) = -log p_digit(action | tokens[0..prefix_len-1]),
 *   p_digit  = softmax over the '0'..'9' logits only.
 * `tokens` must hold at least prefix_len bytes (the prompt prefix).  The PPO
 * ratio and the k3 KL in wubu_live_rl_train() are defined over p_digit, so this
 * is the gradient they multiply; it is exported so tests can finite-difference
 * check it directly.  `grad_out` receives m->n_params doubles. */
int  wubu_live_rl_digit_policy_grad(const WuBuModel *m, const uint8_t *tokens,
                                    size_t prefix_len, uint32_t action,
                                    double *grad_out, double *out_max_bn2);

/* Live GRPO/RLVR loop over the train split with held-out evaluation before,
 * periodically and after.  Regressions beyond max_drop_pp (or a KL / ball-norm
 * / non-finite violation) restore the best snapshot in place. */
int  wubu_live_rl_train(WuBuModel *m, const WuBuLiveRlCfg *cfg,
                        WuBuLiveRlStats *out);

/* Restores best_params when acc_now regressed past max_drop_pp relative to
 * acc_best.  Returns 1 when a rollback happened, 0 when it did not, <0 on
 * invalid arguments. */
int  wubu_live_rl_guard_regression(WuBuModel *m, const float *best_params,
                                   size_t n_params, double acc_best,
                                   double acc_now, double max_drop_pp);

/* JSON report writer (atomic temp-file + rename; never writes partially). */
int  wubu_live_rl_write_report(const char *path, const WuBuLiveRlCfg *cfg,
                               const WuBuLiveRlStats *stats);

/* Atomic checkpoint save (temp file + rename) used by the CLI on completion. */
int  wubu_live_rl_save_checkpoint(const WuBuModel *m, const char *path,
                                  bool include_opt_state);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_LIVE_RL_H */