/*
 * wubu_rlvr.h -- Deterministic verifiable-reward RL (GRPO / RLVR) and safe
 *                symbolic tool-use execution for live WuBuModel training.
 *
 * Pure C11 (libc + libm only). Timeless naming; no version-coded symbols.
 * Every tunable (group size, KL coefficient, learning rate, clipping,
 * sampling temperature, task set) is supplied through a caller-owned config.
 */
#ifndef WUBU_RLVR_H
#define WUBU_RLVR_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_RLVR_SYM_MAX_EXPR  512u
#define WUBU_RLVR_SYM_MAX_DEPTH 64u

/* ==========================================================================
 * Safe exact integer symbolic expression evaluator
 * ========================================================================== */

typedef struct {
    bool    valid;
    int64_t value;
    char    error[96];
} WuBuSymResult;

/* Evaluates an integer expression with + - * / % ^, unary +/-, parentheses
 * and exact functions {abs, sqrt, min, max, gcd, pow, sign}. Division must be
 * exact and integer overflow is rejected. No shell / environment / memory
 * access is possible; unrecognised characters are rejected. */
int wubu_sym_eval(const char *expr, size_t len, WuBuSymResult *out);

/* ==========================================================================
 * Verifiable reward scoring (exact arithmetic + JSON/code format)
 * ========================================================================== */

typedef struct {
    double  total;
    double  correctness;
    double  format;
    bool    json_valid;
    bool    code_valid;
    bool    answer_found;
    int64_t expected;
    int64_t answer;
} WuBuRlvrScore;

/* Scores a completion against the exact arithmetic prompt (expression before
 * '='). Exact answer match yields correctness=1.0; valid JSON object with an
 * "answer" integer or a code `return <int>;` adds a small format reward. */
int wubu_rlvr_score(const char *prompt, const char *completion,
                    WuBuRlvrScore *out);

/* Group-normalised advantages: (r_i - mean) / (std + eps). */
int wubu_rlvr_group_advantages(const double *rewards, size_t n, double eps,
                               double *out_adv);

/* ==========================================================================
 * Safe tool-use loop: <calc>..</calc> / <tool>..</tool> -> <result>..</result>
 * ========================================================================== */

typedef struct {
    uint32_t blocks;
    uint32_t results;
    uint32_t errors;
    int64_t  last_value;
} WuBuToolExecStats;

/* Scans buf for complete <calc>EXPR</calc> / <tool>EXPR</tool> blocks,
 * evaluates each with the exact symbolic evaluator, and injects
 * <result>VALUE</result> after the closing tag. Idempotent when a result tag
 * already follows the block. Returns 0 on success, -1 on invalid args or
 * insufficient buffer capacity. */
int wubu_tool_exec_process(char *buf, size_t cap, size_t *len_io,
                           WuBuToolExecStats *stats);

/* ==========================================================================
 * Live GRPO / RLVR training on WuBuModel parameters
 * ========================================================================== */

typedef struct {
    uint32_t group_size;      /* G rollouts per prompt */
    uint32_t steps;           /* outer optimisation steps */
    uint32_t tasks_per_step;  /* prompts sampled per step */
    uint32_t ppo_epochs;      /* clipped surrogate passes per step */
    double   beta;            /* KL penalty coefficient */
    double   lr;              /* AdamW learning rate */
    double   clip_eps;        /* PPO clipping epsilon */
    double   advantage_eps;   /* denominator epsilon for advantage normalisation */
    double   grad_clip;       /* global gradient norm clip (<=0 disables) */
    uint64_t seed;            /* deterministic rollout RNG seed */
} WuBuRlvrCfg;

typedef struct {
    uint32_t steps_done;
    uint32_t group_size;
    uint32_t tasks_used;
    double   reward_before;
    double   reward_after;
    double   reward_lift;
    double   mean_loss;
    double   mean_kl;
    double   mean_abs_advantage;
    double   max_bn2;
    double   last_grad_norm;
    uint64_t params_changed;
    int      finite;
} WuBuRlvrStats;

void wubu_rlvr_default_cfg(WuBuRlvrCfg *cfg);

/* Runs live group-relative policy optimisation against exact arithmetic
 * verifiable rewards, updating WuBuModel parameters in place. The reference
 * policy for the KL penalty is a frozen snapshot of the starting parameters. */
int wubu_rlvr_grpo_train(WuBuModel *m, const WuBuRlvrCfg *cfg,
                         WuBuRlvrStats *out);

/* Mean probability mass placed on the exact arithmetic answer for a task. */
int wubu_rlvr_policy_reward(const WuBuModel *m, size_t task_idx,
                            double *out_prob);

size_t      wubu_rlvr_task_count(void);
const char *wubu_rlvr_task_prompt(size_t idx, int64_t *out_answer);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_RLVR_H */
