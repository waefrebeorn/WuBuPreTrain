/*
 * wubu_os_tool_rl.h -- Deterministic verifiable multi-turn tool-use RL
 *                      environment with CM2 checklist rewards for WuBuOS.
 *
 * Layered directly on top of the WuBuOS kernel substrate (include/wubu_os.h)
 * and the existing RLVR/GRPO primitives (include/wubu_rlvr.h).  No syscall
 * logic is forked: every tool call is submitted through wubu_os_submit() +
 * wubu_os_run_pending() (WUBU_OS_SYSCALL_TOOL_EXEC / KV_STORE / KV_FETCH) and
 * every value is checked with the exact symbolic evaluator wubu_sym_eval().
 * Group advantages come from wubu_rlvr_group_advantages(); the live model
 * integration path calls wubu_rlvr_grpo_train().
 *
 * Every bound, budget, reward weight and calibration parameter is carried by
 * WuBuOsToolRlCfg; nothing is compiled into the module.
 */
#ifndef WUBU_OS_TOOL_RL_H
#define WUBU_OS_TOOL_RL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_os.h"
#include "wubu_rlvr.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_TOOL_RL_PATH_MAX       WUBU_KVFS_PAGER_PATH_MAX
#define WUBU_OS_TOOL_RL_NAME_MAX       64u
#define WUBU_OS_TOOL_RL_EXPR_MAX       WUBU_RLVR_SYM_MAX_EXPR
#define WUBU_OS_TOOL_RL_MAX_TURNS      16u
#define WUBU_OS_TOOL_RL_MAX_CANDIDATES 8u
#define WUBU_OS_TOOL_RL_MAX_CATALOG    64u
#define WUBU_OS_TOOL_RL_MAX_CRITERIA   128u
#define WUBU_OS_TOOL_RL_FEATURES       7u
#define WUBU_OS_TOOL_RL_INSTR_MAX      128u
#define WUBU_OS_TOOL_RL_SHA256_BYTES   32u

/* Environment-layer status codes (negative, disjoint from kernel codes). */
#define WUBU_OS_TOOL_RL_ENOTFOUND (-9)
#define WUBU_OS_TOOL_RL_ECORRUPT  (-10)
#define WUBU_OS_TOOL_RL_EFORMAT   (-11)
#define WUBU_OS_TOOL_RL_EDISAGREE (-12)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    WuBuOSConfig os;                                     /* embedded kernel config   */
    char     workspace_root[WUBU_OS_TOOL_RL_PATH_MAX];   /* episode workspace root   */
    char     journal_name[WUBU_OS_TOOL_RL_NAME_MAX];     /* tool-state journal name  */
    uint32_t max_turns;                                  /* episode turn budget      */
    uint32_t max_tools;                                  /* episode tool-call budget */
    uint32_t episode_turns;                              /* turns per task episode   */
    uint32_t candidates_per_turn;                        /* candidate tool actions   */
    uint32_t train_tasks;                                /* training task count      */
    uint32_t held_out_tasks;                             /* held-out task count      */
    uint32_t eval_episodes;                              /* held-out eval episodes   */
    uint32_t grpo_steps;                                 /* tool-use GRPO steps      */
    uint32_t group_size;                                 /* rollouts per group       */
    uint32_t ppo_epochs;                                 /* clipped surrogate passes */
    uint32_t live_model_steps;                           /* wubu_rlvr_grpo_train steps */
    uint32_t catalog_size;                               /* seeded tool catalog size */
    uint32_t unsafe_probes;                              /* planted unsafe probes    */
    uint32_t constant_min;                               /* catalog constant floor   */
    uint32_t constant_max;                               /* catalog constant ceiling */
    double   lr;                                         /* policy learning rate     */
    double   beta;                                       /* KL regularisation weight */
    double   clip_eps;                                   /* PPO clipping epsilon     */
    double   advantage_eps;                              /* group-normalise epsilon  */
    double   grad_clip;                                  /* global gradient clip     */
    double   policy_temperature;                         /* planner logit scale      */
    double   interior_bound;                             /* Poincare boundary bound  */
    double   reward_criterion_weight;                    /* dense criterion weight   */
    double   reward_success_weight;                      /* sparse terminal weight   */
    double   reward_delay_weight;                        /* delayed backfill weight  */
    double   reward_penalty_weight;                      /* malformed/unsafe penalty */
    double   calibration_center;                         /* logistic centre          */
    double   calibration_scale;                          /* logistic scale           */
    double   decision_threshold;                         /* reward decision boundary */
    uint64_t seed;                                       /* deterministic RNG seed   */
    bool     journal_enabled;                            /* persist tool-state journal */
    bool     sync_on_write;                              /* fsync journal writes     */
} WuBuOsToolRlCfg;

/* ==========================================================================
 * Seeded tool catalog and exact-verifiable task description
 * ========================================================================== */

typedef struct {
    uint32_t id;
    char     name[WUBU_OS_TOOL_RL_NAME_MAX];
    char     expr[WUBU_OS_TOOL_RL_EXPR_MAX];
    int64_t  value;                                      /* verified by wubu_sym_eval */
    bool     verified;
} WuBuOsToolSpec;

typedef struct {
    WuBuOsToolSpec tools[WUBU_OS_TOOL_RL_MAX_CATALOG];
    uint32_t count;
    uint64_t seed;
} WuBuOsToolCatalog;

typedef struct {
    uint32_t tool_idx;                                   /* designated tool          */
    uint32_t slot;                                       /* KV slot                  */
    int64_t  expected;                                   /* exact expected value     */
    uint32_t n_candidates;
    uint32_t correct_candidate;
    uint32_t candidates[WUBU_OS_TOOL_RL_MAX_CANDIDATES];
    char     instruction[WUBU_OS_TOOL_RL_INSTR_MAX];     /* rendered task prompt     */
} WuBuOsToolRlTurnSpec;

typedef struct {
    uint32_t task_id;
    bool     held_out;
    uint32_t n_turns;
    WuBuOsToolRlTurnSpec turns[WUBU_OS_TOOL_RL_MAX_TURNS];
    int64_t  final_answer;                               /* exact sum of turn values */
} WuBuOsToolRlTask;

/* Canonical tool-call envelope: {"tool":"...","expr":"...","slot":N} */
typedef struct {
    char     tool[WUBU_OS_TOOL_RL_NAME_MAX];
    char     expr[WUBU_OS_TOOL_RL_EXPR_MAX];
    uint32_t slot;
} WuBuOsToolRlCall;

/* ==========================================================================
 * CM2 checklist rewards
 * ========================================================================== */

typedef enum {
    WUBU_OS_TOOL_RL_CRIT_SCHEMA     = 0,
    WUBU_OS_TOOL_RL_CRIT_SAFE       = 1,
    WUBU_OS_TOOL_RL_CRIT_TOOL       = 2,
    WUBU_OS_TOOL_RL_CRIT_VALUE      = 3,
    WUBU_OS_TOOL_RL_CRIT_KV_STORE   = 4,
    WUBU_OS_TOOL_RL_CRIT_KV_FETCH   = 5,
    WUBU_OS_TOOL_RL_CRIT_DEPENDENCY = 6,
    WUBU_OS_TOOL_RL_CRIT_TERMINAL   = 7
} WuBuOsToolRlCriterionKind;

typedef struct {
    uint32_t id;
    uint32_t kind;                                       /* criterion kind           */
    uint32_t turn;                                       /* 0-based turn             */
    char     name[WUBU_OS_TOOL_RL_NAME_MAX];
    bool     grounded;                                   /* explicit evidence bound  */
    bool     satisfied;                                  /* binary criterion result  */
    bool     delayed;                                    /* resolves after dependency */
    bool     backfilled;                                 /* reward backfilled        */
    uint32_t depends_on;                                 /* criterion id, 0 = none   */
    int64_t  evidence;                                   /* exact verifier evidence  */
    int64_t  expected;                                   /* exact expected value     */
    double   weight;
    double   reward;                                     /* weight if satisfied      */
} WuBuOsChecklistCriterion;

typedef struct {
    WuBuOsChecklistCriterion items[WUBU_OS_TOOL_RL_MAX_CRITERIA];
    uint32_t count;
    uint32_t delayed_total;
    uint32_t delayed_backfilled;
    double   dense_reward;
    double   max_reward;
    double   normalized;                                 /* dense / max in [0,1]     */
    double   probability;                                /* calibrated success prob  */
    bool     consistent;                                 /* reward == exact verifier */
} WuBuOsChecklist;

typedef struct {
    uint32_t turn;
    uint32_t action;                                     /* chosen candidate index   */
    uint32_t tool_idx;
    int64_t  expected;
    int64_t  verified_value;
    uint64_t kv_pos;
    uint64_t kv_store_checksum;
    uint64_t kv_fetch_checksum;
    double   behavior_prob;                              /* rollout policy prob      */
    bool     schema_valid;
    bool     safe;                                       /* kernel accepted          */
    bool     tool_match;
    bool     value_match;
    bool     kv_stored;
    bool     kv_fetched;
} WuBuOsToolRlStep;

typedef struct {
    uint32_t task_id;
    bool     held_out;
    uint32_t n_turns;
    WuBuOsToolRlStep steps[WUBU_OS_TOOL_RL_MAX_TURNS];
    uint32_t tools_used;
    uint32_t schema_failures;
    uint32_t unsafe_attempts;
    bool     budget_ok;
    bool     malformed;
    bool     success;                                    /* exact verifier outcome   */
    double   dense_reward;                               /* normalised dense reward  */
    double   probability;                                /* calibrated success prob  */
    double   final_value;
    WuBuOsChecklist checklist;
    uint64_t digest;
} WuBuOsToolRlTrajectory;

/* ==========================================================================
 * Planner policy and training telemetry
 *
 * The policy sees observable task evidence only.  Its feature vector has
 * WUBU_OS_TOOL_RL_FEATURES entries:
 *   [0] bias
 *   [1] candidate tool is named by the rendered turn instruction
 *   [2] candidate expression passes the exact evaluator
 *   [3] candidate expression length / WUBU_OS_TOOL_RL_EXPR_MAX
 *   [4] candidate expression operator density (operators / expression length)
 *   [5] candidate index / candidate count
 *   [6] turn index / turn count
 * The verifier answer key (`expected`, `correct_candidate`, `final_answer`) is
 * never read by the feature extractor or the policy.
 * ========================================================================== */

typedef struct {
    double   w[WUBU_OS_TOOL_RL_FEATURES];
    uint64_t updates;
    double   last_adv;
} WuBuOsToolRlPolicy;

typedef struct {
    uint32_t steps_completed;
    uint32_t tasks_used;
    uint32_t trajectories;
    double   reward_before;
    double   reward_after;
    double   reward_lift;
    double   mean_advantage_abs;
    double   mean_loss;
    double   max_bn2;
    int      finite;
} WuBuOsToolRlTrainStats;

typedef struct {
    uint64_t episodes;
    uint64_t malformed_trajectories;
    uint64_t held_out_episodes;
    uint64_t held_out_successes;
    uint64_t control_episodes;
    uint64_t control_successes;
    uint64_t unsafe_probes;
    uint64_t unsafe_rejected;
    uint64_t unsafe_accepted;
    uint64_t schema_checks;
    uint64_t schema_failures;
    uint64_t trajectory_digest;
    double   reward_auc;
    double   reward_brier;
    double   control_auc;
    double   control_brier;
    double   blended_auc;
    double   blended_brier;
    double   max_bn2;
} WuBuOsToolRlEvalReport;

typedef struct {
    uint64_t records_scanned;
    uint64_t committed_replayed;
    uint64_t rolled_back;
    uint64_t truncated_bytes;
    bool     torn_tail;
    bool     corrupt_prefix;
    bool     applied;
    uint8_t  state_sha256[WUBU_OS_TOOL_RL_SHA256_BYTES];
} WuBuOsToolRlRecoveryReport;

typedef struct {
    WuBuOsToolRlCfg    cfg;
    WuBuOS             os;
    WuBuOsToolCatalog  catalog;
    WuBuOsToolRlTask  *train_tasks;
    uint32_t           n_train_tasks;
    WuBuOsToolRlTask  *held_tasks;
    uint32_t           n_held_tasks;
    char               workspace_dir[WUBU_OS_TOOL_RL_PATH_MAX];
    char               journal_path[WUBU_OS_TOOL_RL_PATH_MAX +
                                    WUBU_OS_TOOL_RL_NAME_MAX + 32u];
    char               kv_dir[WUBU_KVFS_PAGER_PATH_MAX];
    int                journal_fd;
    uint64_t           journal_seq;
    uint64_t           journal_records;
    uint64_t           kv_tokens;
    uint32_t           kv_epoch;
    uint64_t           trajectory_digest;
    uint64_t           episodes;
    uint64_t           malformed_trajectories;
    uint64_t           unsafe_submitted;
    uint64_t           unsafe_rejected;
    uint64_t           unsafe_accepted;
    uint64_t           schema_checks;
    uint64_t           schema_failures;
    bool               ready;
} WuBuOsToolRlEnv;

/* ==========================================================================
 * Config / catalog / tasks / schema
 * ========================================================================== */

void wubu_os_tool_rl_default_cfg(WuBuOsToolRlCfg *cfg);
int  wubu_os_tool_rl_validate_cfg(const WuBuOsToolRlCfg *cfg);

int  wubu_os_tool_rl_catalog_build(const WuBuOsToolRlCfg *cfg,
                                   WuBuOsToolCatalog *out);
int  wubu_os_tool_rl_task_generate(const WuBuOsToolRlCfg *cfg,
                                   const WuBuOsToolCatalog *cat,
                                   uint64_t seed, uint32_t task_index,
                                   bool held_out, WuBuOsToolRlTask *out);
int  wubu_os_tool_rl_task_verify(const WuBuOsToolCatalog *cat,
                                 const WuBuOsToolRlTask *task);

int  wubu_os_tool_rl_schema_format(const WuBuOsToolRlCall *call,
                                   char *out, size_t cap, size_t *out_len);
int  wubu_os_tool_rl_schema_parse(const char *text, size_t len,
                                  WuBuOsToolRlCall *out);

/* ==========================================================================
 * Environment, rollouts and checklist rewards
 * ========================================================================== */

int  wubu_os_tool_rl_env_init(WuBuOsToolRlEnv *env, const WuBuOsToolRlCfg *cfg);
void wubu_os_tool_rl_env_destroy(WuBuOsToolRlEnv *env);

int  wubu_os_tool_rl_rollout(WuBuOsToolRlEnv *env, const WuBuOsToolRlTask *task,
                             const WuBuOsToolRlPolicy *policy,
                             uint64_t episode_seed,
                             WuBuOsToolRlTrajectory *out, bool journal);

int  wubu_os_tool_rl_checklist_build(const WuBuOsToolRlCfg *cfg,
                                     const WuBuOsToolCatalog *cat,
                                     const WuBuOsToolRlTask *task,
                                     const WuBuOsToolRlTrajectory *traj,
                                     WuBuOsChecklist *out);
int  wubu_os_tool_rl_checklist_backfill(WuBuOsChecklist *cl);
int  wubu_os_tool_rl_checklist_score(const WuBuOsToolRlCfg *cfg,
                                     WuBuOsChecklist *cl);
int  wubu_os_tool_rl_reward_verify(const WuBuOsToolRlCfg *cfg,
                                   const WuBuOsToolCatalog *cat,
                                   const WuBuOsToolRlTask *task,
                                   const WuBuOsToolRlTrajectory *traj,
                                   const WuBuOsChecklist *cl);

/* ==========================================================================
 * Planner policy + group-relative training/evaluation
 * ========================================================================== */

void wubu_os_tool_rl_policy_init(WuBuOsToolRlPolicy *p);
int  wubu_os_tool_rl_policy_probs(const WuBuOsToolRlCfg *cfg,
                                  const WuBuOsToolCatalog *cat,
                                  const WuBuOsToolRlTask *task, uint32_t turn,
                                  const WuBuOsToolRlPolicy *p, double *probs);
int  wubu_os_tool_rl_grpo_train(WuBuOsToolRlEnv *env,
                                WuBuOsToolRlPolicy *policy,
                                WuBuOsToolRlTrainStats *out);
int  wubu_os_tool_rl_evaluate(WuBuOsToolRlEnv *env,
                              const WuBuOsToolRlPolicy *policy,
                              WuBuOsToolRlEvalReport *out);
int  wubu_os_tool_rl_live_grpo_integration(const WuBuOsToolRlCfg *cfg,
                                           WuBuRlvrStats *out);

double wubu_os_tool_rl_roc_auc(const double *scores, const bool *labels, size_t n);
double wubu_os_tool_rl_brier(const double *scores, const bool *labels, size_t n);

/* ==========================================================================
 * Crash-safe journal + unsafe probe battery + boundary metric
 * ========================================================================== */

int  wubu_os_tool_rl_journal_recover(WuBuOsToolRlEnv *env,
                                     WuBuOsToolRlRecoveryReport *out);
int  wubu_os_tool_rl_state_digest(const WuBuOsToolRlEnv *env,
                                  uint8_t out[WUBU_OS_TOOL_RL_SHA256_BYTES]);
int  wubu_os_tool_rl_probe_unsafe(WuBuOsToolRlEnv *env, uint32_t probes,
                                  uint64_t *out_total, uint64_t *out_rejected,
                                  uint64_t *out_accepted);
double wubu_os_tool_rl_max_bn2(const WuBuOsToolRlEnv *env);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_TOOL_RL_H */