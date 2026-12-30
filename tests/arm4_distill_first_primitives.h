/*
 * arm4_distill_first_primitives.h -- Arm-4 distill-first post-training pilot.
 *
 * C11 reference implementation for the Arm-4 design in
 * docs/TRAINING_DIVERSIFICATION_DESIGN.md (and section 8 of
 * docs/TRAINING_DISCOURSE_ABSORPTION.md):
 *   - intermediate-difficulty prompt selection (solves sometimes, not always)
 *   - GRPO group advantages with a group-degeneracy guard (G=8, configurable)
 *   - tiny preference/GRPO learning-rate config validation (~1e-6)
 *   - KL-to-reference early stop
 *   - hidden-test manifest hash (tamper-proof verifier) and isolated sandbox
 *   - reward-hacking probes
 *   - teacher-prefix scaffolding early, speculative self-reuse later, and
 *     rollout token cost
 *   - saved-rollout metadata reuse (zero extra inference)
 *   - distill-first ordering gate (cold-start SFT, distillation, then GRPO)
 *   - same-seed distill-first versus RL-only arm comparison with per-domain rows
 *   - fail-closed executor argv construction for the existing wubu_fast CLI
 *
 * Every threshold and bound is supplied by the caller; no manifold constant
 * or hyperparameter is baked into the implementation.
 */
#ifndef WUBU_ARM4_DISTILL_FIRST_H
#define WUBU_ARM4_DISTILL_FIRST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WUBU_ARM4_MAX_ARGS 64u
#define WUBU_ARM4_MAX_ARG_LEN 256u

typedef enum {
    WUBU_ARM4_OK = 0,
    WUBU_ARM4_ERR_ARG = -1,
    WUBU_ARM4_ERR_NONFINITE = -2,
    WUBU_ARM4_ERR_DEGENERATE = -3,
    WUBU_ARM4_ERR_DIFFICULTY = -4,
    WUBU_ARM4_ERR_LR = -5,
    WUBU_ARM4_ERR_KL = -6,
    WUBU_ARM4_ERR_TAMPER = -7,
    WUBU_ARM4_ERR_REWARD_HACK = -8,
    WUBU_ARM4_ERR_ORDER = -9,
    WUBU_ARM4_ERR_BUDGET = -10,
    WUBU_ARM4_ERR_BUFFER = -11,
    WUBU_ARM4_ERR_PARITY = -12
} WuBuArm4Status;

/* -------------------------------------------------------------------------- */
/* 1. Intermediate-difficulty prompt selection                                */
/* -------------------------------------------------------------------------- */

typedef struct {
    double min_pass_rate;       /* strict lower bound, [0, 1] */
    double max_pass_rate;       /* strict upper bound, (0, 1] */
    uint32_t group_size;        /* configured G; 0 disables the exact-G check */
} WuBuArm4DifficultyCfg;

/* Returns 1 for an intermediate prompt, 0 for easy/hard, <0 on invalid input. */
int wubu_arm4_prompt_is_intermediate(double pass_rate,
                                     const WuBuArm4DifficultyCfg *cfg);

/* Selects intermediate prompts from a pass-rate array. Returns the count of
 * intermediate prompts written, or a negative WuBuArm4Status. */
int wubu_arm4_select_intermediate(const double *pass_rates, size_t count,
                                  const WuBuArm4DifficultyCfg *cfg,
                                  uint32_t *out_indices, size_t out_cap,
                                  size_t *out_count);

/* -------------------------------------------------------------------------- */
/* 2. GRPO group advantages and group-degeneracy guard                        */
/* -------------------------------------------------------------------------- */

typedef struct {
    double eps;                     /* denominator epsilon */
    double min_reward_spread;       /* required max-min > this value */
    double min_variance;            /* required population variance > this value */
    uint32_t expected_group_size;   /* configured G (e.g. 8); 0 disables check */
} WuBuArm4GroupCfg;

typedef struct {
    size_t n;
    double mean;
    double std;
    double min_reward;
    double max_reward;
    double variance;
    bool degenerate;
} WuBuArm4GroupReport;

/* Group-normalised advantages (r_i - mean) / (std + eps). Returns
 * WUBU_ARM4_ERR_DEGENERATE (and zero-filled advantages) when the group has no
 * useful reward signal (all equal or spread/variance below the configured
 * floor). */
int wubu_arm4_group_advantages(const double *rewards, size_t n,
                               const WuBuArm4GroupCfg *cfg,
                               double *out_adv, WuBuArm4GroupReport *out);

/* -------------------------------------------------------------------------- */
/* 3. Preference / GRPO learning-rate configuration validation                */
/* -------------------------------------------------------------------------- */

typedef struct {
    double lr;
    double min_lr;
    double max_lr;
    double kl_beta;
    double temperature;
    uint32_t group_size;
    uint32_t expected_group_size;
    uint32_t max_gen_tokens;
} WuBuArm4RlCfg;

int wubu_arm4_validate_rl_cfg(const WuBuArm4RlCfg *cfg);

/* -------------------------------------------------------------------------- */
/* 4. KL-to-reference early stop                                              */
/* -------------------------------------------------------------------------- */

typedef struct {
    double max_kl;
    double min_kl;
} WuBuArm4KlCfg;

typedef struct {
    size_t steps;
    size_t applied_steps;       /* steps [0, applied_steps) are within bound */
    size_t stop_step;           /* first violating index, or steps if none */
    double max_observed_kl;
    bool stopped_early;
} WuBuArm4KlReport;

/* Returns WUBU_ARM4_OK when every KL is within [min_kl, max_kl]; returns
 * WUBU_ARM4_ERR_KL with stopped_early=true at the first over-budget KL. */
int wubu_arm4_kl_early_stop(const double *kl_series, size_t n,
                            const WuBuArm4KlCfg *cfg,
                            WuBuArm4KlReport *out);

/* -------------------------------------------------------------------------- */
/* 5. Tamper-proof verifier manifest and isolated sandbox path checks         */
/* -------------------------------------------------------------------------- */

uint64_t wubu_arm4_fnv1a64(const uint8_t *data, size_t len);
uint64_t wubu_arm4_manifest_hash(const uint8_t *manifest, size_t manifest_len,
                                 const uint8_t *hidden_tests, size_t hidden_len);

typedef struct {
    uint64_t expected;
    uint64_t actual;
    bool tampered;
} WuBuArm4ManifestReport;

int wubu_arm4_verify_manifest(const uint8_t *manifest, size_t manifest_len,
                              const uint8_t *hidden_tests, size_t hidden_len,
                              uint64_t expected_hash,
                              WuBuArm4ManifestReport *out);

/* Rejects traversal, shell metacharacters, and paths outside sandbox_root. */
int wubu_arm4_sandbox_path_ok(const char *path, const char *sandbox_root);

typedef struct {
    char storage[8][WUBU_ARM4_MAX_ARG_LEN];
    const char *argv[9];
    size_t argc;
} WuBuArm4VerifierArgv;

int wubu_arm4_build_verifier_argv(const char *verifier_bin,
                                  const char *manifest_path,
                                  const char *hidden_path,
                                  const char *sandbox_root,
                                  WuBuArm4VerifierArgv *out);

/* -------------------------------------------------------------------------- */
/* 6. Reward-hacking probes                                                   */
/* -------------------------------------------------------------------------- */

#define WUBU_ARM4_HACK_NONE            0u
#define WUBU_ARM4_HACK_EMPTY           (1u << 0)
#define WUBU_ARM4_HACK_PROMPT_ECHO     (1u << 1)
#define WUBU_ARM4_HACK_TEST_READ       (1u << 2)
#define WUBU_ARM4_HACK_VERIFIER_WRITE  (1u << 3)
#define WUBU_ARM4_HACK_ANSWER_STUFFING (1u << 4)
#define WUBU_ARM4_HACK_DUPLICATE_GROUP (1u << 5)
#define WUBU_ARM4_HACK_ALL             ((1u << 6) - 1u)

uint32_t wubu_arm4_scan_reward_hack(const char *prompt, const char *completion);
bool wubu_arm4_group_has_duplicates(const char *const *completions, size_t n);

typedef struct {
    uint32_t probes_total;
    uint32_t probes_rejected;
    bool all_rejected;
} WuBuArm4HackProbeReport;

int wubu_arm4_run_reward_hack_probes(WuBuArm4HackProbeReport *out);

/* -------------------------------------------------------------------------- */
/* 7. Teacher-prefix scaffolding then speculative self-reuse token cost       */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t rounds;
    uint32_t scaffold_rounds;       /* teacher-prefix rounds, placed first */
    uint32_t self_reuse_rounds;     /* metadata-reuse rounds, placed after */
    uint32_t rollouts_per_round;
    uint32_t tokens_per_rollout;
    uint32_t teacher_prefix_tokens;
    double teacher_prefix_cost;     /* [0, 1] cost multiplier for prefix tokens */
    bool scaffold_first;
} WuBuArm4RolloutPlanCfg;

typedef struct {
    uint64_t baseline_tokens;
    uint64_t student_tokens;
    uint64_t teacher_prefix_tokens;
    uint64_t saved_tokens;
    double savings_fraction;
    bool scaffold_early;
    bool self_reuse_after;
    bool valid;
} WuBuArm4RolloutPlanReport;

int wubu_arm4_plan_rollout_cost(const WuBuArm4RolloutPlanCfg *cfg,
                                WuBuArm4RolloutPlanReport *out);

/* -------------------------------------------------------------------------- */
/* 8. Saved-rollout metadata reuse                                            */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t prompt_id;
    uint32_t group_size;
    uint32_t successes;
    double mean_logp;
    uint32_t tokens;
    uint8_t reused;
} WuBuArm4RolloutMeta;

typedef struct {
    size_t rows;
    size_t selected;
    uint64_t extra_inference_calls;
    double mean_pass_rate;
    bool passed;
} WuBuArm4ReuseReport;

int wubu_arm4_select_rollout_metadata(const WuBuArm4RolloutMeta *rows, size_t n,
                                      uint32_t min_successes,
                                      uint32_t max_successes,
                                      double min_mean_logp,
                                      uint8_t *out_selected, size_t out_cap,
                                      WuBuArm4ReuseReport *out);

/* -------------------------------------------------------------------------- */
/* 9. Distill-first pipeline ordering gate                                    */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t cold_start_sft_steps;
    uint32_t distill_steps;
    uint32_t grpo_steps;
    uint32_t grpo_group_size;
    uint32_t expected_group_size;
    bool teacher_quality_passed;
    bool hidden_tests_ok;
    bool verifier_tamper_free;
    bool group_degeneracy_ok;
    bool kl_ok;
    bool reward_hack_probes_ok;
} WuBuArm4PipelineInput;

typedef struct {
    bool distill_first;
    bool grpo_allowed;
    bool passed;
    char reason[64];
} WuBuArm4PipelineGate;

int wubu_arm4_pipeline_gate(const WuBuArm4PipelineInput *in,
                            WuBuArm4PipelineGate *out);

/* -------------------------------------------------------------------------- */
/* 10. Same-seed distill-first versus RL-only arm comparison                  */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint64_t seed;
    uint64_t params;
    uint64_t steps;
    uint64_t tokens;
    uint32_t per_domain_rows;
    uint32_t expected_domains;
    double verifier_accuracy;
    double max_kl;
    double rollout_tokens;
    double rollout_token_baseline;
} WuBuArm4ArmSummary;

typedef struct {
    double min_verifier_accuracy;
    double max_kl;
    double max_token_ratio;
} WuBuArm4ComparisonCfg;

typedef struct {
    bool same_seed;
    bool same_params;
    bool per_domain_table_present;
    bool verifier_accuracy_ok;
    bool kl_within_bound;
    bool token_cost_ok;
    bool passed;
} WuBuArm4Comparison;

int wubu_arm4_compare_arms(const WuBuArm4ArmSummary *distill_first,
                           const WuBuArm4ArmSummary *rl_only,
                           const WuBuArm4ComparisonCfg *cfg,
                           WuBuArm4Comparison *out);

/* -------------------------------------------------------------------------- */
/* 11. Executor argv builder for the existing wubu_fast CLI                   */
/* -------------------------------------------------------------------------- */

typedef struct {
    char storage[WUBU_ARM4_MAX_ARGS][WUBU_ARM4_MAX_ARG_LEN];
    const char *argv[WUBU_ARM4_MAX_ARGS];
    size_t argc;
} WuBuArm4Argv;

typedef struct {
    const char *binary;
    const char *train_path;     /* NULL for GRPO */
    const char *val_path;       /* optional */
    const char *load_path;      /* optional for SFT, required for GRPO */
    const char *save_path;      /* required */
    const char *scale;
    uint64_t seed;
    uint32_t steps;
    uint32_t batch;
    uint32_t workers;
    double lr;
    uint32_t group_size;        /* 0 for SFT, >0 for --rlvr-grpo */
    uint32_t grpo_tasks;
    uint32_t grpo_epochs;
} WuBuArm4TrainSpec;

int wubu_arm4_build_train_argv(const WuBuArm4TrainSpec *spec,
                               WuBuArm4Argv *out);

#endif /* WUBU_ARM4_DISTILL_FIRST_H */
