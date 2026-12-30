/*
 * wubu_arm3_self_teacher.h -- Arm-3 privileged self-teacher pilot primitives.
 *
 * C11 reference implementation for the Arm-3 design in
 * docs/TRAINING_DIVERSIFICATION_DESIGN.md (and the synthetic-data section 5
 * of docs/TRAINING_DISCOURSE_ABSORPTION.md):
 *   - privileged teacher-position scoring (oracle-better gate)
 *   - teacher-quality gate
 *   - real/synthetic token composition with a real-data floor
 *   - collapse detector for the synthetic fraction
 *   - compute-split ledger that decides whether distillation is favored
 *   - saved-rollout reuse versus canonical distillation selection
 *   - fail-closed executor argv builder for the existing wubu_fast CLI
 *
 * Every threshold and bound is supplied by the caller; no manifold constant
 * or hyperparameter is baked into the implementation.
 */
#ifndef WUBU_ARM3_SELF_TEACHER_H
#define WUBU_ARM3_SELF_TEACHER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WUBU_ARM3_MAX_ARGS 64u
#define WUBU_ARM3_MAX_ARG_LEN 256u

typedef enum {
    WUBU_ARM3_OK = 0,
    WUBU_ARM3_ERR_ARG = -1,
    WUBU_ARM3_ERR_NONFINITE = -2,
    WUBU_ARM3_ERR_FLOOR = -3,
    WUBU_ARM3_ERR_SYNTH_FRACTION = -4,
    WUBU_ARM3_ERR_COLLAPSE = -5,
    WUBU_ARM3_ERR_TEACHER_QUALITY = -6,
    WUBU_ARM3_ERR_COMPUTE_SPLIT = -7,
    WUBU_ARM3_ERR_BUFFER = -8,
    WUBU_ARM3_ERR_FORBIDDEN = -9
} WuBuArm3Status;

/* -------------------------------------------------------------------------- */
/* 1. Privileged teacher-position scoring                                     */
/* -------------------------------------------------------------------------- */

typedef struct {
    double student_nll;          /* student negative log-likelihood on oracle bytes */
    double teacher_nll;          /* privileged teacher NLL on the same oracle bytes */
    double teacher_gate_margin;  /* teacher must beat student by at least this margin */
} WuBuArm3PositionScore;

bool wubu_arm3_position_oracle_better(const WuBuArm3PositionScore *score);

int wubu_arm3_keep_oracle_better_positions(const WuBuArm3PositionScore *scores,
                                           size_t count,
                                           int32_t *out_indices,
                                           size_t out_cap,
                                           size_t *out_count);

typedef struct {
    size_t positions;
    size_t kept;
    double mean_student_nll;
    double mean_teacher_nll;
    double mean_improvement;
    double min_improvement;
    double min_keep_fraction;
    bool passed;
} WuBuArm3TeacherQuality;

int wubu_arm3_teacher_quality_gate(const WuBuArm3PositionScore *scores,
                                   size_t count,
                                   double min_improvement,
                                   double min_keep_fraction,
                                   WuBuArm3TeacherQuality *out);

/* -------------------------------------------------------------------------- */
/* 2. Real + teacher-sampled synthetic token composition                      */
/* -------------------------------------------------------------------------- */

typedef struct {
    size_t real_tokens;
    size_t synthetic_tokens;
    double real_floor;              /* minimum real-token fraction, [0,1] */
    double max_synthetic_fraction;  /* maximum synthetic-token fraction, [0,1] */
} WuBuArm3MixConfig;

typedef struct {
    size_t total_tokens;
    size_t effective_real;
    size_t effective_synthetic;
    double synthetic_fraction;
    bool floor_ok;
    bool fraction_ok;
    bool valid;
} WuBuArm3MixReport;

int wubu_arm3_compose_mix(const WuBuArm3MixConfig *cfg, WuBuArm3MixReport *out);

/* -------------------------------------------------------------------------- */
/* 3. Collapse detector on the synthetic fraction                             */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t ngram_order;               /* repeated-ngram order, >= 2 */
    size_t min_tokens;                  /* fewer tokens fails closed */
    double min_unique_bigram_ratio;     /* [0,1] */
    double max_repeated_ngram_ratio;    /* [0,1] */
    double min_byte_entropy;            /* bits */
} WuBuArm3CollapseConfig;

typedef struct {
    size_t tokens;
    double unique_bigram_ratio;
    double repeated_ngram_ratio;
    double byte_entropy;
    bool collapsed;
} WuBuArm3CollapseReport;

int wubu_arm3_collapse_detect(const uint8_t *data, size_t len,
                              const WuBuArm3CollapseConfig *cfg,
                              WuBuArm3CollapseReport *out);

/* -------------------------------------------------------------------------- */
/* 4. Compute-split ledger and distillation decision                          */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint64_t teacher_steps;
    uint64_t student_steps;
    double max_teacher_student_ratio;
    uint32_t teacher_reuse_count;
    bool teacher_quality_passed;
    bool collapse_ok;
    bool synthetic_mix_ok;
    uint64_t generation_calls;
    uint64_t rollout_reuse_calls;
    uint64_t rollout_reuse_inference_calls;
} WuBuArm3LedgerInput;

typedef struct {
    bool distillation_chosen;
    double teacher_student_ratio;
    uint32_t teacher_reuse_count;
    uint64_t generation_calls;
    uint64_t rollout_reuse_calls;
    uint64_t total_inference_calls;
    char reason[64];
} WuBuArm3Ledger;

int wubu_arm3_ledger_decide(const WuBuArm3LedgerInput *in, WuBuArm3Ledger *out);

/* -------------------------------------------------------------------------- */
/* 5. Saved-rollout reuse versus canonical distillation selection             */
/* -------------------------------------------------------------------------- */

typedef struct {
    double pass_rate;
    double mean_logp;
    uint8_t is_oracle;          /* 1 when the saved rollout matches the oracle */
} WuBuArm3Rollout;

typedef struct {
    size_t rows;
    size_t selected;
    size_t agreements;          /* reuse vs canonical selection agreement */
    size_t oracle_matches;      /* reuse selection matching saved oracle label */
    double accuracy;
    double canonical_accuracy;
    uint64_t extra_inference_calls;
    bool passed;
} WuBuArm3RolloutReuse;

int wubu_arm3_rollout_reuse_select(const WuBuArm3Rollout *rollouts,
                                   size_t count,
                                   double min_pass_rate,
                                   double min_mean_logp,
                                   uint8_t *out_selected,
                                   size_t out_cap,
                                   WuBuArm3RolloutReuse *out);

int wubu_arm3_canonical_distill_select(const WuBuArm3Rollout *rollouts,
                                       size_t count,
                                       double min_pass_rate,
                                       double min_mean_logp,
                                       uint8_t *out_selected,
                                       size_t out_cap,
                                       WuBuArm3RolloutReuse *out);

int wubu_arm3_rollout_reuse_gate(const WuBuArm3Rollout *rollouts,
                                 size_t count,
                                 double min_pass_rate,
                                 double min_mean_logp,
                                 double min_accuracy,
                                 WuBuArm3RolloutReuse *out);

/* -------------------------------------------------------------------------- */
/* 6. Executor argv builder for the existing wubu_fast CLI                    */
/* -------------------------------------------------------------------------- */

typedef struct {
    char storage[WUBU_ARM3_MAX_ARGS][WUBU_ARM3_MAX_ARG_LEN];
    char *argv[WUBU_ARM3_MAX_ARGS];
    size_t argc;
} WuBuArm3Argv;

typedef struct {
    const char *binary;
    const char *train_path;
    const char *val_path;
    const char *scale;
    const char *save_path;
    const char *resume_path;    /* optional */
    uint64_t seed;
    uint32_t steps;
    uint32_t batch;
    uint32_t workers;
    bool allow_resume;
} WuBuArm3TrainSpec;

int wubu_arm3_build_train_argv(const WuBuArm3TrainSpec *spec, WuBuArm3Argv *out);

#endif /* WUBU_ARM3_SELF_TEACHER_H */
