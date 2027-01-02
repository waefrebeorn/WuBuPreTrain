/*
 * wubu_wizard_distill.h -- Merge-Once-Then-Distill Teacher-Shard Distillation.
 *
 * Deterministic C11 pipeline built on top of the existing primitives:
 *   - wubu_wizard_shard  (safetensors header/slice reader, BF16/F16 decode,
 *                         deterministic spectral projection into the ball)
 *   - wubu_plato_absorb  (Poincare geodesic distance / exp0 / log0, and
 *                         progressive geodesic grafting with replay guard)
 *   - wubu_model         (splitmix64 deterministic RNG, sequence logits)
 *   - wubu_rlvr          (GRPO group-normalised advantages)
 *
 * Recipe:
 *   1. absorb every donor teacher shard into the shared Poincare-ball student
 *      via geodesic grafting (wubu_absorb_graft_step);
 *   2. run on-policy logit distillation over student-generated samples, using
 *      the attached-teacher KL primitive (wubu_seq_distill_grad);
 *   3. blend the geodesic weight-space term and the logit KL term with
 *      configurable weights.
 *
 * A rollback path restores the pre-merge student weights bit-exactly whenever
 * held-out BPC regresses past the configured bound.
 *
 * Every shape, rank, seed, curvature, temperature, blend weight, schedule and
 * threshold is supplied by the caller through WuBuWizardDistillConfig; nothing
 * is hardcoded. Timeless naming: no version-coded symbols.
 */
#ifndef WUBU_WIZARD_DISTILL_H
#define WUBU_WIZARD_DISTILL_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"
#include "wubu_wizard_shard.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Teacher-logit blending strategy.  FLAT is the historic arithmetic mean;
 * TANGENT blends the log-mapped ball projections in the tangent space at the
 * origin; GEODESIC takes the exact Einstein midpoint on the Poincare ball and
 * maps back through log_0. */
typedef enum {
    WUBU_WIZARD_BLEND_FLAT = 0,
    WUBU_WIZARD_BLEND_TANGENT = 1,
    WUBU_WIZARD_BLEND_GEODESIC = 2
} WuBuWizardBlendMode;

/* How a teacher view supplies its logit tensor.  Any other value is rejected
 * (invalid modality) instead of being silently treated as logits. */
typedef enum {
    WUBU_WIZARD_MODALITY_LOGITS = 0,
    WUBU_WIZARD_MODALITY_PROBS = 1
} WuBuWizardTeacherModality;

typedef struct {
    const double *logits;    /* [vocab]; NULL => missing tensor (rejected)  */
    double        weight;    /* finite, > 0                                 */
    uint32_t      modality;  /* WuBuWizardTeacherModality                   */
} WuBuWizardTeacherLogit;

typedef struct {
    uint32_t mode;             /* WuBuWizardBlendMode                       */
    double   curvature;        /* > 0                                       */
    double   max_norm_ratio;   /* interior bound in (0,1)                   */
    double   temperature;      /* > 0; used for PROBS -> log-prob mapping   */
    double   eps;              /* numerical stability floor in (0,1)        */
    uint32_t normalize;        /* 1 => unit-sphere each teacher direction   */
} WuBuWizardLogitBlendConfig;

typedef struct {
    /* ---- model geometry (0 => preset default) ---- */
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t vocab_size;
    uint32_t ctx_len;

    /* ---- optional model overrides (applied only when has_* is nonzero) ---- */
    int      has_ball_vae_weight;
    double   ball_vae_weight;     /* >= 0; 0 disables the ball-VAE term          */

    /* ---- donor shard contract ---- */
    uint32_t donor_rows;          /* expected shard shape[0]                    */
    uint32_t donor_dim;           /* expected shard shape[1]                    */
    uint32_t power_iters;         /* randomized-SVD power iterations            */
    const char *donor_tensor;     /* tensor name inside each donor shard        */
    const char *const *donor_paths;
    size_t n_donors;              /* number of teacher shards to absorb         */

    /* ---- Poincare geometry ---- */
    double curvature;             /* >0; 0 => derive from student layer 0       */
    double max_norm_ratio;        /* interior bound on sqrt(c)*||x|| in (0,1)   */
    double eps;                   /* numerical stability floor (>0)             */

    /* ---- merge-once (geodesic grafting) ---- */
    size_t   graft_steps;         /* graft steps per donor shard                */
    double   graft_lr;            /* tangent-space graft step size              */
    double   graft_forget_tol;    /* replay anti-forgetting tolerance           */
    double   replay_fraction;     /* replay anchor fraction in (0,1]            */
    uint32_t graft_warmup_steps;  /* radius ramp steps (0 => full radius)       */

    /* ---- on-policy logit distillation ---- */
    size_t   distill_steps;
    uint32_t batch_size;          /* student-generated samples per step         */
    uint32_t rollout_len;         /* tokens generated on-policy per sample      */
    double   sample_temperature;  /* student rollout sampling temperature (>0)  */
    double   temperature;         /* distillation KL temperature (>0)           */
    double   kl_weight;           /* weight of the logit KL term                */
    double   geo_weight;          /* weight of the geodesic weight-space term   */
    double   adv_scale;           /* GRPO group-advantage gradient scale        */
    double   advantage_eps;       /* group-advantage normalisation epsilon      */
    double   lr_max;
    double   lr_min;
    double   weight_decay;
    double   grad_clip;
    double   adam_beta1;
    double   adam_beta2;
    double   adam_eps;
    size_t   warmup_steps;

    /* ---- multi-teacher geodesic logit blend ---- */
    uint32_t blend_mode;           /* WuBuWizardBlendMode                    */
    uint32_t blend_normalize;      /* 1 => unit-sphere teacher directions    */
    size_t   teacher_ensemble;     /* 0/1 => single teacher; >1 => ensemble  */
    double   blend_curvature;      /* 0 => derive from geometry curvature    */
    double   blend_max_norm_ratio; /* 0 => derive from max_norm_ratio        */
    double   blend_temperature;    /* 0 => derive from temperature           */

    /* ---- teacher reference (trained on the same corpus) ---- */
    uint32_t teacher_steps;
    uint32_t teacher_batch;
    double   teacher_lr;

    /* ---- corpus / evaluation ---- */
    size_t   corpus_bytes;        /* synthetic train corpus bytes when no file  */
    size_t   eval_tokens;         /* held-out tokens scanned for every metric   */
    size_t   eval_stride;         /* 0 => ctx_len (non-overlapping windows)     */
    size_t   probe_count;         /* prompts for continuation byte-accuracy     */
    uint32_t cont_len;            /* continuation bytes scored per probe        */
    size_t   sniff_items;         /* D10/D11/D12 probes per family              */
    const char *train_path;
    const char *val_path;

    /* ---- hard numeric gates (caller owned) ---- */
    double min_bpc_gain;
    double max_bpc_gap;
    double min_teacher_agreement;
    double min_cont_accuracy;
    double max_merge_bpc_delta;
    double bn2_max;
    double max_sniff_regress_pp;
    double rollback_bpc_tol;      /* regression bound that triggers rollback    */
    double distill_rollback_bpc_tol; /* post-merge distillation regression bound */

    /* ---- determinism + optional outputs ---- */
    uint64_t seed;
    const char *save_path;
    const char *report_path;
    const char *student_init_path; /* optional warm-start student checkpoint */
} WuBuWizardDistillConfig;

typedef struct {
    /* Shard fixtures / round-trip probes */
    bool     bf16_roundtrip_ok;
    bool     f16_roundtrip_ok;
    bool     wrong_shape_rejected;
    bool     nan_logit_rejected;
    bool     missing_shard_rejected;
    bool     poisoned_rollback_triggered;
    bool     poisoned_rollback_restored;
    uint64_t poisoned_rollback_bytes_differ;
    bool     planted_rollback_triggered;
    bool     planted_rollback_restored;
    uint64_t planted_rollback_bytes_differ;
    bool     planted_geo_absorption_exercised;
    bool     planted_pre_rollback_regressed;
} WuBuWizardDistillFixtures;

typedef struct {
    /* Held-out BPC curve. */
    double   base_bpc;            /* random-init base student                   */
    double   merge_bpc;           /* after merge-once, before distillation      */
    double   student_bpc;         /* after on-policy distillation               */
    double   teacher_bpc;         /* trained teacher reference                  */
    double   bpc_gain;            /* base_bpc - student_bpc                     */
    double   bpc_gap;             /* student_bpc - teacher_bpc                  */
    double   merge_bpc_delta;     /* merge_bpc - base_bpc                       */

    /* Output quality. */
    double   teacher_agreement;   /* student/teacher top-1 agreement in [0,1]   */
    double   cont_accuracy;       /* continuation byte accuracy in [0,1]        */
    size_t   eval_tokens;         /* held-out tokens actually scored            */
    size_t   eval_windows;

    /* Geometry + training. */
    double   max_bn2;
    double   mean_kl;
    double   geo_loss;
    double   final_train_loss;
    size_t   steps_run;
    size_t   donors_absorbed;
    size_t   graft_accepted;
    size_t   graft_rejected;
    uint64_t nan_inf_count;

    /* Teacher-logit blend telemetry. */
    size_t   teacher_ensemble;
    uint32_t blend_mode;
    uint32_t blend_normalize;

    /* Base-skill preservation (D10/D11/D12 sniff families), percent [0,100]. */
    double   sniff_before[3];
    double   sniff_after[3];
    double   sniff_max_regress_pp;

    /* Rollback telemetry. */
    bool     rollback_triggered;
    bool     rollback_restored;
    uint64_t rollback_bytes_differ;

    /* Distillation rollback telemetry (post-merge best-state protection). */
    bool     distill_rollback_triggered;
    bool     distill_rollback_restored;
    uint64_t distill_rollback_bytes_differ;
    double   distill_bpc_delta;   /* student_bpc - merge_bpc                    */
    double   distill_pre_rollback_bpc; /* student_bpc before any rollback       */

    WuBuWizardDistillFixtures fixtures;

    /* 0 when every hard gate passed; negative code otherwise. */
    int      status;
} WuBuWizardDistillReport;

/* Fill cfg with preset-driven defaults. Caller may override any field. */
void wubu_wizard_distill_default_cfg(WuBuWizardDistillConfig *cfg);

/* Build a WuBuConfig from the caller's geometry overrides. */
int  wubu_wizard_distill_config_to_model(const WuBuWizardDistillConfig *cfg,
                                         WuBuConfig *out);

/* Decode + spectrally project one donor shard into the Poincare ball.
 * Rejects missing files, wrong shapes and non-finite shard data.
 * ball_out must hold donor_rows * donor_dim doubles. */
int  wubu_wizard_distill_read_donor(const WuBuWizardDistillConfig *cfg,
                                    const char *path,
                                    double *ball_out, size_t ball_cap,
                                    size_t *out_count, double *out_max_bn2);

/* Geodesic-graft one projected donor ball into the shared student ball. */
int  wubu_wizard_distill_graft_donor(const WuBuWizardDistillConfig *cfg,
                                     double *student_ball, size_t n_rows,
                                     const double *donor_ball,
                                     size_t *accepted_out,
                                     size_t *rejected_out);

/* Temperature-scaled teacher/student logit KL. Returns a value >= 0 or -1
 * when any logit is non-finite (NaN teacher-logit rejection). */
double wubu_wizard_distill_logit_kl(const WuBuWizardDistillConfig *cfg,
                                    const double *student_logits,
                                    const double *teacher_logits,
                                    uint32_t vocab);

/* Blend teacher logits on the Poincare ball (or its tangent space) instead of
 * taking a flat average.  Fails closed (-1) on missing logit tensors, invalid
 * modalities, non-positive/non-finite weights, invalid configuration, or any
 * non-finite logit value.  out_logits must hold vocab doubles. */
int  wubu_wizard_distill_blend_logits(const WuBuWizardLogitBlendConfig *bcfg,
                                      const WuBuWizardTeacherLogit *teachers,
                                      size_t n_teachers,
                                      uint32_t vocab,
                                      double *out_logits);

/* Full merge-once-then-distill run with hard numeric gates. Returns 0 only
 * when every gate passes. */
int  wubu_wizard_distill_run(const WuBuWizardDistillConfig *cfg,
                             WuBuWizardDistillReport *report);

/* Train a deterministic reference teacher (same recipe the run uses) and
 * export its embedding rows [donor_rows x d_model] as a donor safetensors
 * shard. donor_index varies the teacher seed for multi-donor shards. */
int  wubu_wizard_distill_export_teacher_shard(const char *path,
                                              const WuBuWizardDistillConfig *cfg,
                                              uint32_t donor_index,
                                              WuBuShardDtype dtype);

/* Write the JSON gate report (schema wubu.wizard_distill.report/1). */
int  wubu_wizard_distill_write_report(const WuBuWizardDistillConfig *cfg,
                                      const WuBuWizardDistillReport *report,
                                      const char *path);

/* ======================================================================== *
 * Privileged self-teacher + environment-calibrated on-policy distillation.
 *
 * A frozen copy of the current policy scores the student's own rollout while
 * conditioning on privileged feedback (environment oracle) that the student
 * forward pass never sees.  Each accepted trajectory's distillation weight is
 * scaled by a measured outcome advantage (byte-match environment score), not
 * by the likelihood shift induced by the privileged context.  Trajectories
 * that hit the token budget (truncated) or that carry no outcome bytes
 * (reasoning-only) are rejected before entering the distillation batch.
 *
 * All geometry, schedule, weight and gate values come from the caller-owned
 * WuBuWizardSelfTeacherConfig; nothing is hardcoded.
 * ======================================================================== */

typedef enum {
    WUBU_WIZARD_TRAJECTORY_ACCEPTED = 0,
    WUBU_WIZARD_TRAJECTORY_TRUNCATED = 1,
    WUBU_WIZARD_TRAJECTORY_REASONING_ONLY = 2,
    WUBU_WIZARD_TRAJECTORY_INVALID = 3
} WuBuWizardTrajectoryVerdict;

typedef enum {
    WUBU_WIZARD_FEEDBACK_ISOLATED = 0,
    WUBU_WIZARD_FEEDBACK_LEAK_OVERLAP = 1,
    WUBU_WIZARD_FEEDBACK_LEAK_CONTENT = 2
} WuBuWizardFeedbackIsolation;

typedef struct {
    /* ---- model geometry (0 => preset default) ---- */
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t vocab_size;
    uint32_t ctx_len;

    /* ---- corpus / held-out evaluation ---- */
    size_t   corpus_bytes;
    size_t   eval_tokens;
    size_t   eval_stride;
    const char *train_path;
    const char *val_path;

    /* ---- privileged self-teacher loop ---- */
    size_t   ce_warmup_steps;       /* plain CE warmup before self-teacher loop  */
    size_t   lr_warmup_steps;       /* LR warmup over the self-teacher steps     */
    size_t   distill_steps;         /* privileged self-teacher KL steps          */
    uint32_t batch_size;            /* rollouts sampled per step                 */
    uint32_t max_trajectory_tokens; /* cap; hitting it without terminator rejects */
    uint32_t min_outcome_tokens;    /* answer bytes required before terminator   */
    uint32_t feedback_tokens;       /* privileged feedback span (teacher only)   */
    uint8_t  outcome_terminator;    /* byte that closes a complete answer        */
    uint8_t  privileged_marker;     /* teacher-view prefix marker (never student)*/

    /* ---- optimization ---- */
    double   sample_temperature;
    double   temperature;
    double   warmup_lr;             /* CE warmup LR (0 => lr_max)               */
    double   lr_max;
    double   lr_min;
    double   weight_decay;
    double   grad_clip;
    double   adam_beta1;
    double   adam_beta2;
    double   adam_eps;
    double   advantage_eps;
    double   outcome_weight_base;
    double   outcome_weight_scale;
    double   outcome_weight_min;
    double   outcome_weight_max;
    double   teacher_gate_margin;   /* required oracle-NLL gain to distill a position */
    uint32_t teacher_gate_compatibility; /* also require KL grad compatible with oracle CE */
    uint32_t distill_empty_step_noop;    /* skip student update when no target was kept    */
    uint32_t teacher_target_oracle;      /* gated positions use a hard oracle-byte target  */
    double   oracle_target_gap;          /* oracle-vs-zero logit gap at temperature 1     */
    uint32_t consensus_samples;     /* k tutor rollouts per question; <2 => gate off */
    double   consensus_threshold;   /* required modal answer fraction in (0,1]      */
    bool     drift_control;         /* measure the matched zero-kept control run  */

    /* ---- privileged teacher adaptation (0 steps => disabled) ---- */
    /* Before each self-teacher step the frozen teacher copy is trained on the
     * oracle continuation under the privileged view, regularized toward the
     * frozen student snapshot, then kept only when its privileged oracle NLL
     * improves.  teacher_adapt_steps = 0 keeps the legacy code path exactly. */
    uint32_t teacher_adapt_steps;    /* adaptation updates per self-teacher step  */
    double   teacher_adapt_lr;       /* adaptation step size (> 0 when enabled)   */
    double   teacher_adapt_kl_weight;/* proximity KL weight toward frozen student */

    /* ---- geometry (caller supplied) ---- */
    double   curvature;
    double   max_norm_ratio;
    double   eps;

    /* ---- hard numeric gates ---- */
    double   min_bpc_gain;
    double   bn2_max;

    /* ---- determinism + optional outputs ---- */
    uint64_t seed;
    const char *save_path;
    const char *report_path;
} WuBuWizardSelfTeacherConfig;

typedef struct {
    double   initial_bpc;            /* random-init student                     */
    double   baseline_bpc;           /* after warmup, before self-teacher       */
    double   student_bpc;            /* after privileged self-teacher           */
    double   bpc_gain;               /* baseline_bpc - student_bpc              */
    /* Matched zero-kept control: identical warmup and optimizer schedule with
     * the teacher gate suppressed (kept == 0), so every target row is the
     * student's own distribution (mean KL 0).  It isolates the non-distillation
     * drift (AdamW weight decay + the curvature regularizer inside the
     * distillation gradient) from the gate-distillation contribution:
     *   drift_gain   = baseline_bpc - control_bpc
     *   distill_gain = control_bpc  - student_bpc
     *   bpc_gain     = drift_gain + distill_gain                              */
    double   control_bpc;            /* zero-kept control student BPC           */
    double   drift_gain;             /* baseline_bpc - control_bpc              */
    double   distill_gain;           /* control_bpc - student_bpc               */
    bool     drift_control_ran;      /* zero-kept control actually measured     */
    double   mean_kl;                /* mean weighted teacher/student KL        */
    double   max_bn2;
    size_t   steps_run;
    size_t   trajectories_total;
    size_t   trajectories_accepted;
    size_t   truncated_rejected;
    size_t   reasoning_only_rejected;
    double   outcome_score_mean;
    double   outcome_advantage_mean;
    double   outcome_advantage_min;
    double   outcome_advantage_max;
    double   outcome_weight_mean;
    double   outcome_weight_min;
    double   outcome_weight_max;
    /* Mean natural-log NLL of the oracle next byte over the distilled answer
     * positions, under the student's own logits and under the privileged
     * teacher's logits.  teacher_oracle_nll >= student_oracle_nll means the
     * privileged view is not a better teacher for this checkpoint. */
    double   student_oracle_nll;
    double   teacher_oracle_nll;
    size_t   oracle_nll_positions;
    /* Teacher-quality gate: answer positions where the privileged teacher's
     * oracle-byte NLL beat the student's by at least teacher_gate_margin are
     * distilled; the rest keep the student's own distribution (zero KL pull). */
    size_t   teacher_gate_positions_kept;
    size_t   teacher_gate_positions_skipped;
    /* Empty-step fail-closed accounting: optimizer steps skipped because no
     * teacher target position was kept (distill_empty_step_noop enabled). */
    size_t   distill_steps_skipped_empty;
    /* Consensus gate: k independent tutor rollouts from the privileged view
     * must agree on the modal answer before a question is distilled. */
    size_t   consensus_questions_total;
    size_t   consensus_questions_passed;
    size_t   consensus_questions_rejected;
    size_t   consensus_positions_passed;
    size_t   consensus_positions_rejected;
    /* Privileged teacher adaptation telemetry (teacher_adapt_steps > 0). */
    bool     teacher_adapt_ran;
    size_t   teacher_adapt_calls;               /* adaptation calls attempted  */
    size_t   teacher_adapt_calls_accepted;      /* calls kept (NLL improved)   */
    size_t   teacher_adapt_updates_attempted;   /* gradient updates attempted  */
    size_t   teacher_adapt_updates_accepted;    /* gradient updates kept       */
    size_t   teacher_adapt_updates_rejected;    /* gradient updates rolled back */
    double   teacher_adapt_nll_before;          /* mean pre-adaptation oracle NLL */
    double   teacher_adapt_nll_after;           /* mean post-adaptation oracle NLL */
    uint64_t feedback_leak_count;
    bool     feedback_isolated;
    uint64_t student_view_digest;
    uint64_t teacher_view_digest;
    uint64_t nan_inf_count;
    int      status;
} WuBuWizardSelfTeacherReport;

void wubu_wizard_self_teacher_default_cfg(WuBuWizardSelfTeacherConfig *cfg);

/* Build the student-visible view (prompt only) and the privileged teacher view
 * (marker + feedback + prompt).  Reports WUBU_WIZARD_FEEDBACK_LEAK_OVERLAP if
 * the two output buffers overlap and WUBU_WIZARD_FEEDBACK_LEAK_CONTENT if the
 * marker/feedback leaks into the student-visible bytes. */
int  wubu_wizard_self_teacher_build_views(
    const WuBuWizardSelfTeacherConfig *cfg,
    const uint8_t *prompt, size_t prompt_len,
    const uint8_t *feedback, size_t feedback_len,
    uint8_t *student_view, size_t student_cap, size_t *out_student_len,
    uint8_t *teacher_view, size_t teacher_cap, size_t *out_teacher_len,
    uint64_t *out_student_digest, uint64_t *out_teacher_digest,
    WuBuWizardFeedbackIsolation *out_isolation);

/* Classify one student trajectory.  Truncated (length cap) and reasoning-only
 * (no outcome bytes before the terminator) trajectories are rejected. */
WuBuWizardTrajectoryVerdict
wubu_wizard_self_teacher_classify_trajectory(
    const WuBuWizardSelfTeacherConfig *cfg,
    const uint8_t *trajectory, size_t len, bool hit_length_cap);

/* Environment outcome score in [-1, 1] from byte accuracy against the oracle. */
double wubu_wizard_self_teacher_outcome_score(const uint8_t *trajectory,
                                              size_t len,
                                              const uint8_t *oracle,
                                              size_t oracle_len);

/* Distillation weight from the measured outcome advantage (clamped). */
int  wubu_wizard_self_teacher_outcome_weight(
    const WuBuWizardSelfTeacherConfig *cfg,
    double advantage, double *out_weight);

/* Teacher-quality gate for one answer position.  Returns true only when the
 * privileged teacher's oracle-byte NLL beats the student's by at least
 * cfg->teacher_gate_margin.  Non-finite inputs are rejected (false). */
bool wubu_wizard_self_teacher_gate_position(
    const WuBuWizardSelfTeacherConfig *cfg,
    double student_nll, double teacher_nll);

/* Target-compatibility gate for one answer position.  The student update is
 * the temperature-scaled KL gradient (q - p) over the full vocabulary.  This
 * returns true only when that gradient has a positive inner product with the
 * oracle-byte cross-entropy gradient (q - e_y), i.e. when one gradient step
 * toward the teacher cannot increase the student's oracle-byte loss.  Any
 * non-finite input fails closed (false). */
bool wubu_wizard_self_teacher_target_compatible(
    const float *student_logits, const float *teacher_logits,
    uint32_t vocab_size, uint8_t oracle_byte, double temperature);

/* Hard oracle target for a gated answer position.  Writes a one-hot teacher
 * distribution centred on the oracle byte into `row` (a [vocab_size] logit
 * vector) so the distillation gradient is the oracle-byte cross-entropy
 * gradient instead of the privileged teacher's off-support full distribution.
 * The peak is `logit_gap * temperature` so the target stays one-hot after the
 * temperature-scaled softmax.  `logit_gap` is caller-configured (no hardcoded
 * hyperparameter).  Fails closed (false) on invalid input, including a
 * temperature so small that the peak underflows to a zero float. */
bool wubu_wizard_self_teacher_oracle_target_row(
    float *row, uint32_t vocab_size, uint8_t oracle_byte, double temperature,
    double logit_gap);

/* Consensus gate over k sampled tutor answers.  A question passes when its
 * modal answer group covers at least consensus_threshold * consensus_samples
 * and at least two rollouts agree.  consensus_samples <= 1 disables the gate
 * (returns true).  answer_lens[i] == 0 marks an invalid/abstaining rollout.
 * Invalid configuration or non-finite thresholds fail closed (false). */
bool wubu_wizard_self_teacher_consensus_gate(
    const WuBuWizardSelfTeacherConfig *cfg,
    const uint8_t *const *answers, const size_t *answer_lens,
    size_t n_answers, size_t *out_modal);

/* Acceptance accounting for one privileged teacher-adaptation call. */
typedef struct {
    size_t   attempted_updates;   /* gradient updates attempted               */
    size_t   accepted_updates;    /* gradient updates kept                    */
    size_t   rejected_updates;    /* gradient updates rolled back             */
    double   nll_before;          /* privileged oracle NLL before adaptation  */
    double   nll_after;           /* privileged oracle NLL after adaptation   */
    bool     accepted;            /* false => snapshot restored               */
} WuBuWizardTeacherAdaptReport;

/* Adapt a frozen-copy privileged teacher for one self-teacher step.
 *
 * Samples `n_samples` prompt/oracle pairs from `corpus`, builds the privileged
 * teacher view [marker][feedback][prompt][oracle], and runs
 * cfg->teacher_adapt_steps gradient updates on `teacher` only:
 *     loss = CE(teacher, oracle continuation)
 *          + teacher_adapt_kl_weight * KL(frozen_student || teacher)
 * The frozen student snapshot is never written to.  The adaptation RNG stream
 * is owned by the caller (`rng_state`) so it cannot perturb student rollout or
 * consensus randomness.
 *
 * Fail closed: the teacher is snapshotted before the updates.  When the
 * privileged oracle NLL does not strictly improve, any value is non-finite, or
 * the interior-ball bound (bn2_max) is violated, the snapshot is restored and
 * report->accepted is false.  `teacher_adapt_steps == 0` is a no-op.
 *
 * `prompt_len` + `oracle_len` + 1 + feedback_tokens must fit in ctx_len.
 * Returns 0 on success (acceptance is reported, not a return code), -1 on
 * invalid configuration or allocation/forward failure. */
int  wubu_wizard_teacher_adapt(const WuBuWizardSelfTeacherConfig *cfg,
                               WuBuModel *teacher,
                               const WuBuModel *frozen_student,
                               const uint8_t *corpus, size_t corpus_len,
                               size_t prompt_len, size_t oracle_len,
                               size_t n_samples,
                               uint64_t *rng_state,
                               WuBuWizardTeacherAdaptReport *report);

/* Full privileged self-teacher run with hard numeric gates.  Returns 0 only
 * when every gate passes (including zero feedback leakage). */
int  wubu_wizard_self_teacher_run(const WuBuWizardSelfTeacherConfig *cfg,
                                  WuBuWizardSelfTeacherReport *report);

/* Write the JSON report (schema wubu.wizard_self_teacher.report/1). */
int  wubu_wizard_self_teacher_write_report(
    const WuBuWizardSelfTeacherConfig *cfg,
    const WuBuWizardSelfTeacherReport *report,
    const char *path);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_WIZARD_DISTILL_H */