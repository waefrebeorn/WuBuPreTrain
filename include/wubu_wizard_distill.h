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

#ifdef __cplusplus
}
#endif

#endif /* WUBU_WIZARD_DISTILL_H */