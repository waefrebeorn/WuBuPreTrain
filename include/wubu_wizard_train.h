/*
 * wubu_wizard_train.h -- Wizard-Native Distillation Training Loop.
 *
 * Loads a teacher safetensors shard through the wizard shard loader, projects
 * the teacher tensor into the interior Poincare ball of a student through
 * Plato's Key mother-seed projector, then distils a deterministic tiny
 * synthetic teacher into the student and validates every numeric gate.
 *
 * Every geometry parameter, learning rate, threshold, and tensor selection is
 * supplied by the caller via WuBuWizardTrainConfig; nothing is hardcoded.
 */
#ifndef WUBU_WIZARD_TRAIN_H
#define WUBU_WIZARD_TRAIN_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"
#include "wubu_wizard_shard.h"

/* Length of a lowercase SHA-256 hex digest (without the NUL terminator). */
#define WUBU_WIZARD_DIGEST_HEX_CHARS 64u

typedef struct {
    /* Inputs / outputs. All optional except teacher_path for a wizard run. */
    const char *teacher_path;    /* safetensors teacher shard */
    const char *teacher_tensor;  /* tensor name inside the shard */
    const char *train_path;      /* optional training corpus */
    const char *val_path;        /* optional held-out corpus */
    const char *warm_start_path; /* optional student checkpoint to warm-start */
    const char *save_path;       /* distilled student checkpoint output */

    /* Student geometry overrides (0 => preset/default). */
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t vocab_size;
    uint32_t ctx_len;
    uint32_t teacher_dim;        /* >0: width of synthesized teacher tensor */

    /* Loop schedule. */
    size_t   steps;
    uint32_t batch_size;
    uint32_t teacher_steps;
    size_t   warmup_steps;
    uint64_t seed;

    /* Optimizer. */
    double   lr_max;
    double   lr_min;
    double   weight_decay;
    double   grad_clip;
    double   adam_beta1;
    double   adam_beta2;
    double   adam_eps;

    /* Poincare geometry (all caller supplied; curvature 0 => derive from cfg). */
    double   curvature;
    double   max_norm_ratio;
    double   eps;

    /* Absorption. */
    uint32_t power_iters;
    uint32_t max_rows;
    uint32_t target_row_offset;
    double   absorb_graft_alpha; /* blend weight for absorbed rows in [0,1] */

    /* Distillation. */
    double   temperature;
    double   alpha_kl;
    double   alpha_repr;

    /* Alignment probe count (held-out windows). */
    size_t   probe_count;

    /* Hard numeric gates. */
    double   min_bpc_gain;
    double   min_retention_bpc_gain; /* absorbed_bpc - student_bpc floor */
    double   min_absorb_bpc_gain;    /* base_bpc - absorbed_bpc floor */
    double   max_bn2;
    double   bn2_guard_margin;   /* guard stays this far below max_bn2 */
    double   max_kl;
    double   roundtrip_max_err;

    /* Provenance receipt (optional; NULL/empty disables the feature). */
    const char *trace_head;      /* verified trace head, SHA-256 hex (64 chars) */
    const char *receipt_path;    /* deterministic JSON receipt output path */
} WuBuWizardTrainConfig;

typedef struct {
    /* Teacher absorption. */
    uint64_t teacher_rows;
    uint32_t dim_in;
    uint32_t dim_out;
    uint64_t rows_absorbed;
    double   spectral_energy;
    double   cosine_corr;
    double   absorb_max_bn2;
    double   absorb_mean_norm;
    double   curvature;

    /* Loop + evaluation. */
    size_t   steps_run;
    double   control_bpc;
    double   base_bpc;           /* held-out BPC after init/warm-start, pre-absorb */
    double   absorbed_bpc;
    double   student_bpc;
    double   bpc_gain;
    double   absorb_bpc_gain;    /* base_bpc - absorbed_bpc */
    double   retention_bpc_gain; /* absorbed_bpc - student_bpc */
    double   initial_kl;
    double   mean_kl;
    double   max_bn2;
    double   final_train_loss;
    double   roundtrip_max_err;
    uint64_t nan_inf_count;

    /* Checkpoint reload check. */
    uint64_t reloaded_params;
    bool     roundtrip_exact;
    bool     byte_exact_reload;

    /* Provenance receipt: exact input digests, config digest and output digest.
     * All digests are lowercase hex. A zero digest means the input was
     * synthetic or absent and is flagged explicitly below. */
    char     train_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char     val_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char     teacher_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char     warm_start_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char     checkpoint_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char     config_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char     trace_head[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    bool     train_synthetic;
    bool     val_synthetic;

    /* 0 when every hard gate passed; negative code otherwise. */
    int      status;
} WuBuWizardTrainReport;

/* Fill cfg with defaults derived from the tiny preset and config helpers.
 * Caller may then override any field before wubu_wizard_train_run(). */
void wubu_wizard_train_default_cfg(WuBuWizardTrainConfig *cfg);

/* Build a WuBuConfig from the caller's geometry overrides. */
int  wubu_wizard_train_config_to_model(const WuBuWizardTrainConfig *cfg,
                                       WuBuConfig *out);

/* Deterministically synthesize a safetensors teacher tensor shard. */
int  wubu_wizard_train_synthesize_shard(const char *path,
                                        const WuBuWizardTrainConfig *cfg,
                                        WuBuShardDtype dtype);

/* Safetensors BF16/F16/F32 write -> read round-trip probe. */
int  wubu_wizard_train_roundtrip_probe(const char *work_dir,
                                       double max_err_threshold,
                                       double *out_max_err,
                                       bool *out_exact);

/* Absorb the teacher tensor into the student's interior Poincare ball. */
int  wubu_wizard_train_absorb(WuBuModel *student,
                              const WuBuWizardTrainConfig *cfg,
                              WuBuWizardTrainReport *report);

/* Full wizard-native loop with hard numeric gates. Returns 0 only when every
 * gate passes and the distilled checkpoint reloads byte-exactly. */
int  wubu_wizard_train_run(const WuBuWizardTrainConfig *cfg,
                           WuBuWizardTrainReport *report);

/* SHA-256 hex digest helpers (lowercase hex, 64 chars + NUL). */
int  wubu_wizard_sha256_bytes(const uint8_t *data, size_t len,
                              char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u]);
int  wubu_wizard_sha256_file(const char *path,
                             char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u]);

/* Canonical SHA-256 over every resolved numeric config field and the seed. */
int  wubu_wizard_config_sha256(const WuBuWizardTrainConfig *cfg,
                               char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u]);

/* Write a deterministic JSON training receipt (schema "wubu_wizard_train").
 * Fixed key order, no wall-clock timestamps, no locale-dependent formatting.
 * Refuses to write unless the report status is 0. */
int  wubu_wizard_train_write_receipt(const WuBuWizardTrainConfig *cfg,
                                     const WuBuWizardTrainReport *report,
                                     const char *path);

/* Fail-closed offline receipt verification. Recomputes every digest from the
 * files named by cfg (train_path, val_path, teacher_path, warm_start_path,
 * save_path) and rejects any missing file, malformed receipt, non-finite
 * value, digest mismatch or trace-head disagreement. Never trains. */
int  wubu_wizard_train_verify_receipt(const char *receipt_path,
                                      const WuBuWizardTrainConfig *cfg,
                                      const char *expect_train_sha256,
                                      const char *expect_checkpoint_sha256);

#endif /* WUBU_WIZARD_TRAIN_H */
