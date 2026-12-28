/*
 * wubu_physics_scale.h -- Bidirectional Physics-Bounded Atomic Scaling for ~ WuBu ~.
 *
 * Implements the rank-nullity capacity phase boundary telemetry
 *   P_eff(N) = d_int * M_anc
 * with live effective rank (spectral participation ratio), null-space ratio,
 * Fisher-Rao gradient trace, Riemannian boundary pressure (max_bn2), curvature
 * velocity, and held-out BPC slope.
 *
 * Growth morphisms are exact function-preserving (delta f = 0):
 *   - wubu_scale_nest_ball  : insert a nested Poincare ball shell (zero output)
 *   - wubu_scale_widen_ffn  : widen the gated FFN with GradMax-aligned inputs
 *   - wubu_scale_spin_loop  : increase looped atomic recurrence depth
 *
 * Shrink / compress morphisms are physics-bounded capacity preserving:
 *   - wubu_scale_fold_ffn   : Fisher-weighted spectral fold into kept basis
 *   - wubu_scale_merge_ball : geodesic shell fusion + residual absorption
 *   - wubu_scale_relax_loop : reduce loop depth when entropy/Fisher fall
 *
 * All thresholds are configurable through WuBuScaleConfig / CLI; no manifold
 * constant is hardcoded in this module.
 */
#ifndef WUBU_PHYSICS_SCALE_H
#define WUBU_PHYSICS_SCALE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"

typedef enum {
    WUBU_SCALE_MODE_OFF = 0,
    WUBU_SCALE_MODE_AUTO = 1,
    WUBU_SCALE_MODE_GROW = 2,
    WUBU_SCALE_MODE_SHRINK = 3
} WuBuScaleMode;

typedef enum {
    WUBU_SCALE_HOLD = 0,
    WUBU_SCALE_GROW_LOOP,
    WUBU_SCALE_GROW_FFN,
    WUBU_SCALE_GROW_BALL,
    WUBU_SCALE_SHRINK_LOOP,
    WUBU_SCALE_SHRINK_FFN,
    WUBU_SCALE_SHRINK_BALL
} WuBuScaleDecisionKind;

typedef struct {
    WuBuScaleMode mode;
    uint32_t check_every;      /* live controller cadence in training steps */
    size_t   min_params;       /* hard user lower bound (0 = no bound) */
    size_t   max_params;       /* hard user upper bound (0 = no bound) */
    double   eff_rank_high;    /* capacity saturation threshold (fraction of d_model) */
    double   eff_rank_low;     /* redundancy threshold (fraction of d_model) */
    double   bn2_thresh;       /* Riemannian boundary pressure threshold */
    double   entropy_high;     /* high token entropy -> spin loops */
    double   entropy_low;      /* low token entropy -> relax loops */
    double   fisher_high;      /* Fisher-Rao gradient pressure threshold (grow) */
    double   fisher_low;       /* Fisher-Rao gradient floor (shrink) */
    double   energy_floor;     /* spectral energy retention floor for fold (e.g. 0.99) */
    double   max_bpc_delta;    /* max val BPC degradation (auto-rollback guard) */
    double   logit_parity_tol; /* growth logit parity guard (max_logit_delta) */
    double   stall_bpc_slope;  /* |BPC slope| <= this with curvature pressure (stall) */
    double   stall_curv_vel;   /* curvature velocity floor for a loss-curvature stall */
    double   degrade_bpc_slope;/* BPC slope >= this triggers shrink (0 = off) */
    double   target_tolerance; /* relative error tolerance for family parameter targets */
    double   parity_tolerance; /* max logits delta for exact growth parity checks */
    double   fold_ridge;       /* relative ridge for the least-squares fold */
    double   redundancy_thresh;/* shell redundancy threshold for merge */
    double   merge_absorb;     /* residual absorption scale for shell fusion */
    double   interior_bound;   /* strict interior closure target (max_bn2) */
    uint32_t ffn_step;         /* FFN width quantum (multiple of 8) */
    uint32_t min_d_ff;         /* FFN width floor (0 = d_model) */
    uint32_t ball_step;        /* layers per grow/shrink event */
    uint32_t max_loops;        /* loop ceiling for spinning atomics */
    bool     calibrate;        /* enable baseline-calibrated relative decisions */
    double   rank_high_margin;        /* eff_rank_fraction above baseline (grow) */
    double   rank_low_margin;         /* eff_rank_fraction below baseline (shrink) */
    double   entropy_high_margin;     /* entropy above baseline (grow) */
    double   entropy_low_margin;      /* entropy below baseline (shrink) */
    double   fisher_high_factor;      /* Fisher >= baseline * factor (grow) */
    double   fisher_low_factor;       /* Fisher <= baseline * factor (shrink) */
    double   bn2_margin;              /* max_bn2 above baseline (grow) */
    double   bpc_deviation;           /* sustained BPC deviation above baseline */
    uint32_t bpc_sustain_count;       /* consecutive observations required */
    uint32_t baseline_refresh_every;  /* observations between baseline refreshes */
    size_t   baseline_probe_bytes;    /* probe bytes for baseline capture */
    size_t   baseline_grad_bytes;     /* gradient bytes for baseline capture */
} WuBuScaleConfig;

typedef struct {
    double   effective_rank;          /* spectral participation ratio of hidden covariance */
    double   effective_rank_fraction; /* effective_rank / d_model */
    double   null_space_ratio;        /* 1 - effective_rank_fraction */
    double   fisher_rao_trace;        /* mean squared gradient (empirical Fisher trace) */
    double   max_bn2;                 /* live max c_k ||h||^2 boundary pressure */
    double   curvature_velocity;      /* max_k |c_k(t) - c_k(t_prev)| / dt */
    double   bpc;                     /* held-out BPC on the probe slice */
    double   bpc_slope;               /* (bpc - bpc_prev) / dt */
    double   entropy;                 /* mean predictive entropy (nats) */
    double   shell_redundancy;        /* 1 - min_shell_residual / max_shell_residual */
    double   d_int;                   /* live interior effective dimension */
    double   m_anc;                   /* live ancestor shell capacity */
    double   effective_capacity;      /* P_eff = d_int * m_anc */
    size_t   n_params;
} WuBuPhysicsTelemetry;

typedef struct {
    bool     has_prev;
    double   prev_bpc;
    uint64_t prev_step;
    uint32_t n_curv;
    double   prev_curv[WUBU_MODEL_MAX_LAYERS];
} WuBuPhysicsTracker;

/* Captured baseline telemetry for loss-adaptive relative pressure decisions.
 * The decision path compares live telemetry against these values plus the
 * configured relative margins instead of absolute thresholds. */
typedef struct {
    bool                 valid;
    uint64_t             captured_step;
    uint64_t             observations;
    uint32_t             bpc_sustain;
    WuBuPhysicsTelemetry tel;
} WuBuScaleBaseline;

typedef struct {
    WuBuScaleDecisionKind kind;
    double   confidence;
    uint32_t target_ffn;
    uint32_t target_layers;
    uint32_t target_loops;
    size_t   params_before;
    size_t   params_after;
    char     reason[192];
} WuBuScaleDecision;

typedef struct {
    double   retained_energy;       /* folded W_down spectral energy ratio */
    double   output_energy_before;
    double   output_energy_after;
    uint32_t kept_count;
    uint32_t removed_count;
} WuBuFoldReport;

typedef struct {
    uint32_t removed_layer;
    double   curvature_before;
    double   curvature_after;
    double   absorbed_scale;
    size_t   params_before;
    size_t   params_after;
} WuBuMergeReport;

/* Per-tick record of a live physics-scale actuation. */
typedef struct {
    uint64_t step;
    char     kind[24];
    size_t   params_before;
    size_t   params_after;
    double   max_logit_delta;
    double   bpc_before;
    double   bpc_after;
    double   max_bn2;
    double   effective_rank_fraction;
    double   null_space_ratio;
    double   fisher_rao_trace;
    double   entropy;
    uint32_t loops;
    char     reason[192];
} WuBuScaleEvent;

/* Summary of a live physics-scale run (written as JSON telemetry). */
typedef struct {
    size_t   params_start;
    size_t   params_final;
    uint64_t tokens;
    double   flops_per_token;
    double   flops_total;
    size_t   peak_rss_bytes;
    double   max_bn2;
    double   max_logit_delta;
    double   bpc_start;
    double   bpc_final;
    uint64_t grow_events;
    uint64_t shrink_events;
    uint64_t hold_events;
    uint64_t rollback_events;
} WuBuScaleSummary;

/* Offline / checkpoint-level family scaling targets.  Zero means unset. */
typedef struct {
    uint32_t target_layers;
    uint32_t target_ff;
    uint32_t target_loops;
    size_t   target_params;
    double   tolerance;
    uint32_t planned_layers;
    uint32_t planned_ff;
    uint32_t planned_loops;
    size_t   predicted_params;
    double   relative_error;
    bool     within_tolerance;
} WuBuFamilyPlan;

typedef struct {
    size_t   params_before;
    size_t   params_after;
    size_t   target_params;
    uint32_t layers_before;
    uint32_t layers_after;
    uint32_t ff_before;
    uint32_t ff_after;
    uint32_t loops_before;
    uint32_t loops_after;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t ctx_len;
    uint32_t ops_applied;
    uint32_t ops_rolled_back;
    uint32_t grow_ops;
    uint32_t shrink_ops;
    double   growth_logits_max_abs;
    double   bpc_before;
    double   bpc_after;
    double   bpc_delta;
    double   max_bn2_before;
    double   max_bn2_after;
    double   effective_rank_before;
    double   effective_rank_after;
    double   null_space_before;
    double   null_space_after;
    double   fisher_before;
    double   fisher_after;
    double   curvature_velocity_after;
    double   shell_redundancy_after;
    bool     finite;
    bool     interior_ok;
    bool     bpc_guard_ok;
    bool     growth_parity_ok;
    char     error[192];
} WuBuFamilyApplyReport;

/* Global-attention ball-LoRA tangent adapter (compact low-rank adaptation). */
typedef struct {
    size_t   n_layers;
    size_t   dim;
    size_t   rank;
    double   alpha;
    float   *A;        /* [n_layers * rank * dim] */
    float   *B;        /* [n_layers * dim * rank] */
    uint64_t steps;
} WuBuBallLora;

/* ---- Telemetry + controller ---- */
void wubu_physics_tracker_init(WuBuPhysicsTracker *tracker);
int  wubu_physics_telemetry(const WuBuModel *m,
                            const uint8_t *data, size_t data_len,
                            size_t max_bytes, size_t grad_bytes,
                            WuBuPhysicsTracker *tracker,
                            WuBuPhysicsTelemetry *out);
void wubu_scale_config_default(WuBuScaleConfig *cfg);
int  wubu_scale_config_validate(const WuBuScaleConfig *cfg);
void wubu_scale_baseline_init(WuBuScaleBaseline *baseline);
int  wubu_scale_calibrate(const WuBuModel *m,
                          const uint8_t *probe, size_t probe_len,
                          const WuBuScaleConfig *cfg,
                          WuBuPhysicsTracker *tracker,
                          WuBuScaleBaseline *out);
WuBuScaleDecision wubu_scale_decide(const WuBuModel *m,
                                    const WuBuScaleConfig *cfg,
                                    const WuBuPhysicsTelemetry *tel);
WuBuScaleDecision wubu_scale_decide_calibrated(const WuBuModel *m,
                                               const WuBuScaleConfig *cfg,
                                               const WuBuPhysicsTelemetry *tel,
                                               WuBuScaleBaseline *baseline);
int  wubu_scale_apply(WuBuModel *m, const WuBuScaleDecision *dec,
                      const WuBuScaleConfig *cfg,
                      const uint8_t *val_data, size_t val_len,
                      WuBuScaleDecision *out_effective);
size_t wubu_scale_predicted_params(const WuBuModel *m, WuBuScaleDecisionKind kind,
                                   uint32_t target_ffn, uint32_t target_layers,
                                   uint32_t target_loops);
double wubu_scale_estimate_flops_per_token(const WuBuConfig *cfg);
size_t wubu_process_peak_rss_bytes(void);
int    wubu_scale_write_json(const char *path, const char *mode,
                             const WuBuScaleSummary *summary,
                             const WuBuScaleEvent *events, size_t n_events);

/* ---- Model-family planning + checkpoint-level bidirectional scaling ---- */
int  wubu_scale_plan_family(const WuBuModel *m, const WuBuScaleConfig *cfg,
                            uint32_t target_layers, uint32_t target_ff,
                            uint32_t target_loops, size_t target_params,
                            WuBuFamilyPlan *out);
int  wubu_scale_apply_family(WuBuModel *m, const WuBuFamilyPlan *plan,
                             const WuBuScaleConfig *cfg,
                             const uint8_t *val_data, size_t val_len,
                             WuBuFamilyApplyReport *out);

/* ---- Growth morphisms (exact function preservation) ---- */
int wubu_scale_nest_ball(WuBuModel *m, const WuBuScaleConfig *cfg,
                         double *out_logit_delta);
int wubu_scale_widen_ffn(WuBuModel *m, uint32_t new_d_ff,
                         const WuBuScaleConfig *cfg,
                         double *out_logit_delta);
int wubu_scale_spin_loop(WuBuModel *m, uint32_t new_loops);

/* ---- Shrink / compress morphisms (physics-bounded capacity preservation) ---- */
int wubu_scale_fold_ffn(WuBuModel *m, uint32_t new_d_ff,
                        const WuBuScaleConfig *cfg,
                        const double *fisher_diag,
                        const uint8_t *calib_data, size_t calib_len,
                        WuBuFoldReport *out);
int wubu_scale_prune_ffn_naive(WuBuModel *m, uint32_t new_d_ff);
int wubu_scale_merge_ball(WuBuModel *m, uint32_t layer,
                          const WuBuScaleConfig *cfg,
                          WuBuMergeReport *out);
int wubu_scale_merge_ball_best(WuBuModel *m,
                               const WuBuScaleConfig *cfg,
                               const uint8_t *val_data, size_t val_len,
                               WuBuMergeReport *out);
int wubu_scale_relax_loop(WuBuModel *m, uint32_t new_loops);

/* ---- Guards, snapshots, and measurement helpers ---- */
int  wubu_model_snapshot_alloc(WuBuModel *snap, const WuBuModel *src);
void wubu_model_snapshot_free(WuBuModel *snap);
int  wubu_scale_eval_bpc(const WuBuModel *m,
                         const uint8_t *data, size_t data_len,
                         double *out_bpc, double *out_max_bn2);
int  wubu_scale_clamp_interior(WuBuModel *m,
                               const uint8_t *data, size_t data_len,
                               double boundary);
int  wubu_scale_logits_delta(const WuBuModel *before, const WuBuModel *after,
                             const uint8_t *tokens, size_t seq_len,
                             double *out_max_abs);
void wubu_scale_decision_name(WuBuScaleDecisionKind kind, char *buf, size_t cap);

/* ---- Global-Attention Ball-LoRA adapter ---- */
int  wubu_ball_lora_init(WuBuBallLora *lora, size_t n_layers, size_t dim,
                         size_t rank, double alpha, uint64_t seed);
void wubu_ball_lora_free(WuBuBallLora *lora);
size_t wubu_ball_lora_params(const WuBuBallLora *lora);
int  wubu_ball_lora_forward(const WuBuBallLora *lora, size_t layer,
                            const float *x, float *y, size_t n_vec);
int  wubu_ball_lora_backward(const WuBuBallLora *lora, size_t layer,
                             const float *x, const float *dy,
                             float *dx, float *dA, float *dB, size_t n_vec);
int  wubu_ball_lora_step(WuBuBallLora *lora, size_t layer,
                         const float *x, const float *dy,
                         size_t n_vec, double lr);
int  wubu_ball_lora_save(const WuBuBallLora *lora, const char *path);
int  wubu_ball_lora_load(WuBuBallLora *lora, const char *path);

#endif /* WUBU_PHYSICS_SCALE_H */