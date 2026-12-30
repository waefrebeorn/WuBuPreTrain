/*
 * wubu_omni_world.h -- Self-contained Omni spatio-temporal world modeling,
 * cross-modal hyperbolic alignment, modality dropout/reconstruction, and
 * causal hyperbolic frame transport.
 *
 * Pure C11 (libc + libm only). Timeless naming; every curvature, loss weight,
 * radius, temperature, schedule, and gate lives in WuBuWorldCfg or in explicit
 * caller-supplied tensors. This header is intentionally independent of the
 * rest of the tree so it merges without conflicts.
 *
 * Closed gaps (OMNI-059 .. OMNI-078):
 *   OMNI-059 temporal flicker loss + multi-frame tangent context
 *   OMNI-060 bounded hyperbolic episodic keyframe bank + top-k geodesic recall
 *   OMNI-061 modality Poincare sub-balls under one Omni parent ball
 *   OMNI-062 per-modality curvature floors + golden-ratio shell schedule
 *   OMNI-063 exact cross-curvature Mobius transport (exp/log + orthonormal R)
 *   OMNI-064 dimensionless operating-point guard chi = sqrt(c) * ||x||
 *   OMNI-065 angular alignment separated from radial generality ordering
 *   OMNI-066 multi-scale nested ball pooling + radial hierarchy prior
 *   OMNI-067 Einstein-midpoint cross-modal fusion
 *   OMNI-068 hyperbolic SigLIP pairwise contrastive head
 *   OMNI-069 shared hyperbolic prototype anchors + modality dropout/reconstruct
 *   OMNI-070 Thomas-gyration cross-modal relational composition
 *   OMNI-071 per-modality adaptive tangent-lift beta
 *   OMNI-072 product-of-manifolds head split (hyperbolic + Euclidean + spherical)
 *   OMNI-073 cross-modal ball attention with modality-pair bias
 *   OMNI-074 hyperbolic uncertainty / reliability via radial norm
 *   OMNI-075 recursive loop refinement with orthogonal sensory x_0 injection
 *   OMNI-076 per-modality token-count and entropy normalized loss weighting
 *   OMNI-077 per-modality gradient-norm balancing controller
 *   OMNI-078 Modality-AdaLN + position-resolved gradient conflict telemetry
 */
#ifndef WUBU_OMNI_WORLD_H
#define WUBU_OMNI_WORLD_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_WORLD_MAX_MODALITIES 6u
#define WUBU_WORLD_MAX_SHELLS     8u
#define WUBU_WORLD_MAX_PROTOTYPES 64u

/* ═══════════════════════════════════════════════════════════════════════════
 * Modalities and runtime configuration (all knobs tensor/config driven)
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_WORLD_MOD_TEXT    = 0,
    WUBU_WORLD_MOD_IMAGE   = 1,
    WUBU_WORLD_MOD_ZEPHYR  = 2,
    WUBU_WORLD_MOD_AUDIO   = 3,
    WUBU_WORLD_MOD_VIDEO   = 4,
    WUBU_WORLD_MOD_ACTION  = 5
} WuBuWorldModality;

const char *wubu_world_modality_name(WuBuWorldModality mod);

typedef struct {
    double curvature;          /* nominal Poincare curvature c_m            */
    double curvature_min;      /* learnable floor c_min_m                   */
    double curvature_lr_scale; /* decoupled curvature LR multiplier         */
    double shell_ratio;        /* golden-ratio shell schedule ratio         */
    double tangent_beta_raw;   /* raw per-modality tangent-lift parameter    */
    double tangent_beta_min;   /* smooth sigmoid lower bound                 */
    double tangent_beta_max;   /* smooth sigmoid upper bound                 */
    double radius_scale;       /* transport radius scale R_m                 */
} WuBuWorldModalityCfg;

typedef struct {
    size_t dim;

    /* Parent Omni ball and cross-curvature transport */
    double parent_curvature;
    double parent_radius_scale;

    /* OMNI-064 dimensionless operating point */
    double target_chi;
    double chi_max;
    double chi_weight;
    double chi_penalty_scale;

    /* OMNI-065 angular / radial losses */
    double angular_weight;
    double radial_weight;
    double radial_base_margin;
    double radial_slope;

    /* OMNI-066 hierarchy + multi-scale pooling */
    double hierarchy_margin;
    double hierarchy_weight;

    /* OMNI-059 temporal consistency */
    double flicker_weight;
    uint32_t temporal_context_frames;
    double temporal_context_decay;
    double transport_velocity_gate;

    /* OMNI-068 SigLIP contrastive head */
    double siglip_temperature;
    double siglip_bias;
    double contrastive_weight;

    /* OMNI-069 prototype anchors + modality dropout */
    double prototype_temperature;
    double prototype_ema;
    double dropout_rate;
    double reconstruction_weight;
    uint64_t dropout_seed;

    /* OMNI-070 gyration composition gates */
    double gyro_gate_visual;
    double gyro_gate_audio;
    double gyro_gate_action;

    /* OMNI-073 attention modality-pair bias defaults */
    double attn_same_scale;
    double attn_cross_scale;

    /* OMNI-074 uncertainty */
    double uncertainty_temperature;

    /* OMNI-075 loop refinement */
    double loop_step;
    double loop_inject_weight;

    /* OMNI-077 gradient-norm balancing */
    double gradnorm_alpha;
    double gradnorm_target;
    double gradnorm_ema;

    /* OMNI-078 Modality-AdaLN + conflict telemetry */
    double adaln_eps;
    double conflict_threshold;
    double conflict_gate;

    WuBuWorldModalityCfg modality[WUBU_WORLD_MAX_MODALITIES];
} WuBuWorldCfg;

void wubu_world_default_cfg(WuBuWorldCfg *cfg, size_t dim);

/* ═══════════════════════════════════════════════════════════════════════════
 * Core Poincare ball geometry (curvature c passed explicitly)
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_norm_sq(const double *x, size_t dim);
double wubu_world_dot(const double *x, const double *y, size_t dim);
double wubu_world_conformal(double c, const double *x, size_t dim);
void   wubu_world_project(double c, double eps, double *x, size_t dim);
void   wubu_world_exp_zero(double c, const double *v, double *out, size_t dim);
void   wubu_world_log_zero(double c, const double *y, double *out, size_t dim);
void   wubu_world_mobius_add(double c, const double *u, const double *v,
                             double *out, size_t dim);
void   wubu_world_gyration(double c, const double *u, const double *v,
                           const double *w, double *out, size_t dim);
void   wubu_world_exp_at(double c, const double *x, const double *v,
                         double *out, size_t dim);
void   wubu_world_log_at(double c, const double *x, const double *y,
                         double *out, size_t dim);
void   wubu_world_parallel_transport(double c, const double *x, const double *y,
                                     const double *v, double *out, size_t dim);
double wubu_world_distance(double c, const double *u, const double *v, size_t dim);

/* Klein-Poincare weighted Einstein midpoint (weights may be NULL = uniform). */
int wubu_world_einstein_midpoint(double c, const double *const *points,
                                 const double *weights, size_t n_points,
                                 size_t dim, double *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-061 / 062 / 063: nested modality balls, curvature schedule, transport
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    WuBuWorldModality      modality;
    size_t                 dim;
    WuBuWorldModalityCfg   cfg;
    double                *rotation; /* optional dim*dim orthonormal, owned */
} WuBuWorldModalityBall;

typedef struct {
    size_t              parent_dim;
    double              parent_curvature;
    double              parent_radius_scale;
    WuBuWorldModalityBall balls[WUBU_WORLD_MAX_MODALITIES];
    size_t              n_balls;
} WuBuWorldTree;

int  wubu_world_tree_init(WuBuWorldTree *tree, size_t parent_dim,
                          double parent_curvature, double parent_radius_scale,
                          const WuBuWorldCfg *cfg);
void wubu_world_tree_free(WuBuWorldTree *tree);
int  wubu_world_tree_set_rotation(WuBuWorldTree *tree, WuBuWorldModality mod,
                                  const double *rotation);
int  wubu_world_tree_lift(const WuBuWorldTree *tree, WuBuWorldModality mod,
                          const double *x_child, double *out_parent);

/* T_{c1 -> c2}(x) = exp_0^{c2}( radius_scale * R * log_0^{c1}(x) ).
 * rotation may be NULL (identity). Exact cross-curvature origin transport. */
void wubu_world_transport_cross(double c_child, double radius_scale,
                                const double *rotation, double c_parent,
                                const double *x, double *out, size_t dim);

int  wubu_world_shell_schedule(const WuBuWorldModalityCfg *mcfg,
                               size_t n_shells, double *curvatures_out);
double wubu_world_curvature_from_raw(double raw_alpha, double curvature_min);
double wubu_world_curvature_lr(double base_lr, const WuBuWorldModalityCfg *mcfg);

/* OMNI-071 per-modality adaptive tangent lift */
double wubu_world_adaptive_beta(double raw, double beta_min, double beta_max);
void   wubu_world_tangent_lift(double c, const double *vec, size_t dim,
                               double beta, double *out);
void   wubu_world_modality_lift(const WuBuWorldTree *tree, WuBuWorldModality mod,
                                const double *vec, double *out);
int    wubu_world_tree_set_beta_raw(WuBuWorldTree *tree, WuBuWorldModality mod,
                                    double raw);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-064 / 065 / 066: operating-point, angular/radial, hierarchy, pooling
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_operating_point(double c, const double *x, size_t dim);
double wubu_world_operating_loss(double c, const double *x, size_t dim,
                                 const WuBuWorldCfg *cfg);

double wubu_world_angular_loss(double c, const double *u, const double *v,
                               size_t dim);
double wubu_world_radial_order_loss(double c, const double *abstract_pt,
                                    const double *sensory_pt, size_t dim,
                                    double margin);
double wubu_world_angular_radial_loss(double c, const double *u, const double *v,
                                      size_t dim, const WuBuWorldCfg *cfg,
                                      double *angular_out, double *radial_out);

/* Enforces mean geodesic radius level 0 > level 1 > ... > level L-1 by margin.
 * points is concatenated: level 0 (counts[0] points), level 1 (counts[1]), ... */
double wubu_world_hierarchy_loss(double c, const double *points,
                                 const uint32_t *counts, uint32_t n_levels,
                                 size_t dim, const WuBuWorldCfg *cfg);

/* Pool tokens grouped by level_id into nested Poincare balls via Einstein
 * midpoint. levels_out is n_levels * dim (empty levels stay at origin). */
int wubu_world_multiscale_pool(double c, const double *tokens,
                               const uint32_t *level_ids, uint32_t n_tokens,
                               uint32_t n_levels, size_t dim, double *levels_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-059 / 060: temporal consistency, context conditioning, episodic recall
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_flicker_loss(const double *frames, uint32_t n_frames,
                               size_t dim);
int    wubu_world_temporal_context(const double *frames, uint32_t n_frames,
                                   size_t dim, double c, uint32_t context_k,
                                   double decay, double *out);
int    wubu_world_causal_transport(const double *frames, uint32_t n_frames,
                                   size_t dim, double c, double velocity_gate,
                                   double *out);

typedef struct {
    size_t  dim;
    size_t  capacity;
    size_t  count;
    size_t  next;
    double  curvature;
    double *keys;   /* capacity * dim Poincare centroids */
    double *times;  /* capacity timestamps               */
} WuBuWorldEpisodicBank;

int    wubu_world_episodic_init(WuBuWorldEpisodicBank *bank, size_t dim,
                                size_t capacity, double curvature);
void   wubu_world_episodic_free(WuBuWorldEpisodicBank *bank);
int    wubu_world_episodic_push(WuBuWorldEpisodicBank *bank,
                                const double *centroid, double timestamp);
size_t wubu_world_episodic_retrieve(const WuBuWorldEpisodicBank *bank,
                                    const double *query, size_t top_k,
                                    size_t *indices_out);
int    wubu_world_episodic_recall_fuse(const WuBuWorldEpisodicBank *bank,
                                       const double *query, size_t top_k,
                                       double *fused_out, size_t *indices_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-067 / 068 / 069 / 074: fusion, SigLIP, prototypes, uncertainty, dropout
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_uncertainty(double c, const double *x, size_t dim);
double wubu_world_reliability(double c, const double *x, size_t dim,
                              double temperature);
int    wubu_world_fusion_with_reliability(double c, const double *points,
                                          const double *confidence,
                                          size_t n_points, size_t dim,
                                          double temperature, double *out);

double wubu_world_siglip_pair_loss(double c, const double *u, const double *v,
                                   size_t dim, bool positive,
                                   double temperature, double bias);
int    wubu_world_siglip_loss(double c, const double *pos_u, const double *pos_v,
                              const double *neg_u, const double *neg_v,
                              size_t n_pairs, size_t dim, double temperature,
                              double bias, double *loss_out);

typedef struct {
    size_t  n_prototypes;
    size_t  dim;
    double  curvature;
    double *anchors; /* n_prototypes * dim Poincare anchors */
} WuBuWorldPrototypes;

int    wubu_world_prototype_init(WuBuWorldPrototypes *proto, size_t n_prototypes,
                                 size_t dim, double curvature,
                                 const double *initial_anchors);
void   wubu_world_prototype_free(WuBuWorldPrototypes *proto);
int    wubu_world_prototype_assign(const WuBuWorldPrototypes *proto,
                                   const double *x, double temperature,
                                   double *logits_out, uint32_t *best_out);
int    wubu_world_prototype_ema_update(WuBuWorldPrototypes *proto,
                                       uint32_t prototype_id, const double *x,
                                       double ema);
double wubu_world_prototype_align_loss(const WuBuWorldPrototypes *proto,
                                        const double *tokens,
                                        const uint32_t *labels,
                                        uint32_t n_tokens, double temperature);

uint64_t wubu_world_rng_next(uint64_t *state);
int    wubu_world_modality_dropout(size_t n_tokens, double rate,
                                   uint64_t *rng, uint8_t *keep_mask);
double wubu_world_reconstruction_loss(const double *original,
                                      const double *reconstructed,
                                      size_t n_tokens, size_t dim,
                                      const uint8_t *keep_mask);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-070 / 072: gyro-composition and product-of-manifolds heads
 * ═══════════════════════════════════════════════════════════════════════════ */

/* Composes gated visual/audio/action ball points via the left gyroassociative
 * law: out = (a (+) b) (+) gyr[a,b] c = a (+) (b (+) c). */
int wubu_world_gyro_compose(double c, const double *visual, const double *audio,
                            const double *action, double gate_visual,
                            double gate_audio, double gate_action, size_t dim,
                            double *out);

typedef enum {
    WUBU_WORLD_HEAD_HYPERBOLIC = 0,
    WUBU_WORLD_HEAD_EUCLIDEAN  = 1,
    WUBU_WORLD_HEAD_SPHERICAL  = 2
} WuBuWorldHeadGeometry;

int wubu_world_head_project(WuBuWorldHeadGeometry geom, double c,
                            const double *in, size_t dim, double scale,
                            double *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-073: cross-modal attention with modality-pair relative bias
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t n_modalities;
    double   inv_temp[WUBU_WORLD_MAX_MODALITIES][WUBU_WORLD_MAX_MODALITIES];
    double   offset[WUBU_WORLD_MAX_MODALITIES][WUBU_WORLD_MAX_MODALITIES];
} WuBuWorldAttnBias;

void wubu_world_attn_bias_default(WuBuWorldAttnBias *bias,
                                  uint32_t n_modalities,
                                  double same_scale, double cross_scale);
int  wubu_world_cross_modal_attention(const WuBuWorldAttnBias *bias, double c,
                                      const double *query, uint32_t query_mod,
                                      const double *keys, const uint32_t *key_mods,
                                      uint32_t n_keys, size_t dim,
                                      double *weights_out, double *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-075: recursive Omni loop refinement with orthogonal x_0 injection
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_world_loop_refine(double c, double *state, size_t dim,
                           const double *sensory_x0, uint32_t n_loops,
                           double step, double inject_weight, double *delta_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-076 / 077: modality loss weighting and gradient-norm balancing
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_balanced_modality_loss(const double *loss_sums,
                                         const uint32_t *token_counts,
                                         const double *entropies,
                                         uint32_t n_modalities,
                                         const double *balance_weights);

typedef struct {
    uint32_t n_modalities;
    double   ema[WUBU_WORLD_MAX_MODALITIES];
    double   weight[WUBU_WORLD_MAX_MODALITIES];
    double   alpha;
    double   target_norm;
    double   ema_beta;
    bool     initialized;
} WuBuWorldGradNorm;

void wubu_world_gradnorm_init(WuBuWorldGradNorm *st, uint32_t n_modalities,
                              double alpha, double target_norm, double ema_beta);
int  wubu_world_gradnorm_update(WuBuWorldGradNorm *st,
                                const double *grad_norms, double *weights_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-078: Modality-AdaLN and position-resolved gradient conflict telemetry
 * ═══════════════════════════════════════════════════════════════════════════ */

int  wubu_world_adaln(const double *x, size_t dim, const double *gain,
                      const double *shift, double eps, double *out);
int  wubu_world_adaln_backward(const double *x, const double *grad_out,
                               size_t dim, const double *gain, double eps,
                               double *grad_x, double *grad_gain,
                               double *grad_shift);
int  wubu_world_position_conflict(const double *grad_understanding,
                                  const double *grad_generation,
                                  uint32_t n_positions, size_t dim,
                                  double threshold, double *cos_out,
                                  double *conflict_out,
                                  uint8_t *conflict_mask);
int  wubu_world_adaln_modulate(const double *grad, size_t dim, double conflict,
                               double gate, double *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OMNI_WORLD_H */