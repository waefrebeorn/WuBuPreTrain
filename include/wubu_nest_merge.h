/*
 * wubu_nest_merge.h -- Universal shell nesting merge for WuBu checkpoints.
 *
 * A WuBu model is a nesting of shells: each transformer layer is a shell
 * carrying its own Poincare ball curvature c_l and scale s_l = 1/sqrt(c_l)
 * (c_l * s_l^2 = 1).  Merging means nesting one model's shells inside another
 * model's shells -- never averaging weights.
 *
 * The unit of exchange is the (shell, ball), so width and depth stop mattering:
 *   - donor shells are matched to receiver shells by geodesic CKA on shared
 *     anchor byte representations (anchor text only; never validation text);
 *   - novel donor shells are nested in as new shells carrying their own
 *     curvature through the WuBu transition R(T(x)) = R(sqrt(c_i/c_j) * pad(x)),
 *     which preserves c*||x||^2, the conformal factor and the scale-normalized
 *     geodesic distance;
 *   - redundant donor shells are fused with the matched receiver shell by the
 *     gyrovector Einstein midpoint;
 *   - every inserted shell is gated by its zero-initialized residual output
 *     projections, so the receiver is exactly unchanged at insert.
 *
 * Matches waefrebeorn/wubu-nesting-gift README.md and
 * c11/test_wubu_nesting_isometry.c; WuBuMath nested encoder; WuBuHIVE;
 * wubu-register-stacking; WuBuCore.
 */
#ifndef WUBU_NEST_MERGE_H
#define WUBU_NEST_MERGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#include "wubu_model.h"
#include "wubu_shell_merge.h"

#define WUBU_NEST_MAX_DONORS 8u

typedef struct {
    double   match_cka;       /* CKA >= match_cka => redundant shell (fuse)    */
    size_t   max_new_shells;  /* 0 => fill up to WUBU_MODEL_MAX_LAYERS         */
    size_t   max_anchors;     /* anchor rows per shell used for CKA            */
    size_t   anchor_chunk;    /* bytes per anchor chunk                        */
    size_t   n_chunks;        /* anchor chunks sampled from the anchor text    */
    double   max_norm_ratio;  /* interior ball bound for lifted shell reps      */
    double   eps;             /* numerical stability floor                      */
    uint64_t seed;            /* deterministic rotation seed                    */
    bool     dry_run;         /* analyze shells only, never mutate the receiver */
    double   wake_scale;      /* >0: restore scaled shell output projections
                               * (donor transfer); 0 = dormant function-preserving
                               * insert (default, Gate FA)                      */
    bool     allow_partial_attn; /* allow donor with attention into an
                               * attention-less receiver (attention tensors are
                               * skipped and counted, never silent)            */
    WuBuShellMergeOrder merge_order; /* greedy (default) or average-linkage
                               * Dasgupta tree order over shell CKA            */
    bool     quat_shell_interp; /* SLERP a fused shell's rotation-bearing
                               * parameter slice (quaternion nest rotation at
                               * d == 4) instead of the Einstein midpoint;
                               * every other parameter keeps the Euclidean
                               * midpoint.  Default true (all designs on).   */
} WuBuNestCfg;

typedef struct {
    uint32_t receiver_layers;
    uint32_t n_donors;
    uint32_t donor_layers[WUBU_NEST_MAX_DONORS];
    uint32_t best_receiver[WUBU_NEST_MAX_DONORS][WUBU_MODEL_MAX_LAYERS];
    double   best_cka[WUBU_NEST_MAX_DONORS][WUBU_MODEL_MAX_LAYERS];
    uint8_t  is_novel[WUBU_NEST_MAX_DONORS][WUBU_MODEL_MAX_LAYERS];
    uint32_t novel_shells;
    uint32_t fused_shells;
    uint32_t fused_donor_blocks; /* donor blocks fused (never silently capped) */
    uint32_t skipped_attn_shells; /* donor shells whose attention was dropped
                                   * (allow_partial_attn only) */
    uint32_t quat_slerp_blocks;   /* fused shells whose rotation slice was
                                   * interpolated by quaternion SLERP         */
    uint32_t quat_sclerp_blocks;  /* fused shells whose rigid dual-quaternion
                                   * slice was interpolated by SCLERP         */
    uint32_t quat_fallback_blocks;/* fused shells that kept the Euclidean
                                   * midpoint (no quaternion rotation slice or
                                   * malformed quaternion input)              */
    uint32_t new_shells;
    uint32_t skipped_shells;
    double   isometry_bn2_err;
    double   isometry_conf_err;
    double   isometry_dist_err;
    double   isometry_scale_err;
    double   logits_max_abs_delta;
    double   gradient_max_abs_err;
    bool     isometry_ok;
    bool     function_preserved;
    bool     gradient_ok;
    double   max_bn2_before;
    double   max_bn2_after;
    uint64_t params_before;
    uint64_t params_after;
    uint32_t merge_order_kind;    /* WuBuShellMergeOrder actually used          */
    uint32_t merge_internal_nodes;/* n-1 internal tree nodes (dasgupta arm)     */
    double   dasgupta_cost;       /* shell similarity tree cost (0 if greedy)   */
    uint64_t merge_order_hash;    /* hash of the applied novel+fused order      */
} WuBuNestReport;

/* One candidate shell to order by the shell merge tree (exposed so tests can
 * verify the rank reorder and its fused tie-break). */
typedef struct {
    int    donor;
    int    donor_layer;
    double cka;
    int    leaf_index;
} WuBuNestOrderItem;

/* Deterministic tree-rank order: ascending merge-tree leaf rank, then CKA
 * (ascending for novel shells, descending when fused != 0 so the strongest
 * match stays first), then donor, then donor layer. */
void wubu_nest_order_items(WuBuNestOrderItem *items, size_t n,
                           const WuBuShellMergeTree *tree, int fused);

void wubu_nest_default_cfg(WuBuNestCfg *cfg);

/* Deterministic orthogonal rotation R in SO(dim) from a seed. */
int wubu_nest_rotation(uint64_t seed, uint32_t dim, double *rot_out);

/* WuBu inter-level nesting transition R o T:
 *   scale by sqrt(c_from / c_to), zero-pad or truncate d_from -> d_to,
 *   rotate by optional orthogonal rot [rot_dim x rot_dim].
 * Preserves c*||x||^2 (for d_to >= d_from) and the scale-normalized
 * geodesic distance. Returns 0 on success. */
int wubu_nest_transition(const double *x, uint32_t d_from, double c_from,
                         uint32_t d_to, double c_to,
                         const double *rot, uint32_t rot_dim,
                         double *out);

/* Gyrovector Einstein midpoint of n ball points in B_c^dim. */
int wubu_nest_einstein_midpoint(const double *pts, const double *weights,
                                size_t n, uint32_t dim, double c, double eps,
                                double *out);

/* ---- Geodesic / Einstein checkpoint midpoint blending ------------------- */
/* Blend modes for wubu_nest_midpoint_blend(_multi). */
#define WUBU_NEST_BLEND_ARITHMETIC 0
#define WUBU_NEST_BLEND_EINSTEIN   1
#define WUBU_NEST_BLEND_GEODESIC   2

typedef struct {
    uint64_t groups;            /* parameter row-groups examined            */
    uint64_t geodesic_groups;   /* groups blended on the ball              */
    uint64_t fallback_groups;   /* groups that fell back to arithmetic     */
    double   alpha;             /* total weight placed on the peer(s)      */
    double   max_bn2;           /* max c*||m||^2 over the blended groups   */
    double   max_endpoint_bn2;  /* max c*||x||^2 over the input endpoints  */
    double   max_path_excess;   /* max (d(a,m)+d(m,b)-d(a,b)) over groups  */
    double   max_step_ratio;    /* max max(d(a,m),d(m,b)) / d(a,b)         */
} WuBuNestMidpointReport;

/* Constant-speed geodesic point gamma(alpha) on the Poincare ball B_c^d:
 *   gamma(0) = a, gamma(1) = b, gamma(alpha) = exp_a(alpha * log_a(b)) and
 *   d(a, gamma(t)) / d(a, b) == t (constant speed). Deterministic. */
int wubu_nest_geodesic_point(double c, const double *a, const double *b,
                             double alpha, size_t d, double *out);

/* Blend n_points checkpoints group-by-group on the Poincare ball.  Each
 * group is one row of group_dim parameters treated as a ball point in
 * B_c^group_dim; weights are normalised internally.  EINSTEIN uses the
 * alpha-weighted Einstein midpoint (wubu_riem_einstein_midpoint), GEODESIC
 * folds constant-speed geodesic points (wubu_nest_geodesic_point), and
 * ARITHMETIC is the (1-alpha)/alpha Euclidean mean.
 *
 * A group whose input endpoints are not ball-resident
 * (c*||x||^2 >= max_bn2, or non-finite) falls back to the arithmetic blend
 * and is counted in report->fallback_groups; never silently.  The blended
 * group is projected back on-ball before it is written out. */
int wubu_nest_midpoint_blend_multi(const float *const *points,
                                   const double *weights, size_t n_points,
                                   size_t n_params, size_t group_dim,
                                   int mode, double c, double max_bn2,
                                   float *out, WuBuNestMidpointReport *report);

/* Two-checkpoint convenience wrapper: parent at weight (1-alpha), peer at
 * weight alpha.  Writes n_params blended floats into out. */
int wubu_nest_midpoint_blend(const float *parent, const float *peer,
                             size_t n_params, size_t group_dim,
                             int mode, double c, double alpha, double max_bn2,
                             float *out, WuBuNestMidpointReport *report);

/* Geodesic-RBF CKA between two shell anchor representations (possibly
 * different dimensions and curvatures; dimension-free via the Gram matrix). */
double wubu_nest_geodesic_cka(size_t n,
                              const double *x, uint32_t dx, double c_x,
                              const double *y, uint32_t dy, double c_y,
                              double sigma, double eps);

/* Pure-math invariant check of the nesting transition across synthetic
 * shells. Fills the four error outputs with their max absolute deviation. */
int wubu_nest_isometry_check(double *bn2_err, double *conf_err,
                             double *dist_err, double *scale_err);

/* Finite-difference gradient check of the geodesic anchor loss (-CKA). */
int wubu_nest_gradient_check(double *max_abs_err);

/* Geodesic anchor loss L = 1 - CKA(x, y) and its analytic gradient wrt x
 * (RBF geodesic Gram kernel, same definition as wubu_nest_geodesic_cka). */
int wubu_nest_anchor_loss_grad(size_t n,
                               const double *x, uint32_t dx, double c_x,
                               const double *y, uint32_t dy, double c_y,
                               double sigma, double eps,
                               double *grad_x, double *loss_out);

/* Capture shell anchor rows from m and return the max c*||row||^2 plus the
 * captured row count (used to verify the per-layer row stride). */
int wubu_nest_anchor_stats(const WuBuModel *m, const uint8_t *anchors,
                           size_t anchors_len, const WuBuNestCfg *cfg,
                           double *max_bn2, uint32_t *n_rows, uint32_t *n_layers);

/* Merge n_donors donor checkpoints into receiver (in place).
 * anchors are training-text bytes shared by all models.  report may be NULL. */
int wubu_nest_merge(WuBuModel *receiver, WuBuModel *const *donors, size_t n_donors,
                    const uint8_t *anchors, size_t anchors_len,
                    const WuBuNestCfg *cfg, WuBuNestReport *report);

/* End-to-end deterministic selftest: isometry invariants, function
 * preservation at insert, gradient check, tiny merge. Returns 0 when all
 * assertions pass. */
int wubu_nest_merge_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_NEST_MERGE_H */