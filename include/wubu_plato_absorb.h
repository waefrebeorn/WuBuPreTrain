/*
 * wubu_plato_absorb.h -- Plato's Key Manifold Absorption &
 * Multi-Teacher Hyperbolic Distillation Engine.
 *
 * Self-contained C11 engine for absorbing external embedding spaces and
 * multi-teacher distributions into WuBu's nested Poincare ball manifold:
 *
 *   - curvature-safe origin exp/log maps and interior-ball clamping
 *   - numerically stable Poincare geodesic distance + analytical gradient
 *   - Mobius addition and hyperbolic gyro-midpoint (Frechet approximation)
 *   - log-map teacher alignment from arbitrary external embedding spaces
 *   - Riemannian Procrustes via tangent-space SVD + QR re-orthogonalization
 *   - linear and geodesic-RBF CKA similarity
 *   - multi-teacher curvature-adaptive gating (softmax + entropy metrics)
 *   - temperature-scaled multi-teacher KL + representation distillation
 *   - hyperbolic contrastive InfoNCE with analytical gradients
 *   - relational distance-preservation stress with analytical gradients
 *   - progressive ball-grafting absorption with replay anti-forgetting guard
 *   - numerical stability invariants (finite checks, eps floors, clamp)
 */
#ifndef WUBU_PLATO_ABSORB_H
#define WUBU_PLATO_ABSORB_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/* ------------------------------------------------------------------------- *
 * Ball geometry (Poincare ball B_c^d = { x : c * ||x||^2 < 1 })
 * max_norm_ratio bounds sqrt(c) * ||x|| in (0, 1); max_bn2 <= ratio^2.
 * ------------------------------------------------------------------------- */

int    wubu_absorb_exp0(const double *v, uint32_t dim, double c,
                        double max_norm_ratio, double eps, double *x_out);
int    wubu_absorb_log0(const double *x, uint32_t dim, double c,
                        double eps, double *v_out);
double wubu_absorb_dist(const double *x, const double *y, uint32_t dim,
                        double c, double eps);
double wubu_absorb_dist_grad(const double *x, const double *y, uint32_t dim,
                             double c, double eps, double *grad_x);
int    wubu_absorb_clamp(double *x, uint32_t dim, double c,
                         double max_norm_ratio, double eps);
int    wubu_absorb_mobius_add(const double *x, const double *y, uint32_t dim,
                              double c, double max_norm_ratio, double eps,
                              double *out);
/* Fréchet (Karcher) mean via line-searched Riemannian gradient descent;
 * monotone in total squared geodesic dispersion. Returns 0 or -1. */
int    wubu_absorb_frechet_mean(const double *pts, size_t n, uint32_t dim,
                                double c, double eps, size_t max_iter,
                                double *mean_out);

/* ------------------------------------------------------------------------- *
 * Log-map teacher alignment + Riemannian Procrustes (SVD/QR)
 * ------------------------------------------------------------------------- */

typedef struct {
    double target_curvature;    /* target Poincare ball curvature (> 0)        */
    double teacher_curvature;   /* external teacher curvature; 0 => Euclidean  */
    double student_curvature;   /* student anchor curvature; 0 => Euclidean    */
    double max_norm_ratio;      /* interior bound on sqrt(c)*||x|| in (0, 1)   */
    double eps;                 /* numerical stability floor (> 0)             */
    double qr_tol;              /* orthogonality error threshold for QR pass   */
    double truncate_tol;        /* relative singular-value truncation threshold*/
    bool   fit_scale;           /* solve optimal isotropic tangent scale       */
    bool   refine_qr;           /* re-orthogonalize R via modified Gram-Schmidt*/
    bool   center_tangent;      /* center tangents before Procrustes           */
    bool   teacher_is_ball;     /* teacher input is a ball in teacher_curvature*/
    bool   student_is_ball;     /* student input is a ball in student_curvature*/
} WuBuAbsorbAlignCfg;

typedef struct {
    double scale;               /* fitted isotropic tangent scale              */
    double ortho_err;           /* ||R^T R - I||_F                             */
    double mean_tangent_err;    /* mean ||v_aligned - v_student||_2            */
    double mean_geodesic_err;   /* mean d_c(aligned_ball, student_ball)        */
    double max_bn2;             /* max c * ||x||^2 over aligned ball points    */
    double cka_before;          /* CKA(teacher_tangent, student_tangent)       */
    double cka_after;           /* CKA(aligned_ball, student_ball)             */
    double min_singular;        /* smallest Procrustes singular value          */
    double max_singular;        /* largest Procrustes singular value           */
    double condition_number;    /* max_singular / max(min_singular, eps)       */
    double teacher_mean_norm;   /* ||teacher tangent mean||_2 when centered    */
    double student_mean_norm;   /* ||student tangent mean||_2 when centered    */
    bool   used_qr;             /* true when QR re-orthogonalization ran       */
} WuBuAbsorbAlignReport;

void wubu_absorb_align_default_cfg(WuBuAbsorbAlignCfg *cfg);

/* Align teacher embeddings into the target ball.
 * teacher [n, dim], student [n, dim] (ball or Euclidean per cfg flags).
 * r_out [dim, dim], aligned_ball_out [n, dim], teacher_mean_out [dim],
 * student_mean_out [dim] and report_out are all optional (NULL allowed).
 * Returns 0 on success, -1 on invalid args / OOM / non-finite data. */
int wubu_absorb_align(const WuBuAbsorbAlignCfg *cfg,
                      size_t n, uint32_t dim,
                      const double *teacher,
                      const double *student,
                      double *r_out,
                      double *aligned_ball_out,
                      double *teacher_mean_out,
                      double *student_mean_out,
                      WuBuAbsorbAlignReport *report_out);

/* Apply a fitted alignment (R, scale, optional centering means) to new
 * teacher embeddings, lifting onto the target ball. Returns 0 or -1. */
int wubu_absorb_apply(const WuBuAbsorbAlignCfg *cfg,
                      size_t n, uint32_t dim,
                      const double *teacher,
                      const double *r_mat,
                      double scale,
                      const double *teacher_mean,
                      const double *student_mean,
                      double *aligned_ball_out);

/* CKA similarity in [0, 1].
 * When c_x > 0 the input is a ball and is log-mapped to its tangent space
 * for linear CKA (or used directly for geodesic-RBF CKA).
 * When geodesic_gram is false, linear CKA is computed.
 * When geodesic_gram is true, uses exp(-d_c(x,y)^2 / (2 sigma^2)).
 * Returns -1.0 on invalid args. */
double wubu_absorb_cka(size_t n,
                       const double *x, uint32_t dx, double c_x,
                       const double *y, uint32_t dy, double c_y,
                       bool geodesic_gram, double sigma, double eps);

/* ------------------------------------------------------------------------- *
 * Multi-teacher curvature-adaptive gating
 * ------------------------------------------------------------------------- */

typedef struct {
    size_t        n_teachers;
    const double *prior_weight;   /* optional [n_teachers] (> 0)               */
    const double *curvature;      /* [n_teachers] (> 0)                        */
    const double *align_error;    /* [n_teachers] (>= 0)                       */
    double        gate_beta;      /* curvature-error penalty weight            */
    double        gate_temperature; /* softmax temperature (> 0)               */
    double        eps;            /* numerical floor (> 0)                     */
} WuBuAbsorbGateCfg;

/* Fills weights_out [n_teachers] (sum 1), optional entropy / effective count.
 * logit_k = (log(prior_k) - gate_beta * curvature_k * align_error_k) / T.
 * Returns 0 on success, -1 on invalid args / non-finite data. */
int wubu_absorb_gate(const WuBuAbsorbGateCfg *cfg,
                     double *weights_out,
                     double *entropy_out,
                     double *effective_count_out);

/* ------------------------------------------------------------------------- *
 * Multi-teacher hyperbolic distillation (representation + temperature KL)
 * ------------------------------------------------------------------------- */

typedef struct {
    double curvature;         /* student ball curvature (> 0)                  */
    double teacher_curvature; /* teacher ball curvature; 0 => same as student  */
    double temperature;       /* KL softmax temperature T (> 0)                */
    double alpha_repr;        /* weight on geodesic representation loss        */
    double alpha_kl;          /* weight on T^2 * KL loss                       */
    double grad_clip_norm;    /* global gradient norm cap; 0 => no clip        */
    double max_norm_ratio;    /* interior bound when re-lifting teacher balls  */
    double eps;               /* numerical stability floor (> 0)               */
} WuBuAbsorbDistillCfg;

typedef struct {
    const double *ball_repr;  /* optional [n, dim] aligned teacher balls       */
    const double *logits;     /* optional [n, vocab] teacher logits            */
} WuBuAbsorbDistillTeacher;

void wubu_absorb_distill_default_cfg(WuBuAbsorbDistillCfg *cfg);

/* Computes total loss = alpha_repr * L_repr + alpha_kl * L_kl and analytical
 * gradients w.r.t. student ball reps and logits. Teacher weights are
 * normalized internally (uniform when NULL). grad buffers are overwritten.
 * Returns total loss (>= 0) or -1.0 on invalid args / non-finite data. */
double wubu_absorb_distill_grad(const WuBuAbsorbDistillCfg *cfg,
                                size_t n, uint32_t dim, uint32_t vocab,
                                const double *student_ball,
                                const double *student_logits,
                                const WuBuAbsorbDistillTeacher *teachers,
                                const double *teacher_weights,
                                size_t n_teachers,
                                double *grad_ball,
                                double *grad_logits,
                                double *loss_repr_out,
                                double *loss_kl_out);

/* ------------------------------------------------------------------------- *
 * Hyperbolic contrastive InfoNCE + relational distance preservation
 * ------------------------------------------------------------------------- */

typedef struct {
    double temperature;       /* InfoNCE temperature (> 0)                     */
    double eps;               /* numerical stability floor (> 0)               */
} WuBuAbsorbContrastCfg;

void wubu_absorb_contrast_default_cfg(WuBuAbsorbContrastCfg *cfg);

/* InfoNCE: each anchor i has one positive and n_neg negatives.
 * positive_ball [n, dim], negative_ball [n * n_neg, dim].
 * Writes mean gradient into grad_student [n, dim]; returns mean loss
 * (>= 0) or -1.0 on invalid args. */
double wubu_absorb_infonce_grad(const WuBuAbsorbContrastCfg *cfg,
                                size_t n, uint32_t dim, double curvature,
                                const double *student_ball,
                                const double *positive_ball,
                                const double *negative_ball,
                                size_t n_neg,
                                double *grad_student);

/* Relational distance preservation (stress):
 * L = 1/(n(n-1)) * sum_{i<j} (d_c(s_i,s_j) - d_c(t_i,t_j))^2.
 * Writes gradient into grad_student [n, dim]; returns L (>= 0) or -1.0. */
double wubu_absorb_relational_grad(size_t n, uint32_t dim, double curvature,
                                   double eps,
                                   const double *student_ball,
                                   const double *teacher_ball,
                                   double *grad_student,
                                   double *normalized_stress_out);

/* ------------------------------------------------------------------------- *
 * Progressive ball-grafting absorption (replay + anti-forgetting guard)
 * ------------------------------------------------------------------------- */

typedef struct {
    double   c_start;          /* starting ball curvature (> 0)                 */
    double   c_end;            /* annealed curvature (> 0)                      */
    size_t   warmup_steps;     /* steps to ramp graft radius to full (0=full)   */
    size_t   total_steps;      /* curvature anneal horizon (> 0)                */
    double   replay_fraction;  /* fraction of anchors replayed in (0, 1]        */
    double   lr;               /* tangent-space graft step size (> 0)           */
    double   forget_tol;       /* max tolerated anchor-loss increase (>= 0)    */
    double   max_norm_ratio;   /* interior bound on sqrt(c)*||x|| in (0, 1)     */
    double   eps;              /* numerical stability floor (> 0)               */
    uint64_t seed;             /* deterministic replay/selection seed           */
} WuBuAbsorbGraftCfg;

typedef struct {
    size_t   n_anchors;
    uint32_t dim;
    double  *anchors;          /* [n_anchors, dim] ball anchors                 */
    double  *student;          /* [n_anchors, dim] student ball reps            */
    double  *replay_weights;   /* [n_anchors] deterministic replay weights      */
    size_t   step;
    double   curvature;        /* current annealed curvature                    */
    double   radius_fraction;  /* current progressive graft radius fraction     */
    size_t   accepted_steps;
    size_t   rejected_steps;
    double   anchor_loss;      /* current replay anchor loss                    */
    double   best_anchor_loss; /* lowest anchor loss observed                   */
} WuBuAbsorbGraftState;

void wubu_absorb_graft_default_cfg(WuBuAbsorbGraftCfg *cfg);

int  wubu_absorb_graft_init(WuBuAbsorbGraftState *st,
                            size_t n_anchors, uint32_t dim,
                            const double *anchors,
                            const double *student,
                            const WuBuAbsorbGraftCfg *cfg);
void wubu_absorb_graft_free(WuBuAbsorbGraftState *st);

/* Deterministic progressive schedule: geometric curvature anneal + radius
 * ramp. Returns 0 on success, -1 on invalid args. */
int wubu_absorb_graft_schedule(const WuBuAbsorbGraftCfg *cfg, size_t step,
                               double *curvature_out,
                               double *radius_fraction_out);

/* One progressive graft step: selects a schedule-sized subset of new
 * targets, proposes tangent-space graft updates, evaluates anchor loss on a
 * deterministic replay subset, and accepts only when anchor loss does not
 * regress beyond forget_tol (otherwise rolls back). Returns 0 on success. */
int wubu_absorb_graft_step(WuBuAbsorbGraftState *st,
                           const WuBuAbsorbGraftCfg *cfg,
                           const double *new_targets, size_t n_new,
                           bool *accepted_out,
                           double *loss_before_out,
                           double *loss_after_out);

/* Replay anchor loss (weighted mean squared geodesic distance) used by the
 * forgetting guard. Returns -1.0 on invalid args. */
double wubu_absorb_anchor_loss(const double *student, const double *anchors,
                               const double *replay_weights,
                               size_t n_anchors, uint32_t dim,
                               double c, double eps, uint64_t step);

/* ------------------------------------------------------------------------- *
 * Built-in selftest
 * ------------------------------------------------------------------------- */

int wubu_absorb_selftest(void);

/* ------------------------------------------------------------------------- *
 * Single-entry live runtime hook
 *
 * Loads a student and teacher .wubu checkpoint, extracts their embedding
 * blocks, aligns the teacher into the student's interior Poincare ball and
 * (optionally) grafts the aligned ball rows back into the student checkpoint.
 * ------------------------------------------------------------------------- */

typedef struct {
    WuBuAbsorbAlignCfg align;  /* curvature/geometry alignment policy          */
    uint32_t n_rows;           /* anchor rows (0 => min vocab of checkpoints)  */
    uint32_t dim;              /* embedding columns (0 => min d_model)         */
    bool     write_back;       /* graft aligned ball rows into student embeds  */
} WuBuAbsorbRuntimeCfg;

typedef struct {
    uint32_t rows;
    uint32_t dim;
    double   cka_before;
    double   cka_after;
    double   scale;
    double   ortho_err;
    double   max_bn2;
    double   mean_tangent_err;
    double   mean_geodesic_err;
    bool     alignment_ok;
    bool     student_saved;
    bool     student_reloaded;
} WuBuAbsorbRuntimeReport;

int wubu_absorb_runtime_hook(const char *student_ckpt,
                             const char *teacher_ckpt,
                             const char *out_ckpt,
                             const WuBuAbsorbRuntimeCfg *cfg,
                             WuBuAbsorbRuntimeReport *out);

#endif /* WUBU_PLATO_ABSORB_H */