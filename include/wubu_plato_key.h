/*
 * wubu_plato_key.h -- Plato's Key v2: Unified 4-Scale Nesting + Named Byte Budgets.
 *
 * Unifies:
 *   - Plato's Key 4-scale morphism: y = T_up( F_local( T_down(x) ) )
 *   - Named byte budgets (aligned with waefrebeorn/WuBuHIVE wb_budget.h)
 *   - Golden-ratio curvature/scale invariants (c_i * s_i^2 = 1)
 */
#ifndef WUBU_PLATO_KEY_H
#define WUBU_PLATO_KEY_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define WUBU_PHI 1.618033988749894848204586834365638118
#define WUBU_BUDGET_MAX 16

typedef enum {
    WUBU_SCALE_REGISTER = 0,
    WUBU_SCALE_TILING   = 1,
    WUBU_SCALE_MANIFOLD = 2,
    WUBU_SCALE_HIVE     = 3
} WuBuScaleKind;

typedef struct {
    double curvature_c;
    double scale_s;
    size_t budget_bytes;
    size_t active_bytes;
    size_t outer_units;
    size_t inner_units;
} WuBuScaleInvariant;

/* Named byte budget tracker (aligned with WuBuHIVE wb_budget.h) */
typedef struct {
    const char *name;
    size_t      limit;
    size_t      used;
    size_t      peak;
    int         over;
} WuBuNamedBudget;

typedef struct {
    WuBuNamedBudget entries[WUBU_BUDGET_MAX];
    int             count;
} WuBuBudgetSet;

void             wubu_budget_init(WuBuBudgetSet *bs);
WuBuNamedBudget *wubu_budget_declare(WuBuBudgetSet *bs, const char *name, size_t limit);
void             wubu_budget_charge(WuBuNamedBudget *b, size_t bytes);
void             wubu_budget_release(WuBuNamedBudget *b, size_t bytes);
bool             wubu_budget_any_over(const WuBuBudgetSet *bs);

typedef int (*wubu_pack_fn)(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap);
typedef int (*wubu_step_fn)(void *ctx, void *inner_buf);
typedef int (*wubu_unpack_fn)(void *ctx, const void *inner_buf, void *outer_out);

typedef struct WuBuNestLevel {
    const char           *name;
    WuBuScaleKind         scale;
    WuBuScaleInvariant    inv;
    void                 *ctx;
    wubu_pack_fn          pack;
    wubu_step_fn          step;
    wubu_unpack_fn        unpack;
    uint64_t              calls;
    struct WuBuNestLevel *child;
} WuBuNestLevel;

double wubu_golden_curvature(int level_idx);
double wubu_golden_scale(int level_idx);

WuBuScaleInvariant wubu_invariant_make(int level_idx,
                                       size_t budget_bytes,
                                       size_t active_bytes,
                                       size_t outer_units,
                                       size_t inner_units);

bool wubu_invariant_check(const WuBuScaleInvariant *inv, double tol);

int wubu_nest_execute(WuBuNestLevel *lvl,
                      const void *outer_in,
                      void *inner_buf,
                      size_t inner_cap,
                      void *outer_out);

const char *wubu_scale_name(WuBuScaleKind kind);

/* ═══════════════════════════════════════════════════════════════════════════
 * Plato's Key Manifold Absorption & Multi-Teacher Hyperbolic Distillation
 *
 * Projects external open base-model embeddings and teacher distributions into
 * WuBu's nested Poincare ball manifold:
 *   1. Hyperbolic Procrustes / Orthogonal Alignment (wubu_plato_align_tangent)
 *   2. Linear & Hyperbolic CKA similarity metric    (wubu_plato_cka_score)
 *   3. Multi-Teacher Geodesic + Temp-Scaled KL Loss (wubu_plato_distill_loss_grad)
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double c_target;             /* target Poincare ball curvature (> 0)     */
    double max_norm_ratio;       /* interior clamp ratio in (0, 1), e.g. 0.85*/
    double eps;                  /* numerical stability floor (e.g. 1e-12)   */
    bool   student_is_hyperbolic;/* if true, apply log_0^{c_target} to E_stu */
    bool   fit_scale;            /* if true, solve optimal isotropic scale   */
} WuBuPlatoAlignCfg;

typedef struct {
    double scale;                /* fitted isotropic tangent scale           */
    double ortho_err;            /* ||R^T R - I||_F orthogonality check      */
    double mean_tangent_err;     /* mean ||s * E_t R - Y_s||_2               */
    double mean_geodesic_err;    /* mean d_c(exp_0(v_i), y_ball_i)           */
    double max_bn2;              /* max c * ||x||^2 of aligned ball points   */
    double cka_before;           /* CKA(E_teacher, E_student) before align   */
    double cka_after;            /* CKA(aligned_ball, E_student_ball) after  */
} WuBuPlatoAlignReport;

void wubu_plato_align_default_cfg(WuBuPlatoAlignCfg *cfg);

/* Hyperbolic Procrustes / Orthogonal Alignment:
 * Maps E_teacher [n, dim] into WuBu's tangent space at origin via one-sided
 * Jacobi SVD orthogonal alignment against anchor E_student [n, dim], then
 * lifts onto B_{c_target}^{dim} via exp_0^{c_target}.
 * R_out [dim, dim] and aligned_ball_out [n, dim] may be NULL if unneeded.
 * Returns 0 on success, -1 on invalid args / OOM. */
int wubu_plato_align_tangent(const WuBuPlatoAlignCfg *cfg,
                             size_t n, uint32_t dim,
                             const float *e_teacher,
                             const float *e_student,
                             float *r_out,
                             float *aligned_ball_out,
                             WuBuPlatoAlignReport *report_out);

/* Apply an already-fitted orthogonal alignment matrix R [dim, dim] and scale
 * to new teacher embeddings e_in [n, dim], lifting onto B_{c_target}^{dim}. */
int wubu_plato_apply_alignment(const WuBuPlatoAlignCfg *cfg,
                               size_t n, uint32_t dim,
                               const float *e_in,
                               const float *r_mat,
                               double scale,
                               float *aligned_ball_out);

/* Linear & Hyperbolic CKA similarity in [0, 1].
 * - If c_x > 0, X is mapped from B_{c_x}^{dx} via log_0^{c_x}; else Euclidean.
 * - If c_y > 0, Y is mapped from B_{c_y}^{dy} via log_0^{c_y}; else Euclidean.
 * - If use_geodesic_gram is true, computes doubly-centered geodesic-RBF CKA
 *   with bandwidth sigma (> 0); otherwise computes tangent-space Linear CKA.
 * Returns CKA in [0, 1], or -1.0 on error. */
double wubu_plato_cka_score(size_t n,
                            const float *x, uint32_t dx, double c_x,
                            const float *y, uint32_t dy, double c_y,
                            bool use_geodesic_gram, double sigma);

typedef struct {
    double       weight;          /* non-negative teacher weight w_k         */
    const float *ball_repr;       /* [n, dim] aligned teacher ball vecs (opt)*/
    const float *logits;          /* [n, vocab] teacher logits (optional)    */
} WuBuPlatoTeacherView;

typedef struct {
    double c;                     /* Poincare ball curvature (> 0)           */
    double temperature;           /* KL softmax temperature T (> 0)          */
    double alpha_repr;            /* weight on 0.5 * d_c(x_s, x_t)^2 loss    */
    double alpha_kl;              /* weight on T^2 * KL(p_t || q_s) loss     */
    double eps;                   /* numerical stability floor               */
} WuBuPlatoDistillCfg;

void wubu_plato_distill_default_cfg(WuBuPlatoDistillCfg *cfg);

/* Multi-Teacher Representation + Temperature-Scaled KL Logit Distillation.
 * Computes exact total loss = L_repr + L_kl and accumulates analytical
 * gradients into grad_x_s [n, dim] (if non-NULL) and grad_z_s [n, vocab]
 * (if non-NULL). Caller zeroes or initializes grad buffers as desired
 * (this function overwrites grad_x_s / grad_z_s cleanly).
 * Returns total loss (>= 0), or -1.0 on error. */
double wubu_plato_distill_loss_grad(const WuBuPlatoDistillCfg *cfg,
                                    size_t n, uint32_t dim, uint32_t vocab,
                                    const float *x_student,
                                    const float *z_student,
                                    const WuBuPlatoTeacherView *teachers,
                                    size_t n_teachers,
                                    float *grad_x_student,
                                    float *grad_z_student,
                                    double *loss_repr_out,
                                    double *loss_kl_out);

/* Built-in selftest invoked by ./wubu --plato-key-selftest */
int wubu_plato_key_selftest(void);

#endif /* WUBU_PLATO_KEY_H */
