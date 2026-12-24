/*
 * wubu_space.h -- Level 2: WuBuSpace / WuBuNesting (Geometric/Manifold Nesting).
 *
 * Aligned with WuBuMath / WuBuNestingGift.lean & BallClosureND.lean:
 *   - Golden-ratio phi-scaled Poincare ball hierarchy:
 *       B_{c_0}^{d_0} -> B_{c_1}^{d_1} -> ... -> B_{c_{K-1}}^{d_{K-1}}
 *     with c_i = phi^(i - 2), s_i = 1 / sqrt(c_i), so c_i * s_i^2 = 1.
 *   - Exact n-dimensional Mobius addition, exp_0 / log_0 maps, conformal factor,
 *     Poincare distance, isometric shell transition T_{i->j}, and Riemannian SGD
 *     retraction preserving strict ball closure (c * ||x||^2 < 1).
 */
#ifndef WUBU_SPACE_H
#define WUBU_SPACE_H

#include <stddef.h>
#include <stdbool.h>
#include "wubu_plato_key.h"

#define WUBU_MAX_SHELLS 8
#define WUBU_BALL_EPS   1e-5

typedef struct {
    size_t dim;
    double c;   /* Curvature c_i > 0 */
    double s;   /* Scale s_i = 1 / sqrt(c_i) */
} WuBuBallShell;

typedef struct {
    size_t        num_shells;
    WuBuBallShell shells[WUBU_MAX_SHELLS];
} WuBuNestingChain;

/* Build a golden-ratio NestingChain with dims[0..num_shells-1]. */
int wubu_chain_init_golden(WuBuNestingChain *chain, const size_t *dims, size_t num_shells);

/* Exact double-precision Poincare ball geometry. */
double wubu_vec_norm_sq(const double *x, size_t d);
double wubu_vec_dot(const double *x, const double *y, size_t d);
bool   wubu_ball_contains(double c, const double *x, size_t d);
double wubu_conformal_factor(double c, const double *x, size_t d);
void   wubu_ball_project(double c, double *x, size_t d, double eps);

void   wubu_mobius_add(double c, const double *u, const double *v, double *out, size_t d);
void   wubu_exp_map_zero(double c, const double *v, double *out, size_t d);
void   wubu_log_map_zero(double c, const double *y, double *out, size_t d);
double wubu_poincare_dist(double c, const double *x, const double *y, size_t d);

/* Isometric shell transition T_{i->j}: preserves (1/s_i)*d_{c_i}(x,y) == (1/s_j)*d_{c_j}(T(x),T(y))
 * when d_to >= d_from (zero-padded isometric embedding). If d_to < d_from, projects cleanly inside B_{c_to}. */
void   wubu_shell_transition(const WuBuBallShell *from,
                             const WuBuBallShell *to,
                             const double *x_in,
                             double *x_out);

/* Riemannian gradient descent step on B_c^d:
 *   grad_R = ((1 - c*||x||^2)^2 / 4) * euc_grad
 *   x_new  = proj(x (+) exp_0(-lr * grad_R))
 */
void   wubu_riemannian_sgd_step(double c, double *x, const double *euc_grad, double lr, size_t d);

/* Float32 helpers used inside neural pretraining layers (exact ball closure). */
void   wubu_f32_exp_map_zero(float c, const float *v, float *out, size_t d);
void   wubu_f32_log_map_zero(float c, const float *y, float *out, size_t d);
void   wubu_f32_mobius_add(float c, const float *u, const float *v, float *out, size_t d);
void   wubu_f32_ball_project(float c, float *x, size_t d);
void   wubu_f32_riemannian_update(float c, float *x, const float *euc_grad, float lr, size_t d);
float  wubu_f32_max_ball_radius_sq(float c, const float *x, size_t d);

/* Plato's Key Level-2 context: embed tangent vector into shell 0, transition
 * through all shells of a WuBuNestingChain, and log-map back to tangent space. */
typedef struct {
    WuBuNestingChain chain;
    double           mobius_shift_scale;
} WuBuSpaceCtx;

WuBuNestLevel wubu_space_nest_level(WuBuSpaceCtx *ctx);

#endif /* WUBU_SPACE_H */
