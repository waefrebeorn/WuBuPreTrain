/*
 * wubu_space.h -- Level 2: WuBuSpace (Exact WuBuMath Hyperbolic Geometry & Differentiable Ops).
 *
 * Grounded directly in WuBuMath (PoincareBall.lean, HyperbolicGyration.lean,
 * NestedHyperbolicSpaces.lean, wubu_parallel_transport.c, wubu_einstein_midpoint.c,
 * wubu_riemannian_adam.c):
 *   - Conformal factor lambda_c(x) = 2 / (1 - c ||x||^2), metric g_x = lambda_c(x)^2 I
 *   - Exact Mobius addition u (+)_c v + analytical backward (du, dv, dc)
 *   - Exact closed-form Thomas gyration gyr[u, v]w (orthogonal on R^d)
 *   - Exact non-origin exp_x^c(v), log_x^c(y), and parallel transport P_{x->y}(v)
 *   - Exact origin exp_0^c(v), log_0^c(y) + analytical backward (dv/dy, dc)
 *   - Exact Mobius matrix-vector product M (x)_c x + analytical backward (dM, dx, dc)
 *   - Exact Einstein midpoint (Klein-Poincare gyrocentroid)
 *   - Learnable orthogonal SO(d) rotation via Cayley transform R = (I-A)(I+A)^{-1}
 *     + analytical backward dL/dP
 *   - True Riemannian Adam with parallel transport P_{x_old -> x_new}(m) and
 *     non-origin exp_x retraction (no boundary clamping wall!).
 */
#ifndef WUBU_SPACE_H
#define WUBU_SPACE_H

#include <stddef.h>
#include <stdbool.h>
#include "wubu_plato_key.h"

#define WUBU_MAX_SHELLS 8
#define WUBU_BALL_EPS   1e-6

typedef struct {
    size_t dim;
    double c;
    double s;
} WuBuBallShell;

typedef struct {
    size_t        num_shells;
    WuBuBallShell shells[WUBU_MAX_SHELLS];
} WuBuNestingChain;

int    wubu_chain_init_golden(WuBuNestingChain *chain, const size_t *dims, size_t num_shells);

/* Core Poincare ball geometry (exact double precision) */
double wubu_vec_norm_sq(const double *x, size_t d);
double wubu_vec_dot(const double *x, const double *y, size_t d);
bool   wubu_ball_contains(double c, const double *x, size_t d);
double wubu_conformal_factor(double c, const double *x, size_t d);
void   wubu_ball_project(double c, double *x, size_t d, double eps);

void   wubu_mobius_add(double c, const double *u, const double *v, double *out, size_t d);
/* Fused Mobius addition + output squared norm ||u (+)_c v||^2 in one pass (W2500-0018). */
double wubu_mobius_add_norm2(double c, const double *u, const double *v, double *out, size_t d);
/* Branch-free AVX2 float32 Mobius addition with scalar tail/fallback (W2500-0020). */
void   wubu_mobius_add_avx2(float c, const float *u, const float *v, float *out, size_t d);
/* Differentiable gyrovector norm clipping sqrt(c)||u|| <= r_max (W2500-0023). */
void   wubu_gyro_norm_clip(double c, double r_max, const double *u, double *out, size_t d);
void   wubu_gyro_norm_clip_bwd(double c, double r_max, const double *u, const double *dy,
                               double *du_out, double *dc_out, size_t d);
void   wubu_thomas_gyration(double c, const double *u, const double *v, const double *w, double *out, size_t d);

/* Exact origin & non-origin exp / log / parallel transport / distance */
void   wubu_exp_map_zero(double c, const double *v, double *out, size_t d);
void   wubu_log_map_zero(double c, const double *y, double *out, size_t d);
void   wubu_exp_map_x(double c, const double *x, const double *v, double *out, size_t d);
void   wubu_log_map_x(double c, const double *x, const double *y, double *out, size_t d);
void   wubu_parallel_transport(double c, const double *x, const double *y, const double *v, double *out, size_t d);
double wubu_poincare_dist(double c, const double *x, const double *y, size_t d);

/* Exact Einstein midpoint (Klein-Poincare gyrocentroid) */
void   wubu_einstein_midpoint_poincare(double c,
                                       const double *const *points,
                                       const double *weights,
                                       int num_points,
                                       double *out,
                                       size_t d);

/* Exact Mobius matrix-vector product: out = M (x)_c x, where M is [out_d x in_d] */
void   wubu_mobius_matvec(double c, const double *M, const double *x, double *out, size_t out_d, size_t in_d);

/* Isometric shell transition with optional orthogonal rotation R [d_to x d_to] */
void   wubu_shell_transition(const WuBuBallShell *from,
                             const WuBuBallShell *to,
                             const double *R_opt,
                             const double *x_in,
                             double *x_out);

/* Exact analytical backward passes (verified by central finite differences) */
void   wubu_exp_map_zero_bwd(double c, const double *v, const double *dy,
                             double *dv_out, double *dc_out, size_t d);
void   wubu_log_map_zero_bwd(double c, const double *y, const double *dv,
                             double *dy_out, double *dc_out, size_t d);
/* Exact analytical backward for non-origin exp_x^c(v) w.r.t. x, v, c (W2500-0056). */
void   wubu_exp_map_x_bwd(double c, const double *x, const double *v, const double *dy,
                          double *dx_out, double *dv_out, double *dc_out, size_t d);
void   wubu_mobius_add_bwd(double c, const double *u, const double *v, const double *dy,
                           double *du_out, double *dv_out, double *dc_out, size_t d);
void   wubu_mobius_matvec_bwd(double c, const double *M, const double *x, const double *dy,
                              double *dM_acc, double *dx_out, double *dc_out,
                              size_t out_d, size_t in_d);

/* Learnable SO(d) orthogonal rotation via Cayley map: A = 0.5*(P - P^T), R = (I-A)(I+A)^{-1} */
int    wubu_cayley_so_forward(const double *P, double *R, size_t d);
int    wubu_cayley_so_backward(const double *P, const double *R, const double *dR, double *dP_acc, size_t d);
double wubu_orthogonality_error(const double *R, size_t d);

/* Learnable curvature reparameterization: c = softplus(alpha) + c_min */
double wubu_curvature_from_raw(double alpha, double c_min);
double wubu_curvature_d_raw(double alpha);
double wubu_raw_from_curvature(double c, double c_min);

/* True Riemannian Adam state & step on B_c^d (parallel transport + exp_x) */
typedef struct {
    size_t  dim;
    double *m;       /* First moment in T_x B_c^d */
    double  v;       /* Second moment (Riemannian squared norm scalar) */
    double  beta1;
    double  beta2;
    double  eps;
    int     t;
} WuBuRAdamState;

int  wubu_radam_init(WuBuRAdamState *st, size_t dim);
void wubu_radam_destroy(WuBuRAdamState *st);
void wubu_radam_step(WuBuRAdamState *st, double c, double *x, const double *euc_grad, double lr);

/* Plato's Key Level-2 adapter */
typedef struct {
    WuBuNestingChain chain;
} WuBuSpaceCtx;

WuBuNestLevel wubu_space_nest_level(WuBuSpaceCtx *ctx);

#endif /* WUBU_SPACE_H */
