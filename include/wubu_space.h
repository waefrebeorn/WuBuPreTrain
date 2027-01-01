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

/* Exact layer-to-layer curvature transport between two Poincare balls:
 *   v = log_{c_from}^0(x);  v <- sqrt(c_from / c_to) * v  (exact curvature
 *   rescale of the tangent metric);  parallel transport P^{c_to}_{0->0}(v) is
 *   the identity at the origin;  y = exp_{c_to}^0(v) (retract into target ball).
 * The radial norm guard clamps c_to * ||y||^2 <= max_bn2 (<= 0 uses 1 - 1e-6).
 * Backward accumulates the exact analytical gradients w.r.t. x, c_from and c_to. */
int    wubu_curvature_transport_fwd(double c_from, double c_to,
                                    const double *x, double *out,
                                    double max_bn2, size_t d);
int    wubu_curvature_transport_bwd(double c_from, double c_to,
                                    const double *x, const double *dy,
                                    double *dx, double *dc_from, double *dc_to,
                                    double max_bn2, size_t d);

/* Exact analytical backward passes (verified by central finite differences) */
void   wubu_exp_map_zero_bwd(double c, const double *v, const double *dy,
                             double *dv_out, double *dc_out, size_t d);
void   wubu_log_map_zero_bwd(double c, const double *y, const double *dv,
                             double *dy_out, double *dc_out, size_t d);
/* Exact analytical backward for non-origin exp_x^c(v) w.r.t. x, v, c (W2500-0056). */
void   wubu_exp_map_x_bwd(double c, const double *x, const double *v, const double *dy,
                          double *dx_out, double *dv_out, double *dc_out, size_t d);
void   wubu_log_map_x_bwd(double c, const double *x, const double *y, const double *dv,
                          double *dx_out, double *dy_out, double *dc_out, size_t d);
void   wubu_mobius_add_bwd(double c, const double *u, const double *v, const double *dy,
                           double *du_out, double *dv_out, double *dc_out, size_t d);
void   wubu_mobius_matvec_bwd(double c, const double *M, const double *x, const double *dy,
                              double *dM_acc, double *dx_out, double *dc_out,
                              size_t out_d, size_t in_d);
void   wubu_conformal_factor_bwd(double c, const double *x, double dlam,
                                 double *dx_out, double *dc_out, size_t d);
double wubu_poincare_dist_bwd(double c, const double *x, const double *y, double dL_dd,
                              double *grad_x, double *grad_y, double *dc_out, size_t d);

/* Hyperbolic InfoNCE over an ordered [n x dim] Poincare-ball sequence.
 * Anchor i is paired with positive i+1 inside the same document; negatives
 * are the other same-document points. `doc_id` may be NULL (single document).
 * Returns the mean InfoNCE loss and, when `grad_out` is non-NULL, accumulates
 * dL/dball (ball coordinates, NOT tangent coordinates) into grad_out. */
double wubu_ball_infonce_loss_grad(double c, const double *ball, size_t n,
                                   uint32_t dim, const uint32_t *doc_id,
                                   double tau, double *grad_out);

/* Translate a per-token document reset mask into anchor document ids for the
 * live ball-InfoNCE objective.  Anchors are every `stride` tokens (position
 * k*stride with k*stride + stride < T).  The mask marks the first token of a
 * new document; returns the number of anchors written (<= K). */
size_t wubu_ball_infonce_anchor_doc_ids(const uint8_t *doc_reset_mask, size_t T,
                                        uint32_t stride, uint32_t *doc_id,
                                        size_t K);

/* Recall@1 of anchor i -> its positive i+1 under geodesic nearest neighbour
 * among the other same-document points. Returns [0,1] (0 when no pair). */
double wubu_ball_infonce_recall_at1(double c, const double *ball, size_t n,
                                    uint32_t dim, const uint32_t *doc_id);
void   wubu_thomas_gyration_bwd(double c, const double *u, const double *v, const double *w,
                                const double *dy, double *du_out, double *dv_out,
                                double *dw_out, double *dc_out, size_t d);
void   wubu_parallel_transport_bwd(double c, const double *x, const double *y,
                                   const double *v, const double *dy,
                                   double *dx_out, double *dy_out,
                                   double *dv_out, double *dc_out, size_t d);
void   wubu_ball_barrier(double c, double eps, const double *x, double *out, size_t d);
void   wubu_ball_barrier_bwd(double c, double eps, const double *x, const double *dy,
                             double *dx_out, double *dc_out, size_t d);

/* Lorentz hyperboloid model (sectional curvature -c): exact Poincare <-> hyperboloid
 * maps, Minkowski inner product and readout score.  The Poincare ball norm and the
 * hyperboloid time coordinate are clamped at the ball boundary so the inverse map
 * stays finite for points near d/dc. */
double wubu_lorentz_ball_limit(double c);
void   wubu_lorentz_poincare_to_hyperboloid(double c, const double *u, size_t d,
                                            double *x_s, double *x_t);
int    wubu_lorentz_hyperboloid_to_poincare(double c, double x_t, const double *x_s,
                                            size_t d, double *out);
double wubu_lorentz_minkowski_dot(double x_t, const double *x_s,
                                  double y_t, const double *y_s, size_t d);
/* Smooth projection of an ambient vector into B_c^d: u = x * L tanh(||x||/L) / ||x||. */
void   wubu_lorentz_project_to_ball(double c, const double *x, double *u, size_t d);
void   wubu_lorentz_project_to_ball_bwd(double c, const double *x, const double *du,
                                        double *dx_acc, size_t d);
/* Readout score = -<h(u), h(p)>_L (>= 1, larger = closer on the hyperboloid). */
double wubu_lorentz_score(double c, const double *u, const double *p, size_t d);
/* Exact analytic gradient of wubu_lorentz_score w.r.t. u and p (accumulating). */
double wubu_lorentz_score_bwd(double c, const double *u, const double *p,
                              double dscore, double *du_acc, double *dp_acc, size_t d);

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
    double  v_max;   /* AMSGrad max-of-variance monotone envelope (W2500-0545) */
    double  beta1;
    double  beta2;
    double  eps;
    int     t;
    int     normalise_v; /* 1 = amortize second moment over coordinates (W2500-0563) */
    int     use_amsgrad; /* 1 = monotone max-of-variance envelope (W2500-0545) */
    int     rectify;     /* 1 = RAdam variance rectification term r_t (W2500-0562) */
} WuBuRAdamState;

int  wubu_radam_init(WuBuRAdamState *st, size_t dim);
void wubu_radam_destroy(WuBuRAdamState *st);
void wubu_radam_step(WuBuRAdamState *st, double c, double *x, const double *euc_grad, double lr);

/* Plato's Key Level-2 adapter */
typedef struct {
    WuBuNestingChain chain;
} WuBuSpaceCtx;

WuBuNestLevel wubu_space_nest_level(WuBuSpaceCtx *ctx);

/* Wave 4B hyperbolic primitives (W2500-0026, W2500-0052, W2500-0076, W2500-0099, W2500-1710) */

/* Mobius matrix-vector projection: out = exp_0^c(M * log_0^c(x)) (W2500-0026). */
void wubu_mobius_matvec_f32(double c, const float *M, const double *x,
                            size_t rows, size_t cols, double *out);
void wubu_mobius_matvec_f32_bwd(double c, const float *M, const double *x,
                                const double *d_out, size_t rows, size_t cols,
                                double *dM_acc, double *dx_out);

/* SIMD float32 exp_0^c and log_0^c for DH<=32 (and arbitrary d) (W2500-0052). */
void wubu_exp_map_zero_f32_simd(float c, const float *v, float *out, size_t d);
void wubu_log_map_zero_f32_simd(float c, const float *x, float *out, size_t d);

/* Klein-Poincare Einstein midpoint readout across n_heads balls of dim d_head (W2500-0076). */
void wubu_einstein_midpoint_heads(double c, const double *heads, const double *weights,
                                  size_t n_heads, size_t d_head, double *out);
void wubu_einstein_midpoint_heads_bwd(double c, const double *heads, const double *weights,
                                      const double *d_out, size_t n_heads, size_t d_head,
                                      double *d_heads_out, double *d_weights_out,
                                      double *d_c_out);

/* Initialize WuBuNestingChain shell curvatures geometrically c_k = c0 * ratio^k (W2500-0099). */
void wubu_nesting_init_golden_curvatures(WuBuNestingChain *chain, double c0, double ratio);

/* AVX-512F / AVX2+FMA fast Pade-(7/6) tanhf for Euclidean SSM and softcap paths (W2500-1710). */
void wubu_fast_tanh_f32_simd(const float *in, float *out, size_t n);


/* Wave 5B hyperbolic architecture primitives (W2500-0002, 0003, 0013, 0016, 0019) */
double wubu_safe_softplus(double x);
double wubu_curvature_cosine_anneal(double alpha_init, double alpha_target,
                                    double progress, double c_min);
double wubu_curvature_floor_shell(double c_min_base, double c_min_ratio, uint32_t layer_idx);
double wubu_curvature_floor_dmodel(double c_min_base, uint32_t d_model, uint32_t ref_d);
void   wubu_mobius_add_f32_dacc(double c, const float *x, const float *y,
                                float *out, size_t d);

/* Wave 6B hyperbolic architecture primitives (W2500-0006, 0022, 0029, 0033, 0036, 0044, 0067) */
double wubu_chain_curvature_interp(const WuBuNestingChain *chain, double t);
void   wubu_mobius_scale(double c, const double *u, double alpha, double *out, size_t d);
void   wubu_gyroline(double c, const double *a, const double *b, double t, double *out, size_t d);
void   wubu_gyrobeam(double c, const double *const *points, size_t n, double *out, size_t d);
void   wubu_gyro_contract_avx2(const float *u, const float *v, size_t d,
                               float *out_un2, float *out_dot);
void   wubu_exp_map_zero_bounded(double c, const double *v, double *out, size_t d);
void   wubu_mobius_step(double c, const double *p, const double *u, double r,
                        double tangent_beta, double *out, size_t d);

/* Wave 6B Riemannian optimizer primitives (W2500-0547, 0548, 0550, 0551, 0552, 0578, 0581) */
void   wubu_boundary_repulsion(double c, const double *x, size_t d, double beta, double *euc_grad);
void   wubu_riemannian_weight_decay(double c, double lr, double wd, double *x, size_t d);
double wubu_riemannian_grad_norm(double c, const double *x, const double *g, size_t d);
double wubu_curvature_floor_schedule(double c_min_base, double step, double total_steps);
double wubu_curvature_upper_clamp(double c, double c_max_base, double ratio, uint32_t layer);
/* Symmetric positive-definite inverse square root from the Jacobi
 * eigendecomposition (iters = max sweeps, <= 0 selects the default). */
int    wubu_matrix_inv_sqrt_sym(const double *A, double *out, size_t d, int iters);
int    wubu_jacobi_eigh_sym(const double *A, double *V, double *w, size_t d);

/* On-manifold ball flow matching (WuBuMath test_wubu_flow_matching contract). */
void   wubu_ball_flow_geodesic(double c, const double *x0, const double *x1,
                               double t, double *out, size_t d);
void   wubu_ball_flow_target_velocity(double c, const double *x0, const double *x1,
                                      double t, double *v_out, size_t d);
void   wubu_ball_flow_transport(double c, const double *x0, const double *x1,
                                const double *v0, double *v1, size_t d);
double wubu_ball_flow_lorentz_residual(double c, const double *p, const double *v, size_t d);
void   wubu_ball_flow_tangent_project(double c, const double *p, double *v, size_t d);
void   wubu_ball_flow_tangent_noise(double c, double *x, size_t d, double sigma, uint64_t seed);
typedef void (*WuBuBallFlowVelocityFn)(const double *x, double t, double *v, void *ctx);
void   wubu_ball_flow_heun_step(double c, const double *x, double *x_next,
                                double t, double dt, WuBuBallFlowVelocityFn fn,
                                void *ctx, size_t d);
int    wubu_ball_flow_heun_path(double c, const double *x0, const double *x1,
                                double *path, int steps, size_t d,
                                double *out_off_manifold);
double wubu_ball_flow_loss_bwd(const float *w, const float *b, const float *wt,
                               const float *h, size_t T, size_t D, double c,
                               double noise, uint64_t seed, int steps,
                               double *gw, double *gb, double *gwt,
                               float *dh, int compute_grad,
                               double *out_off_manifold);

/* Hyperbolic VAE on the Poincare ball (WuBuMath test_wubu_hvae /
 * test_wubu_hvae_kl contract): wrapped-normal sampling from tangent noise at
 * mu mapped by exp_mu, conformal-Jacobian log density, and the closed-form
 * tangent-space (log_0) diagonal-Gaussian KL. */
void   wubu_hvae_sample(double c, const double *mu, double sigma, double *z,
                        size_t d, uint64_t seed);
double wubu_hvae_log_density(double c, const double *z, const double *mu,
                             double sigma, size_t d);
double wubu_hvae_kl(double c, const double *mu_q, double sigma_q,
                    const double *mu_p, double sigma_p, size_t d);
double wubu_hvae_kl_prior(double c, const double *mu, double sigma, size_t d);
/* Live variational bottleneck on the final hidden state: reparameterize
 * h_t <- exp_{mu_t}(sigma * eps_t) with mu_t the ball projection of
 * h_t / sqrt(D); returns the mean prior KL. `mu_out`/`vnoise_out` hold the
 * per-token cache for `wubu_ball_vae_backward`. */
double wubu_ball_vae_forward(double c, float *h, size_t T, size_t D, double sigma,
                             uint64_t seed, double *mu_out, double *vnoise_out,
                             double *out_max_bn2);
void   wubu_ball_vae_backward(double c, const double *mu, const double *vnoise,
                              const float *h_in, size_t T, size_t D, double sigma,
                              double weight, const float *dz, float *dh);

#endif /* WUBU_SPACE_H */
