/*
 * wubu_riemann_opt.h -- WuBu Riemannian Optimizer, Curvature Scheduling &
 * Manifold Stability Suite (W2500-2600 .. W2500-2634).
 *
 * Self-contained C11 API for optimization on nested Poincare balls B_c^d:
 *   - Riemannian AdamW with exact parallel transport of first and second
 *     moment fields across nested ball curvatures (W2500-2600 .. 2605)
 *   - Riemannian Muon with tangent-space Newton-Schulz orthogonalization
 *     (W2500-2606 .. 2610)
 *   - SOAP / Shampoo Kronecker preconditioning on hyperbolic tangent blocks
 *     (W2500-2611 .. 2615)
 *   - Adaptive shell-curvature homeostat, boundary repulsion barrier and
 *     curvature scheduling (W2500-2616 .. 2622)
 *   - K-FAC diagonal and low-rank Fisher scaling (W2500-2623 .. 2625)
 *   - Gradient-noise-scale batch-size and LR controllers (W2500-2626 .. 2628)
 *   - Manifold exponential moving average via the Einstein midpoint
 *     (W2500-2629 .. 2630)
 *   - Stability, line-search, finite-difference and telemetry primitives
 *     (W2500-2631 .. 2634)
 *
 * Every curvature, floor, gain, decay, damping, threshold and radius lives in
 * a caller-supplied configuration struct or tensor.  Nothing in this module
 * hardcodes a manifold constant or optimizer hyperparameter.
 */
#ifndef WUBU_RIEMANN_OPT_H
#define WUBU_RIEMANN_OPT_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Objective evaluated at a point x in a Poincare ball. */
typedef double (*WuBuRiemObjectiveFn)(const double *x, size_t d, void *ctx);

/* ------------------------------------------------------------------------ */
/* Geometry helpers                                                          */
/* ------------------------------------------------------------------------ */

double wubu_riem_conformal(double c, const double *x, size_t d);
void   wubu_riem_project(double c, double *x, size_t d, double margin);
void   wubu_riem_exp_map(double c, const double *x, const double *v, double *out, size_t d);
void   wubu_riem_log_map(double c, const double *x, const double *y, double *out, size_t d);
void   wubu_riem_mobius_add(double c, const double *u, const double *v, double *out, size_t d);
void   wubu_riem_parallel_transport(double c, const double *x, const double *y,
                                    const double *v, double *out, size_t d);
double wubu_riem_distance(double c, const double *x, const double *y, size_t d);
double wubu_riem_tangent_norm(double c, const double *x, const double *v, size_t d);

/* Shared host/device arithmetic for the conformal optimizer terms below.
 * The CPU optimizer (src/wubu_model.c) and the CUDA AdamW kernel
 * (src/wubu_gpu_kernels.cu) both call these inline helpers so their formulas
 * cannot drift.  t_min is a configurable positive lower clamp on
 * (1 - c x^2) for coordinates that leave the ball: without it those
 * coordinates would drop to ~0 learning rate and freeze. */
#if defined(__CUDACC__)
#define WUBU_CONFORMAL_INLINE __host__ __device__ static inline
#else
#define WUBU_CONFORMAL_INLINE static inline
#endif

WUBU_CONFORMAL_INLINE double wubu_riem_conformal_t_min(double c, double x,
                                                       double t_min)
{
    if (!isfinite(c) || c <= 0.0) return 1.0;
    double floor = (isfinite(t_min) && t_min > 0.0) ? t_min : 1e-12;
    if (!isfinite(x)) return floor;
    double t = 1.0 - c * x * x;
    if (!isfinite(t)) return floor;
    if (t < floor) t = floor;
    if (t > 1.0) t = 1.0;
    return t;
}

WUBU_CONFORMAL_INLINE double wubu_riem_conformal_lr_scale_min(double c,
                                                             double x,
                                                             double exponent,
                                                             double t_min)
{
    if (!isfinite(exponent) || exponent == 0.0) return 1.0;
    if (!isfinite(c) || c <= 0.0 || !isfinite(x)) return 1.0;
    double t = wubu_riem_conformal_t_min(c, x, t_min);
    double v = (exponent == 1.0) ? t : pow(t, exponent);
    if (!isfinite(v) || v < 0.0) v = 0.0;
    if (v > 1.0) v = 1.0;
    return v;
}

WUBU_CONFORMAL_INLINE double wubu_riem_clip_tangent_coord_min(double c,
                                                             double x,
                                                             double g,
                                                             double max_norm,
                                                             double t_min)
{
    if (!isfinite(c) || c <= 0.0) return g;
    if (!isfinite(max_norm) || max_norm <= 0.0) return g;
    if (!isfinite(x) || !isfinite(g)) return 0.0;
    double t = wubu_riem_conformal_t_min(c, x, t_min);
    double lam = 2.0 / t;
    if (!isfinite(lam) || !(lam > 0.0)) lam = 2.0;
    double rn = fabs(g) / lam;
    if (rn > max_norm) g *= max_norm / rn;
    return g;
}

/* WuBuMath LRSCHED/HCLIP properties expressed in the live optimizer.
 *
 * Conformal LR damping for a single ball coordinate x in B_c:
 *   lambda(x) = 2 / (1 - c x^2),  lambda(0) = 2
 *   scale(x)  = (lambda(0) / lambda(x))^exponent = (1 - c x^2)^exponent
 * so the origin keeps the scheduled LR (scale 1) and boundary points receive a
 * strictly smaller step for exponent > 0.  Matches the scheduled LR returned
 * by wubu_lr_warmup_cosine (the caller multiplies the two).
 */
double wubu_riem_conformal_lr_scale(double c, double x, double exponent);

/* Per-coordinate conformal tangent clip: for each coordinate independently,
 * clip g[i] so lambda(x[i]) * |g[i]| = ||g_R||_{x[i]} <= max_norm, i.e. the
 * Euclidean gradient is clipped in conformal coordinates.  Returns the largest
 * post-clip Riemannian norm (0 when arguments are inert). */
double wubu_riem_clip_tangent_coords(double c, const double *x, double *g,
                                     size_t d, double max_norm);
/* Alpha-weighted Einstein midpoint on the ball B_c^d.  Returns 0 when the
 * midpoint was written to out and -1 when the arguments are inert or the
 * arena/heap scratch could not be allocated (out is then left UNWRITTEN, so
 * callers must check the status before reading out). */
int wubu_riem_einstein_midpoint(double c, const double *const *points,
                                const double *weights, size_t n_points,
                                double *out, size_t d);

/* ------------------------------------------------------------------------ */
/* Riemannian AdamW (W2500-2600 .. W2500-2605)                              */
/* ------------------------------------------------------------------------ */

typedef struct {
    double beta1;
    double beta2;
    double eps;
    double weight_decay;
    double max_tangent_norm;
    double ball_margin;
    int    use_amsgrad;
} WuBuRiemAdamCfg;

typedef struct {
    size_t   dim;
    double   beta1;
    double   beta2;
    double   eps;
    double   weight_decay;
    double   max_tangent_norm;
    double   ball_margin;
    int      use_amsgrad;
    double  *m;        /* first moment in T_x B_c^d */
    double  *v_root;   /* signed tangent root of the diagonal second moment */
    double  *v_max;    /* monotone AMSGrad envelope */
    double   c_prev;   /* curvature the tangent frame was built for */
    uint64_t t;
} WuBuRiemAdam;

void wubu_riem_adam_cfg_default(WuBuRiemAdamCfg *cfg);
int  wubu_riem_adam_init(WuBuRiemAdam *st, const WuBuRiemAdamCfg *cfg, size_t dim);
void wubu_riem_adam_destroy(WuBuRiemAdam *st);
int  wubu_riem_adam_step(WuBuRiemAdam *st, double c, double *x, const double *euc_grad, double lr);
int  wubu_riem_adam_rebind_curvature(WuBuRiemAdam *st, double c_new);

/* Full-vector Riemannian AdamW over a table of ball points (vocabulary
 * embedding and readout rows). Each row is one point in B_c^dim. The update
 * uses the tangent-space gradient, parallel-transported first/second moments,
 * a retraction (exp map) and decoupled geodesic weight decay. The moments are
 * stored in the same layout as the caller's float parameter table so existing
 * checkpoint serialization round-trips the optimizer state exactly. */
typedef struct {
    double beta1;
    double beta2;
    double eps;
    double weight_decay;
    double max_tangent_norm;
    double ball_margin;
    double lr_exp;     /* conformal LR exponent (<= 0 disables) */
    double lr_floor;   /* positive floor on (1 - c ||x||^2) */
} WuBuRiemAdamWRowsCfg;

int  wubu_riem_adamw_rows_step(double c, float *rows, float *m_state,
                               float *v_state, const double *grad,
                               size_t n_rows, size_t dim, double lr,
                               double inv_bc1, double inv_bc2,
                               double clip_scale,
                               const WuBuRiemAdamWRowsCfg *cfg);

/* Riemannian SGD with momentum over a table of ball points, ported from the
 * WuBuMath wubu_sgd_step_hyperbolic step. Each row is a point in B_c^dim:
 * project, clip the Euclidean gradient, add weight decay, map into the
 * tangent space, update the momentum buffer there, retract with Mobius
 * addition and re-project inside the ball. The momentum buffer is a float
 * table in the caller's parameter layout so checkpoints round-trip it. */
typedef struct {
    double momentum;
    double weight_decay;
    double max_grad_norm;
    double ball_margin;
} WuBuRiemSgdRowsCfg;

int  wubu_riem_sgd_rows_step(double c, float *rows, float *momentum_state,
                             const double *grad, size_t n_rows, size_t dim,
                             double lr, double clip_scale,
                             const WuBuRiemSgdRowsCfg *cfg);

/* Optimizer selection for the retained ball parameters (embedding/readout
 * rows): AdamW (matched control) or the WuBuMath Riemannian SGD step. */
typedef enum {
    WUBU_BALL_OPT_ADAMW = 0,
    WUBU_BALL_OPT_RSGD   = 1
} WuBuBallOptimizer;

const char *wubu_ball_optimizer_name(uint32_t opt);
int         wubu_ball_optimizer_parse(const char *name, uint32_t *out);

/* W2500-2602: decoupled geodesic weight decay toward the ball origin. */
void wubu_riem_decoupled_weight_decay(double c, double *x, size_t d, double lr, double wd);

/* W2500-2603: conformal gradient preconditioner + Riemannian tangent clip. */
double wubu_riem_riemannian_grad(double c, const double *x, const double *euc_grad,
                                 double *g_riem, size_t d);
double wubu_riem_clip_tangent(double c, const double *x, double *g_riem,
                              size_t d, double max_norm);

/* ------------------------------------------------------------------------ */
/* Riemannian Muon + Newton-Schulz (W2500-2606 .. W2500-2610)               */
/* ------------------------------------------------------------------------ */

typedef struct {
    int    steps;
    double a;
    double b;
    double c;
    double eps;
} WuBuNsCfg;

typedef struct {
    double beta1;
    double eps;
    double max_tangent_norm;
    double ball_margin;
    double spectral_scale;
    WuBuNsCfg ns;
} WuBuRiemMuonCfg;

typedef struct {
    size_t  rows;
    size_t  cols;
    size_t  n;
    double  beta1;
    double  eps;
    double  max_tangent_norm;
    double  ball_margin;
    double  spectral_scale;
    WuBuNsCfg ns;
    double *mom;   /* momentum in T_x B_c^n */
    uint64_t t;
} WuBuRiemMuon;

void wubu_riem_ns_cfg_default(WuBuNsCfg *cfg);
void wubu_riem_muon_cfg_default(WuBuRiemMuonCfg *cfg);
int  wubu_riem_muon_init(WuBuRiemMuon *st, const WuBuRiemMuonCfg *cfg,
                         size_t rows, size_t cols);
void wubu_riem_muon_destroy(WuBuRiemMuon *st);
int  wubu_riem_newton_schulz(double *G, size_t rows, size_t cols, const WuBuNsCfg *cfg);
double wubu_riem_cautious_mask(double *u, const double *g, size_t n, double max_scale);
double wubu_riem_spectral_norm(const double *G, size_t rows, size_t cols, int iters);
int  wubu_riem_muon_step(WuBuRiemMuon *st, double c, double *X,
                         const double *euc_grad, double lr);

/* ------------------------------------------------------------------------ */
/* SOAP / Shampoo Kronecker preconditioner (W2500-2611 .. W2500-2615)       */
/* ------------------------------------------------------------------------ */

typedef struct {
    double beta1;
    double beta2;
    double eps;
    double factor_decay;
    double damping;
    double power;
    double lr_scale;
    double max_tangent_norm;
    double ball_margin;
    int    eig_interval;
    int    eig_max_sweeps;
} WuBuRiemSoapCfg;

typedef struct {
    size_t   rows;
    size_t   cols;
    WuBuRiemSoapCfg cfg;
    double  *L;       /* rows x rows covariance factor */
    double  *R;       /* cols x cols covariance factor */
    double  *QL;      /* left eigenbasis */
    double  *QR;      /* right eigenbasis */
    double  *wL;      /* left eigenvalues */
    double  *wR;      /* right eigenvalues */
    double  *m_rot;   /* first moment in rotated tangent frame */
    double  *v_root;  /* signed root second moment in rotated frame */
    double  *amb;     /* scratch: rows x cols */
    double  *tmp;     /* scratch: rows x cols */
    uint64_t t;
    int      eig_ready;
} WuBuRiemSoap;

void wubu_riem_soap_cfg_default(WuBuRiemSoapCfg *cfg);
int  wubu_riem_soap_init(WuBuRiemSoap *st, const WuBuRiemSoapCfg *cfg,
                         size_t rows, size_t cols);
void wubu_riem_soap_destroy(WuBuRiemSoap *st);
int  wubu_riem_jacobi_eigh(const double *A, double *V, double *w, size_t n, int max_sweeps);
int  wubu_riem_soap_step(WuBuRiemSoap *st, double c, double *X,
                         const double *euc_grad, double lr);
int  wubu_riem_transport_frame(double c, const double *x_old, const double *x_new,
                               double *frame, size_t n_basis, size_t d);

/* ------------------------------------------------------------------------ */
/* Curvature schedule, homeostat and barrier (W2500-2616 .. W2500-2622)     */
/* ------------------------------------------------------------------------ */

typedef struct {
    double target_chi;
    double kp;
    double ki;
    double kd;
    double c_min;
    double c_max;
    double c;
    double err_integral;
    double err_prev;
    uint64_t steps;
} WuBuCurvHomeostat;

void   wubu_riem_homeostat_init(WuBuCurvHomeostat *h, double target_chi,
                                double kp, double ki, double kd,
                                double c_init, double c_min, double c_max);
double wubu_riem_homeostat_step(WuBuCurvHomeostat *h, const double *x, size_t d);
double wubu_riem_boundary_barrier(double c, const double *x, size_t d,
                                  double beta, double softness, double *euc_grad);
double wubu_riem_curvature_anneal(double c_start, double c_end, double progress,
                                  double c_min, double c_max);
double wubu_riem_curvature_floor_ladder(double base, double ratio, uint32_t shell,
                                        double c_min, double c_max);
double wubu_riem_curvature_cap(double c, double c_min, double c_max);
double wubu_riem_curvature_from_raw(double raw, double c_min);
double wubu_riem_curvature_grad_raw(double raw);
int    wubu_riem_curvature_stats(const double *shell_c, size_t n_shells,
                                 double rel_tol, double *out_min, double *out_max,
                                 double *out_mean, double *out_spread,
                                 bool *out_collapsed);

/* ------------------------------------------------------------------------ */
/* K-FAC Fisher scaling (W2500-2623 .. W2500-2625)                          */
/* ------------------------------------------------------------------------ */

void wubu_riem_kfac_diag_scale(const double *g, const double *fisher_diag,
                               double *out, size_t n, double damping, double clip);
int  wubu_riem_spd_inv_root(const double *A, size_t n, double damping, double power,
                            size_t rank, int max_sweeps, double *out);
int  wubu_riem_kfac_factor_apply(const double *A, const double *B,
                                 const double *G, double *out,
                                 size_t rows, size_t cols,
                                 double damping, double power, double clip,
                                 int max_sweeps);
double wubu_riem_trust_clip(double *u, size_t n, double max_norm);

/* ------------------------------------------------------------------------ */
/* Gradient-noise-scale controllers (W2500-2626 .. W2500-2628)              */
/* ------------------------------------------------------------------------ */

typedef struct {
    double ema_noise;
    double ema_signal;
    double beta;
    uint64_t steps;
} WuBuGradNoiseState;

void     wubu_riem_noise_init(WuBuGradNoiseState *st, double beta);
double   wubu_riem_noise_observe(WuBuGradNoiseState *st, const double *g1,
                                 const double *g2, size_t n);
uint32_t wubu_riem_noise_batch_next(const WuBuGradNoiseState *st, uint32_t cur_batch,
                                    uint32_t min_batch, uint32_t max_batch,
                                    double target_noise);
double   wubu_riem_noise_lr(const WuBuGradNoiseState *st, double base_lr,
                            double noise_ref, double min_ratio, double max_ratio);

/* ------------------------------------------------------------------------ */
/* Manifold EMA via Einstein midpoint (W2500-2629 .. W2500-2630)            */
/* ------------------------------------------------------------------------ */

typedef struct {
    size_t   dim;
    double   decay;
    double  *mean;
    uint64_t steps;
    int      initialized;
} WuBuRiemEma;

int    wubu_riem_ema_init(WuBuRiemEma *st, size_t dim, double decay);
void   wubu_riem_ema_destroy(WuBuRiemEma *st);
double wubu_riem_ema_effective_decay(uint64_t step, double decay);
int    wubu_riem_ema_update(WuBuRiemEma *st, double c, const double *x);
void   wubu_riem_ema_apply(const WuBuRiemEma *st, double c, double *x);

/* ------------------------------------------------------------------------ */
/* Stability, line search, FD and telemetry (W2500-2631 .. W2500-2634)      */
/* ------------------------------------------------------------------------ */

typedef struct {
    double ema;
    double beta;
    double ratio;
    double min_scale;
    uint64_t steps;
} WuBuRiemGradClip;

void   wubu_riem_grad_clip_init(WuBuRiemGradClip *gc, double beta, double ratio,
                                double min_scale);
double wubu_riem_grad_clip_scale(WuBuRiemGradClip *gc, double tangent_norm);

int wubu_riem_line_search(double c, const double *x, const double *dir, size_t d,
                          double grad_dot_dir, double init_step, double c1,
                          double shrink, int max_iters, WuBuRiemObjectiveFn f,
                          void *ctx, double *out_x, double *out_step, double *out_f);

double wubu_riem_fd_gradient_check(const double *x, const double *euc_grad,
                                   size_t d, double eps, WuBuRiemObjectiveFn f,
                                   void *ctx);
double wubu_riem_fd_directional_check(double c, const double *x, const double *g_riem,
                                      const double *dir, size_t d, double eps,
                                      WuBuRiemObjectiveFn f, void *ctx);

typedef struct {
    double chi;
    double conformal;
    double tangent_norm;
    double boundary_slack;
} WuBuRiemTelemetry;

int wubu_riem_telemetry(double c, const double *x, const double *euc_grad,
                        size_t d, WuBuRiemTelemetry *out);

#endif /* WUBU_RIEMANN_OPT_H */
