/*
 * wubu_llb.h -- Spin Transformer Section 4 True LLB hyperbolic interior
 * integrator (opt-in, default off).
 *
 * Four-stage per-head integrator on B_c^{d_h}:
 *   (i)   hyperbolic geodesic Zeeman anchor with immutable interior stem x0
 *   (ii)  commuting SO(d_h) gyroscopic precession + left Mobius boost
 *   (iii) longitudinal radial purity relaxation + L16 trapping safety net
 *   (iv)  exact hyperbolic origin logarithm readout with Taylor-safe branch
 *
 * Reuses the existing Mobius / exp / log owner in wubu_space.{h,c}.
 * All constants are supplied by the caller (no hardcoded manifold constants).
 */
#ifndef WUBU_LLB_H
#define WUBU_LLB_H

#include <stddef.h>

/* Defaults live in WuBuConfig; these are the documented default values only. */
#define WUBU_LLB_VTILDE_MAX_DEF  0.40
#define WUBU_LLB_GAMMA_H_DEF     1.00
#define WUBU_LLB_LAMBDA_ANC_DEF  0.25
#define WUBU_LLB_LAMBDA_PAR_DEF  0.15
#define WUBU_LLB_M_E2_MIN        0.15
#define WUBU_LLB_M_E2_MAX        0.75
#define WUBU_LLB_M_E2_INIT       0.45
#define WUBU_LLB_E_CAP_DEF       4.00
#define WUBU_LLB_Q_MAX_DEF       0.90
#define WUBU_LLB_STEM_R0_DEF     0.75
#define WUBU_LLB_C_INIT_DEF      0.45

typedef struct {
    double c_h;          /* per-head Poincare curvature c_h > 0 */
    double lambda_anc;   /* anchor coupling lambda_anc,h >= 0 (softmax raw) */
    double gamma_h;      /* boost field gain gamma_h > 0 (softmax raw) */
    double r_omega;      /* gyroscopic precession angle = omega * dt */
    double dt;           /* integration time step */
    double vtilde_max;   /* boost tangent cap vtilde_max in (0,1) */
    double m_e2;         /* learned squared purity equilibrium m_e^2 */
    double lambda_par;   /* longitudinal relaxation rate > 0 (softplus raw) */
    double e_cap;        /* exponent cap E_cap > 0 */
    double q_max;        /* L16 trapping purity ceiling in (0,1) */
} WuBuLlbParams;

typedef struct {
    double d_c_h;
    double d_lambda_anc;
    double d_gamma_h;
    double d_r_omega;
    double d_dt;
    double d_vtilde_max;
    double d_m_e2;
    double d_lambda_par;
    double d_e_cap;
    double d_q_max;
} WuBuLlbGradParams;

/* Raw-parameter maps (for tests and callers that store raw logits). */
double wubu_llb_m_e2_from_raw(double raw);
double wubu_llb_lambda_par_from_raw(double raw);
double wubu_llb_softmax_head(const double *raw, size_t n_heads, size_t head);
double wubu_llb_softplus(double raw);
double wubu_llb_sigmoid(double raw);

/* Deterministic immutable stem anchor in the interior r0 shell (caller owns x0). */
int wubu_llb_anchor_stem(double c_h, double r0, double q_max,
                         double *x0_out, size_t dh);

/* Forward four-stage integrator.
 * x_out is the interior state x2 (recurrence state); x_readout is log_0^c(x2).
 * Returns 0 on success and -1 (fail-closed) on invalid input/non-interior setup. */
int wubu_llb_step_forward(const WuBuLlbParams *p,
                          const double *x0, const double *x1, const double *F,
                          double *x_out, double *x_readout, size_t dh);

/* Analytical reverse-mode gradient of wubu_llb_step_forward.
 * d_x_out and d_readout are upstream gradients (either may be NULL).
 * Output gradients d_x0/d_x1/d_F may be NULL; g may be NULL. Returns 0/-1. */
int wubu_llb_step_backward(const WuBuLlbParams *p,
                           const double *x0, const double *x1, const double *F,
                           const double *d_x_out, const double *d_readout,
                           double *d_x0, double *d_x1, double *d_F,
                           WuBuLlbGradParams *g, size_t dh);

#endif /* WUBU_LLB_H */
