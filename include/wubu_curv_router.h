#ifndef WUBU_CURV_ROUTER_H
#define WUBU_CURV_ROUTER_H

#include <stddef.h>
#include <stdint.h>

/* Token-level hyperbolic / Euclidean / spherical curvature router.
 *
 * Every token residual is routed, per layer, through top-k (k = 1 or 2) of
 * three constant-curvature exponential branches with learned per-branch
 * curvature, plus an always-on shared Euclidean fallback path:
 *
 *   out = alpha * x + gain * sum_{b in topk} w_b * (f_b(x) - x)
 *
 * with closed-form branch maps at the origin of a constant-curvature manifold:
 *
 *   b = 0 hyperbolic: f_0(x) = tanh(sqrt(kappa) r)/(sqrt(kappa) r) * x, kappa > 0
 *   b = 1 Euclidean : f_1(x) = g_E * x (learned flat scale, curvature 0)
 *   b = 2 spherical : f_2(x) = sin(sqrt(kappa) r)/(sqrt(kappa) r) * x, kappa > 0
 *
 * where r is the L2 norm of the per-head slice of x.  The branch maps carry no
 * weight matrices: the learned parameter block is the router (3*d_model + 3),
 * the three branch parameters, the shared fallback scale and the branch gain
 * (3*d_model + 8 floats per layer).  In the live model this block is stored in
 * the four trailing (masked) rows of the FFN gate matrix so the total model
 * parameter count is identical to the dense baseline by construction.
 */

#define WUBU_CURV_ROUTER_BRANCHES 3u
#define WUBU_CURV_ROUTER_BRANCH_HYPERBOLIC 0u
#define WUBU_CURV_ROUTER_BRANCH_EUCLIDEAN 1u
#define WUBU_CURV_ROUTER_BRANCH_SPHERICAL 2u
#define WUBU_CURV_ROUTER_PAD_ROWS 4u

typedef struct {
    uint32_t topk;      /* 1 or 2 branches selected per token */
    double   curv_max;  /* upper bound on the branch curvature magnitude */
    double   curv_lo;   /* lower bound on the branch curvature magnitude */
    double   eps;       /* positive numerical guard for r / a */
} WuBuCurvRouterCfg;

typedef struct {
    double balance_loss;                          /* per-token mean Switch loss (no coef) */
    double load[WUBU_CURV_ROUTER_BRANCHES];       /* fraction of tokens top-1 routed to b */
    double mean_prob[WUBU_CURV_ROUTER_BRANCHES];  /* mean full-softmax probability of b */
    double max_bn2;                               /* max curvature-scaled branch norm^2 */
} WuBuCurvRouterStats;

size_t wubu_curv_router_param_count(size_t d_model);
size_t wubu_curv_router_pad_rows(size_t d_model);

/* Deterministically seed the router block.  alpha starts at 1.0 (shared
 * Euclidean fallback) and the branch gain at 0.0, so the arm is
 * function-identical to the dense residual at step 0. */
void wubu_curv_router_init(float *params, size_t d_model, uint64_t seed,
                           double curv_init, double curv_max, double curv_lo);

int wubu_curv_router_forward(const WuBuCurvRouterCfg *cfg,
                             const float *x, const float *r, const float *params,
                             size_t T, size_t D, size_t H,
                             float *out, uint8_t *sel, WuBuCurvRouterStats *stats);

/* Reverse-mode gradient.  dparams is a double accumulator (adds into it).
 * bal_coef > 0 adds the balancing loss gradient matching the forward scalar
 * bal_coef * balance_loss. */
int wubu_curv_router_backward(const WuBuCurvRouterCfg *cfg,
                              const float *x, const float *r, const float *params,
                              const float *dout, size_t T, size_t D, size_t H,
                              double bal_coef,
                              float *dx, float *dr, double *dparams);

#endif /* WUBU_CURV_ROUTER_H */
