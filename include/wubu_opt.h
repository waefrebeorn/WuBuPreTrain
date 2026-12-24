/*
 * wubu_opt.h -- WaefreBeorn's WuBuMath Optimizers & Stabilization Primitives.
 *
 * Directly grounded in WuBuMath:
 *   1. Holographic Gradient Decomposition (lean/WubuProofs/HolographicOptimizer.lean):
 *        g = q * 2*pi + r,  q in Z,  r in (-pi, pi]
 *      Lossless integer-winding + bounded-phase accumulator surviving weight death.
 *   2. Conformal-Aware Hyperbolic Gradient Clipping (src/math/wubu_hclip.c):
 *        clips Euclidean grad g_E at x in B_c^d by Riemannian tangent norm
 *        ||g_R||_x = ||g_E||_E / lambda_c(x) <= max_norm.
 *   3. Warmup + Cosine Annealing LR Schedule (src/train/wubu_lr_schedule.c).
 */
#ifndef WUBU_OPT_H
#define WUBU_OPT_H

#include <stddef.h>
#include <stdint.h>

#define WUBU_PI   3.14159265358979323846264338327950288
#define WUBU_2PI  6.28318530717958647692528676655900577

/* Holographic gradient cell: exact value = q * 2*pi + r, r in (-pi, pi] */
typedef struct {
    int64_t q;
    double  r;
} WuBuHoloGrad;

void   wubu_holo_decompose(double g, int64_t *out_q, double *out_r);
void   wubu_holo_zero(WuBuHoloGrad *acc, size_t n);
void   wubu_holo_add(WuBuHoloGrad *acc, double g);
double wubu_holo_reconstruct(const WuBuHoloGrad *acc);

/* Conformal-aware hyperbolic tangent-norm gradient clipping (wubu_hclip.c).
 * Returns the pre-clip Riemannian norm ||g_R||_x. */
double wubu_hclip_tangent(double c, const double *x, double *euc_grad, size_t d, double max_riem_norm);

/* Linear warmup + cosine annealing LR schedule (wubu_lr_schedule.c). */
double wubu_lr_warmup_cosine(int step, int warmup_steps, int total_steps, double lr_max, double lr_min);

#endif /* WUBU_OPT_H */
