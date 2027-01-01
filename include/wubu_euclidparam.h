#ifndef WUBU_EUCLIDPARAM_H
#define WUBU_EUCLIDPARAM_H

#include <stddef.h>

/*
 * WuBuMath EuclidParam contract.
 *
 * Unconstrained Euclidean parameters z in R^D are mapped into the open
 * Poincare ball of radius R = 1/sqrt(c) (curvature c > 0):
 *
 *     p = R * tanh(sqrt(c) * |z| / 2) * z / |z|
 *
 * The map is smooth, bounded for arbitrary |z| (including |z| = 1000) and
 * injective; gradients flow back to z through the exact row Jacobian. It is
 * numerically invertible only below the tanh saturation edge: the boundary
 * margin (1e-12) caps what wubu_ep_from_ball can recover (~|z| = 29 for c=1),
 * and beyond it the inverse returns the saturated interior point.
 */

typedef struct WuBuEuclidParam {
    double curvature;   /* c > 0; radius R = 1/sqrt(c) */
} WuBuEuclidParam;

/* Raw Euclidean vector -> ball coordinates (writes d doubles). */
void wubu_ep_to_ball(const WuBuEuclidParam *ep, const double *z, double *p, size_t d);
/* Inverse map: ball coordinates -> raw Euclidean vector. */
void wubu_ep_from_ball(const WuBuEuclidParam *ep, const double *p, double *z, size_t d);
/* Jacobian-vector product dp = J(z) dz through the map. */
void wubu_ep_to_ball_jvp(const WuBuEuclidParam *ep, const double *z,
                         const double *dz, double *dp, size_t d);
/* Vector-Jacobian product dz = J(z)^T dp through the map. */
void wubu_ep_to_ball_vjp(const WuBuEuclidParam *ep, const double *z,
                         const double *dp, double *dz, size_t d);
/* Geodesic distance between the ball images of z1 and z2. */
double wubu_ep_distance(const WuBuEuclidParam *ep, const double *z1, const double *z2,
                        size_t d);
/* One Euclidean SGD step on z reducing the geodesic distance to `target`. */
void wubu_ep_sgd_step(const WuBuEuclidParam *ep, double *z, const double *target,
                      double lr, size_t d);

/* float32 row helpers used by the live model. */
void wubu_ep_row_fwd(const WuBuEuclidParam *ep, const float *z, float *p, size_t d);
void wubu_ep_row_bwd(const WuBuEuclidParam *ep, const float *z, const float *dp,
                     float *dz, size_t d);
/* f64 gradient accumulation variant: dz (double, overwritten) = J(z)^T dp. */
void wubu_ep_row_vjp_f64(const WuBuEuclidParam *ep, const float *z, const double *dp,
                         double *dz, size_t d);

#endif
