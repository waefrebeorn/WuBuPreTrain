/*
 * wubu_nest_rot.h -- learned isometric SO(d) per-slot hidden transition.
 *
 * General d: product of Householder reflections in pairs
 *   R = prod_{k=K-1..0} H(v_k) S_{2k},  K = d/2 (even d) or (d-1)/2 (odd d),
 * where S_{2k} flips coordinate 2k and H(v) = I - 2 v v^T / (v^T v).
 * Every pair has determinant +1, R is orthogonal, and the identity
 * initialization (v_k = e_{2k}) leaves features unchanged.
 *
 * d == 4: two unit quaternions (qL, qR), y = qL * x * conj(qR), 8 raw params.
 *
 * Both paths are differentiable; backwards accumulate into the raw params.
 */
#ifndef WUBU_NEST_ROT_H
#define WUBU_NEST_ROT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t wubu_nest_rot_param_count(int d);
void   wubu_nest_rot_init(int d, float *raw);

/* identity != 0 leaves x unchanged while keeping the parameter count matched. */
int wubu_nest_rot_forward(int d, const float *raw, const float *x, float *y,
                          int identity);

/* dx = R^T dy; grad_raw += dL/draw (may be NULL). */
int wubu_nest_rot_backward(int d, const float *raw, const float *x,
                           const float *dy, float *dx, float *grad_raw,
                           int identity);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_NEST_ROT_H */
