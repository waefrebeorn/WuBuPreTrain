/*
 * wubu_tangent_flow.h -- per-level low-rank tangent flow field.
 *
 * Section 3.2.9 of WuBu_Nesting: a local flow field on the tangent space at
 * the origin, F_i(v) = v + MLP_i(v), applied inside the level processing
 * before the inter-level transition.  The MLP is a bottleneck
 *   MLP(v) = W_up * silu(W_down * v + b_down) + b_up
 * with rank r << d, so parameter count and FLOPs are 2*d*r + r + d per level
 * and stay matched by construction.
 *
 * W_up and b_up are zero-initialized: the flow starts as the exact identity
 * and learns deviations from it.  identity != 0 keeps the parameter count
 * matched while forcing the map to the identity (matched control arm).
 */
#ifndef WUBU_TANGENT_FLOW_H
#define WUBU_TANGENT_FLOW_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 2*d*r + r + d parameters for a rank-r bottleneck on width d. */
size_t wubu_tangent_flow_param_count(int d, int rank);

/* Zero W_up/b_up (exact identity flow), small deterministic W_down. */
void wubu_tangent_flow_init(int d, int rank, float *raw);

/* y = v + gain * MLP(v).  y may alias v.  identity != 0 -> y = v. */
int wubu_tangent_flow_forward(int d, int rank, const float *raw,
                              const float *v, float *y, float gain,
                              int identity);

/* dv = dy + gain * J^T dy; grad_raw += dL/draw (may be NULL).
 * dv may alias dy.  identity != 0 -> dv = dy. */
int wubu_tangent_flow_backward(int d, int rank, const float *raw,
                               const float *v, const float *dy, float *dv,
                               float *grad_raw, float gain, int identity);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_TANGENT_FLOW_H */
