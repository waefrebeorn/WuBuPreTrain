/*
 * wubu_nest_boundary.h -- per-level learnable boundary points for the nested
 * WuBu transition (Eq. 2 of WuBu_Nesting.md).
 *
 * Each level owns K boundary points parameterised as origin tangent vectors
 * {v_b} in T_o(H^{n_i}).  The forward path:
 *   1. optionally rescale the tangent for the curvature transport T~_i
 *      (sqrt(c_from/c_to)); a tangent at the origin maps between curvatures
 *      by a pure scale,
 *   2. map each v_b to the ball with the curvature-aware exp map,
 *   3. carry the ball points through the same R_i (SO(d) nest rotation) as
 *      the main hidden vector,
 *   4. log-map them into the target tangent space and form the relative
 *      vectors d_b = v_main - v''_b,
 *   5. aggregate with mean and elementwise max through a learned 2-way gate
 *      and add the gate-scaled residual to the hidden state.
 *
 * K is a config knob.  K == 0 is an identity control that keeps the same
 * parameter block (K_total = WUBU_NEST_BOUNDARY_CTRL_K) so a matched-parameter
 * comparison is possible.  Gate weights are the trailing 3 floats of the block
 * and are initialised so the module starts as an exact identity.
 */
#ifndef WUBU_NEST_BOUNDARY_H
#define WUBU_NEST_BOUNDARY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_NEST_BOUNDARY_CTRL_K 3
#define WUBU_NEST_BOUNDARY_GATE_N 3

/* Block size: k_total * d + 3 gate floats. */
size_t wubu_nest_boundary_param_count(int d, int k_total);

/* Deterministic distinct init: small tangent vectors per boundary, gate 0 so
 * the module is an exact identity at step 0. */
void wubu_nest_boundary_init(int d, int k_total, float *raw);

/* Forward.  x_main is the hidden vector after the shared transition (already
 * transported and rotated by the caller's R_i).  x_out may alias x_main.
 * transport_on selects the T~_i tangent rescale.  rot_raw/rot_identity are the
 * same R_i parameters the main vector went through. */
int wubu_nest_boundary_forward(int d, int k_use, int k_total,
                               double c_from, double c_to, int transport_on,
                               const float *raw,
                               const float *rot_raw, int rot_identity,
                               const float *x_main, float *x_out);

/* Backward.  grad_raw and grad_rot accumulate (+=).  dx_out may alias dout. */
int wubu_nest_boundary_backward(int d, int k_use, int k_total,
                                double c_from, double c_to, int transport_on,
                                const float *raw,
                                const float *rot_raw, int rot_identity,
                                const float *x_main, const float *dout,
                                float *dx_out,
                                float *grad_raw, float *grad_rot);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_NEST_BOUNDARY_H */
