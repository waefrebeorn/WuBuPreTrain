/*
 * wubu_nest_desc.h -- learnable level descriptor ld_i and spread sigma_i for
 * the WuBu nesting transition (WuBu_Nesting.md 3.2.7/3.2.8).
 *
 * Per level the parameter block is laid out as:
 *   [ ldparam (d) | sigma_raw (1) | map_w (d*d) | map_b (d) |
 *     proj_w (d*(d+1)) | proj_b (d) ]
 *
 *   sigma_i = softplus(sigma_raw)                 (> 0, init 1.0)
 *   ld_in   = tanh(map_w * ld_rot + map_b)        (T-tilde_i(R_i(ld_i)))
 *   ctx     = proj_w * [ld_in ; sigma_i] + proj_b
 *
 * `ctx` is added to the next level's hidden state and sigma_i modulates the
 * next level's tangent lift.  All parameters initialize to an exact identity
 * map (zero descriptor, zero context, sigma = 1).
 */
#ifndef WUBU_NEST_DESC_H
#define WUBU_NEST_DESC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t wubu_nest_desc_param_count(int d);
void   wubu_nest_desc_init(int d, float *raw);
float  wubu_nest_desc_sigma(const float *raw, int d);

/* ld_rot: R_i(ld_i), already rotated by the caller.  ld_in: tanh map output.
 * ctx: additive context for the next level.  sigma_out may be NULL. */
int wubu_nest_desc_forward(int d, const float *raw, const float *ld_rot,
                           float *ld_in, float *ctx, float *sigma_out);

/* d_ctx: gradient of the loss w.r.t. ctx (length d).
 * d_sigma_in: extra gradient w.r.t. sigma (tangent-lift path), may be NULL.
 * grad_raw: accumulated (added) into, length wubu_nest_desc_param_count(d).
 * d_ld_rot: gradient w.r.t. ld_rot (length d), may be NULL. */
int wubu_nest_desc_backward(int d, const float *raw, const float *ld_in,
                            const float *ld_rot, float sigma,
                            const float *d_ctx, const float *d_sigma_in,
                            float *d_ld_rot, float *grad_raw);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_NEST_DESC_H */
