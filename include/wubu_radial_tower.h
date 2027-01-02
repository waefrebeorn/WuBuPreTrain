#ifndef WUBU_RADIAL_TOWER_H
#define WUBU_RADIAL_TOWER_H

#include <stddef.h>
#include <stdint.h>

/* Power-tower nested radial positional encoding.
 *
 * Level-k iterated-log radial coordinate of a position inside the context:
 *
 *   rho_0(p) = p / ctx_len
 *   rho_k(p) = log(1 + rho_{k-1}(p)),      k = 1 .. K
 *
 * i.e. rho_k is the k-fold iterated log of (1 + p / ctx_len).  Every level is
 * bounded in [0, log 2] for p in [0, ctx_len], smooth, and strictly increasing,
 * so the feature is bounded and differentiable.  Positions at or beyond
 * ctx_len (streaming path) clamp to ctx_len - 1, matching the learned control
 * arm's positional table.  This is an allegory-derived
 * feature hypothesis (nested Poincare radial reading), not an integrality
 * claim and not a proof.
 *
 * The K features per position are added to the token input of the nested
 * stack through a learned K -> D projection:
 *
 *   x_t[j] += sum_k proj[j*K + k] * s_k(t)
 *
 * Mode 1 uses s_k(t) = rho_k(t) (the parameter-free iterated-log feature).
 * Mode 2 is the matched-architecture control: s_k(t) is a learned per-position
 * embedding table pos_table[t*K + k] of the same dimension K.
 */

#define WUBU_RADIAL_TOWER_OFF     0u
#define WUBU_RADIAL_TOWER_FEATURE 1u
#define WUBU_RADIAL_TOWER_LEARNED 2u
#define WUBU_RADIAL_TOWER_MAX_LEVELS 8u

size_t wubu_radial_tower_param_count(uint32_t mode, size_t d_model,
                                     uint32_t levels, size_t ctx_len);

/* Fill out[0 .. levels-1] with rho_1(pos) .. rho_levels(pos). */
int wubu_radial_tower_features(uint32_t levels, size_t pos, size_t ctx_len,
                               float *out);

/* dst[j] += sum_k proj[j*levels + k] * s_k(pos).  Returns 0 on success. */
int wubu_radial_tower_add_fwd(uint32_t mode, size_t d_model, uint32_t levels,
                              size_t ctx_len, const float *proj,
                              const float *pos_table, size_t pos, float *dst);

/* Accumulates the gradient of the same feature block into grad_proj and (for
 * the learned control) grad_pos_table from dy (length d_model). */
int wubu_radial_tower_add_bwd(uint32_t mode, size_t d_model, uint32_t levels,
                              size_t ctx_len, const float *proj,
                              const float *pos_table, size_t pos,
                              const float *dy, double *grad_proj,
                              double *grad_pos_table);

#endif
