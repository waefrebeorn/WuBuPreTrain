#ifndef WUBU_FMATRIX_MIX_H
#define WUBU_FMATRIX_MIX_H

#include <stddef.h>
#include <stdint.h>

/* Fibonacci F-matrix mixer.
 *
 * The fixed, symmetric, orthogonal 2x2 block is
 *
 *     F = [[ 1/phi,     1/sqrt(phi)],
 *          [ 1/sqrt(phi), -1/phi   ]],   phi = (1 + sqrt(5)) / 2
 *
 * It is an involution (F^2 = I), so every power F^k alternates between F
 * (odd k) and the identity (even k); the power is still carried through the
 * config so the live block stays fully selectable. The block acts on
 * adjacent pairs of a d_model vector as a fixed butterfly (no learned
 * weights); a scalar residual gate (learned, zero-initialised) supplies the
 * identity-preserving residual init.
 */

#define WUBU_FMATRIX_MIX_OFF 0u
#define WUBU_FMATRIX_MIX_ON  1u
#define WUBU_FMATRIX_MIX_BLOCK_LAST 0xFFFFFFFFu
#define WUBU_FMATRIX_MIX_POWER_DEFAULT 1u

/* Materialise F^power as a 2x2 row-major matrix (out[0]=m00, out[1]=m01,
 * out[2]=m10, out[3]=m11). */
void wubu_fmatrix_mix_matrix(uint32_t power, float out[4]);

/* Pairwise butterfly forward: out = gate * F^power * (in) on every adjacent
 * channel pair of each row. An odd trailing channel passes through scaled by
 * gate. Returns 0 on success, -1 on invalid arguments. */
int wubu_fmatrix_mix_fwd(const float *in, float gate, uint32_t power,
                         float *out, size_t rows, size_t dim);

/* Butterfly backward on out = gate * F^power * in: din = gate * F^power * dout
 * (F is symmetric so the transpose is the same 2x2 block) and
 * *dgate += sum(dout . (F^power * in)). */
int wubu_fmatrix_mix_bwd(const float *in, const float *dout, float gate,
                         uint32_t power, float *din, double *dgate,
                         size_t rows, size_t dim);

/* Residual form used by the live block: out = res + gate * F^power * in.
 * The backward adds the gradient into dres and returns the butterfly result. */
int wubu_fmatrix_mix_residual_fwd(const float *in, const float *res, float gate,
                                  uint32_t power, float *out,
                                  size_t rows, size_t dim);
int wubu_fmatrix_mix_residual_bwd(const float *in, const float *dout, float gate,
                                  uint32_t power, float *din, float *dres,
                                  double *dgate, size_t rows, size_t dim);

#endif /* WUBU_FMATRIX_MIX_H */