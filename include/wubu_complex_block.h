/*
 * wubu_complex_block.h -- fused 2x2 complex block GEMM.
 *
 * A 2x2 complex matrix g (8 floats, same order as wubu_complex_matvec:
 * re00,im00,re01,im01,re10,im10,re11,im11) acts on two complex inputs
 * v = [re0,im0,re1,im1] and produces two complex outputs.  The action is
 * mathematically identical to the explicit real 4x4 control
 * wubu_complex_block_expand_4x4(g, m) times v, but is evaluated by a fused
 * block kernel without materialising the 16-entry real matrix.
 */
#ifndef WUBU_COMPLEX_BLOCK_H
#define WUBU_COMPLEX_BLOCK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Number of floats required for a structured [n_out x n_in] projection.
 * n_out and n_in must be multiples of 4 (four real values = two complex). */
size_t wubu_complex_block_weight_count(size_t n_out, size_t n_in);

/* Expand one 8-float complex gate into the equivalent real 4x4 control. */
void wubu_complex_block_expand_4x4(const float g[8], float m[16]);

/* y = x * W^T (if trans_w) or y = !trans_w case is the only projection shape
 * used here: W is [n_out x n_in] structured, x is [rows x n_in]. */
int wubu_complex_block_gemm_rows(size_t rows, size_t n_out, size_t n_in,
                                 const float *x, size_t ldx,
                                 const float *w,
                                 float *y, size_t ldy, int accumulate);

/* Backward for the same projection:
 *   dy [rows x n_out], x [rows x n_in], w structured.
 *   dx [rows x n_in] (accumulated when accumulate_dx != 0)
 *   dw structured [wubu_complex_block_weight_count] (accumulated)
 */
int wubu_complex_block_gemm_backward(size_t rows, size_t n_out, size_t n_in,
                                     const float *x, size_t ldx,
                                     const float *dy, size_t ldy,
                                     const float *w,
                                     float *dx, int accumulate_dx,
                                     float *dw, int accumulate_dw);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_COMPLEX_BLOCK_H */