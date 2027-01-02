/*
 * wubu_complex_block.c -- fused 2x2 complex block GEMM (forward + backward).
 * See include/wubu_complex_block.h for the parameter layout.
 */
#include "wubu_complex_block.h"

#include <string.h>

size_t wubu_complex_block_weight_count(size_t n_out, size_t n_in)
{
    if ((n_out % 4u) != 0u || (n_in % 4u) != 0u) return 0u;
    /* 8 real weights per 4x4 complex block = half of a dense 16-entry block. */
    return (n_out / 4u) * (n_in / 4u) * 8u;
}

void wubu_complex_block_expand_4x4(const float g[8], float m[16])
{
    if (!g || !m) return;
    /* Row-major 4x4 real action equivalent to the 2x2 complex gate. */
    m[0]  =  g[0]; m[1]  = -g[1]; m[2]  =  g[2]; m[3]  = -g[3];
    m[4]  =  g[1]; m[5]  =  g[0]; m[6]  =  g[3]; m[7]  =  g[2];
    m[8]  =  g[4]; m[9]  = -g[5]; m[10] =  g[6]; m[11] = -g[7];
    m[12] =  g[5]; m[13] =  g[4]; m[14] =  g[7]; m[15] =  g[6];
}

int wubu_complex_block_gemm_rows(size_t rows, size_t n_out, size_t n_in,
                                 const float *x, size_t ldx,
                                 const float *w,
                                 float *y, size_t ldy, int accumulate)
{
    if (!x || !w || !y || rows == 0u || n_out == 0u || n_in == 0u) return -1;
    if ((n_out % 4u) != 0u || (n_in % 4u) != 0u) return -1;
    const size_t nb_in = n_in / 4u;
    const size_t nb_out = n_out / 4u;
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * ldx;
        float *yr = y + r * ldy;
        for (size_t ob = 0; ob < nb_out; ob++) {
            double y0 = 0.0, y1 = 0.0, y2 = 0.0, y3 = 0.0;
            for (size_t ib = 0; ib < nb_in; ib++) {
                const float *g = w + (ob * nb_in + ib) * 8u;
                const float *v = xr + ib * 4u;
                const double v0 = (double)v[0], v1 = (double)v[1];
                const double v2 = (double)v[2], v3 = (double)v[3];
                const double a0 = (double)g[0], b0 = (double)g[1];
                const double a1 = (double)g[2], b1 = (double)g[3];
                const double a2 = (double)g[4], b2 = (double)g[5];
                const double a3 = (double)g[6], b3 = (double)g[7];
                y0 += a0 * v0 - b0 * v1 + a1 * v2 - b1 * v3;
                y1 += b0 * v0 + a0 * v1 + b1 * v2 + a1 * v3;
                y2 += a2 * v0 - b2 * v1 + a3 * v2 - b3 * v3;
                y3 += b2 * v0 + a2 * v1 + b3 * v2 + a3 * v3;
            }
            if (accumulate) {
                yr[ob * 4u + 0u] += (float)y0;
                yr[ob * 4u + 1u] += (float)y1;
                yr[ob * 4u + 2u] += (float)y2;
                yr[ob * 4u + 3u] += (float)y3;
            } else {
                yr[ob * 4u + 0u] = (float)y0;
                yr[ob * 4u + 1u] = (float)y1;
                yr[ob * 4u + 2u] = (float)y2;
                yr[ob * 4u + 3u] = (float)y3;
            }
        }
    }
    return 0;
}

int wubu_complex_block_gemm_backward(size_t rows, size_t n_out, size_t n_in,
                                     const float *x, size_t ldx,
                                     const float *dy, size_t ldy,
                                     const float *w,
                                     float *dx, int accumulate_dx,
                                     float *dw, int accumulate_dw)
{
    if (!x || !dy || !w || rows == 0u || n_out == 0u || n_in == 0u) return -1;
    if ((n_out % 4u) != 0u || (n_in % 4u) != 0u) return -1;
    const size_t nb_in = n_in / 4u;
    const size_t nb_out = n_out / 4u;
    const size_t n_w = wubu_complex_block_weight_count(n_out, n_in);

    if (dw != NULL && !accumulate_dw)
        memset(dw, 0, n_w * sizeof(float));
    if (dx != NULL && !accumulate_dx)
        memset(dx, 0, rows * ldx * sizeof(float));

    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * ldx;
        const float *dr = dy + r * ldy;
        float *dxr = dx ? (dx + r * ldx) : NULL;
        for (size_t ob = 0; ob < nb_out; ob++) {
            const double d0 = (double)dr[ob * 4u + 0u];
            const double d1 = (double)dr[ob * 4u + 1u];
            const double d2 = (double)dr[ob * 4u + 2u];
            const double d3 = (double)dr[ob * 4u + 3u];
            for (size_t ib = 0; ib < nb_in; ib++) {
                const size_t wi = (ob * nb_in + ib) * 8u;
                const float *g = w + wi;
                const double v0 = (double)xr[ib * 4u + 0u];
                const double v1 = (double)xr[ib * 4u + 1u];
                const double v2 = (double)xr[ib * 4u + 2u];
                const double v3 = (double)xr[ib * 4u + 3u];
                if (dw) {
                    float *dg = dw + wi;
                    dg[0] += (float)( d0 * v0 + d1 * v1);
                    dg[1] += (float)(-d0 * v1 + d1 * v0);
                    dg[2] += (float)( d0 * v2 + d1 * v3);
                    dg[3] += (float)(-d0 * v3 + d1 * v2);
                    dg[4] += (float)( d2 * v0 + d3 * v1);
                    dg[5] += (float)(-d2 * v1 + d3 * v0);
                    dg[6] += (float)( d2 * v2 + d3 * v3);
                    dg[7] += (float)(-d2 * v3 + d3 * v2);
                }
                if (dxr) {
                    const double a0 = (double)g[0], b0 = (double)g[1];
                    const double a1 = (double)g[2], b1 = (double)g[3];
                    const double a2 = (double)g[4], b2 = (double)g[5];
                    const double a3 = (double)g[6], b3 = (double)g[7];
                    dxr[ib * 4u + 0u] += (float)(a0 * d0 + b0 * d1 + a2 * d2 + b2 * d3);
                    dxr[ib * 4u + 1u] += (float)(-b0 * d0 + a0 * d1 - b2 * d2 + a2 * d3);
                    dxr[ib * 4u + 2u] += (float)(a1 * d0 + b1 * d1 + a3 * d2 + b3 * d3);
                    dxr[ib * 4u + 3u] += (float)(-b1 * d0 + a1 * d1 - b3 * d2 + a3 * d3);
                }
            }
        }
    }
    return 0;
}