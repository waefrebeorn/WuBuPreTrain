#include "wubu_fmatrix_mix.h"

#include <math.h>

/* Fibonacci F-matrix, kept in double so the CPU and CUDA mirrors agree to
 * float rounding. Even powers of the involution are the identity. */
static void fmatrix_coeffs(uint32_t power, double m[4])
{
    if ((power & 1u) != 0u) {
        const double phi = 0.5 * (1.0 + sqrt(5.0));
        const double a = 1.0 / phi;
        const double b = 1.0 / sqrt(phi);
        m[0] = a;  m[1] = b;
        m[2] = b;  m[3] = -a;
    } else {
        m[0] = 1.0; m[1] = 0.0;
        m[2] = 0.0; m[3] = 1.0;
    }
}

void wubu_fmatrix_mix_matrix(uint32_t power, float out[4])
{
    double m[4];
    if (!out) return;
    fmatrix_coeffs(power, m);
    out[0] = (float)m[0];
    out[1] = (float)m[1];
    out[2] = (float)m[2];
    out[3] = (float)m[3];
}

int wubu_fmatrix_mix_fwd(const float *in, float gate, uint32_t power,
                         float *out, size_t rows, size_t dim)
{
    if (!in || !out || dim == 0u) return -1;
    double m[4];
    const double g = (double)gate;
    fmatrix_coeffs(power, m);
    const size_t pairs = dim / 2u;
    for (size_t r = 0; r < rows; r++) {
        const float *src = in + r * dim;
        float *dst = out + r * dim;
        for (size_t k = 0; k < pairs; k++) {
            const double x0 = (double)src[2u * k];
            const double x1 = (double)src[2u * k + 1u];
            dst[2u * k]      = (float)(g * (m[0] * x0 + m[1] * x1));
            dst[2u * k + 1u] = (float)(g * (m[2] * x0 + m[3] * x1));
        }
        if ((dim & 1u) != 0u) dst[dim - 1u] = (float)(g * (double)src[dim - 1u]);
    }
    return 0;
}

int wubu_fmatrix_mix_bwd(const float *in, const float *dout, float gate,
                         uint32_t power, float *din, double *dgate,
                         size_t rows, size_t dim)
{
    if (!dout || !din || dim == 0u) return -1;
    double m[4];
    const double g = (double)gate;
    fmatrix_coeffs(power, m);
    const size_t pairs = dim / 2u;
    double dg = 0.0;
    for (size_t r = 0; r < rows; r++) {
        const float *dy = dout + r * dim;
        float *dxt = din + r * dim;
        const float *src = in ? in + r * dim : NULL;
        for (size_t k = 0; k < pairs; k++) {
            const double d0 = (double)dy[2u * k];
            const double d1 = (double)dy[2u * k + 1u];
            /* F^power is symmetric for every power, so the transpose is itself. */
            dxt[2u * k]      = (float)(g * (m[0] * d0 + m[1] * d1));
            dxt[2u * k + 1u] = (float)(g * (m[2] * d0 + m[3] * d1));
            if (src) {
                const double x0 = (double)src[2u * k];
                const double x1 = (double)src[2u * k + 1u];
                dg += d0 * (m[0] * x0 + m[1] * x1) + d1 * (m[2] * x0 + m[3] * x1);
            }
        }
        if ((dim & 1u) != 0u) {
            const size_t last = dim - 1u;
            dxt[last] = (float)(g * (double)dy[last]);
            if (src) dg += (double)dy[last] * (double)src[last];
        }
    }
    if (dgate) *dgate += dg;
    return 0;
}

int wubu_fmatrix_mix_residual_fwd(const float *in, const float *res, float gate,
                                  uint32_t power, float *out,
                                  size_t rows, size_t dim)
{
    if (!in || !out || dim == 0u) return -1;
    double m[4];
    const double g = (double)gate;
    fmatrix_coeffs(power, m);
    const size_t pairs = dim / 2u;
    for (size_t r = 0; r < rows; r++) {
        const float *src = in + r * dim;
        const float *rs  = res ? res + r * dim : NULL;
        float *dst = out + r * dim;
        for (size_t k = 0; k < pairs; k++) {
            const double x0 = (double)src[2u * k];
            const double x1 = (double)src[2u * k + 1u];
            const double r0 = rs ? (double)rs[2u * k] : 0.0;
            const double r1 = rs ? (double)rs[2u * k + 1u] : 0.0;
            dst[2u * k]      = (float)(r0 + g * (m[0] * x0 + m[1] * x1));
            dst[2u * k + 1u] = (float)(r1 + g * (m[2] * x0 + m[3] * x1));
        }
        if ((dim & 1u) != 0u) {
            const size_t last = dim - 1u;
            const float rv = rs ? rs[last] : 0.0f;
            dst[last] = (float)((double)rv + g * (double)src[last]);
        }
    }
    return 0;
}

int wubu_fmatrix_mix_residual_bwd(const float *in, const float *dout, float gate,
                                  uint32_t power, float *din, float *dres,
                                  double *dgate, size_t rows, size_t dim)
{
    if (!dout || dim == 0u) return -1;
    double m[4];
    const double g = (double)gate;
    fmatrix_coeffs(power, m);
    const size_t pairs = dim / 2u;
    double dg = 0.0;
    for (size_t r = 0; r < rows; r++) {
        const float *dy = dout + r * dim;
        const float *src = in ? in + r * dim : NULL;
        float *dxt = din ? din + r * dim : NULL;
        float *drs = dres ? dres + r * dim : NULL;
        for (size_t k = 0; k < pairs; k++) {
            const double d0 = (double)dy[2u * k];
            const double d1 = (double)dy[2u * k + 1u];
            if (dxt) {
                dxt[2u * k]      += (float)(g * (m[0] * d0 + m[1] * d1));
                dxt[2u * k + 1u] += (float)(g * (m[2] * d0 + m[3] * d1));
            }
            if (drs) {
                drs[2u * k] += (float)d0;
                drs[2u * k + 1u] += (float)d1;
            }
            if (src) {
                const double x0 = (double)src[2u * k];
                const double x1 = (double)src[2u * k + 1u];
                dg += d0 * (m[0] * x0 + m[1] * x1) + d1 * (m[2] * x0 + m[3] * x1);
            }
        }
        if ((dim & 1u) != 0u) {
            const size_t last = dim - 1u;
            if (dxt) dxt[last] += (float)(g * (double)dy[last]);
            if (drs) drs[last] += dy[last];
            if (src) dg += (double)dy[last] * (double)src[last];
        }
    }
    if (dgate) *dgate += dg;
    return 0;
}
