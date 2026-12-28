/*
 * wubu_gpu_kernel_math.h -- pure device math shared by the CUDA/HIP kernels
 * and the host parity gate.
 *
 * Host-compilable C11. When compiled by nvcc/hipcc every helper carries the
 * device execution-space qualifier; on the host they are plain static inline
 * functions so the exact same arithmetic can be exercised on a machine with no
 * GPU SDK. Every curvature, clamp epsilon, dimension, transpose flag, tile and
 * block size remains a runtime argument. No launch or buffer glue lives here.
 */
#ifndef WUBU_GPU_KERNEL_MATH_H
#define WUBU_GPU_KERNEL_MATH_H

#include <float.h>
#include <math.h>
#include <stddef.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WUBU_KMATH_QUAL static __device__ __forceinline__
#else
#define WUBU_KMATH_QUAL static inline
#endif

/* ------------------------------------------------------------------------- */
/* Numerically stable double precision helpers                                */
/* ------------------------------------------------------------------------- */

WUBU_KMATH_QUAL double wubu_kmath_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return 1.0 - u2 / 3.0;
    return tanh(u) / u;
}

WUBU_KMATH_QUAL double wubu_kmath_tanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return -2.0 * u / 3.0;
    double th = tanh(u);
    return (u * (1.0 - th * th) - th) / u2;
}

WUBU_KMATH_QUAL double wubu_kmath_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return 1.0 + u2 / 3.0;
    return atanh(u) / u;
}

WUBU_KMATH_QUAL double wubu_kmath_atanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return 2.0 * u / 3.0;
    double a = atanh(u);
    return (u / (1.0 - u2) - a) / u2;
}

WUBU_KMATH_QUAL double wubu_kmath_domain_limit(float domain_eps)
{
    double eps = (domain_eps > 0.0f) ? (double)domain_eps : (double)FLT_EPSILON;
    double lim = 1.0 - eps;
    if (!(lim < 1.0)) lim = 1.0 - (double)FLT_EPSILON;
    return lim;
}

WUBU_KMATH_QUAL double wubu_kmath_delta_floor(double v)
{
    return (v > 0.0) ? v : (double)FLT_MIN;
}

/* ------------------------------------------------------------------------- */
/* Per-element / per-row kernel math                                          */
/* ------------------------------------------------------------------------- */

/* Mobius addition on the Poincare ball: x_i = ca * u_i + cb * v_i. */
WUBU_KMATH_QUAL void wubu_kmath_mobius_coeff(float c_in, float uu, float vv,
                                                    float uv, double *ca, double *cb)
{
    double dc = (double)c_in;
    double A = 1.0 + 2.0 * dc * (double)uv + dc * (double)vv;
    double B = 1.0 - dc * (double)uu;
    double D = 1.0 + 2.0 * dc * (double)uv + dc * dc * (double)uu * (double)vv;
    if (!(D > 0.0)) D = (double)FLT_MIN;
    *ca = A / D;
    *cb = B / D;
}

WUBU_KMATH_QUAL float wubu_kmath_mobius_elem(double ca, double cb,
                                                    float x, float y)
{
    return (float)(ca * (double)x + cb * (double)y);
}

/* Scale factor that projects a row back inside max_norm; 1.0 means unchanged. */
WUBU_KMATH_QUAL float wubu_kmath_ball_clamp_scale(float n2, float max_norm)
{
    float lim2 = max_norm * max_norm;
    if (n2 > lim2 && n2 > 0.0f) return max_norm / sqrtf(n2);
    return 1.0f;
}

/* expmap0: y = tanh(sqrt(c) * ||v||) / (sqrt(c) * ||v||) * v. */
WUBU_KMATH_QUAL float wubu_kmath_expmap0_scale(float c_in, float n2)
{
    double r = sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    double sc = sqrt((double)c_in);
    return (float)wubu_kmath_tanh_over_u(sc * r);
}

WUBU_KMATH_QUAL float wubu_kmath_expmap_elem(float factor, float v)
{
    return factor * v;
}

/* logmap0: x = atanh(sqrt(c) * ||y||) / (sqrt(c) * ||y||) * y. */
WUBU_KMATH_QUAL float wubu_kmath_logmap0_scale(float c_in, float n2,
                                                      float domain_eps)
{
    double sc = sqrt((double)c_in);
    double u = sc * sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    double lim = wubu_kmath_domain_limit(domain_eps);
    if (u > lim) u = lim;
    return (float)wubu_kmath_atanh_over_u(u);
}

/* expmap0 backward: returns the scalar coefficients for dv = g*dy + coef*v. */
WUBU_KMATH_QUAL void wubu_kmath_expmap0_bwd_coeff(float c_in, float n2,
                                                         float dot,
                                                         double *g, double *coef,
                                                         double *dc_out)
{
    double r = sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    if (r <= 0.0) {
        *g = 1.0;
        *coef = 0.0;
        *dc_out = 0.0;
        return;
    }
    double sc = sqrt((double)c_in);
    double u = sc * r;
    double gp = wubu_kmath_tanh_over_u_deriv(u);
    *g = wubu_kmath_tanh_over_u(u);
    *coef = gp * (sc / r) * (double)dot;
    *dc_out = gp * (r / (2.0 * sc)) * (double)dot;
}

/* logmap0 backward: returns the scalar coefficients for dx = h*dy + coef*y. */
WUBU_KMATH_QUAL void wubu_kmath_logmap0_bwd_coeff(float c_in, float n2,
                                                         float dot, float domain_eps,
                                                         double *h, double *coef,
                                                         double *dc_out)
{
    double r = sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    if (r <= 0.0) {
        *h = 1.0;
        *coef = 0.0;
        *dc_out = 0.0;
        return;
    }
    double sc = sqrt((double)c_in);
    double u = sc * r;
    double lim = wubu_kmath_domain_limit(domain_eps);
    if (u > lim) u = lim;
    double hp = wubu_kmath_atanh_over_u_deriv(u);
    *h = wubu_kmath_atanh_over_u(u);
    *coef = hp * (sc / r) * (double)dot;
    *dc_out = hp * (r / (2.0 * sc)) * (double)dot;
}

WUBU_KMATH_QUAL float wubu_kmath_bwd_elem(double scale, double coef,
                                                 float dy, float x)
{
    return (float)(scale * (double)dy + coef * (double)x);
}

/* Poincare distance for one row: d = 2/sqrt(c) * asinh(sqrt(delta/2)). */
WUBU_KMATH_QUAL float wubu_kmath_poincare_dist(float c_in, float xx,
                                                      float yy, float d2)
{
    double dc = (double)c_in;
    double A = wubu_kmath_delta_floor(1.0 - dc * (double)xx);
    double B = wubu_kmath_delta_floor(1.0 - dc * (double)yy);
    double delta = 2.0 * dc * (double)d2 / (A * B);
    double dist = 2.0 * asinh(sqrt(0.5 * delta)) / sqrt(dc);
    return (float)dist;
}

/* RMSNorm forward: r = 1/sqrt(mean(x^2) + eps), y_i = x_i * r * w_i. */
WUBU_KMATH_QUAL double wubu_kmath_rmsnorm_inv_rms_d(float ss, size_t dim,
                                                           float eps)
{
    double e = (eps > 0.0f) ? (double)eps : (double)FLT_EPSILON;
    double mean = (double)ss / (double)dim + e;
    if (!(mean > 0.0)) mean = (double)FLT_MIN;
    return 1.0 / sqrt(mean);
}

WUBU_KMATH_QUAL float wubu_kmath_rmsnorm_inv_rms(float ss, size_t dim,
                                                        float eps)
{
    return (float)wubu_kmath_rmsnorm_inv_rms_d(ss, dim, eps);
}

WUBU_KMATH_QUAL float wubu_kmath_rmsnorm_elem(float x, float r, float w)
{
    return x * r * w;
}

/* RMSNorm backward: dx_i = r*(g_i*w_i - x_i*scf), dw_i += g_i*x_i*r. */
WUBU_KMATH_QUAL double wubu_kmath_rmsnorm_bwd_scf(double r, float dot,
                                                         size_t dim)
{
    return r * r * (double)dot / (double)dim;
}

WUBU_KMATH_QUAL float wubu_kmath_rmsnorm_bwd_dx(double r, float g,
                                                       float w, float x,
                                                       double scf)
{
    return (float)(r * ((double)g * (double)w - (double)x * scf));
}

WUBU_KMATH_QUAL float wubu_kmath_rmsnorm_bwd_dw(float g, float x, double r)
{
    return (float)((double)g * (double)x * r);
}

/* GEMM indexing, inner accumulate and epilogue shared with the tiled kernel. */
WUBU_KMATH_QUAL size_t wubu_kmath_gemm_a_index(size_t row, size_t k,
                                                      int trans_a, size_t lda)
{
    return trans_a ? (k * lda + row) : (row * lda + k);
}

WUBU_KMATH_QUAL size_t wubu_kmath_gemm_b_index(size_t col, size_t k,
                                                      int trans_b, size_t ldb)
{
    return trans_b ? (col * ldb + k) : (k * ldb + col);
}

WUBU_KMATH_QUAL float wubu_kmath_gemm_fma(float acc, float a, float b)
{
    return acc + a * b;
}

WUBU_KMATH_QUAL float wubu_kmath_gemm_epilogue(float alpha, float acc,
                                                      float beta, float c_prev)
{
    float outv = alpha * acc;
    if (beta != 0.0f) outv += beta * c_prev;
    return outv;
}

/* ------------------------------------------------------------------------- */
/* Host row-level drivers (parity gate only; never compiled into device code) */
/* ------------------------------------------------------------------------- */

#if !defined(__CUDACC__) && !defined(__HIPCC__)

static inline void wubu_kmath_host_mobius_add(float c_in, float max_norm,
                                              const float *u, const float *v,
                                              float *out, size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *ur = u + row * dim;
        const float *vr = v + row * dim;
        float *orow = out + row * dim;
        float uu = 0.0f, vv = 0.0f, uv = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            float x = ur[i];
            float y = vr[i];
            uu += x * x;
            vv += y * y;
            uv += x * y;
        }
        double ca, cb;
        wubu_kmath_mobius_coeff(c_in, uu, vv, uv, &ca, &cb);
        float n2 = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            float x = wubu_kmath_mobius_elem(ca, cb, ur[i], vr[i]);
            orow[i] = x;
            n2 += x * x;
        }
        if (max_norm > 0.0f) {
            float scale = wubu_kmath_ball_clamp_scale(n2, max_norm);
            if (scale != 1.0f) {
                for (size_t i = 0; i < dim; i++) orow[i] *= scale;
            }
        }
    }
}

static inline void wubu_kmath_host_expmap0(float c_in, float max_norm,
                                           const float *v, float *out,
                                           size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *vr = v + row * dim;
        float *orow = out + row * dim;
        float n2 = 0.0f;
        for (size_t i = 0; i < dim; i++) n2 += vr[i] * vr[i];
        float factor = wubu_kmath_expmap0_scale(c_in, n2);
        float total = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            float x = wubu_kmath_expmap_elem(factor, vr[i]);
            orow[i] = x;
            total += x * x;
        }
        if (max_norm > 0.0f) {
            float scale = wubu_kmath_ball_clamp_scale(total, max_norm);
            if (scale != 1.0f) {
                for (size_t i = 0; i < dim; i++) orow[i] *= scale;
            }
        }
    }
}

static inline void wubu_kmath_host_logmap0(float c_in, float domain_eps,
                                           const float *y, float *out,
                                           size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *yr = y + row * dim;
        float *orow = out + row * dim;
        float n2 = 0.0f;
        for (size_t i = 0; i < dim; i++) n2 += yr[i] * yr[i];
        float factor = wubu_kmath_logmap0_scale(c_in, n2, domain_eps);
        for (size_t i = 0; i < dim; i++) {
            orow[i] = wubu_kmath_expmap_elem(factor, yr[i]);
        }
    }
}

static inline void wubu_kmath_host_expmap0_bwd(float c_in,
                                               const float *v, const float *dy,
                                               float *dv, float *dc_out,
                                               size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *vr = v + row * dim;
        const float *dyr = dy + row * dim;
        float *dvr = dv + row * dim;
        float n2 = 0.0f, dot = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            n2 += vr[i] * vr[i];
            dot += dyr[i] * vr[i];
        }
        double g, coef, dcv;
        wubu_kmath_expmap0_bwd_coeff(c_in, n2, dot, &g, &coef, &dcv);
        for (size_t i = 0; i < dim; i++) {
            dvr[i] = wubu_kmath_bwd_elem(g, coef, dyr[i], vr[i]);
        }
        if (dc_out) dc_out[row] = (float)dcv;
    }
}

static inline void wubu_kmath_host_logmap0_bwd(float c_in, float domain_eps,
                                               const float *y, const float *dy,
                                               float *dy_out, float *dc_out,
                                               size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *yr = y + row * dim;
        const float *dyr = dy + row * dim;
        float *outr = dy_out + row * dim;
        float n2 = 0.0f, dot = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            n2 += yr[i] * yr[i];
            dot += dyr[i] * yr[i];
        }
        double h, coef, dcv;
        wubu_kmath_logmap0_bwd_coeff(c_in, n2, dot, domain_eps, &h, &coef, &dcv);
        for (size_t i = 0; i < dim; i++) {
            outr[i] = wubu_kmath_bwd_elem(h, coef, dyr[i], yr[i]);
        }
        if (dc_out) dc_out[row] = (float)dcv;
    }
}

static inline void wubu_kmath_host_poincare_dist(float c_in,
                                                 const float *x, const float *y,
                                                 float *out,
                                                 size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *xr = x + row * dim;
        const float *yr = y + row * dim;
        float xx = 0.0f, yy = 0.0f, d2 = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            float a = xr[i];
            float b = yr[i];
            float d = a - b;
            xx += a * a;
            yy += b * b;
            d2 += d * d;
        }
        out[row] = wubu_kmath_poincare_dist(c_in, xx, yy, d2);
    }
}

static inline void wubu_kmath_host_rmsnorm(float eps,
                                           const float *x, const float *weight,
                                           float *out, float *rrms_out,
                                           size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *xr = x + row * dim;
        float *orow = out + row * dim;
        float ss = 0.0f;
        for (size_t i = 0; i < dim; i++) ss += xr[i] * xr[i];
        float r = wubu_kmath_rmsnorm_inv_rms(ss, dim, eps);
        if (rrms_out) rrms_out[row] = r;
        for (size_t i = 0; i < dim; i++) {
            orow[i] = wubu_kmath_rmsnorm_elem(xr[i], r, weight[i]);
        }
    }
}

static inline void wubu_kmath_host_rmsnorm_bwd(float eps,
                                               const float *x, const float *weight,
                                               const float *rrms, const float *dy,
                                               float *dx, float *dw,
                                               size_t batch, size_t dim)
{
    for (size_t row = 0; row < batch; row++) {
        const float *xr = x + row * dim;
        const float *dyr = dy + row * dim;
        float *dxr = dx + row * dim;
        double r;
        if (rrms) {
            r = (double)rrms[row];
        } else {
            float ss = 0.0f;
            for (size_t i = 0; i < dim; i++) ss += xr[i] * xr[i];
            r = wubu_kmath_rmsnorm_inv_rms_d(ss, dim, eps);
        }
        float dot = 0.0f;
        for (size_t i = 0; i < dim; i++) dot += dyr[i] * weight[i] * xr[i];
        double scf = wubu_kmath_rmsnorm_bwd_scf(r, dot, dim);
        for (size_t i = 0; i < dim; i++) {
            dxr[i] = wubu_kmath_rmsnorm_bwd_dx(r, dyr[i], weight[i], xr[i], scf);
            if (dw) {
                dw[i] += wubu_kmath_rmsnorm_bwd_dw(dyr[i], xr[i], r);
            }
        }
    }
}

static inline void wubu_kmath_host_gemm(float alpha, float beta,
                                        int trans_a, int trans_b,
                                        const float *A, const float *B, float *C,
                                        size_t M, size_t N, size_t K,
                                        size_t lda, size_t ldb, size_t ldc)
{
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; k++) {
                float av = A[wubu_kmath_gemm_a_index(i, k, trans_a, lda)];
                float bv = B[wubu_kmath_gemm_b_index(j, k, trans_b, ldb)];
                acc = wubu_kmath_gemm_fma(acc, av, bv);
            }
            C[i * ldc + j] = wubu_kmath_gemm_epilogue(alpha, acc, beta,
                                                      C[i * ldc + j]);
        }
    }
}

#endif /* !__CUDACC__ && !__HIPCC__ */

#endif /* WUBU_GPU_KERNEL_MATH_H */
