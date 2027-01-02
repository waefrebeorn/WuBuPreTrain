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

/* Effective rotary frequency for the curvature-aware Riemannian RoPE.  Shared
 * verbatim by the CPU reference (src/wubu_model.c) and the CUDA/HIP hyp-rope
 * kernels so a YaRN/long-context config rotates identically on every device.
 * All context/YaRN fields are runtime arguments (no baked constants besides
 * the documented YaRN beta thresholds and the 128-token legacy fallback). */
WUBU_KMATH_QUAL double wubu_kmath_hyp_rope_eff_freq(double rope_base, double ctx_scale,
                                                    double yarn_scale, double yarn_orig_ctx,
                                                    double fallback_ctx, double max_ctx,
                                                    double d_head, double j,
                                                    double *amp_out)
{
    double scale = (ctx_scale > 0.0) ? ctx_scale : 1.0;
    double orig_ctx = (yarn_orig_ctx > 0.0) ? yarn_orig_ctx
                                            : (fallback_ctx > 0.0 ? fallback_ctx : 128.0);
    double dyn_s = (yarn_scale > 1.0) ? yarn_scale : 1.0;
    if (max_ctx > 0.0 && max_ctx > orig_ctx && orig_ctx > 0.0) {
        double needed = max_ctx / orig_ctx;
        if (needed > dyn_s) dyn_s = needed;
    }
    const int use_yarn = (dyn_s > 1.0);
    const double ys = use_yarn ? dyn_s : 1.0;
    const double amp = use_yarn ? (0.1 * log(ys) + 1.0) : 1.0;
    const double beta_fast = 32.0;
    const double beta_slow = 1.0;
    double eff_base = rope_base;
    if (use_yarn && ys > 4.0 && d_head > 2.0) {
        double ntk_exp = d_head / (d_head - 2.0);
        eff_base = eff_base * pow(ys * 0.5, ntk_exp * 0.25);
    }
    double base_freq = pow(eff_base, -2.0 * j / d_head);
    double freq = base_freq / scale;
    if (use_yarn) {
        double wavelength = 6.28318530717958647692528676655900577 / base_freq;
        double ratio = orig_ctx / wavelength;
        double gamma = (ratio - beta_slow) / (beta_fast - beta_slow);
        if (gamma < 0.0) gamma = 0.0;
        if (gamma > 1.0) gamma = 1.0;
        freq = ((1.0 - gamma) * (base_freq / ys) + gamma * base_freq) / scale;
    }
    if (amp_out) *amp_out = amp;
    return freq;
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

/* ---- HPQ (staged geodesic residual VQ) device math --------------------- */
/* Shared verbatim by the CPU reference (src/wubu_hpq.c) and the CUDA kernel
 * so the acosh geodesic distance, ball projection and greedy stage assignment
 * are identical on every device. */

WUBU_KMATH_QUAL float wubu_kmath_hpq_geodesic(float c_in, const float *a,
                                              const float *b, int D)
{
    float ab2 = 0.0f, a2 = 0.0f, b2 = 0.0f;
    for (int d = 0; d < D; d++) {
        float va = a[d], vb = b[d];
        float df = va - vb;
        ab2 += df * df;
        a2 += va * va;
        b2 += vb * vb;
    }
    if (!(c_in > 1e-12f)) return sqrtf(ab2);
    float den = (1.0f - c_in * a2) * (1.0f - c_in * b2);
    if (den < 1e-9f) den = 1e-9f;
    float v = 1.0f + 2.0f * c_in * ab2 / den;
    if (!(v > 1.0f)) v = 1.0f;
    return acoshf(v) / sqrtf(c_in);
}

WUBU_KMATH_QUAL void wubu_kmath_hpq_project(float *v, int D, float cap)
{
    float n2 = 0.0f;
    for (int d = 0; d < D; d++) n2 += v[d] * v[d];
    if (n2 > cap * cap) {
        float s = cap / sqrtf(n2);
        for (int d = 0; d < D; d++) v[d] *= s;
    }
}

/* Greedy staged geodesic assignment. resid is caller-provided scratch of D. */
WUBU_KMATH_QUAL void wubu_kmath_hpq_encode(const float *codebooks, int L, int K,
                                           int D, float c_in, float cap,
                                           const float *x, int *codes,
                                           float *resid)
{
    for (int d = 0; d < D; d++) resid[d] = x[d];
    wubu_kmath_hpq_project(resid, D, cap);
    for (int l = 0; l < L; l++) {
        const float *cbl = codebooks + (size_t)l * (size_t)K * (size_t)D;
        float best = 1e30f;
        int bk = 0;
        for (int k = 0; k < K; k++) {
            float dd = wubu_kmath_hpq_geodesic(c_in, resid,
                                               cbl + (size_t)k * (size_t)D, D);
            if (dd < best) { best = dd; bk = k; }
        }
        codes[l] = bk;
        const float *cb = cbl + (size_t)bk * (size_t)D;
        for (int d = 0; d < D; d++) resid[d] -= cb[d];
        wubu_kmath_hpq_project(resid, D, cap);
    }
}

WUBU_KMATH_QUAL void wubu_kmath_hpq_decode(const float *codebooks, int L, int K,
                                           int D, float cap,
                                           const int *codes, float *out)
{
    for (int d = 0; d < D; d++) out[d] = 0.0f;
    for (int l = 0; l < L; l++) {
        int k = codes[l];
        if (k < 0) k = 0;
        if (k >= K) k = K - 1;
        const float *cb = codebooks + ((size_t)l * (size_t)K + (size_t)k) * (size_t)D;
        for (int d = 0; d < D; d++) out[d] += cb[d];
    }
    wubu_kmath_hpq_project(out, D, cap);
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
/* FFN activations (SwiGLU / ReGLU / GeGLU / ReLU^2 / fast SiLU)              */
/* ------------------------------------------------------------------------- */
/* Kind codes match the CUDA trainer: 0=SwiGLU, 1=ReGLU, 2=GeGLU, 3=ReLU^2,
 * 4=fast rational SiLU. Every branch reproduces the CPU trainer's double
 * precision reference (wubu_model.c) so device and host stay bit-close. */

WUBU_KMATH_QUAL double wubu_kmath_gelu_tanh(double x)
{
    const double k = 0.7978845608028654; /* sqrt(2/pi) */
    double x3 = x * x * x;
    double t = tanh(k * (x + 0.044715 * x3));
    return 0.5 * x * (1.0 + t);
}

WUBU_KMATH_QUAL double wubu_kmath_gelu_tanh_deriv(double x)
{
    const double k = 0.7978845608028654;
    double x3 = x * x * x;
    double t = tanh(k * (x + 0.044715 * x3));
    double dt = 1.0 - t * t;
    double dinner = k * (1.0 + 3.0 * 0.044715 * x * x);
    return 0.5 * (1.0 + t) + 0.5 * x * dt * dinner;
}

WUBU_KMATH_QUAL double wubu_kmath_fast_sigmoid_rational(double g, double *deriv_out)
{
    double y = 0.5 * g;
    int clamped = 0;
    if (y > 4.97) { y = 4.97; clamped = 1; }
    else if (y < -4.97) { y = -4.97; clamped = 1; }
    double y2 = y * y;
    double N = y * (135135.0 + y2 * (17325.0 + y2 * (378.0 + y2)));
    double D = 135135.0 + y2 * (62370.0 + y2 * (3150.0 + y2 * 28.0));
    double t = N / D;
    if (deriv_out) {
        if (clamped) {
            *deriv_out = 0.0;
        } else {
            double Np = 135135.0 + y2 * (51975.0 + y2 * (1890.0 + 7.0 * y2));
            double Dp = y * (124740.0 + y2 * (12600.0 + 168.0 * y2));
            *deriv_out = 0.25 * (Np * D - N * Dp) / (D * D);
        }
    }
    return 0.5 + 0.5 * t;
}

WUBU_KMATH_QUAL double wubu_kmath_ffn_act_fwd(int kind, double g, double up)
{
    if (kind == 1) {
        double r = (g > 0.0) ? g : 0.0;
        return r * up;
    }
    if (kind == 2) return wubu_kmath_gelu_tanh(g) * up;
    if (kind == 3) {
        double r = (g > 0.0) ? g : 0.0;
        return r * r * up;
    }
    if (kind == 4) {
        double s = wubu_kmath_fast_sigmoid_rational(g, NULL);
        return g * s * up;
    }
    double sg = 1.0 / (1.0 + exp(-g));
    return g * sg * up;
}

WUBU_KMATH_QUAL void wubu_kmath_ffn_act_bwd(int kind, double g, double up,
                                            double dm, double *df_gate,
                                            double *df_up)
{
    if (kind == 1) {
        double r = (g > 0.0) ? g : 0.0;
        double dr = (g > 0.0) ? 1.0 : 0.0;
        *df_up = dm * r;
        *df_gate = dm * up * dr;
        return;
    }
    if (kind == 2) {
        *df_up = dm * wubu_kmath_gelu_tanh(g);
        *df_gate = dm * up * wubu_kmath_gelu_tanh_deriv(g);
        return;
    }
    if (kind == 3) {
        double r = (g > 0.0) ? g : 0.0;
        *df_up = dm * r * r;
        *df_gate = dm * up * 2.0 * r;
        return;
    }
    if (kind == 4) {
        double ds = 0.0;
        double s = wubu_kmath_fast_sigmoid_rational(g, &ds);
        *df_up = dm * g * s;
        *df_gate = dm * up * (s + g * ds);
        return;
    }
    double sg = 1.0 / (1.0 + exp(-g));
    double sl = g * sg;
    double dsl = sg + sl * (1.0 - sg);
    *df_up = dm * sl;
    *df_gate = dm * up * dsl;
}

/* Row-wise top-k magnitude mask: exactly the CPU rule in wubu_ffn_topk_mask
 * (k passes selecting the largest |x|, ties keep the earliest index). */
WUBU_KMATH_QUAL void wubu_kmath_topk_mask_row(const float *row, size_t cols,
                                              size_t k, unsigned char *mask)
{
    for (size_t j = 0; j < cols; j++) mask[j] = 0;
    if (k == 0u || k >= cols) {
        for (size_t j = 0; j < cols; j++) mask[j] = 1;
        return;
    }
    for (size_t it = 0; it < k; it++) {
        size_t arg = 0u;
        float best = -1.0f;
        int found = 0;
        for (size_t j = 0; j < cols; j++) {
            if (mask[j]) continue;
            float a = fabsf(row[j]);
            if (!found || a > best) { best = a; arg = j; found = 1; }
        }
        if (!found) break;
        mask[arg] = 1u;
    }
}

/* ------------------------------------------------------------------------- */
/* Double-precision Poincare ball + ball-attention math                       */
/* (mirrors wubu_space.c and wubu_ball_attn.c used by the CPU trainer)        */
/* ------------------------------------------------------------------------- */

WUBU_KMATH_QUAL double wubu_kmath_norm2_f64(const double *a, size_t d)
{
    double s = 0.0;
    for (size_t j = 0; j < d; j++) s += a[j] * a[j];
    return s;
}

WUBU_KMATH_QUAL double wubu_kmath_dot_f64(const double *a, const double *b, size_t d)
{
    double s = 0.0;
    for (size_t j = 0; j < d; j++) s += a[j] * b[j];
    return s;
}

WUBU_KMATH_QUAL void wubu_kmath_expmap0_f64(double c, const double *v,
                                            double *out, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t j = 0; j < d; j++) out[j] = v[j];
        return;
    }
    double sc = sqrt(c);
    double n = sqrt(wubu_kmath_norm2_f64(v, d));
    if (n < 1e-12) {
        for (size_t j = 0; j < d; j++) out[j] = v[j];
        return;
    }
    double factor = wubu_kmath_tanh_over_u(sc * n);
    for (size_t j = 0; j < d; j++) out[j] = factor * v[j];
}

WUBU_KMATH_QUAL void wubu_kmath_logmap0_f64(double c, const double *y,
                                            double *out, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t j = 0; j < d; j++) out[j] = y[j];
        return;
    }
    double sc = sqrt(c);
    double n = sqrt(wubu_kmath_norm2_f64(y, d));
    if (n < 1e-12) {
        for (size_t j = 0; j < d; j++) out[j] = y[j];
        return;
    }
    double arg = sc * n;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double factor = wubu_kmath_atanh_over_u(arg);
    for (size_t j = 0; j < d; j++) out[j] = factor * y[j];
}

WUBU_KMATH_QUAL void wubu_kmath_expmap0_bwd_f64(double c, const double *v,
                                                const double *dy, double *dv,
                                                double *dc, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t j = 0; j < d; j++) dv[j] = dy[j];
        if (dc) *dc = 0.0;
        return;
    }
    double sc = sqrt(c);
    double r = sqrt(wubu_kmath_norm2_f64(v, d));
    if (r < 1e-8) {
        for (size_t j = 0; j < d; j++) dv[j] = dy[j];
        if (dc) *dc = 0.0;
        return;
    }
    double u = sc * r;
    double g = wubu_kmath_tanh_over_u(u);
    double gp = wubu_kmath_tanh_over_u_deriv(u);
    double dot = wubu_kmath_dot_f64(dy, v, d);
    double coef = (gp * sc / r) * dot;
    for (size_t j = 0; j < d; j++) dv[j] = g * dy[j] + coef * v[j];
    if (dc) *dc = gp * (r / (2.0 * sc)) * dot;
}

WUBU_KMATH_QUAL void wubu_kmath_logmap0_bwd_f64(double c, const double *y,
                                                const double *dv, double *dy,
                                                double *dc, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t j = 0; j < d; j++) dy[j] = dv[j];
        if (dc) *dc = 0.0;
        return;
    }
    double sc = sqrt(c);
    double r = sqrt(wubu_kmath_norm2_f64(y, d));
    if (r < 1e-8) {
        for (size_t j = 0; j < d; j++) dy[j] = dv[j];
        if (dc) *dc = 0.0;
        return;
    }
    double u = sc * r;
    if (u >= 1.0 - 1e-10) u = 1.0 - 1e-10;
    double h = wubu_kmath_atanh_over_u(u);
    double hp = wubu_kmath_atanh_over_u_deriv(u);
    double dot = wubu_kmath_dot_f64(dv, y, d);
    double coef = (hp * sc / r) * dot;
    for (size_t j = 0; j < d; j++) dy[j] = h * dv[j] + coef * y[j];
    if (dc) *dc = hp * (r / (2.0 * sc)) * dot;
}

WUBU_KMATH_QUAL void wubu_kmath_attn_clamp_ball(double c, double *p, size_t d,
                                                double bound)
{
    double r2 = wubu_kmath_norm2_f64(p, d);
    if (!isfinite(r2)) return;
    double q = c * r2;
    if (q > bound) {
        double s = sqrt(bound / q);
        for (size_t j = 0; j < d; j++) p[j] *= s;
    }
}

WUBU_KMATH_QUAL void wubu_kmath_attn_lift_fwd(double c, double tau,
                                              const double *u, double *p,
                                              size_t d, double bound)
{
    double u2 = wubu_kmath_norm2_f64(u, d);
    if (!isfinite(u2)) {
        for (size_t j = 0; j < d; j++) p[j] = 0.0;
        return;
    }
    double denom = 1.0 + tau * u2;
    double inv_s = (denom > 0.0 && isfinite(denom)) ? 1.0 / sqrt(denom) : 0.0;
    double w[64];
    if (d > 64u) {
        for (size_t j = 0; j < d; j++) p[j] = 0.0;
        return;
    }
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    wubu_kmath_expmap0_f64(c, w, p, d);
    wubu_kmath_attn_clamp_ball(c, p, d, bound);
}

WUBU_KMATH_QUAL void wubu_kmath_attn_lift_bwd(double c, double tau,
                                              const double *u, const double *dp,
                                              double *du, double *dc, size_t d)
{
    double u2 = wubu_kmath_norm2_f64(u, d);
    double s = sqrt(1.0 + tau * u2);
    double inv_s = 1.0 / s;
    double w[64], dw[64];
    if (d > 64u) {
        for (size_t j = 0; j < d; j++) du[j] = 0.0;
        return;
    }
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    double dc_exp = 0.0;
    wubu_kmath_expmap0_bwd_f64(c, w, dp, dw, &dc_exp, d);
    *dc += dc_exp;
    double udw = 0.0;
    for (size_t j = 0; j < d; j++) udw += u[j] * dw[j];
    double inv_s3 = inv_s * inv_s * inv_s;
    for (size_t j = 0; j < d; j++)
        du[j] = inv_s * dw[j] - tau * inv_s3 * udw * u[j];
}

WUBU_KMATH_QUAL void wubu_kmath_attn_midpoint_fwd(double c, const double *const *pts,
                                                  const double *w, int n, double *out,
                                                  size_t d, double meps, double bound)
{
    double mK[64];
    if (d > 64u) {
        for (size_t j = 0; j < d; j++) out[j] = 0.0;
        return;
    }
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    double S = 0.0;
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = wubu_kmath_norm2_f64(p, d);
        double a = 1.0 - c * r2;
        if (a < meps) a = meps;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabs(S) < 1e-15) S = 1e-15;
    double invS = 1.0 / S;
    double k2 = 0.0;
    for (size_t j = 0; j < d; j++) { mK[j] *= invS; k2 += mK[j] * mK[j]; }
    double inside = 1.0 - c * k2;
    if (inside < 1e-15) inside = 1e-15;
    double denom = 1.0 + sqrt(inside);
    for (size_t j = 0; j < d; j++) out[j] = mK[j] / denom;
    wubu_kmath_attn_clamp_ball(c, out, d, bound);
}

WUBU_KMATH_QUAL void wubu_kmath_attn_midpoint_bwd(double c, const double *const *pts,
                                                  const double *w, int n,
                                                  const double *dmP, double *const *dpts,
                                                  double *dw, double *dc,
                                                  size_t d, double meps)
{
    double mK[64], gK[64];
    if (d > 64u) return;
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    double S = 0.0;
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = wubu_kmath_norm2_f64(p, d);
        double a = 1.0 - c * r2;
        if (a < meps) a = meps;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabs(S) < 1e-15) S = 1e-15;
    double invS = 1.0 / S;
    for (size_t j = 0; j < d; j++) mK[j] *= invS;

    double k2 = wubu_kmath_norm2_f64(mK, d);
    double inside = 1.0 - c * k2;
    if (inside < 1e-15) inside = 1e-15;
    double rad = sqrt(inside);
    double q = 1.0 + rad;

    double gdotM = wubu_kmath_dot_f64(dmP, mK, d);
    double A = 1.0 / q;
    double B = c / (q * q * (rad > 1e-15 ? rad : 1e-15));
    for (size_t j = 0; j < d; j++) gK[j] = A * dmP[j] + B * gdotM * mK[j];

    *dc += gdotM * k2 / (2.0 * rad * q * q);

    double hdotM = wubu_kmath_dot_f64(gK, mK, d);
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = wubu_kmath_norm2_f64(p, d);
        double a = 1.0 - c * r2;
        if (a < meps) a = meps;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        double hdotv = wubu_kmath_dot_f64(gK, p, d);
        double diff = hdotv - hdotM;
        if (dw) {
            double t = 0.0;
            for (size_t j = 0; j < d; j++)
                t += gK[j] * ((2.0 / a) * p[j] - gamma * mK[j]);
            dw[i] += t * invS;
        }
        double vcoef = 4.0 * c * wi / (a * a);
        double acc_coef = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++)
            dpts[i][j] += invS * (acc_coef * gK[j] + vcoef * diff * p[j]);
        *dc += invS * (2.0 * wi * r2 / (a * a)) * diff;
    }
}

WUBU_KMATH_QUAL double wubu_kmath_attn_geo_score_fwd(double c, double beta,
                                                     const double *q, const double *k,
                                                     size_t d, double deps)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dq = q[j] - k[j];
        diff2 += dq * dq;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0)) return 0.0;
    double d1 = 1.0 - c * q2;
    if (d1 < deps) d1 = deps;
    double d2 = 1.0 - c * k2;
    if (d2 < deps) d2 = deps;
    double delta = 2.0 * c * diff2 / (d1 * d2);
    if (!isfinite(delta)) delta = 1e300;
    double f;
    if (delta < 1e-6) {
        f = 2.0 * delta * (1.0 - delta / 6.0);
    } else {
        double a = acosh(1.0 + delta);
        f = a * a;
    }
    double D2 = f / c;
    double s = -0.5 * beta * D2 / sqrt((double)d);
    return isfinite(s) ? s : 0.0;
}

WUBU_KMATH_QUAL void wubu_kmath_attn_geo_score_bwd(double c, double beta,
                                                   const double *q, const double *k,
                                                   size_t d, double dL_ds,
                                                   double *dq, double *dk,
                                                   double *dc, double *dbeta,
                                                   double deps)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dq_v = q[j] - k[j];
        diff2 += dq_v * dq_v;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0) ||
        !isfinite(dL_ds)) return;
    double d1 = 1.0 - c * q2;
    if (d1 < deps) d1 = deps;
    double d2 = 1.0 - c * k2;
    if (d2 < deps) d2 = deps;
    double delta = 2.0 * c * diff2 / (d1 * d2);
    if (!isfinite(delta)) delta = 1e300;
    double f, fp;
    if (delta < 1e-6) {
        f = 2.0 * delta * (1.0 - delta / 6.0);
        fp = 2.0 * (1.0 - delta / 3.0);
    } else {
        double a = acosh(1.0 + delta);
        f = a * a;
        fp = 2.0 * a / (sqrt(delta) * sqrt(delta + 2.0));
    }
    double D2 = f / c;
    double sqD = sqrt((double)d);
    double s_delta = -0.5 * beta * fp / (c * sqD);
    double pdelta_pc = delta / c
                     + 2.0 * c * diff2 * (q2 * d2 + k2 * d1) / ((d1 * d2) * (d1 * d2));
    double s_c = 0.5 * beta * f / (sqD * c * c);
    double s_beta = -0.5 * D2 / sqD;

    double L_delta = dL_ds * s_delta;
    *dc += dL_ds * s_c + L_delta * pdelta_pc;
    *dbeta += dL_ds * s_beta;

    double g = 4.0 * c / (d1 * d2);
    double cdiff_d1 = c * diff2 / d1;
    double cdiff_d2 = c * diff2 / d2;
    for (size_t j = 0; j < d; j++) {
        double qk = q[j] - k[j];
        dq[j] += L_delta * g * (qk + cdiff_d1 * q[j]);
        dk[j] += L_delta * g * (-qk + cdiff_d2 * k[j]);
    }
}

/* Gated DeltaNet-2 single-token state step (basic rule, no slow/surprise
 * extensions). Mirrors delta_block_forward / delta_block_backward. */
WUBU_KMATH_QUAL void wubu_kmath_delta_step_fwd(const double *kraw, const double *qraw,
                                               const double *v, double za, double zb,
                                               const float *state_prev, float *state_out,
                                               double *o_out, double *alpha_out,
                                               double *beta_out, size_t R, double eps)
{
    double k[64], q[64], e[64];
    double nk = eps, nq = eps;
    for (size_t r = 0; r < R; r++) {
        nk += kraw[r] * kraw[r];
        nq += qraw[r] * qraw[r];
    }
    double rk_n = 1.0 / sqrt(nk);
    double rq_n = 1.0 / sqrt(nq);
    for (size_t r = 0; r < R; r++) {
        k[r] = kraw[r] * rk_n;
        q[r] = qraw[r] * rq_n;
    }
    double alpha = 1.0 / (1.0 + exp(-za));
    double beta = 1.0 / (1.0 + exp(-zb));
    for (size_t i = 0; i < R; i++) {
        double pi = 0.0;
        if (state_prev) {
            for (size_t j = 0; j < R; j++)
                pi += (double)state_prev[i * R + j] * k[j];
        }
        e[i] = v[i] - alpha * pi;
    }
    for (size_t i = 0; i < R; i++) {
        for (size_t j = 0; j < R; j++) {
            double prev = state_prev ? (double)state_prev[i * R + j] : 0.0;
            state_out[i * R + j] = (float)(alpha * prev + beta * e[i] * k[j]);
        }
    }
    for (size_t i = 0; i < R; i++) {
        double acc = 0.0;
        for (size_t j = 0; j < R; j++) acc += (double)state_out[i * R + j] * q[j];
        o_out[i] = acc;
    }
    if (alpha_out) *alpha_out = alpha;
    if (beta_out) *beta_out = beta;
}

/* Reverse-mode single-step gradient of the delta rule. G is the running
 * dS (R x R, double). On return: dk/dq/dv/dza/dzb are ACCUMULATED and G holds
 * the gradient wrt the previous state. */
WUBU_KMATH_QUAL void wubu_kmath_delta_step_bwd(const double *kraw, const double *qraw,
                                               const double *v, double alpha, double beta,
                                               const float *state_prev, const float *state_cur,
                                               const double *dout, double *d_kraw,
                                               double *d_qraw, double *dv,
                                               double *dza, double *dzb,
                                               double G[64 * 64], size_t R, double eps)
{
    double k[64], q[64], p[64], e[64], dq[64], de[64], dk[64], hk[64];
    double nk = eps, nq = eps;
    for (size_t r = 0; r < R; r++) {
        nk += kraw[r] * kraw[r];
        nq += qraw[r] * qraw[r];
    }
    double rk_n = 1.0 / sqrt(nk);
    double rq_n = 1.0 / sqrt(nq);
    for (size_t r = 0; r < R; r++) {
        k[r] = kraw[r] * rk_n;
        q[r] = qraw[r] * rq_n;
    }

    /* o_t = S_t q_t, G += do_t q_t^T, dq = S_t^T do_t */
    for (size_t j = 0; j < R; j++) dq[j] = 0.0;
    for (size_t i = 0; i < R; i++) {
        const float *St_i = state_cur + i * R;
        double doi = dout[i];
        double *G_i = G + i * R;
        for (size_t j = 0; j < R; j++) {
            G_i[j] += doi * q[j];
            dq[j] += (double)St_i[j] * doi;
        }
    }

    /* p_t = S_{t-1} k_t, e_t = v_t - alpha * p_t */
    for (size_t i = 0; i < R; i++) {
        double pi = 0.0;
        if (state_prev) {
            const float *Sp_i = state_prev + i * R;
            for (size_t j = 0; j < R; j++) pi += (double)Sp_i[j] * k[j];
        }
        p[i] = pi;
        e[i] = v[i] - alpha * pi;
    }

    double dalpha = 0.0, dbeta = 0.0;
    for (size_t j = 0; j < R; j++) dk[j] = 0.0;
    for (size_t i = 0; i < R; i++) {
        const double *G_i = G + i * R;
        double hki = 0.0;
        if (state_prev) {
            const float *Sp_i = state_prev + i * R;
            for (size_t j = 0; j < R; j++) {
                hki += G_i[j] * k[j];
                dalpha += G_i[j] * (double)Sp_i[j];
            }
        } else {
            for (size_t j = 0; j < R; j++) hki += G_i[j] * k[j];
        }
        hk[i] = hki;
        dbeta += e[i] * hki;
    }
    for (size_t i = 0; i < R; i++) {
        const double *G_i = G + i * R;
        de[i] = beta * hk[i];
        double dp_i = -alpha * de[i];
        dalpha -= de[i] * p[i];
        double bei = beta * e[i];
        if (state_prev) {
            const float *Sp_i = state_prev + i * R;
            for (size_t j = 0; j < R; j++)
                dk[j] += G_i[j] * bei + (double)Sp_i[j] * dp_i;
        } else {
            for (size_t j = 0; j < R; j++) dk[j] += G_i[j] * bei;
        }
    }

    /* Propagate G to S_{t-1}: G_{t-1} = alpha G_t + dp_t k_t^T */
    for (size_t i = 0; i < R; i++) {
        double *G_i = G + i * R;
        double dp_i = -alpha * de[i];
        for (size_t j = 0; j < R; j++) G_i[j] = alpha * G_i[j] + dp_i * k[j];
    }

    /* Normalization backward (writes absolute gradients into d_kraw/d_qraw/dv) */
    double kdotdk = 0.0, qdotdq = 0.0;
    for (size_t r = 0; r < R; r++) {
        kdotdk += kraw[r] * dk[r];
        qdotdq += qraw[r] * dq[r];
    }
    double rk3 = rk_n * rk_n * rk_n;
    double rq3 = rq_n * rq_n * rq_n;
    for (size_t r = 0; r < R; r++) {
        d_kraw[r] = rk_n * dk[r] - rk3 * kdotdk * kraw[r];
        d_qraw[r] = rq_n * dq[r] - rq3 * qdotdq * qraw[r];
        dv[r] = de[r];
    }

    double sa = alpha * (1.0 - alpha);
    double sb = beta * (1.0 - beta);
    *dza = dalpha * sa;
    *dzb = dbeta * sb;
}


/* ------------------------------------------------------------------------- */
/* Single-precision hot-path mirrors                                        */
/*                                                                          */
/* The recurrence / ball-attention samplers run on the GPU tensor core path  */
/* once per token and are arithmetic-latency bound; T4-class parts execute   */
/* fp64 at 1/32 of fp32. These mirror the f64 helpers in float, keeping the  */
/* same branch structure and clamps so the math is unchanged up to rounding. */
/* ------------------------------------------------------------------------- */

WUBU_KMATH_QUAL float wubu_kmath_tanh_over_u_f32(float u)
{
    float u2 = u * u;
    if (u2 < 1e-6f) return 1.0f - u2 / 3.0f;
    return tanhf(u) / u;
}

WUBU_KMATH_QUAL float wubu_kmath_tanh_over_u_deriv_f32(float u)
{
    float u2 = u * u;
    if (u2 < 1e-6f) return -2.0f * u / 3.0f;
    float th = tanhf(u);
    return (u * (1.0f - th * th) - th) / u2;
}

WUBU_KMATH_QUAL float wubu_kmath_atanh_over_u_f32(float u)
{
    float u2 = u * u;
    if (u2 < 1e-6f) return 1.0f + u2 / 3.0f;
    return atanhf(u) / u;
}

WUBU_KMATH_QUAL float wubu_kmath_atanh_over_u_deriv_f32(float u)
{
    float u2 = u * u;
    if (u2 < 1e-6f) return 2.0f * u / 3.0f;
    float a = atanhf(u);
    return (u / (1.0f - u2) - a) / u2;
}

WUBU_KMATH_QUAL float wubu_kmath_norm2_f32(const float *a, size_t d)
{
    float s = 0.0f;
    for (size_t j = 0; j < d; j++) s += a[j] * a[j];
    return s;
}

WUBU_KMATH_QUAL float wubu_kmath_dot_f32(const float *a, const float *b, size_t d)
{
    float s = 0.0f;
    for (size_t j = 0; j < d; j++) s += a[j] * b[j];
    return s;
}

WUBU_KMATH_QUAL void wubu_kmath_expmap0_f32(float c, const float *v,
                                            float *out, size_t d)
{
    if (!(c > 0.0f)) {
        for (size_t j = 0; j < d; j++) out[j] = v[j];
        return;
    }
    float sc = sqrtf(c);
    float n = sqrtf(wubu_kmath_norm2_f32(v, d));
    if (n < 1e-7f) {
        for (size_t j = 0; j < d; j++) out[j] = v[j];
        return;
    }
    float factor = wubu_kmath_tanh_over_u_f32(sc * n);
    for (size_t j = 0; j < d; j++) out[j] = factor * v[j];
}

WUBU_KMATH_QUAL void wubu_kmath_logmap0_f32(float c, const float *y,
                                            float *out, size_t d)
{
    if (!(c > 0.0f)) {
        for (size_t j = 0; j < d; j++) out[j] = y[j];
        return;
    }
    float sc = sqrtf(c);
    float n = sqrtf(wubu_kmath_norm2_f32(y, d));
    if (n < 1e-7f) {
        for (size_t j = 0; j < d; j++) out[j] = y[j];
        return;
    }
    float arg = sc * n;
    if (arg >= 1.0f - 1e-6f) arg = 1.0f - 1e-6f;
    float factor = wubu_kmath_atanh_over_u_f32(arg);
    for (size_t j = 0; j < d; j++) out[j] = factor * y[j];
}

WUBU_KMATH_QUAL void wubu_kmath_expmap0_bwd_f32(float c, const float *v,
                                                const float *dy, float *dv,
                                                float *dc, size_t d)
{
    if (!(c > 0.0f)) {
        for (size_t j = 0; j < d; j++) dv[j] = dy[j];
        if (dc) *dc = 0.0f;
        return;
    }
    float sc = sqrtf(c);
    float r = sqrtf(wubu_kmath_norm2_f32(v, d));
    if (r < 1e-6f) {
        for (size_t j = 0; j < d; j++) dv[j] = dy[j];
        if (dc) *dc = 0.0f;
        return;
    }
    float u = sc * r;
    float g = wubu_kmath_tanh_over_u_f32(u);
    float gp = wubu_kmath_tanh_over_u_deriv_f32(u);
    float dot = wubu_kmath_dot_f32(dy, v, d);
    float coef = (gp * sc / r) * dot;
    for (size_t j = 0; j < d; j++) dv[j] = g * dy[j] + coef * v[j];
    if (dc) *dc = gp * (r / (2.0f * sc)) * dot;
}

WUBU_KMATH_QUAL void wubu_kmath_logmap0_bwd_f32(float c, const float *y,
                                                const float *dv, float *dy,
                                                float *dc, size_t d)
{
    if (!(c > 0.0f)) {
        for (size_t j = 0; j < d; j++) dy[j] = dv[j];
        if (dc) *dc = 0.0f;
        return;
    }
    float sc = sqrtf(c);
    float r = sqrtf(wubu_kmath_norm2_f32(y, d));
    if (r < 1e-6f) {
        for (size_t j = 0; j < d; j++) dy[j] = dv[j];
        if (dc) *dc = 0.0f;
        return;
    }
    float u = sc * r;
    if (u >= 1.0f - 1e-6f) u = 1.0f - 1e-6f;
    float h = wubu_kmath_atanh_over_u_f32(u);
    float hp = wubu_kmath_atanh_over_u_deriv_f32(u);
    float dot = wubu_kmath_dot_f32(dv, y, d);
    float coef = (hp * sc / r) * dot;
    for (size_t j = 0; j < d; j++) dy[j] = h * dv[j] + coef * y[j];
    if (dc) *dc = hp * (r / (2.0f * sc)) * dot;
}

WUBU_KMATH_QUAL void wubu_kmath_attn_clamp_ball_f32(float c, float *p, size_t d,
                                                    float bound)
{
    float r2 = wubu_kmath_norm2_f32(p, d);
    if (!isfinite(r2)) return;
    float q = c * r2;
    if (q > bound) {
        float s = sqrtf(bound / q);
        for (size_t j = 0; j < d; j++) p[j] *= s;
    }
}

WUBU_KMATH_QUAL void wubu_kmath_attn_lift_fwd_f32(float c, float tau,
                                                  const float *u, float *p,
                                                  size_t d, float bound)
{
    float u2 = wubu_kmath_norm2_f32(u, d);
    if (!isfinite(u2)) {
        for (size_t j = 0; j < d; j++) p[j] = 0.0f;
        return;
    }
    float denom = 1.0f + tau * u2;
    float inv_s = (denom > 0.0f && isfinite(denom)) ? 1.0f / sqrtf(denom) : 0.0f;
    float w[64];
    if (d > 64u) {
        for (size_t j = 0; j < d; j++) p[j] = 0.0f;
        return;
    }
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    wubu_kmath_expmap0_f32(c, w, p, d);
    wubu_kmath_attn_clamp_ball_f32(c, p, d, bound);
}

WUBU_KMATH_QUAL void wubu_kmath_attn_lift_bwd_f32(float c, float tau,
                                                  const float *u, const float *dp,
                                                  float *du, float *dc, size_t d)
{
    float u2 = wubu_kmath_norm2_f32(u, d);
    float s = sqrtf(1.0f + tau * u2);
    float inv_s = 1.0f / s;
    float w[64], dw[64];
    if (d > 64u) {
        for (size_t j = 0; j < d; j++) du[j] = 0.0f;
        return;
    }
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    float dc_exp = 0.0f;
    wubu_kmath_expmap0_bwd_f32(c, w, dp, dw, &dc_exp, d);
    *dc += dc_exp;
    float udw = 0.0f;
    for (size_t j = 0; j < d; j++) udw += u[j] * dw[j];
    float inv_s3 = inv_s * inv_s * inv_s;
    for (size_t j = 0; j < d; j++)
        du[j] = inv_s * dw[j] - tau * inv_s3 * udw * u[j];
}

WUBU_KMATH_QUAL void wubu_kmath_attn_midpoint_fwd_f32(float c,
                                                      const float *const *pts,
                                                      const float *w, int n,
                                                      float *out, size_t d,
                                                      float meps, float bound)
{
    float mK[64];
    if (d > 64u) {
        for (size_t j = 0; j < d; j++) out[j] = 0.0f;
        return;
    }
    for (size_t j = 0; j < d; j++) mK[j] = 0.0f;
    float S = 0.0f;
    for (int i = 0; i < n; i++) {
        const float *p = pts[i];
        float r2 = wubu_kmath_norm2_f32(p, d);
        float a = 1.0f - c * r2;
        if (a < meps) a = meps;
        float gamma = 2.0f / a - 1.0f;
        float wi = w ? w[i] : 1.0f;
        S += wi * gamma;
        float scale = 2.0f * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabsf(S) < 1e-12f) S = 1e-12f;
    float invS = 1.0f / S;
    float k2 = 0.0f;
    for (size_t j = 0; j < d; j++) { mK[j] *= invS; k2 += mK[j] * mK[j]; }
    float inside = 1.0f - c * k2;
    if (inside < 1e-12f) inside = 1e-12f;
    float denom = 1.0f + sqrtf(inside);
    for (size_t j = 0; j < d; j++) out[j] = mK[j] / denom;
    wubu_kmath_attn_clamp_ball_f32(c, out, d, bound);
}

WUBU_KMATH_QUAL void wubu_kmath_attn_midpoint_bwd_f32(float c,
                                                      const float *const *pts,
                                                      const float *w, int n,
                                                      const float *dmP,
                                                      float *const *dpts,
                                                      float *dw, float *dc,
                                                      size_t d, float meps)
{
    float mK[64], gK[64];
    if (d > 64u) return;
    for (size_t j = 0; j < d; j++) mK[j] = 0.0f;
    float S = 0.0f;
    for (int i = 0; i < n; i++) {
        const float *p = pts[i];
        float r2 = wubu_kmath_norm2_f32(p, d);
        float a = 1.0f - c * r2;
        if (a < meps) a = meps;
        float gamma = 2.0f / a - 1.0f;
        float wi = w ? w[i] : 1.0f;
        S += wi * gamma;
        float scale = 2.0f * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabsf(S) < 1e-12f) S = 1e-12f;
    float invS = 1.0f / S;
    for (size_t j = 0; j < d; j++) mK[j] *= invS;

    float k2 = wubu_kmath_norm2_f32(mK, d);
    float inside = 1.0f - c * k2;
    if (inside < 1e-12f) inside = 1e-12f;
    float rad = sqrtf(inside);
    float q = 1.0f + rad;

    float gdotM = wubu_kmath_dot_f32(dmP, mK, d);
    float A = 1.0f / q;
    float B = c / (q * q * (rad > 1e-12f ? rad : 1e-12f));
    for (size_t j = 0; j < d; j++) gK[j] = A * dmP[j] + B * gdotM * mK[j];

    *dc += gdotM * k2 / (2.0f * rad * q * q);

    float hdotM = wubu_kmath_dot_f32(gK, mK, d);
    for (int i = 0; i < n; i++) {
        const float *p = pts[i];
        float r2 = wubu_kmath_norm2_f32(p, d);
        float a = 1.0f - c * r2;
        if (a < meps) a = meps;
        float gamma = 2.0f / a - 1.0f;
        float wi = w ? w[i] : 1.0f;
        float hdotv = wubu_kmath_dot_f32(gK, p, d);
        float diff = hdotv - hdotM;
        if (dw) {
            float t = 0.0f;
            for (size_t j = 0; j < d; j++)
                t += gK[j] * ((2.0f / a) * p[j] - gamma * mK[j]);
            dw[i] += t * invS;
        }
        float vcoef = 4.0f * c * wi / (a * a);
        float acc_coef = 2.0f * wi / a;
        for (size_t j = 0; j < d; j++)
            dpts[i][j] += invS * (acc_coef * gK[j] + vcoef * diff * p[j]);
        *dc += invS * (2.0f * wi * r2 / (a * a)) * diff;
    }
}

WUBU_KMATH_QUAL float wubu_kmath_attn_geo_score_fwd_f32(float c, float beta,
                                                        const float *q,
                                                        const float *k,
                                                        size_t d, float deps)
{
    float diff2 = 0.0f, q2 = 0.0f, k2 = 0.0f;
    for (size_t j = 0; j < d; j++) {
        float dq = q[j] - k[j];
        diff2 += dq * dq;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0f)) return 0.0f;
    float d1 = 1.0f - c * q2;
    if (d1 < deps) d1 = deps;
    float d2 = 1.0f - c * k2;
    if (d2 < deps) d2 = deps;
    float delta = 2.0f * c * diff2 / (d1 * d2);
    if (!isfinite(delta)) delta = 1e30f;
    float f;
    if (delta < 1e-6f) {
        f = 2.0f * delta * (1.0f - delta / 6.0f);
    } else {
        float a = acoshf(1.0f + delta);
        f = a * a;
    }
    float D2 = f / c;
    float s = -0.5f * beta * D2 / sqrtf((float)d);
    return isfinite(s) ? s : 0.0f;
}

WUBU_KMATH_QUAL void wubu_kmath_attn_geo_score_bwd_f32(float c, float beta,
                                                       const float *q,
                                                       const float *k,
                                                       size_t d, float dL_ds,
                                                       float *dq, float *dk,
                                                       float *dc, float *dbeta,
                                                       float deps)
{
    float diff2 = 0.0f, q2 = 0.0f, k2 = 0.0f;
    for (size_t j = 0; j < d; j++) {
        float dq_v = q[j] - k[j];
        diff2 += dq_v * dq_v;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0f) ||
        !isfinite(dL_ds)) return;
    float d1 = 1.0f - c * q2;
    if (d1 < deps) d1 = deps;
    float d2 = 1.0f - c * k2;
    if (d2 < deps) d2 = deps;
    float delta = 2.0f * c * diff2 / (d1 * d2);
    if (!isfinite(delta)) delta = 1e30f;
    float f, fp;
    if (delta < 1e-6f) {
        f = 2.0f * delta * (1.0f - delta / 6.0f);
        fp = 2.0f * (1.0f - delta / 3.0f);
    } else {
        float a = acoshf(1.0f + delta);
        f = a * a;
        fp = 2.0f * a / (sqrtf(delta) * sqrtf(delta + 2.0f));
    }
    float D2 = f / c;
    float sqD = sqrtf((float)d);
    float s_delta = -0.5f * beta * fp / (c * sqD);
    float pdelta_pc = delta / c
                    + 2.0f * c * diff2 * (q2 * d2 + k2 * d1) / ((d1 * d2) * (d1 * d2));
    float s_c = 0.5f * beta * f / (sqD * c * c);
    float s_beta = -0.5f * D2 / sqD;

    float L_delta = dL_ds * s_delta;
    *dc += dL_ds * s_c + L_delta * pdelta_pc;
    *dbeta += dL_ds * s_beta;

    float g = 4.0f * c / (d1 * d2);
    float cdiff_d1 = c * diff2 / d1;
    float cdiff_d2 = c * diff2 / d2;
    for (size_t j = 0; j < d; j++) {
        float qk = q[j] - k[j];
        dq[j] += L_delta * g * (qk + cdiff_d1 * q[j]);
        dk[j] += L_delta * g * (-qk + cdiff_d2 * k[j]);
    }
}

WUBU_KMATH_QUAL void wubu_kmath_delta_step_fwd_f32(const float *kraw,
                                                   const float *qraw,
                                                   const float *v, float za,
                                                   float zb, const float *state_prev,
                                                   float *state_out, float *o_out,
                                                   float *alpha_out,
                                                   float *beta_out, size_t R,
                                                   float eps)
{
    float k[64], q[64], e[64];
    float nk = eps, nq = eps;
    for (size_t r = 0; r < R; r++) {
        nk += kraw[r] * kraw[r];
        nq += qraw[r] * qraw[r];
    }
    float rk_n = 1.0f / sqrtf(nk);
    float rq_n = 1.0f / sqrtf(nq);
    for (size_t r = 0; r < R; r++) {
        k[r] = kraw[r] * rk_n;
        q[r] = qraw[r] * rq_n;
    }
    float alpha = 1.0f / (1.0f + expf(-za));
    float beta = 1.0f / (1.0f + expf(-zb));
    for (size_t i = 0; i < R; i++) {
        float pi = 0.0f;
        if (state_prev) {
            for (size_t j = 0; j < R; j++) pi += state_prev[i * R + j] * k[j];
        }
        e[i] = v[i] - alpha * pi;
    }
    for (size_t i = 0; i < R; i++) {
        for (size_t j = 0; j < R; j++) {
            float prev = state_prev ? state_prev[i * R + j] : 0.0f;
            state_out[i * R + j] = alpha * prev + beta * e[i] * k[j];
        }
    }
    for (size_t i = 0; i < R; i++) {
        float acc = 0.0f;
        for (size_t j = 0; j < R; j++) acc += state_out[i * R + j] * q[j];
        o_out[i] = acc;
    }
    if (alpha_out) *alpha_out = alpha;
    if (beta_out) *beta_out = beta;
}

WUBU_KMATH_QUAL void wubu_kmath_delta_step_bwd_f32(const float *kraw,
                                                   const float *qraw,
                                                   const float *v, float alpha,
                                                   float beta, const float *state_prev,
                                                   const float *state_cur,
                                                   const float *dout, float *d_kraw,
                                                   float *d_qraw, float *dv,
                                                   float *dza, float *dzb,
                                                   float *G, size_t R, float eps)
{
    float k[64], q[64], p[64], e[64], dq[64], de[64], dk[64], hk[64];
    float nk = eps, nq = eps;
    for (size_t r = 0; r < R; r++) {
        nk += kraw[r] * kraw[r];
        nq += qraw[r] * qraw[r];
    }
    float rk_n = 1.0f / sqrtf(nk);
    float rq_n = 1.0f / sqrtf(nq);
    for (size_t r = 0; r < R; r++) {
        k[r] = kraw[r] * rk_n;
        q[r] = qraw[r] * rq_n;
    }

    for (size_t j = 0; j < R; j++) dq[j] = 0.0f;
    for (size_t i = 0; i < R; i++) {
        const float *St_i = state_cur + i * R;
        float doi = dout[i];
        float *G_i = G + i * R;
        for (size_t j = 0; j < R; j++) {
            G_i[j] += doi * q[j];
            dq[j] += St_i[j] * doi;
        }
    }

    for (size_t i = 0; i < R; i++) {
        float pi = 0.0f;
        if (state_prev) {
            const float *Sp_i = state_prev + i * R;
            for (size_t j = 0; j < R; j++) pi += Sp_i[j] * k[j];
        }
        p[i] = pi;
        e[i] = v[i] - alpha * pi;
    }

    float dalpha = 0.0f, dbeta = 0.0f;
    for (size_t j = 0; j < R; j++) dk[j] = 0.0f;
    for (size_t i = 0; i < R; i++) {
        const float *G_i = G + i * R;
        float hki = 0.0f;
        if (state_prev) {
            const float *Sp_i = state_prev + i * R;
            for (size_t j = 0; j < R; j++) {
                hki += G_i[j] * k[j];
                dalpha += G_i[j] * Sp_i[j];
            }
        } else {
            for (size_t j = 0; j < R; j++) hki += G_i[j] * k[j];
        }
        hk[i] = hki;
        dbeta += e[i] * hki;
    }
    for (size_t i = 0; i < R; i++) {
        const float *G_i = G + i * R;
        de[i] = beta * hk[i];
        float dp_i = -alpha * de[i];
        dalpha -= de[i] * p[i];
        float bei = beta * e[i];
        if (state_prev) {
            const float *Sp_i = state_prev + i * R;
            for (size_t j = 0; j < R; j++)
                dk[j] += G_i[j] * bei + Sp_i[j] * dp_i;
        } else {
            for (size_t j = 0; j < R; j++) dk[j] += G_i[j] * bei;
        }
    }

    for (size_t i = 0; i < R; i++) {
        float *G_i = G + i * R;
        float dp_i = -alpha * de[i];
        for (size_t j = 0; j < R; j++) G_i[j] = alpha * G_i[j] + dp_i * k[j];
    }

    float kdotdk = 0.0f, qdotdq = 0.0f;
    for (size_t r = 0; r < R; r++) {
        kdotdk += kraw[r] * dk[r];
        qdotdq += qraw[r] * dq[r];
    }
    float rk3 = rk_n * rk_n * rk_n;
    float rq3 = rq_n * rq_n * rq_n;
    for (size_t r = 0; r < R; r++) {
        d_kraw[r] = rk_n * dk[r] - rk3 * kdotdk * kraw[r];
        d_qraw[r] = rq_n * dq[r] - rq3 * qdotdq * qraw[r];
        dv[r] = de[r];
    }

    float sa = alpha * (1.0f - alpha);
    float sb = beta * (1.0f - beta);
    *dza = dalpha * sa;
    *dzb = dbeta * sb;
}

/* On-ball contraction used by the multi-hop message-passing rows.
 * Forward: z = s * y with s = min(1, 0.999*limit/||y||). Backward preserves
 * the radial component when unclamped (s == 1) and projects it out, scaled by
 * s, when clamped. */
WUBU_KMATH_QUAL double wubu_kmath_ball_contract_scale(double r, double limit)
{
    return (limit > 0.0 && r > limit && r > 0.0) ? (0.999 * limit) / r : 1.0;
}

WUBU_KMATH_QUAL double wubu_kmath_ball_contract_bwd(double grad, double coord,
                                                    double r, double udot,
                                                    double scale)
{
    if (!(scale < 1.0)) return grad;
    double u = (r > 0.0) ? coord / r : 0.0;
    return scale * (grad - u * udot);
}

/* Per-level low-rank tangent flow field F(v) = v + gain * MLP(v).
 * z = W_down v + b_down, h = silu(z), MLP(v) = W_up h + b_up.
 * These helpers are the exact arithmetic the CUDA kernels run, and the host
 * parity gate replays the kernel loop over them to check CPU/CUDA parity. */
WUBU_KMATH_QUAL double wubu_kmath_tf_act(double z)
{
    double sg = 1.0 / (1.0 + exp(-z));
    return z * sg;
}

WUBU_KMATH_QUAL double wubu_kmath_tf_act_grad(double z)
{
    double sg = 1.0 / (1.0 + exp(-z));
    return sg * (1.0 + z * (1.0 - sg));
}

WUBU_KMATH_QUAL double wubu_kmath_tf_z(const float *row, const float *x,
                                       double bias, size_t D)
{
    double z = bias;
    for (size_t k = 0; k < D; k++) z += (double)row[k] * (double)x[k];
    return z;
}

WUBU_KMATH_QUAL double wubu_kmath_tf_dhd(const float *w2, size_t R, size_t a,
                                         const float *dy, size_t D)
{
    double dhd = 0.0;
    for (size_t j = 0; j < D; j++) dhd += (double)w2[j * R + a] * (double)dy[j];
    return dhd;
}

WUBU_KMATH_QUAL double wubu_kmath_tf_y(double xj, const float *row,
                                       const float *h, double bias, size_t R,
                                       float gain)
{
    double acc = bias;
    for (size_t a = 0; a < R; a++) acc += (double)row[a] * (double)h[a];
    return (double)xj + (double)gain * acc;
}

WUBU_KMATH_QUAL double wubu_kmath_tf_gz(double gain, double actg, double dhd)
{
    return (double)gain * actg * dhd;
}

WUBU_KMATH_QUAL double wubu_kmath_tf_dv(double dyk, const float *w1,
                                        const float *gz, size_t R, size_t D,
                                        size_t k)
{
    double acc = dyk;
    for (size_t a = 0; a < R; a++) acc += (double)w1[a * D + k] * (double)gz[a];
    return acc;
}

/* Entailment-cone pair-gradient norm cap (shared by the CUDA/HIP kernel and
 * the CPU reference). Returns 1.0 when the cap is disabled or not exceeded. */
WUBU_KMATH_QUAL double wubu_kmath_entail_cone_cap_scale(double grad_norm2,
                                                        double grad_cap)
{
    if (!(grad_cap > 0.0) || !(grad_norm2 > grad_cap * grad_cap)) return 1.0;
    return grad_cap / sqrt(grad_norm2);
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
