/*
 * wubu_fastpath.c -- Runtime-dispatched fused control-path kernels for WuBu.
 *
 * Pure C11. Every scalar loop is marked no-vectorize so the scalar reference
 * stays a true baseline; the AVX2 / AVX-512 paths are target-attributed and
 * selected at run time from the CPUID + XGETBV probe in wubu_kernels.c.
 *
 * Quantization and GEMM are never reimplemented here: BitBall dispatch calls
 * the packed-weight kernel in wubu_bitball.c directly.
 */
#include "wubu_fastpath.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#define WUBU_FASTPATH_X86 1
#include <immintrin.h>
#define WUBU_FP_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WUBU_FP_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#else
#define WUBU_FASTPATH_X86 0
#define WUBU_FP_TARGET_AVX2
#define WUBU_FP_TARGET_AVX512
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define WUBU_FP_NO_VEC __attribute__((optimize("no-tree-vectorize")))
#else
#define WUBU_FP_NO_VEC
#endif

#define WUBU_FP_LN2        0.693147180559945309417232121458176568
#define WUBU_FP_INV_LN2    1.442695040888963407359924681001892137
#define WUBU_FP_SQRT2      1.414213562373095048801688724209698079
#define WUBU_FP_MAX_SHIFT  709.0
#define WUBU_FP_MIN_SHIFT  (-745.0)
/* Vector exp builds the power of two from a biased exponent, so the input
 * must stay in the normal double range; below ~-708 the exponent would go
 * negative and corrupt the shift. Scalar fp_exp_d handles subnormals. */
#define WUBU_FP_VEC_MIN_SHIFT (-708.0)

static _Atomic int g_fp_forced_isa = -1;
static _Atomic int g_fp_detected_isa = -1;

/* ------------------------------------------------------------------------- */
/* Config + ISA dispatch                                                     */
/* ------------------------------------------------------------------------- */

void wubu_fastpath_cfg_default(WuBuFastPathCfg *cfg, size_t cols)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    uint32_t c = (cols > 0u && cols <= 0xFFFFFFFFu) ? (uint32_t)cols : 1u;
    cfg->isa = WUBU_FASTPATH_AUTO;
    cfg->tile_rows = 8u;
    cfg->tile_cols = (c >= 64u) ? 64u : c;
    cfg->block_size = (c >= 64u) ? 64u : c;
    cfg->act_bits = 8u;
    cfg->act_shell_size = c;
    cfg->eps = 1e-5f;
    cfg->clamp_min = -65504.0f;
    cfg->clamp_max = 65504.0f;
    cfg->scale_step = 0.0f;
}

int wubu_fastpath_cfg_validate(const WuBuFastPathCfg *cfg)
{
    if (!cfg) return -1;
    if (cfg->isa != WUBU_FASTPATH_SCALAR && cfg->isa != WUBU_FASTPATH_AVX2 &&
        cfg->isa != WUBU_FASTPATH_AVX512 && cfg->isa != WUBU_FASTPATH_AUTO) return -1;
    if (cfg->tile_rows == 0u || cfg->tile_cols == 0u || cfg->block_size == 0u) return -1;
    if (cfg->act_bits != 4u && cfg->act_bits != 8u) return -1;
    if (cfg->act_shell_size == 0u) return -1;
    if (!isfinite((double)cfg->eps) || cfg->eps <= 0.0f) return -1;
    if (!isfinite((double)cfg->clamp_min) || !isfinite((double)cfg->clamp_max) ||
        cfg->clamp_min > cfg->clamp_max) return -1;
    if (!isfinite((double)cfg->scale_step) || cfg->scale_step < 0.0f) return -1;
    return 0;
}

WuBuFastPathIsa wubu_fastpath_detect_isa(void)
{
    int cached = atomic_load_explicit(&g_fp_detected_isa, memory_order_acquire);
    if (cached >= 0) return (WuBuFastPathIsa)cached;
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    WuBuFastPathIsa isa = WUBU_FASTPATH_SCALAR;
    if (caps.avx512f) isa = WUBU_FASTPATH_AVX512;
    else if (caps.avx2 && caps.fma) isa = WUBU_FASTPATH_AVX2;
    atomic_store_explicit(&g_fp_detected_isa, (int)isa, memory_order_release);
    return isa;
}

int wubu_fastpath_isa_supported(WuBuFastPathIsa isa)
{
    if (isa == WUBU_FASTPATH_SCALAR) return 1;
    WuBuFastPathIsa best = wubu_fastpath_detect_isa();
    if (isa == WUBU_FASTPATH_AUTO) return 1;
    if (isa == WUBU_FASTPATH_AVX2)
        return (best == WUBU_FASTPATH_AVX2 || best == WUBU_FASTPATH_AVX512) ? 1 : 0;
    if (isa == WUBU_FASTPATH_AVX512)
        return best == WUBU_FASTPATH_AVX512 ? 1 : 0;
    return 0;
}

int wubu_fastpath_set_forced_isa(WuBuFastPathIsa isa)
{
    if (isa == WUBU_FASTPATH_AUTO) {
        atomic_store_explicit(&g_fp_forced_isa, -1, memory_order_release);
        return 0;
    }
    if (!wubu_fastpath_isa_supported(isa)) return -1;
    atomic_store_explicit(&g_fp_forced_isa, (int)isa, memory_order_release);
    return 0;
}

WuBuFastPathIsa wubu_fastpath_forced_isa(void)
{
    int v = atomic_load_explicit(&g_fp_forced_isa, memory_order_acquire);
    if (v < 0) return WUBU_FASTPATH_AUTO;
    return (WuBuFastPathIsa)v;
}

WuBuFastPathIsa wubu_fastpath_active_isa(void)
{
    int v = atomic_load_explicit(&g_fp_forced_isa, memory_order_acquire);
    if (v >= 0) {
        WuBuFastPathIsa forced = (WuBuFastPathIsa)v;
        if (wubu_fastpath_isa_supported(forced)) return forced;
    }
    return wubu_fastpath_detect_isa();
}

const char *wubu_fastpath_isa_name(WuBuFastPathIsa isa)
{
    switch (isa) {
    case WUBU_FASTPATH_SCALAR: return "scalar_c11";
    case WUBU_FASTPATH_AVX2:   return "avx2_fma";
    case WUBU_FASTPATH_AVX512: return "avx512f_fma";
    case WUBU_FASTPATH_AUTO:
    default:                   return "auto";
    }
}

static int fp_resolve_isa(const WuBuFastPathCfg *cfg, WuBuFastPathIsa *out)
{
    if (!cfg || !out) return -1;
    if (wubu_fastpath_cfg_validate(cfg) != 0) return -1;
    WuBuFastPathIsa isa = cfg->isa;
    if (isa == WUBU_FASTPATH_AUTO) isa = wubu_fastpath_active_isa();
    if (!wubu_fastpath_isa_supported(isa)) return -1;
    *out = isa;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Scalar math reference (no libm transcendental calls)                      */
/* ------------------------------------------------------------------------- */

static double fp_pow2_d(int e)
{
    if (e < -1022) return 0.0;
    if (e > 1023) return INFINITY;
    uint64_t bits = ((uint64_t)(e + 1023) << 52);
    double v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

WUBU_FP_NO_VEC static double fp_exp_d(double x)
{
    if (x < WUBU_FP_MIN_SHIFT) return 0.0;
    if (x > WUBU_FP_MAX_SHIFT) return INFINITY;
    double z = x * WUBU_FP_INV_LN2;
    double nf = (double)(int)(z + (z >= 0.0 ? 0.5 : -0.5));
    double r = x - nf * WUBU_FP_LN2;
    double p = 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    return p * fp_pow2_d((int)nf);
}

WUBU_FP_NO_VEC static double fp_log_d(double x)
{
    if (!(x > 0.0)) return (x == 0.0) ? -INFINITY : NAN;
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    int e = (int)((bits >> 52) & 0x7FFu) - 1023;
    uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
    if (e == -1023) {
        /* Normalize subnormals into the mantissa range. */
        e = -1022;
        while ((frac & 0x0010000000000000ULL) == 0u && frac != 0u) {
            frac <<= 1;
            e--;
        }
        frac &= 0x000FFFFFFFFFFFFFULL;
    }
    bits = frac | 0x3FF0000000000000ULL;
    double m;
    memcpy(&m, &bits, sizeof(m));
    if (m > WUBU_FP_SQRT2) { m *= 0.5; e += 1; }
    double y = (m - 1.0) / (m + 1.0);
    double y2 = y * y;
    double p = 1.0 / 11.0;
    p = p * y2 + 1.0 / 9.0;
    p = p * y2 + 1.0 / 7.0;
    p = p * y2 + 1.0 / 5.0;
    p = p * y2 + 1.0 / 3.0;
    p = p * y2 + 1.0;
    return 2.0 * y * p + (double)e * WUBU_FP_LN2;
}

static double fp_round_scale(double v, double step)
{
    if (!(step > 0.0)) return v;
    double q = v / step;
    q = (double)(int)(q + (q >= 0.0 ? 0.5 : -0.5));
    return q * step;
}

static float fp_clamp_f(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ------------------------------------------------------------------------- */
/* Scalar reference kernels                                                  */
/* ------------------------------------------------------------------------- */

WUBU_FP_NO_VEC static void fp_add_rmsnorm_scalar(const float *residual,
                                                 const float *x,
                                                 const float *weight,
                                                 float scale,
                                                 float *out, float *rrms_out,
                                                 size_t rows, size_t cols,
                                                 uint32_t tile_cols,
                                                 float eps,
                                                 float clamp_min,
                                                 float clamp_max,
                                                 float scale_step)
{
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        const float *rr = residual ? (residual + r * cols) : NULL;
        float *orow = out + r * cols;
        double sumsq = 0.0;
        for (size_t c0 = 0u; c0 < cols; c0 += (size_t)tile_cols) {
            size_t c1 = c0 + (size_t)tile_cols;
            if (c1 > cols) c1 = cols;
            for (size_t c = c0; c < c1; c++) {
                double v = (double)xr[c] + (rr ? (double)rr[c] : 0.0);
                float z = fp_clamp_f((float)v, clamp_min, clamp_max);
                sumsq += (double)z * (double)z;
            }
        }
        double mean = sumsq / (double)cols + (double)eps;
        float inv_rms = (float)(1.0 / sqrt(mean));
        if (!isfinite(inv_rms) || inv_rms == 0.0f) inv_rms = 0.0f;
        if (rrms_out) rrms_out[r] = inv_rms;
        double factor = fp_round_scale((double)inv_rms * (double)scale,
                                       (double)scale_step);
        for (size_t c0 = 0u; c0 < cols; c0 += (size_t)tile_cols) {
            size_t c1 = c0 + (size_t)tile_cols;
            if (c1 > cols) c1 = cols;
            for (size_t c = c0; c < c1; c++) {
                double v = (double)xr[c] + (rr ? (double)rr[c] : 0.0);
                float z = fp_clamp_f((float)v, clamp_min, clamp_max);
                orow[c] = (float)((double)z * factor * (double)weight[c]);
            }
        }
    }
}

WUBU_FP_NO_VEC static void fp_rmsnorm_bwd_scalar(const float *x,
                                                 const float *weight,
                                                 const float *rrms,
                                                 const float *dy,
                                                 float *dx, double *dw,
                                                 size_t rows, size_t cols)
{
    const double inv_D = 1.0 / (double)cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        const float *dyr = dy + r * cols;
        float *dxr = dx + r * cols;
        double rr = (double)rrms[r];
        double dot = 0.0;
        for (size_t c = 0u; c < cols; c++) {
            double g = (double)dyr[c];
            dw[c] += g * (double)xr[c] * rr;
            dot += g * (double)weight[c] * (double)xr[c];
        }
        double sc = (rr * rr * dot) * inv_D;
        for (size_t c = 0u; c < cols; c++) {
            dxr[c] += (float)(rr * ((double)dyr[c] * (double)weight[c] -
                                    (double)xr[c] * sc));
        }
    }
}

static inline double fp_hyp_g(double c, double qmax, double m2)
{
    double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
    double rq = c * m2 / q;
    if (rq > 40.0) rq = 40.0;
    if (rq < 0.0) rq = 0.0;
    double th = tanh(rq);
    return 1.0 / (1.0 - q * th);
}

WUBU_FP_NO_VEC static void fp_hyp_rmsnorm_fwd_scalar(const float *x,
                                                     const float *weight,
                                                     float *out,
                                                     float *rrms_out,
                                                     size_t rows, size_t cols,
                                                     double c, double qmax)
{
    const double eps = 1e-5;
    const double inv_D = 1.0 / (double)cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        float *orow = out + r * cols;
        double u2 = 0.0;
        for (size_t j = 0u; j < cols; j++) {
            double v = (double)xr[j];
            u2 += v * v;
        }
        double m2 = u2 * inv_D;
        double g = fp_hyp_g(c, qmax, m2);
        double inv = 1.0 / sqrt(g * g * m2 + eps);
        for (size_t j = 0u; j < cols; j++)
            orow[j] = (float)((double)weight[j] * g * (double)xr[j] * inv);
        if (rrms_out) rrms_out[r] = (float)(g * inv);
    }
}

WUBU_FP_NO_VEC static void fp_hyp_rmsnorm_bwd_scalar(const float *x,
                                                     const float *weight,
                                                     const float *rrms,
                                                     const float *dy,
                                                     float *dx, double *dw,
                                                     size_t rows, size_t cols,
                                                     double c, double qmax,
                                                     double *dc_acc)
{
    (void)rrms;
    const double eps = 1e-5;
    const double inv_D = 1.0 / (double)cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        const float *dyr = dy + r * cols;
        float *dxr = dx + r * cols;
        double u2 = 0.0;
        for (size_t j = 0u; j < cols; j++) {
            double v = (double)xr[j];
            u2 += v * v;
        }
        double m2 = u2 * inv_D;
        double g = fp_hyp_g(c, qmax, m2);
        double inv = 1.0 / sqrt(g * g * m2 + eps);
        double sum_e = 0.0;
        for (size_t j = 0u; j < cols; j++)
            sum_e += (double)dyr[j] * (double)weight[j] * (double)xr[j];
        double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
        double rq = c * m2 / q;
        if (rq > 40.0) rq = 40.0;
        if (rq < 0.0) rq = 0.0;
        double th = tanh(rq);
        double dth = 1.0 - th * th;
        double dg_per_x = g * g * dth * 2.0 * c * inv_D;
        double inv3 = inv * inv * inv;
        double g2inv3 = g * g * inv3;
        double g3inv3_invD = g * g2inv3 * inv_D;
        for (size_t j = 0u; j < cols; j++) {
            double xv = (double)xr[j];
            double dgj = dg_per_x * xv;
            double term = inv * dgj - g2inv3 * m2 * dgj - g3inv3_invD * xv;
            dxr[j] += (float)(inv * g * (double)weight[j] * (double)dyr[j] +
                              sum_e * term);
            dw[j] += (double)dyr[j] * g * xv * inv;
        }
        if (dc_acc) {
            double g2 = g * g;
            double dg_dc = g2 * m2 * dth;
            double dinv_dc = -g * inv3 * m2 * dg_dc;
            *dc_acc += sum_e * (inv * dg_dc + g * dinv_dc);
        }
    }
}

WUBU_FP_NO_VEC static double fp_l2norm_scalar(const float *x, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double a = fabs((double)x[i]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.0) || !isfinite(mx)) return mx;
    double ss = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)x[i] / mx;
        ss += v * v;
    }
    return mx * sqrt(ss);
}

WUBU_FP_NO_VEC static void fp_scale_scalar(float *out, const float *x,
                                           double scale, size_t n)
{
    for (size_t i = 0u; i < n; i++)
        out[i] = (float)(scale * (double)x[i]);
}

WUBU_FP_NO_VEC static void fp_axpby_scalar(float *dst, const float *a,
                                           const float *b, double alpha,
                                           double beta, size_t n)
{
    for (size_t i = 0u; i < n; i++)
        dst[i] = (float)(alpha * (double)a[i] + beta * (double)b[i]);
}

WUBU_FP_NO_VEC static int fp_all_finite_scalar(const float *x, size_t n)
{
    for (size_t i = 0u; i < n; i++)
        if (!isfinite((double)x[i])) return 0;
    return 1;
}

WUBU_FP_NO_VEC static double fp_dot_f64_scalar(const double *a, const double *b,
                                               size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += a[i] * b[i];
    return s;
}

WUBU_FP_NO_VEC static double fp_dot_f32_f64_scalar(const float *a,
                                                   const double *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += (double)a[i] * b[i];
    return s;
}

WUBU_FP_NO_VEC static double fp_norm2_f64_scalar(const double *a, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += a[i] * a[i];
    return s;
}

WUBU_FP_NO_VEC static void fp_scale_f64_scalar(double *out, const double *x,
                                               double s, size_t n)
{
    for (size_t i = 0u; i < n; i++) out[i] = s * x[i];
}

WUBU_FP_NO_VEC static void fp_axpby_f64_scalar(double *dst, const double *a,
                                               const double *b, double alpha,
                                               double beta, size_t n)
{
    for (size_t i = 0u; i < n; i++) dst[i] = alpha * a[i] + beta * b[i];
}

WUBU_FP_NO_VEC static void fp_silu_mul_f64_scalar(double *out, const double *a,
                                                  const double *b, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        double e = fp_exp_d(-a[i]);
        out[i] = (a[i] / (1.0 + e)) * b[i];
    }
}

WUBU_FP_NO_VEC static void fp_softmax_f64_scalar(const double *x, double *out,
                                                 size_t n, double *out_lse)
{
    double m = -INFINITY;
    for (size_t i = 0u; i < n; i++) if (x[i] > m) m = x[i];
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double e = fp_exp_d(x[i] - m);
        out[i] = e;
        s += e;
    }
    double inv = (s > 0.0) ? 1.0 / s : 0.0;
    for (size_t i = 0u; i < n; i++) out[i] *= inv;
    if (out_lse) *out_lse = (s > 0.0) ? (m + fp_log_d(s)) : 0.0;
}

WUBU_FP_NO_VEC static void fp_softmax_scalar(const float *x, float *out,
                                             size_t n, uint32_t block,
                                             double *out_lse)
{
    double m = -INFINITY;
    double s = 0.0;
    for (size_t b = 0u; b < n; b += (size_t)block) {
        size_t end = b + (size_t)block;
        if (end > n) end = n;
        float bmax = -FLT_MAX;
        for (size_t i = b; i < end; i++) if (x[i] > bmax) bmax = x[i];
        double bm = (double)bmax;
        if (s == 0.0) {
            m = bm;
        } else if (bm > m) {
            s *= fp_exp_d(m - bm);
            m = bm;
        }
        for (size_t i = b; i < end; i++) s += fp_exp_d((double)x[i] - m);
    }
    double inv = (s > 0.0) ? (1.0 / s) : 0.0;
    for (size_t i = 0u; i < n; i++) {
        out[i] = (float)(fp_exp_d((double)x[i] - m) * inv);
    }
    if (out_lse) *out_lse = (s > 0.0) ? (m + fp_log_d(s)) : 0.0;
}

/* ------------------------------------------------------------------------- */
/* Geodesic distance logits (double precision hyperbolic readout)            */
/* ------------------------------------------------------------------------- */

WUBU_FP_NO_VEC static double fp_tanh_d(double x)
{
    if (x > 20.0) return 1.0;
    if (x < -20.0) return -1.0;
    double e2 = fp_exp_d(2.0 * x);
    return (e2 - 1.0) / (e2 + 1.0);
}

WUBU_FP_NO_VEC static double fp_acosh1p_d(double x)
{
    if (!(x > 0.0)) return 0.0;
    if (x < 1e-3) {
        double t = sqrt(2.0 * x);
        double c1 = x / 12.0;
        double c2 = x * x * (3.0 / 160.0);
        double c3 = x * x * x * (5.0 / 896.0);
        double c4 = x * x * x * x * (35.0 / 18432.0);
        return t * (1.0 - c1 + c2 - c3 + c4);
    }
    return fp_log_d(1.0 + x + sqrt(x * (x + 2.0)));
}

/* Lift every row onto the ball: p = exp_map_0(sqrt(c) * in_scale * src). */
WUBU_FP_NO_VEC static void fp_geo_lift_scalar(double sqrtc, const float *src,
                                              size_t n, size_t d, double in_scale,
                                              double *pt, double *pn2)
{
    for (size_t i = 0u; i < n; i++) {
        const float *si = src + i * d;
        double *pi = pt + i * d;
        double n2 = 0.0;
        for (size_t j = 0u; j < d; j++) {
            double v = in_scale * (double)si[j];
            pi[j] = v;
            n2 += v * v;
        }
        if (n2 >= 1e-24) {
            double sn = sqrtc * sqrt(n2);
            double factor = fp_tanh_d(sn) / sn;
            for (size_t j = 0u; j < d; j++) pi[j] *= factor;
        }
        double q = 0.0;
        for (size_t j = 0u; j < d; j++) q += pi[j] * pi[j];
        pn2[i] = q;
    }
}

WUBU_FP_NO_VEC static void fp_geo_logits_scalar(const float *xf, const float *emb,
                                                size_t T, size_t V, size_t D,
                                                double c, double tau, double max_d2,
                                                double *p, double *np,
                                                double *e, double *ne,
                                                float *logits)
{
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    fp_geo_lift_scalar(sqrtc, xf, T, D, inv_sqrtd, p, np);
    fp_geo_lift_scalar(sqrtc, emb, V, D, 1.0, e, ne);
    for (size_t t = 0u; t < T; t++) {
        const double *pt = p + t * D;
        double A = 1.0 - c * np[t];
        if (A < 1e-12) A = 1e-12;
        float *row = logits + t * V;
        for (size_t v = 0u; v < V; v++) {
            const double *ev = e + v * D;
            double diff2 = 0.0;
            for (size_t j = 0u; j < D; j++) {
                double dj = pt[j] - ev[j];
                diff2 += dj * dj;
            }
            double B = 1.0 - c * ne[v];
            if (B < 1e-12) B = 1e-12;
            double delta = 2.0 * c * diff2 / (A * B);
            if (!(delta > 0.0) || !isfinite(delta)) delta = 0.0;
            double dist = fp_acosh1p_d(delta) * inv_sqrtc;
            double d2 = dist * dist;
            if (!isfinite(d2) || d2 > max_d2) d2 = max_d2;
            row[v] = (float)(-d2 / tau);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* AVX2 kernels                                                              */
/* ------------------------------------------------------------------------- */

#if WUBU_FASTPATH_X86

WUBU_FP_TARGET_AVX2 static __m256d fp_exp256_pd(__m256d x)
{
    x = _mm256_max_pd(x, _mm256_set1_pd(WUBU_FP_VEC_MIN_SHIFT));
    x = _mm256_min_pd(x, _mm256_set1_pd(WUBU_FP_MAX_SHIFT));
    __m256d z = _mm256_mul_pd(x, _mm256_set1_pd(WUBU_FP_INV_LN2));
    __m256d n = _mm256_round_pd(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(n, _mm256_set1_pd(WUBU_FP_LN2), x);
    __m256d p = _mm256_set1_pd(1.0 / 39916800.0);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    __m128i ni = _mm256_cvtpd_epi32(n);
    __m256i ne = _mm256_add_epi64(_mm256_cvtepi32_epi64(ni), _mm256_set1_epi64x(1023));
    /* Match scalar fp_pow2_d: exponents below -1022 collapse to zero instead
     * of wrapping the IEEE exponent field into a bogus value. */
    __m256i epos = _mm256_cmpgt_epi64(ne, _mm256_setzero_si256());
    ne = _mm256_and_si256(ne, epos);
    __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(ne, 52));
    return _mm256_mul_pd(p, scale);
}

WUBU_FP_TARGET_AVX2 static double fp_hsum256d(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s, s));
}

WUBU_FP_TARGET_AVX2 static void fp_add_rmsnorm_avx2(const float *residual,
                                                    const float *x,
                                                    const float *weight,
                                                    float scale,
                                                    float *out, float *rrms_out,
                                                    size_t rows, size_t cols,
                                                    uint32_t tile_rows,
                                                    uint32_t tile_cols,
                                                    float eps,
                                                    float clamp_min,
                                                    float clamp_max,
                                                    float scale_step)
{
    __m256 vlo = _mm256_set1_ps(clamp_min);
    __m256 vhi = _mm256_set1_ps(clamp_max);
    for (size_t r0 = 0u; r0 < rows; r0 += (size_t)tile_rows) {
        size_t r1 = r0 + (size_t)tile_rows;
        if (r1 > rows) r1 = rows;
        for (size_t r = r0; r < r1; r++) {
            const float *xr = x + r * cols;
            const float *rr = residual ? (residual + r * cols) : NULL;
            float *orow = out + r * cols;
            __m256d acc = _mm256_setzero_pd();
            double tail = 0.0;
            for (size_t c0 = 0u; c0 < cols; c0 += (size_t)tile_cols) {
                size_t c1 = c0 + (size_t)tile_cols;
                if (c1 > cols) c1 = cols;
                size_t c = c0;
                for (; c + 8u <= c1; c += 8u) {
                    __m256 z = _mm256_loadu_ps(xr + c);
                    if (rr) z = _mm256_add_ps(z, _mm256_loadu_ps(rr + c));
                    z = _mm256_max_ps(vlo, _mm256_min_ps(vhi, z));
                    __m256d zd = _mm256_cvtps_pd(_mm256_castps256_ps128(z));
                    __m256d zh = _mm256_cvtps_pd(_mm256_extractf128_ps(z, 1));
                    acc = _mm256_fmadd_pd(zd, zd, acc);
                    acc = _mm256_fmadd_pd(zh, zh, acc);
                }
                for (; c < c1; c++) {
                    float z = xr[c];
                    if (rr) z += rr[c];
                    z = fp_clamp_f(z, clamp_min, clamp_max);
                    tail += (double)z * (double)z;
                }
            }
            double sumsq = fp_hsum256d(acc) + tail;
            double mean = sumsq / (double)cols + (double)eps;
            float inv_rms = (float)(1.0 / sqrt(mean));
            if (!isfinite(inv_rms)) inv_rms = 0.0f;
            if (rrms_out) rrms_out[r] = inv_rms;
            float factor = (float)fp_round_scale((double)inv_rms * (double)scale,
                                                 (double)scale_step);
            __m256 vfac = _mm256_set1_ps(factor);
            for (size_t c0 = 0u; c0 < cols; c0 += (size_t)tile_cols) {
                size_t c1 = c0 + (size_t)tile_cols;
                if (c1 > cols) c1 = cols;
                size_t c = c0;
                for (; c + 8u <= c1; c += 8u) {
                    __m256 z = _mm256_loadu_ps(xr + c);
                    if (rr) z = _mm256_add_ps(z, _mm256_loadu_ps(rr + c));
                    z = _mm256_max_ps(vlo, _mm256_min_ps(vhi, z));
                    __m256 y = _mm256_mul_ps(_mm256_mul_ps(z, vfac),
                                             _mm256_loadu_ps(weight + c));
                    _mm256_storeu_ps(orow + c, y);
                }
                for (; c < c1; c++) {
                    float z = xr[c];
                    if (rr) z += rr[c];
                    z = fp_clamp_f(z, clamp_min, clamp_max);
                    orow[c] = z * factor * weight[c];
                }
            }
        }
    }
}

WUBU_FP_TARGET_AVX2 static void fp_rmsnorm_bwd_avx2(const float *x,
                                                    const float *weight,
                                                    const float *rrms,
                                                    const float *dy,
                                                    float *dx, double *dw,
                                                    size_t rows, size_t cols)
{
    const double inv_D = 1.0 / (double)cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        const float *dyr = dy + r * cols;
        float *dxr = dx + r * cols;
        double rr = (double)rrms[r];
        __m256d vrr = _mm256_set1_pd(rr);
        __m256d vdot = _mm256_setzero_pd();
        size_t c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            __m256d g = _mm256_cvtps_pd(_mm_loadu_ps(dyr + c));
            __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(xr + c));
            __m256d wv = _mm256_cvtps_pd(_mm_loadu_ps(weight + c));
            __m256d gx = _mm256_mul_pd(g, xv);
            _mm256_storeu_pd(dw + c, _mm256_fmadd_pd(gx, vrr, _mm256_loadu_pd(dw + c)));
            vdot = _mm256_fmadd_pd(gx, wv, vdot);
        }
        double dot = fp_hsum256d(vdot);
        for (; c < cols; c++) {
            double g = (double)dyr[c];
            dw[c] += g * (double)xr[c] * rr;
            dot += g * (double)weight[c] * (double)xr[c];
        }
        double sc = (rr * rr * dot) * inv_D;
        __m256d vsc = _mm256_set1_pd(sc);
        c = 0u;
        for (; c + 4u <= cols; c += 4u) {
            __m256d g = _mm256_cvtps_pd(_mm_loadu_ps(dyr + c));
            __m256d wv = _mm256_cvtps_pd(_mm_loadu_ps(weight + c));
            __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(xr + c));
            __m256d e = _mm256_mul_pd(vrr,
                _mm256_fnmadd_pd(xv, vsc, _mm256_mul_pd(g, wv)));
            __m128 ef = _mm256_cvtpd_ps(e);
            __m128 vdx = _mm_loadu_ps(dxr + c);
            _mm_storeu_ps(dxr + c, _mm_add_ps(vdx, ef));
        }
        for (; c < cols; c++) {
            dxr[c] += (float)(rr * ((double)dyr[c] * (double)weight[c] -
                                    (double)xr[c] * sc));
        }
    }
}

WUBU_FP_TARGET_AVX2 static void fp_hyp_rmsnorm_fwd_avx2(const float *x,
                                                        const float *weight,
                                                        float *out,
                                                        float *rrms_out,
                                                        size_t rows,
                                                        size_t cols,
                                                        double c, double qmax)
{
    const double eps = 1e-5;
    const double inv_D = 1.0 / (double)cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        float *orow = out + r * cols;
        __m256d acc = _mm256_setzero_pd();
        size_t j = 0u;
        for (; j + 8u <= cols; j += 8u) {
            __m256 z = _mm256_loadu_ps(xr + j);
            __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(z));
            __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(z, 1));
            acc = _mm256_fmadd_pd(lo, lo, acc);
            acc = _mm256_fmadd_pd(hi, hi, acc);
        }
        double u2 = fp_hsum256d(acc);
        for (; j < cols; j++) {
            double v = (double)xr[j];
            u2 += v * v;
        }
        double m2 = u2 * inv_D;
        double g = fp_hyp_g(c, qmax, m2);
        double inv = 1.0 / sqrt(g * g * m2 + eps);
        if (rrms_out) rrms_out[r] = (float)(g * inv);
        __m256 vfac = _mm256_set1_ps((float)(g * inv));
        j = 0u;
        for (; j + 8u <= cols; j += 8u) {
            __m256 xv = _mm256_loadu_ps(xr + j);
            __m256 wv = _mm256_loadu_ps(weight + j);
            _mm256_storeu_ps(orow + j, _mm256_mul_ps(_mm256_mul_ps(wv, xv), vfac));
        }
        for (; j < cols; j++)
            orow[j] = (float)((double)weight[j] * g * (double)xr[j] * inv);
    }
}

WUBU_FP_TARGET_AVX2 static void fp_hyp_rmsnorm_bwd_avx2(const float *x,
                                                        const float *weight,
                                                        const float *rrms,
                                                        const float *dy,
                                                        float *dx, double *dw,
                                                        size_t rows,
                                                        size_t cols,
                                                        double c, double qmax,
                                                        double *dc_acc)
{
    (void)rrms;
    const double eps = 1e-5;
    const double inv_D = 1.0 / (double)cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        const float *dyr = dy + r * cols;
        float *dxr = dx + r * cols;
        __m256d acc = _mm256_setzero_pd();
        size_t j = 0u;
        for (; j + 8u <= cols; j += 8u) {
            __m256 z = _mm256_loadu_ps(xr + j);
            __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(z));
            __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(z, 1));
            acc = _mm256_fmadd_pd(lo, lo, acc);
            acc = _mm256_fmadd_pd(hi, hi, acc);
        }
        double u2 = fp_hsum256d(acc);
        for (; j < cols; j++) {
            double v = (double)xr[j];
            u2 += v * v;
        }
        double m2 = u2 * inv_D;
        double g = fp_hyp_g(c, qmax, m2);
        double inv = 1.0 / sqrt(g * g * m2 + eps);
        __m256d vsum = _mm256_setzero_pd();
        j = 0u;
        for (; j + 4u <= cols; j += 4u) {
            __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(xr + j));
            __m256d dv = _mm256_cvtps_pd(_mm_loadu_ps(dyr + j));
            __m256d wv = _mm256_cvtps_pd(_mm_loadu_ps(weight + j));
            vsum = _mm256_fmadd_pd(_mm256_mul_pd(dv, wv), xv, vsum);
        }
        double sum_e = fp_hsum256d(vsum);
        for (; j < cols; j++)
            sum_e += (double)dyr[j] * (double)weight[j] * (double)xr[j];
        double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
        double rq = c * m2 / q;
        if (rq > 40.0) rq = 40.0;
        if (rq < 0.0) rq = 0.0;
        double th = tanh(rq);
        double dth = 1.0 - th * th;
        double dg_per_x = g * g * dth * 2.0 * c * inv_D;
        double inv3 = inv * inv * inv;
        double g2inv3 = g * g * inv3;
        double g3inv3_invD = g * g2inv3 * inv_D;
        __m256d vgi = _mm256_set1_pd(inv * g);
        __m256d vse = _mm256_set1_pd(sum_e);
        __m256d vdg = _mm256_set1_pd(dg_per_x);
        __m256d vinv = _mm256_set1_pd(inv);
        __m256d vg2m2 = _mm256_set1_pd(g2inv3 * m2);
        __m256d vg3 = _mm256_set1_pd(g3inv3_invD);
        j = 0u;
        for (; j + 4u <= cols; j += 4u) {
            __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(xr + j));
            __m256d dv = _mm256_cvtps_pd(_mm_loadu_ps(dyr + j));
            __m256d wv = _mm256_cvtps_pd(_mm_loadu_ps(weight + j));
            __m256d vdw = _mm256_loadu_pd(dw + j);
            vdw = _mm256_fmadd_pd(_mm256_mul_pd(dv, xv), vgi, vdw);
            _mm256_storeu_pd(dw + j, vdw);
            __m256d dgj = _mm256_mul_pd(vdg, xv);
            __m256d term = _mm256_fnmadd_pd(vg2m2, dgj,
                                            _mm256_mul_pd(vinv, dgj));
            term = _mm256_fnmadd_pd(vg3, xv, term);
            __m256d delta = _mm256_fmadd_pd(vse, term,
                                            _mm256_mul_pd(_mm256_mul_pd(vgi, wv), dv));
            __m256d base = _mm256_cvtps_pd(_mm_loadu_ps(dxr + j));
            _mm_storeu_ps(dxr + j, _mm256_cvtpd_ps(_mm256_add_pd(base, delta)));
        }
        for (; j < cols; j++) {
            double xv = (double)xr[j];
            double dgj = dg_per_x * xv;
            double term = inv * dgj - g2inv3 * m2 * dgj - g3inv3_invD * xv;
            dxr[j] += (float)(inv * g * (double)weight[j] * (double)dyr[j] +
                              sum_e * term);
            dw[j] += (double)dyr[j] * g * xv * inv;
        }
        if (dc_acc) {
            double g2 = g * g;
            double dg_dc = g2 * m2 * dth;
            double dinv_dc = -g * inv3 * m2 * dg_dc;
            *dc_acc += sum_e * (inv * dg_dc + g * dinv_dc);
        }
    }
}

WUBU_FP_TARGET_AVX2 static double fp_l2norm_avx2(const float *x, size_t n)
{
    __m256d accmax = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        __m256d a = _mm256_andnot_pd(_mm256_set1_pd(-0.0), v);
        accmax = _mm256_max_pd(accmax, a);
    }
    __m128d hi = _mm256_extractf128_pd(accmax, 1);
    __m128d lo = _mm256_castpd256_pd128(accmax);
    __m128d m = _mm_max_pd(lo, hi);
    double mx = _mm_cvtsd_f64(m) > _mm_cvtsd_f64(_mm_unpackhi_pd(m, m))
                    ? _mm_cvtsd_f64(m) : _mm_cvtsd_f64(_mm_unpackhi_pd(m, m));
    for (; i < n; i++) {
        double a = fabs((double)x[i]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.0) || !isfinite(mx)) return mx;
    __m256d vmx = _mm256_set1_pd(mx);
    __m256d ss = _mm256_setzero_pd();
    i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_div_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i)), vmx);
        ss = _mm256_fmadd_pd(v, v, ss);
    }
    double s = fp_hsum256d(ss);
    for (; i < n; i++) {
        double v = (double)x[i] / mx;
        s += v * v;
    }
    return mx * sqrt(s);
}

WUBU_FP_TARGET_AVX2 static void fp_scale_avx2(float *out, const float *x,
                                              double scale, size_t n)
{
    __m256d vscale = _mm256_set1_pd(scale);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        _mm_storeu_ps(out + i, _mm256_cvtpd_ps(_mm256_mul_pd(v, vscale)));
    }
    for (; i < n; i++) out[i] = (float)(scale * (double)x[i]);
}

WUBU_FP_TARGET_AVX2 static void fp_axpby_avx2(float *dst, const float *a,
                                              const float *b, double alpha,
                                              double beta, size_t n)
{
    __m256d va = _mm256_set1_pd(alpha);
    __m256d vb = _mm256_set1_pd(beta);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d av = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d bv = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        __m256d r = _mm256_fmadd_pd(va, av, _mm256_mul_pd(vb, bv));
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(r));
    }
    for (; i < n; i++)
        dst[i] = (float)(alpha * (double)a[i] + beta * (double)b[i]);
}

WUBU_FP_TARGET_AVX2 static int fp_all_finite_avx2(const float *x, size_t n)
{
    const __m256 vmax = _mm256_set1_ps(FLT_MAX);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 ord = _mm256_cmp_ps(v, v, _CMP_ORD_Q);
        __m256 fin = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), v),
                                   vmax, _CMP_LE_OQ);
        if (_mm256_movemask_ps(ord) != 0xFF ||
            _mm256_movemask_ps(fin) != 0xFF) return 0;
    }
    for (; i < n; i++)
        if (!isfinite((double)x[i])) return 0;
    return 1;
}

WUBU_FP_TARGET_AVX2 static double fp_dot_f64_avx2(const double *a,
                                                  const double *b, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u)
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc);
    double s = fp_hsum256d(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

WUBU_FP_TARGET_AVX2 static double fp_dot_f32_f64_avx2(const float *a,
                                                      const double *b,
                                                      size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d av = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        acc = _mm256_fmadd_pd(av, _mm256_loadu_pd(b + i), acc);
    }
    double s = fp_hsum256d(acc);
    for (; i < n; i++) s += (double)a[i] * b[i];
    return s;
}

WUBU_FP_TARGET_AVX2 static double fp_norm2_f64_avx2(const double *a, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_loadu_pd(a + i);
        acc = _mm256_fmadd_pd(v, v, acc);
    }
    double s = fp_hsum256d(acc);
    for (; i < n; i++) s += a[i] * a[i];
    return s;
}

WUBU_FP_TARGET_AVX2 static void fp_scale_f64_avx2(double *out, const double *x,
                                                  double s, size_t n)
{
    __m256d vs = _mm256_set1_pd(s);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u)
        _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), vs));
    for (; i < n; i++) out[i] = s * x[i];
}

WUBU_FP_TARGET_AVX2 static void fp_axpby_f64_avx2(double *dst, const double *a,
                                                  const double *b, double alpha,
                                                  double beta, size_t n)
{
    __m256d va = _mm256_set1_pd(alpha);
    __m256d vb = _mm256_set1_pd(beta);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d r = _mm256_fmadd_pd(va, _mm256_loadu_pd(a + i),
                                    _mm256_mul_pd(vb, _mm256_loadu_pd(b + i)));
        _mm256_storeu_pd(dst + i, r);
    }
    for (; i < n; i++) dst[i] = alpha * a[i] + beta * b[i];
}

WUBU_FP_TARGET_AVX2 static void fp_silu_mul_f64_avx2(double *out,
                                                     const double *a,
                                                     const double *b,
                                                     size_t n)
{
    const __m256d one = _mm256_set1_pd(1.0);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d av = _mm256_loadu_pd(a + i);
        __m256d bv = _mm256_loadu_pd(b + i);
        __m256d e = fp_exp256_pd(_mm256_sub_pd(_mm256_setzero_pd(), av));
        __m256d s = _mm256_div_pd(av, _mm256_add_pd(one, e));
        _mm256_storeu_pd(out + i, _mm256_mul_pd(s, bv));
    }
    for (; i < n; i++) {
        double e = fp_exp_d(-a[i]);
        out[i] = (a[i] / (1.0 + e)) * b[i];
    }
}

WUBU_FP_TARGET_AVX2 static void fp_softmax_f64_avx2(const double *x,
                                                    double *out, size_t n,
                                                    double *out_lse)
{
    double m = -INFINITY;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_loadu_pd(x + i);
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        __m128d mm = _mm_max_pd(lo, hi);
        double t = _mm_cvtsd_f64(_mm_max_sd(mm, _mm_unpackhi_pd(mm, mm)));
        if (t > m) m = t;
    }
    if (i < n) {
        size_t rem = n - i;
        __m256i mask = _mm256_set_epi64x(
            rem > 3u ? -1LL : 0LL, rem > 2u ? -1LL : 0LL,
            rem > 1u ? -1LL : 0LL, -1LL);
        __m256d v = _mm256_blendv_pd(_mm256_set1_pd(-INFINITY),
                                     _mm256_maskload_pd(x + i, mask),
                                     _mm256_castsi256_pd(mask));
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        __m128d mm = _mm_max_pd(lo, hi);
        double t = _mm_cvtsd_f64(_mm_max_sd(mm, _mm_unpackhi_pd(mm, mm)));
        if (t > m) m = t;
    }
    __m256d vm = _mm256_set1_pd(m);
    __m256d acc = _mm256_setzero_pd();
    i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d e = fp_exp256_pd(_mm256_sub_pd(_mm256_loadu_pd(x + i), vm));
        _mm256_storeu_pd(out + i, e);
        acc = _mm256_add_pd(acc, e);
    }
    double s = fp_hsum256d(acc);
    if (i < n) {
        size_t rem = n - i;
        __m256i mask = _mm256_set_epi64x(
            rem > 3u ? -1LL : 0LL, rem > 2u ? -1LL : 0LL,
            rem > 1u ? -1LL : 0LL, -1LL);
        __m256d e = fp_exp256_pd(
            _mm256_sub_pd(_mm256_maskload_pd(x + i, mask), vm));
        _mm256_maskstore_pd(out + i, mask, e);
        s += fp_hsum256d(_mm256_and_pd(e, _mm256_castsi256_pd(mask)));
    }
    double inv = (s > 0.0) ? 1.0 / s : 0.0;
    __m256d vinv = _mm256_set1_pd(inv);
    i = 0u;
    for (; i + 4u <= n; i += 4u)
        _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_loadu_pd(out + i), vinv));
    if (i < n) {
        size_t rem = n - i;
        __m256i mask = _mm256_set_epi64x(
            rem > 3u ? -1LL : 0LL, rem > 2u ? -1LL : 0LL,
            rem > 1u ? -1LL : 0LL, -1LL);
        _mm256_maskstore_pd(out + i, mask,
            _mm256_mul_pd(_mm256_maskload_pd(out + i, mask), vinv));
    }
    if (out_lse) *out_lse = (s > 0.0) ? (m + fp_log_d(s)) : 0.0;
}

WUBU_FP_TARGET_AVX2 static void fp_softmax_avx2(const float *x, float *out,
                                                size_t n, uint32_t block,
                                                double *out_lse)
{
    double m = -INFINITY;
    double s = 0.0;
    for (size_t b = 0u; b < n; b += (size_t)block) {
        size_t end = b + (size_t)block;
        if (end > n) end = n;
        float bmax = -FLT_MAX;
        size_t i = b;
        for (; i + 8u <= end; i += 8u) {
            float tmp[8];
            _mm256_storeu_ps(tmp, _mm256_loadu_ps(x + i));
            for (int k = 0; k < 8; k++) if (tmp[k] > bmax) bmax = tmp[k];
        }
        for (; i < end; i++) if (x[i] > bmax) bmax = x[i];
        double bm = (double)bmax;
        if (s == 0.0) {
            m = bm;
        } else if (bm > m) {
            s *= fp_exp_d(m - bm);
            m = bm;
        }
        __m256d acc = _mm256_setzero_pd();
        i = b;
        for (; i + 4u <= end; i += 4u) {
            __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
            __m256d e = fp_exp256_pd(_mm256_sub_pd(xv, _mm256_set1_pd(m)));
            acc = _mm256_add_pd(acc, e);
        }
        s += fp_hsum256d(acc);
        for (; i < end; i++) s += fp_exp_d((double)x[i] - m);
    }
    double inv = (s > 0.0) ? (1.0 / s) : 0.0;
    __m256d vinv = _mm256_set1_pd(inv);
    __m256d vm = _mm256_set1_pd(m);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        __m256d e = _mm256_mul_pd(fp_exp256_pd(_mm256_sub_pd(xv, vm)), vinv);
        _mm_storeu_ps(out + i, _mm256_cvtpd_ps(e));
    }
    for (; i < n; i++) out[i] = (float)(fp_exp_d((double)x[i] - m) * inv);
    if (out_lse) *out_lse = (s > 0.0) ? (m + fp_log_d(s)) : 0.0;
}

/* ------------------------------------------------------------------------- */
/* AVX-512 kernels                                                           */
/* ------------------------------------------------------------------------- */

WUBU_FP_TARGET_AVX512 static __m512d fp_exp512_pd(__m512d x)
{
    x = _mm512_max_pd(x, _mm512_set1_pd(WUBU_FP_VEC_MIN_SHIFT));
    x = _mm512_min_pd(x, _mm512_set1_pd(WUBU_FP_MAX_SHIFT));
    __m512d z = _mm512_mul_pd(x, _mm512_set1_pd(WUBU_FP_INV_LN2));
    __m512d n = _mm512_roundscale_pd(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(n, _mm512_set1_pd(WUBU_FP_LN2), x);
    __m512d p = _mm512_set1_pd(1.0 / 39916800.0);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 3628800.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 362880.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    __m256i ni = _mm512_cvtpd_epi32(n);
    __m512i e = _mm512_add_epi64(_mm512_cvtepi32_epi64(ni), _mm512_set1_epi64(1023));
    /* Match scalar fp_pow2_d: exponents below -1022 collapse to zero instead
     * of wrapping the IEEE exponent field into a bogus value. */
    e = _mm512_max_epi64(e, _mm512_setzero_si512());
    __m512d scale = _mm512_castsi512_pd(_mm512_slli_epi64(e, 52));
    return _mm512_mul_pd(p, scale);
}

WUBU_FP_TARGET_AVX512 static void fp_add_rmsnorm_avx512(const float *residual,
                                                        const float *x,
                                                        const float *weight,
                                                        float scale,
                                                        float *out,
                                                        float *rrms_out,
                                                        size_t rows,
                                                        size_t cols,
                                                        uint32_t tile_rows,
                                                        uint32_t tile_cols,
                                                        float eps,
                                                        float clamp_min,
                                                        float clamp_max,
                                                        float scale_step)
{
    __m512 vlo = _mm512_set1_ps(clamp_min);
    __m512 vhi = _mm512_set1_ps(clamp_max);
    __m256 vlo8 = _mm512_castps512_ps256(vlo);
    __m256 vhi8 = _mm512_castps512_ps256(vhi);
    for (size_t r0 = 0u; r0 < rows; r0 += (size_t)tile_rows) {
        size_t r1 = r0 + (size_t)tile_rows;
        if (r1 > rows) r1 = rows;
        for (size_t r = r0; r < r1; r++) {
            const float *xr = x + r * cols;
            const float *rr = residual ? (residual + r * cols) : NULL;
            float *orow = out + r * cols;
            __m512d acc = _mm512_setzero_pd();
            double tail = 0.0;
            for (size_t c0 = 0u; c0 < cols; c0 += (size_t)tile_cols) {
                size_t c1 = c0 + (size_t)tile_cols;
                if (c1 > cols) c1 = cols;
                size_t c = c0;
                for (; c + 8u <= c1; c += 8u) {
                    __m256 z = _mm256_loadu_ps(xr + c);
                    if (rr) z = _mm256_add_ps(z, _mm256_loadu_ps(rr + c));
                    z = _mm256_max_ps(vlo8, _mm256_min_ps(vhi8, z));
                    __m512d zd = _mm512_cvtps_pd(z);
                    acc = _mm512_fmadd_pd(zd, zd, acc);
                }
                for (; c < c1; c++) {
                    float z = xr[c];
                    if (rr) z += rr[c];
                    z = fp_clamp_f(z, clamp_min, clamp_max);
                    tail += (double)z * (double)z;
                }
            }
            double sumsq = _mm512_reduce_add_pd(acc) + tail;
            double mean = sumsq / (double)cols + (double)eps;
            float inv_rms = (float)(1.0 / sqrt(mean));
            if (!isfinite(inv_rms)) inv_rms = 0.0f;
            if (rrms_out) rrms_out[r] = inv_rms;
            float factor = (float)fp_round_scale((double)inv_rms * (double)scale,
                                                 (double)scale_step);
            __m512 vfac = _mm512_set1_ps(factor);
            for (size_t c0 = 0u; c0 < cols; c0 += (size_t)tile_cols) {
                size_t c1 = c0 + (size_t)tile_cols;
                if (c1 > cols) c1 = cols;
                size_t c = c0;
                for (; c + 16u <= c1; c += 16u) {
                    __m512 z = _mm512_loadu_ps(xr + c);
                    if (rr) z = _mm512_add_ps(z, _mm512_loadu_ps(rr + c));
                    z = _mm512_max_ps(vlo, _mm512_min_ps(vhi, z));
                    __m512 y = _mm512_mul_ps(_mm512_mul_ps(z, vfac),
                                             _mm512_loadu_ps(weight + c));
                    _mm512_storeu_ps(orow + c, y);
                }
                for (; c + 8u <= c1; c += 8u) {
                    __m256 z = _mm256_loadu_ps(xr + c);
                    if (rr) z = _mm256_add_ps(z, _mm256_loadu_ps(rr + c));
                    __m256 zc = _mm256_max_ps(vlo8, _mm256_min_ps(vhi8, z));
                    __m256 fac8 = _mm512_castps512_ps256(vfac);
                    _mm256_storeu_ps(orow + c, _mm256_mul_ps(_mm256_mul_ps(zc, fac8),
                                                             _mm256_loadu_ps(weight + c)));
                }
                for (; c < c1; c++) {
                    float z = xr[c];
                    if (rr) z += rr[c];
                    z = fp_clamp_f(z, clamp_min, clamp_max);
                    orow[c] = z * factor * weight[c];
                }
            }
        }
    }
}

WUBU_FP_TARGET_AVX512 static void fp_rmsnorm_bwd_avx512(const float *x,
                                                        const float *weight,
                                                        const float *rrms,
                                                        const float *dy,
                                                        float *dx, double *dw,
                                                        size_t rows, size_t cols)
{
    const double inv_D = 1.0 / (double)cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *xr = x + r * cols;
        const float *dyr = dy + r * cols;
        float *dxr = dx + r * cols;
        double rr = (double)rrms[r];
        __m512d vrr = _mm512_set1_pd(rr);
        __m512d vdot = _mm512_setzero_pd();
        size_t c = 0u;
        for (; c + 8u <= cols; c += 8u) {
            __m512d g = _mm512_cvtps_pd(_mm256_loadu_ps(dyr + c));
            __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(xr + c));
            __m512d wv = _mm512_cvtps_pd(_mm256_loadu_ps(weight + c));
            __m512d gx = _mm512_mul_pd(g, xv);
            _mm512_storeu_pd(dw + c, _mm512_fmadd_pd(gx, vrr, _mm512_loadu_pd(dw + c)));
            vdot = _mm512_fmadd_pd(gx, wv, vdot);
        }
        double dot = _mm512_reduce_add_pd(vdot);
        for (; c < cols; c++) {
            double g = (double)dyr[c];
            dw[c] += g * (double)xr[c] * rr;
            dot += g * (double)weight[c] * (double)xr[c];
        }
        double sc = (rr * rr * dot) * inv_D;
        __m512d vsc = _mm512_set1_pd(sc);
        c = 0u;
        for (; c + 8u <= cols; c += 8u) {
            __m512d g = _mm512_cvtps_pd(_mm256_loadu_ps(dyr + c));
            __m512d wv = _mm512_cvtps_pd(_mm256_loadu_ps(weight + c));
            __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(xr + c));
            __m512d e = _mm512_mul_pd(vrr,
                _mm512_fnmadd_pd(xv, vsc, _mm512_mul_pd(g, wv)));
            __m256 ef = _mm512_cvtpd_ps(e);
            __m256 vdx = _mm256_loadu_ps(dxr + c);
            _mm256_storeu_ps(dxr + c, _mm256_add_ps(vdx, ef));
        }
        for (; c < cols; c++) {
            dxr[c] += (float)(rr * ((double)dyr[c] * (double)weight[c] -
                                    (double)xr[c] * sc));
        }
    }
}

WUBU_FP_TARGET_AVX512 static void fp_softmax_avx512(const float *x, float *out,
                                                    size_t n, uint32_t block,
                                                    double *out_lse)
{
    double m = -INFINITY;
    double s = 0.0;
    for (size_t b = 0u; b < n; b += (size_t)block) {
        size_t end = b + (size_t)block;
        if (end > n) end = n;
        float bmax = -FLT_MAX;
        size_t i = b;
        for (; i + 16u <= end; i += 16u) {
            __m512 v = _mm512_loadu_ps(x + i);
            float t = _mm512_reduce_max_ps(v);
            if (t > bmax) bmax = t;
        }
        for (; i < end; i++) if (x[i] > bmax) bmax = x[i];
        double bm = (double)bmax;
        if (s == 0.0) {
            m = bm;
        } else if (bm > m) {
            s *= fp_exp_d(m - bm);
            m = bm;
        }
        __m512d acc = _mm512_setzero_pd();
        __m512d vm = _mm512_set1_pd(m);
        i = b;
        for (; i + 8u <= end; i += 8u) {
            __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
            acc = _mm512_add_pd(acc, fp_exp512_pd(_mm512_sub_pd(xv, vm)));
        }
        s += _mm512_reduce_add_pd(acc);
        for (; i < end; i++) s += fp_exp_d((double)x[i] - m);
    }
    double inv = (s > 0.0) ? (1.0 / s) : 0.0;
    __m512d vm = _mm512_set1_pd(m);
    __m512d vinv = _mm512_set1_pd(inv);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        __m512d e = _mm512_mul_pd(fp_exp512_pd(_mm512_sub_pd(xv, vm)), vinv);
        _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(e));
    }
    for (; i < n; i++) out[i] = (float)(fp_exp_d((double)x[i] - m) * inv);
    if (out_lse) *out_lse = (s > 0.0) ? (m + fp_log_d(s)) : 0.0;
}

WUBU_FP_TARGET_AVX512 static void fp_hyp_rmsnorm_fwd_avx512(const float *x,
                                                            const float *weight,
                                                            float *out,
                                                            float *rrms_out,
                                                            size_t rows,
                                                            size_t cols,
                                                            double c, double qmax)
{
    fp_hyp_rmsnorm_fwd_avx2(x, weight, out, rrms_out, rows, cols, c, qmax);
}

WUBU_FP_TARGET_AVX512 static void fp_hyp_rmsnorm_bwd_avx512(const float *x,
                                                            const float *weight,
                                                            const float *rrms,
                                                            const float *dy,
                                                            float *dx, double *dw,
                                                            size_t rows,
                                                            size_t cols,
                                                            double c, double qmax,
                                                            double *dc_acc)
{
    fp_hyp_rmsnorm_bwd_avx2(x, weight, rrms, dy, dx, dw, rows, cols, c, qmax,
                            dc_acc);
}

WUBU_FP_TARGET_AVX512 static double fp_l2norm_avx512(const float *x, size_t n)
{
    return fp_l2norm_avx2(x, n);
}

WUBU_FP_TARGET_AVX512 static void fp_scale_avx512(float *out, const float *x,
                                                  double scale, size_t n)
{
    fp_scale_avx2(out, x, scale, n);
}

WUBU_FP_TARGET_AVX512 static void fp_axpby_avx512(float *dst, const float *a,
                                                  const float *b, double alpha,
                                                  double beta, size_t n)
{
    fp_axpby_avx2(dst, a, b, alpha, beta, n);
}

WUBU_FP_TARGET_AVX512 static int fp_all_finite_avx512(const float *x, size_t n)
{
    const __m512 vmax = _mm512_set1_ps(FLT_MAX);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m512 v = _mm512_loadu_ps(x + i);
        __mmask16 ord = _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q);
        __mmask16 fin = _mm512_cmp_ps_mask(
            _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v),
                                                 _mm512_set1_epi32(0x7FFFFFFF))),
            vmax, _CMP_LE_OQ);
        if (ord != 0xFFFF || fin != 0xFFFF) return 0;
    }
    for (; i < n; i++)
        if (!isfinite((double)x[i])) return 0;
    return 1;
}

WUBU_FP_TARGET_AVX512 static double fp_dot_f64_avx512(const double *a,
                                                      const double *b, size_t n)
{
    return fp_dot_f64_avx2(a, b, n);
}

WUBU_FP_TARGET_AVX512 static double fp_dot_f32_f64_avx512(const float *a,
                                                          const double *b,
                                                          size_t n)
{
    return fp_dot_f32_f64_avx2(a, b, n);
}

WUBU_FP_TARGET_AVX512 static double fp_norm2_f64_avx512(const double *a, size_t n)
{
    return fp_norm2_f64_avx2(a, n);
}

WUBU_FP_TARGET_AVX512 static void fp_scale_f64_avx512(double *out,
                                                      const double *x,
                                                      double s, size_t n)
{
    fp_scale_f64_avx2(out, x, s, n);
}

WUBU_FP_TARGET_AVX512 static void fp_axpby_f64_avx512(double *dst,
                                                      const double *a,
                                                      const double *b,
                                                      double alpha, double beta,
                                                      size_t n)
{
    fp_axpby_f64_avx2(dst, a, b, alpha, beta, n);
}

WUBU_FP_TARGET_AVX512 static void fp_softmax_f64_avx512(const double *x,
                                                        double *out, size_t n,
                                                        double *out_lse)
{
    fp_softmax_f64_avx2(x, out, n, out_lse);
}

WUBU_FP_TARGET_AVX512 static void fp_silu_mul_f64_avx512(double *out,
                                                         const double *a,
                                                         const double *b,
                                                         size_t n)
{
    fp_silu_mul_f64_avx2(out, a, b, n);
}

WUBU_FP_TARGET_AVX512 static __m512d fp_log512_pd(__m512d x)
{
    const __m512d zero = _mm512_setzero_pd();
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d sqrt2 = _mm512_set1_pd(WUBU_FP_SQRT2);
    __m512d e = _mm512_getexp_pd(x);
    __m512d m = _mm512_scalef_pd(x, _mm512_sub_pd(zero, e));
    __mmask8 big = _mm512_cmp_pd_mask(m, sqrt2, _CMP_GT_OQ);
    m = _mm512_mask_mul_pd(m, big, m, half);
    e = _mm512_mask_add_pd(e, big, e, one);
    __m512d y = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
    __m512d y2 = _mm512_mul_pd(y, y);
    __m512d p = _mm512_set1_pd(1.0 / 11.0);
    p = _mm512_fmadd_pd(p, y2, _mm512_set1_pd(1.0 / 9.0));
    p = _mm512_fmadd_pd(p, y2, _mm512_set1_pd(1.0 / 7.0));
    p = _mm512_fmadd_pd(p, y2, _mm512_set1_pd(1.0 / 5.0));
    p = _mm512_fmadd_pd(p, y2, _mm512_set1_pd(1.0 / 3.0));
    p = _mm512_fmadd_pd(p, y2, one);
    __m512d t = _mm512_mul_pd(_mm512_set1_pd(2.0), y);
    return _mm512_fmadd_pd(e, _mm512_set1_pd(WUBU_FP_LN2), _mm512_mul_pd(t, p));
}

WUBU_FP_TARGET_AVX512 static void fp_geo_lift_avx512(double sqrtc,
                                                     const float *src, size_t n,
                                                     size_t d, double in_scale,
                                                     double *pt, double *pn2)
{
    const __m512d vscale = _mm512_set1_pd(in_scale);
    for (size_t i = 0u; i < n; i++) {
        const float *si = src + i * d;
        double *pi = pt + i * d;
        __m512d acc = _mm512_setzero_pd();
        size_t j = 0u;
        for (; j + 8u <= d; j += 8u) {
            __m512d v = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(si + j)), vscale);
            _mm512_storeu_pd(pi + j, v);
            acc = _mm512_fmadd_pd(v, v, acc);
        }
        double n2 = _mm512_reduce_add_pd(acc);
        for (; j < d; j++) {
            double v = in_scale * (double)si[j];
            pi[j] = v;
            n2 += v * v;
        }
        if (n2 >= 1e-24) {
            double sn = sqrtc * sqrt(n2);
            double factor = fp_tanh_d(sn) / sn;
            __m512d vf = _mm512_set1_pd(factor);
            __m512d acc2 = _mm512_setzero_pd();
            j = 0u;
            for (; j + 8u <= d; j += 8u) {
                __m512d v = _mm512_mul_pd(_mm512_loadu_pd(pi + j), vf);
                _mm512_storeu_pd(pi + j, v);
                acc2 = _mm512_fmadd_pd(v, v, acc2);
            }
            double q = _mm512_reduce_add_pd(acc2);
            for (; j < d; j++) {
                pi[j] *= factor;
                q += pi[j] * pi[j];
            }
            pn2[i] = q;
        } else {
            double q = 0.0;
            for (size_t k = 0u; k < d; k++) q += pi[k] * pi[k];
            pn2[i] = q;
        }
    }
}

WUBU_FP_TARGET_AVX512 static void fp_geo_logits_avx512(const float *xf,
                                                       const float *emb,
                                                       size_t T, size_t V, size_t D,
                                                       double c, double tau,
                                                       double max_d2,
                                                       double *p, double *np,
                                                       double *e, double *ne,
                                                       float *logits)
{
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    fp_geo_lift_avx512(sqrtc, xf, T, D, inv_sqrtd, p, np);
    fp_geo_lift_avx512(sqrtc, emb, V, D, 1.0, e, ne);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vtwo_c = _mm512_set1_pd(2.0 * c);
    const __m512d vc = _mm512_set1_pd(c);
    const __m512d veps = _mm512_set1_pd(1e-12);
    const __m512d vsmall = _mm512_set1_pd(1e-3);
    const __m512d vmaxd2 = _mm512_set1_pd(max_d2);
    const __m512d vneg_inv_tau = _mm512_set1_pd(-1.0 / tau);
    const __m512d vinv_sqrtc = _mm512_set1_pd(inv_sqrtc);
    for (size_t t = 0u; t < T; t++) {
        const double *pt = p + t * D;
        double A = 1.0 - c * np[t];
        if (A < 1e-12) A = 1e-12;
        const __m512d vA = _mm512_set1_pd(A);
        float *row = logits + t * V;
        size_t v = 0u;
        for (; v + 8u <= V; v += 8u) {
            double diff2[8];
            for (size_t b = 0u; b < 8u; b++) {
                const double *ev = e + (v + b) * D;
                __m512d acc = vzero;
                size_t j = 0u;
                for (; j + 8u <= D; j += 8u) {
                    __m512d d = _mm512_sub_pd(_mm512_loadu_pd(pt + j),
                                              _mm512_loadu_pd(ev + j));
                    acc = _mm512_fmadd_pd(d, d, acc);
                }
                double dot = _mm512_reduce_add_pd(acc);
                for (; j < D; j++) {
                    double dj = pt[j] - ev[j];
                    dot += dj * dj;
                }
                diff2[b] = dot;
            }
            __m512d vdiff = _mm512_loadu_pd(diff2);
            __m512d vne = _mm512_loadu_pd(ne + v);
            __m512d vB = _mm512_max_pd(_mm512_sub_pd(vone, _mm512_mul_pd(vc, vne)), veps);
            __m512d vdelta = _mm512_div_pd(_mm512_mul_pd(vtwo_c, vdiff),
                                           _mm512_mul_pd(vA, vB));
            __mmask8 pos = _mm512_cmp_pd_mask(vdelta, vzero, _CMP_GT_OQ);
            vdelta = _mm512_mask_blend_pd(pos, vzero, vdelta);
            __mmask8 small = _mm512_cmp_pd_mask(vdelta, vsmall, _CMP_LT_OQ);
            __m512d d2v = _mm512_mul_pd(vdelta, vdelta);
            __m512d t2 = _mm512_sqrt_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), vdelta));
            __m512d ser = vone;
            ser = _mm512_fnmadd_pd(vdelta, _mm512_set1_pd(1.0 / 12.0), ser);
            ser = _mm512_fmadd_pd(d2v, _mm512_set1_pd(3.0 / 160.0), ser);
            ser = _mm512_fnmadd_pd(_mm512_mul_pd(d2v, vdelta),
                                   _mm512_set1_pd(5.0 / 896.0), ser);
            ser = _mm512_fmadd_pd(_mm512_mul_pd(d2v, d2v),
                                  _mm512_set1_pd(35.0 / 18432.0), ser);
            ser = _mm512_mul_pd(t2, ser);
            __m512d arg = _mm512_add_pd(_mm512_add_pd(vone, vdelta),
                                        _mm512_sqrt_pd(_mm512_mul_pd(vdelta,
                                            _mm512_add_pd(vdelta, _mm512_set1_pd(2.0)))));
            __m512d bigv = fp_log512_pd(arg);
            __m512d dist = _mm512_mul_pd(_mm512_mask_blend_pd(small, bigv, ser),
                                         vinv_sqrtc);
            __m512d dd = _mm512_mul_pd(dist, dist);
            __mmask8 ok = _mm512_cmp_pd_mask(dd, vmaxd2, _CMP_LE_OQ);
            dd = _mm512_mask_blend_pd(ok, vmaxd2, dd);
            dd = _mm512_max_pd(dd, vzero);
            _mm256_storeu_ps(row + v,
                             _mm512_cvtpd_ps(_mm512_mul_pd(dd, vneg_inv_tau)));
        }
        for (; v < V; v++) {
            const double *ev = e + v * D;
            double diff2 = 0.0;
            for (size_t j = 0u; j < D; j++) {
                double dj = pt[j] - ev[j];
                diff2 += dj * dj;
            }
            double B = 1.0 - c * ne[v];
            if (B < 1e-12) B = 1e-12;
            double delta = 2.0 * c * diff2 / (A * B);
            if (!(delta > 0.0) || !isfinite(delta)) delta = 0.0;
            double dist = fp_acosh1p_d(delta) * inv_sqrtc;
            double d2 = dist * dist;
            if (!isfinite(d2) || d2 > max_d2) d2 = max_d2;
            row[v] = (float)(-d2 / tau);
        }
    }
}

#else /* !WUBU_FASTPATH_X86 */

WUBU_FP_TARGET_AVX2 static void fp_add_rmsnorm_avx2(const float *residual,
                                                    const float *x,
                                                    const float *weight,
                                                    float scale,
                                                    float *out, float *rrms_out,
                                                    size_t rows, size_t cols,
                                                    uint32_t tile_rows,
                                                    uint32_t tile_cols,
                                                    float eps,
                                                    float clamp_min,
                                                    float clamp_max,
                                                    float scale_step)
{
    fp_add_rmsnorm_scalar(residual, x, weight, scale, out, rrms_out, rows, cols,
                          tile_cols, eps, clamp_min, clamp_max, scale_step);
    (void)tile_rows;
}

WUBU_FP_TARGET_AVX2 static void fp_rmsnorm_bwd_avx2(const float *x,
                                                    const float *weight,
                                                    const float *rrms,
                                                    const float *dy,
                                                    float *dx, double *dw,
                                                    size_t rows, size_t cols)
{
    fp_rmsnorm_bwd_scalar(x, weight, rrms, dy, dx, dw, rows, cols);
}

WUBU_FP_TARGET_AVX2 static void fp_softmax_avx2(const float *x, float *out,
                                                size_t n, uint32_t block,
                                                double *out_lse)
{
    fp_softmax_scalar(x, out, n, block, out_lse);
}

WUBU_FP_TARGET_AVX512 static void fp_add_rmsnorm_avx512(const float *residual,
                                                        const float *x,
                                                        const float *weight,
                                                        float scale,
                                                        float *out,
                                                        float *rrms_out,
                                                        size_t rows,
                                                        size_t cols,
                                                        uint32_t tile_rows,
                                                        uint32_t tile_cols,
                                                        float eps,
                                                        float clamp_min,
                                                        float clamp_max,
                                                        float scale_step)
{
    fp_add_rmsnorm_scalar(residual, x, weight, scale, out, rrms_out, rows, cols,
                          tile_cols, eps, clamp_min, clamp_max, scale_step);
    (void)tile_rows;
}

WUBU_FP_TARGET_AVX512 static void fp_rmsnorm_bwd_avx512(const float *x,
                                                        const float *weight,
                                                        const float *rrms,
                                                        const float *dy,
                                                        float *dx, double *dw,
                                                        size_t rows, size_t cols)
{
    fp_rmsnorm_bwd_scalar(x, weight, rrms, dy, dx, dw, rows, cols);
}

WUBU_FP_TARGET_AVX512 static void fp_softmax_avx512(const float *x, float *out,
                                                    size_t n, uint32_t block,
                                                    double *out_lse)
{
    fp_softmax_scalar(x, out, n, block, out_lse);
}

WUBU_FP_TARGET_AVX2 static void fp_hyp_rmsnorm_fwd_avx2(const float *x,
                                                        const float *weight,
                                                        float *out,
                                                        float *rrms_out,
                                                        size_t rows,
                                                        size_t cols,
                                                        double c, double qmax)
{
    fp_hyp_rmsnorm_fwd_scalar(x, weight, out, rrms_out, rows, cols, c, qmax);
}

WUBU_FP_TARGET_AVX2 static void fp_hyp_rmsnorm_bwd_avx2(const float *x,
                                                        const float *weight,
                                                        const float *rrms,
                                                        const float *dy,
                                                        float *dx, double *dw,
                                                        size_t rows,
                                                        size_t cols,
                                                        double c, double qmax,
                                                        double *dc_acc)
{
    fp_hyp_rmsnorm_bwd_scalar(x, weight, rrms, dy, dx, dw, rows, cols, c, qmax,
                              dc_acc);
}

WUBU_FP_TARGET_AVX512 static void fp_hyp_rmsnorm_fwd_avx512(const float *x,
                                                            const float *weight,
                                                            float *out,
                                                            float *rrms_out,
                                                            size_t rows,
                                                            size_t cols,
                                                            double c, double qmax)
{
    fp_hyp_rmsnorm_fwd_scalar(x, weight, out, rrms_out, rows, cols, c, qmax);
}

WUBU_FP_TARGET_AVX512 static void fp_hyp_rmsnorm_bwd_avx512(const float *x,
                                                            const float *weight,
                                                            const float *rrms,
                                                            const float *dy,
                                                            float *dx, double *dw,
                                                            size_t rows,
                                                            size_t cols,
                                                            double c, double qmax,
                                                            double *dc_acc)
{
    fp_hyp_rmsnorm_bwd_scalar(x, weight, rrms, dy, dx, dw, rows, cols, c, qmax,
                              dc_acc);
}

WUBU_FP_TARGET_AVX2 static double fp_l2norm_avx2(const float *x, size_t n)
{
    return fp_l2norm_scalar(x, n);
}

WUBU_FP_TARGET_AVX2 static void fp_scale_avx2(float *out, const float *x,
                                              double scale, size_t n)
{
    fp_scale_scalar(out, x, scale, n);
}

WUBU_FP_TARGET_AVX2 static void fp_axpby_avx2(float *dst, const float *a,
                                              const float *b, double alpha,
                                              double beta, size_t n)
{
    fp_axpby_scalar(dst, a, b, alpha, beta, n);
}

WUBU_FP_TARGET_AVX512 static double fp_l2norm_avx512(const float *x, size_t n)
{
    return fp_l2norm_scalar(x, n);
}

WUBU_FP_TARGET_AVX512 static void fp_scale_avx512(float *out, const float *x,
                                                  double scale, size_t n)
{
    fp_scale_scalar(out, x, scale, n);
}

WUBU_FP_TARGET_AVX512 static void fp_axpby_avx512(float *dst, const float *a,
                                                  const float *b, double alpha,
                                                  double beta, size_t n)
{
    fp_axpby_scalar(dst, a, b, alpha, beta, n);
}

WUBU_FP_TARGET_AVX2 static int fp_all_finite_avx2(const float *x, size_t n)
{
    return fp_all_finite_scalar(x, n);
}

WUBU_FP_TARGET_AVX512 static int fp_all_finite_avx512(const float *x, size_t n)
{
    return fp_all_finite_scalar(x, n);
}

WUBU_FP_TARGET_AVX2 static double fp_dot_f64_avx2(const double *a,
                                                  const double *b, size_t n)
{
    return fp_dot_f64_scalar(a, b, n);
}

WUBU_FP_TARGET_AVX2 static double fp_dot_f32_f64_avx2(const float *a,
                                                      const double *b,
                                                      size_t n)
{
    return fp_dot_f32_f64_scalar(a, b, n);
}

WUBU_FP_TARGET_AVX2 static double fp_norm2_f64_avx2(const double *a, size_t n)
{
    return fp_norm2_f64_scalar(a, n);
}

WUBU_FP_TARGET_AVX2 static void fp_scale_f64_avx2(double *out, const double *x,
                                                  double s, size_t n)
{
    fp_scale_f64_scalar(out, x, s, n);
}

WUBU_FP_TARGET_AVX2 static void fp_axpby_f64_avx2(double *dst, const double *a,
                                                  const double *b, double alpha,
                                                  double beta, size_t n)
{
    fp_axpby_f64_scalar(dst, a, b, alpha, beta, n);
}

WUBU_FP_TARGET_AVX512 static double fp_dot_f64_avx512(const double *a,
                                                      const double *b, size_t n)
{
    return fp_dot_f64_scalar(a, b, n);
}

WUBU_FP_TARGET_AVX512 static double fp_dot_f32_f64_avx512(const float *a,
                                                          const double *b,
                                                          size_t n)
{
    return fp_dot_f32_f64_scalar(a, b, n);
}

WUBU_FP_TARGET_AVX512 static double fp_norm2_f64_avx512(const double *a, size_t n)
{
    return fp_norm2_f64_scalar(a, n);
}

WUBU_FP_TARGET_AVX512 static void fp_scale_f64_avx512(double *out,
                                                      const double *x,
                                                      double s, size_t n)
{
    fp_scale_f64_scalar(out, x, s, n);
}

WUBU_FP_TARGET_AVX512 static void fp_axpby_f64_avx512(double *dst,
                                                      const double *a,
                                                      const double *b,
                                                      double alpha, double beta,
                                                      size_t n)
{
    fp_axpby_f64_scalar(dst, a, b, alpha, beta, n);
}

WUBU_FP_TARGET_AVX2 static void fp_softmax_f64_avx2(const double *x,
                                                    double *out, size_t n,
                                                    double *out_lse)
{
    fp_softmax_f64_scalar(x, out, n, out_lse);
}

WUBU_FP_TARGET_AVX512 static void fp_softmax_f64_avx512(const double *x,
                                                        double *out, size_t n,
                                                        double *out_lse)
{
    fp_softmax_f64_scalar(x, out, n, out_lse);
}

WUBU_FP_TARGET_AVX2 static void fp_silu_mul_f64_avx2(double *out,
                                                     const double *a,
                                                     const double *b,
                                                     size_t n)
{
    fp_silu_mul_f64_scalar(out, a, b, n);
}

WUBU_FP_TARGET_AVX512 static void fp_silu_mul_f64_avx512(double *out,
                                                         const double *a,
                                                         const double *b,
                                                         size_t n)
{
    fp_silu_mul_f64_scalar(out, a, b, n);
}

#endif /* WUBU_FASTPATH_X86 */

/* ------------------------------------------------------------------------- */
/* Public fused dispatch wrappers                                            */
/* ------------------------------------------------------------------------- */

int wubu_fastpath_add_rmsnorm_scale_f32(const WuBuFastPathCfg *cfg,
                                        const float *residual, const float *x,
                                        const float *weight, float scale,
                                        float *out, float *rrms_out,
                                        size_t rows, size_t cols)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!x || !weight || !out || rows == 0u || cols == 0u) return -1;
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512:
        fp_add_rmsnorm_avx512(residual, x, weight, scale, out, rrms_out,
                              rows, cols, cfg->tile_rows, cfg->tile_cols,
                              cfg->eps, cfg->clamp_min, cfg->clamp_max,
                              cfg->scale_step);
        break;
    case WUBU_FASTPATH_AVX2:
        fp_add_rmsnorm_avx2(residual, x, weight, scale, out, rrms_out,
                            rows, cols, cfg->tile_rows, cfg->tile_cols,
                            cfg->eps, cfg->clamp_min, cfg->clamp_max,
                            cfg->scale_step);
        break;
#endif
    default:
        fp_add_rmsnorm_scalar(residual, x, weight, scale, out, rrms_out,
                              rows, cols, cfg->tile_cols, cfg->eps,
                              cfg->clamp_min, cfg->clamp_max,
                              cfg->scale_step);
        break;
    }
    return 0;
}

int wubu_fastpath_rmsnorm_scale_f32(const WuBuFastPathCfg *cfg,
                                    const float *x, const float *weight,
                                    float scale, float *out, float *rrms_out,
                                    size_t rows, size_t cols)
{
    return wubu_fastpath_add_rmsnorm_scale_f32(cfg, NULL, x, weight, scale,
                                               out, rrms_out, rows, cols);
}

int wubu_fastpath_rmsnorm_bwd_f32(const WuBuFastPathCfg *cfg,
                                  const float *x, const float *weight,
                                  const float *rrms, const float *dy,
                                  float *dx, double *dw,
                                  size_t rows, size_t cols)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!x || !weight || !rrms || !dy || !dx || !dw ||
        rows == 0u || cols == 0u) return -1;
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512:
        fp_rmsnorm_bwd_avx512(x, weight, rrms, dy, dx, dw, rows, cols);
        break;
    case WUBU_FASTPATH_AVX2:
        fp_rmsnorm_bwd_avx2(x, weight, rrms, dy, dx, dw, rows, cols);
        break;
#endif
    default:
        fp_rmsnorm_bwd_scalar(x, weight, rrms, dy, dx, dw, rows, cols);
        break;
    }
    return 0;
}

int wubu_fastpath_hyp_rmsnorm_fwd_f32(const WuBuFastPathCfg *cfg,
                                      const float *x, const float *weight,
                                      float *out, float *rrms_out,
                                      size_t rows, size_t cols,
                                      double c, double qmax)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!x || !weight || !out || rows == 0u || cols == 0u) return -1;
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512:
        fp_hyp_rmsnorm_fwd_avx512(x, weight, out, rrms_out, rows, cols,
                                  c, qmax);
        break;
    case WUBU_FASTPATH_AVX2:
        fp_hyp_rmsnorm_fwd_avx2(x, weight, out, rrms_out, rows, cols,
                                c, qmax);
        break;
#endif
    default:
        fp_hyp_rmsnorm_fwd_scalar(x, weight, out, rrms_out, rows, cols,
                                  c, qmax);
        break;
    }
    return 0;
}

int wubu_fastpath_hyp_rmsnorm_bwd_f32(const WuBuFastPathCfg *cfg,
                                      const float *x, const float *weight,
                                      const float *rrms, const float *dy,
                                      float *dx, double *dw,
                                      size_t rows, size_t cols,
                                      double c, double qmax,
                                      double *dc_acc)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!x || !weight || !rrms || !dy || !dx || !dw ||
        rows == 0u || cols == 0u) return -1;
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512:
        fp_hyp_rmsnorm_bwd_avx512(x, weight, rrms, dy, dx, dw, rows, cols,
                                  c, qmax, dc_acc);
        break;
    case WUBU_FASTPATH_AVX2:
        fp_hyp_rmsnorm_bwd_avx2(x, weight, rrms, dy, dx, dw, rows, cols,
                                c, qmax, dc_acc);
        break;
#endif
    default:
        fp_hyp_rmsnorm_bwd_scalar(x, weight, rrms, dy, dx, dw, rows, cols,
                                  c, qmax, dc_acc);
        break;
    }
    return 0;
}

double wubu_fastpath_l2norm_f32(const float *x, size_t n)
{
    if (!x || n == 0u) return 0.0;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: return fp_l2norm_avx512(x, n);
    case WUBU_FASTPATH_AVX2:   return fp_l2norm_avx2(x, n);
#endif
    default:                   return fp_l2norm_scalar(x, n);
    }
}

void wubu_fastpath_scale_f32(float *out, const float *x, double scale, size_t n)
{
    if (!out || !x || n == 0u) return;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: fp_scale_avx512(out, x, scale, n); return;
    case WUBU_FASTPATH_AVX2:   fp_scale_avx2(out, x, scale, n); return;
#endif
    default:                   fp_scale_scalar(out, x, scale, n); return;
    }
}

void wubu_fastpath_axpby_f32(float *dst, const float *a, const float *b,
                             double alpha, double beta, size_t n)
{
    if (!dst || !a || !b || n == 0u) return;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: fp_axpby_avx512(dst, a, b, alpha, beta, n); return;
    case WUBU_FASTPATH_AVX2:   fp_axpby_avx2(dst, a, b, alpha, beta, n); return;
#endif
    default:                   fp_axpby_scalar(dst, a, b, alpha, beta, n); return;
    }
}

int wubu_fastpath_all_finite_f32(const float *x, size_t n)
{
    if (!x || n == 0u) return 1;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: return fp_all_finite_avx512(x, n);
    case WUBU_FASTPATH_AVX2:   return fp_all_finite_avx2(x, n);
#endif
    default:                   return fp_all_finite_scalar(x, n);
    }
}

double wubu_fastpath_dot_f64(const double *a, const double *b, size_t n)
{
    if (!a || !b || n == 0u) return 0.0;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: return fp_dot_f64_avx512(a, b, n);
    case WUBU_FASTPATH_AVX2:   return fp_dot_f64_avx2(a, b, n);
#endif
    default:                   return fp_dot_f64_scalar(a, b, n);
    }
}

double wubu_fastpath_dot_f32_f64(const float *a, const double *b, size_t n)
{
    if (!a || !b || n == 0u) return 0.0;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: return fp_dot_f32_f64_avx512(a, b, n);
    case WUBU_FASTPATH_AVX2:   return fp_dot_f32_f64_avx2(a, b, n);
#endif
    default:                   return fp_dot_f32_f64_scalar(a, b, n);
    }
}

double wubu_fastpath_norm2_f64(const double *a, size_t n)
{
    if (!a || n == 0u) return 0.0;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: return fp_norm2_f64_avx512(a, n);
    case WUBU_FASTPATH_AVX2:   return fp_norm2_f64_avx2(a, n);
#endif
    default:                   return fp_norm2_f64_scalar(a, n);
    }
}

void wubu_fastpath_scale_f64(double *out, const double *x, double s, size_t n)
{
    if (!out || !x || n == 0u) return;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: fp_scale_f64_avx512(out, x, s, n); return;
    case WUBU_FASTPATH_AVX2:   fp_scale_f64_avx2(out, x, s, n); return;
#endif
    default:                   fp_scale_f64_scalar(out, x, s, n); return;
    }
}

void wubu_fastpath_axpby_f64(double *dst, const double *a, const double *b,
                             double alpha, double beta, size_t n)
{
    if (!dst || !a || !b || n == 0u) return;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: fp_axpby_f64_avx512(dst, a, b, alpha, beta, n); return;
    case WUBU_FASTPATH_AVX2:   fp_axpby_f64_avx2(dst, a, b, alpha, beta, n); return;
#endif
    default:                   fp_axpby_f64_scalar(dst, a, b, alpha, beta, n); return;
    }
}

void wubu_fastpath_silu_mul_f64(double *out, const double *a, const double *b,
                                size_t n)
{
    if (!out || !a || !b || n == 0u) return;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: fp_silu_mul_f64_avx512(out, a, b, n); return;
    case WUBU_FASTPATH_AVX2:   fp_silu_mul_f64_avx2(out, a, b, n); return;
#endif
    default:                   fp_silu_mul_f64_scalar(out, a, b, n); return;
    }
}

void wubu_fastpath_softmax_f64(const double *x, double *out, size_t n,
                               double *out_lse)
{
    if (!x || !out || n == 0u) return;
    WuBuFastPathIsa isa = wubu_fastpath_active_isa();
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512: fp_softmax_f64_avx512(x, out, n, out_lse); return;
    case WUBU_FASTPATH_AVX2:   fp_softmax_f64_avx2(x, out, n, out_lse); return;
#endif
    default:                   fp_softmax_f64_scalar(x, out, n, out_lse); return;
    }
}

int wubu_fastpath_online_softmax_f32(const WuBuFastPathCfg *cfg,
                                     const float *x, float *out, size_t n,
                                     double *out_lse)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!x || !out || n == 0u) return -1;
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512:
        fp_softmax_avx512(x, out, n, cfg->block_size, out_lse);
        break;
    case WUBU_FASTPATH_AVX2:
        fp_softmax_avx2(x, out, n, cfg->block_size, out_lse);
        break;
#endif
    default:
        fp_softmax_scalar(x, out, n, cfg->block_size, out_lse);
        break;
    }
    return 0;
}

int wubu_fastpath_geo_logits_f32(const WuBuFastPathCfg *cfg,
                                 const float *xf, const float *emb,
                                 size_t T, size_t V, size_t D,
                                 double c, double tau, double max_d2,
                                 float *logits)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!xf || !emb || !logits || T == 0u || V == 0u || D == 0u) return -1;
    if (!isfinite(c) || !(c > 0.0) || !isfinite(tau) || !(tau > 0.0)) return -1;
    double *p = (double *)malloc(T * D * sizeof(double));
    double *e = (double *)malloc(V * D * sizeof(double));
    double *np = (double *)malloc(T * sizeof(double));
    double *ne = (double *)malloc(V * sizeof(double));
    if (!p || !e || !np || !ne) {
        free(p); free(e); free(np); free(ne);
        return -1;
    }
    switch (isa) {
#if WUBU_FASTPATH_X86
    case WUBU_FASTPATH_AVX512:
        fp_geo_logits_avx512(xf, emb, T, V, D, c, tau, max_d2,
                             p, np, e, ne, logits);
        break;
#endif
    default:
        fp_geo_logits_scalar(xf, emb, T, V, D, c, tau, max_d2,
                             p, np, e, ne, logits);
        break;
    }
    free(p); free(e); free(np); free(ne);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* BitBall packed-weight GEMM dispatch (no fp32 weight expansion)            */
/* ------------------------------------------------------------------------- */

static int fp_bitball_row(const WuBuFastPathCfg *cfg,
                          const WuBuBitBallMatrix *matrix,
                          const double *x, double *y)
{
    return wubu_bitball_gemv_lut_act(matrix, x, cfg->act_bits,
                                     cfg->act_shell_size, y);
}

int wubu_fastpath_bitball_gemv_f32(const WuBuFastPathCfg *cfg,
                                   const WuBuBitBallMatrix *matrix,
                                   const float *x, float *y)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!matrix || !x || !y || matrix->rows == 0u || matrix->cols == 0u) return -1;
    (void)isa;
    const size_t cols = (size_t)matrix->cols;
    const size_t rows = (size_t)matrix->rows;
    double *xd = (double *)malloc(cols * sizeof(double));
    double *yd = (double *)malloc(rows * sizeof(double));
    if (!xd || !yd) { free(xd); free(yd); return -1; }
    for (size_t c = 0u; c < cols; c++) xd[c] = (double)x[c];
    int rc = fp_bitball_row(cfg, matrix, xd, yd);
    if (rc == 0) for (size_t r = 0u; r < rows; r++) y[r] = (float)yd[r];
    free(xd);
    free(yd);
    return rc;
}

int wubu_fastpath_bitball_gemm_f32(const WuBuFastPathCfg *cfg,
                                   const WuBuBitBallMatrix *matrix,
                                   const float *x_batch, uint32_t batch,
                                   float *y_batch)
{
    WuBuFastPathIsa isa;
    if (fp_resolve_isa(cfg, &isa) != 0) return -1;
    if (!matrix || !x_batch || !y_batch || batch == 0u ||
        matrix->rows == 0u || matrix->cols == 0u) return -1;
    (void)isa;
    const size_t cols = (size_t)matrix->cols;
    const size_t rows = (size_t)matrix->rows;
    double *xd = (double *)malloc(cols * sizeof(double));
    double *yd = (double *)malloc(rows * sizeof(double));
    if (!xd || !yd) { free(xd); free(yd); return -1; }
    int rc = 0;
    for (uint32_t b = 0u; b < batch && rc == 0; b++) {
        const float *xr = x_batch + (size_t)b * cols;
        float *yr = y_batch + (size_t)b * rows;
        for (size_t c = 0u; c < cols; c++) xd[c] = (double)xr[c];
        rc = fp_bitball_row(cfg, matrix, xd, yd);
        if (rc == 0) for (size_t r = 0u; r < rows; r++) yr[r] = (float)yd[r];
    }
    free(xd);
    free(yd);
    return rc;
}
