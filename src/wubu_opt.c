#include "wubu_opt.h"
#include "wubu_space.h"
#include "wubu_tiling.h"
#include "wubu_kernels.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Runtime AVX2+FMA / AVX-512F dispatch for the optimizer reduction loops.
 * Kernels are target-attributed and selected through the CPUID+XGETBV probe in
 * wubu_kernel_active_isa(), so the portable scalar oracle is always reachable
 * (including when a test forces the scalar ISA). */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define WUBU_OPT_X86_SIMD 1
#define WUBU_OPT_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WUBU_OPT_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#else
#define WUBU_OPT_X86_SIMD 0
#define WUBU_OPT_TARGET_AVX2
#define WUBU_OPT_TARGET_AVX512
#endif

/* Cache-resident reduction block: 4096 doubles keeps the partial sum in L1. */
#define WUBU_OPT_REDUCE_BLOCK 4096u

/* Largest |q| that converts to int64_t without floating-point UB. */
static const double k_holo_max_q = 4611686018427387904.0; /* 2^62 */

/* Canonical Muon quintic coefficients used whenever supplied coefficients are
 * malformed or a Newton-Schulz update loses finiteness. */
static const double k_opt_fallback_ns_a = 3.4445;
static const double k_opt_fallback_ns_b = -4.7750;
static const double k_opt_fallback_ns_c = 2.0315;

/* Iteration budget for the convergent polar fallback path (plain NM cubic
 * iteration) once the primary quintic sequence has stalled above tolerance. */
#define WUBU_OPT_NS_FALLBACK_STEPS 12

/* Runtime-tunable optimizer thresholds. Mirrors the WuBuConfig / CLI knob
 * surface without baking literals into the hot loops; setters range-validate
 * so malformed overrides never reach the kernels. */
typedef struct {
    double ns_tol;          /* Newton-Schulz early-exit residual threshold */
    double ns_eps_floor;    /* minimum normalizer epsilon floor */
    double muon_mask_cap;   /* cautious-mask rescale ceiling */
    double normuon_beta2;   /* NorMuon default variance EMA */
    double normuon_eps;     /* NorMuon / MuonIO epsilon */
} WuBuOptTunables;

static WuBuOptTunables g_opt_tunables = {
    1e-3, 1e-7, 4.0, 0.95, 1e-8
};

void wubu_opt_tunables_defaults(WuBuOptTunables *out)
{
    if (!out) return;
    out->ns_tol = 1e-3;
    out->ns_eps_floor = 1e-7;
    out->muon_mask_cap = 4.0;
    out->normuon_beta2 = 0.95;
    out->normuon_eps = 1e-8;
}

int wubu_opt_tunables_configure(const WuBuOptTunables *in)
{
    if (!in) return -1;
    if (!isfinite(in->ns_tol) || in->ns_tol <= 0.0 || in->ns_tol > 1.0) return -1;
    if (!isfinite(in->ns_eps_floor) || in->ns_eps_floor < 0.0 ||
        in->ns_eps_floor > 1e-3) return -1;
    if (!isfinite(in->muon_mask_cap) || in->muon_mask_cap < 1.0 ||
        in->muon_mask_cap > 1e6) return -1;
    if (!isfinite(in->normuon_beta2) || in->normuon_beta2 < 0.0 ||
        in->normuon_beta2 >= 1.0) return -1;
    if (!isfinite(in->normuon_eps) || in->normuon_eps <= 0.0 ||
        in->normuon_eps > 1.0) return -1;
    g_opt_tunables = *in;
    return 0;
}

/* Active runtime ISA: 0 scalar, 1 AVX2+FMA, 2 AVX-512F. */
static unsigned opt_runtime_isa(void)
{
    WuBuKernelIsa isa = wubu_kernel_active_isa();
    if (isa == WUBU_KERNEL_ISA_AVX512F) return 2u;
    if (isa == WUBU_KERNEL_ISA_AVX2) return 1u;
    return 0u;
}

/* ------------------------------------------------------------------------- */
/* Blocked scalar/SIMD reductions shared by the optimizer hot paths.         */
/* ------------------------------------------------------------------------- */

static double opt_sum_sq_scalar(const double *x, size_t d)
{
    double acc = 0.0;
    for (size_t i = 0; i < d; i++) acc += x[i] * x[i];
    return acc;
}

#if WUBU_OPT_X86_SIMD
WUBU_OPT_TARGET_AVX2
static double opt_sum_sq_avx2(const double *x, size_t d)
{
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= d; i += 8u) {
        __m256d v0 = _mm256_loadu_pd(x + i);
        __m256d v1 = _mm256_loadu_pd(x + i + 4u);
        acc0 = _mm256_fmadd_pd(v0, v0, acc0);
        acc1 = _mm256_fmadd_pd(v1, v1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4u <= d; i += 4u) {
        __m256d v = _mm256_loadu_pd(x + i);
        acc0 = _mm256_fmadd_pd(v, v, acc0);
    }
    double lane[4];
    _mm256_storeu_pd(lane, acc0);
    double acc = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (; i < d; i++) acc += x[i] * x[i];
    return acc;
}

WUBU_OPT_TARGET_AVX512
static double opt_sum_sq_avx512(const double *x, size_t d)
{
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    size_t i = 0u;
    for (; i + 16u <= d; i += 16u) {
        __m512d v0 = _mm512_loadu_pd(x + i);
        __m512d v1 = _mm512_loadu_pd(x + i + 8u);
        acc0 = _mm512_fmadd_pd(v0, v0, acc0);
        acc1 = _mm512_fmadd_pd(v1, v1, acc1);
    }
    acc0 = _mm512_add_pd(acc0, acc1);
    for (; i + 8u <= d; i += 8u) {
        __m512d v = _mm512_loadu_pd(x + i);
        acc0 = _mm512_fmadd_pd(v, v, acc0);
    }
    double lane[8];
    _mm512_storeu_pd(lane, acc0);
    double acc = 0.0;
    for (int k = 0; k < 8; k++) acc += lane[k];
    for (; i < d; i++) acc += x[i] * x[i];
    return acc;
}
#endif

/* ISA-dispatched sum of squares over one cache-resident block. */
static double opt_sum_sq(const double *x, size_t d)
{
    if (!x || d == 0u) return 0.0;
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
    if (isa == 2u) return opt_sum_sq_avx512(x, d);
    if (isa == 1u) return opt_sum_sq_avx2(x, d);
#endif
    return opt_sum_sq_scalar(x, d);
}

/* Blocked reduction keeps each partial sum in L1 and stays exactly additive
 * for the scalar oracle. */
static double opt_sum_sq_blocked(const double *x, size_t d)
{
    double total = 0.0;
    for (size_t off = 0u; off < d; off += WUBU_OPT_REDUCE_BLOCK) {
        size_t len = d - off;
        if (len > WUBU_OPT_REDUCE_BLOCK) len = WUBU_OPT_REDUCE_BLOCK;
        total += opt_sum_sq(x + off, len);
    }
    return total;
}

/* ISA-dispatched float-pair dot product accumulated in double. Used by the
 * blocked Newton-Schulz Gram accumulators and orthogonality residual scans. */
static double opt_dot_f64_scalar(const float *a, const float *b, size_t n)
{
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) acc += (double)a[i] * (double)b[i];
    return acc;
}

#if WUBU_OPT_X86_SIMD
WUBU_OPT_TARGET_AVX2
static double opt_dot_f64_avx2(const float *a, const float *b, size_t n)
{
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d b0 = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4u));
        __m256d b1 = _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4u));
        acc0 = _mm256_fmadd_pd(a0, b0, acc0);
        acc1 = _mm256_fmadd_pd(a1, b1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4u <= n; i += 4u) {
        __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d b0 = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        acc0 = _mm256_fmadd_pd(a0, b0, acc0);
    }
    double lane[4];
    _mm256_storeu_pd(lane, acc0);
    double acc = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (; i < n; i++) acc += (double)a[i] * (double)b[i];
    return acc;
}

WUBU_OPT_TARGET_AVX512
static double opt_dot_f64_avx512(const float *a, const float *b, size_t n)
{
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m512d a0 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
        __m512d b0 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
        __m512d a1 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 8u));
        __m512d b1 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 8u));
        acc0 = _mm512_fmadd_pd(a0, b0, acc0);
        acc1 = _mm512_fmadd_pd(a1, b1, acc1);
    }
    acc0 = _mm512_add_pd(acc0, acc1);
    for (; i + 8u <= n; i += 8u) {
        __m512d a0 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
        __m512d b0 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
        acc0 = _mm512_fmadd_pd(a0, b0, acc0);
    }
    double lane[8];
    _mm512_storeu_pd(lane, acc0);
    double acc = 0.0;
    for (int k = 0; k < 8; k++) acc += lane[k];
    for (; i < n; i++) acc += (double)a[i] * (double)b[i];
    return acc;
}
#endif

static double opt_dot_f64(const float *a, const float *b, size_t n)
{
    if (!a || !b || n == 0u) return 0.0;
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
    if (isa == 2u) return opt_dot_f64_avx512(a, b, n);
    if (isa == 1u) return opt_dot_f64_avx2(a, b, n);
#endif
    return opt_dot_f64_scalar(a, b, n);
}

/* Elementwise float row scaling with the exact rounding of
 * (float)((double)row[c] * scale), zeroing any non-finite result. The scalar
 * oracle matches the reference chain bit-for-bit; AVX2/AVX-512 variants issue
 * the identical IEEE double multiply before narrowing. */
static void opt_scaled_store_scalar(float *row, size_t n, double scale)
{
    for (size_t c = 0; c < n; c++) {
        double scaled = (double)row[c] * scale;
        row[c] = isfinite(scaled) ? (float)scaled : 0.0f;
    }
}

#if WUBU_OPT_X86_SIMD
WUBU_OPT_TARGET_AVX2
static void opt_scaled_store_avx2(float *row, size_t n, double scale)
{
    __m256d vs = _mm256_set1_pd(scale);
    __m256d vpos = _mm256_set1_pd(INFINITY);
    __m256d vneg = _mm256_set1_pd(-INFINITY);
    size_t c = 0u;
    for (; c + 4u <= n; c += 4u) {
        __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(row + c));
        __m256d s = _mm256_mul_pd(v, vs);
        __m256d ok = _mm256_and_pd(_mm256_cmp_pd(s, vpos, _CMP_LT_OQ),
                                   _mm256_cmp_pd(s, vneg, _CMP_GT_OQ));
        _mm_storeu_ps(row + c, _mm256_cvtpd_ps(_mm256_and_pd(s, ok)));
    }
    for (; c < n; c++) {
        double scaled = (double)row[c] * scale;
        row[c] = isfinite(scaled) ? (float)scaled : 0.0f;
    }
}

WUBU_OPT_TARGET_AVX512
static void opt_scaled_store_avx512(float *row, size_t n, double scale)
{
    __m512d vs = _mm512_set1_pd(scale);
    __m512d vpos = _mm512_set1_pd(INFINITY);
    __m512d vneg = _mm512_set1_pd(-INFINITY);
    size_t c = 0u;
    for (; c + 8u <= n; c += 8u) {
        __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(row + c));
        __m512d s = _mm512_mul_pd(v, vs);
        __mmask8 ok = (__mmask8)(_mm512_cmp_pd_mask(s, vpos, _CMP_LT_OQ) &
                                 _mm512_cmp_pd_mask(s, vneg, _CMP_GT_OQ));
        _mm256_storeu_ps(row + c, _mm512_cvtpd_ps(_mm512_maskz_mov_pd(ok, s)));
    }
    for (; c < n; c++) {
        double scaled = (double)row[c] * scale;
        row[c] = isfinite(scaled) ? (float)scaled : 0.0f;
    }
}
#endif

static void opt_scaled_store(float *row, size_t n, double scale)
{
    if (!row || n == 0u) return;
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
    if (isa == 2u) { opt_scaled_store_avx512(row, n, scale); return; }
    if (isa == 1u) { opt_scaled_store_avx2(row, n, scale); return; }
#endif
    opt_scaled_store_scalar(row, n, scale);
}

static void opt_scale_scalar(double *x, size_t d, double s)
{
    for (size_t i = 0; i < d; i++) x[i] *= s;
}

#if WUBU_OPT_X86_SIMD
WUBU_OPT_TARGET_AVX2
static void opt_scale_avx2(double *x, size_t d, double s)
{
    __m256d v = _mm256_set1_pd(s);
    size_t main = d & ~(size_t)3u;
    for (size_t i = 0u; i < main; i += 4u) {
        __m256d xv = _mm256_loadu_pd(x + i);
        _mm256_storeu_pd(x + i, _mm256_mul_pd(xv, v));
    }
    for (size_t i = main; i < d; i++) x[i] *= s;
}

WUBU_OPT_TARGET_AVX512
static void opt_scale_avx512(double *x, size_t d, double s)
{
    __m512d v = _mm512_set1_pd(s);
    size_t main = d & ~(size_t)7u;
    for (size_t i = 0u; i < main; i += 8u) {
        __m512d xv = _mm512_loadu_pd(x + i);
        _mm512_storeu_pd(x + i, _mm512_mul_pd(xv, v));
    }
    for (size_t i = main; i < d; i++) x[i] *= s;
}
#endif

static void opt_scale(double *x, size_t d, double s)
{
    if (!x || d == 0u || s == 1.0) return;
    if (s == 0.0) {
        memset(x, 0, d * sizeof(double));
        return;
    }
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
    if (isa == 2u) { opt_scale_avx512(x, d, s); return; }
    if (isa == 1u) { opt_scale_avx2(x, d, s); return; }
#endif
    opt_scale_scalar(x, d, s);
}

/* Fused tangent-clip scan: accumulates ||g||^2 and ||x||^2 in one blocked
 * pass over cache-resident tiles. AVX2 / AVX-512 kernels are selected at
 * runtime; the scalar loop below is the oracle used on tails and fallback. */
static void opt_scan_sq_pair_scalar(const double *g, const double *x, size_t d,
                                    double *out_g2, double *out_x2)
{
    double g2 = 0.0, x2 = 0.0;
    for (size_t i = 0; i < d; i++) {
        g2 += g[i] * g[i];
        x2 += x[i] * x[i];
    }
    *out_g2 = g2;
    *out_x2 = x2;
}

#if WUBU_OPT_X86_SIMD
WUBU_OPT_TARGET_AVX2
static void opt_scan_sq_pair_avx2(const double *g, const double *x, size_t d,
                                  double *out_g2, double *out_x2)
{
    __m256d g0 = _mm256_setzero_pd(), g1 = g0;
    __m256d x0 = g0, x1 = g0;
    size_t i = 0u;
    for (; i + 8u <= d; i += 8u) {
        __m256d gv0 = _mm256_loadu_pd(g + i);
        __m256d gv1 = _mm256_loadu_pd(g + i + 4u);
        __m256d xv0 = _mm256_loadu_pd(x + i);
        __m256d xv1 = _mm256_loadu_pd(x + i + 4u);
        g0 = _mm256_fmadd_pd(gv0, gv0, g0);
        g1 = _mm256_fmadd_pd(gv1, gv1, g1);
        x0 = _mm256_fmadd_pd(xv0, xv0, x0);
        x1 = _mm256_fmadd_pd(xv1, xv1, x1);
    }
    g0 = _mm256_add_pd(g0, g1);
    x0 = _mm256_add_pd(x0, x1);
    double gl[4], xl[4];
    _mm256_storeu_pd(gl, g0);
    _mm256_storeu_pd(xl, x0);
    double g2 = (gl[0] + gl[1]) + (gl[2] + gl[3]);
    double x2 = (xl[0] + xl[1]) + (xl[2] + xl[3]);
    for (; i < d; i++) {
        g2 += g[i] * g[i];
        x2 += x[i] * x[i];
    }
    *out_g2 = g2;
    *out_x2 = x2;
}

WUBU_OPT_TARGET_AVX512
static void opt_scan_sq_pair_avx512(const double *g, const double *x, size_t d,
                                    double *out_g2, double *out_x2)
{
    __m512d g0 = _mm512_setzero_pd(), g1 = g0;
    __m512d x0 = g0, x1 = g0;
    size_t i = 0u;
    for (; i + 16u <= d; i += 16u) {
        __m512d gv0 = _mm512_loadu_pd(g + i);
        __m512d gv1 = _mm512_loadu_pd(g + i + 8u);
        __m512d xv0 = _mm512_loadu_pd(x + i);
        __m512d xv1 = _mm512_loadu_pd(x + i + 8u);
        g0 = _mm512_fmadd_pd(gv0, gv0, g0);
        g1 = _mm512_fmadd_pd(gv1, gv1, g1);
        x0 = _mm512_fmadd_pd(xv0, xv0, x0);
        x1 = _mm512_fmadd_pd(xv1, xv1, x1);
    }
    g0 = _mm512_add_pd(g0, g1);
    x0 = _mm512_add_pd(x0, x1);
    double gl[8], xl[8];
    _mm512_storeu_pd(gl, g0);
    _mm512_storeu_pd(xl, x0);
    double g2 = 0.0, x2 = 0.0;
    for (int k = 0; k < 8; k++) { g2 += gl[k]; x2 += xl[k]; }
    for (; i < d; i++) {
        g2 += g[i] * g[i];
        x2 += x[i] * x[i];
    }
    *out_g2 = g2;
    *out_x2 = x2;
}
#endif

static bool opt_scan_sq_pair(const double *g, const double *x, size_t d,
                             double *out_g2, double *out_x2)
{
    double g2 = 0.0, x2 = 0.0;
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
#endif
    for (size_t off = 0u; off < d; off += WUBU_OPT_REDUCE_BLOCK) {
        size_t len = d - off;
        if (len > WUBU_OPT_REDUCE_BLOCK) len = WUBU_OPT_REDUCE_BLOCK;
        double bg = 0.0, bx = 0.0;
#if WUBU_OPT_X86_SIMD
        if (isa == 2u) opt_scan_sq_pair_avx512(g + off, x + off, len, &bg, &bx);
        else if (isa == 1u) opt_scan_sq_pair_avx2(g + off, x + off, len, &bg, &bx);
        else opt_scan_sq_pair_scalar(g + off, x + off, len, &bg, &bx);
#else
        opt_scan_sq_pair_scalar(g + off, x + off, len, &bg, &bx);
#endif
        g2 += bg;
        x2 += bx;
    }
    if (!isfinite(g2) || !isfinite(x2)) return false;
    *out_g2 = g2;
    *out_x2 = x2;
    return true;
}

/* Fused tangent clip + update apply kernel. AVX2 / AVX-512 variants perform
 * g <- scale * g and (optionally) param -= lr * g in one cache-resident pass,
 * removing the separate scaling pass; scalar tail is the exact oracle. */
#if WUBU_OPT_X86_SIMD
WUBU_OPT_TARGET_AVX2
static void opt_hclip_apply_avx2(double *param, double *g, size_t d,
                                 double scale, double lr)
{
    __m256d vs = _mm256_set1_pd(scale);
    __m256d vl = _mm256_set1_pd(lr);
    size_t i = 0u;
    if (param) {
        for (; i + 4u <= d; i += 4u) {
            __m256d gv = _mm256_mul_pd(_mm256_loadu_pd(g + i), vs);
            _mm256_storeu_pd(g + i, gv);
            __m256d pv = _mm256_loadu_pd(param + i);
            _mm256_storeu_pd(param + i, _mm256_sub_pd(pv, _mm256_mul_pd(vl, gv)));
        }
        for (; i < d; i++) {
            double v = g[i] * scale;
            g[i] = v;
            param[i] -= lr * v;
        }
    } else {
        for (; i + 4u <= d; i += 4u) {
            __m256d gv = _mm256_mul_pd(_mm256_loadu_pd(g + i), vs);
            _mm256_storeu_pd(g + i, gv);
        }
        for (; i < d; i++) g[i] *= scale;
    }
}

WUBU_OPT_TARGET_AVX512
static void opt_hclip_apply_avx512(double *param, double *g, size_t d,
                                   double scale, double lr)
{
    __m512d vs = _mm512_set1_pd(scale);
    __m512d vl = _mm512_set1_pd(lr);
    size_t i = 0u;
    if (param) {
        for (; i + 8u <= d; i += 8u) {
            __m512d gv = _mm512_mul_pd(_mm512_loadu_pd(g + i), vs);
            _mm512_storeu_pd(g + i, gv);
            __m512d pv = _mm512_loadu_pd(param + i);
            _mm512_storeu_pd(param + i, _mm512_sub_pd(pv, _mm512_mul_pd(vl, gv)));
        }
        for (; i < d; i++) {
            double v = g[i] * scale;
            g[i] = v;
            param[i] -= lr * v;
        }
    } else {
        for (; i + 8u <= d; i += 8u) {
            __m512d gv = _mm512_mul_pd(_mm512_loadu_pd(g + i), vs);
            _mm512_storeu_pd(g + i, gv);
        }
        for (; i < d; i++) g[i] *= scale;
    }
}
#endif

static void opt_hclip_apply(double *param, double *g, size_t d, double scale, double lr)
{
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
#endif
    for (size_t off = 0u; off < d; off += WUBU_OPT_REDUCE_BLOCK) {
        size_t len = d - off;
        if (len > WUBU_OPT_REDUCE_BLOCK) len = WUBU_OPT_REDUCE_BLOCK;
        double *gblk = g + off;
        double *pblk = param ? (param + off) : NULL;
#if WUBU_OPT_X86_SIMD
        if (isa == 2u) { opt_hclip_apply_avx512(pblk, gblk, len, scale, lr); continue; }
        if (isa == 1u) { opt_hclip_apply_avx2(pblk, gblk, len, scale, lr); continue; }
#endif
        for (size_t i = 0; i < len; i++) {
            double v = gblk[i] * scale;
            gblk[i] = v;
            if (pblk) pblk[i] -= lr * v;
        }
    }
}

/* Saturating integer winding add: keeps long extreme-scale gradient
 * accumulations well-defined (no signed-overflow UB) while preserving the
 * exact integer winding for every realistic step count. */
static int64_t opt_sat_add_i64(int64_t a, int64_t b)
{
    if (b > 0 && a > INT64_MAX - b) return INT64_MAX;
    if (b < 0 && a < INT64_MIN - b) return INT64_MIN;
    return a + b;
}

/* Holomorphic winding decomposition g = q * 2*pi + r. Hot-path callers
 * consume these values through the AVX2 / AVX-512 blocked clip and fused
 * update kernels (opt_scan_sq_pair / opt_hclip_apply) below. */
void wubu_holo_decompose(double g, int64_t *out_q, double *out_r)
{
    int64_t q = 0;
    double  r = 0.0;
    if (isfinite(g) && fabs(g) < k_holo_max_q * WUBU_2PI) {
        double qf = floor((g + WUBU_PI) / WUBU_2PI);
        if (qf >= -k_holo_max_q && qf <= k_holo_max_q) {
            q = (int64_t)qf;
            /* fmod stays exact for huge magnitudes, where a single
             * subtract of q*2*pi would leave the remainder far outside the
             * (-pi, pi] corridor. */
            r = fmod(g, WUBU_2PI);
            if (r > WUBU_PI) r -= WUBU_2PI;
            else if (r <= -WUBU_PI) r += WUBU_2PI;
            /* Keep the integer winding consistent with the wrapped remainder. */
            double rebuilt = (double)q * WUBU_2PI + r;
            if (rebuilt > g + WUBU_PI) q -= 1;
            else if (rebuilt < g - WUBU_PI) q += 1;
            if (!isfinite(r)) {
                q = 0;
                r = 0.0;
            }
        }
    }
    if (out_q) *out_q = q;
    if (out_r) *out_r = r;
}

void wubu_holo_zero(WuBuHoloGrad *acc, size_t n)
{
    if (!acc || n == 0) return;
    memset(acc, 0, n * sizeof(WuBuHoloGrad));
}

void wubu_holo_add(WuBuHoloGrad *acc, double g)
{
    if (!acc) return;
    int64_t dq = 0;
    double  dr = 0.0;
    wubu_holo_decompose(g, &dq, &dr);
    acc->q = opt_sat_add_i64(acc->q, dq);
    /* Compensated two-sum keeps low-order residual bits from the addition. */
    double sum  = acc->r + dr;
    double comp = (fabs(acc->r) >= fabs(dr))
        ? ((acc->r - sum) + dr)
        : ((dr - sum) + acc->r);
    sum += comp;
    if (!isfinite(sum)) {
        acc->r = 0.0;
        return;
    }
    /* Re-wrap remainder into (-pi, pi] while conserving q*2*pi + r. */
    if (sum > WUBU_PI || sum <= -WUBU_PI) {
        int64_t carry = 0;
        double  rem   = 0.0;
        wubu_holo_decompose(sum, &carry, &rem);
        acc->q = opt_sat_add_i64(acc->q, carry);
        acc->r  = rem;
    } else {
        acc->r = sum;
    }
}

/* Exact reconstruction q * 2*pi + r; consumed by the AVX2 / AVX-512 guarded
 * fused reconstruction/tangent-clip reduction path. */
double wubu_holo_reconstruct(const WuBuHoloGrad *acc)
{
    if (!acc || !isfinite(acc->r)) return 0.0;
    double value = fma((double)acc->q, WUBU_2PI, acc->r);
    return isfinite(value) ? value : 0.0;
}

/* Compensated fixed-point accumulator. The integer winding `q` is exact, the
 * bounded remainder `r` lives in (-pi, pi], and `comp` carries the low-order
 * residual bits from every addition (Neumaier compensated summation) so long
 * gradient accumulation runs do not lose precision. Callers own all storage. */
typedef struct {
    int64_t q;
    double  r;
    double  comp;
} WuBuHoloFixedAccum;

void wubu_holo_fixed_zero(WuBuHoloFixedAccum *acc, size_t n)
{
    if (!acc || n == 0u) return;
    memset(acc, 0, n * sizeof(WuBuHoloFixedAccum));
}

void wubu_holo_fixed_add(WuBuHoloFixedAccum *acc, double g)
{
    if (!acc) return;
    if (!isfinite(acc->r)) acc->r = 0.0;
    if (!isfinite(acc->comp)) acc->comp = 0.0;
    int64_t dq = 0;
    double  dr = 0.0;
    wubu_holo_decompose(g, &dq, &dr);
    acc->q = opt_sat_add_i64(acc->q, dq);
    /* Neumaier compensated add of the incoming remainder into (r, comp). */
    double s = acc->r + dr;
    double c = (fabs(acc->r) >= fabs(dr))
        ? ((acc->r - s) + dr)
        : ((dr - s) + acc->r);
    acc->comp += c;
    acc->r = s;
    double total = acc->r + acc->comp;
    if (!isfinite(total)) {
        acc->r = 0.0;
        acc->comp = 0.0;
        return;
    }
    if (total > WUBU_PI || total <= -WUBU_PI) {
        int64_t carry = 0;
        double rem = 0.0;
        wubu_holo_decompose(total, &carry, &rem);
        acc->q = opt_sat_add_i64(acc->q, carry);
        /* Residual bits left behind by the wrap are preserved in comp. */
        acc->comp = total - ((double)carry * WUBU_2PI + rem);
        acc->r = rem;
    } else {
        /* TwoSum residual of r + comp keeps the low-order bits. */
        acc->comp = (acc->r - total) + acc->comp;
        acc->r = total;
    }
    if (!isfinite(acc->r) || !isfinite(acc->comp)) {
        acc->r = 0.0;
        acc->comp = 0.0;
    }
}

double wubu_holo_fixed_reconstruct(const WuBuHoloFixedAccum *acc)
{
    if (!acc || !isfinite(acc->r)) return 0.0;
    double base = fma((double)acc->q, WUBU_2PI, acc->r);
    double value = base + (isfinite(acc->comp) ? acc->comp : 0.0);
    return isfinite(value) ? value : 0.0;
}

/* Finite norm clamp + Euclidean/riemannian scale in one pass.
 * Uses the blocked AVX2 / AVX-512 opt_scan_sq_pair reduction (scalar oracle
 * retained) so the Euclidean and conformal norms share a single tiled read of
 * the 64-byte-aligned gradient and point buffers.
 * Returns the pre-clip Riemannian norm, or 0.0 after zeroing a malformed gradient. */
double wubu_hclip_tangent(double c, const double *x, double *euc_grad, size_t d, double max_riem_norm)
{
    if (!euc_grad || d == 0u) return 0.0;
    if (!isfinite(c) || !isfinite(max_riem_norm) || max_riem_norm < 0.0) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    if (!x) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double g_norm2 = 0.0, x_norm2 = 0.0;
    if (!opt_scan_sq_pair(euc_grad, x, d, &g_norm2, &x_norm2)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double denom = 1.0 - c * x_norm2;
    if (denom < 1e-12) denom = 1e-12;
    double lam = 2.0 / denom;
    if (!isfinite(lam) || lam <= 0.0) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    if (!isfinite(g_norm2)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double g_euc_norm = sqrt(g_norm2);
    /* Since ||g_R||_x = ||g_E||_E / lam. */
    double riem_norm = g_euc_norm / lam;
    if (!isfinite(riem_norm)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    if (riem_norm > max_riem_norm) {
        double scale = (riem_norm > 1e-12) ? (max_riem_norm / riem_norm) : 0.0;
        opt_scale(euc_grad, d, scale);
    }
    return riem_norm;
}

/* Fused tangent clip + parameter update. The conformal factor and Euclidean
 * norm are computed once, then the scaled gradient is folded straight into
 * `param[i] -= lr * clip(grad)[i]` in a single cache-resident pass (blocked
 * AVX2 / AVX-512 kernel with scalar oracle) so the optimizer step does not
 * re-read the tangent norm. Returns the pre-clip Riemannian norm (0.0 when
 * inputs are malformed and the gradient is zeroed). */
double wubu_hclip_apply_update(double *param, const double *x, double *euc_grad,
                               size_t d, double c, double max_riem_norm, double lr)
{
    if (!euc_grad || d == 0u) return 0.0;
    if (!isfinite(lr) || !isfinite(c) || !isfinite(max_riem_norm) || max_riem_norm < 0.0 || !x) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double g_norm2 = 0.0, x_norm2 = 0.0;
    if (!opt_scan_sq_pair(euc_grad, x, d, &g_norm2, &x_norm2)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double denom = 1.0 - c * x_norm2;
    if (denom < 1e-12) denom = 1e-12;
    double lam = 2.0 / denom;
    if (!isfinite(lam) || lam <= 0.0 || !isfinite(g_norm2)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double riem_norm = sqrt(g_norm2) / lam;
    if (!isfinite(riem_norm)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double scale = 1.0;
    if (riem_norm > max_riem_norm)
        scale = (riem_norm > 1e-12) ? (max_riem_norm / riem_norm) : 0.0;
    opt_hclip_apply(param, euc_grad, d, scale, lr);
    return riem_norm;
}

/* Vectorized linear ramp kernel used to sample warmup segments. The AVX2 /
 * AVX-512 paths fill 64-byte-aligned tiled output buffers; opt_lr_ramp_scalar
 * is the exact oracle used for tails and non-x86 fallback. */
static void opt_lr_ramp_scalar(double *out, size_t n, double start, double inc)
{
    for (size_t i = 0; i < n; i++) out[i] = start + inc * (double)i;
}

#if WUBU_OPT_X86_SIMD
WUBU_OPT_TARGET_AVX2
static void opt_lr_ramp_avx2(double *out, size_t n, double start, double inc)
{
    __m256d base = _mm256_setr_pd(start, start + inc, start + 2.0 * inc, start + 3.0 * inc);
    __m256d step4 = _mm256_set1_pd(4.0 * inc);
    __m256d step8 = _mm256_set1_pd(8.0 * inc);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_pd(out + i, base);
        _mm256_storeu_pd(out + i + 4u, _mm256_add_pd(base, step4));
        base = _mm256_add_pd(base, step8);
    }
    for (; i < n; i++) out[i] = start + inc * (double)i;
}

WUBU_OPT_TARGET_AVX512
static void opt_lr_ramp_avx512(double *out, size_t n, double start, double inc)
{
    __m512d base = _mm512_setr_pd(start, start + inc, start + 2.0 * inc, start + 3.0 * inc,
                                  start + 4.0 * inc, start + 5.0 * inc, start + 6.0 * inc,
                                  start + 7.0 * inc);
    __m512d step8 = _mm512_set1_pd(8.0 * inc);
    __m512d step16 = _mm512_set1_pd(16.0 * inc);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_pd(out + i, base);
        _mm512_storeu_pd(out + i + 8u, _mm512_add_pd(base, step8));
        base = _mm512_add_pd(base, step16);
    }
    for (; i < n; i++) out[i] = start + inc * (double)i;
}
#endif

static void opt_lr_warmup_ramp(double *out, size_t n, double lr_max)
{
    if (!out || n == 0u) return;
    double inc = lr_max / (double)n;
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
    if (isa == 2u) { opt_lr_ramp_avx512(out, n, inc, inc); return; }
    if (isa == 1u) { opt_lr_ramp_avx2(out, n, inc, inc); return; }
#endif
    opt_lr_ramp_scalar(out, n, inc, inc);
}

/* Linear warmup + cosine annealing LR schedule (wubu_lr_schedule.c).
 * The warmup segment is also sampled in bulk by the runtime-dispatched AVX2 /
 * AVX-512 ramp kernel into 64-byte-aligned tiled buffers, with a scalar
 * oracle for tails; cosine decay stays exact per-step math. */
double wubu_lr_warmup_cosine(int step, int warmup_steps, int total_steps, double lr_max, double lr_min)
{
    if (!isfinite(lr_max) || !isfinite(lr_min)) return 0.0;
    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;
    if (warmup_steps < 0) warmup_steps = 0;
    if (warmup_steps > total_steps) warmup_steps = total_steps;
    if (warmup_steps > 0 && step < warmup_steps) {
        return lr_max * ((double)step + 1.0) / (double)warmup_steps;
    }
    int decay_steps = total_steps - warmup_steps;
    if (decay_steps <= 0) return lr_max;
    double progress = (double)(step - warmup_steps) / (double)decay_steps;
    if (progress < 0.0) progress = 0.0;
    if (progress > 1.0) progress = 1.0;
    double value = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
    return isfinite(value) ? value : lr_min;
}

/* Warmup-Stable-Decay schedule. Its warmup ramp shares the runtime-dispatched
 * AVX2 / AVX-512 tiled ramp kernel with the cosine schedule; the decay tail
 * is evaluated with the exact scalar oracle so boundary continuity holds. */
double wubu_lr_wsd(int step, int total_steps,
                   double warmup_frac, double decay_frac,
                   double lr_max, double min_lr_ratio,
                   bool anneal_only)
{
    if (!isfinite(lr_max) || !isfinite(min_lr_ratio)) return 0.0;
    if (!isfinite(warmup_frac)) warmup_frac = 0.0;
    if (!isfinite(decay_frac))  decay_frac  = 0.0;
    if (min_lr_ratio < 0.0) min_lr_ratio = 0.0;
    if (min_lr_ratio > 1.0) min_lr_ratio = 1.0;
    double lr_min = lr_max * min_lr_ratio;

    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;

    if (anneal_only) {
        double progress = (total_steps > 1) ? ((double)step / (double)(total_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double value = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
        return isfinite(value) ? value : lr_min;
    }

    if (warmup_frac < 0.0) warmup_frac = 0.0;
    if (warmup_frac > 1.0) warmup_frac = 1.0;
    if (decay_frac  < 0.0) decay_frac  = 0.0;
    if (decay_frac  > 1.0) decay_frac  = 1.0;

    int w_steps = (warmup_frac > 0.0) ? (int)floor(warmup_frac * (double)total_steps + 0.5) : 0;
    if (w_steps > total_steps) w_steps = total_steps;

    int d_steps = (decay_frac > 0.0) ? (int)floor(decay_frac * (double)total_steps + 0.5) : 0;
    if (d_steps > total_steps - w_steps) d_steps = total_steps - w_steps;
    /* A single-step decay would jump lr_max -> lr_min across one boundary;
     * widen it to two steps when the budget allows so the contract stays
     * continuous at every phase boundary. */
    if (d_steps == 1 && total_steps - w_steps >= 2) d_steps = 2;

    if (w_steps > 0 && step < w_steps) {
        return lr_max * ((double)step + 1.0) / (double)w_steps;
    }

    int decay_start = total_steps - d_steps;
    if (d_steps > 0 && step >= decay_start) {
        double progress = (d_steps > 1) ? ((double)(step - decay_start) / (double)(d_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double value = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
        return isfinite(value) ? value : lr_min;
    }

    return lr_max;
}

double wubu_lr_one_minus_sqrt(int step, int total_steps,
                              double warmup_frac, double decay_frac,
                              double lr_max, double min_lr_ratio,
                              bool anneal_only)
{
    if (!isfinite(lr_max) || !isfinite(min_lr_ratio)) return 0.0;
    if (!isfinite(warmup_frac)) warmup_frac = 0.0;
    if (!isfinite(decay_frac))  decay_frac  = 0.0;
    if (min_lr_ratio < 0.0) min_lr_ratio = 0.0;
    if (min_lr_ratio > 1.0) min_lr_ratio = 1.0;
    double lr_min = lr_max * min_lr_ratio;

    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;

    if (anneal_only) {
        double progress = (total_steps > 1) ? ((double)step / (double)(total_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double factor = 1.0 - sqrt(progress);
        double value = lr_min + (lr_max - lr_min) * factor;
        return isfinite(value) ? value : lr_min;
    }

    if (warmup_frac < 0.0) warmup_frac = 0.0;
    if (warmup_frac > 1.0) warmup_frac = 1.0;
    if (decay_frac  < 0.0) decay_frac  = 0.0;
    if (decay_frac  > 1.0) decay_frac  = 1.0;

    int w_steps = (warmup_frac > 0.0) ? (int)floor(warmup_frac * (double)total_steps + 0.5) : 0;
    if (w_steps > total_steps) w_steps = total_steps;

    int d_steps = (decay_frac > 0.0) ? (int)floor(decay_frac * (double)total_steps + 0.5) : 0;
    if (d_steps > total_steps - w_steps) d_steps = total_steps - w_steps;
    /* A single-step decay would jump lr_max -> lr_min across one boundary;
     * widen it to two steps when the budget allows so the contract stays
     * continuous at every phase boundary. */
    if (d_steps == 1 && total_steps - w_steps >= 2) d_steps = 2;

    if (w_steps > 0 && step < w_steps) {
        return lr_max * ((double)step + 1.0) / (double)w_steps;
    }

    int decay_start = total_steps - d_steps;
    if (d_steps > 0 && step >= decay_start) {
        double progress = (d_steps > 1) ? ((double)(step - decay_start) / (double)(d_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double factor = 1.0 - sqrt(progress);
        double value = lr_min + (lr_max - lr_min) * factor;
        return isfinite(value) ? value : lr_min;
    }

    return lr_max;
}

/* ------------------------------------------------------------------------- */
/* Per-parameter-group schedule composition with curvature scaling.           */
/* ------------------------------------------------------------------------- */

/* One parameter group's schedule + curvature description. All scalars are
 * caller supplied (config/CLI/measurement); nothing is compiled in. */
typedef struct {
    double lr_max;
    double min_lr_ratio;   /* lr_min = lr_max * min_lr_ratio */
    double warmup_frac;
    double decay_frac;
    double curvature;      /* measured group curvature (>= 0) */
    double curvature_ref;  /* reference curvature (> 0), e.g. global median */
    double curvature_power;/* exponent on the curvature ratio, (0, 1] */
    double min_scale;      /* floor applied to the curvature multiplier */
    double max_scale;      /* ceiling applied to the curvature multiplier */
    bool   anneal_only;
    bool   use_wsd;        /* true: WSD, false: warmup+cosine */
} WuBuGroupSchedule;

void wubu_group_schedule_default(WuBuGroupSchedule *s, double lr_max, double min_lr_ratio)
{
    if (!s) return;
    memset(s, 0, sizeof(*s));
    s->lr_max = isfinite(lr_max) ? lr_max : 0.0;
    s->min_lr_ratio = (isfinite(min_lr_ratio) && min_lr_ratio >= 0.0) ? min_lr_ratio : 0.0;
    if (s->min_lr_ratio > 1.0) s->min_lr_ratio = 1.0;
    s->curvature = 0.0;
    s->curvature_ref = 1.0;
    s->curvature_power = 0.5;
    s->min_scale = 0.1;
    s->max_scale = 1.0;
    s->use_wsd = false;
}

/* Curvature-aware multiplier: scale = clamp((ref / (ref + curvature))^power).
 * Higher curvature tightens the learning rate, zero curvature leaves it at
 * the ceiling, and the clamps keep a noisy estimate from collapsing a group. */
double wubu_curvature_scale(double curvature, double curvature_ref, double power,
                                  double min_scale, double max_scale)
{
    if (!isfinite(curvature) || curvature < 0.0) curvature = 0.0;
    if (!isfinite(curvature_ref) || curvature_ref <= 0.0) curvature_ref = 1.0;
    if (!isfinite(power) || power <= 0.0) power = 0.5;
    if (!isfinite(min_scale) || min_scale <= 0.0) min_scale = 0.1;
    if (!isfinite(max_scale) || max_scale < min_scale) max_scale = 1.0;
    double ratio = curvature_ref / (curvature_ref + curvature);
    double s = pow(ratio, power);
    if (!isfinite(s)) s = 1.0;
    if (s < min_scale) s = min_scale;
    if (s > max_scale) s = max_scale;
    return s;
}

/* Compose one group's base schedule (WSD or warmup+cosine) with its
 * curvature multiplier. */
double wubu_lr_group_compose(const WuBuGroupSchedule *s, int step, int total_steps)
{
    if (!s) return 0.0;
    double base;
    if (s->use_wsd) {
        base = wubu_lr_wsd(step, total_steps, s->warmup_frac, s->decay_frac,
                           s->lr_max, s->min_lr_ratio, s->anneal_only);
    } else {
        int warm = 0;
        if (total_steps > 0 && isfinite(s->warmup_frac) && s->warmup_frac > 0.0) {
            double f = s->warmup_frac;
            if (f > 1.0) f = 1.0;
            warm = (int)floor(f * (double)total_steps + 0.5);
        }
        double lr_min = s->lr_max * s->min_lr_ratio;
        base = wubu_lr_warmup_cosine(step, warm, total_steps, s->lr_max, lr_min);
    }
    double cs = wubu_curvature_scale(s->curvature, s->curvature_ref, s->curvature_power,
                                    s->min_scale, s->max_scale);
    double out = base * cs;
    return isfinite(out) ? out : 0.0;
}

/* Compose a whole vector of parameter groups for one optimizer step. */
int wubu_lr_groups_compose(const WuBuGroupSchedule *groups, size_t n_groups,
                                 int step, int total_steps, double *out_lrs)
{
    if (n_groups == 0u) return 0;
    if (!groups || !out_lrs) return -1;
    for (size_t g = 0u; g < n_groups; g++)
        out_lrs[g] = wubu_lr_group_compose(&groups[g], step, total_steps);
    return 0;
}

void wubu_zclip_init(WuBuZClipState *st, double z_thresh, double alpha)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->z_thresh = isfinite(z_thresh) ? z_thresh : 0.0;
    st->alpha    = (isfinite(alpha) && alpha > 0.0 && alpha < 1.0) ? alpha : 0.97;
}

/* Blocked AVX2 / AVX-512 norm reduction feeding ZClip from 64-byte-aligned
 * tiled gradient buffers (scalar fallback retained). */
static double opt_zclip_grad_norm(const double *grad, size_t n)
{
    if (!grad || n == 0u) return 0.0;
    double n2 = opt_sum_sq_blocked(grad, n);
    if (!isfinite(n2) || n2 <= 0.0) return 0.0;
    return sqrt(n2);
}

/* Observe current global gradient norm and return multiplicative clip scale
 * in (0, 1]. The norm is reduced by the blocked AVX2 / AVX-512 kernel over
 * 64-byte-aligned tiled buffers (opt_zclip_grad_norm); the EMA scale contract
 * itself is scalar. */
double wubu_zclip_scale(WuBuZClipState *st, double gnorm)
{
    if (!st || !isfinite(st->z_thresh) || !(st->z_thresh > 0.0) ||
        !(gnorm > 0.0) || !isfinite(gnorm)) return 1.0;
    if (!isfinite(st->alpha) || st->alpha <= 0.0 || st->alpha >= 1.0) st->alpha = 0.97;
    if (!isfinite(st->ema_mean) || !isfinite(st->ema_var) || st->ema_var < 0.0) {
        st->ema_mean = 0.0;
        st->ema_var  = 0.0;
        st->steps    = 0u;
    }
    if (st->steps == 0u) {
        st->ema_mean = gnorm;
        st->ema_var  = 0.0;
        st->steps    = 1u;
        return 1.0;
    }
    double scale = 1.0;
    double var_floor = 1e-12;
    double std   = sqrt(st->ema_var > var_floor ? st->ema_var : var_floor);
    double cap   = st->ema_mean + st->z_thresh * std;
    if (st->steps >= 5u && gnorm > cap && cap > 1e-9) {
        scale = cap / gnorm;
        if (!isfinite(scale) || scale < 0.0) scale = 0.0;
        if (scale > 1.0) scale = 1.0;
        st->clipped_steps++;
    }
    double eff = gnorm * scale;
    double a   = st->alpha;
    double diff = eff - st->ema_mean;
    st->ema_mean = a * st->ema_mean + (1.0 - a) * eff;
    st->ema_var  = a * st->ema_var  + (1.0 - a) * diff * diff;
    if (!isfinite(st->ema_mean) || !isfinite(st->ema_var) || st->ema_var < 0.0) {
        st->ema_mean = eff;
        st->ema_var  = 0.0;
    }
    st->steps++;
    return scale;
}

/* ------------------------------------------------------------------------- */
/* Curvature-aware, layer-norm-normalized ZClip.                             */
/* ------------------------------------------------------------------------- */

/* Per-group ZClip statistics. The EMA tracks the layer-normalized gradient
 * norm (grad_norm / layer_rms) so groups whose parameter RMS differs by orders
 * of magnitude share one comparable threshold. */
typedef struct {
    double   ema_norm;
    double   ema_var;
    double   ema_curv;
    uint64_t steps;
    uint64_t clipped_steps;
} WuBuZClipGroup;

/* Caller-owned state: `groups` must point at n_groups zeroed entries. */
typedef struct {
    double          z_thresh;
    double          alpha;
    double          curvature_beta;   /* EMA weight for curvature, (0, 1] */
    double          curvature_power;  /* exponent tightening the threshold */
    double          min_scale;        /* floor on the curvature multiplier */
    double          max_scale;        /* ceiling on the curvature multiplier */
    WuBuZClipGroup *groups;
    size_t          n_groups;
    uint64_t        steps;
    uint64_t        clipped_steps;
} WuBuZClipGrouped;

void wubu_zclip_grouped_init(WuBuZClipGrouped *st, WuBuZClipGroup *groups,
                             size_t n_groups, double z_thresh, double alpha,
                             double curvature_beta, double curvature_power)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    if (groups && n_groups > 0u) memset(groups, 0, n_groups * sizeof(*groups));
    st->groups = groups;
    st->n_groups = groups ? n_groups : 0u;
    st->z_thresh = isfinite(z_thresh) ? z_thresh : 0.0;
    st->alpha = (isfinite(alpha) && alpha > 0.0 && alpha < 1.0) ? alpha : 0.97;
    st->curvature_beta = (isfinite(curvature_beta) && curvature_beta > 0.0 && curvature_beta <= 1.0)
        ? curvature_beta : 0.95;
    st->curvature_power = (isfinite(curvature_power) && curvature_power > 0.0)
        ? curvature_power : 0.5;
    st->min_scale = 0.1;
    st->max_scale = 1.0;
}

/* Observe one parameter group's gradient norm, parameter RMS (layer norm
 * scale) and measured curvature. Returns a multiplicative clip scale in
 * [0, 1]; returns 1.0 for malformed input or the first four observations. */
double wubu_zclip_grouped_scale(WuBuZClipGrouped *st, size_t group,
                                double grad_norm, double layer_rms, double curvature)
{
    if (!st || !st->groups || group >= st->n_groups) return 1.0;
    if (!isfinite(st->z_thresh) || !(st->z_thresh > 0.0) ||
        !(grad_norm > 0.0) || !isfinite(grad_norm)) return 1.0;
    if (!isfinite(st->alpha) || st->alpha <= 0.0 || st->alpha >= 1.0) st->alpha = 0.97;
    if (!isfinite(st->curvature_beta) || st->curvature_beta <= 0.0 || st->curvature_beta > 1.0)
        st->curvature_beta = 0.95;

    WuBuZClipGroup *g = &st->groups[group];
    if (!isfinite(g->ema_norm) || !isfinite(g->ema_var) || g->ema_var < 0.0 ||
        !isfinite(g->ema_curv) || g->ema_curv < 0.0) {
        memset(g, 0, sizeof(*g));
    }

    /* Layer-norm normalization makes the threshold scale-free across groups. */
    double lscale = (isfinite(layer_rms) && layer_rms > 1e-12) ? layer_rms : 1.0;
    double norm = grad_norm / lscale;
    if (!isfinite(norm) || norm <= 0.0) return 1.0;

    if (isfinite(curvature) && curvature > 0.0) {
        double beta = st->curvature_beta;
        g->ema_curv = (g->steps == 0u) ? curvature
                                       : beta * g->ema_curv + (1.0 - beta) * curvature;
        if (!isfinite(g->ema_curv) || g->ema_curv < 0.0) g->ema_curv = curvature;
    }

    if (g->steps == 0u) {
        g->ema_norm = norm;
        g->ema_var = 0.0;
        g->steps = 1u;
        st->steps++;
        return 1.0;
    }

    double curv_factor = 1.0;
    double min_scale = isfinite(st->min_scale) && st->min_scale > 0.0 ? st->min_scale : 0.1;
    double max_scale = isfinite(st->max_scale) && st->max_scale >= min_scale ? st->max_scale : 1.0;
    if (g->ema_curv > 0.0 && st->curvature_power > 0.0) {
        curv_factor = pow(1.0 / (1.0 + st->curvature_power * g->ema_curv),
                          st->curvature_power);
        if (!isfinite(curv_factor)) curv_factor = 1.0;
        if (curv_factor < min_scale) curv_factor = min_scale;
        if (curv_factor > max_scale) curv_factor = max_scale;
    }

    double scale = 1.0;
    double var_floor = 1e-12;
    double std = sqrt(g->ema_var > var_floor ? g->ema_var : var_floor);
    double cap = g->ema_norm + st->z_thresh * curv_factor * std;
    if (g->steps >= 5u && norm > cap && cap > 1e-9) {
        scale = cap / norm;
        if (!isfinite(scale) || scale < 0.0) scale = 0.0;
        if (scale > 1.0) scale = 1.0;
        g->clipped_steps++;
        st->clipped_steps++;
    }
    double eff = norm * scale;
    double a = st->alpha;
    double diff = eff - g->ema_norm;
    g->ema_norm = a * g->ema_norm + (1.0 - a) * eff;
    g->ema_var = a * g->ema_var + (1.0 - a) * diff * diff;
    if (!isfinite(g->ema_norm) || !isfinite(g->ema_var) || g->ema_var < 0.0) {
        g->ema_norm = eff;
        g->ema_var = 0.0;
    }
    g->steps++;
    st->steps++;
    return scale;
}

/* Shared Newton-Schulz core: runs at most `steps` quintic iterations on G,
 * measuring ||X X^T - I||_F / sqrt(m) after every iteration and exiting as
 * soon as the residual is below `tol`. If an update loses finiteness the whole
 * sequence restarts from the normalized input using the canonical quintic
 * coefficients (single fallback). Returns 0 on success, -1 on allocation or
 * argument errors. `out_iters` (optional) receives the number of applied
 * updates; `out_residual` (optional) the final orthogonality residual. */
/* Scratch floats required by the convergent Newton-Schulz core. Callers that
 * want to avoid per-call allocation pass a buffer of at least this length to
 * wubu_newton_schulz5_converge_scratch(); 0 signals an invalid shape. */
size_t wubu_ns_scratch_floats(size_t rows, size_t cols)
{
    if (rows == 0u || cols == 0u || rows > SIZE_MAX / cols) return 0u;
    size_t m = (rows > cols) ? cols : rows;
    size_t n = (rows > cols) ? rows : cols;
    if (m > SIZE_MAX / n || m > SIZE_MAX / m) return 0u;
    size_t mn = m * n;
    size_t mm = m * m;
    if (mn > SIZE_MAX / 2u || mm > SIZE_MAX / 3u) return 0u;
    if ((2u * mn + 3u * mm) > SIZE_MAX / sizeof(float)) return 0u;
    return 2u * mn + 3u * mm;
}

static int opt_ns5_converge_impl(float *G, size_t rows, size_t cols,
                                 int steps, double a, double b, double c,
                                 double eps, double tol, int *out_iters,
                                 double *out_residual, float *scratch,
                                 size_t scratch_floats)
{
    if (out_iters) *out_iters = 0;
    if (out_residual) *out_residual = -1.0;
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    if (steps == 0) return 0;
    if (rows > SIZE_MAX / cols) return -1;

    /* Fall back to the canonical quintic coefficients on malformed input. */
    if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
        a = k_opt_fallback_ns_a;
        b = k_opt_fallback_ns_b;
        c = k_opt_fallback_ns_c;
    }
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    if (!isfinite(tol) || tol <= 0.0) tol = (eps > 1e-6) ? eps : 1e-6;
    const double eps_floor = g_opt_tunables.ns_eps_floor;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        if (!isfinite(v)) return 0;
        norm2 += v * v;
    }
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

    const double inv_norm = 1.0 / (sqrt(norm2) + (eps > eps_floor ? eps : eps_floor));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows; /* m <= n */
    const size_t n = transposed ? rows : cols;

    const size_t mn = m * n;
    const size_t mm = m * m;
    const size_t need = 2u * mn + 3u * mm;
    if (mn > SIZE_MAX / 2u || mm > SIZE_MAX / 3u ||
        need > SIZE_MAX / sizeof(float)) return -1;
    float *buf = NULL;
    bool owns_buf = false;
    if (scratch && scratch_floats >= need) {
        buf = scratch;
    } else {
        buf = (float *)wubu_aligned_alloc(64u, need * sizeof(float));
        if (!buf) return -1;
        owns_buf = true;
    }

    float *X     = buf;
    float *X_new = X + mn;
    float *A     = X_new + mn;
    float *A2    = A + mm;
    float *B     = A2 + mm;

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 64u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;

    int used = 0;
    double residual = -1.0;
    bool finite_out = true;

    for (int attempt = 0; attempt < 2; attempt++) {
        if (attempt == 1) {
            a = k_opt_fallback_ns_a;
            b = k_opt_fallback_ns_b;
            c = k_opt_fallback_ns_c;
        }
        X = buf;
        X_new = buf + mn;
        if (transposed) {
            for (size_t r = 0; r < rows; r++) {
                for (size_t k = 0; k < cols; k++) {
                    X[k * rows + r] = (float)((double)G[r * cols + k] * inv_norm);
                }
            }
        } else {
            for (size_t i = 0; i < total; i++) {
                X[i] = (float)((double)G[i] * inv_norm);
            }
        }
        X_new = buf + mn;
        used = 0;
        bool retry = false;
        for (int it = 0; it < steps; it++) {
            /* A = X X^T (m x m) */
            wubu_tiled_gemm(m, m, n, X, false, X, true, A, false, &tcfg, NULL);
            /* Orthogonality residual ||A - I||_F / sqrt(m). */
            double res2 = 0.0;
            for (size_t i = 0; i < m; i++) {
                for (size_t j = 0; j < m; j++) {
                    double d = (double)A[i * m + j] - ((i == j) ? 1.0 : 0.0);
                    res2 += d * d;
                }
            }
            if (!isfinite(res2)) { retry = true; break; }
            residual = sqrt(res2 / (double)m);
            /* Early exit once orthogonality has converged below tolerance. */
            if (residual <= tol) break;
            /* A2 = A A (m x m) */
            wubu_tiled_gemm(m, m, m, A, false, A, false, A2, false, &tcfg, NULL);
            /* B = b * A + c * A2 (m x m) */
            for (size_t i = 0; i < mm; i++) {
                B[i] = (float)(b * (double)A[i] + c * (double)A2[i]);
            }
            /* X_new = B X + a X (m x n) */
            wubu_tiled_gemm(m, n, m, B, false, X, false, X_new, false, &tcfg, NULL);
            bool finite = true;
            for (size_t i = 0; i < mn; i++) {
                double v = a * (double)X[i] + (double)X_new[i];
                if (!isfinite(v)) { finite = false; break; }
                X_new[i] = (float)v;
            }
            if (!finite) { retry = true; break; }
            float *tmp = X;
            X = X_new;
            X_new = tmp;
            used++;
        }
        if (!retry) {
            finite_out = true;
            for (size_t i = 0; i < mn; i++) {
                if (!isfinite(X[i])) { finite_out = false; break; }
            }
            break;
        }
        if (out_iters) *out_iters = used;
        if (attempt == 1) { finite_out = false; break; }
    }

    if (finite_out) {
        if (transposed) {
            for (size_t r = 0; r < rows; r++) {
                for (size_t k = 0; k < cols; k++) {
                    G[r * cols + k] = X[k * rows + r];
                }
            }
        } else {
            memcpy(G, X, total * sizeof(float));
        }
    }
    if (out_iters) *out_iters = used;
    if (out_residual) *out_residual = residual;
    if (owns_buf) wubu_aligned_free(buf);
    return 0;
}

int wubu_newton_schulz5_converge(float *G, size_t rows, size_t cols,
                                 int steps, double a, double b, double c,
                                 double eps, double tol, int *out_iters,
                                 double *out_residual)
{
    return opt_ns5_converge_impl(G, rows, cols, steps, a, b, c, eps, tol,
                                 out_iters, out_residual, NULL, 0u);
}

int wubu_newton_schulz5_converge_scratch(float *G, size_t rows, size_t cols,
                                         int steps, double a, double b, double c,
                                         double eps, double tol, int *out_iters,
                                         double *out_residual, float *scratch,
                                         size_t scratch_floats)
{
    if (!scratch) {
        return opt_ns5_converge_impl(G, rows, cols, steps, a, b, c, eps, tol,
                                     out_iters, out_residual, NULL, 0u);
    }
    return opt_ns5_converge_impl(G, rows, cols, steps, a, b, c, eps, tol,
                                 out_iters, out_residual, scratch, scratch_floats);
}

int wubu_newton_schulz5(float *G, size_t rows, size_t cols,
                        int steps, double a, double b, double c, double eps)
{
    double tol = (isfinite(eps) && eps > 1e-6) ? eps : 1e-6;
    return wubu_newton_schulz5_converge(G, rows, cols, steps, a, b, c, eps, tol, NULL, NULL);
}

/* Polar Express 5-step per-iteration optimal quintic NS coefficients (W2500-0503). */
static const double k_polar_express_abc[5][3] = {
    { 8.28721201814563,  -23.595886519098837, 17.300387312530933 },
    { 4.107059111542203,  -2.9478499167379106, 0.5448431082926601 },
    { 3.9486908534822946, -2.908902115962949,  0.5518191394370137 },
    { 3.3184196573706015, -2.488488024314874,  0.51004894012372   },
    { 2.300652019954817,  -1.6689039845747493, 0.4188073119525673 }
};

int wubu_newton_schulz_polar_express(float *G, size_t rows, size_t cols, int steps, double eps)
{
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    if (steps == 0) return 0;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        norm2 += v * v;
    }
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

    /* Polar Express scales initial X by 1 / (1.02 * ||G||_F + eps) for spectral-radius safety */
    const double inv_norm = 1.0 / (1.02 * sqrt(norm2) + (eps > 0.0 ? eps : 1e-7));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mn = m * n;
    const size_t mm = m * m;

    float *buf = (float *)wubu_aligned_alloc(64u, (2u * mn + 3u * mm) * sizeof(float));
    if (!buf) return -1;

    float *X     = buf;
    float *X_new = X + mn;
    float *A     = X_new + mn;
    float *A2    = A + mm;
    float *B     = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t k = 0; k < cols; k++) {
                X[k * rows + r] = (float)((double)G[r * cols + k] * inv_norm);
            }
        }
    } else {
        for (size_t i = 0; i < total; i++) {
            X[i] = (float)((double)G[i] * inv_norm);
        }
    }

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 64u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;

    for (int it = 0; it < steps; it++) {
        int tbl_idx = (it < 5) ? it : 4;
        const float af = (float)k_polar_express_abc[tbl_idx][0];
        const float bf = (float)k_polar_express_abc[tbl_idx][1];
        const float cf = (float)k_polar_express_abc[tbl_idx][2];

        wubu_tiled_gemm(m, m, n, X, false, X, true, A, false, &tcfg, NULL);
        wubu_tiled_gemm(m, m, m, A, false, A, false, A2, false, &tcfg, NULL);
        for (size_t i = 0; i < mm; i++) {
            B[i] = bf * A[i] + cf * A2[i];
        }
        wubu_tiled_gemm(m, n, m, B, false, X, false, X_new, false, &tcfg, NULL);
        for (size_t i = 0; i < mn; i++) {
            X_new[i] = af * X[i] + X_new[i];
        }
        float *tmp = X;
        X = X_new;
        X_new = tmp;
    }

    if (transposed) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t k = 0; k < cols; k++) {
                G[r * cols + k] = X[k * rows + r];
            }
        }
    } else {
        memcpy(G, X, total * sizeof(float));
    }

    wubu_aligned_free(buf);
    return 0;
}

/* Higham coupled Newton-Schulz inverse square root for SPD A (n x n).
 * alpha_F = ||A||_F in FP64, alpha = alpha_F/2, Y0 = A/alpha, Z0 = I,
 * Tk = 0.5*(3I - Zk Yk), Y_{k+1} = Yk Tk, Z_{k+1} = Tk Zk,
 * P = 1/(2 sqrt(alpha)) * (Z_K + Z_K^T).  Fail-closed on empty, non-finite,
 * non-square/overflow, asymmetric or non-positive-definite input. */
int wubu_ns_inv_sqrt(const double *A, size_t n, double *out,
                     int iters, double tol)
{
    if (!A || !out || n == 0u) return -1;
    if (n > SIZE_MAX / n) return -1;
    const size_t nn = n * n;
    double fro2 = 0.0;
    for (size_t i = 0; i < nn; i++) {
        double v = A[i];
        if (!isfinite(v)) return -1;
        fro2 += v * v;
    }
    if (!isfinite(fro2) || fro2 <= 1e-30) return -1;
    const double alpha = 0.5 * sqrt(fro2);
    if (!(alpha > 0.0) || !isfinite(alpha)) return -1;
    for (size_t i = 0; i < n; i++) {
        if (!(A[i * n + i] > 0.0)) return -1;
        for (size_t j = i + 1u; j < n; j++) {
            double sym = 0.5 * (A[i * n + j] + A[j * n + i]);
            double dif = fabs(A[i * n + j] - A[j * n + i]);
            if (dif > 1e-6 * (fabs(sym) + 1e-12)) return -1;
        }
    }
    if (iters <= 0) iters = (n <= 64u) ? 8 : ((n <= 128u) ? 12 : 16);
    if (iters > 48) iters = 48;
    if (!(tol > 0.0) || !isfinite(tol)) tol = 1e-9;

    double *Y = (double *)malloc(nn * sizeof(double));
    double *Z = (double *)malloc(nn * sizeof(double));
    double *T = (double *)malloc(nn * sizeof(double));
    double *P = (double *)malloc(nn * sizeof(double));
    double *N = (double *)malloc(nn * sizeof(double));
    if (!Y || !Z || !T || !P || !N) {
        free(Y); free(Z); free(T); free(P); free(N);
        return -1;
    }

    /* k = 0 fast path: Z0 = I so T0 = 0.5*(3I - Y0) and Z1 = T0. */
    for (size_t i = 0; i < nn; i++) Y[i] = A[i] / alpha;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            T[i * n + j] = 0.5 * (((i == j) ? 3.0 : 0.0) - Y[i * n + j]);
        }
    }
    for (size_t i = 0; i < nn; i++) Z[i] = T[i];
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double acc = 0.0;
            for (size_t k = 0; k < n; k++) acc += Y[i * n + k] * T[k * n + j];
            P[i * n + j] = acc;
        }
    }
    memcpy(Y, P, nn * sizeof(double));

    for (int it = 1; it < iters; it++) {
        /* P = Z Y */
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += Z[i * n + k] * Y[k * n + j];
                P[i * n + j] = acc;
            }
        }
        double res2 = 0.0;
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double d = P[i * n + j] - ((i == j) ? 1.0 : 0.0);
                res2 += d * d;
            }
        }
        if (!isfinite(res2)) break;
        if (sqrt(res2) <= tol) break;
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                T[i * n + j] = 0.5 * (((i == j) ? 3.0 : 0.0) - P[i * n + j]);
            }
        }
        /* Z_{k+1} = T Z */
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += T[i * n + k] * Z[k * n + j];
                N[i * n + j] = acc;
            }
        }
        memcpy(Z, N, nn * sizeof(double));
        /* Y_{k+1} = Y T */
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += Y[i * n + k] * T[k * n + j];
                N[i * n + j] = acc;
            }
        }
        memcpy(Y, N, nn * sizeof(double));
    }

    const double inv2sqrt = 0.5 / sqrt(alpha);
    int finite = 1;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double v = inv2sqrt * (Z[i * n + j] + Z[j * n + i]);
            if (!isfinite(v)) finite = 0;
            out[i * n + j] = v;
        }
    }
    free(Y); free(Z); free(T); free(P); free(N);
    return finite ? 0 : -1;
}

double wubu_cautious_mask_apply(float *update, const double *grad, size_t n)
{
    if (!update || !grad || n == 0u) return 1.0;
    size_t active = 0u;
    for (size_t i = 0; i < n; i++) {
        double u = (double)update[i];
        double g = grad[i];
        if (isfinite(u) && isfinite(g) && (u * g) > 0.0) {
            active++;
        } else {
            update[i] = 0.0f;
        }
    }
    if (active == 0u) return 0.0;
    float scale = (float)((double)n / (double)active);
    /* Cap scale at 4.0f to prevent amplifying tiny active subsets */
    if (!isfinite((double)scale) || (double)scale > g_opt_tunables.muon_mask_cap)
        scale = (float)g_opt_tunables.muon_mask_cap;
    for (size_t i = 0; i < n; i++) {
        double scaled = (double)update[i] * (double)scale;
        update[i] = isfinite(scaled) ? (float)scaled : 0.0f;
    }
    return (double)active / (double)n;
}

void wubu_normuon_row_normalize(float *G, float *row_var, size_t rows, size_t cols,
                                double beta2, double eps)
{
    if (!G || !row_var || rows == 0u || cols == 0u) return;
    if (rows > SIZE_MAX / cols) return;
    if (!isfinite(beta2) || beta2 < 0.0 || beta2 >= 1.0)
        beta2 = g_opt_tunables.normuon_beta2;
    if (!isfinite(eps) || eps <= 0.0) eps = g_opt_tunables.normuon_eps;

    double sum_var = 0.0;
    for (size_t r = 0; r < rows; r++) {
        float *row = G + r * cols;
        double ms = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            if (!isfinite(v)) {
                row[c] = 0.0f;
                continue;
            }
            ms += v * v;
        }
        ms /= (double)cols;
        double prev = (isfinite((double)row_var[r]) && row_var[r] > 0.0f)
            ? (double)row_var[r] : 0.0;
        double v_new = (prev > 0.0) ? (beta2 * prev + (1.0 - beta2) * ms) : ms;
        if (!isfinite(v_new) || v_new < 0.0) v_new = 0.0;
        if (v_new > (double)FLT_MAX) v_new = (double)FLT_MAX;
        row_var[r] = (float)v_new;
        sum_var += v_new;
    }
    if (!isfinite(sum_var)) sum_var = 0.0;
    double global_rms = sqrt(sum_var / (double)rows + eps);
    if (!isfinite(global_rms) || global_rms <= 0.0) global_rms = sqrt(eps);
    for (size_t r = 0; r < rows; r++) {
        double r_rms = sqrt((double)row_var[r] + eps);
        float scale = (r_rms > 0.0) ? (float)(global_rms / r_rms) : 1.0f;
        float *row = G + r * cols;
        opt_scaled_store(row, cols, (double)scale);
    }
}

/* Gram Newton-Schulz on the small square Gram matrix G_small = X X^T (W2500-0502, W2500-0505).
 * Avoids O(max^2) work on rectangular matrices by iterating the polynomial directly on the
 * m x m Gram matrix (m = min(rows, cols)) and applying the resulting inverse-sqrt factor once. */
static int wubu_ns_gram_core(float *G, size_t rows, size_t cols,
                             int min_steps, int max_steps, double tol,
                             double a, double b, double c, double eps,
                             float *scratch, size_t scratch_floats)
{
    if (!G || rows == 0u || cols == 0u || min_steps < 0 || max_steps < min_steps) return -1;
    if (max_steps == 0) return 0;
    if (rows > SIZE_MAX / cols) return -1;

    /* Fall back to the canonical quintic coefficients on malformed input. */
    if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
        a = 3.4445;
        b = -4.7750;
        c = 2.0315;
    }
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    if (!isfinite(tol) || tol <= 0.0) tol = 1e-6;
    const double eps_floor = g_opt_tunables.ns_eps_floor;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        if (!isfinite(v)) return -1;
        norm2 += v * v;
    }
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

    const double inv_norm = 1.0 / (sqrt(norm2) + (eps > eps_floor ? eps : eps_floor));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mn = m * n;
    const size_t mm = m * m;
    if (mn > SIZE_MAX / 2u || mm > SIZE_MAX / 4u ||
        (2u * mn + 4u * mm) > SIZE_MAX / sizeof(float)) return -1;

    /* Workspace: X (mn), Gram (mm), P (mm), A2 (mm), T (mm), Out (mn) */
    const size_t need = 2u * mn + 4u * mm;
    float *buf = NULL;
    bool owns_buf = false;
    if (scratch && scratch_floats >= need) {
        buf = scratch;
    } else {
        buf = (float *)wubu_aligned_alloc(64u, need * sizeof(float));
        if (!buf) return -1;
        owns_buf = true;
    }
    float *X    = buf;
    float *Out  = X + mn;
    float *Gram = Out + mn;
    float *P    = Gram + mm;
    float *A2   = P + mm;
    float *T    = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                X[k * rows + r] = (float)((double)G[r * cols + k] * inv_norm);
    } else {
        for (size_t i = 0; i < total; i++) X[i] = (float)((double)G[i] * inv_norm);
    }

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 48u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;

    /* Gram = X X^T (m x m), P = I_m */
    wubu_tiled_gemm(m, m, n, X, false, X, true, Gram, false, &tcfg, NULL);
    memset(P, 0, mm * sizeof(float));
    for (size_t i = 0; i < m; i++) P[i * m + i] = 1.0f;

    /* Quintic Gram iteration:
     *   S = a I + b Gram + c Gram^2
     *   P <- S * P
     *   Gram <- S * Gram * S   (stays m x m!) */
    for (int it = 0; it < max_steps; it++) {
        wubu_tiled_gemm(m, m, m, Gram, false, Gram, false, A2, false, &tcfg, NULL);
        for (size_t i = 0; i < mm; i++) {
            T[i] = (float)(b * (double)Gram[i] + c * (double)A2[i]);
        }
        for (size_t i = 0; i < m; i++) T[i * m + i] += (float)a;
        /* A2 = T * P; P = A2 */
        wubu_tiled_gemm(m, m, m, T, false, P, false, A2, false, &tcfg, NULL);
        memcpy(P, A2, mm * sizeof(float));
        /* A2 = T * Gram; Gram = A2 * T */
        wubu_tiled_gemm(m, m, m, T, false, Gram, false, A2, false, &tcfg, NULL);
        wubu_tiled_gemm(m, m, m, A2, false, T, false, Gram, false, &tcfg, NULL);
        /* Measure orthogonality residual ||Gram - I||_F / sqrt(m). */
        double res2 = 0.0;
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < m; j++) {
                double d = (double)Gram[i * m + j] - ((i == j) ? 1.0 : 0.0);
                res2 += d * d;
            }
        }
        if (!isfinite(res2)) break;
        if (it + 1 >= min_steps && sqrt(res2 / (double)m) <= tol) break;
    }

    /* Final single rectangular multiply: Out = P * X (m x n) */
    wubu_tiled_gemm(m, n, m, P, false, X, false, Out, false, &tcfg, NULL);
    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                G[r * cols + k] = Out[k * rows + r];
    } else {
        memcpy(G, Out, total * sizeof(float));
    }
    if (owns_buf) wubu_aligned_free(buf);
    return 0;
}

size_t wubu_ns_gram_scratch_floats(size_t rows, size_t cols)
{
    if (rows == 0u || cols == 0u || rows > SIZE_MAX / cols) return 0u;
    size_t m = (rows > cols) ? cols : rows;
    size_t n = (rows > cols) ? rows : cols;
    if (m > SIZE_MAX / n || m > SIZE_MAX / m) return 0u;
    size_t mn = m * n;
    size_t mm = m * m;
    if (mn > SIZE_MAX / 2u || mm > SIZE_MAX / 4u) return 0u;
    if ((2u * mn + 4u * mm) > SIZE_MAX / sizeof(float)) return 0u;
    return 2u * mn + 4u * mm;
}

int wubu_newton_schulz_gram_scratch(float *G, size_t rows, size_t cols,
                                    int steps, double a, double b, double c,
                                    double eps, float *scratch,
                                    size_t scratch_floats)
{
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    const double tol = (isfinite(eps) && eps > 1e-6) ? eps : 1e-6;
    return wubu_ns_gram_core(G, rows, cols, steps, steps, tol, a, b, c, eps,
                             scratch, scratch_floats);
}

int wubu_newton_schulz_gram(float *G, size_t rows, size_t cols,
                            int steps, double a, double b, double c, double eps)
{
    return wubu_newton_schulz_gram_scratch(G, rows, cols, steps, a, b, c, eps,
                                           NULL, 0u);
}

void wubu_muon_io_scale(float *update, size_t rows, size_t cols, double max_row_rms)
{
    if (!update || rows == 0u || cols == 0u || !(max_row_rms > 0.0) || !isfinite(max_row_rms)) return;
    if (rows > SIZE_MAX / cols) return;
    for (size_t r = 0; r < rows; r++) {
        float *row = update + r * cols;
        double ms = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            if (!isfinite(v)) {
                row[c] = 0.0f;
                continue;
            }
            ms += v * v;
        }
        double rms = sqrt(ms / (double)cols + 1e-12);
        if (!isfinite(rms)) {
            memset(row, 0, cols * sizeof(float));
            continue;
        }
        if (rms > max_row_rms) {
            float sc = (float)(max_row_rms / rms);
            if (!isfinite(sc)) sc = 0.0f;
            opt_scaled_store(row, cols, (double)sc);
        }
    }
}

/* Result counters for the fused Muon post-processing pass. */
typedef struct {
    double active_frac;   /* surviving cautious-mask coordinates in [0, 1] */
    double max_row_rms;   /* largest row RMS after Io scaling */
    size_t rows_scaled;   /* rows clipped by the Io row-RMS ceiling */
} WuBuMuonPostStats;

#if WUBU_OPT_X86_SIMD
/* Cautious sign mask, AVX-512F: 8 coordinates per iteration. */
WUBU_OPT_TARGET_AVX512
static size_t opt_muon_mask_avx512(float *update, const double *grad, size_t n)
{
    size_t active = 0u;
    size_t i = 0u;
    __m512d zero = _mm512_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        __m512d u = _mm512_cvtps_pd(_mm256_loadu_ps(update + i));
        __m512d g = _mm512_loadu_pd(grad + i);
        __mmask8 ok = (__mmask8)(_mm512_cmp_pd_mask(u, u, _CMP_EQ_OQ) &
                                 _mm512_cmp_pd_mask(g, g, _CMP_EQ_OQ) &
                                 _mm512_cmp_pd_mask(_mm512_mul_pd(u, g), zero, _CMP_GT_OQ));
        active += (size_t)__builtin_popcount((unsigned)ok);
        __m512d kept = _mm512_maskz_mov_pd(ok, u);
        _mm256_storeu_ps(update + i, _mm512_cvtpd_ps(kept));
    }
    for (; i < n; i++) {
        double u = (double)update[i], g = grad[i];
        int ok = isfinite(u) && isfinite(g) && (u * g) > 0.0;
        active += (size_t)ok;
        update[i] = ok ? update[i] : 0.0f;
    }
    return active;
}

/* Cautious sign mask, AVX2+FMA: 8 coordinates per iteration. */
WUBU_OPT_TARGET_AVX2
static size_t opt_muon_mask_avx2(float *update, const double *grad, size_t n)
{
    size_t active = 0u;
    size_t i = 0u;
    __m256d zero = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        __m256 f = _mm256_loadu_ps(update + i);
        __m256d u0 = _mm256_cvtps_pd(_mm256_castps256_ps128(f));
        __m256d u1 = _mm256_cvtps_pd(_mm256_extractf128_ps(f, 1));
        __m256d g0 = _mm256_loadu_pd(grad + i);
        __m256d g1 = _mm256_loadu_pd(grad + i + 4u);
        __m256d ok0 = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(u0, u0, _CMP_EQ_OQ),
                          _mm256_cmp_pd(g0, g0, _CMP_EQ_OQ)),
            _mm256_cmp_pd(_mm256_mul_pd(u0, g0), zero, _CMP_GT_OQ));
        __m256d ok1 = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(u1, u1, _CMP_EQ_OQ),
                          _mm256_cmp_pd(g1, g1, _CMP_EQ_OQ)),
            _mm256_cmp_pd(_mm256_mul_pd(u1, g1), zero, _CMP_GT_OQ));
        active += (size_t)__builtin_popcount((unsigned)_mm256_movemask_pd(ok0));
        active += (size_t)__builtin_popcount((unsigned)_mm256_movemask_pd(ok1));
        __m256 m0d = _mm256_castpd_ps(ok0);
        __m256 m1d = _mm256_castpd_ps(ok1);
        __m128 m0 = _mm_shuffle_ps(_mm256_castps256_ps128(m0d),
                                   _mm256_extractf128_ps(m0d, 1),
                                   _MM_SHUFFLE(2, 0, 2, 0));
        __m128 m1 = _mm_shuffle_ps(_mm256_castps256_ps128(m1d),
                                   _mm256_extractf128_ps(m1d, 1),
                                   _MM_SHUFFLE(2, 0, 2, 0));
        __m256 mask = _mm256_set_m128(m1, m0);
        _mm256_storeu_ps(update + i, _mm256_and_ps(f, mask));
    }
    for (; i < n; i++) {
        double u = (double)update[i], g = grad[i];
        int ok = isfinite(u) && isfinite(g) && (u * g) > 0.0;
        active += (size_t)ok;
        update[i] = ok ? update[i] : 0.0f;
    }
    return active;
}
#endif

/* Dispatched cautious sign mask: zeroes disagreeing or malformed entries and
 * returns the number of surviving coordinates. */
static size_t opt_muon_mask(float *update, const double *grad, size_t n)
{
#if WUBU_OPT_X86_SIMD
    unsigned isa = opt_runtime_isa();
    if (isa == 2u) return opt_muon_mask_avx512(update, grad, n);
    if (isa == 1u) return opt_muon_mask_avx2(update, grad, n);
#endif
    size_t active = 0u;
    for (size_t i = 0u; i < n; i++) {
        double u = (double)update[i], g = grad[i];
        if (isfinite(u) && isfinite(g) && (u * g) > 0.0) {
            active++;
        } else {
            update[i] = 0.0f;
        }
    }
    return active;
}

/* Fused Muon post-processing: cautious sign mask + NorMuon per-row variance
 * normalization + MuonIO row-RMS clipping in one cache-resident pass with a
 * single shared row statistic. Bit-identical to invoking
 * wubu_cautious_mask_apply -> wubu_normuon_row_normalize ->
 * wubu_muon_io_scale in sequence. `row_var` is caller-provided scratch of
 * length `rows`; no scratch is allocated internally. Returns 0 on success. */
int wubu_muon_post_fused(float *update, const double *grad, float *row_var,
                         size_t rows, size_t cols, double beta2, double eps,
                         double max_row_rms, WuBuMuonPostStats *out_stats)
{
    if (!update || !grad || !row_var || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    const size_t n = rows * cols;
    if (!isfinite(beta2) || beta2 < 0.0 || beta2 >= 1.0)
        beta2 = g_opt_tunables.normuon_beta2;
    if (!isfinite(eps) || eps <= 0.0) eps = g_opt_tunables.normuon_eps;

    /* Phase 1: cautious sign mask (zeroes disagreeing or malformed entries). */
    size_t active = opt_muon_mask(update, grad, n);
    float mask_scale = 1.0f;
    double active_frac = 0.0;
    if (active > 0u) {
        mask_scale = (float)((double)n / (double)active);
        if (!isfinite((double)mask_scale) ||
            (double)mask_scale > g_opt_tunables.muon_mask_cap)
            mask_scale = (float)g_opt_tunables.muon_mask_cap;
        active_frac = (double)active / (double)n;
    }

    /* Phase 2: shared row statistic (mask scale + row mean square + EMA). */
    double sum_var = 0.0;
    for (size_t r = 0u; r < rows; r++) {
        float *row = update + r * cols;
        opt_scaled_store(row, cols, (double)mask_scale);
        double ms = 0.0;
        for (size_t c = 0u; c < cols; c++) {
            double v = (double)row[c];
            ms += v * v;
        }
        ms /= (double)cols;
        double prev = (isfinite((double)row_var[r]) && row_var[r] > 0.0f)
            ? (double)row_var[r] : 0.0;
        double v_new = (prev > 0.0) ? (beta2 * prev + (1.0 - beta2) * ms) : ms;
        if (!isfinite(v_new) || v_new < 0.0) v_new = 0.0;
        if (v_new > (double)FLT_MAX) v_new = (double)FLT_MAX;
        row_var[r] = (float)v_new;
        sum_var += v_new;
    }
    if (!isfinite(sum_var)) sum_var = 0.0;
    double global_rms = sqrt(sum_var / (double)rows + eps);
    if (!isfinite(global_rms) || global_rms <= 0.0) global_rms = sqrt(eps);

    /* Phase 3: row normalization + Io RMS ceiling, still row-resident. */
    bool io_enabled = isfinite(max_row_rms) && max_row_rms > 0.0;
    double max_seen = 0.0;
    size_t rows_scaled = 0u;
    for (size_t r = 0u; r < rows; r++) {
        float *row = update + r * cols;
        double r_rms = sqrt((double)row_var[r] + eps);
        float rscale = (r_rms > 0.0) ? (float)(global_rms / r_rms) : 1.0f;
        opt_scaled_store(row, cols, (double)rscale);
        double ms = 0.0;
        for (size_t c = 0u; c < cols; c++) {
            double v = (double)row[c];
            ms += v * v;
        }
        if (io_enabled) {
            double rms = sqrt(ms / (double)cols + 1e-12);
            if (!isfinite(rms)) {
                memset(row, 0, cols * sizeof(float));
                rms = 0.0;
            } else if (rms > max_row_rms) {
                float sc = (float)(max_row_rms / rms);
                if (!isfinite(sc)) sc = 0.0f;
                opt_scaled_store(row, cols, (double)sc);
                rms = max_row_rms;
                rows_scaled++;
            }
            if (rms > max_seen) max_seen = rms;
        }
    }
    if (out_stats) {
        out_stats->active_frac = active_frac;
        out_stats->max_row_rms = max_seen;
        out_stats->rows_scaled = rows_scaled;
    }
    return 0;
}

/* ============================================================================
 * Wave 5B: Optimizer & Newton-Schulz Stability (W2500-0501..0522)
 * ========================================================================== */

/* W2500-0506: Choose Newton-Schulz step count from matrix aspect ratio */
int wubu_ns_steps_for_aspect(size_t rows, size_t cols)
{
    if (rows == 0u || cols == 0u) return 5;
    size_t hi = (rows > cols) ? rows : cols;
    size_t lo = (rows < cols) ? rows : cols;
    double ratio = (double)hi / (double)lo;
    if (ratio <= 1.25) return 4;
    if (ratio <= 3.0)  return 5;
    return 6;
}

/* W2500-0522: Accumulate Newton-Schulz Gram product in float64 then cast to float.
 * Blocked over cache-resident column/row tiles; each tile pair is contracted
 * with the runtime-dispatched AVX2/AVX-512 float-pair dot product. */
int wubu_ns_gram_f64_accum(const float *A, size_t rows, size_t cols,
                           bool gram_right, float *out_gram)
{
    if (!A || !out_gram || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    const size_t total = rows * cols;
    for (size_t i = 0; i < total; i++) {
        if (!isfinite((double)A[i])) {
            size_t dim = gram_right ? cols : rows;
            memset(out_gram, 0, dim * dim * sizeof(float));
            return -1;
        }
    }
    enum { OPT_GRAM_BC = 32, OPT_GRAM_BR = 128, OPT_GRAM_RB = 16 };
    if (gram_right) {
        /* G = A^T A  [cols x cols] */
        size_t pack_floats = 2u * (size_t)OPT_GRAM_BC * (size_t)OPT_GRAM_BR;
        float *pack = (float *)wubu_aligned_alloc(64u, pack_floats * sizeof(float));
        if (!pack) return -1;
        double acc[OPT_GRAM_BC * OPT_GRAM_BC];
        bool overflow = false;
        for (size_t c0 = 0; c0 < cols && !overflow; c0 += OPT_GRAM_BC) {
            size_t cb0 = cols - c0;
            if (cb0 > OPT_GRAM_BC) cb0 = OPT_GRAM_BC;
            for (size_t c1 = c0; c1 < cols && !overflow; c1 += OPT_GRAM_BC) {
                size_t cb1 = cols - c1;
                if (cb1 > OPT_GRAM_BC) cb1 = OPT_GRAM_BC;
                memset(acc, 0, sizeof(acc));
                for (size_t r0 = 0; r0 < rows; r0 += OPT_GRAM_BR) {
                    size_t rb = rows - r0;
                    if (rb > OPT_GRAM_BR) rb = OPT_GRAM_BR;
                    float *p0 = pack;
                    float *p1 = pack + (size_t)OPT_GRAM_BC * (size_t)OPT_GRAM_BR;
                    for (size_t cc = 0; cc < cb0; cc++) {
                        const float *src = A + r0 * cols + (c0 + cc);
                        float *dst = p0 + cc * rb;
                        for (size_t r = 0; r < rb; r++) dst[r] = src[r * cols];
                    }
                    for (size_t cc = 0; cc < cb1; cc++) {
                        const float *src = A + r0 * cols + (c1 + cc);
                        float *dst = p1 + cc * rb;
                        for (size_t r = 0; r < rb; r++) dst[r] = src[r * cols];
                    }
                    for (size_t i = 0; i < cb0; i++) {
                        const float *ti = p0 + i * rb;
                        size_t jstart = (c0 == c1) ? i : 0u;
                        for (size_t j = jstart; j < cb1; j++) {
                            acc[i * OPT_GRAM_BC + j] +=
                                opt_dot_f64(ti, p1 + j * rb, rb);
                        }
                    }
                }
                for (size_t i = 0; i < cb0 && !overflow; i++) {
                    size_t jstart = (c0 == c1) ? i : 0u;
                    for (size_t j = jstart; j < cb1; j++) {
                        double val_d = acc[i * OPT_GRAM_BC + j];
                        if (!isfinite(val_d) || fabs(val_d) > (double)FLT_MAX) {
                            overflow = true;
                            break;
                        }
                        float val = (float)val_d;
                        out_gram[(c0 + i) * cols + (c1 + j)] = val;
                        out_gram[(c1 + j) * cols + (c0 + i)] = val;
                    }
                }
            }
        }
        wubu_aligned_free(pack);
        if (overflow) {
            memset(out_gram, 0, cols * cols * sizeof(float));
            return -1;
        }
    } else {
        /* G = A A^T  [rows x rows] */
        bool overflow = false;
        for (size_t i0 = 0; i0 < rows && !overflow; i0 += OPT_GRAM_RB) {
            size_t ib = rows - i0;
            if (ib > OPT_GRAM_RB) ib = OPT_GRAM_RB;
            for (size_t j0 = i0; j0 < rows && !overflow; j0 += OPT_GRAM_RB) {
                size_t jb = rows - j0;
                if (jb > OPT_GRAM_RB) jb = OPT_GRAM_RB;
                for (size_t ii = 0; ii < ib && !overflow; ii++) {
                    const float *ri = A + (i0 + ii) * cols;
                    size_t jstart = (i0 == j0) ? ii : 0u;
                    for (size_t jj = jstart; jj < jb; jj++) {
                        const float *rj = A + (j0 + jj) * cols;
                        double val_d = opt_dot_f64(ri, rj, cols);
                        if (!isfinite(val_d) || fabs(val_d) > (double)FLT_MAX) {
                            overflow = true;
                            break;
                        }
                        float val = (float)val_d;
                        out_gram[(i0 + ii) * rows + (j0 + jj)] = val;
                        out_gram[(j0 + jj) * rows + (i0 + ii)] = val;
                    }
                }
            }
        }
        if (overflow) {
            memset(out_gram, 0, rows * rows * sizeof(float));
            return -1;
        }
    }
    return 0;
}

/* W2500-0504: Transpose-aware orientation picking smaller min(rows, cols)^2 Gram */
int wubu_ns_orient_gram_f64(const float *A, size_t rows, size_t cols,
                            bool *out_gram_right, float *out_gram)
{
    if (!A || !out_gram || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    bool right = (cols < rows);
    if (out_gram_right) *out_gram_right = right;
    return wubu_ns_gram_f64_accum(A, rows, cols, right, out_gram);
}

/* W2500-0501: Quintic 5-step (aspect-aware) Newton-Schulz polar iteration helper */
int wubu_newton_schulz_quintic_auto_scratch(float *G, size_t rows, size_t cols,
                                            double eps, float *scratch,
                                            size_t scratch_floats)
{
    if (!G || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    const size_t total = rows * cols;
    for (size_t i = 0; i < total; i++) {
        if (!isfinite((double)G[i])) return -1;
    }
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    /* Aspect-aware maximum budget with residual-driven early exit. The
     * canonical quintic sequence is the primary path; if its orthogonality
     * residual stalls above tolerance we fall back to the convergent cubic
     * polar iteration instead of returning an unconverged factor. */
    const double tol = g_opt_tunables.ns_tol;
    int steps = wubu_ns_steps_for_aspect(rows, cols);
    int rc = wubu_ns_gram_core(G, rows, cols, 1, steps, tol,
                               k_opt_fallback_ns_a, k_opt_fallback_ns_b,
                               k_opt_fallback_ns_c, eps,
                               scratch, scratch_floats);
    if (rc != 0) return rc;
    double res = wubu_ns_orthogonality_residual(G, rows, cols);
    if (!isfinite(res) || res > tol) {
        rc = wubu_ns_gram_core(G, rows, cols, 1, WUBU_OPT_NS_FALLBACK_STEPS, tol,
                               1.5, -0.5, 0.0, eps,
                               scratch, scratch_floats);
    }
    return rc;
}

int wubu_newton_schulz_quintic_auto(float *G, size_t rows, size_t cols, double eps)
{
    return wubu_newton_schulz_quintic_auto_scratch(G, rows, cols, eps, NULL, 0u);
}

/* W2500-0510: Decoupled weight decay applied to Muon parameters before NS step */
void wubu_muon_pre_ns_decay(float *param, size_t n, double lr, double wd)
{
    if (!param || n == 0u || lr <= 0.0 || wd <= 0.0) return;
    double factor = 1.0 - lr * wd;
    if (factor < 0.0) factor = 0.0;
    for (size_t i = 0; i < n; i++) {
        param[i] = (float)((double)param[i] * factor);
    }
}

/* W2500-0513: Contra-Muon subtraction of component parallel to momentum (leaves orthogonal) */
double wubu_contra_muon_project(float *grad, const float *mom, size_t n, double beta_contra)
{
    if (!grad || !mom || n == 0u) return 0.0;
    double b = (beta_contra < 0.0) ? 0.0 : (beta_contra > 1.0 ? 1.0 : beta_contra);
    double dot = 0.0, m2 = 0.0, g2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double g = (double)grad[i], m = (double)mom[i];
        dot += g * m;
        m2  += m * m;
        g2  += g * g;
    }
    if (m2 < 1e-18 || g2 < 1e-18) return 0.0;
    double coef = b * (dot / m2);
    for (size_t i = 0; i < n; i++) {
        grad[i] = (float)((double)grad[i] - coef * (double)mom[i]);
    }
    return dot / sqrt(m2 * g2);
}

/* W2500-0517: Power-iteration estimate of per-matrix spectral norm for Muon LR scaling */
double wubu_spectral_norm_power_iter(const float *W, size_t rows, size_t cols, int iters)
{
    if (!W || rows == 0u || cols == 0u) return 0.0;
    int n_it = (iters > 0) ? iters : 6;
    double *u = (double *)malloc(rows * sizeof(double));
    double *v = (double *)malloc(cols * sizeof(double));
    if (!u || !v) { free(u); free(v); return 0.0; }

    /* Deterministic non-degenerate init */
    double vn = 0.0;
    for (size_t j = 0; j < cols; j++) {
        v[j] = 1.0 / (double)(j + 1u);
        vn += v[j] * v[j];
    }
    vn = sqrt(vn);
    if (vn > 0.0) for (size_t j = 0; j < cols; j++) v[j] /= vn;

    double sigma = 0.0;
    for (int it = 0; it < n_it; it++) {
        double un = 0.0;
        for (size_t r = 0; r < rows; r++) {
            double acc = 0.0;
            const float *wr = W + r * cols;
            for (size_t c = 0; c < cols; c++) acc += (double)wr[c] * v[c];
            u[r] = acc;
            un += acc * acc;
        }
        sigma = sqrt(un);
        if (sigma < 1e-18) break;
        for (size_t r = 0; r < rows; r++) u[r] /= sigma;

        double vnorm = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double acc = 0.0;
            for (size_t r = 0; r < rows; r++) acc += (double)W[r * cols + c] * u[r];
            v[c] = acc;
            vnorm += acc * acc;
        }
        vnorm = sqrt(vnorm);
        if (vnorm < 1e-18) break;
        for (size_t c = 0; c < cols; c++) v[c] /= vnorm;
        sigma = vnorm;
    }
    free(u);
    free(v);
    return sigma;
}

/* ============================================================================
 * Wave 6B Muon / Newton-Schulz diagnostics & small-matrix kernels
 * ========================================================================== */

/* W2500-0516: orthogonality residual ||G^T G - I||_F / sqrt(min) (or G G^T).
 * Blocked over cache-resident tiles and contracted with the dispatched
 * AVX2/AVX-512 float-pair dot product; scalar tail stays exact. */
double wubu_ns_orthogonality_residual(const float *G, size_t rows, size_t cols)
{
    if (!G || rows == 0u || cols == 0u) return 0.0;
    size_t m = (rows < cols) ? rows : cols;
    double res2 = 0.0;
    enum { OPT_RES_BC = 32, OPT_RES_BR = 128, OPT_RES_RB = 16 };
    if (rows >= cols) {
        float *pack = (float *)wubu_aligned_alloc(
            64u, 2u * (size_t)OPT_RES_BC * (size_t)OPT_RES_BR * sizeof(float));
        if (!pack) return 0.0;
        double acc[OPT_RES_BC * OPT_RES_BC];
        for (size_t c0 = 0; c0 < cols; c0 += OPT_RES_BC) {
            size_t cb0 = cols - c0;
            if (cb0 > OPT_RES_BC) cb0 = OPT_RES_BC;
            for (size_t c1 = c0; c1 < cols; c1 += OPT_RES_BC) {
                size_t cb1 = cols - c1;
                if (cb1 > OPT_RES_BC) cb1 = OPT_RES_BC;
                memset(acc, 0, sizeof(acc));
                for (size_t r0 = 0; r0 < rows; r0 += OPT_RES_BR) {
                    size_t rb = rows - r0;
                    if (rb > OPT_RES_BR) rb = OPT_RES_BR;
                    float *p0 = pack;
                    float *p1 = pack + (size_t)OPT_RES_BC * (size_t)OPT_RES_BR;
                    for (size_t cc = 0; cc < cb0; cc++) {
                        const float *src = G + r0 * cols + (c0 + cc);
                        float *dst = p0 + cc * rb;
                        for (size_t r = 0; r < rb; r++) dst[r] = src[r * cols];
                    }
                    for (size_t cc = 0; cc < cb1; cc++) {
                        const float *src = G + r0 * cols + (c1 + cc);
                        float *dst = p1 + cc * rb;
                        for (size_t r = 0; r < rb; r++) dst[r] = src[r * cols];
                    }
                    for (size_t i = 0; i < cb0; i++) {
                        const float *ti = p0 + i * rb;
                        size_t jstart = (c0 == c1) ? i : 0u;
                        for (size_t j = jstart; j < cb1; j++) {
                            acc[i * OPT_RES_BC + j] +=
                                opt_dot_f64(ti, p1 + j * rb, rb);
                        }
                    }
                }
                for (size_t i = 0; i < cb0; i++) {
                    size_t jstart = (c0 == c1) ? i : 0u;
                    for (size_t j = jstart; j < cb1; j++) {
                        double d = acc[i * OPT_RES_BC + j] -
                                   (((c0 + i) == (c1 + j)) ? 1.0 : 0.0);
                        res2 += ((c0 + i) == (c1 + j)) ? d * d : 2.0 * d * d;
                    }
                }
            }
        }
        wubu_aligned_free(pack);
    } else {
        for (size_t i0 = 0; i0 < rows; i0 += OPT_RES_RB) {
            size_t ib = rows - i0;
            if (ib > OPT_RES_RB) ib = OPT_RES_RB;
            for (size_t j0 = i0; j0 < rows; j0 += OPT_RES_RB) {
                size_t jb = rows - j0;
                if (jb > OPT_RES_RB) jb = OPT_RES_RB;
                for (size_t ii = 0; ii < ib; ii++) {
                    const float *ri = G + (i0 + ii) * cols;
                    size_t jstart = (i0 == j0) ? ii : 0u;
                    for (size_t jj = jstart; jj < jb; jj++) {
                        const float *rj = G + (j0 + jj) * cols;
                        double d = opt_dot_f64(ri, rj, cols) -
                                   (((i0 + ii) == (j0 + jj)) ? 1.0 : 0.0);
                        res2 += ((i0 + ii) == (j0 + jj)) ? d * d : 2.0 * d * d;
                    }
                }
            }
        }
    }
    (void)m;
    return sqrt(res2 / (double)m);
}

/* W2500-0518: Muon effective learning rate accumulator C_T */
double wubu_muon_effective_lr_accum(double acc, double lr, size_t rows, size_t cols, const float *u)
{
    if (!u || rows == 0u || cols == 0u) return acc;
    double n2 = 0.0;
    const size_t n = rows * cols;
    for (size_t i = 0; i < n; i++) n2 += (double)u[i] * (double)u[i];
    double norm = sqrt(n2);
    if (norm < 1e-12) return acc;
    return acc + lr * sqrt((double)rows * (double)cols) / norm;
}

/* W2500-0523: explicit stack-path Newton-Schulz for small square matrices (n <= 8) */
int wubu_newton_schulz_small_sym(float *G, size_t n, int steps, double a, double b, double c)
{
    if (!G || n == 0u || n > 8u || steps < 0) return -1;
    if (steps == 0) return 0;
    double n2 = 0.0;
    for (size_t i = 0; i < n * n; i++) {
        double v = (double)G[i];
        n2 += v * v;
    }
    if (!isfinite(n2) || n2 <= 1e-30) return 0;
    float Xb[64], Xnb[64], A[64], A2[64], Bb[64];
    float *X = Xb, *Xn = Xnb;
    double inv = 1.0 / sqrt(n2);
    for (size_t i = 0; i < n * n; i++) X[i] = (float)((double)G[i] * inv);
    for (int it = 0; it < steps; it++) {
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += (double)X[i * n + k] * (double)X[j * n + k];
                A[i * n + j] = (float)acc;
            }
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += (double)A[i * n + k] * (double)A[k * n + j];
                A2[i * n + j] = (float)acc;
            }
        for (size_t i = 0; i < n * n; i++) Bb[i] = (float)(b * (double)A[i] + c * (double)A2[i]);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += (double)Bb[i * n + k] * (double)X[k * n + j];
                Xn[i * n + j] = (float)(a * (double)X[i * n + j] + acc);
            }
        float *tmp = X; X = Xn; Xn = tmp;
    }
    memcpy(G, X, n * n * sizeof(float));
    return 0;
}

/* W2500-0530: post-NS spectral-norm clamp with configurable ceiling */
double wubu_ns_spectral_clamp(float *G, size_t rows, size_t cols, double spec_cap)
{
    if (!G || rows == 0u || cols == 0u) return 0.0;
    double sv = wubu_spectral_norm_power_iter(G, rows, cols, 8);
    if (spec_cap > 0.0 && sv > spec_cap) {
        float scale = (float)(spec_cap / sv);
        for (size_t i = 0; i < rows * cols; i++) G[i] *= scale;
    }
    return sv;
}

/* ============================================================================
 * Compact quantized variants (edge deployment paths).
 *
 * Per-row symmetric int8 encoding for holomorphic gradients and
 * Newton-Schulz factors, ternary packing for extreme compression, and an
 * offset-int8 learning-rate table. Each path keeps the float32/float64
 * canonical implementation as its oracle; the selftest measures the max
 * relative reconstruction error against that oracle and asserts that
 * decode -> re-encode is bit-idempotent.
 * ========================================================================== */

static double opt_row_max_abs_f64(const double *src, size_t cols)
{
    double max_abs = 0.0;
    for (size_t c = 0; c < cols; c++) {
        double v = src[c];
        if (!isfinite(v)) continue;
        double a = fabs(v);
        if (a > max_abs) max_abs = a;
    }
    return max_abs;
}

int wubu_holo_q8_encode(const double *src, size_t rows, size_t cols,
                        int8_t *dst, float *row_scale)
{
    if (!src || !dst || !row_scale || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    for (size_t r = 0; r < rows; r++) {
        const double *row = src + r * cols;
        int8_t *out = dst + r * cols;
        double max_abs = opt_row_max_abs_f64(row, cols);
        if (!(max_abs > 0.0) || !isfinite(max_abs)) {
            row_scale[r] = 0.0f;
            memset(out, 0, cols);
            continue;
        }
        double scale_d = max_abs / 127.0;
        float scale = (float)scale_d;
        row_scale[r] = scale;
        for (size_t c = 0; c < cols; c++) {
            double v = row[c];
            if (!isfinite(v) || !(scale > 0.0f)) {
                out[c] = 0;
                continue;
            }
            long q = lrint(v / (double)scale);
            if (q > 127L) q = 127L;
            if (q < -127L) q = -127L;
            out[c] = (int8_t)q;
        }
    }
    return 0;
}

int wubu_holo_q8_decode(const int8_t *src, size_t rows, size_t cols,
                        const float *row_scale, double *dst)
{
    if (!src || !row_scale || !dst || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    for (size_t r = 0; r < rows; r++) {
        const int8_t *in = src + r * cols;
        double *out = dst + r * cols;
        double scale = isfinite((double)row_scale[r]) ? (double)row_scale[r] : 0.0;
        if (!(scale > 0.0)) {
            memset(out, 0, cols * sizeof(double));
            continue;
        }
        for (size_t c = 0; c < cols; c++) out[c] = (double)in[c] * scale;
    }
    return 0;
}

/* Ternary {-1, 0, +1} per-row encoding with row-max scale. */
int wubu_holo_ternary_encode(const double *src, size_t rows, size_t cols,
                             int8_t *dst, float *row_scale)
{
    if (!src || !dst || !row_scale || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    for (size_t r = 0; r < rows; r++) {
        const double *row = src + r * cols;
        int8_t *out = dst + r * cols;
        double max_abs = opt_row_max_abs_f64(row, cols);
        float scale = (max_abs > 0.0 && isfinite(max_abs)) ? (float)max_abs : 0.0f;
        row_scale[r] = scale;
        double thresh = (double)scale / 3.0;
        for (size_t c = 0; c < cols; c++) {
            double v = row[c];
            if (!isfinite(v) || !(scale > 0.0f)) { out[c] = 0; continue; }
            out[c] = (v > thresh) ? 1 : ((v < -thresh) ? -1 : 0);
        }
    }
    return 0;
}

int wubu_holo_ternary_decode(const int8_t *src, size_t rows, size_t cols,
                             const float *row_scale, double *dst)
{
    if (!src || !row_scale || !dst || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    for (size_t r = 0; r < rows; r++) {
        const int8_t *in = src + r * cols;
        double *out = dst + r * cols;
        double scale = isfinite((double)row_scale[r]) ? (double)row_scale[r] : 0.0;
        if (!(scale > 0.0)) {
            memset(out, 0, cols * sizeof(double));
            continue;
        }
        for (size_t c = 0; c < cols; c++) {
            int q = in[c];
            if (q > 1) q = 1;
            if (q < -1) q = -1;
            out[c] = (double)q * scale;
        }
    }
    return 0;
}

/* Per-row symmetric int8 encoding for Newton-Schulz factors. */
int wubu_ns_q8_encode(const float *G, size_t rows, size_t cols,
                      int8_t *dst, float *row_scale)
{
    if (!G || !dst || !row_scale || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    for (size_t r = 0; r < rows; r++) {
        const float *row = G + r * cols;
        int8_t *out = dst + r * cols;
        double max_abs = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            if (!isfinite(v)) continue;
            double a = fabs(v);
            if (a > max_abs) max_abs = a;
        }
        if (!(max_abs > 0.0) || !isfinite(max_abs)) {
            row_scale[r] = 0.0f;
            memset(out, 0, cols);
            continue;
        }
        float scale = (float)(max_abs / 127.0);
        row_scale[r] = scale;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            if (!isfinite(v) || !(scale > 0.0f)) { out[c] = 0; continue; }
            long q = lrint(v / (double)scale);
            if (q > 127L) q = 127L;
            if (q < -127L) q = -127L;
            out[c] = (int8_t)q;
        }
    }
    return 0;
}

int wubu_ns_q8_decode(const int8_t *src, size_t rows, size_t cols,
                      const float *row_scale, float *dst)
{
    if (!src || !row_scale || !dst || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    for (size_t r = 0; r < rows; r++) {
        const int8_t *in = src + r * cols;
        float *out = dst + r * cols;
        double scale = isfinite((double)row_scale[r]) ? (double)row_scale[r] : 0.0;
        if (!(scale > 0.0)) {
            memset(out, 0, cols * sizeof(float));
            continue;
        }
        for (size_t c = 0; c < cols; c++) out[c] = (float)((double)in[c] * scale);
    }
    return 0;
}

/* Compact learning-rate table: log-quantized uint8 samples over [0, total_steps].
 * Code 0 represents a zero LR; codes 1..255 span [log_min, log_max] with a
 * shared per-table log step, giving <1% relative error over the full range. */
int wubu_lr_q8_table_build(int total_steps, double warmup_frac, double decay_frac,
                           double lr_max, double min_lr_ratio, bool anneal_only,
                           uint8_t *dst, float *out_log_min, float *out_log_step)
{
    if (!dst || !out_log_min || !out_log_step || total_steps < 0) return -1;
    if (!isfinite(lr_max) || lr_max <= 0.0) return -1;
    if (!isfinite(min_lr_ratio) || min_lr_ratio < 0.0) min_lr_ratio = 0.0;
    if (min_lr_ratio > 1.0) min_lr_ratio = 1.0;
    if (!isfinite(warmup_frac) || warmup_frac < 0.0) warmup_frac = 0.0;
    if (!isfinite(decay_frac) || decay_frac < 0.0) decay_frac = 0.0;

    double lo = INFINITY, hi = 0.0;
    for (int step = 0; step <= total_steps; step++) {
        double v = wubu_lr_wsd(step, total_steps, warmup_frac, decay_frac,
                               lr_max, min_lr_ratio, anneal_only);
        if (!isfinite(v) || v <= 0.0) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    if (!isfinite(lo) || !isfinite(hi) || !(hi > 0.0)) {
        *out_log_min = 0.0f;
        *out_log_step = 0.0f;
        memset(dst, 0, (size_t)total_steps + 1u);
        return 0;
    }
    double log_lo = log(lo);
    double log_hi = log(hi);
    double log_step = (log_hi > log_lo) ? (log_hi - log_lo) / 254.0 : 0.0;
    *out_log_min = (float)log_lo;
    *out_log_step = (float)log_step;
    for (int step = 0; step <= total_steps; step++) {
        double v = wubu_lr_wsd(step, total_steps, warmup_frac, decay_frac,
                               lr_max, min_lr_ratio, anneal_only);
        if (!isfinite(v) || v <= 0.0) { dst[step] = 0u; continue; }
        long code;
        if (log_step > 0.0) {
            code = 1L + lrint((log(v) - log_lo) / log_step);
        } else {
            code = 1L;
        }
        if (code < 1L) code = 1L;
        if (code > 255L) code = 255L;
        dst[step] = (uint8_t)code;
    }
    return 0;
}

double wubu_lr_q8_table_get(const uint8_t *table, int total_steps,
                            float log_min, float log_step, int step_idx)
{
    if (!table || total_steps < 0 || step_idx < 0 || step_idx > total_steps)
        return 0.0;
    if (!isfinite((double)log_min) || !isfinite((double)log_step)) return 0.0;
    unsigned code = (unsigned)table[step_idx];
    if (code == 0u) return 0.0;
    double lr = exp((double)log_min + (double)(code - 1u) * (double)log_step);
    return isfinite(lr) ? lr : 0.0;
}

/* ============================================================================
 * Optimizer differential oracles + deterministic malformed-input fuzz corpus.
 *
 * `wubu_opt_selftest` returns the number of failed checks (0 = all pass). It
 * compares every numeric primitive against an independent reference formula
 * (half-angle cosine identity, long-double accumulator, brute-force matrix
 * products, explicit three-pass Muon chain) over multiple deterministic seeds
 * and then feeds a malformed-input corpus through the public entry points.
 * ========================================================================== */

static uint64_t opt_test_rng_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double opt_test_rand_unit(uint64_t *state)
{
    return (double)(opt_test_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double opt_test_rand_signed(uint64_t *state)
{
    return opt_test_rand_unit(state) * 2.0 - 1.0;
}

static bool opt_test_close_rel(double ref, double got, double rel_tol, double abs_tol)
{
    if (!isfinite(ref) || !isfinite(got)) return false;
    double diff = fabs(ref - got);
    double mag = fabs(ref) > fabs(got) ? fabs(ref) : fabs(got);
    return diff <= abs_tol + rel_tol * mag;
}

/* Independent cosine contract via the half-angle identity:
 * 0.5 * (1 + cos(pi * p)) == cos(0.5 * pi * p)^2. */
static double opt_ref_cos_contract(double p)
{
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    double half = cos(0.5 * WUBU_PI * p);
    return half * half;
}

static double opt_ref_cos_warmup(int step, int warmup_steps, int total_steps,
                                 double lr_max, double lr_min)
{
    if (!isfinite(lr_max) || !isfinite(lr_min)) return 0.0;
    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;
    if (warmup_steps < 0) warmup_steps = 0;
    if (warmup_steps > total_steps) warmup_steps = total_steps;
    if (warmup_steps > 0 && step < warmup_steps)
        return lr_max * ((double)step + 1.0) / (double)warmup_steps;
    int decay = total_steps - warmup_steps;
    if (decay <= 0) return lr_max;
    double p = (double)(step - warmup_steps) / (double)decay;
    double f = opt_ref_cos_contract(p);
    return lr_min + (lr_max - lr_min) * f;
}

static double opt_ref_wsd(int step, int total_steps, double warmup_frac,
                          double decay_frac, double lr_max, double min_lr_ratio,
                          bool anneal_only)
{
    if (!isfinite(lr_max) || !isfinite(min_lr_ratio)) return 0.0;
    if (!isfinite(warmup_frac)) warmup_frac = 0.0;
    if (!isfinite(decay_frac)) decay_frac = 0.0;
    if (min_lr_ratio < 0.0) min_lr_ratio = 0.0;
    if (min_lr_ratio > 1.0) min_lr_ratio = 1.0;
    double lr_min = lr_max * min_lr_ratio;
    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;
    if (anneal_only) {
        double p = (total_steps > 1)
            ? (double)step / (double)(total_steps - 1) : 1.0;
        return lr_min + (lr_max - lr_min) * opt_ref_cos_contract(p);
    }
    if (warmup_frac < 0.0) warmup_frac = 0.0;
    if (warmup_frac > 1.0) warmup_frac = 1.0;
    if (decay_frac < 0.0) decay_frac = 0.0;
    if (decay_frac > 1.0) decay_frac = 1.0;
    int w = (warmup_frac > 0.0)
        ? (int)floor(warmup_frac * (double)total_steps + 0.5) : 0;
    if (w > total_steps) w = total_steps;
    int d = (decay_frac > 0.0)
        ? (int)floor(decay_frac * (double)total_steps + 0.5) : 0;
    if (d > total_steps - w) d = total_steps - w;
    if (d == 1 && total_steps - w >= 2) d = 2;
    if (w > 0 && step < w)
        return lr_max * ((double)step + 1.0) / (double)w;
    int decay_start = total_steps - d;
    if (d > 0 && step >= decay_start) {
        double p = (d > 1)
            ? (double)(step - decay_start) / (double)(d - 1) : 1.0;
        return lr_min + (lr_max - lr_min) * opt_ref_cos_contract(p);
    }
    return lr_max;
}

static int opt_check_lr_schedules(void)
{
    int failures = 0;
    const double lr_maxima[3] = { 1e-3, 3.4e-4, 0.5 };
    const double ratios[3] = { 0.0, 0.1, 0.5 };
    const double warmups[5] = { 0.0, 0.02, 0.1, 0.25, 0.5 };
    const double decays[5] = { 0.0, 0.02, 0.1, 0.25, 0.5 };

    for (int s = 0; s < 5; s++) {
        int total = 64 + (s * 53) % 400;
        double lr_max = lr_maxima[s % 3];
        double ratio = ratios[s % 3];
        double wf = warmups[s];
        double df = decays[s];
        const double tol = 1e-12 * (lr_max > 1.0 ? lr_max : 1.0);

        for (int step = 0; step <= total; step++) {
            double got_wc = wubu_lr_warmup_cosine(step, (int)(wf * total + 0.5),
                                                  total, lr_max, lr_max * ratio);
            double ref_wc = opt_ref_cos_warmup(step, (int)(wf * total + 0.5),
                                               total, lr_max, lr_max * ratio);
            if (!opt_test_close_rel(ref_wc, got_wc, 0.0, tol)) failures++;

            double got_wsd = wubu_lr_wsd(step, total, wf, df, lr_max, ratio, false);
            double ref_wsd = opt_ref_wsd(step, total, wf, df, lr_max, ratio, false);
            if (!opt_test_close_rel(ref_wsd, got_wsd, 0.0, tol)) failures++;

            double got_ann = wubu_lr_wsd(step, total, wf, df, lr_max, ratio, true);
            double ref_ann = opt_ref_wsd(step, total, wf, df, lr_max, ratio, true);
            if (!opt_test_close_rel(ref_ann, got_ann, 0.0, tol)) failures++;

            if (got_wc < -tol || got_wc > lr_max + tol) failures++;
            if (got_wsd < -tol || got_wsd > lr_max + tol) failures++;
            if (got_ann < -tol || got_ann > lr_max + tol) failures++;
        }

        /* Phase-boundary continuity: no jump across warmup/stable/decay seams. */
        {
            int w_steps = (int)floor(wf * (double)total + 0.5);
            if (w_steps > total) w_steps = total;
            int d_steps = (int)floor(df * (double)total + 0.5);
            if (d_steps > total - w_steps) d_steps = total - w_steps;
            if (d_steps == 1 && total - w_steps >= 2) d_steps = 2;
            int seams[2] = { w_steps, total - d_steps };
            for (int k = 0; k < 2; k++) {
                int step = seams[k];
                if (step <= 0 || step >= total) continue;
                double a0 = wubu_lr_wsd(step - 1, total, wf, df, lr_max, ratio, false);
                double a1 = wubu_lr_wsd(step, total, wf, df, lr_max, ratio, false);
                if (fabs(a1 - a0) > tol) failures++;
            }
            if (w_steps > 0 && w_steps < total) {
                double c0 = wubu_lr_warmup_cosine(w_steps - 1, w_steps,
                                                 total, lr_max, lr_max * ratio);
                double c1 = wubu_lr_warmup_cosine(w_steps, w_steps,
                                                 total, lr_max, lr_max * ratio);
                if (fabs(c1 - c0) > tol) failures++;
            }
            /* Past the terminal step the clamped schedule stays at lr_min. */
            double c0 = wubu_lr_warmup_cosine(total, w_steps,
                                             total, lr_max, lr_max * ratio);
            double c1 = wubu_lr_warmup_cosine(total + 1, w_steps,
                                             total, lr_max, lr_max * ratio);
            if (fabs(c1 - c0) > tol) failures++;
        }
    }

    /* 5k-step sweep: bounded, monotone phases, zero spikes. */
    {
        const int total = 5000;
        const double lr_max = 1e-3;
        const double ratio = 0.1;
        int w_steps = (int)floor(0.05 * (double)total + 0.5);
        const double step_cap = lr_max / (double)w_steps + 1e-12;
        double prev = wubu_lr_wsd(0, total, 0.05, 0.2, lr_max, ratio, false);
        for (int step = 1; step < total; step++) {
            double cur = wubu_lr_wsd(step, total, 0.05, 0.2, lr_max, ratio, false);
            double lo = (step < w_steps) ? 0.0 : lr_max * ratio;
            if (!isfinite(cur) || cur < lo - 1e-15 || cur > lr_max + 1e-15) failures++;
            if (fabs(cur - prev) > step_cap + 1e-12) failures++;
            prev = cur;
        }
        /* Runtime-dispatched AVX2 / AVX-512 warmup ramp vs scalar oracle. */
        double *ramp = (double *)wubu_aligned_alloc(64u, (size_t)w_steps * sizeof(double));
        if (!ramp) {
            failures++;
        } else {
            opt_lr_warmup_ramp(ramp, (size_t)w_steps, lr_max);
            for (int step = 0; step < w_steps; step++) {
                double ref = lr_max * ((double)step + 1.0) / (double)w_steps;
                if (!opt_test_close_rel(ref, ramp[step], 0.0, 1e-12)) failures++;
            }
            wubu_aligned_free(ramp);
        }
    }

    /* Group composition: curvature scaling must be deterministic and bounded. */
    {
        WuBuGroupSchedule groups[3];
        for (int g = 0; g < 3; g++) {
            wubu_group_schedule_default(&groups[g], 1e-3, 0.1);
            groups[g].warmup_frac = 0.1;
            groups[g].decay_frac = 0.2;
            groups[g].use_wsd = (g != 1);
            groups[g].curvature = (double)g;
            groups[g].curvature_ref = 1.0;
        }
        double out[3] = { 0.0, 0.0, 0.0 };
        if (wubu_lr_groups_compose(groups, 3u, 50, 100, out) != 0) failures++;
        for (int g = 0; g < 3; g++) {
            if (!isfinite(out[g]) || out[g] < 0.0 || out[g] > 1e-3 + 1e-15) failures++;
        }
        /* Same schedule, higher curvature must not increase the learning rate. */
        WuBuGroupSchedule c0 = groups[0], c2 = groups[2];
        c0.curvature = 1.0;
        c2.curvature = 4.0;
        if (wubu_lr_group_compose(&c2, 50, 100) > wubu_lr_group_compose(&c0, 50, 100)) failures++;
        double single = wubu_lr_group_compose(&groups[0], 50, 100);
        if (!opt_test_close_rel(single, out[0], 0.0, 1e-15)) failures++;
        if (wubu_lr_groups_compose(NULL, 1u, 0, 10, out) != -1) failures++;
    }
    return failures;
}

static double opt_ref_zclip_step(double *ema_mean, double *ema_var,
                                 uint64_t *steps, double z_thresh, double alpha,
                                 double gnorm)
{
    if (!(z_thresh > 0.0) || !(gnorm > 0.0) || !isfinite(gnorm)) return 1.0;
    if (*steps == 0u) {
        *ema_mean = gnorm;
        *ema_var = 0.0;
        *steps = 1u;
        return 1.0;
    }
    double scale = 1.0;
    double var = (*ema_var > 1e-12) ? *ema_var : 1e-12;
    double cap = *ema_mean + z_thresh * sqrt(var);
    if (*steps >= 5u && gnorm > cap && cap > 1e-9) {
        scale = cap / gnorm;
        if (scale < 0.0) scale = 0.0;
        if (scale > 1.0) scale = 1.0;
    }
    double eff = gnorm * scale;
    double diff = eff - *ema_mean;
    *ema_mean = alpha * *ema_mean + (1.0 - alpha) * eff;
    *ema_var = alpha * *ema_var + (1.0 - alpha) * diff * diff;
    (*steps)++;
    return scale;
}

static int opt_check_zclip(void)
{
    int failures = 0;
    for (int s = 0; s < 4; s++) {
        uint64_t rng = 0x5EED0000ULL + (uint64_t)s;
        WuBuZClipState st;
        wubu_zclip_init(&st, 2.5, 0.9);
        double ema_mean = 0.0, ema_var = 0.0;
        uint64_t steps = 0u;
        for (int i = 0; i < 80; i++) {
            double gnorm = 0.2 + opt_test_rand_unit(&rng) * 1.5;
            if (i == 40) gnorm = 12.0 + (double)s;
            double got = wubu_zclip_scale(&st, gnorm);
            double ref = opt_ref_zclip_step(&ema_mean, &ema_var, &steps, 2.5, 0.9, gnorm);
            if (!opt_test_close_rel(ref, got, 1e-12, 1e-15)) failures++;
            if (!(got >= 0.0 && got <= 1.0)) failures++;
        }
        if (st.clipped_steps == 0u) failures++;
    }
    /* Blocked AVX2 / AVX-512 norm reduction feeding ZClip from an aligned
     * tiled buffer, checked against the scalar oracle. */
    {
        double *buf = (double *)wubu_aligned_alloc(64u, 256u * sizeof(double));
        if (!buf) {
            failures++;
        } else {
            uint64_t rng = 0x5EEDBEEFULL;
            for (int i = 0; i < 256; i++) buf[i] = opt_test_rand_signed(&rng) * 2.0;
            double ref = sqrt(opt_sum_sq_scalar(buf, 256u));
            double got = opt_zclip_grad_norm(buf, 256u);
            if (!opt_test_close_rel(ref, got, 1e-12, 1e-15)) failures++;
            buf[17] = NAN;
            if (opt_zclip_grad_norm(buf, 256u) != 0.0) failures++;
            wubu_aligned_free(buf);
        }
    }
    /* Curvature-aware grouped ZClip: steady norms stay unclipped, a spike is
     * clipped, and a higher curvature estimate tightens the threshold. */
    {
        WuBuZClipGroup zg[2];
        WuBuZClipGrouped st;
        wubu_zclip_grouped_init(&st, zg, 2u, 2.5, 0.9, 0.95, 0.5);
        for (int i = 0; i < 12; i++) {
            (void)wubu_zclip_grouped_scale(&st, 0u, 1.0, 1.0, 0.0);
            (void)wubu_zclip_grouped_scale(&st, 1u, 1.0, 1.0, 0.0);
        }
        double steady = wubu_zclip_grouped_scale(&st, 0u, 1.0, 1.0, 0.0);
        if (fabs(steady - 1.0) > 1e-9) failures++;
        WuBuZClipGroup low[1], high[1];
        WuBuZClipGrouped st_lo, st_hi;
        wubu_zclip_grouped_init(&st_lo, low, 1u, 2.5, 0.9, 0.95, 0.5);
        wubu_zclip_grouped_init(&st_hi, high, 1u, 2.5, 0.9, 0.95, 0.5);
        for (int i = 0; i < 6; i++) {
            (void)wubu_zclip_grouped_scale(&st_lo, 0u, 1.0, 1.0, 0.1);
            (void)wubu_zclip_grouped_scale(&st_hi, 0u, 1.0, 1.0, 4.0);
        }
        double s_lo = wubu_zclip_grouped_scale(&st_lo, 0u, 40.0, 1.0, 0.1);
        double s_hi = wubu_zclip_grouped_scale(&st_hi, 0u, 40.0, 1.0, 4.0);
        if (!(s_lo > 0.0 && s_lo <= 1.0) || !(s_hi > 0.0 && s_hi <= 1.0)) failures++;
        if (s_hi >= s_lo) failures++;
        double layered = wubu_zclip_grouped_scale(&st, 0u, 4.0, 4.0, 0.0);
        if (layered > 1.0 || layered < 0.0) failures++;
    }
    return failures;
}

/* Brute-force double-precision Newton-Schulz reference (no early exit). */
static void opt_ref_ns5(const double *G, size_t rows, size_t cols, int steps,
                        double a, double b, double c, double eps, double *out)
{
    size_t total = rows * cols;
    double n2 = 0.0;
    for (size_t i = 0; i < total; i++) n2 += G[i] * G[i];
    double inv = 1.0 / (sqrt(n2) + (eps > 1e-7 ? eps : 1e-7));
    if (rows <= cols) {
        size_t m = rows, n = cols;
        double *X = (double *)malloc(m * n * sizeof(double));
        double *Xn = (double *)malloc(m * n * sizeof(double));
        double *A = (double *)malloc(m * m * sizeof(double));
        double *A2 = (double *)malloc(m * m * sizeof(double));
        for (size_t i = 0; i < m * n; i++) X[i] = G[i] * inv;
        for (int it = 0; it < steps; it++) {
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < m; j++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < n; k++) acc += X[i * n + k] * X[j * n + k];
                    A[i * m + j] = acc;
                }
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < m; j++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < m; k++) acc += A[i * m + k] * A[k * m + j];
                    A2[i * m + j] = acc;
                }
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < n; j++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < m; k++) {
                        double bv = b * A[i * m + k] + c * A2[i * m + k];
                        acc += bv * X[k * n + j];
                    }
                    Xn[i * n + j] = a * X[i * n + j] + acc;
                }
            memcpy(X, Xn, m * n * sizeof(double));
        }
        memcpy(out, X, m * n * sizeof(double));
        free(X); free(Xn); free(A); free(A2);
    } else {
        size_t m = cols, n = rows;
        double *X = (double *)malloc(m * n * sizeof(double));
        double *Xn = (double *)malloc(m * n * sizeof(double));
        double *A = (double *)malloc(m * m * sizeof(double));
        double *A2 = (double *)malloc(m * m * sizeof(double));
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                X[k * rows + r] = G[r * cols + k] * inv;
        for (int it = 0; it < steps; it++) {
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < m; j++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < n; k++) acc += X[i * n + k] * X[j * n + k];
                    A[i * m + j] = acc;
                }
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < m; j++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < m; k++) acc += A[i * m + k] * A[k * m + j];
                    A2[i * m + j] = acc;
                }
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < n; j++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < m; k++) {
                        double bv = b * A[i * m + k] + c * A2[i * m + k];
                        acc += bv * X[k * n + j];
                    }
                    Xn[i * n + j] = a * X[i * n + j] + acc;
                }
            memcpy(X, Xn, m * n * sizeof(double));
        }
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                out[r * cols + k] = X[k * rows + r];
        free(X); free(Xn); free(A); free(A2);
    }
}

static int opt_check_newton_schulz(void)
{
    int failures = 0;
    const size_t shapes[4][2] = { {8u, 4u}, {4u, 8u}, {8u, 8u}, {12u, 8u} };
    for (int sh = 0; sh < 4; sh++) {
        size_t R = shapes[sh][0], C = shapes[sh][1];
        float *G = (float *)malloc(R * C * sizeof(float));
        float *Gref = (float *)malloc(R * C * sizeof(float));
        double *Gd = (double *)malloc(R * C * sizeof(double));
        double *ref = (double *)malloc(R * C * sizeof(double));
        if (!G || !Gref || !Gd || !ref) {
            free(G); free(Gref); free(Gd); free(ref);
            failures++;
            continue;
        }
        for (int s = 0; s < 3; s++) {
            uint64_t rng = 0xABCD0000ULL + (uint64_t)(s * 17 + sh);
            for (size_t i = 0; i < R * C; i++) {
                double v = opt_test_rand_signed(&rng);
                G[i] = (float)v;
                Gd[i] = v;
            }
            const int steps = 4;
            int iters = -1;
            double residual = -1.0;
            memcpy(Gref, G, R * C * sizeof(float));
            if (wubu_newton_schulz5_converge(Gref, R, C, steps,
                                             k_opt_fallback_ns_a, k_opt_fallback_ns_b,
                                             k_opt_fallback_ns_c, 1e-7, 1e-30,
                                             &iters, &residual) != 0) failures++;
            if (iters != steps) failures++;
            if (!isfinite(residual)) failures++;
            opt_ref_ns5(Gd, R, C, steps, k_opt_fallback_ns_a, k_opt_fallback_ns_b,
                        k_opt_fallback_ns_c, 1e-7, ref);
            for (size_t i = 0; i < R * C; i++) {
                if (!opt_test_close_rel(ref[i], (double)Gref[i], 2e-4, 2e-4)) failures++;
            }

            /* Brute-force Gram orientation oracle. */
            size_t gram_dim = (R < C) ? R : C;
            float *gram = (float *)calloc(gram_dim * gram_dim, sizeof(float));
            if (!gram) { failures++; }
            else {
                bool right = false;
                if (wubu_ns_orient_gram_f64(G, R, C, &right, gram) != 0) failures++;
                if (right != (C < R)) failures++;
                for (size_t i = 0; i < gram_dim; i++)
                    for (size_t j = 0; j < gram_dim; j++) {
                        double acc = 0.0;
                        if (right) {
                            for (size_t r = 0; r < R; r++)
                                acc += (double)G[r * C + i] * (double)G[r * C + j];
                        } else {
                            for (size_t c2 = 0; c2 < C; c2++)
                                acc += (double)G[i * C + c2] * (double)G[j * C + c2];
                        }
                        if (!opt_test_close_rel(acc, (double)gram[i * gram_dim + j], 1e-4, 1e-4))
                            failures++;
                    }
                free(gram);
            }

            /* Auto quintic path must exit with orthogonality residual <= 1e-3. */
            memcpy(Gref, G, R * C * sizeof(float));
            if (wubu_newton_schulz_quintic_auto(Gref, R, C, 1e-7) != 0) failures++;
            double res = wubu_ns_orthogonality_residual(Gref, R, C);
            if (!isfinite(res) || res > 1e-3) failures++;
            /* Convergence-checked path: when the measured residual is already
             * below tol the iteration must early-exit before applying an
             * update and report that residual (<= 5 iteration budget). */
            int conv_iters = -1;
            double conv_res = -1.0;
            memcpy(Gref, G, R * C * sizeof(float));
            if (wubu_newton_schulz5_converge(Gref, R, C, 5,
                                             k_opt_fallback_ns_a, k_opt_fallback_ns_b,
                                             k_opt_fallback_ns_c, 1e-7, 1.0,
                                             &conv_iters, &conv_res) != 0) failures++;
            if (conv_iters != 0) failures++;
            if (!isfinite(conv_res) || conv_res <= 0.0 || conv_res >= 1.0) failures++;
        }
        free(G); free(Gref); free(Gd); free(ref);
    }
    return failures;
}

static int opt_check_muon_post(void)
{
    int failures = 0;
    const size_t shapes[3][2] = { {6u, 10u}, {1u, 5u}, {9u, 9u} };
    for (int sh = 0; sh < 3; sh++) {
        size_t R = shapes[sh][0], C = shapes[sh][1];
        size_t n = R * C;
        float *up = (float *)malloc(n * sizeof(float));
        float *a = (float *)malloc(n * sizeof(float));
        float *b = (float *)malloc(n * sizeof(float));
        double *gr = (double *)malloc(n * sizeof(double));
        float *rv_a = (float *)calloc(R, sizeof(float));
        float *rv_b = (float *)calloc(R, sizeof(float));
        if (!up || !a || !b || !gr || !rv_a || !rv_b) {
            free(up); free(a); free(b); free(gr); free(rv_a); free(rv_b);
            failures++;
            continue;
        }
        for (int s = 0; s < 4; s++) {
            uint64_t rng = 0x1357ULL + (uint64_t)(s * 31 + sh);
            for (size_t i = 0; i < n; i++) {
                up[i] = (float)(opt_test_rand_signed(&rng) * 1.5);
                gr[i] = opt_test_rand_signed(&rng) * 1.5;
            }
            memcpy(a, up, n * sizeof(float));
            memcpy(b, up, n * sizeof(float));
            memset(rv_a, 0, R * sizeof(float));
            memset(rv_b, 0, R * sizeof(float));

            double frac_ref = wubu_cautious_mask_apply(a, gr, n);
            wubu_normuon_row_normalize(a, rv_a, R, C, 0.95, 1e-8);
            wubu_muon_io_scale(a, R, C, 0.75);

            WuBuMuonPostStats st;
            memset(&st, 0, sizeof(st));
            if (wubu_muon_post_fused(b, gr, rv_b, R, C, 0.95, 1e-8, 0.75, &st) != 0)
                failures++;
            if (memcmp(a, b, n * sizeof(float)) != 0) failures++;
            if (memcmp(rv_a, rv_b, R * sizeof(float)) != 0) failures++;
            if (!opt_test_close_rel(frac_ref, st.active_frac, 0.0, 1e-15)) failures++;
            if (!(st.active_frac >= 0.0 && st.active_frac <= 1.0)) failures++;
        }
        free(up); free(a); free(b); free(gr); free(rv_a); free(rv_b);
    }
    /* Independent brute-force oracle for the three Muon post-processing
     * primitives over multiple seeds: sign-agreement mask, row-variance
     * normalization, and Io row-RMS cap. */
    {
        const size_t R = 4u, C = 5u, n = 20u;
        for (int s = 0; s < 4; s++) {
            uint64_t rng = 0x2468ULL + (uint64_t)s;
            float src[20], u[20], rn[20], io[20];
            double gr[20];
            for (size_t i = 0; i < n; i++) {
                src[i] = (float)(opt_test_rand_signed(&rng) * 1.5);
                u[i] = src[i];
                rn[i] = src[i];
                io[i] = src[i];
                gr[i] = opt_test_rand_signed(&rng) * 1.5;
            }
            /* 1. Cautious mask brute force. */
            double active = 0.0;
            for (size_t i = 0; i < n; i++) {
                double uv = (double)u[i], gv = gr[i];
                if (isfinite(uv) && isfinite(gv) && uv * gv > 0.0) active += 1.0;
            }
            double frac = wubu_cautious_mask_apply(u, gr, n);
            if (!opt_test_close_rel(active / (double)n, frac, 0.0, 1e-15)) failures++;
            double mscale = (active > 0.0) ? ((double)n / active) : 1.0;
            if (mscale > 4.0) mscale = 4.0;
            for (size_t i = 0; i < n; i++) {
                double uv = (double)src[i], gv = gr[i];
                int keep = isfinite(uv) && isfinite(gv) && uv * gv > 0.0;
                double want = (keep && active > 0.0) ? uv * mscale : 0.0;
                if (!opt_test_close_rel(want, (double)u[i], 1e-6, 1e-7)) failures++;
            }
            /* 2. Row-normalization brute force from the pre-mask copy. */
            float rv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            wubu_normuon_row_normalize(rn, rv, R, C, 0.95, 1e-8);
            double row_ms[4], sum_var = 0.0;
            for (size_t r = 0; r < R; r++) {
                double ms = 0.0;
                for (size_t c = 0; c < C; c++) {
                    double v = (double)src[r * C + c];
                    ms += v * v;
                }
                row_ms[r] = ms / (double)C;
                sum_var += row_ms[r];
            }
            double grms = sqrt(sum_var / (double)R + 1e-8);
            for (size_t r = 0; r < R; r++) {
                double rscale = grms / sqrt(row_ms[r] + 1e-8);
                for (size_t c = 0; c < C; c++) {
                    double want = (double)src[r * C + c] * rscale;
                    if (!opt_test_close_rel(want, (double)rn[r * C + c], 1e-5, 1e-6)) failures++;
                }
            }
            /* 3. Io row-RMS cap brute force. */
            wubu_muon_io_scale(io, R, C, 0.75);
            for (size_t r = 0; r < R; r++) {
                double ms = 0.0;
                for (size_t c = 0; c < C; c++) {
                    double v = (double)src[r * C + c];
                    ms += v * v;
                }
                double rms = sqrt(ms / (double)C + 1e-12);
                double sc = (rms > 0.75) ? (0.75 / rms) : 1.0;
                for (size_t c = 0; c < C; c++) {
                    double want = (double)src[r * C + c] * sc;
                    if (!opt_test_close_rel(want, (double)io[r * C + c], 1e-5, 1e-6)) failures++;
                }
            }
        }
    }
    return failures;
}

static int opt_check_holo_and_clip(void)
{
    int failures = 0;
    /* Compensated fixed-point accumulation vs long-double reference. */
    {
        uint64_t rng = 0xC0FFEEULL;
        WuBuHoloGrad hg;
        wubu_holo_zero(&hg, 1);
        WuBuHoloFixedAccum fa;
        wubu_holo_fixed_zero(&fa, 1);
        long double ref = 0.0L;
        for (int i = 0; i < 2000; i++) {
            double g = opt_test_rand_signed(&rng) * (double)(1 + (i % 7));
            wubu_holo_add(&hg, g);
            wubu_holo_fixed_add(&fa, g);
            ref += (long double)g;
        }
        double got = wubu_holo_reconstruct(&hg);
        double got_fixed = wubu_holo_fixed_reconstruct(&fa);
        if (!opt_test_close_rel((double)ref, got, 1e-9, 1e-7)) failures++;
        if (!opt_test_close_rel((double)ref, got_fixed, 1e-9, 1e-7)) failures++;
    }
    /* Fused clip + step vs explicit clip then step. */
    {
        const size_t d = 64u;
        double x[64], g[64], p0[64], p1[64];
        uint64_t rng = 0xBEEFULL;
        for (size_t i = 0; i < d; i++) {
            x[i] = opt_test_rand_signed(&rng) * 0.3;
            g[i] = opt_test_rand_signed(&rng) * 2.0;
            p0[i] = opt_test_rand_signed(&rng);
        }
        memcpy(p1, p0, sizeof(p0));
        double g2[64];
        memcpy(g2, g, sizeof(g));
        double n0 = wubu_hclip_tangent(0.4, x, g2, d, 0.5);
        for (size_t i = 0; i < d; i++) p0[i] -= 0.1 * g2[i];
        double n1 = wubu_hclip_apply_update(p1, x, g, d, 0.4, 0.5, 0.1);
        if (!opt_test_close_rel(n0, n1, 1e-9, 1e-12)) failures++;
        for (size_t i = 0; i < d; i++) {
            if (!opt_test_close_rel(p0[i], p1[i], 1e-9, 1e-12)) failures++;
            if (!opt_test_close_rel(g2[i], g[i], 1e-9, 1e-12)) failures++;
        }
    }
    /* Independent brute-force oracle for wubu_hclip_tangent over multiple
     * seeds and unaligned shapes: pre-clip norm is ||g||_E / lam(x) and the
     * clipped vector must satisfy ||g_R||_x <= max_riem_norm. */
    {
        const size_t dims[8] = { 1u, 2u, 3u, 5u, 7u, 8u, 17u, 64u };
        for (int s = 0; s < 8; s++) {
            uint64_t rng = 0x5A1C0000ULL + (uint64_t)s;
            size_t d = dims[s];
            double x[64], g[64], g_ref[64];
            double xsq = 0.0;
            for (size_t i = 0; i < d; i++) {
                x[i] = opt_test_rand_signed(&rng) * 0.2;
                xsq += x[i] * x[i];
                g[i] = opt_test_rand_signed(&rng) * 3.0;
                g_ref[i] = g[i];
            }
            double c = 0.25 + 0.5 * opt_test_rand_unit(&rng);
            double cap = 0.05 + 2.0 * opt_test_rand_unit(&rng);
            double denom = 1.0 - c * xsq;
            if (denom < 1e-12) denom = 1e-12;
            double lam = 2.0 / denom;
            double gnorm = sqrt(opt_sum_sq_scalar(g_ref, d));
            double ref_norm = gnorm / lam;
            double got_norm = wubu_hclip_tangent(c, x, g, d, cap);
            if (!opt_test_close_rel(ref_norm, got_norm, 1e-9, 1e-12)) failures++;
            double scale = (ref_norm > cap && ref_norm > 1e-12) ? (cap / ref_norm) : 1.0;
            for (size_t i = 0; i < d; i++) {
                double want = g_ref[i] * scale;
                if (!opt_test_close_rel(want, g[i], 1e-9, 1e-12)) failures++;
            }
            double post_norm = sqrt(opt_sum_sq_scalar(g, d)) / lam;
            if (ref_norm > cap && post_norm > cap + 1e-9) failures++;
        }
    }
    return failures;
}

static int opt_fuzz_corpus(void)
{
    int failures = 0;
    const double nan_v = NAN;
    const double inf_v = INFINITY;

    /* LR schedules: malformed fractions, extreme steps, empty totals. */
    if (!isfinite(wubu_lr_wsd(0, 0, 0.1, 0.2, 1e-3, 0.1, false))) failures++;
    if (!isfinite(wubu_lr_wsd(-5, 10, nan_v, inf_v, 1e-3, 0.1, false))) failures++;
    if (!isfinite(wubu_lr_wsd(1000000, 100, 0.5, 0.5, 1e-3, 0.1, true))) failures++;
    if (wubu_lr_wsd(0, 10, 0.1, 0.2, nan_v, 0.1, false) != 0.0) failures++;
    if (!isfinite(wubu_lr_warmup_cosine(0, 100, 10, 1e-3, 1e-4))) failures++;
    if (!isfinite(wubu_lr_warmup_cosine(-100, -100, -100, 1e-3, 1e-4))) failures++;
    if (wubu_lr_warmup_cosine(0, 0, 10, inf_v, 0.0) != 0.0) failures++;
    if (wubu_lr_warmup_cosine(5, 2, 10, 1e-3, 1e-4) > 1e-3 + 1e-12) failures++;
    if (wubu_lr_warmup_cosine(5, 2, 10, 1e-3, 1e-4) < 1e-4 - 1e-12) failures++;

    /* Curvature scaling / group composition. */
    double cs = wubu_curvature_scale(nan_v, nan_v, nan_v, nan_v, nan_v);
    if (!(cs > 0.0 && cs <= 1.0)) failures++;
    WuBuGroupSchedule gs;
    wubu_group_schedule_default(&gs, nan_v, nan_v);
    if (!isfinite(wubu_lr_group_compose(&gs, 0, 100))) failures++;
    if (wubu_lr_group_compose(NULL, 0, 100) != 0.0) failures++;
    double lrs[2] = { 0.0, 0.0 };
    if (wubu_lr_groups_compose(NULL, 2u, 0, 10, lrs) != -1) failures++;
    if (wubu_lr_groups_compose(&gs, 2u, 0, 10, NULL) != -1) failures++;

    /* ZClip: NULL, disabled, malformed EMA state, NaN/Inf norms. */
    if (wubu_zclip_scale(NULL, 1.0) != 1.0) failures++;
    WuBuZClipState zs;
    wubu_zclip_init(&zs, 0.0, 0.9);
    if (wubu_zclip_scale(&zs, 10.0) != 1.0) failures++;
    wubu_zclip_init(&zs, 2.5, 0.9);
    zs.ema_mean = nan_v; zs.ema_var = -1.0; zs.steps = 3u;
    if (wubu_zclip_scale(&zs, 1.0) != 1.0) failures++;
    if (wubu_zclip_scale(&zs, nan_v) != 1.0) failures++;
    if (wubu_zclip_scale(&zs, -1.0) != 1.0) failures++;
    if (wubu_zclip_scale(&zs, 0.0) != 1.0) failures++;

    WuBuZClipGroup zg[3];
    WuBuZClipGrouped zgs;
    wubu_zclip_grouped_init(&zgs, zg, 3u, 2.5, 0.9, 0.95, 0.5);
    if (wubu_zclip_grouped_scale(&zgs, 99u, 1.0, 1.0, 0.0) != 1.0) failures++;
    if (wubu_zclip_grouped_scale(NULL, 0u, 1.0, 1.0, 0.0) != 1.0) failures++;
    double zscale = wubu_zclip_grouped_scale(&zgs, 0u, nan_v, nan_v, nan_v);
    if (!(zscale >= 0.0 && zscale <= 1.0)) failures++;

    /* Newton-Schulz: NULL, zero dims, overflow, NaN coefficient/matrix. */
    float small[16];
    for (int i = 0; i < 16; i++) small[i] = (float)(i + 1) * 0.1f;
    if (wubu_newton_schulz5(NULL, 2u, 2u, 5, 1.5, -0.5, 0.0, 1e-7) != -1) failures++;
    if (wubu_newton_schulz5(small, 0u, 2u, 5, 1.5, -0.5, 0.0, 1e-7) != -1) failures++;
    if (wubu_newton_schulz5(small, 2u, 0u, 5, 1.5, -0.5, 0.0, 1e-7) != -1) failures++;
    if (wubu_newton_schulz5(small, 2u, 2u, -1, 1.5, -0.5, 0.0, 1e-7) != -1) failures++;
    if (wubu_newton_schulz5(small, SIZE_MAX, 2u, 5, 1.5, -0.5, 0.0, 1e-7) != -1) failures++;
    if (wubu_newton_schulz5(small, 2u, 2u, 4, nan_v, nan_v, nan_v, nan_v) != 0) failures++;
    for (int i = 0; i < 4; i++)
        if (!isfinite(small[i])) failures++;
    {
        float bad[4] = { nan_v, 0.0f, inf_v, 1.0f };
        if (wubu_newton_schulz5(bad, 2u, 2u, 4, 1.5, -0.5, 0.0, 1e-7) != 0) failures++;
        if (wubu_newton_schulz_quintic_auto(bad, 2u, 2u, 1e-7) != -1) failures++;
        float z4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (wubu_newton_schulz5(z4, 2u, 2u, 4, 1.5, -0.5, 0.0, 1e-7) != 0) failures++;
        bool right = false;
        float gram[4];
        if (wubu_ns_orient_gram_f64(NULL, 2u, 2u, &right, gram) != -1) failures++;
        if (wubu_ns_orient_gram_f64(bad, 2u, 2u, &right, gram) != -1) failures++;
        for (int i = 0; i < 4; i++)
            if (!isfinite(gram[i])) failures++;
    }

    /* Holo / clip malformed inputs. */
    int64_t q = 0;
    double r = 0.0;
    wubu_holo_decompose(nan_v, &q, &r);
    if (!isfinite(r)) failures++;
    wubu_holo_decompose(inf_v, &q, &r);
    if (!isfinite(r)) failures++;
    wubu_holo_decompose(1e300, &q, &r);
    if (!isfinite(r)) failures++;
    wubu_holo_zero(NULL, 10u);
    wubu_holo_add(NULL, 1.0);
    if (wubu_holo_reconstruct(NULL) != 0.0) failures++;

    double gd[4] = { 1.0, nan_v, 2.0, 3.0 };
    double xd[4] = { 0.1, 0.2, 0.3, 0.4 };
    if (wubu_hclip_tangent(0.5, xd, gd, 4u, 1.0) != 0.0) failures++;
    for (int i = 0; i < 4; i++)
        if (gd[i] != 0.0) failures++;
    if (wubu_hclip_tangent(0.5, NULL, gd, 4u, 1.0) != 0.0) failures++;
    if (wubu_hclip_tangent(0.5, xd, NULL, 4u, 1.0) != 0.0) failures++;
    if (wubu_hclip_tangent(0.5, xd, gd, 0u, 1.0) != 0.0) failures++;
    if (wubu_hclip_tangent(nan_v, xd, gd, 4u, 1.0) != 0.0) failures++;
    if (wubu_hclip_tangent(0.5, xd, gd, 4u, -1.0) != 0.0) failures++;
    if (wubu_hclip_apply_update(NULL, NULL, gd, 0u, 0.5, 1.0, 0.1) != 0.0) failures++;

    /* Muon fused post-processing: NULL/zero/overflow. */
    float ub[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    double gb[4] = { 1.0, 1.0, 1.0, 1.0 };
    float rv[2] = { 0.0f, 0.0f };
    WuBuMuonPostStats mst;
    if (wubu_muon_post_fused(NULL, gb, rv, 2u, 2u, 0.95, 1e-8, 1.0, &mst) != -1) failures++;
    if (wubu_muon_post_fused(ub, NULL, rv, 2u, 2u, 0.95, 1e-8, 1.0, &mst) != -1) failures++;
    if (wubu_muon_post_fused(ub, gb, NULL, 2u, 2u, 0.95, 1e-8, 1.0, &mst) != -1) failures++;
    if (wubu_muon_post_fused(ub, gb, rv, 0u, 2u, 0.95, 1e-8, 1.0, &mst) != -1) failures++;
    if (wubu_muon_post_fused(ub, gb, rv, SIZE_MAX, 2u, 0.95, 1e-8, 1.0, &mst) != -1) failures++;
    if (wubu_muon_post_fused(ub, gb, rv, 2u, 2u, nan_v, nan_v, nan_v, &mst) != 0) failures++;
    for (int i = 0; i < 4; i++)
        if (!isfinite(ub[i])) failures++;

    /* Malformed individual Muon helpers must stay finite and silent. */
    wubu_cautious_mask_apply(NULL, gb, 4u);
    wubu_cautious_mask_apply(ub, NULL, 4u);
    if (wubu_cautious_mask_apply(ub, gb, 0u) != 1.0) failures++;
    wubu_normuon_row_normalize(NULL, rv, 2u, 2u, 0.95, 1e-8);
    wubu_normuon_row_normalize(ub, NULL, 2u, 2u, 0.95, 1e-8);
    wubu_normuon_row_normalize(ub, rv, 0u, 2u, 0.95, 1e-8);
    wubu_normuon_row_normalize(ub, rv, 2u, 2u, nan_v, nan_v);
    wubu_muon_io_scale(NULL, 2u, 2u, 1.0);
    wubu_muon_io_scale(ub, 2u, 2u, nan_v);
    wubu_muon_io_scale(ub, 2u, 2u, -1.0);
    for (int i = 0; i < 4; i++)
        if (!isfinite(ub[i])) failures++;

    /* Deterministic malformed/extreme-scale fuzz corpus (GAP-0104): every
     * boundary shape and extreme magnitude flows through the public entry
     * points with zero NaN/Inf leakage and zero memory faults. */
    {
        const double mags[8] = { 0.0, 1e-300, -1e-300, 1e-6, 1.0, -1.0, 1e18, -1e18 };
        uint64_t rng = 0xF00D5EEDULL;
        for (int i = 0; i < 2048; i++) {
            uint64_t v = opt_test_rng_next(&rng);
            double gv = mags[v & 7u];
            if (((v >> 8) & 7u) == 0u) gv = nan_v;
            if (((v >> 8) & 7u) == 1u) gv = inf_v;
            if (((v >> 8) & 7u) == 2u) gv = -inf_v;
            int64_t q = 0;
            double r = 0.0;
            wubu_holo_decompose(gv, &q, &r);
            if (!isfinite(r) || r > WUBU_PI || r <= -WUBU_PI) failures++;
            WuBuHoloGrad hg = { q, r };
            if (!isfinite(wubu_holo_reconstruct(&hg))) failures++;
            WuBuHoloFixedAccum fa;
            wubu_holo_fixed_zero(&fa, 1u);
            wubu_holo_fixed_add(&fa, gv);
            if (!isfinite(wubu_holo_fixed_reconstruct(&fa))) failures++;

            size_t d = (size_t)(v % 9u);
            double x[9], g[9];
            for (size_t k = 0; k < d; k++) {
                x[k] = opt_test_rand_signed(&rng) * 0.4;
                g[k] = (opt_test_rand_signed(&rng)) * 2.0;
            }
            double c = (((v >> 16) & 3u) == 0u) ? nan_v : 0.5;
            double cap = (((v >> 18) & 3u) == 0u) ? nan_v : 1.0;
            double norm = wubu_hclip_tangent(c, x, g, d, cap);
            if (!isfinite(norm)) failures++;
            for (size_t k = 0; k < d; k++) if (!isfinite(g[k])) failures++;
        }
        /* Extreme winding saturation must never trigger signed-overflow UB. */
        WuBuHoloGrad hs;
        wubu_holo_zero(&hs, 1u);
        for (int i = 0; i < 64; i++) wubu_holo_add(&hs, 1e19);
        if (!isfinite(wubu_holo_reconstruct(&hs))) failures++;
        WuBuHoloFixedAccum fs;
        wubu_holo_fixed_zero(&fs, 1u);
        for (int i = 0; i < 64; i++) wubu_holo_fixed_add(&fs, 1e19);
        if (!isfinite(wubu_holo_fixed_reconstruct(&fs))) failures++;
    }

    return failures;
}

static int opt_check_compact_and_scratch(void)
{
    int failures = 0;
    /* Holomorphic int8 compact encoding: <=2% row-relative error and
     * decode -> re-encode idempotency (bit-exact bytes and scales). */
    {
        uint64_t rng = 0xC0DE0001ULL;
        enum { R = 9, C = 13 };
        double src[R * C], dec[R * C];
        int8_t q1[R * C], q2[R * C];
        float s1[R], s2[R];
        for (size_t i = 0; i < (size_t)R * C; i++)
            src[i] = opt_test_rand_signed(&rng) * 3.0;
        for (size_t c = 0; c < (size_t)C; c++) src[c] = 0.0;
        if (wubu_holo_q8_encode(src, R, C, q1, s1) != 0) failures++;
        if (wubu_holo_q8_decode(q1, R, C, s1, dec) != 0) failures++;
        double max_err = 0.0;
        for (size_t r = 0; r < (size_t)R; r++) {
            double peak = opt_row_max_abs_f64(src + r * C, C);
            if (peak <= 0.0) continue;
            for (size_t c = 0; c < (size_t)C; c++) {
                double e = fabs(dec[r * C + c] - src[r * C + c]) / peak;
                if (e > max_err) max_err = e;
            }
        }
        if (!(max_err <= 0.02)) failures++;
        if (wubu_holo_q8_encode(dec, R, C, q2, s2) != 0) failures++;
        if (memcmp(q1, q2, sizeof(q1)) != 0) failures++;
        for (size_t r = 0; r < (size_t)R; r++)
            if (memcmp(&s1[r], &s2[r], sizeof(float)) != 0) failures++;
        /* Ternary variant roundtrip is idempotent too. */
        if (wubu_holo_ternary_encode(src, R, C, q1, s1) != 0) failures++;
        if (wubu_holo_ternary_decode(q1, R, C, s1, dec) != 0) failures++;
        if (wubu_holo_ternary_encode(dec, R, C, q2, s2) != 0) failures++;
        if (memcmp(q1, q2, sizeof(q1)) != 0) failures++;
    }
    /* Newton-Schulz int8 compact encoding: <=2% error and idempotent. */
    {
        uint64_t rng = 0xC0DE0002ULL;
        enum { R = 11, C = 17 };
        float G[R * C], dec[R * C];
        int8_t q1[R * C], q2[R * C];
        float s1[R], s2[R];
        for (size_t i = 0; i < (size_t)R * C; i++)
            G[i] = (float)(opt_test_rand_signed(&rng) * 2.0);
        if (wubu_ns_q8_encode(G, R, C, q1, s1) != 0) failures++;
        if (wubu_ns_q8_decode(q1, R, C, s1, dec) != 0) failures++;
        double max_err = 0.0;
        for (size_t r = 0; r < (size_t)R; r++) {
            double peak = 0.0;
            for (size_t c = 0; c < (size_t)C; c++) {
                double a = fabs((double)G[r * C + c]);
                if (a > peak) peak = a;
            }
            if (peak <= 0.0) continue;
            for (size_t c = 0; c < (size_t)C; c++) {
                double e = fabs((double)dec[r * C + c] - (double)G[r * C + c]) / peak;
                if (e > max_err) max_err = e;
            }
        }
        if (!(max_err <= 0.02)) failures++;
        if (wubu_ns_q8_encode(dec, R, C, q2, s2) != 0) failures++;
        if (memcmp(q1, q2, sizeof(q1)) != 0) failures++;
        for (size_t r = 0; r < (size_t)R; r++)
            if (memcmp(&s1[r], &s2[r], sizeof(float)) != 0) failures++;
    }
    /* Compact LR table: <=2% relative error against the canonical schedule. */
    {
        enum { TOTAL = 200 };
        uint8_t tab[TOTAL + 1];
        float log_min = 0.0f, log_step = 0.0f;
        if (wubu_lr_q8_table_build(TOTAL, 0.1, 0.3, 1e-3, 0.1, false,
                                   tab, &log_min, &log_step) != 0) failures++;
        double max_err = 0.0;
        for (int step = 0; step <= TOTAL; step++) {
            double ref = wubu_lr_wsd(step, TOTAL, 0.1, 0.3, 1e-3, 0.1, false);
            double got = wubu_lr_q8_table_get(tab, TOTAL, log_min, log_step, step);
            if (ref > 0.0) {
                double e = fabs(got - ref) / ref;
                if (e > max_err) max_err = e;
            }
        }
        if (!(max_err <= 0.02)) failures++;
        if (wubu_lr_q8_table_get(NULL, TOTAL, log_min, log_step, 0) != 0.0) failures++;
        if (wubu_lr_q8_table_get(tab, TOTAL, log_min, log_step, TOTAL + 1) != 0.0) failures++;
    }
    /* Caller-provided bounded scratch paths must be bit-identical to the
     * internally-allocated Newton-Schulz paths. */
    {
        enum { R = 16, C = 24 };
        size_t need = wubu_ns_scratch_floats(R, C);
        size_t need_gram = wubu_ns_gram_scratch_floats(R, C);
        size_t scratch_n = (need > need_gram) ? need : need_gram;
        if (need == 0u || need_gram == 0u) failures++;
        float *G = (float *)malloc((size_t)R * C * sizeof(float));
        float *Gs = (float *)malloc((size_t)R * C * sizeof(float));
        float *scratch = (float *)wubu_aligned_alloc(64u, scratch_n * sizeof(float));
        if (!G || !Gs || !scratch) failures++;
        else {
            uint64_t rng = 0xC0DE0003ULL;
            for (size_t i = 0; i < (size_t)R * C; i++)
                G[i] = Gs[i] = (float)opt_test_rand_signed(&rng);
            int it1 = -1, it2 = -1;
            double r1 = -1.0, r2 = -1.0;
            if (wubu_newton_schulz5_converge(G, R, C, 5, k_opt_fallback_ns_a,
                                             k_opt_fallback_ns_b, k_opt_fallback_ns_c,
                                             1e-7, 1e-4, &it1, &r1) != 0) failures++;
            if (wubu_newton_schulz5_converge_scratch(
                    Gs, R, C, 5, k_opt_fallback_ns_a, k_opt_fallback_ns_b,
                    k_opt_fallback_ns_c, 1e-7, 1e-4, &it2, &r2,
                    scratch, need) != 0) failures++;
            if (memcmp(G, Gs, (size_t)R * C * sizeof(float)) != 0) failures++;
            if (it1 != it2) failures++;
            /* Aspect-aware quintic Gram path: same bitwise result with and
             * without caller-provided scratch. */
            for (size_t i = 0; i < (size_t)R * C; i++)
                G[i] = Gs[i] = (float)opt_test_rand_signed(&rng);
            if (wubu_newton_schulz_quintic_auto(G, R, C, 1e-7) != 0) failures++;
            if (wubu_newton_schulz_quintic_auto_scratch(
                    Gs, R, C, 1e-7, scratch, need_gram) != 0) failures++;
            if (memcmp(G, Gs, (size_t)R * C * sizeof(float)) != 0) failures++;
        }
        free(G); free(Gs); wubu_aligned_free(scratch);
    }
    /* Blocked/dispatched Gram accumulation must match the brute-force oracle
     * for non-multiple-of-tile shapes in both orientations. */
    {
        const size_t shapes[3][2] = { {37u, 53u}, {53u, 37u}, {64u, 64u} };
        for (int s = 0; s < 3; s++) {
            size_t R = shapes[s][0], C = shapes[s][1];
            float *A = (float *)malloc(R * C * sizeof(float));
            if (!A) { failures++; continue; }
            uint64_t rng = 0xC0DE1000ULL + (uint64_t)s;
            for (size_t i = 0; i < R * C; i++)
                A[i] = (float)(opt_test_rand_signed(&rng) * 0.5);
            for (int right = 0; right < 2; right++) {
                size_t dim = right ? C : R;
                float *gram = (float *)calloc(dim * dim, sizeof(float));
                if (!gram) { failures++; continue; }
                if (wubu_ns_gram_f64_accum(A, R, C, right != 0, gram) != 0) failures++;
                for (size_t i = 0; i < dim; i += 5) {
                    for (size_t j = 0; j < dim; j += 5) {
                        double ref = 0.0;
                        if (right) {
                            for (size_t r = 0; r < R; r++)
                                ref += (double)A[r * C + i] * (double)A[r * C + j];
                        } else {
                            for (size_t c = 0; c < C; c++)
                                ref += (double)A[i * C + c] * (double)A[j * C + c];
                        }
                        if (!opt_test_close_rel(ref, (double)gram[i * dim + j], 1e-4, 1e-4))
                            failures++;
                    }
                }
                free(gram);
            }
            free(A);
        }
    }
    /* Runtime tunables: defaults restore cleanly and malformed overrides are
     * rejected without touching the active configuration. */
    {
        WuBuOptTunables saved, cfg;
        wubu_opt_tunables_defaults(&saved);
        if (wubu_opt_tunables_configure(NULL) != -1) failures++;
        cfg = saved; cfg.ns_tol = 0.0;
        if (wubu_opt_tunables_configure(&cfg) != -1) failures++;
        cfg = saved; cfg.muon_mask_cap = 0.5;
        if (wubu_opt_tunables_configure(&cfg) != -1) failures++;
        cfg = saved; cfg.normuon_beta2 = 1.0;
        if (wubu_opt_tunables_configure(&cfg) != -1) failures++;
        if (wubu_opt_tunables_configure(&saved) != 0) failures++;
    }
    return failures;
}

static int opt_check_ns_inv_sqrt(void)
{
    int failures = 0;
    const size_t n = 4u;
    double A[16], P[16];
    /* Identity */
    memset(A, 0, sizeof(A));
    for (size_t i = 0; i < n; i++) A[i * n + i] = 1.0;
    if (wubu_ns_inv_sqrt(A, n, P, 0, 1e-12) != 0) failures++;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++)
            if (!opt_test_close_rel((i == j) ? 1.0 : 0.0, P[i * n + j], 1e-8, 1e-8))
                failures++;
    /* Diagonal SPD */
    const double d[4] = { 1.0, 4.0, 9.0, 16.0 };
    memset(A, 0, sizeof(A));
    for (size_t i = 0; i < n; i++) A[i * n + i] = d[i];
    if (wubu_ns_inv_sqrt(A, n, P, 0, 1e-12) != 0) failures++;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double ref = (i == j) ? 1.0 / sqrt(d[i]) : 0.0;
            if (!opt_test_close_rel(ref, P[i * n + j], 1e-5, 1e-5)) failures++;
        }
    /* Random SPD A = M^T M + 0.25 I */
    double M[16], AP[16], PAP[16];
    uint64_t rng = 0x5A5A1234ULL;
    for (size_t i = 0; i < 16; i++) M[i] = opt_test_rand_signed(&rng);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++) s += M[k * n + i] * M[k * n + j];
            A[i * n + j] = s + ((i == j) ? 0.25 : 0.0);
        }
    if (wubu_ns_inv_sqrt(A, n, P, 0, 1e-13) != 0) failures++;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++) s += P[i * n + k] * A[k * n + j];
            AP[i * n + j] = s;
        }
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t k = 0; k < n; k++) s += AP[i * n + k] * P[k * n + j];
            PAP[i * n + j] = s;
            double ref = (i == j) ? 1.0 : 0.0;
            if (!opt_test_close_rel(ref, PAP[i * n + j], 1e-5, 1e-5)) failures++;
        }
    /* Fail-closed: empty, NULL, zero, non-finite, asymmetric */
    if (wubu_ns_inv_sqrt(NULL, n, P, 0, 1e-9) != -1) failures++;
    if (wubu_ns_inv_sqrt(A, 0u, P, 0, 1e-9) != -1) failures++;
    if (wubu_ns_inv_sqrt(A, n, NULL, 0, 1e-9) != -1) failures++;
    memset(M, 0, sizeof(M));
    if (wubu_ns_inv_sqrt(M, n, P, 0, 1e-9) != -1) failures++;
    A[3] = NAN;
    if (wubu_ns_inv_sqrt(A, n, P, 0, 1e-9) != -1) failures++;
    A[3] = 0.0; A[1] = 1.0;
    memset(A, 0, sizeof(A));
    for (size_t i = 0; i < n; i++) A[i * n + i] = 1.0;
    A[1] = 1.0;
    if (wubu_ns_inv_sqrt(A, n, P, 0, 1e-9) != -1) failures++;
    return failures;
}

int wubu_opt_selftest(void)
{
    int failures = 0;
    failures += opt_check_lr_schedules();
    failures += opt_check_zclip();
    failures += opt_check_newton_schulz();
    failures += opt_check_ns_inv_sqrt();
    failures += opt_check_muon_post();
    failures += opt_check_holo_and_clip();
    failures += opt_check_compact_and_scratch();
    failures += opt_fuzz_corpus();
    return failures;
}
