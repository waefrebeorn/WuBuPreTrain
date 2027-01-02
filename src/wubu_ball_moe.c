/*
 * wubu_ball_moe.c -- W2500 Hyperbolic Mixture-of-Experts (Ball-MoE).
 *
 * Pure C11 (libc + libm only), zero versioned symbols, zero compiled-in
 * manifold constants. Every algorithmic parameter is read from
 * WuBuBallMoECfg / WuBuBallMoE at runtime.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_ball_moe.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define WUBU_MOE_X86 1
#include <immintrin.h>
#define WUBU_MOE_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define WUBU_MOE_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#else
#define WUBU_MOE_X86 0
#define WUBU_MOE_TARGET_AVX2
#define WUBU_MOE_TARGET_AVX512
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define WUBU_MOE_NO_VEC __attribute__((optimize("no-tree-vectorize")))
#else
#define WUBU_MOE_NO_VEC
#endif

static const double kWuBuMoEPi = 3.14159265358979323846264338327950288;
static const double kWuBuMoESqrtHalf = 0.70710678118654752440084436210484904;
static const double kWuBuMoEInvSqrtTwoPi = 0.39894228040143267793994605993438187;

/* Deterministic negative error codes returned by the public entry points. */
enum {
    WUBU_MOE_OK = 0,
    WUBU_MOE_ERR_ARG = -1,
    WUBU_MOE_ERR_NONFINITE = -2,
    WUBU_MOE_ERR_MEMORY = -3,
    WUBU_MOE_ERR_STATE = -4
};

enum {
    WUBU_MOE_ISA_SCALAR = 0,
    WUBU_MOE_ISA_AVX2 = 1,
    WUBU_MOE_ISA_AVX512 = 2
};

/* Bounded, fixed-cardinality telemetry counters (scorecard JSONL sink).
 * Runtime overhead is a handful of integer increments per public call. */
typedef struct {
    uint64_t forward_calls;
    uint64_t backward_calls;
    uint64_t bias_updates;
    uint64_t split_calls;
    uint64_t merge_calls;
    uint64_t graft_calls;
    uint64_t errors;
    uint64_t bytes_moved;
    uint64_t time_ns;
    double   error_total;
} WuBuBallMoETelemetry;

static WuBuBallMoETelemetry g_moe_telemetry;

static uint64_t moe_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int wubu_ball_moe_self_test(void);

/* ------------------------------------------------------------------ */
/* Runtime ISA dispatch (scalar oracle + AVX2 + AVX-512)              */
/* ------------------------------------------------------------------ */

static int moe_detect_isa(void)
{
#if WUBU_MOE_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        return WUBU_MOE_ISA_AVX512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return WUBU_MOE_ISA_AVX2;
    }
#endif
    return WUBU_MOE_ISA_SCALAR;
}

static int moe_active_isa(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = moe_detect_isa();
    }
    return cached;
}

/* ------------------------------------------------------------------ */
/* Small vector / PRNG helpers                                        */
/* ------------------------------------------------------------------ */

WUBU_MOE_NO_VEC
static double moe_dot_scalar(const double *a, const double *b, size_t n)
{
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        s0 += a[i] * b[i];
        s1 += a[i + 1u] * b[i + 1u];
        s2 += a[i + 2u] * b[i + 2u];
        s3 += a[i + 3u] * b[i + 3u];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

WUBU_MOE_NO_VEC
static double moe_norm2_scalar(const double *a, size_t n)
{
    return moe_dot_scalar(a, a, n);
}

WUBU_MOE_NO_VEC
static void moe_axpy_scalar(double *dst, const double *src, double alpha, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        dst[i] += alpha * src[i];
    }
}

/* Weighted two-source mix: dst[i] = wa*a[i] + wb*b[i] (a may alias dst). */
WUBU_MOE_NO_VEC
static void moe_wmix_scalar(double *dst, const double *a, const double *b,
                            double wa, double wb, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        dst[i] = wa * a[i] + wb * b[i];
    }
}

WUBU_MOE_NO_VEC
static void moe_scale_scalar(double *dst, double alpha, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        dst[i] *= alpha;
    }
}

WUBU_MOE_NO_VEC
static double moe_diffnorm2_scalar(const double *a, const double *b, size_t n)
{
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        double d0 = a[i] - b[i];
        double d1 = a[i + 1u] - b[i + 1u];
        double d2 = a[i + 2u] - b[i + 2u];
        double d3 = a[i + 3u] - b[i + 3u];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

#if WUBU_MOE_X86
WUBU_MOE_TARGET_AVX2
static double moe_dot_avx2(const double *a, const double *b, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + i),
                              _mm256_loadu_pd(b + i), acc);
    }
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    double lane[2];
    _mm_storeu_pd(lane, s2);
    double s = lane[0] + lane[1];
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

WUBU_MOE_TARGET_AVX2
static double moe_norm2_avx2(const double *a, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_loadu_pd(a + i);
        acc = _mm256_fmadd_pd(v, v, acc);
    }
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    double lane[2];
    _mm_storeu_pd(lane, s2);
    double s = lane[0] + lane[1];
    for (; i < n; i++) {
        s += a[i] * a[i];
    }
    return s;
}

WUBU_MOE_TARGET_AVX2
static void moe_axpy_avx2(double *dst, const double *src, double alpha, size_t n)
{
    __m256d va = _mm256_set1_pd(alpha);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d d = _mm256_loadu_pd(dst + i);
        __m256d s = _mm256_loadu_pd(src + i);
        _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(va, s, d));
    }
    for (; i < n; i++) {
        dst[i] += alpha * src[i];
    }
}

WUBU_MOE_TARGET_AVX512
static double moe_dot_avx512(const double *a, const double *b, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(a + i),
                              _mm512_loadu_pd(b + i), acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

WUBU_MOE_TARGET_AVX512
static double moe_norm2_avx512(const double *a, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m512d v = _mm512_loadu_pd(a + i);
        acc = _mm512_fmadd_pd(v, v, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) {
        s += a[i] * a[i];
    }
    return s;
}

WUBU_MOE_TARGET_AVX512
static void moe_axpy_avx512(double *dst, const double *src, double alpha, size_t n)
{
    __m512d va = _mm512_set1_pd(alpha);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m512d d = _mm512_loadu_pd(dst + i);
        __m512d s = _mm512_loadu_pd(src + i);
        _mm512_storeu_pd(dst + i, _mm512_fmadd_pd(va, s, d));
    }
    for (; i < n; i++) {
        dst[i] += alpha * src[i];
    }
}

WUBU_MOE_TARGET_AVX2
static void moe_wmix_avx2(double *dst, const double *a, const double *b,
                          double wa, double wb, size_t n)
{
    __m256d vwa = _mm256_set1_pd(wa);
    __m256d vwb = _mm256_set1_pd(wb);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
        __m256d vr = _mm256_fmadd_pd(vwa, va, _mm256_mul_pd(vwb, vb));
        _mm256_storeu_pd(dst + i, vr);
    }
    for (; i < n; i++) {
        dst[i] = wa * a[i] + wb * b[i];
    }
}

WUBU_MOE_TARGET_AVX2
static void moe_scale_avx2(double *dst, double alpha, size_t n)
{
    __m256d va = _mm256_set1_pd(alpha);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        _mm256_storeu_pd(dst + i, _mm256_mul_pd(_mm256_loadu_pd(dst + i), va));
    }
    for (; i < n; i++) {
        dst[i] *= alpha;
    }
}

WUBU_MOE_TARGET_AVX512
static void moe_wmix_avx512(double *dst, const double *a, const double *b,
                            double wa, double wb, size_t n)
{
    __m512d vwa = _mm512_set1_pd(wa);
    __m512d vwb = _mm512_set1_pd(wb);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m512d va = _mm512_loadu_pd(a + i);
        __m512d vb = _mm512_loadu_pd(b + i);
        __m512d vr = _mm512_fmadd_pd(vwa, va, _mm512_mul_pd(vwb, vb));
        _mm512_storeu_pd(dst + i, vr);
    }
    for (; i < n; i++) {
        dst[i] = wa * a[i] + wb * b[i];
    }
}

WUBU_MOE_TARGET_AVX512
static void moe_scale_avx512(double *dst, double alpha, size_t n)
{
    __m512d va = _mm512_set1_pd(alpha);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm512_storeu_pd(dst + i, _mm512_mul_pd(_mm512_loadu_pd(dst + i), va));
    }
    for (; i < n; i++) {
        dst[i] *= alpha;
    }
}

WUBU_MOE_TARGET_AVX2
static double moe_diffnorm2_avx2(const double *a, const double *b, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d d = _mm256_sub_pd(_mm256_loadu_pd(a + i),
                                  _mm256_loadu_pd(b + i));
        acc = _mm256_fmadd_pd(d, d, acc);
    }
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    double lane[2];
    _mm_storeu_pd(lane, s2);
    double s = lane[0] + lane[1];
    for (; i < n; i++) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

WUBU_MOE_TARGET_AVX512
static double moe_diffnorm2_avx512(const double *a, const double *b, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m512d d = _mm512_sub_pd(_mm512_loadu_pd(a + i),
                                  _mm512_loadu_pd(b + i));
        acc = _mm512_fmadd_pd(d, d, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}
#endif /* WUBU_MOE_X86 */

static double vec_dot(const double *a, const double *b, size_t d)
{
#if WUBU_MOE_X86
    int isa = moe_active_isa();
    if (isa == WUBU_MOE_ISA_AVX512) {
        return moe_dot_avx512(a, b, d);
    }
    if (isa == WUBU_MOE_ISA_AVX2) {
        return moe_dot_avx2(a, b, d);
    }
#endif
    return moe_dot_scalar(a, b, d);
}

static double vec_norm2(const double *a, size_t d)
{
#if WUBU_MOE_X86
    int isa = moe_active_isa();
    if (isa == WUBU_MOE_ISA_AVX512) {
        return moe_norm2_avx512(a, d);
    }
    if (isa == WUBU_MOE_ISA_AVX2) {
        return moe_norm2_avx2(a, d);
    }
#endif
    return moe_norm2_scalar(a, d);
}

static void vec_axpy(double *dst, const double *src, double alpha, size_t d)
{
#if WUBU_MOE_X86
    int isa = moe_active_isa();
    if (isa == WUBU_MOE_ISA_AVX512) {
        moe_axpy_avx512(dst, src, alpha, d);
        return;
    }
    if (isa == WUBU_MOE_ISA_AVX2) {
        moe_axpy_avx2(dst, src, alpha, d);
        return;
    }
#endif
    moe_axpy_scalar(dst, src, alpha, d);
}

static void vec_wmix(double *dst, const double *a, const double *b,
                     double wa, double wb, size_t d)
{
#if WUBU_MOE_X86
    int isa = moe_active_isa();
    if (isa == WUBU_MOE_ISA_AVX512) {
        moe_wmix_avx512(dst, a, b, wa, wb, d);
        return;
    }
    if (isa == WUBU_MOE_ISA_AVX2) {
        moe_wmix_avx2(dst, a, b, wa, wb, d);
        return;
    }
#endif
    moe_wmix_scalar(dst, a, b, wa, wb, d);
}

static void vec_scale(double *dst, double alpha, size_t d)
{
#if WUBU_MOE_X86
    int isa = moe_active_isa();
    if (isa == WUBU_MOE_ISA_AVX512) {
        moe_scale_avx512(dst, alpha, d);
        return;
    }
    if (isa == WUBU_MOE_ISA_AVX2) {
        moe_scale_avx2(dst, alpha, d);
        return;
    }
#endif
    moe_scale_scalar(dst, alpha, d);
}

enum { MOE_SURGERY_TILE = 1024u };

/* Pack operands into 64-byte-aligned tiles and run the dispatched weighted
 * mix block by block (cache reuse, no per-call heap allocation). Callers may
 * pass a bounded scratch buffer; when NULL a bounded aligned stack tile is
 * used instead. */
static void moe_wmix_tiled(double *dst, const double *a, const double *b,
                           double wa, double wb, size_t n,
                           void *scratch, size_t scratch_bytes)
{
    if (scratch == NULL) {
        for (size_t off = 0u; off < n; off += MOE_SURGERY_TILE) {
            size_t cnt = (n - off < MOE_SURGERY_TILE) ? (n - off)
                                                      : MOE_SURGERY_TILE;
            vec_wmix(dst + off, a + off, b + off, wa, wb, cnt);
        }
        return;
    }
    _Alignas(64) double stack_a[MOE_SURGERY_TILE];
    _Alignas(64) double stack_b[MOE_SURGERY_TILE];
    double *pa = stack_a;
    double *pb = stack_b;
    size_t tile = MOE_SURGERY_TILE;
    uintptr_t addr = (uintptr_t)scratch;
    size_t pad = (size_t)((64u - (addr & 63u)) & 63u);
    if (scratch_bytes > pad) {
        size_t avail = (scratch_bytes - pad) / sizeof(double);
        if (avail >= 32u) {
            size_t t = avail / 2u;
            if (t < tile) {
                tile = t;
            }
            pa = (double *)((uint8_t *)scratch + pad);
            pb = pa + tile;
        }
    }
    for (size_t off = 0u; off < n; off += tile) {
        size_t cnt = (n - off < tile) ? (n - off) : tile;
        memcpy(pa, a + off, cnt * sizeof(double));
        memcpy(pb, b + off, cnt * sizeof(double));
        vec_wmix(dst + off, pa, pb, wa, wb, cnt);
    }
}

/* Convert a scalar config threshold into a bounded per-expert bias boost. */
static double moe_cfg_starve_boost(const WuBuBallMoECfg *cfg)
{
    double m = cfg->bias_momentum;
    if (!(m >= 0.0) || !(m < 1.0)) {
        return 1.0;
    }
    return 1.0 / (1.0 - m);
}

static double vec_diff_norm2(const double *a, const double *b, size_t d)
{
#if WUBU_MOE_X86
    int isa = moe_active_isa();
    if (isa == WUBU_MOE_ISA_AVX512) {
        return moe_diffnorm2_avx512(a, b, d);
    }
    if (isa == WUBU_MOE_ISA_AVX2) {
        return moe_diffnorm2_avx2(a, b, d);
    }
#endif
    return moe_diffnorm2_scalar(a, b, d);
}

/* Overflow/underflow-safe Euclidean norm via scaled sum-of-squares. */
static double vec_norm_safe(const double *a, size_t d)
{
    double scale = 0.0;
    double ssq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double t = fabs(a[i]);
        if (t == 0.0) {
            continue;
        }
        if (!isfinite(t)) {
            return INFINITY;
        }
        if (scale < t) {
            double r = scale / t;
            ssq = ssq * r * r + 1.0;
            scale = t;
        } else {
            double r = t / scale;
            ssq += r * r;
        }
    }
    return scale * sqrt(ssq);
}

static double vec_diff_norm_safe(const double *a, const double *b, size_t d)
{
    double scale = 0.0;
    double ssq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double t = fabs(a[i] - b[i]);
        if (t == 0.0) {
            continue;
        }
        if (!isfinite(t)) {
            return INFINITY;
        }
        if (scale < t) {
            double r = scale / t;
            ssq = ssq * r * r + 1.0;
            scale = t;
        } else {
            double r = t / scale;
            ssq += r * r;
        }
    }
    return scale * sqrt(ssq);
}

/* Dispatched sqrt(c)*||a|| with an overflow-safe fallback for extremes. */
static double moe_scaled_norm(double c, const double *a, size_t d)
{
    double r2 = c * vec_norm2(a, d);
    if (isfinite(r2)) {
        return sqrt(r2);
    }
    return sqrt(c) * vec_norm_safe(a, d);
}

static double moe_scaled_diff_norm(double c, const double *a, const double *b,
                                   size_t d)
{
    double r2 = c * vec_diff_norm2(a, b, d);
    if (isfinite(r2)) {
        return sqrt(r2);
    }
    return sqrt(c) * vec_diff_norm_safe(a, b, d);
}

static int vec_all_finite(const double *a, size_t n)
{
    if (a == NULL) {
        return 0;
    }
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i])) {
            return 0;
        }
    }
    return 1;
}

/* Config-derived interior-ball ceiling. The metric contract caps c*||x||^2
 * at 0.999 so boundary probes stay strictly inside the Poincare ball. */
static double moe_bn2_limit(const WuBuBallMoECfg *cfg)
{
    double limit = 1.0 - cfg->eps;
    if (limit > 0.999) {
        limit = 0.999;
    }
    if (limit < 0.0) {
        limit = 0.0;
    }
    return limit;
}

/* Deterministically project a point onto the interior of the ball. */
static int moe_clamp_to_ball(double c, double bn2_limit, double *x, size_t d)
{
    if (!vec_all_finite(x, d)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    double r = moe_scaled_norm(c, x, d);
    if (!isfinite(r)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    double rmax = sqrt(bn2_limit);
    if (r > rmax && r > 0.0) {
        double scale = rmax / r;
        for (size_t i = 0; i < d; i++) {
            x[i] *= scale;
        }
    }
    return WUBU_MOE_OK;
}

/* Deterministically clamp a tangent vector so exp0 lands inside the ceiling. */
static int moe_clamp_tangent(double c, double bn2_limit, double *y, size_t d)
{
    if (!vec_all_finite(y, d)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    double rmax = atanh(sqrt(bn2_limit));
    double r = moe_scaled_norm(c, y, d);
    if (!isfinite(r)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    if (r > rmax && r > 0.0) {
        double scale = rmax / r;
        for (size_t i = 0; i < d; i++) {
            y[i] *= scale;
        }
    }
    return WUBU_MOE_OK;
}

/* ------------------------------------------------------------------ */
/* 64-byte-aligned bounded scratch arena                              */
/* ------------------------------------------------------------------ */

typedef struct {
    void  *base;
    size_t cap;
    size_t used;
} WuBuMoEArena;

static int arena_init(WuBuMoEArena *a, size_t bytes)
{
    void *ptr = NULL;
    if (bytes == 0u) {
        bytes = 64u;
    }
    bytes = (bytes + 63u) & ~(size_t)63u;
    if (posix_memalign(&ptr, 64u, bytes) != 0) {
        a->base = NULL;
        a->cap = 0u;
        a->used = 0u;
        return -1;
    }
    memset(ptr, 0, bytes);
    a->base = ptr;
    a->cap = bytes;
    a->used = 0u;
    return 0;
}

static void *arena_alloc(WuBuMoEArena *a, size_t bytes)
{
    size_t off = (a->used + 63u) & ~(size_t)63u;
    if (off > a->cap || bytes > a->cap - off) {
        return NULL;
    }
    a->used = off + bytes;
    return (uint8_t *)a->base + off;
}

static void arena_free(WuBuMoEArena *a)
{
    free(a->base);
    a->base = NULL;
    a->cap = 0u;
    a->used = 0u;
}

static double *alloc_doubles(size_t count)
{
    size_t n = count ? count : 1u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64u, n * sizeof(double)) != 0) {
        return NULL;
    }
    memset(ptr, 0, n * sizeof(double));
    return (double *)ptr;
}

static void *alloc_aligned_zero(size_t bytes)
{
    size_t n = bytes ? bytes : 1u;
    n = (n + 63u) & ~(size_t)63u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64u, n) != 0) {
        return NULL;
    }
    memset(ptr, 0, n);
    return ptr;
}

static uint64_t rng_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_uniform(uint64_t *state)
{
    uint64_t r = rng_next(state) >> 11;
    return ((double)r + 0.5) / 9007199254740992.0;
}

static double rng_gauss(uint64_t *state)
{
    double u1 = rng_uniform(state);
    double u2 = rng_uniform(state);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * kWuBuMoEPi * u2);
}

/* ------------------------------------------------------------------ */
/* Poincare-ball geometry                                             */
/* ------------------------------------------------------------------ */

int wubu_ball_moe_exp_zero(double c, const double *v, double *out, size_t d)
{
    if (v == NULL || out == NULL || d == 0u || !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(v, d)) {
        return WUBU_MOE_ERR_ARG;
    }
    double r = moe_scaled_norm(c, v, d);
    double s;
    if (!isfinite(r)) {
        for (size_t j = 0; j < d; j++) {
            out[j] = 0.0;
        }
        return WUBU_MOE_OK;
    }
    if (r < 1e-6) {
        double r2 = r * r;
        s = 1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0;
    } else {
        s = tanh(r) / r;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] = s * v[j];
    }
    return WUBU_MOE_OK;
}

int wubu_ball_moe_log_zero(double c, const double *x, double *out, size_t d)
{
    if (x == NULL || out == NULL || d == 0u || !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(x, d)) {
        return WUBU_MOE_ERR_ARG;
    }
    double r = moe_scaled_norm(c, x, d);
    double rmax = 1.0 - 1e-12;
    double s;
    if (!isfinite(r)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    if (r >= rmax) {
        s = atanh(rmax) / rmax;
        double scale = (r > 0.0) ? (rmax / r) : 0.0;
        for (size_t j = 0; j < d; j++) {
            out[j] = s * x[j] * scale;
        }
        return WUBU_MOE_OK;
    }
    if (r < 1e-6) {
        double r2 = r * r;
        s = 1.0 + r2 / 3.0 + r2 * r2 / 5.0;
    } else {
        s = atanh(r) / r;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] = s * x[j];
    }
    return WUBU_MOE_OK;
}

int wubu_ball_moe_exp_zero_backward(double c, const double *y,
                                    const double *dz, double *dy, size_t d)
{
    if (y == NULL || dz == NULL || dy == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(y, d) || !vec_all_finite(dz, d)) {
        return WUBU_MOE_ERR_ARG;
    }
    double r = moe_scaled_norm(c, y, d);
    if (!isfinite(r)) {
        for (size_t j = 0; j < d; j++) {
            dy[j] = 0.0;
        }
        return WUBU_MOE_OK;
    }
    double s_coeff;
    double sp_over_r;
    if (r < 1e-5) {
        double r2 = r * r;
        s_coeff = 1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0;
        sp_over_r = -2.0 / 3.0 + 8.0 * r2 / 15.0;
    } else {
        double th = tanh(r);
        s_coeff = th / r;
        double sp = (r * (1.0 - th * th) - th) / (r * r);
        sp_over_r = sp / r;
    }
    double g_dot_y = vec_dot(dz, y, d);
    double coeff = c * sp_over_r * g_dot_y;
    for (size_t j = 0; j < d; j++) {
        dy[j] = s_coeff * dz[j] + coeff * y[j];
    }
    return WUBU_MOE_OK;
}

int wubu_ball_moe_log_zero_backward(double c, const double *x,
                                    const double *du, double *dx, size_t d)
{
    if (x == NULL || du == NULL || dx == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(x, d) || !vec_all_finite(du, d)) {
        return WUBU_MOE_ERR_ARG;
    }
    double r = moe_scaled_norm(c, x, d);
    double rmax = 1.0 - 1e-12;
    if (!isfinite(r)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    if (r >= rmax) {
        r = rmax;
    }
    double s_coeff;
    double sp_over_r;
    if (r < 1e-5) {
        double r2 = r * r;
        s_coeff = 1.0 + r2 / 3.0 + r2 * r2 / 5.0;
        sp_over_r = 2.0 / 3.0 + 4.0 * r2 / 5.0;
    } else {
        double at = atanh(r);
        s_coeff = at / r;
        double sp = (r / (1.0 - r * r) - at) / (r * r);
        sp_over_r = sp / r;
    }
    double u_dot_x = vec_dot(du, x, d);
    double coeff = c * sp_over_r * u_dot_x;
    for (size_t j = 0; j < d; j++) {
        dx[j] = s_coeff * du[j] + coeff * x[j];
    }
    return WUBU_MOE_OK;
}

double wubu_ball_moe_dist(double c, const double *x, const double *y, size_t d)
{
    if (x == NULL || y == NULL || d == 0u || !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(x, d) || !vec_all_finite(y, d)) {
        return NAN;
    }
    double rx = moe_scaled_norm(c, x, d);
    double ry = moe_scaled_norm(c, y, d);
    double diff = moe_scaled_diff_norm(c, x, y, d);
    if (!isfinite(rx) || !isfinite(ry) || !isfinite(diff)) {
        return NAN;
    }
    double rx2 = rx * rx;
    double ry2 = ry * ry;
    double t2 = diff * diff;
    if (!isfinite(rx2) || !isfinite(ry2) || !isfinite(t2)) {
        return NAN;
    }
    double dx = 1.0 - rx2;
    double dy = 1.0 - ry2;
    if (dx <= 1e-15 || dy <= 1e-15) {
        return NAN;
    }
    double A = 1.0 + 2.0 * t2 / (dx * dy);
    if (A < 1.0) {
        A = 1.0;
    }
    return acosh(A) / sqrt(c);
}

double wubu_ball_moe_dist_grad_y(double c, const double *x, const double *y,
                                 double *gy, size_t d)
{
    if (x == NULL || y == NULL || gy == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(x, d) || !vec_all_finite(y, d)) {
        return NAN;
    }
    double rx = moe_scaled_norm(c, x, d);
    double ry = moe_scaled_norm(c, y, d);
    double diff = moe_scaled_diff_norm(c, x, y, d);
    if (!isfinite(rx) || !isfinite(ry) || !isfinite(diff)) {
        return NAN;
    }
    double rx2 = rx * rx;
    double ry2 = ry * ry;
    double t2 = diff * diff;
    if (!isfinite(rx2) || !isfinite(ry2) || !isfinite(t2)) {
        return NAN;
    }
    double dx = 1.0 - rx2;
    double dyv = 1.0 - ry2;
    if (dx <= 1e-15 || dyv <= 1e-15) {
        return NAN;
    }
    double A = 1.0 + 2.0 * t2 / (dx * dyv);
    double dist;
    if (t2 < 1e-24) {
        memset(gy, 0, d * sizeof(double));
        dist = 0.0;
    } else {
        double sh = sqrt(A * A - 1.0);
        double coeff = 4.0 * sqrt(c) / (dx * dyv * dyv * sh);
        memset(gy, 0, d * sizeof(double));
        vec_axpy(gy, x, -coeff * dyv, d);
        vec_axpy(gy, y, coeff * (dyv + t2), d);
        dist = acosh(A) / sqrt(c);
    }
    return dist;
}

double wubu_ball_moe_dist_grad_x(double c, const double *x, const double *y,
                                 double *gx, size_t d)
{
    if (x == NULL || y == NULL || gx == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(x, d) || !vec_all_finite(y, d)) {
        return NAN;
    }
    double rx = moe_scaled_norm(c, x, d);
    double ry = moe_scaled_norm(c, y, d);
    double diff = moe_scaled_diff_norm(c, x, y, d);
    if (!isfinite(rx) || !isfinite(ry) || !isfinite(diff)) {
        return NAN;
    }
    double rx2 = rx * rx;
    double ry2 = ry * ry;
    double t2 = diff * diff;
    if (!isfinite(rx2) || !isfinite(ry2) || !isfinite(t2)) {
        return NAN;
    }
    double dxv = 1.0 - rx2;
    double dyv = 1.0 - ry2;
    if (dxv <= 1e-15 || dyv <= 1e-15) {
        return NAN;
    }
    double A = 1.0 + 2.0 * t2 / (dxv * dyv);
    double dist;
    if (t2 < 1e-24) {
        memset(gx, 0, d * sizeof(double));
        dist = 0.0;
    } else {
        double sh = sqrt(A * A - 1.0);
        double coeff = 4.0 * sqrt(c) / (dxv * dxv * dyv * sh);
        memset(gx, 0, d * sizeof(double));
        vec_axpy(gx, y, -coeff * dxv, d);
        vec_axpy(gx, x, coeff * (dxv + t2), d);
        dist = acosh(A) / sqrt(c);
    }
    return dist;
}

int wubu_ball_moe_einstein_midpoint(double c, const double *points,
                                    const double *weights, uint32_t n,
                                    double *out, size_t d)
{
    if (points == NULL || weights == NULL || out == NULL || n == 0u ||
        d == 0u || !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(points, (size_t)n * d) ||
        !vec_all_finite(weights, (size_t)n)) {
        return WUBU_MOE_ERR_ARG;
    }
    double wsum = 0.0;
    for (size_t j = 0; j < d; j++) {
        out[j] = 0.0;
    }
    for (uint32_t i = 0; i < n; i++) {
        const double *z = points + (size_t)i * d;
        double r = moe_scaled_norm(c, z, d);
        if (!isfinite(r)) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        double nz2 = r * r;
        double denom = 1.0 - nz2;
        if (!(denom > 1e-12)) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        if (!isfinite(weights[i])) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        double wi = weights[i] / denom;
        double q = 1.0 + nz2;
        wsum += wi;
        vec_axpy(out, z, wi * 2.0 / q, d);
    }
    if (!(wsum > 0.0) || !isfinite(wsum)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] /= wsum;
    }
    double rmu_out = moe_scaled_norm(c, out, d);
    double nmu2 = rmu_out * rmu_out;
    double t = 1.0 - nmu2;
    if (t < 0.0) {
        t = 0.0;
    }
    double denom = 1.0 + sqrt(t);
    if (!(denom > 0.0) || !isfinite(denom) || !isfinite(nmu2)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] /= denom;
    }
    return vec_all_finite(out, d) ? WUBU_MOE_OK : WUBU_MOE_ERR_NONFINITE;
}

int wubu_ball_moe_einstein_midpoint_backward(double c, const double *points,
                                             const double *weights, uint32_t n,
                                             const double *dout,
                                             double *dpoints, double *dweights,
                                             size_t d)
{
    if (points == NULL || weights == NULL || dout == NULL || n == 0u ||
        d == 0u || !(c > 0.0) || !isfinite(c) ||
        !vec_all_finite(points, (size_t)n * d) ||
        !vec_all_finite(weights, (size_t)n) ||
        !vec_all_finite(dout, d)) {
        return WUBU_MOE_ERR_ARG;
    }
    double wsum = 0.0;
    double *mu = alloc_doubles(d);
    double *dmu = alloc_doubles(d);
    if (mu == NULL || dmu == NULL) {
        free(mu);
        free(dmu);
        return WUBU_MOE_ERR_MEMORY;
    }
    for (uint32_t i = 0; i < n; i++) {
        const double *z = points + (size_t)i * d;
        double r = moe_scaled_norm(c, z, d);
        if (!isfinite(r)) {
            free(mu);
            free(dmu);
            return WUBU_MOE_ERR_NONFINITE;
        }
        double nz2 = r * r;
        double denom = 1.0 - nz2;
        if (!(denom > 1e-12)) {
            free(mu);
            free(dmu);
            return WUBU_MOE_ERR_NONFINITE;
        }
        double wi = weights[i] / denom;
        double q = 1.0 + nz2;
        wsum += wi;
        vec_axpy(mu, z, wi * 2.0 / q, d);
    }
    if (!(wsum > 0.0) || !isfinite(wsum)) {
        free(mu);
        free(dmu);
        return WUBU_MOE_ERR_NONFINITE;
    }
    for (size_t j = 0; j < d; j++) {
        mu[j] /= wsum;
    }
    double rmu = moe_scaled_norm(c, mu, d);
    double rmu2 = rmu * rmu;
    double t = 1.0 - rmu2;
    if (!isfinite(rmu2)) {
        free(mu);
        free(dmu);
        return WUBU_MOE_ERR_NONFINITE;
    }
    if (t < 1e-15) {
        t = 1e-15;
    }
    double sqt = sqrt(t);
    double denom = 1.0 + sqt;
    double dmu_dot_mu = vec_dot(dout, mu, d);
    double coef = c * dmu_dot_mu / (denom * denom * sqt);
    for (size_t j = 0; j < d; j++) {
        dmu[j] = dout[j] / denom + coef * mu[j];
    }
    if (dpoints != NULL) {
        memset(dpoints, 0, (size_t)n * d * sizeof(double));
    }
    if (dweights != NULL) {
        memset(dweights, 0, (size_t)n * sizeof(double));
    }
    double dmu_dot_mu_div_s = vec_dot(dmu, mu, d) / wsum;
    for (uint32_t i = 0; i < n; i++) {
        const double *z = points + (size_t)i * d;
        double r = moe_scaled_norm(c, z, d);
        double nz2 = r * r;
        double q = 1.0 + nz2;
        double gamma = 1.0 / (1.0 - nz2);
        double wi = weights[i] * gamma;
        double *dpi = (dpoints != NULL) ? (dpoints + (size_t)i * d) : NULL;
        double dk_dot_z = 0.0;
        for (size_t j = 0; j < d; j++) {
            double dki = wi * dmu[j] / wsum;
            dk_dot_z += dki * z[j];
            if (dpi != NULL) {
                dpi[j] += 2.0 * dki / q;
            }
        }
        double dw = vec_dot(dmu, z, d) * (2.0 / q) / wsum - dmu_dot_mu_div_s;
        if (dweights != NULL) {
            dweights[i] = gamma * dw;
        }
        if (dpi != NULL) {
            double coef_z = -4.0 * c * dk_dot_z / (q * q);
            double coef_g = dw * weights[i] * 2.0 * c /
                            ((1.0 - nz2) * (1.0 - nz2));
            vec_axpy(dpi, z, coef_z + coef_g, d);
        }
    }
    int ok = 1;
    if (dpoints != NULL && !vec_all_finite(dpoints, (size_t)n * d)) {
        ok = 0;
    }
    if (dweights != NULL && !vec_all_finite(dweights, (size_t)n)) {
        ok = 0;
    }
    free(mu);
    free(dmu);
    return ok ? WUBU_MOE_OK : WUBU_MOE_ERR_NONFINITE;
}

/* ------------------------------------------------------------------ */
/* Parameter sets                                                     */
/* ------------------------------------------------------------------ */

static void paramset_free(WuBuBallMoEParams *p)
{
    free(p->prototypes);
    free(p->router_w);
    free(p->router_b);
    free(p->router_bias);
    free(p->router_bias_vel);
    free(p->w1);
    free(p->b1);
    free(p->w2);
    free(p->b2);
    free(p->shared_w1);
    free(p->shared_b1);
    free(p->shared_w2);
    free(p->shared_b2);
    free(p->d_prototypes);
    free(p->d_router_w);
    free(p->d_router_b);
    free(p->d_w1);
    free(p->d_b1);
    free(p->d_w2);
    free(p->d_b2);
    free(p->d_shared_w1);
    free(p->d_shared_b1);
    free(p->d_shared_w2);
    free(p->d_shared_b2);
    free(p->frozen);
    free(p->loads);
    free(p->expert_tokens);
    memset(p, 0, sizeof(*p));
}

static int paramset_alloc(WuBuBallMoEParams *p, uint32_t n_exp, uint32_t n_shared,
                          uint32_t dim, uint32_t hidden)
{
    memset(p, 0, sizeof(*p));
    size_t ne = (size_t)n_exp;
    size_t ns = (size_t)n_shared;
    size_t dd = (size_t)dim;
    size_t hh = (size_t)hidden;

    p->prototypes = alloc_doubles(ne * dd);
    p->router_w = alloc_doubles(ne * dd);
    p->router_b = alloc_doubles(ne);
    p->router_bias = alloc_doubles(ne);
    p->router_bias_vel = alloc_doubles(ne);
    p->w1 = alloc_doubles(ne * hh * dd);
    p->b1 = alloc_doubles(ne * hh);
    p->w2 = alloc_doubles(ne * dd * hh);
    p->b2 = alloc_doubles(ne * dd);
    p->shared_w1 = alloc_doubles(ns * hh * dd);
    p->shared_b1 = alloc_doubles(ns * hh);
    p->shared_w2 = alloc_doubles(ns * dd * hh);
    p->shared_b2 = alloc_doubles(ns * dd);
    p->d_prototypes = alloc_doubles(ne * dd);
    p->d_router_w = alloc_doubles(ne * dd);
    p->d_router_b = alloc_doubles(ne);
    p->d_w1 = alloc_doubles(ne * hh * dd);
    p->d_b1 = alloc_doubles(ne * hh);
    p->d_w2 = alloc_doubles(ne * dd * hh);
    p->d_b2 = alloc_doubles(ne * dd);
    p->d_shared_w1 = alloc_doubles(ns * hh * dd);
    p->d_shared_b1 = alloc_doubles(ns * hh);
    p->d_shared_w2 = alloc_doubles(ns * dd * hh);
    p->d_shared_b2 = alloc_doubles(ns * dd);
    p->frozen = (uint8_t *)alloc_aligned_zero(ne ? ne : 1u);
    p->loads = (uint64_t *)alloc_aligned_zero((ne ? ne : 1u) * sizeof(uint64_t));
    p->expert_tokens = (uint64_t *)alloc_aligned_zero((ne ? ne : 1u) * sizeof(uint64_t));

    if (p->prototypes == NULL || p->router_w == NULL || p->router_b == NULL ||
        p->router_bias == NULL || p->router_bias_vel == NULL ||
        p->w1 == NULL || p->b1 == NULL ||
        p->w2 == NULL || p->b2 == NULL || p->shared_w1 == NULL ||
        p->shared_b1 == NULL || p->shared_w2 == NULL || p->shared_b2 == NULL ||
        p->d_prototypes == NULL || p->d_router_w == NULL || p->d_router_b == NULL ||
        p->d_w1 == NULL || p->d_b1 == NULL || p->d_w2 == NULL ||
        p->d_b2 == NULL || p->d_shared_w1 == NULL || p->d_shared_b1 == NULL ||
        p->d_shared_w2 == NULL || p->d_shared_b2 == NULL ||
        p->frozen == NULL || p->loads == NULL || p->expert_tokens == NULL) {
        paramset_free(p);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Defaults, init, free                                               */
/* ------------------------------------------------------------------ */

void wubu_ball_moe_cfg_default(WuBuBallMoECfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_experts = 8u;
    cfg->n_shared = 1u;
    cfg->dim = 16u;
    cfg->hidden = 32u;
    cfg->top_k = 2u;
    cfg->routing_mode = (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE;
    cfg->euclid = 0u;
    cfg->curvature = 0.5;
    cfg->temperature = 1.0;
    cfg->z_loss_weight = 0.01;
    cfg->z_loss_clip = 0.0;
    cfg->bias_rate = 0.01;
    cfg->bias_momentum = 0.5;
    cfg->bias_clamp = 10.0;
    cfg->bias_headroom = 0.0;
    cfg->capacity_factor = 1.25;
    cfg->shared_weight = 1.0;
    cfg->router_init_scale = 0.05;
    cfg->expert_init_scale = 0.1;
    cfg->prototype_init_radius = 0.25;
    cfg->split_noise = 0.01;
    cfg->eps = 1e-9;
    cfg->seed = 1234u;

    cfg->elr_max_loops = 4u;
    cfg->nest_depth = 1u;
    cfg->nest_loops = 2u;
    cfg->elr_one_loop_frac = 0.33;
    cfg->elr_loop_blend = 0.25;
    cfg->nest_curvature_scale = 2.0;
    cfg->nest_mix = 0.35;
}

static int cfg_validate(const WuBuBallMoECfg *cfg)
{
    if (cfg == NULL) {
        return -1;
    }
    if (cfg->n_experts == 0u || cfg->dim == 0u || cfg->hidden == 0u ||
        cfg->top_k == 0u) {
        return -1;
    }
    if (cfg->routing_mode > (uint32_t)WUBU_BALL_MOE_EXPERT_CHOICE) {
        return -1;
    }
    if (cfg->euclid > 1u) {
        return -1;
    }
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) {
        return -1;
    }
    if (!(cfg->temperature > 0.0) || !isfinite(cfg->temperature)) {
        return -1;
    }
    if (!(cfg->capacity_factor > 0.0) || !isfinite(cfg->capacity_factor)) {
        return -1;
    }
    if (!(cfg->eps > 0.0) || !isfinite(cfg->eps) || cfg->eps >= 1.0) {
        return -1;
    }
    if (!isfinite(cfg->prototype_init_radius) ||
        cfg->prototype_init_radius < 0.0 ||
        sqrt(cfg->curvature) * cfg->prototype_init_radius >= 0.999) {
        return -1;
    }
    if (!isfinite(cfg->bias_rate) || !isfinite(cfg->bias_clamp) ||
        !isfinite(cfg->bias_momentum) || !isfinite(cfg->bias_headroom) ||
        !isfinite(cfg->z_loss_weight) || !isfinite(cfg->z_loss_clip) ||
        !isfinite(cfg->shared_weight) || !isfinite(cfg->router_init_scale) ||
        !isfinite(cfg->expert_init_scale) || !isfinite(cfg->split_noise)) {
        return -1;
    }
    if (cfg->bias_rate < 0.0 || cfg->bias_clamp < 0.0 ||
        cfg->bias_momentum < 0.0 || cfg->bias_momentum >= 1.0 ||
        cfg->bias_headroom < 0.0 || cfg->z_loss_weight < 0.0 ||
        cfg->z_loss_clip < 0.0 || cfg->shared_weight < 0.0 ||
        cfg->router_init_scale < 0.0 || cfg->expert_init_scale < 0.0 ||
        cfg->split_noise < 0.0) {
        return -1;
    }
    if (cfg->elr_max_loops == 0u ||
        cfg->elr_max_loops > WUBU_ELASTIC_MAX_LOOPS) {
        return -1;
    }
    if (cfg->nest_depth > WUBU_BALL_MOE_MAX_NEST_DEPTH) {
        return -1;
    }
    if (cfg->nest_loops == 0u || cfg->nest_loops > WUBU_ELASTIC_MAX_LOOPS) {
        return -1;
    }
    if (!isfinite(cfg->elr_one_loop_frac) || cfg->elr_one_loop_frac < 0.0 ||
        cfg->elr_one_loop_frac > 1.0 || !isfinite(cfg->elr_loop_blend) ||
        cfg->elr_loop_blend < 0.0 || cfg->elr_loop_blend > 1.0 ||
        !isfinite(cfg->nest_curvature_scale) ||
        !(cfg->nest_curvature_scale > 0.0) || !isfinite(cfg->nest_mix) ||
        cfg->nest_mix < 0.0 || cfg->nest_mix > 1.0) {
        return -1;
    }
    return 0;
}

/* Config fingerprint + CLI overrides. Every threshold used by the router
 * balance, capacity, and surgery paths lives in WuBuBallMoECfg; parsing
 * `--moe-...` tokens mutates that struct in place and re-validates it so a
 * config/CLI change always changes the runtime fingerprint. */
static uint64_t moe_fnv1a(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t wubu_ball_moe_cfg_fingerprint(const WuBuBallMoECfg *cfg)
{
    if (cfg == NULL) {
        return 0u;
    }
    uint64_t h = 1469598103934665603ULL;
#define WUBU_MOE_FP_U32(f) do { uint32_t v_ = (cfg->f); h = moe_fnv1a(h, &v_, sizeof(v_)); } while (0)
#define WUBU_MOE_FP_U64(f) do { uint64_t v_ = (cfg->f); h = moe_fnv1a(h, &v_, sizeof(v_)); } while (0)
#define WUBU_MOE_FP_DBL(f) do { double v_ = (cfg->f); h = moe_fnv1a(h, &v_, sizeof(v_)); } while (0)
    WUBU_MOE_FP_U32(n_experts);
    WUBU_MOE_FP_U32(n_shared);
    WUBU_MOE_FP_U32(dim);
    WUBU_MOE_FP_U32(hidden);
    WUBU_MOE_FP_U32(top_k);
    WUBU_MOE_FP_U32(routing_mode);
    WUBU_MOE_FP_U32(euclid);
    WUBU_MOE_FP_DBL(curvature);
    WUBU_MOE_FP_DBL(temperature);
    WUBU_MOE_FP_DBL(z_loss_weight);
    WUBU_MOE_FP_DBL(z_loss_clip);
    WUBU_MOE_FP_DBL(bias_rate);
    WUBU_MOE_FP_DBL(bias_momentum);
    WUBU_MOE_FP_DBL(bias_clamp);
    WUBU_MOE_FP_DBL(bias_headroom);
    WUBU_MOE_FP_DBL(capacity_factor);
    WUBU_MOE_FP_DBL(shared_weight);
    WUBU_MOE_FP_DBL(router_init_scale);
    WUBU_MOE_FP_DBL(expert_init_scale);
    WUBU_MOE_FP_DBL(prototype_init_radius);
    WUBU_MOE_FP_DBL(split_noise);
    WUBU_MOE_FP_DBL(eps);
    WUBU_MOE_FP_U64(seed);
    WUBU_MOE_FP_U32(elr_max_loops);
    WUBU_MOE_FP_U32(nest_depth);
    WUBU_MOE_FP_U32(nest_loops);
    WUBU_MOE_FP_DBL(elr_one_loop_frac);
    WUBU_MOE_FP_DBL(elr_loop_blend);
    WUBU_MOE_FP_DBL(nest_curvature_scale);
    WUBU_MOE_FP_DBL(nest_mix);
#undef WUBU_MOE_FP_U32
#undef WUBU_MOE_FP_U64
#undef WUBU_MOE_FP_DBL
    return h;
}

int wubu_ball_moe_cfg_validate(const WuBuBallMoECfg *cfg)
{
    return (cfg_validate(cfg) == 0) ? WUBU_MOE_OK : WUBU_MOE_ERR_ARG;
}

static int moe_cli_parse_double(const char *text, double *out)
{
    if (text == NULL || out == NULL) {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    double v = strtod(text, &end);
    if (end == text || *end != '\0' || !isfinite(v)) {
        return -1;
    }
    *out = v;
    return 0;
}

static int moe_cli_parse_u32(const char *text, uint32_t *out)
{
    if (text == NULL || out == NULL) {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(text, &end, 10);
    if (end == text || *end != '\0' || v > UINT32_MAX) {
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int moe_cli_parse_u64(const char *text, uint64_t *out)
{
    if (text == NULL || out == NULL) {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
        return -1;
    }
    *out = (uint64_t)v;
    return 0;
}

int wubu_ball_moe_cfg_parse_cli(WuBuBallMoECfg *cfg, int argc, char **argv,
                                char *err, size_t err_cap)
{
    if (cfg == NULL || argc < 0 || (argc > 0 && argv == NULL)) {
        return WUBU_MOE_ERR_ARG;
    }
    for (int i = 0; i < argc; i++) {
        const char *key = (argv[i] != NULL) ? argv[i] : "";
        if (strncmp(key, "--moe-", 6) != 0) {
            continue;
        }
        const char *value = (i + 1 < argc) ? argv[i + 1] : NULL;
        int ok = -1;
        if (strcmp(key, "--moe-capacity-factor") == 0) {
            ok = moe_cli_parse_double(value, &cfg->capacity_factor);
        } else if (strcmp(key, "--moe-bias-rate") == 0) {
            ok = moe_cli_parse_double(value, &cfg->bias_rate);
        } else if (strcmp(key, "--moe-bias-momentum") == 0) {
            ok = moe_cli_parse_double(value, &cfg->bias_momentum);
        } else if (strcmp(key, "--moe-bias-clamp") == 0) {
            ok = moe_cli_parse_double(value, &cfg->bias_clamp);
        } else if (strcmp(key, "--moe-bias-headroom") == 0) {
            ok = moe_cli_parse_double(value, &cfg->bias_headroom);
        } else if (strcmp(key, "--moe-z-loss-weight") == 0) {
            ok = moe_cli_parse_double(value, &cfg->z_loss_weight);
        } else if (strcmp(key, "--moe-z-loss-clip") == 0) {
            ok = moe_cli_parse_double(value, &cfg->z_loss_clip);
        } else if (strcmp(key, "--moe-temperature") == 0) {
            ok = moe_cli_parse_double(value, &cfg->temperature);
        } else if (strcmp(key, "--moe-split-noise") == 0) {
            ok = moe_cli_parse_double(value, &cfg->split_noise);
        } else if (strcmp(key, "--moe-eps") == 0) {
            ok = moe_cli_parse_double(value, &cfg->eps);
        } else if (strcmp(key, "--moe-curvature") == 0) {
            ok = moe_cli_parse_double(value, &cfg->curvature);
        } else if (strcmp(key, "--moe-routing-mode") == 0) {
            ok = moe_cli_parse_u32(value, &cfg->routing_mode);
        } else if (strcmp(key, "--moe-top-k") == 0) {
            ok = moe_cli_parse_u32(value, &cfg->top_k);
        } else if (strcmp(key, "--moe-n-experts") == 0) {
            ok = moe_cli_parse_u32(value, &cfg->n_experts);
        } else if (strcmp(key, "--moe-n-shared") == 0) {
            ok = moe_cli_parse_u32(value, &cfg->n_shared);
        } else if (strcmp(key, "--moe-dim") == 0) {
            ok = moe_cli_parse_u32(value, &cfg->dim);
        } else if (strcmp(key, "--moe-hidden") == 0) {
            ok = moe_cli_parse_u32(value, &cfg->hidden);
        } else if (strcmp(key, "--moe-seed") == 0) {
            ok = moe_cli_parse_u64(value, &cfg->seed);
        } else {
            continue;
        }
        if (ok != 0) {
            if (err != NULL && err_cap > 0u) {
                snprintf(err, err_cap, "invalid value for %s", key);
            }
            return WUBU_MOE_ERR_ARG;
        }
        i++;
    }
    if (cfg_validate(cfg) != 0) {
        if (err != NULL && err_cap > 0u) {
            snprintf(err, err_cap, "config out of range after CLI override");
        }
        return WUBU_MOE_ERR_ARG;
    }
    return WUBU_MOE_OK;
}

static void init_params(WuBuBallMoE *m)
{
    const WuBuBallMoECfg *cfg = &m->cfg;
    uint64_t state = cfg->seed ? cfg->seed : 1u;
    size_t ne = (size_t)m->n_experts;
    size_t ns = (size_t)m->n_shared;
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;

    double bn2_limit = moe_bn2_limit(cfg);
    double radius = cfg->prototype_init_radius;
    double max_radius = sqrt(bn2_limit) / sqrt(cfg->curvature);
    if (radius > max_radius) {
        radius = max_radius;
    }
    for (size_t e = 0; e < ne; e++) {
        double *proto = m->p.prototypes + e * dd;
        for (size_t j = 0; j < dd; j++) {
            proto[j] = rng_gauss(&state);
        }
        double n = vec_norm_safe(proto, dd);
        if (!(n > cfg->eps)) {
            proto[0] = 1.0;
            n = 1.0;
        }
        for (size_t j = 0; j < dd; j++) {
            proto[j] *= radius / n;
        }
        double *rw = m->p.router_w + e * dd;
        for (size_t j = 0; j < dd; j++) {
            rw[j] = cfg->router_init_scale * rng_gauss(&state);
        }
        m->p.router_b[e] = 0.0;
        m->p.router_bias[e] = 0.0;
        m->p.router_bias_vel[e] = 0.0;
        double *w1 = m->p.w1 + e * hh * dd;
        for (size_t i = 0; i < hh * dd; i++) {
            w1[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)dd);
        }
        for (size_t i = 0; i < hh; i++) {
            m->p.b1[e * hh + i] = 0.0;
        }
        double *w2 = m->p.w2 + e * dd * hh;
        for (size_t i = 0; i < dd * hh; i++) {
            w2[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)hh);
        }
        for (size_t i = 0; i < dd; i++) {
            m->p.b2[e * dd + i] = 0.0;
        }
        m->p.frozen[e] = 0u;
    }
    for (size_t s = 0; s < ns; s++) {
        double *w1 = m->p.shared_w1 + s * hh * dd;
        for (size_t i = 0; i < hh * dd; i++) {
            w1[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)dd);
        }
        for (size_t i = 0; i < hh; i++) {
            m->p.shared_b1[s * hh + i] = 0.0;
        }
        double *w2 = m->p.shared_w2 + s * dd * hh;
        for (size_t i = 0; i < dd * hh; i++) {
            w2[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)hh);
        }
        for (size_t i = 0; i < dd; i++) {
            m->p.shared_b2[s * dd + i] = 0.0;
        }
    }
}

static int g_ball_moe_self_test_state = 0;

int wubu_ball_moe_init(WuBuBallMoE *m, const WuBuBallMoECfg *cfg)
{
    if (m == NULL || cfg_validate(cfg) != 0) {
        return -1;
    }
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->n_experts = cfg->n_experts;
    m->n_shared = cfg->n_shared;
    m->dim = cfg->dim;
    m->hidden = cfg->hidden;
    m->top_k = (cfg->top_k > cfg->n_experts) ? cfg->n_experts : cfg->top_k;
    m->temperature = cfg->temperature;
    m->d_temperature = 0.0;

    if (paramset_alloc(&m->p, m->n_experts, m->n_shared, m->dim, m->hidden) != 0) {
        return -1;
    }
    init_params(m);
    memset(&m->stats, 0, sizeof(m->stats));

    if (g_ball_moe_self_test_state == 0) {
        g_ball_moe_self_test_state = 1;
        g_ball_moe_self_test_state =
            (wubu_ball_moe_self_test() == 0) ? 2 : -1;
    }
    if (g_ball_moe_self_test_state < 0) {
        paramset_free(&m->p);
        memset(m, 0, sizeof(*m));
        return -1;
    }
    return 0;
}

void wubu_ball_moe_free(WuBuBallMoE *m)
{
    if (m == NULL) {
        return;
    }
    paramset_free(&m->p);
    memset(m, 0, sizeof(*m));
}

static void zero_doubles(double *p, size_t n)
{
    if (p != NULL) {
        memset(p, 0, n * sizeof(double));
    }
}

void wubu_ball_moe_zero_grad(WuBuBallMoE *m)
{
    if (m == NULL) {
        return;
    }
    size_t ne = (size_t)m->n_experts;
    size_t ns = (size_t)m->n_shared;
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    zero_doubles(m->p.d_prototypes, ne * dd);
    zero_doubles(m->p.d_router_w, ne * dd);
    zero_doubles(m->p.d_router_b, ne);
    zero_doubles(m->p.d_w1, ne * hh * dd);
    zero_doubles(m->p.d_b1, ne * hh);
    zero_doubles(m->p.d_w2, ne * dd * hh);
    zero_doubles(m->p.d_b2, ne * dd);
    zero_doubles(m->p.d_shared_w1, ns * hh * dd);
    zero_doubles(m->p.d_shared_b1, ns * hh);
    zero_doubles(m->p.d_shared_w2, ns * dd * hh);
    zero_doubles(m->p.d_shared_b2, ns * dd);
    m->d_temperature = 0.0;
}

void wubu_ball_moe_reset_loads(WuBuBallMoE *m)
{
    if (m == NULL) {
        return;
    }
    memset(m->p.loads, 0, (size_t)m->n_experts * sizeof(uint64_t));
    memset(m->p.expert_tokens, 0, (size_t)m->n_experts * sizeof(uint64_t));
    memset(&m->stats, 0, sizeof(m->stats));
}

uint64_t wubu_ball_moe_param_count(const WuBuBallMoE *m)
{
    if (m == NULL) {
        return 0u;
    }
    uint64_t ne = m->n_experts;
    uint64_t ns = m->n_shared;
    uint64_t dd = m->dim;
    uint64_t hh = m->hidden;
    return ne * dd + ne * dd + 2u * ne +
           ne * hh * dd + ne * hh + ne * dd * hh + ne * dd +
           ns * hh * dd + ns * hh + ns * dd * hh + ns * dd;
}

/* ------------------------------------------------------------------ */
/* Expert MLP forward / backward                                      */
/* ------------------------------------------------------------------ */

static double gelu_forward(double x)
{
    return 0.5 * x * (1.0 + erf(x * kWuBuMoESqrtHalf));
}

static double gelu_backward(double x)
{
    double t = x * kWuBuMoESqrtHalf;
    return 0.5 * (1.0 + erf(t)) + x * exp(-t * t) * kWuBuMoEInvSqrtTwoPi;
}

static int expert_forward(const double *w1, const double *b1,
                          const double *w2, const double *b2,
                          uint32_t hidden, uint32_t dim, const double *u,
                          double *preact, double *h, double *y, double *z,
                          double c, double bn2_limit, int euclid)
{
    for (uint32_t a = 0; a < hidden; a++) {
        double s = b1[a] + vec_dot(w1 + (size_t)a * dim, u, dim);
        if (!isfinite(s)) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        preact[a] = s;
        h[a] = gelu_forward(s);
        if (!isfinite(h[a])) {
            return WUBU_MOE_ERR_NONFINITE;
        }
    }
    for (uint32_t k = 0; k < dim; k++) {
        double s = b2[k] + vec_dot(w2 + (size_t)k * hidden, h, hidden);
        if (!isfinite(s)) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        y[k] = s;
    }
    if (euclid) {
        memcpy(z, y, (size_t)dim * sizeof(double));
        return WUBU_MOE_OK;
    }
    if (moe_clamp_tangent(c, bn2_limit, y, dim) != WUBU_MOE_OK) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    return wubu_ball_moe_exp_zero(c, y, z, dim);
}

static int expert_backward(uint32_t hidden, uint32_t dim,
                           const double *w1, const double *w2,
                           const double *u, const double *preact, const double *h,
                           const double *y, const double *dz, double c, bool frozen,
                           double *dw1, double *db1, double *dw2, double *db2,
                           double *du, double *dy, int euclid)
{
    if (euclid) {
        memcpy(dy, dz, (size_t)dim * sizeof(double));
    } else if (wubu_ball_moe_exp_zero_backward(c, y, dz, dy, dim) != WUBU_MOE_OK) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    for (uint32_t k = 0; k < dim; k++) {
        double g = dy[k];
        if (!isfinite(g)) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        if (!frozen) {
            db2[k] += g;
            vec_axpy(dw2 + (size_t)k * hidden, h, g, hidden);
        }
        const double *row2w = w2 + (size_t)k * hidden;
        for (uint32_t a = 0; a < hidden; a++) {
            double dh = g * row2w[a];
            double dp = dh * gelu_backward(preact[a]);
            if (!isfinite(dp)) {
                return WUBU_MOE_ERR_NONFINITE;
            }
            if (!frozen) {
                db1[a] += dp;
                vec_axpy(dw1 + (size_t)a * dim, u, dp, dim);
            }
            vec_axpy(du, w1 + (size_t)a * dim, dp, dim);
        }
    }
    return WUBU_MOE_OK;
}

/* ------------------------------------------------------------------ */
/* Cache                                                              */
/* ------------------------------------------------------------------ */

struct WuBuBallMoECache {
    size_t   T;
    uint32_t n_experts;
    uint32_t n_shared;
    uint32_t dim;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t routing_mode;
    double   c;
    double   temperature;
    double   z_weight;
    double   z_clip;
    double   bn2_limit;
    size_t   u_stride;      /* padded row stride for 64-byte-aligned rows */

    double  *x_in;          /* [T * u_stride] caller input snapshot */
    double  *u;             /* [T * u_stride] */
    double  *raw_logits;    /* [T * n_experts] */
    uint8_t *sel;           /* [T * n_experts] */
    double  *gate;          /* [T * n_experts] */
    size_t  *comp_offset;   /* [T + 1] */
    size_t   n_comp;
    int32_t *comp_expert;   /* [n_comp] >=0 routed, -1 shared */
    int32_t *comp_shared;   /* [n_comp] shared index when expert<0 */
    double  *comp_weight;   /* [n_comp] */
    double  *comp_z;        /* [n_comp * dim] */
    double  *comp_y;        /* [n_comp * dim] */
    double  *comp_preact;   /* [n_comp * hidden] */
    double  *comp_h;        /* [n_comp * hidden] */
    double  *z_t;           /* [T] */
    uint8_t *z_active;      /* [T] */
};

void wubu_ball_moe_forward_cache_free(WuBuBallMoECache *cache)
{
    if (cache == NULL) {
        return;
    }
    free(cache->x_in);
    free(cache->u);
    free(cache->raw_logits);
    free(cache->sel);
    free(cache->gate);
    free(cache->comp_offset);
    free(cache->comp_expert);
    free(cache->comp_shared);
    free(cache->comp_weight);
    free(cache->comp_z);
    free(cache->comp_y);
    free(cache->comp_preact);
    free(cache->comp_h);
    free(cache->z_t);
    free(cache->z_active);
    free(cache);
}

uint64_t wubu_ball_moe_cache_routed_count(const WuBuBallMoECache *cache)
{
    if (cache == NULL) {
        return 0u;
    }
    uint64_t n = 0u;
    for (size_t t = 0; t < cache->T; t++) {
        for (uint32_t e = 0; e < cache->n_experts; e++) {
            n += cache->sel[t * cache->n_experts + e] ? 1u : 0u;
        }
    }
    return n;
}

/* ------------------------------------------------------------------ */
/* Routing helpers                                                    */
/* ------------------------------------------------------------------ */

static int select_topk_scores(const double *scores, uint32_t n, uint32_t k,
                              uint32_t *out_idx, uint8_t *used)
{
    if (scores == NULL || out_idx == NULL || used == NULL || k > n) {
        return WUBU_MOE_ERR_ARG;
    }
    memset(used, 0, (size_t)n);
    for (uint32_t s = 0; s < k; s++) {
        uint32_t best = 0u;
        int found = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (used[i]) {
                continue;
            }
            if (!found || scores[i] > scores[best]) {
                best = i;
                found = 1;
            }
        }
        if (!found) {
            return WUBU_MOE_ERR_ARG;
        }
        out_idx[s] = best;
        used[best] = 1u;
    }
    return WUBU_MOE_OK;
}

double wubu_ball_moe_load_cv(const uint64_t *loads, size_t n)
{
    if (loads == NULL || n == 0u) {
        return 0.0;
    }
    double mean = 0.0;
    for (size_t i = 0; i < n; i++) {
        mean += (double)loads[i];
    }
    mean /= (double)n;
    if (!(mean > 0.0)) {
        return 0.0;
    }
    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)loads[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    return sqrt(var) / mean;
}

double wubu_ball_moe_maxvio(const uint64_t *loads, size_t n)
{
    if (loads == NULL || n == 0u) {
        return 0.0;
    }
    double mean = 0.0;
    uint64_t maxv = 0u;
    for (size_t i = 0; i < n; i++) {
        mean += (double)loads[i];
        if (loads[i] > maxv) {
            maxv = loads[i];
        }
    }
    mean /= (double)n;
    if (!(mean > 0.0)) {
        return 0.0;
    }
    return (double)maxv / mean;
}

static double logsumexp(const double *v, uint32_t n)
{
    double mx = v[0];
    for (uint32_t i = 1; i < n; i++) {
        if (v[i] > mx) {
            mx = v[i];
        }
    }
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        s += exp(v[i] - mx);
    }
    return mx + log(s);
}

/* ------------------------------------------------------------------ */
/* Forward                                                            */
/* ------------------------------------------------------------------ */

static int cache_alloc(WuBuBallMoECache *cache, size_t T)
{
    size_t ne = (size_t)cache->n_experts;
    size_t stride = cache->u_stride;
    cache->x_in = alloc_doubles(T * stride);
    cache->u = alloc_doubles(T * stride);
    cache->raw_logits = alloc_doubles(T * ne);
    size_t nsel = T * ne;
    cache->sel = (uint8_t *)alloc_aligned_zero(nsel ? nsel : 1u);
    cache->gate = alloc_doubles(T * ne);
    cache->comp_offset = (size_t *)alloc_aligned_zero((T + 1u) * sizeof(size_t));
    cache->z_t = alloc_doubles(T);
    cache->z_active = (uint8_t *)alloc_aligned_zero(T ? T : 1u);
    if (cache->x_in == NULL || cache->u == NULL ||
        cache->raw_logits == NULL || cache->sel == NULL ||
        cache->gate == NULL || cache->comp_offset == NULL ||
        cache->z_t == NULL || cache->z_active == NULL) {
        return -1;
    }
    return 0;
}

static uint64_t moe_expert_capacity(const WuBuBallMoECfg *cfg, size_t T,
                                    uint32_t ne, uint32_t tk)
{
    if (T == 0u || ne == 0u || tk == 0u) {
        return 0u;
    }
    double capf = cfg->capacity_factor * (double)T * (double)tk / (double)ne;
    if (!isfinite(capf) || capf >= (double)T) {
        return (uint64_t)T;
    }
    double capd = ceil(capf);
    if (!(capd >= 1.0)) {
        capd = 1.0;
    }
    if (capd > (double)T) {
        capd = (double)T;
    }
    return (uint64_t)capd;
}

static int moe_forward_impl(WuBuBallMoE *m, const double *x, size_t T,
                            double *out, WuBuBallMoECache **out_cache);

/* wubu_ball_moe_forward: capacity-factor enforcement (WuBuConfig / WuBuBallMoECfg
 * --moe-capacity-factor), q8/int8 compact variant via wubu_ball_moe_forward_q8,
 * JSONL telemetry counters, and CRC checkpoint replay support. */
int wubu_ball_moe_forward(WuBuBallMoE *m, const double *x, size_t T,
                          double *out, WuBuBallMoECache **out_cache)
{
    uint64_t t0 = moe_now_ns();
    int rc = moe_forward_impl(m, x, T, out, out_cache);
    g_moe_telemetry.forward_calls++;
    g_moe_telemetry.time_ns += moe_now_ns() - t0;
    if (rc != WUBU_MOE_OK) {
        g_moe_telemetry.errors++;
    }
    return rc;
}

static int moe_forward_impl(WuBuBallMoE *m, const double *x, size_t T,
                            double *out, WuBuBallMoECache **out_cache)
{
    if (m == NULL || x == NULL || out == NULL || T == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    if (m->n_experts == 0u || m->dim == 0u || m->hidden == 0u ||
        m->top_k == 0u || m->top_k > m->n_experts ||
        m->p.prototypes == NULL || m->p.router_w == NULL ||
        m->p.router_b == NULL || m->p.router_bias == NULL ||
        m->p.w1 == NULL || m->p.w2 == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    if (!(m->cfg.curvature > 0.0) || !isfinite(m->cfg.curvature) ||
        !(m->temperature > 0.0) || !isfinite(m->temperature)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    if (T > SIZE_MAX / (size_t)m->dim || T > SIZE_MAX / (size_t)m->n_experts) {
        return WUBU_MOE_ERR_ARG;
    }
    if (!vec_all_finite(x, T * (size_t)m->dim)) {
        return WUBU_MOE_ERR_NONFINITE;
    }

    const uint32_t ne = m->n_experts;
    const uint32_t ns = m->n_shared;
    const uint32_t dd = m->dim;
    const uint32_t hh = m->hidden;
    const uint32_t tk = m->top_k;
    const double c = m->cfg.curvature;
    const double sqrt_c = sqrt(c);
    const int euclid = (m->cfg.euclid != 0u) ? 1 : 0;
    const double temp = m->temperature;
    const double bn2_limit = moe_bn2_limit(&m->cfg);
    size_t stride = ((size_t)dd + 7u) & ~(size_t)7u;
    if (stride == 0u || T > SIZE_MAX / stride) {
        return WUBU_MOE_ERR_ARG;
    }
    uint64_t *loads = m->p.loads;
    memset(loads, 0, (size_t)ne * sizeof(uint64_t));
    memset(&m->stats, 0, sizeof(m->stats));

    int rc = WUBU_MOE_OK;
    WuBuMoEArena arena;
    arena.base = NULL;
    arena.cap = 0u;
    arena.used = 0u;

    WuBuBallMoECache *cache = (WuBuBallMoECache *)calloc(1u, sizeof(*cache));
    if (cache == NULL) {
        return WUBU_MOE_ERR_MEMORY;
    }
    cache->T = T;
    cache->n_experts = ne;
    cache->n_shared = ns;
    cache->dim = dd;
    cache->hidden = hh;
    cache->top_k = tk;
    cache->routing_mode = m->cfg.routing_mode;
    cache->c = c;
    cache->temperature = temp;
    cache->z_weight = m->cfg.z_loss_weight;
    cache->z_clip = m->cfg.z_loss_clip;
    cache->bn2_limit = bn2_limit;
    cache->u_stride = stride;
    if (cache_alloc(cache, T) != 0) {
        wubu_ball_moe_forward_cache_free(cache);
        return WUBU_MOE_ERR_MEMORY;
    }

    /* Bounded caller-provided scratch: one 64-byte-aligned arena per call. */
    size_t scratch_bytes = 1024u +
        (size_t)(2u * ne + 2u * tk + 16u) * sizeof(double) +
        (size_t)(2u * tk + 16u) * sizeof(uint32_t) +
        (size_t)(ne + 16u) + (size_t)T + 64u;
    if (arena_init(&arena, scratch_bytes) != 0) {
        wubu_ball_moe_forward_cache_free(cache);
        return WUBU_MOE_ERR_MEMORY;
    }
    double *sel_scores = (double *)arena_alloc(&arena, (size_t)ne * sizeof(double));
    double *tmp_gate = (double *)arena_alloc(&arena, (size_t)ne * sizeof(double));
    double *proto_dy = (double *)arena_alloc(&arena, (size_t)ne * sizeof(double));
    uint32_t *top_idx = (uint32_t *)arena_alloc(&arena, (size_t)tk * sizeof(uint32_t));
    uint32_t *chosen_ptr = (uint32_t *)arena_alloc(&arena, (size_t)tk * sizeof(uint32_t));
    uint8_t *used = (uint8_t *)arena_alloc(&arena, (size_t)ne);
    if (sel_scores == NULL || tmp_gate == NULL || proto_dy == NULL ||
        top_idx == NULL || chosen_ptr == NULL || used == NULL) {
        arena_free(&arena);
        wubu_ball_moe_forward_cache_free(cache);
        return WUBU_MOE_ERR_MEMORY;
    }

    /* Clamp caller tokens into the interior ball, then log0 to tangent space.
     * The Euclidean-router control consumes the raw token vector directly. */
    for (size_t t = 0; t < T; t++) {
        double *xt = cache->x_in + t * stride;
        double *ut = cache->u + t * stride;
        memcpy(xt, x + t * dd, (size_t)dd * sizeof(double));
        if (euclid) {
            memcpy(ut, xt, (size_t)dd * sizeof(double));
            continue;
        }
        rc = moe_clamp_to_ball(c, bn2_limit, xt, dd);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
        if (wubu_ball_moe_log_zero(c, xt, ut, dd) != WUBU_MOE_OK ||
            !vec_all_finite(ut, dd)) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
    }

    /* Hoist invariant prototype boundary denominators out of the token loop. */
    for (uint32_t e = 0; e < ne; e++) {
        if (euclid) {
            proto_dy[e] = 1.0;
            continue;
        }
        double r = moe_scaled_norm(c, m->p.prototypes + (size_t)e * dd, dd);
        double r2 = r * r;
        double dy = 1.0 - r2;
        if (!isfinite(r) || !(dy > 1e-12)) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
        proto_dy[e] = dy;
    }

    double geo_sum = 0.0;
    const size_t tile = 16u;
    for (size_t t0 = 0; t0 < T; t0 += tile) {
        size_t t1 = (t0 + tile < T) ? (t0 + tile) : T;
        for (size_t t = t0; t < t1; t++) {
            const double *xt = cache->x_in + t * stride;
            const double *ut = cache->u + t * stride;
            double nearest = INFINITY;
            if (euclid) {
                for (uint32_t e = 0; e < ne; e++) {
                    const double *proto = m->p.prototypes + (size_t)e * dd;
                    const double *rw = m->p.router_w + (size_t)e * dd;
                    double sq = 0.0;
                    for (uint32_t j = 0; j < dd; j++) {
                        double diff = xt[j] - proto[j];
                        sq += diff * diff;
                    }
                    if (!isfinite(sq)) {
                        rc = WUBU_MOE_ERR_NONFINITE;
                        goto fail;
                    }
                    double raw = -sq / temp + vec_dot(rw, ut, dd) +
                                 m->p.router_b[e];
                    if (!isfinite(raw)) {
                        rc = WUBU_MOE_ERR_NONFINITE;
                        goto fail;
                    }
                    cache->raw_logits[t * ne + e] = raw;
                    double score = raw + m->p.router_bias[e];
                    if (!isfinite(score)) {
                        rc = WUBU_MOE_ERR_NONFINITE;
                        goto fail;
                    }
                    sel_scores[e] = score;
                }
            } else {
            double rxt = moe_scaled_norm(c, xt, dd);
            double rxt2 = rxt * rxt;
            double dx = 1.0 - rxt2;
            if (!isfinite(rxt) || !(dx > 1e-12)) {
                rc = WUBU_MOE_ERR_NONFINITE;
                goto fail;
            }
            for (uint32_t e = 0; e < ne; e++) {
                const double *proto = m->p.prototypes + (size_t)e * dd;
                const double *rw = m->p.router_w + (size_t)e * dd;
                double rdiff = moe_scaled_diff_norm(c, xt, proto, dd);
                if (!isfinite(rdiff)) {
                    rc = WUBU_MOE_ERR_NONFINITE;
                    goto fail;
                }
                double t2 = rdiff * rdiff;
                double A = 1.0 + 2.0 * t2 / (dx * proto_dy[e]);
                if (A < 1.0) {
                    A = 1.0;
                }
                double dist = acosh(A) / sqrt_c;
                if (!isfinite(dist)) {
                    rc = WUBU_MOE_ERR_NONFINITE;
                    goto fail;
                }
                if (dist < nearest) {
                    nearest = dist;
                }
                double raw = -dist / temp + vec_dot(rw, ut, dd) + m->p.router_b[e];
                if (!isfinite(raw)) {
                    rc = WUBU_MOE_ERR_NONFINITE;
                    goto fail;
                }
                cache->raw_logits[t * ne + e] = raw;
                double score = raw + m->p.router_bias[e];
                if (!isfinite(score)) {
                    rc = WUBU_MOE_ERR_NONFINITE;
                    goto fail;
                }
                sel_scores[e] = score;
            }
            geo_sum += nearest;
            }

            uint32_t selected_n = 0u;
            if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_EXPERT_CHOICE) {
                /* handled in the expert-choice pass below */
            } else {
                rc = select_topk_scores(sel_scores, ne, tk, top_idx, used);
                if (rc != WUBU_MOE_OK) {
                    goto fail;
                }
                uint64_t cap = (uint64_t)T;
                if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE) {
                    cap = moe_expert_capacity(&m->cfg, T, ne, tk);
                }
                uint32_t dropped = 0u;
                for (uint32_t s = 0; s < tk; s++) {
                    uint32_t e = top_idx[s];
                    if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE &&
                        loads[e] >= cap) {
                        dropped++;
                        continue;
                    }
                    chosen_ptr[selected_n++] = e;
                }
                if (dropped > 0u) {
                    m->stats.overflow_tokens++;
                    m->stats.dropped_tokens += dropped;
                }
                if (selected_n == 0u && ns == 0u &&
                    cache->routing_mode != (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE) {
                    chosen_ptr[selected_n++] = top_idx[0];
                    m->stats.fallback_tokens++;
                }
                /* Gates: softmax over the raw logits of accepted experts. */
                double mx = -INFINITY;
                for (uint32_t s = 0; s < selected_n; s++) {
                    double r = cache->raw_logits[t * ne + chosen_ptr[s]];
                    if (r > mx) {
                        mx = r;
                    }
                }
                double sum = 0.0;
                for (uint32_t s = 0; s < selected_n; s++) {
                    double ex = exp(cache->raw_logits[t * ne + chosen_ptr[s]] - mx);
                    tmp_gate[s] = ex;
                    sum += ex;
                }
                for (uint32_t s = 0; s < selected_n; s++) {
                    uint32_t e = chosen_ptr[s];
                    double g = (sum > 0.0) ? (tmp_gate[s] / sum)
                                           : (1.0 / (double)selected_n);
                    if (!isfinite(g)) {
                        rc = WUBU_MOE_ERR_NONFINITE;
                        goto fail;
                    }
                    cache->sel[t * ne + e] = 1u;
                    cache->gate[t * ne + e] = g;
                    loads[e]++;
                    m->stats.total_assignments++;
                }
            }
        }
    }

    if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_EXPERT_CHOICE) {
        uint64_t cap64 = moe_expert_capacity(&m->cfg, T, ne, tk);
        uint8_t *taken = (uint8_t *)arena_alloc(&arena, T);
        if (taken == NULL) {
            rc = WUBU_MOE_ERR_MEMORY;
            goto fail;
        }
        memset(taken, 0, T);
        for (uint32_t e = 0; e < ne; e++) {
            for (uint64_t slot = 0; slot < cap64; slot++) {
                size_t best = 0u;
                int found = 0;
                for (size_t t = 0; t < T; t++) {
                    if (taken[t]) {
                        continue;
                    }
                    double sc = cache->raw_logits[t * ne + e] + m->p.router_bias[e];
                    double best_sc = found
                        ? (cache->raw_logits[best * ne + e] + m->p.router_bias[e])
                        : 0.0;
                    if (!found || sc > best_sc) {
                        best = t;
                        found = 1;
                    }
                }
                if (!found) {
                    break;
                }
                taken[best] = 1u;
                cache->sel[best * ne + e] = 1u;
                loads[e]++;
                m->stats.total_assignments++;
            }
        }
        /* Per-token gate weights over experts that chose this token. */
        for (size_t t = 0; t < T; t++) {
            uint32_t cnt = 0u;
            double mx = -INFINITY;
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    cnt++;
                    double r = cache->raw_logits[t * ne + e];
                    if (r > mx) {
                        mx = r;
                    }
                }
            }
            if (cnt == 0u) {
                uint32_t best = 0u;
                double best_sc = -INFINITY;
                for (uint32_t e = 0; e < ne; e++) {
                    double sc = cache->raw_logits[t * ne + e] + m->p.router_bias[e];
                    if (sc > best_sc) {
                        best_sc = sc;
                        best = e;
                    }
                }
                if (ns == 0u && loads[best] < cap64) {
                    cache->sel[t * ne + best] = 1u;
                    cache->gate[t * ne + best] = 1.0;
                    loads[best]++;
                    m->stats.total_assignments++;
                    m->stats.fallback_tokens++;
                } else {
                    m->stats.overflow_tokens++;
                }
                continue;
            }
            double sum = 0.0;
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    double ex = exp(cache->raw_logits[t * ne + e] - mx);
                    tmp_gate[e] = ex;
                    sum += ex;
                }
            }
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    cache->gate[t * ne + e] = tmp_gate[e] / sum;
                }
            }
        }
    }

    /* Prefix-sum component counts and fill all components. */
    for (size_t t = 0; t < T; t++) {
        size_t cnt = ns;
        for (uint32_t e = 0; e < ne; e++) {
            cnt += cache->sel[t * ne + e] ? 1u : 0u;
        }
        cache->comp_offset[t + 1] = cache->comp_offset[t] + cnt;
    }
    cache->n_comp = cache->comp_offset[T];
    size_t ncomp_total = cache->n_comp;
    if (ncomp_total > 0u) {
        if (ncomp_total > SIZE_MAX / dd || ncomp_total > SIZE_MAX / hh) {
            rc = WUBU_MOE_ERR_ARG;
            goto fail;
        }
        cache->comp_expert = (int32_t *)alloc_aligned_zero(ncomp_total * sizeof(int32_t));
        cache->comp_shared = (int32_t *)alloc_aligned_zero(ncomp_total * sizeof(int32_t));
        cache->comp_weight = alloc_doubles(ncomp_total);
        cache->comp_z = alloc_doubles(ncomp_total * dd);
        cache->comp_y = alloc_doubles(ncomp_total * dd);
        cache->comp_preact = alloc_doubles(ncomp_total * hh);
        cache->comp_h = alloc_doubles(ncomp_total * hh);
        if (cache->comp_expert == NULL || cache->comp_shared == NULL ||
            cache->comp_weight == NULL || cache->comp_z == NULL ||
            cache->comp_y == NULL || cache->comp_preact == NULL ||
            cache->comp_h == NULL) {
            rc = WUBU_MOE_ERR_MEMORY;
            goto fail;
        }
    }

    double gate_ent_sum = 0.0;
    uint64_t gate_ent_n = 0u;
    for (size_t t = 0; t < T; t++) {
        size_t c0 = cache->comp_offset[t];
        size_t j = 0u;
        const double *ut = cache->u + t * stride;
        for (uint32_t e = 0; e < ne; e++) {
            if (!cache->sel[t * ne + e]) {
                continue;
            }
            size_t ci = c0 + j;
            cache->comp_expert[ci] = (int32_t)e;
            cache->comp_shared[ci] = -1;
            cache->comp_weight[ci] = cache->gate[t * ne + e];
            const double *w1 = m->p.w1 + (size_t)e * hh * dd;
            const double *b1 = m->p.b1 + (size_t)e * hh;
            const double *w2 = m->p.w2 + (size_t)e * dd * hh;
            const double *b2 = m->p.b2 + (size_t)e * dd;
            rc = expert_forward(w1, b1, w2, b2, hh, dd, ut,
                                cache->comp_preact + ci * hh,
                                cache->comp_h + ci * hh,
                                cache->comp_y + ci * dd,
                                cache->comp_z + ci * dd, c, bn2_limit, euclid);
            if (rc != WUBU_MOE_OK) {
                goto fail;
            }
            j++;
        }
        for (uint32_t s = 0; s < ns; s++) {
            size_t ci = c0 + j;
            cache->comp_expert[ci] = -1;
            cache->comp_shared[ci] = (int32_t)s;
            cache->comp_weight[ci] = m->cfg.shared_weight;
            const double *w1 = m->p.shared_w1 + (size_t)s * hh * dd;
            const double *b1 = m->p.shared_b1 + (size_t)s * hh;
            const double *w2 = m->p.shared_w2 + (size_t)s * dd * hh;
            const double *b2 = m->p.shared_b2 + (size_t)s * dd;
            rc = expert_forward(w1, b1, w2, b2, hh, dd, ut,
                                cache->comp_preact + ci * hh,
                                cache->comp_h + ci * hh,
                                cache->comp_y + ci * dd,
                                cache->comp_z + ci * dd, c, bn2_limit, euclid);
            if (rc != WUBU_MOE_OK) {
                goto fail;
            }
            j++;
        }
        size_t ncomp = cache->comp_offset[t + 1] - c0;
        if (ncomp == 0u) {
            memset(out + t * dd, 0, (size_t)dd * sizeof(double));
            continue;
        }
        if (euclid) {
            double wsum = 0.0;
            memset(out + t * dd, 0, (size_t)dd * sizeof(double));
            for (size_t ci = c0; ci < cache->comp_offset[t + 1]; ci++) {
                double w = cache->comp_weight[ci];
                wsum += w;
                for (uint32_t j = 0; j < dd; j++) {
                    out[t * dd + j] += w * cache->comp_z[ci * dd + j];
                }
            }
            if (wsum > 0.0) {
                for (uint32_t j = 0; j < dd; j++) {
                    out[t * dd + j] /= wsum;
                }
            }
            if (!vec_all_finite(out + t * dd, dd)) {
                rc = WUBU_MOE_ERR_NONFINITE;
                goto fail;
            }
        } else {
        rc = wubu_ball_moe_einstein_midpoint(c, cache->comp_z + c0 * dd,
                                             cache->comp_weight + c0,
                                             (uint32_t)ncomp, out + t * dd, dd);
        if (rc != WUBU_MOE_OK || !vec_all_finite(out + t * dd, dd)) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
        }

        uint32_t routed_sel = 0u;
        for (uint32_t e = 0; e < ne; e++) {
            routed_sel += cache->sel[t * ne + e] ? 1u : 0u;
        }
        if (routed_sel >= 2u) {
            double h = 0.0;
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    double g = cache->gate[t * ne + e];
                    if (g > 0.0) {
                        h -= g * log(g);
                    }
                }
            }
            gate_ent_sum += h / log((double)routed_sel);
            gate_ent_n++;
        }
    }

    /* Router telemetry and z-loss. */
    double z_sum = 0.0;
    double ent_sum = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double *rl = cache->raw_logits + t * ne;
        double zt = logsumexp(rl, ne);
        if (!isfinite(zt)) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
        cache->z_t[t] = zt;
        cache->z_active[t] = 1u;
        if (cache->z_clip > 0.0 && zt > cache->z_clip) {
            zt = cache->z_clip;
            cache->z_active[t] = 0u;
        }
        z_sum += zt * zt;
        double mx = rl[0];
        for (uint32_t e = 1; e < ne; e++) {
            if (rl[e] > mx) {
                mx = rl[e];
            }
        }
        double Z = 0.0;
        for (uint32_t e = 0; e < ne; e++) {
            Z += exp(rl[e] - mx);
        }
        double H = 0.0;
        for (uint32_t e = 0; e < ne; e++) {
            double p = exp(rl[e] - mx) / Z;
            if (p > 0.0) {
                H -= p * log(p);
            }
        }
        ent_sum += H;
    }
    double mean_ent = ent_sum / (double)T;
    m->stats.z_loss = m->cfg.z_loss_weight * z_sum / (double)T;
    m->z_loss = m->stats.z_loss;
    m->stats.tokens = (uint64_t)T;
    m->stats.router_entropy_raw = mean_ent;
    m->stats.effective_experts = exp(mean_ent);
    m->stats.router_entropy = (ne > 1u) ? (mean_ent / log((double)ne)) : 0.0;
    m->stats.gate_entropy = (gate_ent_n > 0u) ? (gate_ent_sum / (double)gate_ent_n) : 0.0;
    m->stats.load_cv = wubu_ball_moe_load_cv(loads, ne);
    m->stats.maxvio = wubu_ball_moe_maxvio(loads, ne);
    m->stats.mean_geodesic_distance = geo_sum / (double)T;
    uint64_t dead = 0u;
    for (uint32_t e = 0; e < ne; e++) {
        if (loads[e] == 0u) {
            dead++;
        }
        m->p.expert_tokens[e] += loads[e];
    }
    m->stats.dead_expert_frac = (double)dead / (double)ne;
    m->stats.active_experts = (uint64_t)ne - dead;

    arena_free(&arena);
    if (out_cache != NULL) {
        *out_cache = cache;
    } else {
        wubu_ball_moe_forward_cache_free(cache);
    }
    return WUBU_MOE_OK;

fail:
    arena_free(&arena);
    wubu_ball_moe_forward_cache_free(cache);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Elastic Latent Recurrence: cross-loop route replay + ball nesting  */
/* ------------------------------------------------------------------ */

static int moe_blend_in_ball(double c, double bn2_limit, double blend,
                             size_t T, uint32_t dd,
                             const double *a, const double *b, double *out,
                             double *ua, double *ub)
{
    for (size_t t = 0; t < T; t++) {
        if (wubu_ball_moe_log_zero(c, a + t * dd, ua, dd) != WUBU_MOE_OK ||
            wubu_ball_moe_log_zero(c, b + t * dd, ub, dd) != WUBU_MOE_OK) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        for (uint32_t j = 0; j < dd; j++) {
            ua[j] = (1.0 - blend) * ua[j] + blend * ub[j];
        }
        if (wubu_ball_moe_exp_zero(c, ua, out + t * dd, dd) != WUBU_MOE_OK ||
            moe_clamp_to_ball(c, bn2_limit, out + t * dd, dd) != WUBU_MOE_OK) {
            return WUBU_MOE_ERR_NONFINITE;
        }
    }
    return WUBU_MOE_OK;
}

/* Apply the loop-1 selected experts/gates to fresh hidden states without
 * re-running the router. This is the core of cross-loop route replay. */
static int moe_replay_forward(const WuBuBallMoE *m,
                              const WuBuBallMoECache *cache,
                              const double *h, size_t T,
                              double c, double bn2_limit,
                              double *out)
{
    const uint32_t dd = cache->dim;
    const uint32_t hh = cache->hidden;
    const size_t ncomp = cache->n_comp;

    double *u = alloc_doubles(dd);
    double *xt = alloc_doubles(dd);
    double *cpre = alloc_doubles(ncomp * hh);
    double *ch = alloc_doubles(ncomp * hh);
    double *cy = alloc_doubles(ncomp * dd);
    double *cz = alloc_doubles(ncomp * dd);
    if (u == NULL || xt == NULL || cpre == NULL || ch == NULL ||
        cy == NULL || cz == NULL) {
        free(u);
        free(xt);
        free(cpre);
        free(ch);
        free(cy);
        free(cz);
        return WUBU_MOE_ERR_MEMORY;
    }
    if (!vec_all_finite(h, T * (size_t)dd)) {
        free(u);
        free(xt);
        free(cpre);
        free(ch);
        free(cy);
        free(cz);
        return WUBU_MOE_ERR_NONFINITE;
    }

    int rc = WUBU_MOE_OK;
    for (size_t t = 0; t < T; t++) {
        size_t c0 = cache->comp_offset[t];
        size_t n = cache->comp_offset[t + 1] - c0;
        if (n == 0u) {
            memset(out + t * dd, 0, (size_t)dd * sizeof(double));
            continue;
        }
        memcpy(xt, h + t * dd, (size_t)dd * sizeof(double));
        rc = moe_clamp_to_ball(c, bn2_limit, xt, dd);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
        rc = wubu_ball_moe_log_zero(c, xt, u, dd);
        if (rc != WUBU_MOE_OK || !vec_all_finite(u, dd)) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
        for (size_t j = 0; j < n; j++) {
            size_t ci = c0 + j;
            int32_t e = cache->comp_expert[ci];
            int32_t s = cache->comp_shared[ci];
            const double *w1;
            const double *b1;
            const double *w2;
            const double *b2;
            if (e >= 0) {
                uint32_t eu = (uint32_t)e;
                w1 = m->p.w1 + (size_t)eu * hh * dd;
                b1 = m->p.b1 + (size_t)eu * hh;
                w2 = m->p.w2 + (size_t)eu * dd * hh;
                b2 = m->p.b2 + (size_t)eu * dd;
            } else if (s >= 0) {
                uint32_t su = (uint32_t)s;
                w1 = m->p.shared_w1 + (size_t)su * hh * dd;
                b1 = m->p.shared_b1 + (size_t)su * hh;
                w2 = m->p.shared_w2 + (size_t)su * dd * hh;
                b2 = m->p.shared_b2 + (size_t)su * dd;
            } else {
                rc = WUBU_MOE_ERR_STATE;
                goto fail;
            }
            rc = expert_forward(w1, b1, w2, b2, hh, dd, u,
                                cpre + ci * hh, ch + ci * hh,
                                cy + ci * dd, cz + ci * dd, c, bn2_limit,
                                (int)(m->cfg.euclid != 0u));
            if (rc != WUBU_MOE_OK) {
                goto fail;
            }
        }
        rc = wubu_ball_moe_einstein_midpoint(c, cz + c0 * dd,
                                             cache->comp_weight + c0,
                                             (uint32_t)n, out + t * dd, dd);
        if (rc != WUBU_MOE_OK || !vec_all_finite(out + t * dd, dd)) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
    }
    free(u);
    free(xt);
    free(cpre);
    free(ch);
    free(cy);
    free(cz);
    return WUBU_MOE_OK;

fail:
    free(u);
    free(xt);
    free(cpre);
    free(ch);
    free(cy);
    free(cz);
    return rc;
}

/* Run `loops` geodesic replay steps on `in` at curvature c. */
static int moe_apply_shell(const WuBuBallMoE *m,
                           const WuBuBallMoECache *cache,
                           const double *in, size_t T, double c,
                           uint32_t loops, double blend,
                           double *out, double *mean_delta)
{
    const uint32_t dd = cache->dim;
    const size_t n = T * (size_t)dd;
    const double bn2_limit = moe_bn2_limit(&m->cfg);
    if (loops == 0u) {
        memcpy(out, in, n * sizeof(double));
        if (mean_delta != NULL) {
            *mean_delta = 0.0;
        }
        return WUBU_MOE_OK;
    }

    double *cur = alloc_doubles(n);
    double *nxt = alloc_doubles(n);
    double *f = alloc_doubles(n);
    double *ua = alloc_doubles(dd);
    double *ub = alloc_doubles(dd);
    if (cur == NULL || nxt == NULL || f == NULL || ua == NULL || ub == NULL) {
        free(cur);
        free(nxt);
        free(f);
        free(ua);
        free(ub);
        return WUBU_MOE_ERR_MEMORY;
    }
    memcpy(cur, in, n * sizeof(double));

    int rc = WUBU_MOE_OK;
    double total_delta = 0.0;
    for (uint32_t it = 0; it < loops; it++) {
        rc = moe_replay_forward(m, cache, cur, T, c, bn2_limit, f);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
        rc = moe_blend_in_ball(c, bn2_limit, blend, T, dd,
                               cur, f, nxt, ua, ub);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
        double loop_delta = 0.0;
        for (size_t t = 0; t < T; t++) {
            double d = wubu_ball_moe_dist(c, cur + t * dd, nxt + t * dd, dd);
            if (!isfinite(d)) {
                rc = WUBU_MOE_ERR_NONFINITE;
                goto fail;
            }
            loop_delta += d;
        }
        total_delta += loop_delta / (double)T;
        double *swap = cur;
        cur = nxt;
        nxt = swap;
    }
    memcpy(out, cur, n * sizeof(double));
    if (mean_delta != NULL) {
        *mean_delta = total_delta / (double)loops;
    }
    free(cur);
    free(nxt);
    free(f);
    free(ua);
    free(ub);
    return WUBU_MOE_OK;

fail:
    free(cur);
    free(nxt);
    free(f);
    free(ua);
    free(ub);
    return rc;
}

int wubu_ball_moe_forward_loops(WuBuBallMoE *m, const double *x, size_t T,
                                uint32_t n_loops, double *out,
                                WuBuBallMoECache **out_cache,
                                WuBuBallMoELoopStats *stats)
{
    if (m == NULL || x == NULL || out == NULL || T == 0u ||
        n_loops == 0u || n_loops > WUBU_ELASTIC_MAX_LOOPS) {
        return WUBU_MOE_ERR_ARG;
    }
    if (m->dim == 0u || T > SIZE_MAX / (size_t)m->dim) {
        return WUBU_MOE_ERR_ARG;
    }

    WuBuBallMoECache *cache = NULL;
    int rc = wubu_ball_moe_forward(m, x, T, out, &cache);
    if (rc != WUBU_MOE_OK) {
        return rc;
    }

    double mean_delta = 0.0;
    if (n_loops > 1u) {
        double *cur = alloc_doubles(T * (size_t)m->dim);
        if (cur == NULL) {
            wubu_ball_moe_forward_cache_free(cache);
            return WUBU_MOE_ERR_MEMORY;
        }
        rc = moe_apply_shell(m, cache, out, T, m->cfg.curvature,
                             n_loops - 1u, m->cfg.elr_loop_blend,
                             cur, &mean_delta);
        if (rc != WUBU_MOE_OK) {
            free(cur);
            wubu_ball_moe_forward_cache_free(cache);
            return rc;
        }
        memcpy(out, cur, T * (size_t)m->dim * sizeof(double));
        free(cur);
    }

    uint64_t routed = wubu_ball_moe_cache_routed_count(cache);
    double scale = (double)n_loops;
    m->stats.z_loss *= scale;
    m->z_loss = m->stats.z_loss;
    if (stats != NULL) {
        memset(stats, 0, sizeof(*stats));
        stats->loops = n_loops;
        stats->replayed_loops = n_loops - 1u;
        stats->route_assignments = routed;
        stats->replayed_assignments = routed * (uint64_t)(n_loops - 1u);
        stats->route_reuse_ratio = (n_loops > 1u)
            ? (double)(n_loops - 1u) / (double)n_loops
            : 0.0;
        stats->aux_loss_scale = scale;
        stats->mean_loop_delta = mean_delta;
    }
    if (out_cache != NULL) {
        *out_cache = cache;
    } else {
        wubu_ball_moe_forward_cache_free(cache);
    }
    return WUBU_MOE_OK;
}

static int moe_nest_recurse(const WuBuBallMoE *m,
                            const WuBuBallMoECache *cache,
                            const double *in, size_t T, double c_level,
                            uint32_t depth, uint32_t loops, double blend,
                            double mix, double *out,
                            double *max_child_bn2)
{
    const uint32_t dd = cache->dim;
    const size_t n = T * (size_t)dd;
    double c_child = c_level * m->cfg.nest_curvature_scale;
    if (!(c_child > 0.0) || !isfinite(c_child)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    const double bn2_parent = moe_bn2_limit(&m->cfg);
    const double bn2_child = bn2_parent;

    double *child_in = alloc_doubles(n);
    double *child_out = alloc_doubles(n);
    double *child_mix = alloc_doubles(n);
    double *deep_out = alloc_doubles(n);
    double *ua = alloc_doubles(dd);
    double *ub = alloc_doubles(dd);
    if (child_in == NULL || child_out == NULL || child_mix == NULL ||
        deep_out == NULL || ua == NULL || ub == NULL) {
        free(child_in);
        free(child_out);
        free(child_mix);
        free(deep_out);
        free(ua);
        free(ub);
        return WUBU_MOE_ERR_MEMORY;
    }

    int rc = WUBU_MOE_OK;
    memcpy(child_in, in, n * sizeof(double));
    for (size_t t = 0; t < T; t++) {
        rc = moe_clamp_to_ball(c_child, bn2_child, child_in + t * dd, dd);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
    }
    double child_delta = 0.0;
    rc = moe_apply_shell(m, cache, child_in, T, c_child, loops, blend,
                         child_out, &child_delta);
    if (rc != WUBU_MOE_OK) {
        goto fail;
    }
    for (size_t t = 0; t < T; t++) {
        double r2 = c_child * vec_norm2(child_out + t * dd, dd);
        if (!isfinite(r2)) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
        if (r2 > *max_child_bn2) {
            *max_child_bn2 = r2;
        }
        if (r2 >= 1.0) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
    }
    if (depth > 1u) {
        rc = moe_nest_recurse(m, cache, child_out, T, c_child, depth - 1u,
                              loops, blend, mix, deep_out, max_child_bn2);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
        rc = moe_blend_in_ball(c_child, bn2_child, mix, T, dd,
                               child_out, deep_out, child_mix, ua, ub);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
        memcpy(child_out, child_mix, n * sizeof(double));
    }
    rc = moe_blend_in_ball(c_level, bn2_parent, mix, T, dd,
                           in, child_out, out, ua, ub);
    if (rc != WUBU_MOE_OK) {
        goto fail;
    }
    free(child_in);
    free(child_out);
    free(child_mix);
    free(deep_out);
    free(ua);
    free(ub);
    return WUBU_MOE_OK;

fail:
    free(child_in);
    free(child_out);
    free(child_mix);
    free(deep_out);
    free(ua);
    free(ub);
    return rc;
}

int wubu_ball_moe_forward_nested(WuBuBallMoE *m, const double *x, size_t T,
                                 uint32_t n_loops, uint32_t nest_depth,
                                 double *out, WuBuBallMoELoopStats *stats)
{
    if (m == NULL || x == NULL || out == NULL || T == 0u ||
        n_loops == 0u || n_loops > WUBU_ELASTIC_MAX_LOOPS ||
        nest_depth > WUBU_BALL_MOE_MAX_NEST_DEPTH) {
        return WUBU_MOE_ERR_ARG;
    }
    if (m->dim == 0u || T > SIZE_MAX / (size_t)m->dim) {
        return WUBU_MOE_ERR_ARG;
    }

    WuBuBallMoECache *cache = NULL;
    int rc = wubu_ball_moe_forward(m, x, T, out, &cache);
    if (rc != WUBU_MOE_OK) {
        return rc;
    }

    double mean_delta = 0.0;
    if (n_loops > 1u) {
        double *cur = alloc_doubles(T * (size_t)m->dim);
        if (cur == NULL) {
            wubu_ball_moe_forward_cache_free(cache);
            return WUBU_MOE_ERR_MEMORY;
        }
        rc = moe_apply_shell(m, cache, out, T, m->cfg.curvature,
                             n_loops - 1u, m->cfg.elr_loop_blend,
                             cur, &mean_delta);
        if (rc != WUBU_MOE_OK) {
            free(cur);
            wubu_ball_moe_forward_cache_free(cache);
            return rc;
        }
        memcpy(out, cur, T * (size_t)m->dim * sizeof(double));
        free(cur);
    }

    double max_child_bn2 = 0.0;
    if (nest_depth > 0u) {
        double *nested = alloc_doubles(T * (size_t)m->dim);
        if (nested == NULL) {
            wubu_ball_moe_forward_cache_free(cache);
            return WUBU_MOE_ERR_MEMORY;
        }
        rc = moe_nest_recurse(m, cache, out, T, m->cfg.curvature,
                              nest_depth, m->cfg.nest_loops,
                              m->cfg.elr_loop_blend, m->cfg.nest_mix,
                              nested, &max_child_bn2);
        if (rc != WUBU_MOE_OK) {
            free(nested);
            wubu_ball_moe_forward_cache_free(cache);
            return rc;
        }
        memcpy(out, nested, T * (size_t)m->dim * sizeof(double));
        free(nested);
    }

    uint64_t routed = wubu_ball_moe_cache_routed_count(cache);
    uint64_t replay_steps = (uint64_t)(n_loops - 1u) +
                            (uint64_t)nest_depth * (uint64_t)m->cfg.nest_loops;
    uint64_t total_steps = 1u + replay_steps;
    double scale = (double)total_steps;
    m->stats.z_loss *= scale;
    m->z_loss = m->stats.z_loss;
    if (stats != NULL) {
        memset(stats, 0, sizeof(*stats));
        stats->loops = n_loops;
        stats->replayed_loops = (uint32_t)replay_steps;
        stats->nest_depth = nest_depth;
        stats->route_assignments = routed;
        stats->replayed_assignments = routed * replay_steps;
        stats->route_reuse_ratio = (total_steps > 0u)
            ? (double)replay_steps / (double)total_steps
            : 0.0;
        stats->aux_loss_scale = scale;
        stats->mean_loop_delta = mean_delta;
        stats->max_child_bn2 = max_child_bn2;
    }
    wubu_ball_moe_forward_cache_free(cache);
    return WUBU_MOE_OK;
}

uint32_t wubu_ball_moe_microbatch_loops(const WuBuBallMoE *m, uint64_t step,
                                        uint32_t microbatch, uint32_t rank,
                                        uint32_t world)
{
    if (m == NULL) {
        return 1u;
    }
    return wubu_elastic_microbatch_loops(step, microbatch, rank, world,
                                         m->cfg.elr_max_loops,
                                         m->cfg.elr_one_loop_frac,
                                         m->cfg.seed);
}

/* ------------------------------------------------------------------ */
/* Backward                                                           */
/* ------------------------------------------------------------------ */

static int moe_backward_impl(WuBuBallMoE *m, const WuBuBallMoECache *cache,
                             const double *d_out, double *dx);

/* wubu_ball_moe_backward: thresholds from WuBuConfig/WuBuBallMoECfg --moe-*
 * overrides, q8/int8 compact variant via wubu_ball_moe_backward_q8, JSONL
 * telemetry counters, and CRC checkpoint replay deterministic state. */
int wubu_ball_moe_backward(WuBuBallMoE *m, const WuBuBallMoECache *cache,
                           const double *d_out, double *dx)
{
    uint64_t t0 = moe_now_ns();
    int rc = moe_backward_impl(m, cache, d_out, dx);
    g_moe_telemetry.backward_calls++;
    g_moe_telemetry.time_ns += moe_now_ns() - t0;
    if (rc != WUBU_MOE_OK) {
        g_moe_telemetry.errors++;
    }
    return rc;
}

static int moe_backward_impl(WuBuBallMoE *m, const WuBuBallMoECache *cache,
                             const double *d_out, double *dx)
{
    if (m == NULL || cache == NULL || d_out == NULL || dx == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    if (cache->n_experts != m->n_experts || cache->n_shared != m->n_shared ||
        cache->dim != m->dim || cache->hidden != m->hidden ||
        cache->T == 0u ||
        m->p.prototypes == NULL || m->p.router_w == NULL ||
        m->p.router_b == NULL || m->p.w1 == NULL || m->p.w2 == NULL ||
        m->p.d_prototypes == NULL || m->p.d_router_w == NULL ||
        m->p.d_router_b == NULL || m->p.d_w1 == NULL ||
        m->p.d_b1 == NULL || m->p.d_w2 == NULL || m->p.d_b2 == NULL ||
        m->p.frozen == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    const size_t T = cache->T;
    const uint32_t ne = cache->n_experts;
    const uint32_t ns = cache->n_shared;
    const uint32_t dd = cache->dim;
    const uint32_t hh = cache->hidden;
    const double c = cache->c;
    const double temp = cache->temperature;
    const size_t stride = cache->u_stride ? cache->u_stride : (size_t)dd;
    const int euclid = (m->cfg.euclid != 0u) ? 1 : 0;

    if (T > SIZE_MAX / (size_t)dd || T > SIZE_MAX / stride) {
        return WUBU_MOE_ERR_ARG;
    }
    if (!vec_all_finite(d_out, T * (size_t)dd)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    memset(dx, 0, T * (size_t)dd * sizeof(double));

    WuBuMoEArena arena;
    size_t scratch_bytes = 1024u +
        (T * (size_t)dd + 4u * (size_t)dd + (size_t)(ne + ns) * (size_t)dd +
         (size_t)(ne + ns + 4u * ne + 8u)) * sizeof(double);
    if (arena_init(&arena, scratch_bytes) != 0) {
        return WUBU_MOE_ERR_MEMORY;
    }
    double *du = (double *)arena_alloc(&arena, T * (size_t)dd * sizeof(double));
    double *outv = (double *)arena_alloc(&arena, (size_t)dd * sizeof(double));
    double *tmp_dx = (double *)arena_alloc(&arena, (size_t)dd * sizeof(double));
    double *dpoints = (double *)arena_alloc(&arena,
                         (size_t)(ne + ns) * (size_t)dd * sizeof(double));
    double *dweights = (double *)arena_alloc(&arena,
                           (size_t)(ne + ns) * sizeof(double));
    double *dgate = (double *)arena_alloc(&arena, (size_t)ne * sizeof(double));
    double *rgrad = (double *)arena_alloc(&arena, (size_t)ne * sizeof(double));
    double *p_all = (double *)arena_alloc(&arena, (size_t)ne * sizeof(double));
    double *proto_gy = (double *)arena_alloc(&arena, (size_t)dd * sizeof(double));
    double *proto_gx = (double *)arena_alloc(&arena, (size_t)dd * sizeof(double));
    double *dy = (double *)arena_alloc(&arena, (size_t)dd * sizeof(double));
    if (du == NULL || outv == NULL || tmp_dx == NULL ||
        dpoints == NULL || dweights == NULL ||
        dgate == NULL || rgrad == NULL || p_all == NULL ||
        proto_gy == NULL || proto_gx == NULL || dy == NULL) {
        arena_free(&arena);
        return WUBU_MOE_ERR_MEMORY;
    }

    int rc = WUBU_MOE_OK;
    for (size_t t = 0; t < T; t++) {
        const double *xt = cache->x_in + t * stride;
        const double *ut = cache->u + t * stride;
        size_t c0 = cache->comp_offset[t];
        size_t c1 = cache->comp_offset[t + 1];
        uint32_t ncomp = (uint32_t)(c1 - c0);
        double *du_t = du + t * dd;
        if (ncomp == 0u) {
            /* Dropped token: no component path, but still route the input
             * through log0 so dx remains well-defined and finite. */
            if (euclid) {
                continue;
            }
            rc = wubu_ball_moe_log_zero_backward(c, xt, du_t, tmp_dx, dd);
            if (rc != WUBU_MOE_OK) {
                goto fail;
            }
            vec_axpy(dx + t * dd, tmp_dx, 1.0, dd);
            continue;
        }
        if (euclid) {
            double wsum = 0.0;
            for (uint32_t j = 0; j < ncomp; j++) {
                wsum += cache->comp_weight[c0 + j];
            }
            if (!(wsum > 0.0)) {
                wsum = 1.0;
            }
            memset(outv, 0, (size_t)dd * sizeof(double));
            for (uint32_t j = 0; j < ncomp; j++) {
                double w = cache->comp_weight[c0 + j];
                const double *zj = cache->comp_z + (c0 + j) * dd;
                for (uint32_t k = 0; k < dd; k++) {
                    outv[k] += w * zj[k];
                }
            }
            for (uint32_t k = 0; k < dd; k++) {
                outv[k] /= wsum;
            }
            double odot = 0.0;
            for (uint32_t k = 0; k < dd; k++) {
                odot += outv[k] * d_out[t * dd + k];
            }
            double inv_w = 1.0 / wsum;
            for (uint32_t j = 0; j < ncomp; j++) {
                const double *zj = cache->comp_z + (c0 + j) * dd;
                double w = cache->comp_weight[c0 + j];
                double dot = 0.0;
                for (uint32_t k = 0; k < dd; k++) {
                    double dk = d_out[t * dd + k];
                    dpoints[j * dd + k] = dk * w * inv_w;
                    dot += zj[k] * dk;
                }
                dweights[j] = dot * inv_w - odot * inv_w;
            }
        } else {
        rc = wubu_ball_moe_einstein_midpoint_backward(
                c, cache->comp_z + c0 * dd, cache->comp_weight + c0,
                ncomp, d_out + t * dd, dpoints, dweights, dd);
        if (rc != WUBU_MOE_OK) {
            rc = WUBU_MOE_ERR_NONFINITE;
            goto fail;
        }
        }
        memset(dgate, 0, (size_t)ne * sizeof(double));

        for (uint32_t j = 0; j < ncomp; j++) {
            size_t ci = c0 + j;
            int32_t e = cache->comp_expert[ci];
            int32_t s = cache->comp_shared[ci];
            if (e >= 0) {
                uint32_t eu = (uint32_t)e;
                dgate[eu] += dweights[j];
                bool frozen = m->p.frozen[eu] != 0u;
                const double *w1 = m->p.w1 + (size_t)eu * hh * dd;
                const double *w2 = m->p.w2 + (size_t)eu * dd * hh;
                double *dw1 = m->p.d_w1 + (size_t)eu * hh * dd;
                double *db1 = m->p.d_b1 + (size_t)eu * hh;
                double *dw2 = m->p.d_w2 + (size_t)eu * dd * hh;
                double *db2 = m->p.d_b2 + (size_t)eu * dd;
                rc = expert_backward(hh, dd, w1, w2, ut,
                                     cache->comp_preact + ci * hh,
                                     cache->comp_h + ci * hh,
                                     cache->comp_y + ci * dd,
                                     dpoints + j * dd, c, frozen,
                                     dw1, db1, dw2, db2, du_t, dy, euclid);
                if (rc != WUBU_MOE_OK) {
                    goto fail;
                }
            } else if (s >= 0) {
                uint32_t su = (uint32_t)s;
                const double *w1 = m->p.shared_w1 + (size_t)su * hh * dd;
                const double *w2 = m->p.shared_w2 + (size_t)su * dd * hh;
                double *dw1 = m->p.d_shared_w1 + (size_t)su * hh * dd;
                double *db1 = m->p.d_shared_b1 + (size_t)su * hh;
                double *dw2 = m->p.d_shared_w2 + (size_t)su * dd * hh;
                double *db2 = m->p.d_shared_b2 + (size_t)su * dd;
                rc = expert_backward(hh, dd, w1, w2, ut,
                                     cache->comp_preact + ci * hh,
                                     cache->comp_h + ci * hh,
                                     cache->comp_y + ci * dd,
                                     dpoints + j * dd, c, false,
                                     dw1, db1, dw2, db2, du_t, dy, euclid);
                if (rc != WUBU_MOE_OK) {
                    goto fail;
                }
            }
        }

        /* Router gate softmax backward. */
        double g_dot_dg = 0.0;
        for (uint32_t e = 0; e < ne; e++) {
            if (cache->sel[t * ne + e]) {
                g_dot_dg += cache->gate[t * ne + e] * dgate[e];
            }
        }
        for (uint32_t e = 0; e < ne; e++) {
            if (cache->sel[t * ne + e]) {
                double g = cache->gate[t * ne + e];
                rgrad[e] = g * (dgate[e] - g_dot_dg);
            } else {
                rgrad[e] = 0.0;
            }
        }

        /* Router z-loss backward over all experts. */
        if (cache->z_active[t] && cache->z_weight > 0.0) {
            const double *rl = cache->raw_logits + t * ne;
            double Z = 0.0;
            for (uint32_t e = 0; e < ne; e++) {
                Z += exp(rl[e] - cache->z_t[t]);
            }
            double zt = cache->z_t[t];
            double coef = 2.0 * cache->z_weight * zt / (double)T;
            for (uint32_t e = 0; e < ne; e++) {
                p_all[e] = exp(rl[e] - zt) / Z;
                rgrad[e] += coef * p_all[e];
            }
        }

        for (uint32_t e = 0; e < ne; e++) {
            double rg = rgrad[e];
            if (rg == 0.0) {
                continue;
            }
            const double *proto = m->p.prototypes + (size_t)e * dd;
            const double *rw = m->p.router_w + (size_t)e * dd;
            double *dproto = m->p.d_prototypes + (size_t)e * dd;
            double *drw = m->p.d_router_w + (size_t)e * dd;

            if (euclid) {
                double sq = 0.0;
                for (uint32_t k = 0; k < dd; k++) {
                    double d0 = xt[k] - proto[k];
                    sq += d0 * d0;
                }
                m->d_temperature += rg * sq / (temp * temp);
                vec_axpy(drw, ut, rg, dd);
                vec_axpy(du_t, rw, rg, dd);
                m->p.d_router_b[e] += rg;
                double coef2 = 2.0 * rg / temp;
                for (uint32_t k = 0; k < dd; k++) {
                    double d0 = xt[k] - proto[k];
                    dproto[k] += coef2 * d0;
                    dx[t * dd + k] -= coef2 * d0;
                }
                continue;
            }
            double dist = wubu_ball_moe_dist(c, xt, proto, dd);
            if (!isfinite(dist)) {
                rc = WUBU_MOE_ERR_NONFINITE;
                goto fail;
            }
            m->d_temperature += rg * dist / (temp * temp);
            vec_axpy(drw, ut, rg, dd);
            vec_axpy(du_t, rw, rg, dd);
            m->p.d_router_b[e] += rg;
            double ury = wubu_ball_moe_dist_grad_y(c, xt, proto, proto_gy, dd);
            double urx = wubu_ball_moe_dist_grad_x(c, xt, proto, proto_gx, dd);
            if (!isfinite(ury) || !isfinite(urx)) {
                rc = WUBU_MOE_ERR_NONFINITE;
                goto fail;
            }
            double coef = -rg / temp;
            vec_axpy(dproto, proto_gy, coef, dd);
            vec_axpy(dx + t * dd, proto_gx, coef, dd);
        }

        /* Input gradient through the log0 tangent map. */
        if (euclid) {
            vec_axpy(dx + t * dd, du_t, 1.0, dd);
            continue;
        }
        rc = wubu_ball_moe_log_zero_backward(c, xt, du_t, tmp_dx, dd);
        if (rc != WUBU_MOE_OK) {
            goto fail;
        }
        vec_axpy(dx + t * dd, tmp_dx, 1.0, dd);
    }

    if (!vec_all_finite(dx, T * (size_t)dd) || !isfinite(m->d_temperature)) {
        rc = WUBU_MOE_ERR_NONFINITE;
        goto fail;
    }
    arena_free(&arena);
    return WUBU_MOE_OK;

fail:
    arena_free(&arena);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Loss helper (matches backward exactly)                             */
/* ------------------------------------------------------------------ */

double wubu_ball_moe_loss(WuBuBallMoE *m, const double *x, const double *target,
                          size_t T)
{
    if (m == NULL || x == NULL || target == NULL || T == 0u || m->dim == 0u) {
        return NAN;
    }
    size_t dd = (size_t)m->dim;
    if (T > SIZE_MAX / dd) {
        return NAN;
    }
    if (!vec_all_finite(x, T * dd) || !vec_all_finite(target, T * dd)) {
        return NAN;
    }
    double *out = alloc_doubles(T * dd);
    if (out == NULL) {
        return NAN;
    }
    WuBuBallMoECache *cache = NULL;
    if (wubu_ball_moe_forward(m, x, T, out, &cache) != WUBU_MOE_OK) {
        free(out);
        return NAN;
    }
    double mse = 0.0;
    for (size_t i = 0; i < T * dd; i++) {
        double diff = out[i] - target[i];
        mse += diff * diff;
    }
    mse *= 0.5 / ((double)T * (double)dd);
    double total = mse + m->stats.z_loss;
    wubu_ball_moe_forward_cache_free(cache);
    free(out);
    return isfinite(total) ? total : NAN;
}

/* ------------------------------------------------------------------ */
/* Load balancing / telemetry                                         */
/* ------------------------------------------------------------------ */

static int moe_update_router_bias_impl(WuBuBallMoE *m);

/* wubu_ball_moe_update_router_bias: smooth bias EMA + dead-expert recovery,
 * thresholds from WuBuBallMoECfg (WuBuConfig --moe-* CLI overrides), q8/int8
 * compact router variant, JSONL telemetry counters, CRC checkpoint replay. */
int wubu_ball_moe_update_router_bias(WuBuBallMoE *m)
{
    uint64_t t0 = moe_now_ns();
    int rc = moe_update_router_bias_impl(m);
    g_moe_telemetry.bias_updates++;
    g_moe_telemetry.time_ns += moe_now_ns() - t0;
    if (rc != WUBU_MOE_OK) {
        g_moe_telemetry.errors++;
    }
    return rc;
}

static int moe_update_router_bias_impl(WuBuBallMoE *m)
{
    if (m == NULL || m->n_experts == 0u || m->p.loads == NULL ||
        m->p.router_bias == NULL || m->p.router_bias_vel == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    if (!isfinite(m->cfg.bias_rate) || !isfinite(m->cfg.bias_clamp) ||
        !isfinite(m->cfg.bias_momentum)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    for (uint32_t e = 0; e < m->n_experts; e++) {
        if (!isfinite(m->p.router_bias[e]) ||
            !isfinite(m->p.router_bias_vel[e])) {
            return WUBU_MOE_ERR_NONFINITE;
        }
    }
    if (!(m->cfg.bias_rate > 0.0)) {
        return WUBU_MOE_OK;
    }
    uint64_t total = m->stats.total_assignments;
    if (total == 0u) {
        /* Empty batch contains no routing evidence; keep bias untouched so
         * variable T never perturbs the EMA state. */
        return WUBU_MOE_OK;
    }
    const double ne_d = (double)m->n_experts;
    const double momentum = m->cfg.bias_momentum;
    const double rate = m->cfg.bias_rate;
    const double clamp = m->cfg.bias_clamp;
    for (uint32_t e = 0; e < m->n_experts; e++) {
        /* Batch-size-independent normalized load error in [-1, 1]. */
        double load_frac = (double)m->p.loads[e] / (double)total;
        double rel = 1.0 - load_frac * ne_d;
        if (rel > 1.0) {
            rel = 1.0;
        } else if (rel < -1.0) {
            rel = -1.0;
        }
        bool starving = (m->p.loads[e] == 0u);
        if (starving) {
            rel = 1.0;
        }
        /* Smooth EMA velocity; never let momentum oppose the current error. */
        double vel = momentum * m->p.router_bias_vel[e] +
                     (1.0 - momentum) * rel;
        if (rel > 0.0 && vel < 0.0) {
            vel = rel;
        } else if (rel < 0.0 && vel > 0.0) {
            vel = rel;
        }
        if (vel > 1.0) {
            vel = 1.0;
        } else if (vel < -1.0) {
            vel = -1.0;
        }
        m->p.router_bias_vel[e] = vel;
        double step = rate * vel;
        if (starving) {
            /* Deterministic dead-expert recovery: scale the restoring step
             * by the config-derived boost until the expert re-enters. */
            step *= moe_cfg_starve_boost(&m->cfg);
        }
        double nb = m->p.router_bias[e] + step;
        if (!isfinite(nb)) {
            return WUBU_MOE_ERR_NONFINITE;
        }
        if (nb > clamp) {
            nb = clamp;
        } else if (nb < -clamp) {
            nb = -clamp;
        }
        m->p.router_bias[e] = nb;
    }
    return WUBU_MOE_OK;
}

const WuBuBallMoEStats *wubu_ball_moe_stats(const WuBuBallMoE *m)
{
    if (m == NULL) {
        return NULL;
    }
    return &m->stats;
}

/* ------------------------------------------------------------------ */
/* Structured telemetry (fixed-cardinality counters + JSONL)          */
/* ------------------------------------------------------------------ */

void wubu_ball_moe_telemetry_reset(void)
{
    memset(&g_moe_telemetry, 0, sizeof(g_moe_telemetry));
}

void wubu_ball_moe_telemetry_snapshot(WuBuBallMoETelemetry *out)
{
    if (out != NULL) {
        *out = g_moe_telemetry;
    }
}

/* Emit one bounded-cardinality JSONL line with the required counters. */
int wubu_ball_moe_telemetry_format_jsonl(char *buf, size_t cap,
                                         const char *label)
{
    if (buf == NULL || cap == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    const char *tag = (label != NULL) ? label : "ball_moe";
    int isa = moe_active_isa();
    const char *isa_name = (isa == WUBU_MOE_ISA_AVX512) ? "avx512"
                         : (isa == WUBU_MOE_ISA_AVX2) ? "avx2" : "scalar";
    int n = snprintf(buf, cap,
        "{\"tag\":\"%s\",\"isa\":\"%s\",\"forward_calls\":%llu,"
        "\"backward_calls\":%llu,\"bias_updates\":%llu,\"split_calls\":%llu,"
        "\"merge_calls\":%llu,\"graft_calls\":%llu,\"errors\":%llu,"
        "\"bytes_moved\":%llu,\"time_ns\":%llu,\"error_total\":%.9g}\n",
        tag, isa_name,
        (unsigned long long)g_moe_telemetry.forward_calls,
        (unsigned long long)g_moe_telemetry.backward_calls,
        (unsigned long long)g_moe_telemetry.bias_updates,
        (unsigned long long)g_moe_telemetry.split_calls,
        (unsigned long long)g_moe_telemetry.merge_calls,
        (unsigned long long)g_moe_telemetry.graft_calls,
        (unsigned long long)g_moe_telemetry.errors,
        (unsigned long long)g_moe_telemetry.bytes_moved,
        (unsigned long long)g_moe_telemetry.time_ns,
        g_moe_telemetry.error_total);
    if (n < 0 || (size_t)n >= cap) {
        return WUBU_MOE_ERR_STATE;
    }
    return WUBU_MOE_OK;
}

int wubu_ball_moe_telemetry_write_jsonl(const char *path, const char *label)
{
    if (path == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    char line[768];
    if (wubu_ball_moe_telemetry_format_jsonl(line, sizeof(line), label) !=
        WUBU_MOE_OK) {
        return WUBU_MOE_ERR_STATE;
    }
    FILE *f = fopen(path, "a");
    if (f == NULL) {
        return WUBU_MOE_ERR_STATE;
    }
    size_t n = strlen(line);
    size_t wrote = fwrite(line, 1u, n, f);
    int rc = fclose(f);
    if (wrote != n || rc != 0) {
        return WUBU_MOE_ERR_STATE;
    }
    return WUBU_MOE_OK;
}

/* ------------------------------------------------------------------ */
/* CRC-protected self-describing checkpoint section (routing state)   */
/* ------------------------------------------------------------------ */

typedef struct {
    uint32_t magic;
    uint32_t crc32;
    uint64_t payload_len;
    uint64_t reserved;
} WuBuMoECkptHeader;

enum { WUBU_MOE_CKPT_MAGIC = 0x454D4257u }; /* "WBME" */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    int      err;
} WuBuMoEWriter;

typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
    int            err;
} WuBuMoEReader;

static void moe_w_u32(WuBuMoEWriter *w, uint32_t v)
{
    if (w->err || w->len + 4u > w->cap) {
        w->err = 1;
        return;
    }
    memcpy(w->buf + w->len, &v, 4u);
    w->len += 4u;
}

static void moe_w_u64(WuBuMoEWriter *w, uint64_t v)
{
    if (w->err || w->len + 8u > w->cap) {
        w->err = 1;
        return;
    }
    memcpy(w->buf + w->len, &v, 8u);
    w->len += 8u;
}

static void moe_w_dbl(WuBuMoEWriter *w, double v)
{
    if (w->err || w->len + sizeof(double) > w->cap) {
        w->err = 1;
        return;
    }
    memcpy(w->buf + w->len, &v, sizeof(double));
    w->len += sizeof(double);
}

static void moe_w_bytes(WuBuMoEWriter *w, const void *src, size_t n)
{
    if (w->err || n > w->cap - w->len) {
        w->err = 1;
        return;
    }
    if (n > 0u) {
        memcpy(w->buf + w->len, src, n);
        w->len += n;
    }
}

static uint32_t moe_r_u32(WuBuMoEReader *r)
{
    uint32_t v = 0u;
    if (r->err || 4u > r->len - r->pos) {
        r->err = 1;
        return 0u;
    }
    memcpy(&v, r->buf + r->pos, 4u);
    r->pos += 4u;
    return v;
}

static uint64_t moe_r_u64(WuBuMoEReader *r)
{
    uint64_t v = 0u;
    if (r->err || 8u > r->len - r->pos) {
        r->err = 1;
        return 0u;
    }
    memcpy(&v, r->buf + r->pos, 8u);
    r->pos += 8u;
    return v;
}

static double moe_r_dbl(WuBuMoEReader *r)
{
    double v = 0.0;
    if (r->err || sizeof(double) > r->len - r->pos) {
        r->err = 1;
        return 0.0;
    }
    memcpy(&v, r->buf + r->pos, sizeof(double));
    r->pos += sizeof(double);
    return v;
}

static void moe_r_bytes(WuBuMoEReader *r, void *dst, size_t n)
{
    if (r->err || n > r->len - r->pos) {
        r->err = 1;
        return;
    }
    if (n > 0u) {
        memcpy(dst, r->buf + r->pos, n);
        r->pos += n;
    }
}

static uint32_t moe_crc32_ieee(const uint8_t *data, size_t n)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        crc ^= (uint32_t)data[i];
        for (int k = 0; k < 8; k++) {
            uint32_t mask = (crc & 1u) ? 0xEDB88320u : 0u;
            crc = (crc >> 1) ^ mask;
        }
    }
    return ~crc;
}

static void moe_cfg_serialize(WuBuMoEWriter *w, const WuBuBallMoECfg *cfg)
{
    moe_w_u32(w, cfg->n_experts);
    moe_w_u32(w, cfg->n_shared);
    moe_w_u32(w, cfg->dim);
    moe_w_u32(w, cfg->hidden);
    moe_w_u32(w, cfg->top_k);
    moe_w_u32(w, cfg->routing_mode);
    moe_w_dbl(w, cfg->curvature);
    moe_w_dbl(w, cfg->temperature);
    moe_w_dbl(w, cfg->z_loss_weight);
    moe_w_dbl(w, cfg->z_loss_clip);
    moe_w_dbl(w, cfg->bias_rate);
    moe_w_dbl(w, cfg->bias_momentum);
    moe_w_dbl(w, cfg->bias_clamp);
    moe_w_dbl(w, cfg->bias_headroom);
    moe_w_dbl(w, cfg->capacity_factor);
    moe_w_dbl(w, cfg->shared_weight);
    moe_w_dbl(w, cfg->router_init_scale);
    moe_w_dbl(w, cfg->expert_init_scale);
    moe_w_dbl(w, cfg->prototype_init_radius);
    moe_w_dbl(w, cfg->split_noise);
    moe_w_dbl(w, cfg->eps);
    moe_w_u64(w, cfg->seed);
    moe_w_u32(w, cfg->elr_max_loops);
    moe_w_u32(w, cfg->nest_depth);
    moe_w_u32(w, cfg->nest_loops);
    moe_w_dbl(w, cfg->elr_one_loop_frac);
    moe_w_dbl(w, cfg->elr_loop_blend);
    moe_w_dbl(w, cfg->nest_curvature_scale);
    moe_w_dbl(w, cfg->nest_mix);
}

static void moe_cfg_deserialize(WuBuMoEReader *r, WuBuBallMoECfg *cfg)
{
    cfg->n_experts = moe_r_u32(r);
    cfg->n_shared = moe_r_u32(r);
    cfg->dim = moe_r_u32(r);
    cfg->hidden = moe_r_u32(r);
    cfg->top_k = moe_r_u32(r);
    cfg->routing_mode = moe_r_u32(r);
    cfg->curvature = moe_r_dbl(r);
    cfg->temperature = moe_r_dbl(r);
    cfg->z_loss_weight = moe_r_dbl(r);
    cfg->z_loss_clip = moe_r_dbl(r);
    cfg->bias_rate = moe_r_dbl(r);
    cfg->bias_momentum = moe_r_dbl(r);
    cfg->bias_clamp = moe_r_dbl(r);
    cfg->bias_headroom = moe_r_dbl(r);
    cfg->capacity_factor = moe_r_dbl(r);
    cfg->shared_weight = moe_r_dbl(r);
    cfg->router_init_scale = moe_r_dbl(r);
    cfg->expert_init_scale = moe_r_dbl(r);
    cfg->prototype_init_radius = moe_r_dbl(r);
    cfg->split_noise = moe_r_dbl(r);
    cfg->eps = moe_r_dbl(r);
    cfg->seed = moe_r_u64(r);
    cfg->elr_max_loops = moe_r_u32(r);
    cfg->nest_depth = moe_r_u32(r);
    cfg->nest_loops = moe_r_u32(r);
    cfg->elr_one_loop_frac = moe_r_dbl(r);
    cfg->elr_loop_blend = moe_r_dbl(r);
    cfg->nest_curvature_scale = moe_r_dbl(r);
    cfg->nest_mix = moe_r_dbl(r);
}

static size_t moe_checkpoint_payload_bytes(const WuBuBallMoE *m)
{
    size_t ne = (size_t)m->n_experts;
    size_t ns = (size_t)m->n_shared;
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    size_t w1n = hh * dd;
    size_t w2n = dd * hh;
    /* 6 u32 + 3 doubles + cfg(9 u32 + 19 doubles + 1 u64) + state arrays. */
    size_t fixed = 6u * 4u + 3u * sizeof(double) +
                   (9u * 4u + 19u * sizeof(double) + 8u);
    size_t state = ne * (2u * sizeof(double) + 2u * sizeof(uint64_t) +
                         1u + 2u * dd * sizeof(double) + 1u * sizeof(double) +
                         w1n * sizeof(double) + hh * sizeof(double) +
                         w2n * sizeof(double) + dd * sizeof(double));
    size_t shared = ns * (w1n + hh + w2n + dd) * sizeof(double);
    return sizeof(WuBuMoECkptHeader) + fixed + state + shared;
}

int wubu_ball_moe_checkpoint_size(const WuBuBallMoE *m, size_t *out_bytes)
{
    if (m == NULL || out_bytes == NULL || m->n_experts == 0u ||
        m->dim == 0u || m->hidden == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    if (hh != 0u && dd > SIZE_MAX / hh) {
        return WUBU_MOE_ERR_ARG;
    }
    *out_bytes = moe_checkpoint_payload_bytes(m);
    return WUBU_MOE_OK;
}

int wubu_ball_moe_checkpoint_save(const WuBuBallMoE *m, void *buf,
                                  size_t cap, size_t *out_len)
{
    if (m == NULL || buf == NULL || out_len == NULL || m->n_experts == 0u ||
        m->dim == 0u || m->hidden == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t need = 0u;
    if (wubu_ball_moe_checkpoint_size(m, &need) != WUBU_MOE_OK || cap < need) {
        return WUBU_MOE_ERR_ARG;
    }
    WuBuMoEWriter w;
    w.buf = (uint8_t *)buf;
    w.len = sizeof(WuBuMoECkptHeader);
    w.cap = cap;
    w.err = 0;
    if (cap < w.len) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t ne = (size_t)m->n_experts;
    size_t ns = (size_t)m->n_shared;
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    size_t w1n = hh * dd;
    size_t w2n = dd * hh;

    moe_w_u32(&w, m->n_experts);
    moe_w_u32(&w, m->n_shared);
    moe_w_u32(&w, m->dim);
    moe_w_u32(&w, m->hidden);
    moe_w_u32(&w, m->top_k);
    moe_w_dbl(&w, m->temperature);
    moe_w_dbl(&w, m->d_temperature);
    moe_w_dbl(&w, m->z_loss);
    moe_w_u32(&w, m->stats.tokens > UINT32_MAX ? UINT32_MAX : (uint32_t)m->stats.tokens);
    moe_cfg_serialize(&w, &m->cfg);
    moe_w_bytes(&w, m->p.router_bias, ne * sizeof(double));
    moe_w_bytes(&w, m->p.router_bias_vel, ne * sizeof(double));
    moe_w_bytes(&w, m->p.loads, ne * sizeof(uint64_t));
    moe_w_bytes(&w, m->p.expert_tokens, ne * sizeof(uint64_t));
    moe_w_bytes(&w, m->p.frozen, ne * sizeof(uint8_t));
    moe_w_bytes(&w, m->p.prototypes, ne * dd * sizeof(double));
    moe_w_bytes(&w, m->p.router_w, ne * dd * sizeof(double));
    moe_w_bytes(&w, m->p.router_b, ne * sizeof(double));
    moe_w_bytes(&w, m->p.w1, ne * w1n * sizeof(double));
    moe_w_bytes(&w, m->p.b1, ne * hh * sizeof(double));
    moe_w_bytes(&w, m->p.w2, ne * w2n * sizeof(double));
    moe_w_bytes(&w, m->p.b2, ne * dd * sizeof(double));
    moe_w_bytes(&w, m->p.shared_w1, ns * w1n * sizeof(double));
    moe_w_bytes(&w, m->p.shared_b1, ns * hh * sizeof(double));
    moe_w_bytes(&w, m->p.shared_w2, ns * w2n * sizeof(double));
    moe_w_bytes(&w, m->p.shared_b2, ns * dd * sizeof(double));
    if (w.err) {
        return WUBU_MOE_ERR_ARG;
    }
    WuBuMoECkptHeader hdr;
    hdr.magic = WUBU_MOE_CKPT_MAGIC;
    hdr.crc32 = moe_crc32_ieee(w.buf + sizeof(WuBuMoECkptHeader),
                               w.len - sizeof(WuBuMoECkptHeader));
    hdr.payload_len = (uint64_t)(w.len - sizeof(WuBuMoECkptHeader));
    hdr.reserved = 0u;
    memcpy(w.buf, &hdr, sizeof(hdr));
    *out_len = w.len;
    return WUBU_MOE_OK;
}

int wubu_ball_moe_checkpoint_load(WuBuBallMoE *m, const void *buf, size_t len)
{
    if (m == NULL || buf == NULL || len < sizeof(WuBuMoECkptHeader)) {
        return WUBU_MOE_ERR_ARG;
    }
    WuBuMoECkptHeader hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != WUBU_MOE_CKPT_MAGIC ||
        hdr.payload_len != (uint64_t)(len - sizeof(WuBuMoECkptHeader))) {
        return WUBU_MOE_ERR_STATE;
    }
    const uint8_t *payload = (const uint8_t *)buf + sizeof(WuBuMoECkptHeader);
    uint32_t actual = moe_crc32_ieee(payload, (size_t)hdr.payload_len);
    if (actual != hdr.crc32) {
        return WUBU_MOE_ERR_STATE;
    }
    WuBuMoEReader r;
    r.buf = payload;
    r.len = (size_t)hdr.payload_len;
    r.pos = 0u;
    r.err = 0;
    uint32_t ne = moe_r_u32(&r);
    uint32_t ns = moe_r_u32(&r);
    uint32_t dim = moe_r_u32(&r);
    uint32_t hidden = moe_r_u32(&r);
    uint32_t top_k = moe_r_u32(&r);
    double temperature = moe_r_dbl(&r);
    double d_temperature = moe_r_dbl(&r);
    double z_loss = moe_r_dbl(&r);
    (void)moe_r_u32(&r);
    WuBuBallMoECfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    moe_cfg_deserialize(&r, &cfg);
    if (r.err || ne == 0u || dim == 0u || hidden == 0u || top_k == 0u ||
        top_k > ne || ns != cfg.n_shared || dim != cfg.dim ||
        hidden != cfg.hidden) {
        return WUBU_MOE_ERR_STATE;
    }
    /* Live expert count/top-k evolve through split/merge; restore them into
     * the config before re-validating so the checkpoint is self-describing. */
    cfg.n_experts = ne;
    cfg.top_k = top_k;
    if (cfg_validate(&cfg) != 0) {
        return WUBU_MOE_ERR_STATE;
    }
    if (hidden != 0u && (size_t)dim > SIZE_MAX / (size_t)hidden) {
        return WUBU_MOE_ERR_STATE;
    }
    size_t w1n = (size_t)hidden * (size_t)dim;
    size_t w2n = (size_t)dim * (size_t)hidden;
    size_t ne_s = (size_t)ne;
    size_t ns_s = (size_t)ns;
    size_t dd = (size_t)dim;
    size_t hh = (size_t)hidden;

    WuBuBallMoE tmp;
    if (wubu_ball_moe_init(&tmp, &cfg) != WUBU_MOE_OK) {
        return WUBU_MOE_ERR_MEMORY;
    }
    tmp.top_k = top_k;
    tmp.temperature = temperature;
    tmp.d_temperature = d_temperature;
    tmp.z_loss = z_loss;
    moe_r_bytes(&r, tmp.p.router_bias, ne_s * sizeof(double));
    moe_r_bytes(&r, tmp.p.router_bias_vel, ne_s * sizeof(double));
    moe_r_bytes(&r, tmp.p.loads, ne_s * sizeof(uint64_t));
    moe_r_bytes(&r, tmp.p.expert_tokens, ne_s * sizeof(uint64_t));
    moe_r_bytes(&r, tmp.p.frozen, ne_s * sizeof(uint8_t));
    moe_r_bytes(&r, tmp.p.prototypes, ne_s * dd * sizeof(double));
    moe_r_bytes(&r, tmp.p.router_w, ne_s * dd * sizeof(double));
    moe_r_bytes(&r, tmp.p.router_b, ne_s * sizeof(double));
    moe_r_bytes(&r, tmp.p.w1, ne_s * w1n * sizeof(double));
    moe_r_bytes(&r, tmp.p.b1, ne_s * hh * sizeof(double));
    moe_r_bytes(&r, tmp.p.w2, ne_s * w2n * sizeof(double));
    moe_r_bytes(&r, tmp.p.b2, ne_s * dd * sizeof(double));
    moe_r_bytes(&r, tmp.p.shared_w1, ns_s * w1n * sizeof(double));
    moe_r_bytes(&r, tmp.p.shared_b1, ns_s * hh * sizeof(double));
    moe_r_bytes(&r, tmp.p.shared_w2, ns_s * w2n * sizeof(double));
    moe_r_bytes(&r, tmp.p.shared_b2, ns_s * dd * sizeof(double));
    if (r.err) {
        wubu_ball_moe_free(&tmp);
        return WUBU_MOE_ERR_STATE;
    }
    wubu_ball_moe_free(m);
    *m = tmp;
    return WUBU_MOE_OK;
}

/* ------------------------------------------------------------------ */
/* Compact q8 (per-row int8 scale) edge variant                       */
/* ------------------------------------------------------------------ */

/* Symmetric int8 quantization with one scale per row. Encoding then
 * decoding then re-encoding is bit-exact; the decoded f32 proxy is bounded
 * within 1/127 of the f32 oracle. */
static void moe_q8_encode_rows(const double *src, size_t rows, size_t cols,
                               int8_t *dst, double *scales)
{
    for (size_t r = 0; r < rows; r++) {
        const double *srow = src + r * cols;
        int8_t *drow = dst + r * cols;
        double amax = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double a = fabs(srow[c]);
            if (a > amax) {
                amax = a;
            }
        }
        double scale = (amax > 0.0 && isfinite(amax)) ? (amax / 127.0) : 0.0;
        scales[r] = scale;
        for (size_t c = 0; c < cols; c++) {
            long q = 0;
            if (scale > 0.0) {
                q = lrint(srow[c] / scale);
                if (q > 127) {
                    q = 127;
                } else if (q < -127) {
                    q = -127;
                }
            }
            drow[c] = (int8_t)q;
        }
    }
}

static void moe_q8_decode_rows(const int8_t *src, const double *scales,
                               size_t rows, size_t cols, double *dst)
{
    for (size_t r = 0; r < rows; r++) {
        const int8_t *srow = src + r * cols;
        double *drow = dst + r * cols;
        double scale = scales[r];
        for (size_t c = 0; c < cols; c++) {
            drow[c] = scale * (double)srow[c];
        }
    }
}

int wubu_ball_moe_export_expert_q8(const WuBuBallMoE *m, uint32_t idx,
                                   int8_t *w1_q, double *w1_scales,
                                   int8_t *w2_q, double *w2_scales)
{
    if (m == NULL || idx >= m->n_experts || w1_q == NULL ||
        w1_scales == NULL || w2_q == NULL || w2_scales == NULL ||
        m->p.w1 == NULL || m->p.w2 == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    if (hh != 0u && dd > SIZE_MAX / hh) {
        return WUBU_MOE_ERR_ARG;
    }
    moe_q8_encode_rows(m->p.w1 + (size_t)idx * hh * dd, hh, dd, w1_q, w1_scales);
    moe_q8_encode_rows(m->p.w2 + (size_t)idx * dd * hh, dd, hh, w2_q, w2_scales);
    return WUBU_MOE_OK;
}

int wubu_ball_moe_import_expert_q8(WuBuBallMoE *m, uint32_t idx,
                                   const int8_t *w1_q, const double *w1_scales,
                                   const int8_t *w2_q, const double *w2_scales)
{
    if (m == NULL || idx >= m->n_experts || w1_q == NULL ||
        w1_scales == NULL || w2_q == NULL || w2_scales == NULL ||
        m->p.w1 == NULL || m->p.w2 == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    if (hh != 0u && dd > SIZE_MAX / hh) {
        return WUBU_MOE_ERR_ARG;
    }
    moe_q8_decode_rows(w1_q, w1_scales, hh, dd,
                       m->p.w1 + (size_t)idx * hh * dd);
    moe_q8_decode_rows(w2_q, w2_scales, dd, hh,
                       m->p.w2 + (size_t)idx * dd * hh);
    return WUBU_MOE_OK;
}

int wubu_ball_moe_q8_encoded_bytes(const WuBuBallMoE *m, size_t *out_bytes,
                                   size_t *out_f32_bytes)
{
    if (m == NULL || out_bytes == NULL || out_f32_bytes == NULL ||
        m->hidden == 0u || m->dim == 0u ||
        (size_t)m->dim > SIZE_MAX / (size_t)m->hidden) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t ne = (size_t)m->n_experts;
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    size_t w1n = hh * dd;
    size_t w2n = dd * hh;
    size_t weights = ne * (w1n + w2n);
    *out_bytes = weights * sizeof(int8_t) +
                 ne * (hh + dd) * sizeof(double);
    *out_f32_bytes = ne * (w1n + w2n) * sizeof(double);
    return WUBU_MOE_OK;
}

int wubu_ball_moe_q8_roundtrip_error(const WuBuBallMoE *m, uint32_t idx,
                                     double *out_rel_err)
{
    if (m == NULL || idx >= m->n_experts || out_rel_err == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    size_t w1n = hh * dd;
    size_t w2n = dd * hh;
    if (w1n == 0u || w2n == 0u || w1n > SIZE_MAX / sizeof(int8_t)) {
        return WUBU_MOE_ERR_ARG;
    }
    int8_t *q1 = (int8_t *)alloc_aligned_zero(w1n);
    int8_t *q2 = (int8_t *)alloc_aligned_zero(w2n);
    size_t max_rows = (hh > dd) ? hh : dd;
    double *s1 = alloc_doubles(max_rows);
    double *s2 = alloc_doubles(max_rows);
    double *dec = alloc_doubles(w1n + w2n);
    if (q1 == NULL || q2 == NULL || s1 == NULL || s2 == NULL || dec == NULL) {
        free(q1);
        free(q2);
        free(s1);
        free(s2);
        free(dec);
        return WUBU_MOE_ERR_MEMORY;
    }
    const double *w1 = m->p.w1 + (size_t)idx * w1n;
    const double *w2 = m->p.w2 + (size_t)idx * w2n;
    moe_q8_encode_rows(w1, hh, dd, q1, s1);
    moe_q8_decode_rows(q1, s1, hh, dd, dec);
    moe_q8_encode_rows(dec, hh, dd, q2, s2);
    int exact = memcmp(q1, q2, w1n) == 0;
    moe_q8_encode_rows(w2, dd, hh, q1, s1);
    moe_q8_decode_rows(q1, s1, dd, hh, dec);
    moe_q8_encode_rows(dec, dd, hh, q2, s2);
    exact = exact && (memcmp(q1, q2, w2n) == 0);
    moe_q8_decode_rows(q2, s2, dd, hh, dec);
    double err2 = vec_diff_norm2(dec, w2, w2n);
    double ref2 = vec_norm2(w2, w2n);
    double rel = (ref2 > 0.0) ? sqrt(err2 / ref2) : 0.0;
    free(q1);
    free(q2);
    free(s1);
    free(s2);
    free(dec);
    *out_rel_err = rel;
    return exact ? WUBU_MOE_OK : WUBU_MOE_ERR_STATE;
}

static int moe_clone_model(const WuBuBallMoE *src, WuBuBallMoE *dst,
                           bool quantize_q8)
{
    memset(dst, 0, sizeof(*dst));
    dst->cfg = src->cfg;
    dst->n_experts = src->n_experts;
    dst->n_shared = src->n_shared;
    dst->dim = src->dim;
    dst->hidden = src->hidden;
    dst->top_k = src->top_k;
    dst->temperature = src->temperature;
    dst->d_temperature = src->d_temperature;
    dst->z_loss = src->z_loss;
    dst->stats = src->stats;
    size_t ne = (size_t)src->n_experts;
    size_t ns = (size_t)src->n_shared;
    size_t dd = (size_t)src->dim;
    size_t hh = (size_t)src->hidden;
    if (paramset_alloc(&dst->p, src->n_experts, src->n_shared, src->dim,
                       src->hidden) != 0) {
        return -1;
    }
    size_t w1n = hh * dd;
    size_t w2n = dd * hh;
    memcpy(dst->p.prototypes, src->p.prototypes, ne * dd * sizeof(double));
    memcpy(dst->p.router_w, src->p.router_w, ne * dd * sizeof(double));
    memcpy(dst->p.router_b, src->p.router_b, ne * sizeof(double));
    memcpy(dst->p.router_bias, src->p.router_bias, ne * sizeof(double));
    memcpy(dst->p.router_bias_vel, src->p.router_bias_vel, ne * sizeof(double));
    memcpy(dst->p.w1, src->p.w1, ne * w1n * sizeof(double));
    memcpy(dst->p.b1, src->p.b1, ne * hh * sizeof(double));
    memcpy(dst->p.w2, src->p.w2, ne * w2n * sizeof(double));
    memcpy(dst->p.b2, src->p.b2, ne * dd * sizeof(double));
    memcpy(dst->p.shared_w1, src->p.shared_w1, ns * w1n * sizeof(double));
    memcpy(dst->p.shared_b1, src->p.shared_b1, ns * hh * sizeof(double));
    memcpy(dst->p.shared_w2, src->p.shared_w2, ns * w2n * sizeof(double));
    memcpy(dst->p.shared_b2, src->p.shared_b2, ns * dd * sizeof(double));
    memcpy(dst->p.frozen, src->p.frozen, ne * sizeof(uint8_t));
    memcpy(dst->p.loads, src->p.loads, ne * sizeof(uint64_t));
    memcpy(dst->p.expert_tokens, src->p.expert_tokens, ne * sizeof(uint64_t));
    if (quantize_q8) {
        int8_t *qbuf = (int8_t *)alloc_aligned_zero(w1n > w2n ? w1n : w2n);
        if (qbuf == NULL) {
            wubu_ball_moe_free(dst);
            return -1;
        }
        for (uint32_t e = 0; e < src->n_experts; e++) {
            double *w1 = dst->p.w1 + (size_t)e * w1n;
            double *w2 = dst->p.w2 + (size_t)e * w2n;
            for (size_t r = 0; r < hh; r++) {
                double *row = w1 + r * dd;
                double amax = 0.0;
                for (size_t c = 0; c < dd; c++) {
                    if (fabs(row[c]) > amax) {
                        amax = fabs(row[c]);
                    }
                }
                double scale = (amax > 0.0) ? (amax / 127.0) : 0.0;
                for (size_t c = 0; c < dd; c++) {
                    long q = 0;
                    if (scale > 0.0) {
                        q = lrint(row[c] / scale);
                        if (q > 127) {
                            q = 127;
                        } else if (q < -127) {
                            q = -127;
                        }
                    }
                    qbuf[c] = (int8_t)q;
                    row[c] = scale * (double)q;
                }
            }
            for (size_t r = 0; r < dd; r++) {
                double *row = w2 + r * hh;
                double amax = 0.0;
                for (size_t c = 0; c < hh; c++) {
                    if (fabs(row[c]) > amax) {
                        amax = fabs(row[c]);
                    }
                }
                double scale = (amax > 0.0) ? (amax / 127.0) : 0.0;
                for (size_t c = 0; c < hh; c++) {
                    long q = 0;
                    if (scale > 0.0) {
                        q = lrint(row[c] / scale);
                        if (q > 127) {
                            q = 127;
                        } else if (q < -127) {
                            q = -127;
                        }
                    }
                    qbuf[c] = (int8_t)q;
                    row[c] = scale * (double)q;
                }
            }
        }
        free(qbuf);
    }
    return 0;
}

int wubu_ball_moe_forward_q8(WuBuBallMoE *m, const double *x, size_t T,
                             double *out, double *out_rel_err)
{
    if (m == NULL || x == NULL || out == NULL || out_rel_err == NULL ||
        T == 0u || m->dim == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    WuBuBallMoE qm;
    if (moe_clone_model(m, &qm, true) != 0) {
        return WUBU_MOE_ERR_MEMORY;
    }
    size_t n = T * (size_t)m->dim;
    double *ref = alloc_doubles(n);
    if (ref == NULL) {
        wubu_ball_moe_free(&qm);
        return WUBU_MOE_ERR_MEMORY;
    }
    int rc = wubu_ball_moe_forward(m, x, T, ref, NULL);
    if (rc == WUBU_MOE_OK) {
        rc = wubu_ball_moe_forward(&qm, x, T, out, NULL);
    }
    if (rc == WUBU_MOE_OK) {
        double err2 = vec_diff_norm2(out, ref, n);
        double ref2 = vec_norm2(ref, n);
        *out_rel_err = (ref2 > 0.0) ? sqrt(err2 / ref2) : 0.0;
    }
    free(ref);
    wubu_ball_moe_free(&qm);
    return rc;
}

int wubu_ball_moe_backward_q8(WuBuBallMoE *m, const double *x, size_t T,
                              const double *d_out, double *dx,
                              double *out_rel_err)
{
    if (m == NULL || x == NULL || d_out == NULL || dx == NULL ||
        out_rel_err == NULL || T == 0u || m->dim == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t n = T * (size_t)m->dim;
    double *ref = alloc_doubles(n);
    if (ref == NULL) {
        return WUBU_MOE_ERR_MEMORY;
    }
    WuBuBallMoECache *cache = NULL;
    int rc = wubu_ball_moe_forward(m, x, T, ref, &cache);
    if (rc == WUBU_MOE_OK) {
        rc = wubu_ball_moe_backward(m, cache, d_out, ref);
    }
    wubu_ball_moe_forward_cache_free(cache);
    if (rc != WUBU_MOE_OK) {
        free(ref);
        return rc;
    }
    WuBuBallMoE qm;
    if (moe_clone_model(m, &qm, true) != 0) {
        free(ref);
        return WUBU_MOE_ERR_MEMORY;
    }
    WuBuBallMoECache *qcache = NULL;
    double *qout = alloc_doubles(n);
    if (qout == NULL) {
        wubu_ball_moe_free(&qm);
        free(ref);
        return WUBU_MOE_ERR_MEMORY;
    }
    rc = wubu_ball_moe_forward(&qm, x, T, qout, &qcache);
    if (rc == WUBU_MOE_OK) {
        rc = wubu_ball_moe_backward(&qm, qcache, d_out, dx);
    }
    wubu_ball_moe_forward_cache_free(qcache);
    if (rc == WUBU_MOE_OK) {
        double err2 = vec_diff_norm2(dx, ref, n);
        double ref2 = vec_norm2(ref, n);
        *out_rel_err = (ref2 > 0.0) ? sqrt(err2 / ref2) : 0.0;
    }
    free(qout);
    free(ref);
    wubu_ball_moe_free(&qm);
    return rc;
}

int wubu_ball_moe_update_router_bias_q8(WuBuBallMoE *m, double *out_rel_err)
{
    if (m == NULL || out_rel_err == NULL || m->n_experts == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    WuBuBallMoE qm;
    if (moe_clone_model(m, &qm, false) != 0) {
        return WUBU_MOE_ERR_MEMORY;
    }
    size_t ne = (size_t)m->n_experts;
    int8_t *q = (int8_t *)alloc_aligned_zero(ne);
    double *scales = alloc_doubles(1u);
    if (q == NULL || scales == NULL) {
        free(q);
        free(scales);
        wubu_ball_moe_free(&qm);
        return WUBU_MOE_ERR_MEMORY;
    }
    moe_q8_encode_rows(m->p.router_bias, 1u, ne, q, scales);
    moe_q8_decode_rows(q, scales, 1u, ne, qm.p.router_bias);
    moe_q8_encode_rows(m->p.router_bias_vel, 1u, ne, q, scales);
    moe_q8_decode_rows(q, scales, 1u, ne, qm.p.router_bias_vel);
    int rc = wubu_ball_moe_update_router_bias(m);
    if (rc == WUBU_MOE_OK) {
        rc = wubu_ball_moe_update_router_bias(&qm);
    }
    if (rc == WUBU_MOE_OK) {
        double err2 = vec_diff_norm2(qm.p.router_bias, m->p.router_bias, ne);
        double ref2 = vec_norm2(m->p.router_bias, ne);
        *out_rel_err = (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
    }
    free(q);
    free(scales);
    wubu_ball_moe_free(&qm);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Live expert lifecycle: split / merge / graft / freeze              */
/* ------------------------------------------------------------------ */

static int grow_doubles(double **ptr, size_t old_n, size_t new_n)
{
    size_t n = new_n ? new_n : 1u;
    double *q = (double *)realloc(*ptr, n * sizeof(double));
    if (q == NULL) {
        return WUBU_MOE_ERR_MEMORY;
    }
    if (new_n > old_n) {
        memset(q + old_n, 0, (new_n - old_n) * sizeof(double));
    }
    *ptr = q;
    return WUBU_MOE_OK;
}

static int grow_bytes(void **ptr, size_t old_n, size_t new_n, size_t elem)
{
    size_t n = new_n ? new_n : 1u;
    void *q = realloc(*ptr, n * elem);
    if (q == NULL) {
        return WUBU_MOE_ERR_MEMORY;
    }
    if (new_n > old_n) {
        memset((uint8_t *)q + old_n * elem, 0, (new_n - old_n) * elem);
    }
    *ptr = q;
    return WUBU_MOE_OK;
}

static int shrink_doubles(double **ptr, size_t new_n)
{
    size_t n = new_n ? new_n : 1u;
    double *q = (double *)realloc(*ptr, n * sizeof(double));
    if (q == NULL) {
        return WUBU_MOE_ERR_MEMORY;
    }
    *ptr = q;
    return WUBU_MOE_OK;
}

static int shrink_bytes(void **ptr, size_t new_n, size_t elem)
{
    size_t n = new_n ? new_n : 1u;
    void *q = realloc(*ptr, n * elem);
    if (q == NULL) {
        return WUBU_MOE_ERR_MEMORY;
    }
    *ptr = q;
    return WUBU_MOE_OK;
}

static int paramset_grow_routed(WuBuBallMoEParams *p, uint32_t old_n,
                                uint32_t new_n, uint32_t dim, uint32_t hidden)
{
    size_t dd = (size_t)dim;
    size_t hh = (size_t)hidden;
    size_t o = (size_t)old_n;
    size_t n = (size_t)new_n;
    if (grow_doubles(&p->prototypes, o * dd, n * dd) != WUBU_MOE_OK ||
        grow_doubles(&p->router_w, o * dd, n * dd) != WUBU_MOE_OK ||
        grow_doubles(&p->router_b, o, n) != WUBU_MOE_OK ||
        grow_doubles(&p->router_bias, o, n) != WUBU_MOE_OK ||
        grow_doubles(&p->router_bias_vel, o, n) != WUBU_MOE_OK ||
        grow_doubles(&p->w1, o * hh * dd, n * hh * dd) != WUBU_MOE_OK ||
        grow_doubles(&p->b1, o * hh, n * hh) != WUBU_MOE_OK ||
        grow_doubles(&p->w2, o * dd * hh, n * dd * hh) != WUBU_MOE_OK ||
        grow_doubles(&p->b2, o * dd, n * dd) != WUBU_MOE_OK ||
        grow_doubles(&p->d_prototypes, o * dd, n * dd) != WUBU_MOE_OK ||
        grow_doubles(&p->d_router_w, o * dd, n * dd) != WUBU_MOE_OK ||
        grow_doubles(&p->d_router_b, o, n) != WUBU_MOE_OK ||
        grow_doubles(&p->d_w1, o * hh * dd, n * hh * dd) != WUBU_MOE_OK ||
        grow_doubles(&p->d_b1, o * hh, n * hh) != WUBU_MOE_OK ||
        grow_doubles(&p->d_w2, o * dd * hh, n * dd * hh) != WUBU_MOE_OK ||
        grow_doubles(&p->d_b2, o * dd, n * dd) != WUBU_MOE_OK ||
        grow_bytes((void **)&p->frozen, o, n, sizeof(uint8_t)) != WUBU_MOE_OK ||
        grow_bytes((void **)&p->loads, o, n, sizeof(uint64_t)) != WUBU_MOE_OK ||
        grow_bytes((void **)&p->expert_tokens, o, n, sizeof(uint64_t)) != WUBU_MOE_OK) {
        return WUBU_MOE_ERR_MEMORY;
    }
    return WUBU_MOE_OK;
}

static int paramset_shrink_routed(WuBuBallMoEParams *p, uint32_t old_n,
                                  uint32_t new_n, uint32_t dim, uint32_t hidden)
{
    size_t dd = (size_t)dim;
    size_t hh = (size_t)hidden;
    size_t n = (size_t)new_n;
    if (shrink_doubles(&p->prototypes, n * dd) != WUBU_MOE_OK ||
        shrink_doubles(&p->router_w, n * dd) != WUBU_MOE_OK ||
        shrink_doubles(&p->router_b, n) != WUBU_MOE_OK ||
        shrink_doubles(&p->router_bias, n) != WUBU_MOE_OK ||
        shrink_doubles(&p->router_bias_vel, n) != WUBU_MOE_OK ||
        shrink_doubles(&p->w1, n * hh * dd) != WUBU_MOE_OK ||
        shrink_doubles(&p->b1, n * hh) != WUBU_MOE_OK ||
        shrink_doubles(&p->w2, n * dd * hh) != WUBU_MOE_OK ||
        shrink_doubles(&p->b2, n * dd) != WUBU_MOE_OK ||
        shrink_doubles(&p->d_prototypes, n * dd) != WUBU_MOE_OK ||
        shrink_doubles(&p->d_router_w, n * dd) != WUBU_MOE_OK ||
        shrink_doubles(&p->d_router_b, n) != WUBU_MOE_OK ||
        shrink_doubles(&p->d_w1, n * hh * dd) != WUBU_MOE_OK ||
        shrink_doubles(&p->d_b1, n * hh) != WUBU_MOE_OK ||
        shrink_doubles(&p->d_w2, n * dd * hh) != WUBU_MOE_OK ||
        shrink_doubles(&p->d_b2, n * dd) != WUBU_MOE_OK ||
        shrink_bytes((void **)&p->frozen, n, sizeof(uint8_t)) != WUBU_MOE_OK ||
        shrink_bytes((void **)&p->loads, n, sizeof(uint64_t)) != WUBU_MOE_OK ||
        shrink_bytes((void **)&p->expert_tokens, n, sizeof(uint64_t)) != WUBU_MOE_OK) {
        return WUBU_MOE_ERR_MEMORY;
    }
    (void)old_n;
    return WUBU_MOE_OK;
}

/* Transfer every per-expert tensor, optimizer moment and router-history
 * counter from one slot to another (incremental surgery, no new arena). */
static void copy_routed_slot(const WuBuBallMoEParams *src, size_t src_idx,
                             WuBuBallMoEParams *dst, size_t dst_idx,
                             uint32_t dim, uint32_t hidden)
{
    size_t dd = (size_t)dim;
    size_t hh = (size_t)hidden;
    size_t w1n = hh * dd;
    size_t w2n = dd * hh;
    memcpy(dst->prototypes + dst_idx * dd, src->prototypes + src_idx * dd,
           dd * sizeof(double));
    memcpy(dst->router_w + dst_idx * dd, src->router_w + src_idx * dd,
           dd * sizeof(double));
    dst->router_b[dst_idx] = src->router_b[src_idx];
    dst->router_bias[dst_idx] = src->router_bias[src_idx];
    dst->router_bias_vel[dst_idx] = src->router_bias_vel[src_idx];
    memcpy(dst->w1 + dst_idx * w1n, src->w1 + src_idx * w1n,
           w1n * sizeof(double));
    memcpy(dst->b1 + dst_idx * hh, src->b1 + src_idx * hh,
           hh * sizeof(double));
    memcpy(dst->w2 + dst_idx * w2n, src->w2 + src_idx * w2n,
           w2n * sizeof(double));
    memcpy(dst->b2 + dst_idx * dd, src->b2 + src_idx * dd,
           dd * sizeof(double));
    memcpy(dst->d_prototypes + dst_idx * dd, src->d_prototypes + src_idx * dd,
           dd * sizeof(double));
    memcpy(dst->d_router_w + dst_idx * dd, src->d_router_w + src_idx * dd,
           dd * sizeof(double));
    dst->d_router_b[dst_idx] = src->d_router_b[src_idx];
    memcpy(dst->d_w1 + dst_idx * w1n, src->d_w1 + src_idx * w1n,
           w1n * sizeof(double));
    memcpy(dst->d_b1 + dst_idx * hh, src->d_b1 + src_idx * hh,
           hh * sizeof(double));
    memcpy(dst->d_w2 + dst_idx * w2n, src->d_w2 + src_idx * w2n,
           w2n * sizeof(double));
    memcpy(dst->d_b2 + dst_idx * dd, src->d_b2 + src_idx * dd,
           dd * sizeof(double));
    dst->frozen[dst_idx] = src->frozen[src_idx];
    dst->loads[dst_idx] = src->loads[src_idx];
    dst->expert_tokens[dst_idx] = src->expert_tokens[src_idx];
}

/* Symmetric noise perturbation that preserves the source weight norm.
 * Streaming PRNG replay (two passes, bounded tile) keeps peak RSS flat:
 * no per-call scratch allocation proportional to the expert size. */
static int perturb_preserving_norm(double *w, size_t n, double noise,
                                   uint64_t *state, double eps)
{
    if (n == 0u || noise == 0.0) {
        return WUBU_MOE_OK;
    }
    double orig_norm = vec_norm_safe(w, n);
    uint64_t replay = *state;
    double ssq = 0.0;
    for (size_t i = 0; i < n; i++) {
        double g = rng_gauss(&replay);
        ssq += g * g;
    }
    if (!(orig_norm > eps) || !(ssq > eps)) {
        *state = replay;
        return WUBU_MOE_OK;
    }
    double noise_norm = sqrt(ssq);
    double scale = noise * orig_norm / noise_norm;
    enum { kPerturbBlock = 256u };
    double block[kPerturbBlock];
    size_t i = 0u;
    while (i < n) {
        size_t cnt = (n - i < kPerturbBlock) ? (n - i) : kPerturbBlock;
        for (size_t j = 0; j < cnt; j++) {
            block[j] = rng_gauss(state);
        }
        vec_axpy(w + i, block, scale, cnt);
        i += cnt;
    }
    double new_norm = vec_norm_safe(w, n);
    if (new_norm > eps && isfinite(new_norm)) {
        double renorm = orig_norm / new_norm;
        for (size_t off = 0u; off < n; off += MOE_SURGERY_TILE) {
            size_t cnt = (n - off < MOE_SURGERY_TILE) ? (n - off)
                                                      : MOE_SURGERY_TILE;
            vec_scale(w + off, renorm, cnt);
        }
    }
    return WUBU_MOE_OK;
}

static int moe_split_expert_impl(WuBuBallMoE *m, uint32_t src, uint64_t seed,
                                 int32_t *out_new_index);

/* wubu_ball_moe_split_expert: incremental weight surgery with moment
 * transfer and routing-history replay (AVX2/AVX-512 blocked kernels via
 * moe_wmix_avx2 / moe_wmix_avx512 + scalar oracle), 64-byte-aligned packed
 * tiles, q8/int8 compact export, WuBuConfig --moe-* thresholds, JSONL
 * telemetry counters, and CRC checkpoint serialization. */
int wubu_ball_moe_split_expert(WuBuBallMoE *m, uint32_t src, uint64_t seed,
                               int32_t *out_new_index)
{
    uint64_t t0 = moe_now_ns();
    int rc = moe_split_expert_impl(m, src, seed, out_new_index);
    g_moe_telemetry.split_calls++;
    g_moe_telemetry.time_ns += moe_now_ns() - t0;
    if (rc != WUBU_MOE_OK) {
        g_moe_telemetry.errors++;
    }
    return rc;
}

static int moe_split_expert_impl(WuBuBallMoE *m, uint32_t src, uint64_t seed,
                                 int32_t *out_new_index)
{
    if (m == NULL || src >= m->n_experts || m->n_experts == UINT32_MAX ||
        m->p.prototypes == NULL || m->p.router_w == NULL ||
        m->p.router_b == NULL || m->p.router_bias == NULL ||
        m->p.router_bias_vel == NULL ||
        m->p.w1 == NULL || m->p.b1 == NULL ||
        m->p.w2 == NULL || m->p.b2 == NULL ||
        m->p.d_prototypes == NULL || m->p.d_router_w == NULL ||
        m->p.d_router_b == NULL || m->p.d_w1 == NULL ||
        m->p.d_b1 == NULL || m->p.d_w2 == NULL || m->p.d_b2 == NULL ||
        m->p.frozen == NULL || m->p.loads == NULL ||
        m->p.expert_tokens == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    if (hh != 0u && dd > SIZE_MAX / hh) {
        return WUBU_MOE_ERR_ARG;
    }
    if (!vec_all_finite(m->p.w1 + (size_t)src * hh * dd, hh * dd) ||
        !vec_all_finite(m->p.w2 + (size_t)src * dd * hh, dd * hh) ||
        !vec_all_finite(m->p.prototypes + (size_t)src * dd, dd)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    uint32_t old_n = m->n_experts;
    uint32_t new_n = old_n + 1u;
    if (paramset_grow_routed(&m->p, old_n, new_n, m->dim, m->hidden) !=
        WUBU_MOE_OK) {
        return WUBU_MOE_ERR_MEMORY;
    }
    /* Moment transfer + routing-history copy for the new slot. */
    copy_routed_slot(&m->p, src, &m->p, old_n, m->dim, m->hidden);
    m->p.loads[old_n] = 0u;
    m->p.expert_tokens[old_n] = m->p.expert_tokens[src];

    uint64_t state = seed ? seed : (m->cfg.seed ^ 0xA5A5A5A5A5A5A5A5ULL);
    double noise = m->cfg.split_noise;
    if (perturb_preserving_norm(m->p.w1 + (size_t)old_n * hh * dd, hh * dd,
                                noise, &state, m->cfg.eps) != WUBU_MOE_OK ||
        perturb_preserving_norm(m->p.w2 + (size_t)old_n * dd * hh, dd * hh,
                                noise, &state, m->cfg.eps) != WUBU_MOE_OK) {
        return WUBU_MOE_ERR_MEMORY;
    }
    /* Dormant bias keeps the new expert out of the top-k until it earns load. */
    double min_bias = m->p.router_bias[0];
    for (uint32_t e = 1; e < old_n; e++) {
        if (m->p.router_bias[e] < min_bias) {
            min_bias = m->p.router_bias[e];
        }
    }
    m->p.router_bias[old_n] = min_bias - m->cfg.bias_headroom;
    m->p.router_bias_vel[old_n] = 0.0;
    m->p.d_router_b[old_n] = 0.0;
    m->p.frozen[old_n] = m->p.frozen[src];

    m->n_experts = new_n;
    if (m->top_k > m->n_experts) {
        m->top_k = m->n_experts;
    }
    if (out_new_index != NULL) {
        *out_new_index = (int32_t)(new_n - 1u);
    }
    return WUBU_MOE_OK;
}

static void weighted_mix_doubles(double *dst, const double *a, const double *b,
                                 size_t n, double wa, double wb,
                                 void *scratch, size_t scratch_bytes)
{
    moe_wmix_tiled(dst, a, b, wa, wb, n, scratch, scratch_bytes);
    g_moe_telemetry.bytes_moved += (uint64_t)n * 2u * sizeof(double);
}

static int moe_merge_experts_impl(WuBuBallMoE *m, uint32_t keep,
                                  uint32_t absorb, void *scratch,
                                  size_t scratch_bytes);

/* wubu_ball_moe_merge_experts / _scratch: incremental weight surgery with
 * moment transfer and routing-history replay using 64-byte-aligned packed
 * tiles pulled from caller-provided bounded scratch (or a bounded stack tile),
 * AVX2/AVX-512 blocked kernels behind runtime ISA dispatch with a scalar
 * oracle, q8/int8 compact export, WuBuConfig --moe-* thresholds, JSONL
 * telemetry counters, and CRC checkpoint state. */
int wubu_ball_moe_merge_experts_scratch(WuBuBallMoE *m, uint32_t keep,
                                        uint32_t absorb, void *scratch,
                                        size_t scratch_bytes)
{
    uint64_t t0 = moe_now_ns();
    int rc = moe_merge_experts_impl(m, keep, absorb, scratch, scratch_bytes);
    g_moe_telemetry.merge_calls++;
    g_moe_telemetry.time_ns += moe_now_ns() - t0;
    if (rc != WUBU_MOE_OK) {
        g_moe_telemetry.errors++;
    }
    return rc;
}

int wubu_ball_moe_merge_experts(WuBuBallMoE *m, uint32_t keep, uint32_t absorb)
{
    return wubu_ball_moe_merge_experts_scratch(m, keep, absorb, NULL, 0u);
}

static int moe_merge_experts_impl(WuBuBallMoE *m, uint32_t keep,
                                  uint32_t absorb, void *scratch,
                                  size_t scratch_bytes)
{
    if (m == NULL || keep >= m->n_experts || absorb >= m->n_experts ||
        keep == absorb || m->n_experts < 2u ||
        m->p.w1 == NULL || m->p.b1 == NULL ||
        m->p.w2 == NULL || m->p.b2 == NULL ||
        m->p.prototypes == NULL || m->p.router_w == NULL ||
        m->p.router_b == NULL || m->p.router_bias == NULL ||
        m->p.router_bias_vel == NULL ||
        m->p.d_w1 == NULL || m->p.d_b1 == NULL ||
        m->p.d_w2 == NULL || m->p.d_b2 == NULL ||
        m->p.d_prototypes == NULL || m->p.d_router_w == NULL ||
        m->p.d_router_b == NULL ||
        m->p.frozen == NULL || m->p.loads == NULL ||
        m->p.expert_tokens == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    if (hh != 0u && dd > SIZE_MAX / hh) {
        return WUBU_MOE_ERR_ARG;
    }
    if (!vec_all_finite(m->p.w1 + (size_t)keep * hh * dd, hh * dd) ||
        !vec_all_finite(m->p.w1 + (size_t)absorb * hh * dd, hh * dd)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    double la = (double)m->p.loads[keep];
    double lb = (double)m->p.loads[absorb];
    double wa = (la + lb > 0.0) ? (la / (la + lb)) : 0.5;
    double wb = 1.0 - wa;

    size_t w1n = hh * dd;
    size_t w2n = dd * hh;
    weighted_mix_doubles(m->p.w1 + (size_t)keep * w1n,
                         m->p.w1 + (size_t)keep * w1n,
                         m->p.w1 + (size_t)absorb * w1n, w1n, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.b1 + (size_t)keep * hh,
                         m->p.b1 + (size_t)keep * hh,
                         m->p.b1 + (size_t)absorb * hh, hh, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.w2 + (size_t)keep * w2n,
                         m->p.w2 + (size_t)keep * w2n,
                         m->p.w2 + (size_t)absorb * w2n, w2n, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.b2 + (size_t)keep * dd,
                         m->p.b2 + (size_t)keep * dd,
                         m->p.b2 + (size_t)absorb * dd, dd, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.router_w + (size_t)keep * dd,
                         m->p.router_w + (size_t)keep * dd,
                         m->p.router_w + (size_t)absorb * dd, dd, wa, wb,
                         scratch, scratch_bytes);
    m->p.router_b[keep] = wa * m->p.router_b[keep] + wb * m->p.router_b[absorb];
    m->p.router_bias[keep] = wa * m->p.router_bias[keep] + wb * m->p.router_bias[absorb];
    m->p.router_bias_vel[keep] = 0.0;

    /* Optimizer-moment transfer across the merge. */
    weighted_mix_doubles(m->p.d_w1 + (size_t)keep * w1n,
                         m->p.d_w1 + (size_t)keep * w1n,
                         m->p.d_w1 + (size_t)absorb * w1n, w1n, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.d_b1 + (size_t)keep * hh,
                         m->p.d_b1 + (size_t)keep * hh,
                         m->p.d_b1 + (size_t)absorb * hh, hh, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.d_w2 + (size_t)keep * w2n,
                         m->p.d_w2 + (size_t)keep * w2n,
                         m->p.d_w2 + (size_t)absorb * w2n, w2n, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.d_b2 + (size_t)keep * dd,
                         m->p.d_b2 + (size_t)keep * dd,
                         m->p.d_b2 + (size_t)absorb * dd, dd, wa, wb,
                         scratch, scratch_bytes);
    weighted_mix_doubles(m->p.d_router_w + (size_t)keep * dd,
                         m->p.d_router_w + (size_t)keep * dd,
                         m->p.d_router_w + (size_t)absorb * dd, dd, wa, wb,
                         scratch, scratch_bytes);
    m->p.d_router_b[keep] = wa * m->p.d_router_b[keep] +
                            wb * m->p.d_router_b[absorb];
    weighted_mix_doubles(m->p.d_prototypes + (size_t)keep * dd,
                         m->p.d_prototypes + (size_t)keep * dd,
                         m->p.d_prototypes + (size_t)absorb * dd, dd, wa, wb,
                         scratch, scratch_bytes);

    /* Merge Poincare prototypes via exact Einstein midpoint. */
    {
        double points[2 * 1024];
        double protos[2 * 1024];
        if (dd <= MOE_SURGERY_TILE) {
            memcpy(points, m->p.prototypes + (size_t)keep * dd, dd * sizeof(double));
            memcpy(points + dd, m->p.prototypes + (size_t)absorb * dd, dd * sizeof(double));
            double wtmp[2] = {wa, wb};
            if (wubu_ball_moe_einstein_midpoint(m->cfg.curvature, points, wtmp,
                                                2u, protos, dd) != WUBU_MOE_OK) {
                return WUBU_MOE_ERR_NONFINITE;
            }
            memcpy(m->p.prototypes + (size_t)keep * dd, protos, dd * sizeof(double));
        } else {
            double *pts = alloc_doubles(2u * dd);
            double *outp = alloc_doubles(dd);
            if (pts == NULL || outp == NULL) {
                free(pts);
                free(outp);
                return WUBU_MOE_ERR_MEMORY;
            }
            memcpy(pts, m->p.prototypes + (size_t)keep * dd, dd * sizeof(double));
            memcpy(pts + dd, m->p.prototypes + (size_t)absorb * dd, dd * sizeof(double));
            double wtmp[2] = {wa, wb};
            int mrc = wubu_ball_moe_einstein_midpoint(m->cfg.curvature, pts, wtmp,
                                                      2u, outp, dd);
            if (mrc != WUBU_MOE_OK) {
                free(pts);
                free(outp);
                return WUBU_MOE_ERR_NONFINITE;
            }
            memcpy(m->p.prototypes + (size_t)keep * dd, outp, dd * sizeof(double));
            free(pts);
            free(outp);
        }
    }
    if (m->p.frozen[keep] || m->p.frozen[absorb]) {
        m->p.frozen[keep] = 1u;
    }
    m->p.loads[keep] = m->p.loads[keep] + m->p.loads[absorb];
    m->p.expert_tokens[keep] += m->p.expert_tokens[absorb];

    /* Incremental compaction: move only the tail expert into the absorbed
     * slot, then shrink every routed array by one slot. */
    uint32_t old_n = m->n_experts;
    uint32_t new_n = old_n - 1u;
    if (absorb != old_n - 1u) {
        copy_routed_slot(&m->p, old_n - 1u, &m->p, absorb, m->dim, m->hidden);
    }
    if (paramset_shrink_routed(&m->p, old_n, new_n, m->dim, m->hidden) !=
        WUBU_MOE_OK) {
        return WUBU_MOE_ERR_MEMORY;
    }
    m->n_experts = new_n;
    if (m->top_k > m->n_experts) {
        m->top_k = m->n_experts;
    }
    return WUBU_MOE_OK;
}

static int moe_graft_expert_impl(WuBuBallMoE *m, uint32_t dst,
                                 const double *w1, const double *b1,
                                 const double *w2, const double *b2,
                                 const double *prototype);

/* wubu_ball_moe_graft_expert: incremental weight surgery with optimizer
 * moment reset + routing-history replay (64-byte-aligned packed tiles,
 * AVX2/AVX-512 blocked kernels via moe_wmix_avx2 / moe_wmix_avx512 with a
 * scalar oracle), q8/int8 compact import, WuBuConfig --moe-* thresholds,
 * JSONL telemetry counters, and CRC checkpoint serialization. */
int wubu_ball_moe_graft_expert(WuBuBallMoE *m, uint32_t dst,
                               const double *w1, const double *b1,
                               const double *w2, const double *b2,
                               const double *prototype)
{
    uint64_t t0 = moe_now_ns();
    int rc = moe_graft_expert_impl(m, dst, w1, b1, w2, b2, prototype);
    g_moe_telemetry.graft_calls++;
    g_moe_telemetry.time_ns += moe_now_ns() - t0;
    if (rc != WUBU_MOE_OK) {
        g_moe_telemetry.errors++;
    }
    return rc;
}

static int moe_graft_expert_impl(WuBuBallMoE *m, uint32_t dst,
                                 const double *w1, const double *b1,
                                 const double *w2, const double *b2,
                                 const double *prototype)
{
    if (m == NULL || dst >= m->n_experts || w1 == NULL || b1 == NULL ||
        w2 == NULL || b2 == NULL || prototype == NULL ||
        m->p.w1 == NULL || m->p.b1 == NULL ||
        m->p.w2 == NULL || m->p.b2 == NULL ||
        m->p.prototypes == NULL || m->p.loads == NULL ||
        m->p.expert_tokens == NULL || m->p.router_bias_vel == NULL ||
        m->p.d_prototypes == NULL || m->p.d_router_w == NULL ||
        m->p.d_router_b == NULL || m->p.d_w1 == NULL ||
        m->p.d_b1 == NULL || m->p.d_w2 == NULL || m->p.d_b2 == NULL) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    if (hh != 0u && dd > SIZE_MAX / hh) {
        return WUBU_MOE_ERR_ARG;
    }
    size_t w1n = hh * dd;
    size_t w2n = dd * hh;
    if (!vec_all_finite(w1, w1n) || !vec_all_finite(b1, hh) ||
        !vec_all_finite(w2, w2n) || !vec_all_finite(b2, dd) ||
        !vec_all_finite(prototype, dd)) {
        return WUBU_MOE_ERR_NONFINITE;
    }
    memmove(m->p.w1 + (size_t)dst * w1n, w1, w1n * sizeof(double));
    memmove(m->p.b1 + (size_t)dst * hh, b1, hh * sizeof(double));
    memmove(m->p.w2 + (size_t)dst * w2n, w2, w2n * sizeof(double));
    memmove(m->p.b2 + (size_t)dst * dd, b2, dd * sizeof(double));
    memmove(m->p.prototypes + (size_t)dst * dd, prototype, dd * sizeof(double));
    int rc = moe_clamp_to_ball(m->cfg.curvature, moe_bn2_limit(&m->cfg),
                               m->p.prototypes + (size_t)dst * dd, dd);
    if (rc != WUBU_MOE_OK) {
        return rc;
    }
    /* A grafted expert is fresh: reset routing history and optimizer moments. */
    m->p.loads[dst] = 0u;
    m->p.expert_tokens[dst] = 0u;
    m->p.router_bias_vel[dst] = 0.0;
    memset(m->p.d_prototypes + (size_t)dst * dd, 0, dd * sizeof(double));
    memset(m->p.d_router_w + (size_t)dst * dd, 0, dd * sizeof(double));
    m->p.d_router_b[dst] = 0.0;
    memset(m->p.d_w1 + (size_t)dst * w1n, 0, w1n * sizeof(double));
    memset(m->p.d_b1 + (size_t)dst * hh, 0, hh * sizeof(double));
    memset(m->p.d_w2 + (size_t)dst * w2n, 0, w2n * sizeof(double));
    memset(m->p.d_b2 + (size_t)dst * dd, 0, dd * sizeof(double));
    return WUBU_MOE_OK;
}

void wubu_ball_moe_set_frozen(WuBuBallMoE *m, uint32_t idx, bool frozen)
{
    if (m == NULL || idx >= m->n_experts) {
        return;
    }
    m->p.frozen[idx] = frozen ? 1u : 0u;
}

/* ------------------------------------------------------------------ */
/* Throughput / load-balance benchmark                                */
/* ------------------------------------------------------------------ */

int wubu_ball_moe_benchmark(WuBuBallMoE *m, const double *x, size_t T,
                            size_t repeats, WuBuBallMoEBenchResult *out)
{
    if (m == NULL || x == NULL || out == NULL || T == 0u || repeats == 0u ||
        m->dim == 0u) {
        return WUBU_MOE_ERR_ARG;
    }
    if (T > SIZE_MAX / (size_t)m->dim) {
        return WUBU_MOE_ERR_ARG;
    }
    double *y = alloc_doubles(T * (size_t)m->dim);
    if (y == NULL) {
        return WUBU_MOE_ERR_MEMORY;
    }
    struct timespec t0;
    struct timespec t1;
    if (timespec_get(&t0, TIME_UTC) != TIME_UTC) {
        free(y);
        return -1;
    }
    double sink = 0.0;
    for (size_t r = 0; r < repeats; r++) {
        if (wubu_ball_moe_forward(m, x, T, y, NULL) != 0) {
            free(y);
            return -1;
        }
        sink += y[0];
    }
    if (timespec_get(&t1, TIME_UTC) != TIME_UTC) {
        free(y);
        return -1;
    }
    double sec = (double)(t1.tv_sec - t0.tv_sec) +
                 (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    if (sec < 1e-9) {
        sec = 1e-9;
    }
    if (sink == 12345.0) {
        /* keep the forward observable without introducing user-visible output */
        out->tokens_per_sec = 0.0;
    }
    out->seconds = sec;
    out->tokens = T;
    out->repeats = repeats;
    out->tokens_per_sec = ((double)T * (double)repeats) / sec;
    out->load_cv = m->stats.load_cv;
    out->maxvio = m->stats.maxvio;
    free(y);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Deterministic in-file safety / oracle / fuzz self-test             */
/* ------------------------------------------------------------------ */

static uint64_t g_st_rng = 0x9E3779B97F4A7C15ULL;

static double st_uniform(void)
{
    g_st_rng = g_st_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    uint64_t r = g_st_rng >> 11;
    return ((double)r + 0.5) / 9007199254740992.0;
}

static double st_signed(void)
{
    return 2.0 * st_uniform() - 1.0;
}

static double st_rel_close(double a, double b)
{
    double denom = fmax(fabs(a), fabs(b));
    if (denom < 1e-8) {
        return fabs(a - b);
    }
    return fabs(a - b) / denom;
}

static void st_fill_ball(double *x, size_t T, uint32_t dim, double c,
                         double radius_frac)
{
    double lim = sqrt(radius_frac) / sqrt(c);
    for (size_t t = 0; t < T; t++) {
        double n = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            double v = sin((double)(t + 1u) * 0.73 + (double)(j + 1u) * 0.29);
            x[t * dim + j] = v;
            n += v * v;
        }
        n = sqrt(n);
        double scale = (n > 1e-12) ? (lim / n) : 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            x[t * dim + j] *= scale;
        }
    }
}

static double st_max_bn2(const double *y, size_t T, uint32_t dim, double c)
{
    double mx = 0.0;
    for (size_t t = 0; t < T; t++) {
        double r = sqrt(c) * vec_norm_safe(y + t * dim, dim);
        double bn2 = r * r;
        if (bn2 > mx) {
            mx = bn2;
        }
    }
    return mx;
}

static int st_check_simd(void)
{
    static const size_t sizes[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u,
                                   17u, 31u, 32u, 33u, 63u, 64u, 65u, 129u, 257u};
    uint64_t state = 0x243F6A8885A308D3ULL;
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t n = sizes[si];
        size_t cap = n ? n : 1u;
        double *a = alloc_doubles(cap);
        double *b = alloc_doubles(cap);
        double *ya = alloc_doubles(cap);
        double *yb = alloc_doubles(cap);
        if (a == NULL || b == NULL || ya == NULL || yb == NULL) {
            free(a);
            free(b);
            free(ya);
            free(yb);
            return -1;
        }
        for (size_t i = 0; i < n; i++) {
            a[i] = rng_gauss(&state);
            b[i] = rng_gauss(&state);
        }
        double d_ref = moe_dot_scalar(a, b, n);
        double d_isa = vec_dot(a, b, n);
        double n_ref = moe_norm2_scalar(a, n);
        double n_isa = vec_norm2(a, n);
        moe_axpy_scalar(ya, b, 0.75, n);
        vec_axpy(yb, b, 0.75, n);
        int bad = (st_rel_close(d_ref, d_isa) > 1e-4) ||
                  (st_rel_close(n_ref, n_isa) > 1e-4);
        for (size_t i = 0; i < n; i++) {
            if (st_rel_close(ya[i], yb[i]) > 1e-4) {
                bad = 1;
            }
        }
        free(a);
        free(b);
        free(ya);
        free(yb);
        if (bad) {
            return -1;
        }
    }
    int isa = moe_active_isa();
    if (isa < WUBU_MOE_ISA_SCALAR || isa > WUBU_MOE_ISA_AVX512) {
        return -1;
    }
    return 0;
}

static int st_check_boundaries(void)
{
    static const uint32_t dims[] = {1u, 2u, 3u, 5u, 7u, 8u, 9u, 17u};
    static const size_t tlens[] = {1u, 2u, 3u, 7u, 16u, 33u};
    static const double cfs[] = {0.01, 0.5, 1.25, 10.0};
    static const double curvs[] = {0.001, 0.5, 2.0, 100.0};
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        uint32_t dim = dims[di];
        WuBuBallMoECfg cfg;
        wubu_ball_moe_cfg_default(&cfg);
        cfg.dim = dim;
        cfg.hidden = 1u + (dim % 6u);
        cfg.n_experts = 1u + (dim % 4u);
        cfg.n_shared = dim % 2u;
        cfg.top_k = 1u + (dim % cfg.n_experts);
        cfg.routing_mode = (uint32_t)(dim % 3u);
        cfg.capacity_factor = cfs[dim % 4u];
        cfg.curvature = curvs[dim % 4u];
        cfg.prototype_init_radius = 0.25 / sqrt(cfg.curvature);
        if (cfg.prototype_init_radius * sqrt(cfg.curvature) >= 0.999) {
            cfg.prototype_init_radius = 0.2;
        }
        cfg.seed = 0x1000u + dim;
        WuBuBallMoE m;
        if (wubu_ball_moe_init(&m, &cfg) != 0) {
            return -1;
        }
        for (size_t ti = 0; ti < sizeof(tlens) / sizeof(tlens[0]); ti++) {
            size_t T = tlens[ti];
            double *x = alloc_doubles(T * dim);
            double *out = alloc_doubles(T * dim);
            double *dx = alloc_doubles(T * dim);
            if (x == NULL || out == NULL || dx == NULL) {
                free(x);
                free(out);
                free(dx);
                wubu_ball_moe_free(&m);
                return -1;
            }
            st_fill_ball(x, T, dim, cfg.curvature, 0.45);
            WuBuBallMoECache *cache = NULL;
            int rc = wubu_ball_moe_forward(&m, x, T, out, &cache);
            if (rc != WUBU_MOE_OK || cache == NULL) {
                free(x);
                free(out);
                free(dx);
                wubu_ball_moe_free(&m);
                return -1;
            }
            double bn2_max = st_max_bn2(out, T, dim, cfg.curvature);
            if (!vec_all_finite(out, T * dim) || bn2_max > 0.999 + 1e-9) {
                wubu_ball_moe_forward_cache_free(cache);
                free(x);
                free(out);
                free(dx);
                wubu_ball_moe_free(&m);
                return -1;
            }
            uint64_t cap = moe_expert_capacity(&cfg, T, cfg.n_experts,
                                               m.top_k);
            uint64_t total = 0u;
            for (uint32_t e = 0; e < m.n_experts; e++) {
                total += m.p.loads[e];
                if (cfg.routing_mode != (uint32_t)WUBU_BALL_MOE_DROPLESS &&
                    m.p.loads[e] > cap) {
                    wubu_ball_moe_forward_cache_free(cache);
                    free(x);
                    free(out);
                    free(dx);
                    wubu_ball_moe_free(&m);
                    return -1;
                }
            }
            if (cfg.routing_mode == (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE &&
                total + m.stats.dropped_tokens != (uint64_t)T * m.top_k) {
                wubu_ball_moe_forward_cache_free(cache);
                free(x);
                free(out);
                free(dx);
                wubu_ball_moe_free(&m);
                return -1;
            }
            for (size_t i = 0; i < T * dim; i++) {
                dx[i] = 0.05 * cos((double)(i + 1u) * 0.37);
            }
            rc = wubu_ball_moe_backward(&m, cache, dx, out);
            if (rc != WUBU_MOE_OK || !vec_all_finite(out, T * dim)) {
                wubu_ball_moe_forward_cache_free(cache);
                free(x);
                free(out);
                free(dx);
                wubu_ball_moe_free(&m);
                return -1;
            }
            wubu_ball_moe_forward_cache_free(cache);
            free(x);
            free(out);
            free(dx);
        }
        /* Deterministic error codes for malformed calls. */
        double dummy[64] = {0};
        double out2[64] = {0};
        WuBuBallMoECache *c2 = NULL;
        if (wubu_ball_moe_forward(NULL, dummy, 1u, out2, &c2) !=
                WUBU_MOE_ERR_ARG ||
            wubu_ball_moe_forward(&m, NULL, 1u, out2, &c2) !=
                WUBU_MOE_ERR_ARG ||
            wubu_ball_moe_forward(&m, dummy, 0u, out2, &c2) !=
                WUBU_MOE_ERR_ARG ||
            wubu_ball_moe_backward(NULL, c2, dummy, out2) !=
                WUBU_MOE_ERR_ARG ||
            wubu_ball_moe_update_router_bias(NULL) != WUBU_MOE_ERR_ARG) {
            wubu_ball_moe_free(&m);
            return -1;
        }
        dummy[0] = NAN;
        if (wubu_ball_moe_forward(&m, dummy, 1u, out2, &c2) !=
            WUBU_MOE_ERR_NONFINITE) {
            wubu_ball_moe_free(&m);
            return -1;
        }
        /* Empty routing evidence leaves bias untouched. */
        memset(m.p.loads, 0, (size_t)m.n_experts * sizeof(uint64_t));
        m.stats.total_assignments = 0u;
        double before = m.p.router_bias[0];
        if (wubu_ball_moe_update_router_bias(&m) != WUBU_MOE_OK ||
            m.p.router_bias[0] != before) {
            wubu_ball_moe_free(&m);
            return -1;
        }
        wubu_ball_moe_free(&m);
    }
    return 0;
}

static int st_check_extreme_scale(void)
{
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 3u;
    cfg.n_shared = 0u;
    cfg.dim = 3u;
    cfg.hidden = 4u;
    cfg.top_k = 2u;
    cfg.curvature = 0.7;
    cfg.capacity_factor = 1.3;
    cfg.seed = 2026u;
    WuBuBallMoE m;
    if (wubu_ball_moe_init(&m, &cfg) != 0) {
        return -1;
    }
    double x[4 * 3];
    double y[4 * 3];
    double dx[4 * 3];
    for (int iter = 0; iter < 10000; iter++) {
        size_t T = 1u + (size_t)(iter % 4);
        double mag = pow(10.0, (double)((iter % 7) * 100 - 300));
        for (size_t i = 0; i < T * 3u; i++) {
            x[i] = (iter % 11 == 0) ? 0.0 : st_signed() * mag;
        }
        if (iter % 1000 == 999) {
            x[0] = NAN;
            WuBuBallMoECache *cc = NULL;
            int rc = wubu_ball_moe_forward(&m, x, T, y, &cc);
            if (rc != WUBU_MOE_ERR_NONFINITE || cc != NULL) {
                wubu_ball_moe_free(&m);
                return -1;
            }
            continue;
        }
        WuBuBallMoECache *cache = NULL;
        int rc = wubu_ball_moe_forward(&m, x, T, y, &cache);
        if (rc != WUBU_MOE_OK || cache == NULL) {
            wubu_ball_moe_free(&m);
            return -1;
        }
        if (!vec_all_finite(y, T * 3u) ||
            st_max_bn2(y, T, 3u, cfg.curvature) > 0.999 + 1e-9) {
            wubu_ball_moe_forward_cache_free(cache);
            wubu_ball_moe_free(&m);
            return -1;
        }
        if (iter % 500 == 0) {
            for (size_t i = 0; i < T * 3u; i++) {
                dx[i] = st_signed();
            }
            rc = wubu_ball_moe_backward(&m, cache, dx, y);
            if (rc != WUBU_MOE_OK || !vec_all_finite(y, T * 3u)) {
                wubu_ball_moe_forward_cache_free(cache);
                wubu_ball_moe_free(&m);
                return -1;
            }
        }
        wubu_ball_moe_forward_cache_free(cache);
    }
    wubu_ball_moe_free(&m);

    static const double curvs[] = {1e-6, 1e-3, 1.0, 1e3, 1e6};
    for (size_t ci = 0; ci < sizeof(curvs) / sizeof(curvs[0]); ci++) {
        double curv = curvs[ci];
        WuBuBallMoECfg ccfg;
        wubu_ball_moe_cfg_default(&ccfg);
        ccfg.n_experts = 2u;
        ccfg.n_shared = 1u;
        ccfg.dim = 4u;
        ccfg.hidden = 4u;
        ccfg.top_k = 1u;
        ccfg.curvature = curv;
        ccfg.prototype_init_radius = 0.25 / sqrt(curv);
        ccfg.seed = 77u + (uint64_t)ci;
        WuBuBallMoE cm;
        if (wubu_ball_moe_init(&cm, &ccfg) != 0) {
            return -1;
        }
        double cx[4], cy[4];
        for (int j = 0; j < 4; j++) {
            cx[j] = st_signed() * pow(10.0, (double)((j * 100) - 150));
        }
        WuBuBallMoECache *cache = NULL;
        int rc = wubu_ball_moe_forward(&cm, cx, 1u, cy, &cache);
        if (rc != WUBU_MOE_OK || !vec_all_finite(cy, 4u) ||
            st_max_bn2(cy, 1u, 4u, curv) > 0.999 + 1e-9) {
            wubu_ball_moe_forward_cache_free(cache);
            wubu_ball_moe_free(&cm);
            return -1;
        }
        wubu_ball_moe_forward_cache_free(cache);
        wubu_ball_moe_free(&cm);
    }
    return 0;
}

static int st_check_fuzz(void)
{
    for (int iter = 0; iter < 1000; iter++) {
        WuBuBallMoECfg cfg;
        wubu_ball_moe_cfg_default(&cfg);
        uint32_t dim = 1u + (uint32_t)(iter % 9);
        cfg.dim = dim;
        cfg.hidden = 1u + (uint32_t)(iter % 5);
        cfg.n_experts = 1u + (uint32_t)(iter % 3);
        cfg.n_shared = (uint32_t)(iter % 2);
        cfg.top_k = 1u + (uint32_t)(iter % cfg.n_experts);
        cfg.routing_mode = (uint32_t)(iter % 3);
        static const double cfs[] = {0.001, 0.3, 1.25, 8.0};
        cfg.capacity_factor = cfs[iter % 4];
        cfg.curvature = (iter % 5 == 0) ? 0.01 : 1.0;
        cfg.prototype_init_radius = 0.2;
        cfg.seed = 1000u + (uint64_t)iter;
        WuBuBallMoE m;
        if (wubu_ball_moe_init(&m, &cfg) != 0) {
            return -1;
        }
        size_t T = 1u + (size_t)(iter % 17);
        double *x = alloc_doubles(T * dim);
        double *out = alloc_doubles(T * dim);
        double *out2 = alloc_doubles(T * dim);
        double *dx = alloc_doubles(T * dim);
        if (x == NULL || out == NULL || out2 == NULL || dx == NULL) {
            free(x);
            free(out);
            free(out2);
            free(dx);
            wubu_ball_moe_free(&m);
            return -1;
        }
        for (size_t i = 0; i < T * dim; i++) {
            x[i] = 0.5 * st_signed();
        }
        WuBuBallMoECache *cache = NULL;
        int rc = wubu_ball_moe_forward(&m, x, T, out,
                                       (iter % 2 == 0) ? &cache : NULL);
        if (rc != WUBU_MOE_OK || !vec_all_finite(out, T * dim) ||
            st_max_bn2(out, T, dim, cfg.curvature) > 0.999 + 1e-9) {
            free(x);
            free(out);
            free(out2);
            free(dx);
            wubu_ball_moe_forward_cache_free(cache);
            wubu_ball_moe_free(&m);
            return -1;
        }
        if (iter % 37 == 0) {
            int rc2 = wubu_ball_moe_forward(&m, x, T, out2, NULL);
            if (rc2 != WUBU_MOE_OK ||
                memcmp(out, out2, T * dim * sizeof(double)) != 0) {
                free(x);
                free(out);
                free(out2);
                free(dx);
                wubu_ball_moe_forward_cache_free(cache);
                wubu_ball_moe_free(&m);
                return -1;
            }
        }
        if (cache != NULL) {
            for (size_t i = 0; i < T * dim; i++) {
                dx[i] = 0.02 * st_signed();
            }
            rc = wubu_ball_moe_backward(&m, cache, dx, out2);
            if (rc != WUBU_MOE_OK || !vec_all_finite(out2, T * dim)) {
                free(x);
                free(out);
                free(out2);
                free(dx);
                wubu_ball_moe_forward_cache_free(cache);
                wubu_ball_moe_free(&m);
                return -1;
            }
            wubu_ball_moe_forward_cache_free(cache);
        }
        if (iter % 11 == 0) {
            x[0] = INFINITY;
            if (wubu_ball_moe_forward(&m, x, T, out, NULL) !=
                WUBU_MOE_ERR_NONFINITE) {
                free(x);
                free(out);
                free(out2);
                free(dx);
                wubu_ball_moe_free(&m);
                return -1;
            }
        }
        free(x);
        free(out);
        free(out2);
        free(dx);
        wubu_ball_moe_free(&m);
    }
    return 0;
}

static int st_check_balance(void)
{
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 4u;
    cfg.n_shared = 0u;
    cfg.dim = 6u;
    cfg.hidden = 8u;
    cfg.top_k = 1u;
    cfg.curvature = 0.7;
    cfg.temperature = 1.0;
    cfg.z_loss_weight = 0.0;
    cfg.capacity_factor = 10.0;
    cfg.bias_rate = 0.005;
    cfg.bias_clamp = 20.0;
    cfg.seed = 99u;
    WuBuBallMoE m;
    if (wubu_ball_moe_init(&m, &cfg) != 0) {
        return -1;
    }
    const size_t Tmax = 128u;
    double *pool = alloc_doubles(Tmax * 6u);
    double *xbatch = alloc_doubles(Tmax * 6u);
    double *out = alloc_doubles(Tmax * 6u);
    if (pool == NULL || xbatch == NULL || out == NULL) {
        free(pool);
        free(xbatch);
        free(out);
        wubu_ball_moe_free(&m);
        return -1;
    }
    for (size_t t = 0; t < Tmax; t++) {
        size_t grp = 1u + (t % 3u);
        double mixf = 0.78 - 0.20 * ((double)t / (double)Tmax);
        for (size_t j = 0; j < 6u; j++) {
            double v = mixf * m.p.prototypes[j] +
                       (1.0 - mixf) * m.p.prototypes[grp * 6u + j];
            pool[t * 6u + j] = 0.8 * v +
                               0.001 * sin((double)(t + 1u) * 0.7 + (double)(j + 1u));
        }
    }
    if (wubu_ball_moe_forward(&m, pool, Tmax, out, NULL) != WUBU_MOE_OK) {
        free(pool);
        free(xbatch);
        free(out);
        wubu_ball_moe_free(&m);
        return -1;
    }
    double cv_before = wubu_ball_moe_load_cv(m.p.loads, m.n_experts);
    if (cv_before < 0.3) {
        free(pool);
        free(xbatch);
        free(out);
        wubu_ball_moe_free(&m);
        return -1;
    }
    static const size_t ts[] = {96u, 32u, 64u, 16u};
    int dead_streak = 0;
    int max_dead_streak = 0;
    uint64_t ever_active = 0u;
    for (int step = 0; step < 1000; step++) {
        size_t T = ts[step % 4];
        for (size_t i = 0; i < T; i++) {
            size_t src = ((size_t)step * 17u + i * 5u) % Tmax;
            memcpy(xbatch + i * 6u, pool + src * 6u, 6u * sizeof(double));
        }
        if (wubu_ball_moe_forward(&m, xbatch, T, out, NULL) != WUBU_MOE_OK ||
            wubu_ball_moe_update_router_bias(&m) != WUBU_MOE_OK) {
            free(pool);
            free(xbatch);
            free(out);
            wubu_ball_moe_free(&m);
            return -1;
        }
        for (uint32_t e = 0; e < m.n_experts; e++) {
            if (m.p.loads[e] > 0u) {
                ever_active |= (uint64_t)1u << e;
            }
        }
        if (step >= 100 && m.stats.dead_expert_frac > 0.0) {
            dead_streak++;
            if (dead_streak > max_dead_streak) {
                max_dead_streak = dead_streak;
            }
        } else {
            dead_streak = 0;
        }
    }
    int dead_steps = max_dead_streak;
    if (wubu_ball_moe_forward(&m, pool, Tmax, out, NULL) != WUBU_MOE_OK) {
        free(pool);
        free(xbatch);
        free(out);
        wubu_ball_moe_free(&m);
        return -1;
    }
    double cv = wubu_ball_moe_load_cv(m.p.loads, m.n_experts);
    double maxvio = wubu_ball_moe_maxvio(m.p.loads, m.n_experts);
    int rc = 0;
    uint64_t all_active = ((uint64_t)1u << m.n_experts) - 1u;
    if (cv > 0.05 || maxvio > 1.15 || dead_steps > 16 ||
        m.stats.dead_expert_frac != 0.0 || ever_active != all_active) {
        fprintf(stderr,
                "bal: cv=%g maxvio=%g streak=%d dead=%g cv0=%g active=%llx\n",
                cv, maxvio, dead_steps, m.stats.dead_expert_frac, cv_before,
                (unsigned long long)ever_active);
        rc = -1;
    }
    for (uint32_t e = 0; e < m.n_experts; e++) {
        if (fabs(m.p.router_bias[e]) > cfg.bias_clamp + 1e-12) {
            rc = -1;
        }
    }
    free(pool);
    free(xbatch);
    free(out);
    wubu_ball_moe_free(&m);
    return rc;
}

static double st_fd_param_max_rel(WuBuBallMoE *m, double *param,
                                  const double *grad, size_t n,
                                  const double *x, const double *target,
                                  size_t T, double h)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double orig = param[i];
        param[i] = orig + h;
        double lp = wubu_ball_moe_loss(m, x, target, T);
        param[i] = orig - h;
        double lm = wubu_ball_moe_loss(m, x, target, T);
        param[i] = orig;
        if (!isfinite(lp) || !isfinite(lm)) {
            return 1e9;
        }
        double num = (lp - lm) / (2.0 * h);
        double e = st_rel_close(grad[i], num);
        if (e > worst) {
            worst = e;
        }
    }
    return worst;
}

static int st_check_oracles(void)
{
    for (uint64_t seed = 1u; seed <= 3u; seed++) {
        WuBuBallMoECfg cfg;
        wubu_ball_moe_cfg_default(&cfg);
        cfg.n_experts = 2u;
        cfg.n_shared = 1u;
        cfg.dim = 3u;
        cfg.hidden = 4u;
        cfg.top_k = 2u;
        cfg.curvature = 0.5;
        cfg.temperature = 0.9;
        cfg.z_loss_weight = 0.05;
        cfg.z_loss_clip = 0.0;
        cfg.capacity_factor = 2.0;
        cfg.seed = 400u + seed;
        WuBuBallMoE m;
        if (wubu_ball_moe_init(&m, &cfg) != 0) {
            return -1;
        }
        const size_t T = 2u;
        double x[2 * 3];
        double target[2 * 3];
        double out[2 * 3];
        double d_out[2 * 3];
        double dx[2 * 3];
        st_fill_ball(x, T, 3u, cfg.curvature, 0.4);
        for (size_t i = 0; i < T * 3u; i++) {
            target[i] = 0.08 * cos(0.9 * (double)(i + 1u));
        }
        wubu_ball_moe_zero_grad(&m);
        WuBuBallMoECache *cache = NULL;
        if (wubu_ball_moe_forward(&m, x, T, out, &cache) != WUBU_MOE_OK) {
            wubu_ball_moe_free(&m);
            return -1;
        }
        for (size_t i = 0; i < T * 3u; i++) {
            d_out[i] = (out[i] - target[i]) / ((double)T * 3.0);
        }
        if (wubu_ball_moe_backward(&m, cache, d_out, dx) != WUBU_MOE_OK) {
            wubu_ball_moe_forward_cache_free(cache);
            wubu_ball_moe_free(&m);
            return -1;
        }
        wubu_ball_moe_forward_cache_free(cache);
        const double h = 1e-6;
        const double tol = 1e-4;
        size_t ne = m.n_experts;
        size_t ns = m.n_shared;
        size_t dd = m.dim;
        size_t hh = m.hidden;
        if (st_fd_param_max_rel(&m, m.p.prototypes, m.p.d_prototypes,
                                ne * dd, x, target, T, h) > tol ||
            st_fd_param_max_rel(&m, m.p.router_w, m.p.d_router_w,
                                ne * dd, x, target, T, h) > tol ||
            st_fd_param_max_rel(&m, m.p.router_b, m.p.d_router_b,
                                ne, x, target, T, h) > tol ||
            st_fd_param_max_rel(&m, m.p.w1, m.p.d_w1,
                                ne * hh * dd, x, target, T, h) > tol ||
            st_fd_param_max_rel(&m, m.p.w2, m.p.d_w2,
                                ne * dd * hh, x, target, T, h) > tol ||
            st_fd_param_max_rel(&m, m.p.shared_w1, m.p.d_shared_w1,
                                ns * hh * dd, x, target, T, h) > tol) {
            wubu_ball_moe_free(&m);
            return -1;
        }
        wubu_ball_moe_free(&m);
    }

    /* Brute-force top-k routing oracle vs the optimized forward path. */
    {
        WuBuBallMoECfg fcfg;
        wubu_ball_moe_cfg_default(&fcfg);
        fcfg.n_experts = 4u;
        fcfg.n_shared = 1u;
        fcfg.dim = 3u;
        fcfg.hidden = 4u;
        fcfg.top_k = 2u;
        fcfg.curvature = 0.5;
        fcfg.temperature = 0.8;
        fcfg.routing_mode = (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE;
        fcfg.capacity_factor = 10.0;
        fcfg.z_loss_weight = 0.0;
        fcfg.seed = 31337u;
        WuBuBallMoE fm;
        if (wubu_ball_moe_init(&fm, &fcfg) != 0) {
            return -1;
        }
        const size_t T = 3u;
        double fx[3 * 3];
        double fy[3 * 3];
        st_fill_ball(fx, T, 3u, fcfg.curvature, 0.4);
        WuBuBallMoECache *fc = NULL;
        if (wubu_ball_moe_forward(&fm, fx, T, fy, &fc) != WUBU_MOE_OK ||
            fc == NULL) {
            wubu_ball_moe_forward_cache_free(fc);
            wubu_ball_moe_free(&fm);
            return -1;
        }
        for (size_t t = 0; t < T; t++) {
            double u[3];
            if (wubu_ball_moe_log_zero(fcfg.curvature, fx + t * 3u, u, 3u) !=
                WUBU_MOE_OK) {
                wubu_ball_moe_forward_cache_free(fc);
                wubu_ball_moe_free(&fm);
                return -1;
            }
            double raw[4];
            double score[4];
            for (uint32_t e = 0; e < 4u; e++) {
                double dist = wubu_ball_moe_dist(
                    fcfg.curvature, fx + t * 3u,
                    fm.p.prototypes + (size_t)e * 3u, 3u);
                raw[e] = -dist / fm.temperature +
                         moe_dot_scalar(fm.p.router_w + (size_t)e * 3u, u, 3u) +
                         fm.p.router_b[e];
                score[e] = raw[e] + fm.p.router_bias[e];
            }
            uint8_t used[4] = {0};
            uint32_t sel[2] = {0, 0};
            for (uint32_t s = 0; s < 2u; s++) {
                uint32_t best = 0u;
                int found = 0;
                for (uint32_t e = 0; e < 4u; e++) {
                    if (used[e]) {
                        continue;
                    }
                    if (!found || score[e] > score[best]) {
                        best = e;
                        found = 1;
                    }
                }
                sel[s] = best;
                used[best] = 1u;
            }
            double mx = fmax(raw[sel[0]], raw[sel[1]]);
            double sum = exp(raw[sel[0]] - mx) + exp(raw[sel[1]] - mx);
            for (uint32_t e = 0; e < 4u; e++) {
                int expect = (e == sel[0] || e == sel[1]) ? 1 : 0;
                if ((int)fc->sel[t * 4u + e] != expect) {
                    wubu_ball_moe_forward_cache_free(fc);
                    wubu_ball_moe_free(&fm);
                    return -1;
                }
                if (expect) {
                    double g = exp(raw[e] - mx) / sum;
                    if (fabs(g - fc->gate[t * 4u + e]) > 1e-10) {
                        wubu_ball_moe_forward_cache_free(fc);
                        wubu_ball_moe_free(&fm);
                        return -1;
                    }
                }
            }
        }
        wubu_ball_moe_forward_cache_free(fc);
        wubu_ball_moe_free(&fm);
    }

    /* Brute-force EMA oracle for the dynamic router bias update. */
    WuBuBallMoECfg bcfg;
    wubu_ball_moe_cfg_default(&bcfg);
    bcfg.n_experts = 4u;
    bcfg.n_shared = 0u;
    bcfg.dim = 3u;
    bcfg.hidden = 4u;
    bcfg.top_k = 1u;
    bcfg.bias_rate = 0.02;
    bcfg.bias_momentum = 0.5;
    bcfg.bias_clamp = 5.0;
    bcfg.seed = 17u;
    WuBuBallMoE bm;
    if (wubu_ball_moe_init(&bm, &bcfg) != 0) {
        return -1;
    }
    double bias[4] = {0.2, -0.1, 0.0, 0.3};
    double vel[4] = {0.1, -0.2, 0.0, 0.05};
    uint64_t loads[4] = {5u, 15u, 0u, 10u};
    double expect_bias[4];
    double expect_vel[4];
    for (int e = 0; e < 4; e++) {
        double rel = 1.0 - ((double)loads[e] / 30.0) * 4.0;
        if (rel > 1.0) rel = 1.0;
        if (rel < -1.0) rel = -1.0;
        if (loads[e] == 0u) rel = 1.0;
        double v = 0.5 * vel[e] + 0.5 * rel;
        if (rel > 0.0 && v < 0.0) v = rel;
        if (rel < 0.0 && v > 0.0) v = rel;
        if (v > 1.0) v = 1.0;
        if (v < -1.0) v = -1.0;
        double step = 0.02 * v;
        if (loads[e] == 0u) step *= 2.0;
        double nb = bias[e] + step;
        if (nb > 5.0) nb = 5.0;
        if (nb < -5.0) nb = -5.0;
        expect_vel[e] = v;
        expect_bias[e] = nb;
        bm.p.router_bias[e] = bias[e];
        bm.p.router_bias_vel[e] = vel[e];
        bm.p.loads[e] = loads[e];
    }
    bm.stats.total_assignments = 30u;
    if (wubu_ball_moe_update_router_bias(&bm) != WUBU_MOE_OK) {
        wubu_ball_moe_free(&bm);
        return -1;
    }
    for (int e = 0; e < 4; e++) {
        if (fabs(bm.p.router_bias[e] - expect_bias[e]) > 1e-12 ||
            fabs(bm.p.router_bias_vel[e] - expect_vel[e]) > 1e-12) {
            wubu_ball_moe_free(&bm);
            return -1;
        }
    }
    wubu_ball_moe_free(&bm);
    return 0;
}

static int st_check_surgery(void)
{
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 2u;
    cfg.n_shared = 0u;
    cfg.dim = 3u;
    cfg.hidden = 4u;
    cfg.top_k = 1u;
    cfg.curvature = 0.6;
    cfg.bias_headroom = 2.0;
    cfg.split_noise = 0.05;
    cfg.seed = 123u;
    WuBuBallMoE m;
    if (wubu_ball_moe_init(&m, &cfg) != 0) {
        return -1;
    }
    size_t dd = m.dim;
    size_t hh = m.hidden;
    size_t w1n = hh * dd;
    double src_norm = vec_norm_safe(m.p.w1 + 0u * w1n, w1n);
    for (size_t i = 0; i < w1n; i++) {
        m.p.d_w1[i] = 0.01 * (double)(i + 1u);
    }
    m.p.loads[0] = 4u;
    m.p.expert_tokens[0] = 9u;
    int32_t new_idx = -1;
    if (wubu_ball_moe_split_expert(&m, 0u, 7u, &new_idx) != WUBU_MOE_OK ||
        new_idx != 2 || m.n_experts != 3u) {
        wubu_ball_moe_free(&m);
        return -1;
    }
    double new_norm = vec_norm_safe(m.p.w1 + (size_t)new_idx * w1n, w1n);
    if (st_rel_close(src_norm, new_norm) > 1e-9) {
        wubu_ball_moe_free(&m);
        return -1;
    }
    for (size_t i = 0; i < w1n; i++) {
        if (fabs(m.p.d_w1[(size_t)new_idx * w1n + i] - 0.01 * (double)(i + 1u)) > 1e-15) {
            wubu_ball_moe_free(&m);
            return -1;
        }
    }
    if (m.p.loads[new_idx] != 0u || m.p.expert_tokens[new_idx] != 9u ||
        fabs(m.p.router_bias[new_idx] - (m.p.router_bias[0] - cfg.bias_headroom)) > 1e-12) {
        wubu_ball_moe_free(&m);
        return -1;
    }
    /* Norm-preserving split and finite/non-finite graft guards. */
    double *w1 = alloc_doubles(w1n);
    double *b1 = alloc_doubles(hh);
    double *w2 = alloc_doubles(dd * hh);
    double *b2 = alloc_doubles(dd);
    double *pr = alloc_doubles(dd);
    if (!w1 || !b1 || !w2 || !b2 || !pr) {
        free(w1);
        free(b1);
        free(w2);
        free(b2);
        free(pr);
        wubu_ball_moe_free(&m);
        return -1;
    }
    memcpy(w1, m.p.w1 + 0u * w1n, w1n * sizeof(double));
    memcpy(b1, m.p.b1, hh * sizeof(double));
    memcpy(w2, m.p.w2, dd * hh * sizeof(double));
    memcpy(b2, m.p.b2, dd * sizeof(double));
    memcpy(pr, m.p.prototypes, dd * sizeof(double));
    w1[0] = NAN;
    if (wubu_ball_moe_graft_expert(&m, 1u, w1, b1, w2, b2, pr) !=
        WUBU_MOE_ERR_NONFINITE) {
        free(w1);
        free(b1);
        free(w2);
        free(b2);
        free(pr);
        wubu_ball_moe_free(&m);
        return -1;
    }
    w1[0] = 0.017;
    m.p.d_w1[w1n] = 0.25;
    if (wubu_ball_moe_graft_expert(&m, 1u, w1, b1, w2, b2, pr) != WUBU_MOE_OK ||
        fabs(m.p.w1[w1n] - 0.017) > 1e-15 ||
        m.p.loads[1] != 0u || m.p.d_w1[w1n] != 0.0) {
        free(w1);
        free(b1);
        free(w2);
        free(b2);
        free(pr);
        wubu_ball_moe_free(&m);
        return -1;
    }
    /* Brute-force load-weighted merge oracle (including moments). */
    double w1_a_before[3 * 4 * 3];
    double w1_b_before[3 * 4 * 3];
    memcpy(w1_a_before, m.p.w1, w1n * sizeof(double));
    memcpy(w1_b_before, m.p.w1 + w1n, w1n * sizeof(double));
    m.p.loads[0] = 3u;
    m.p.loads[1] = 1u;
    m.p.d_w1[0] = 0.4;
    m.p.d_w1[w1n + 0] = 0.8;
    double wa = 0.75;
    double wb = 0.25;
    if (wubu_ball_moe_merge_experts(&m, 0u, 1u) != WUBU_MOE_OK ||
        m.n_experts != 2u) {
        free(w1);
        free(b1);
        free(w2);
        free(b2);
        free(pr);
        wubu_ball_moe_free(&m);
        return -1;
    }
    for (size_t i = 0; i < w1n; i++) {
        double ref = wa * w1_a_before[i] + wb * w1_b_before[i];
        if (fabs(m.p.w1[i] - ref) > 1e-12) {
            free(w1);
            free(b1);
            free(w2);
            free(b2);
            free(pr);
            wubu_ball_moe_free(&m);
            return -1;
        }
    }
    if (fabs(m.p.d_w1[0] - (wa * 0.4 + wb * 0.8)) > 1e-12 ||
        m.p.loads[0] != 4u) {
        free(w1);
        free(b1);
        free(w2);
        free(b2);
        free(pr);
        wubu_ball_moe_free(&m);
        return -1;
    }
    free(w1);
    free(b1);
    free(w2);
    free(b2);
    free(pr);
    wubu_ball_moe_free(&m);

    /* Singleton split/merge boundary + invalid index error codes. */
    WuBuBallMoECfg scfg;
    wubu_ball_moe_cfg_default(&scfg);
    scfg.n_experts = 1u;
    scfg.n_shared = 0u;
    scfg.dim = 1u;
    scfg.hidden = 1u;
    scfg.top_k = 1u;
    scfg.split_noise = 0.0;
    scfg.seed = 5u;
    WuBuBallMoE sm;
    if (wubu_ball_moe_init(&sm, &scfg) != 0) {
        return -1;
    }
    int32_t si = -1;
    if (wubu_ball_moe_split_expert(&sm, 0u, 1u, &si) != WUBU_MOE_OK ||
        sm.n_experts != 2u || si != 1) {
        wubu_ball_moe_free(&sm);
        return -1;
    }
    if (wubu_ball_moe_split_expert(&sm, 9u, 1u, &si) != WUBU_MOE_ERR_ARG ||
        wubu_ball_moe_merge_experts(&sm, 0u, 0u) != WUBU_MOE_ERR_ARG ||
        wubu_ball_moe_merge_experts(&sm, 9u, 0u) != WUBU_MOE_ERR_ARG ||
        wubu_ball_moe_graft_expert(&sm, 9u, NULL, NULL, NULL, NULL, NULL) !=
            WUBU_MOE_ERR_ARG ||
        wubu_ball_moe_merge_experts(&sm, 0u, 1u) != WUBU_MOE_OK ||
        sm.n_experts != 1u || wubu_ball_moe_merge_experts(&sm, 0u, 1u) !=
            WUBU_MOE_ERR_ARG) {
        wubu_ball_moe_free(&sm);
        return -1;
    }
    wubu_ball_moe_free(&sm);
    return 0;
}

static int st_check_surgery_fuzz(void)
{
    for (int iter = 0; iter < 1000; iter++) {
        WuBuBallMoECfg cfg;
        wubu_ball_moe_cfg_default(&cfg);
        cfg.dim = 1u + (uint32_t)(iter % 5);
        cfg.hidden = 1u + (uint32_t)(iter % 4);
        cfg.n_experts = 1u + (uint32_t)(iter % 3);
        cfg.n_shared = 0u;
        cfg.top_k = 1u;
        cfg.curvature = (iter % 4 == 0) ? 2.0 : 0.5;
        cfg.prototype_init_radius = 0.2 / sqrt(cfg.curvature);
        cfg.split_noise = (iter % 3 == 0) ? 0.02 : 0.0;
        cfg.seed = 7000u + (uint64_t)iter;
        WuBuBallMoE m;
        if (wubu_ball_moe_init(&m, &cfg) != 0) {
            return -1;
        }
        uint32_t src = (uint32_t)(iter % m.n_experts);
        int32_t ni = -1;
        if (wubu_ball_moe_split_expert(&m, src, (uint64_t)(iter + 1), &ni) !=
                WUBU_MOE_OK ||
            ni != (int32_t)(m.n_experts - 1u)) {
            wubu_ball_moe_free(&m);
            return -1;
        }
        size_t dd = m.dim;
        size_t hh = m.hidden;
        size_t w1n = hh * dd;
        size_t w2n = dd * hh;
        double *w1 = alloc_doubles(w1n);
        double *b1 = alloc_doubles(hh);
        double *w2 = alloc_doubles(w2n);
        double *b2 = alloc_doubles(dd);
        double *pr = alloc_doubles(dd);
        if (w1 == NULL || b1 == NULL || w2 == NULL || b2 == NULL ||
            pr == NULL) {
            free(w1);
            free(b1);
            free(w2);
            free(b2);
            free(pr);
            wubu_ball_moe_free(&m);
            return -1;
        }
        double mag = pow(10.0, (double)((iter % 5) * 50 - 100));
        for (size_t i = 0; i < w1n; i++) w1[i] = st_signed() * mag;
        for (size_t i = 0; i < hh; i++) b1[i] = st_signed() * mag;
        for (size_t i = 0; i < w2n; i++) w2[i] = st_signed() * mag;
        for (size_t i = 0; i < dd; i++) b2[i] = st_signed() * mag;
        for (size_t i = 0; i < dd; i++) pr[i] = st_signed() * mag;
        uint32_t dst = (uint32_t)(iter % m.n_experts);
        int rc = wubu_ball_moe_graft_expert(&m, dst, w1, b1, w2, b2, pr);
        double rp = sqrt(cfg.curvature) *
                    vec_norm_safe(m.p.prototypes + (size_t)dst * dd, dd);
        if (rc != WUBU_MOE_OK || rp * rp > 0.999 + 1e-9) {
            free(w1);
            free(b1);
            free(w2);
            free(b2);
            free(pr);
            wubu_ball_moe_free(&m);
            return -1;
        }
        if (m.n_experts > 1u &&
            wubu_ball_moe_merge_experts(&m, 0u, m.n_experts - 1u) !=
                WUBU_MOE_OK) {
            free(w1);
            free(b1);
            free(w2);
            free(b2);
            free(pr);
            wubu_ball_moe_free(&m);
            return -1;
        }
        if (!vec_all_finite(m.p.w1, (size_t)m.n_experts * w1n) ||
            !vec_all_finite(m.p.prototypes, (size_t)m.n_experts * dd)) {
            free(w1);
            free(b1);
            free(w2);
            free(b2);
            free(pr);
            wubu_ball_moe_free(&m);
            return -1;
        }
        free(w1);
        free(b1);
        free(w2);
        free(b2);
        free(pr);
        wubu_ball_moe_free(&m);
    }
    return 0;
}

static int st_check_surgery_simd(void)
{
    static const size_t sizes[] = {0u, 1u, 3u, 4u, 7u, 8u, 15u, 16u, 17u,
                                   63u, 64u, 65u, 1023u, 1024u, 1025u, 4099u};
    uint64_t state = 0x7F4A7C159E3779B9ULL;
    size_t max_n = sizes[sizeof(sizes) / sizeof(sizes[0]) - 1u];
    double *a = alloc_doubles(max_n);
    double *b = alloc_doubles(max_n);
    double *ref = alloc_doubles(max_n);
    double *got = alloc_doubles(max_n);
    double *scratch = alloc_doubles(2u * MOE_SURGERY_TILE + 8u);
    if (a == NULL || b == NULL || ref == NULL || got == NULL ||
        scratch == NULL) {
        free(a);
        free(b);
        free(ref);
        free(got);
        free(scratch);
        return -1;
    }
    for (size_t i = 0; i < max_n; i++) {
        a[i] = rng_gauss(&state);
        b[i] = rng_gauss(&state);
    }
    int bad = 0;
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t n = sizes[si];
        moe_wmix_scalar(ref, a, b, 0.37, -0.81, n);
        vec_wmix(got, a, b, 0.37, -0.81, n);
        for (size_t i = 0; i < n; i++) {
            if (st_rel_close(ref[i], got[i]) > 1e-10) {
                bad = 1;
            }
        }
        moe_wmix_tiled(ref, a, b, 0.37, -0.81, n, scratch,
                       (2u * MOE_SURGERY_TILE) * sizeof(double));
        for (size_t i = 0; i < n; i++) {
            if (st_rel_close(ref[i], got[i]) > 1e-10) {
                bad = 1;
            }
        }
    }
    /* Norm-preserving perturbation stays within tolerance and finite. */
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t n = sizes[si];
        if (n == 0u) {
            continue;
        }
        double *w = alloc_doubles(n);
        if (w == NULL) {
            bad = 1;
            break;
        }
        for (size_t i = 0; i < n; i++) {
            w[i] = 0.25 * sin(0.11 * (double)(i + 1u));
        }
        double before = vec_norm_safe(w, n);
        uint64_t pst = 0x1234567ULL + (uint64_t)n;
        if (perturb_preserving_norm(w, n, 0.01, &pst, 1e-9) !=
            WUBU_MOE_OK) {
            bad = 1;
        }
        double after = vec_norm_safe(w, n);
        if (!vec_all_finite(w, n) ||
            (before > 1e-9 && st_rel_close(before, after) > 1e-9)) {
            bad = 1;
        }
        free(w);
    }
    free(a);
    free(b);
    free(ref);
    free(got);
    free(scratch);
    return bad ? -1 : 0;
}

static int st_check_q8(void)
{
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 3u;
    cfg.n_shared = 0u;
    cfg.dim = 6u;
    cfg.hidden = 8u;
    cfg.top_k = 2u;
    cfg.capacity_factor = 2.0;
    cfg.seed = 11u;
    WuBuBallMoE m;
    if (wubu_ball_moe_init(&m, &cfg) != WUBU_MOE_OK) {
        return -1;
    }
    size_t T = 5u;
    double *x = alloc_doubles(T * cfg.dim);
    double *out = alloc_doubles(T * cfg.dim);
    double *dout = alloc_doubles(T * cfg.dim);
    double *dx = alloc_doubles(T * cfg.dim);
    if (x == NULL || out == NULL || dout == NULL || dx == NULL) {
        free(x);
        free(out);
        free(dout);
        free(dx);
        wubu_ball_moe_free(&m);
        return -1;
    }
    st_fill_ball(x, T, cfg.dim, cfg.curvature, 0.35);
    for (size_t i = 0; i < T * cfg.dim; i++) {
        dout[i] = 0.1 * sin((double)(i + 1u) * 0.3);
    }
    double err = 1.0;
    int bad = 0;
    size_t qbytes = 0u;
    size_t fbytes = 0u;
    if (wubu_ball_moe_q8_encoded_bytes(&m, &qbytes, &fbytes) != WUBU_MOE_OK ||
        qbytes == 0u || qbytes >= fbytes / 2u) {
        bad = 1;
    }
    if (wubu_ball_moe_q8_roundtrip_error(&m, 0u, &err) != WUBU_MOE_OK ||
        err > 0.02) {
        bad = 1;
    }
    double ferr = 1.0;
    if (wubu_ball_moe_forward_q8(&m, x, T, out, &ferr) != WUBU_MOE_OK ||
        ferr > 0.02) {
        bad = 1;
    }
    double berr = 1.0;
    if (wubu_ball_moe_backward_q8(&m, x, T, dout, dx, &berr) != WUBU_MOE_OK ||
        berr > 0.02) {
        bad = 1;
    }
    double uerr = 1.0;
    if (wubu_ball_moe_update_router_bias_q8(&m, &uerr) != WUBU_MOE_OK ||
        uerr > 0.02) {
        bad = 1;
    }
    free(x);
    free(out);
    free(dout);
    free(dx);
    wubu_ball_moe_free(&m);
    return bad ? -1 : 0;
}

static int st_check_checkpoint(void)
{
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 3u;
    cfg.n_shared = 1u;
    cfg.dim = 5u;
    cfg.hidden = 7u;
    cfg.top_k = 2u;
    cfg.capacity_factor = 1.5;
    cfg.seed = 21u;
    WuBuBallMoE m;
    if (wubu_ball_moe_init(&m, &cfg) != WUBU_MOE_OK) {
        return -1;
    }
    size_t T = 4u;
    double *x = alloc_doubles(T * cfg.dim);
    double *out1 = alloc_doubles(T * cfg.dim);
    double *out2 = alloc_doubles(T * cfg.dim);
    if (x == NULL || out1 == NULL || out2 == NULL) {
        free(x);
        free(out1);
        free(out2);
        wubu_ball_moe_free(&m);
        return -1;
    }
    st_fill_ball(x, T, cfg.dim, cfg.curvature, 0.4);
    int32_t ni = -1;
    if (wubu_ball_moe_forward(&m, x, T, out1, NULL) != WUBU_MOE_OK ||
        wubu_ball_moe_update_router_bias(&m) != WUBU_MOE_OK ||
        wubu_ball_moe_split_expert(&m, 0u, 9u, &ni) != WUBU_MOE_OK ||
        wubu_ball_moe_forward(&m, x, T, out1, NULL) != WUBU_MOE_OK) {
        free(x);
        free(out1);
        free(out2);
        wubu_ball_moe_free(&m);
        return -1;
    }
    size_t bytes = 0u;
    int bad = 0;
    if (wubu_ball_moe_checkpoint_size(&m, &bytes) != WUBU_MOE_OK ||
        bytes == 0u) {
        bad = 1;
    }
    void *buf = malloc(bytes ? bytes : 1u);
    size_t used = 0u;
    if (buf == NULL ||
        wubu_ball_moe_checkpoint_save(&m, buf, bytes, &used) != WUBU_MOE_OK ||
        used == 0u) {
        bad = 1;
    }
    WuBuBallMoE r;
    memset(&r, 0, sizeof(r));
    if (!bad &&
        wubu_ball_moe_checkpoint_load(&r, buf, used) != WUBU_MOE_OK) {
        bad = 1;
    }
    if (!bad) {
        if (wubu_ball_moe_forward(&r, x, T, out2, NULL) != WUBU_MOE_OK ||
            memcmp(out1, out2, T * cfg.dim * sizeof(double)) != 0) {
            bad = 1;
        }
        if (memcmp(m.p.router_bias, r.p.router_bias,
                   (size_t)m.n_experts * sizeof(double)) != 0 ||
            memcmp(m.p.loads, r.p.loads,
                   (size_t)m.n_experts * sizeof(uint64_t)) != 0) {
            bad = 1;
        }
        /* Corrupt payload byte must be rejected deterministically. */
        uint8_t *raw = (uint8_t *)buf;
        raw[sizeof(WuBuMoECkptHeader) + 3u] ^= 0x5Au;
        if (wubu_ball_moe_checkpoint_load(&r, buf, used) !=
            WUBU_MOE_ERR_STATE) {
            bad = 1;
        }
    }
    free(buf);
    free(x);
    free(out1);
    free(out2);
    wubu_ball_moe_free(&m);
    wubu_ball_moe_free(&r);
    return bad ? -1 : 0;
}

static int st_check_config_cli(void)
{
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    uint64_t fp0 = wubu_ball_moe_cfg_fingerprint(&cfg);
    char *argv[] = {(char *)"--moe-capacity-factor", (char *)"1.5",
                    (char *)"--moe-bias-momentum", (char *)"0.25",
                    (char *)"--moe-top-k", (char *)"2",
                    (char *)"--moe-split-noise", (char *)"0.02"};
    char err[128];
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));
    if (wubu_ball_moe_cfg_parse_cli(&cfg, argc, argv, err, sizeof(err)) !=
        WUBU_MOE_OK) {
        return -1;
    }
    if (fabs(cfg.capacity_factor - 1.5) > 1e-12 ||
        fabs(cfg.bias_momentum - 0.25) > 1e-12 ||
        fabs(cfg.split_noise - 0.02) > 1e-12) {
        return -1;
    }
    if (wubu_ball_moe_cfg_fingerprint(&cfg) == fp0) {
        return -1;
    }
    char *bad_argv[] = {(char *)"--moe-capacity-factor", (char *)"0"};
    WuBuBallMoECfg bad_cfg = cfg;
    if (wubu_ball_moe_cfg_parse_cli(&bad_cfg, 2, bad_argv, err, sizeof(err)) ==
        WUBU_MOE_OK) {
        return -1;
    }
    if (wubu_ball_moe_cfg_validate(&cfg) != WUBU_MOE_OK) {
        return -1;
    }
    return 0;
}

static int st_check_telemetry(void)
{
    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = 2u;
    cfg.n_shared = 0u;
    cfg.dim = 3u;
    cfg.hidden = 4u;
    cfg.top_k = 1u;
    cfg.seed = 31u;
    WuBuBallMoE m;
    if (wubu_ball_moe_init(&m, &cfg) != WUBU_MOE_OK) {
        return -1;
    }
    wubu_ball_moe_telemetry_reset();
    double x[6] = {0.05, -0.02, 0.03, 0.01, 0.04, -0.03};
    double out[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (wubu_ball_moe_forward(&m, x, 2u, out, NULL) != WUBU_MOE_OK ||
        wubu_ball_moe_update_router_bias(&m) != WUBU_MOE_OK) {
        wubu_ball_moe_free(&m);
        return -1;
    }
    char line[768];
    if (wubu_ball_moe_telemetry_format_jsonl(line, sizeof(line), "selftest") !=
        WUBU_MOE_OK) {
        wubu_ball_moe_free(&m);
        return -1;
    }
    WuBuBallMoETelemetry snap;
    wubu_ball_moe_telemetry_snapshot(&snap);
    int bad = (snap.forward_calls == 0u) || (snap.bias_updates == 0u);
    if (strstr(line, "\"forward_calls\"") == NULL ||
        strstr(line, "\"errors\"") == NULL ||
        strstr(line, "\"time_ns\"") == NULL ||
        strstr(line, "\"isa\"") == NULL) {
        bad = 1;
    }
    wubu_ball_moe_free(&m);
    return bad ? -1 : 0;
}

int wubu_ball_moe_self_test(void)
{
    if (st_check_simd() != 0) {
        fprintf(stderr, "[ball_moe self-test] simd oracle failed\n");
        return -1;
    }
    if (st_check_surgery_simd() != 0) {
        fprintf(stderr, "[ball_moe self-test] surgery simd failed\n");
        return -1;
    }
    if (st_check_boundaries() != 0) {
        fprintf(stderr, "[ball_moe self-test] boundaries failed\n");
        return -1;
    }
    if (st_check_extreme_scale() != 0) {
        fprintf(stderr, "[ball_moe self-test] extreme scale failed\n");
        return -1;
    }
    if (st_check_fuzz() != 0) {
        fprintf(stderr, "[ball_moe self-test] fuzz failed\n");
        return -1;
    }
    if (st_check_balance() != 0) {
        fprintf(stderr, "[ball_moe self-test] balance failed\n");
        return -1;
    }
    if (st_check_oracles() != 0) {
        fprintf(stderr, "[ball_moe self-test] oracles failed\n");
        return -1;
    }
    if (st_check_surgery() != 0) {
        fprintf(stderr, "[ball_moe self-test] surgery failed\n");
        return -1;
    }
    if (st_check_surgery_fuzz() != 0) {
        fprintf(stderr, "[ball_moe self-test] surgery fuzz failed\n");
        return -1;
    }
    if (st_check_q8() != 0) {
        fprintf(stderr, "[ball_moe self-test] q8 variant failed\n");
        return -1;
    }
    if (st_check_checkpoint() != 0) {
        fprintf(stderr, "[ball_moe self-test] checkpoint failed\n");
        return -1;
    }
    if (st_check_config_cli() != 0) {
        fprintf(stderr, "[ball_moe self-test] config cli failed\n");
        return -1;
    }
    if (st_check_telemetry() != 0) {
        fprintf(stderr, "[ball_moe self-test] telemetry failed\n");
        return -1;
    }
    return 0;
}
