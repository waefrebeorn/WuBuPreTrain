#include "wubu_riemann_opt.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double k_pi = 3.14159265358979323846;

static double riem_clamp_finite(double v);

/* Small work buffers live on the stack so scalar edge shapes never allocate. */
#define RIEM_STACK_CAP 256u

/* ======================================================================== */
/* Runtime ISA dispatch for the Riemannian vector kernels                    */
/* ======================================================================== */
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define RIEM_X86_DISPATCH 1
#else
#define RIEM_X86_DISPATCH 0
#endif

enum {
    RIEM_ISA_SCALAR = 0,
    RIEM_ISA_AVX2   = 1,
    RIEM_ISA_AVX512 = 2
};

static int riem_isa_detect(void)
{
#if RIEM_X86_DISPATCH && defined(__GNUC__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma"))
        return RIEM_ISA_AVX512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return RIEM_ISA_AVX2;
#endif
    return RIEM_ISA_SCALAR;
}

static int riem_isa_level(void)
{
    static _Thread_local int cached = -1;
    if (cached < 0) cached = riem_isa_detect();
    return cached;
}

/* Scalar oracles ---------------------------------------------------------- */
static double riem_dot_scalar(const double *x, const double *y, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * y[i];
    return s;
}

static double riem_norm2_scalar(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * x[i];
    return s;
}

static void riem_scale_scalar(const double *in, double *out, double s, size_t d)
{
    for (size_t i = 0; i < d; i++) out[i] = in[i] * s;
}

static void riem_axpy_scalar(double *out, const double *x, double a, size_t d)
{
    for (size_t i = 0; i < d; i++) out[i] += a * x[i];
}

#if RIEM_X86_DISPATCH
__attribute__((target("avx2,fma")))
static double riem_hsum_avx2(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

__attribute__((target("avx2,fma")))
static double riem_dot_avx2(const double *x, const double *y, size_t d)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 3u < d; i += 4u)
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), acc);
    double s = riem_hsum_avx2(acc);
    for (; i < d; i++) s += x[i] * y[i];
    return s;
}

__attribute__((target("avx2,fma")))
static double riem_norm2_avx2(const double *x, size_t d)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 3u < d; i += 4u) {
        __m256d v = _mm256_loadu_pd(x + i);
        acc = _mm256_fmadd_pd(v, v, acc);
    }
    double s = riem_hsum_avx2(acc);
    for (; i < d; i++) s += x[i] * x[i];
    return s;
}

__attribute__((target("avx2,fma")))
static void riem_scale_avx2(const double *in, double *out, double s, size_t d)
{
    __m256d vs = _mm256_set1_pd(s);
    size_t i = 0;
    for (; i + 3u < d; i += 4u)
        _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_loadu_pd(in + i), vs));
    for (; i < d; i++) out[i] = in[i] * s;
}

__attribute__((target("avx2,fma")))
static void riem_axpy_avx2(double *out, const double *x, double a, size_t d)
{
    __m256d va = _mm256_set1_pd(a);
    size_t i = 0;
    for (; i + 3u < d; i += 4u) {
        __m256d ov = _mm256_loadu_pd(out + i);
        __m256d xv = _mm256_loadu_pd(x + i);
        _mm256_storeu_pd(out + i, _mm256_fmadd_pd(va, xv, ov));
    }
    for (; i < d; i++) out[i] += a * x[i];
}

__attribute__((target("avx512f,fma")))
static double riem_dot_avx512(const double *x, const double *y, size_t d)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 7u < d; i += 8u)
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i), acc);
    double s = _mm512_reduce_add_pd(acc);
    for (; i < d; i++) s += x[i] * y[i];
    return s;
}

__attribute__((target("avx512f,fma")))
static double riem_norm2_avx512(const double *x, size_t d)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 7u < d; i += 8u) {
        __m512d v = _mm512_loadu_pd(x + i);
        acc = _mm512_fmadd_pd(v, v, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < d; i++) s += x[i] * x[i];
    return s;
}

__attribute__((target("avx512f,fma")))
static void riem_scale_avx512(const double *in, double *out, double s, size_t d)
{
    __m512d vs = _mm512_set1_pd(s);
    size_t i = 0;
    for (; i + 7u < d; i += 8u)
        _mm512_storeu_pd(out + i, _mm512_mul_pd(_mm512_loadu_pd(in + i), vs));
    for (; i < d; i++) out[i] = in[i] * s;
}

__attribute__((target("avx512f,fma")))
static void riem_axpy_avx512(double *out, const double *x, double a, size_t d)
{
    __m512d va = _mm512_set1_pd(a);
    size_t i = 0;
    for (; i + 7u < d; i += 8u) {
        __m512d ov = _mm512_loadu_pd(out + i);
        __m512d xv = _mm512_loadu_pd(x + i);
        _mm512_storeu_pd(out + i, _mm512_fmadd_pd(va, xv, ov));
    }
    for (; i < d; i++) out[i] += a * x[i];
}

__attribute__((target("avx2,fma")))
static void riem_lincomb_avx2(double *out, const double *u, double a,
                              const double *v, double b, size_t d)
{
    __m256d va = _mm256_set1_pd(a);
    __m256d vb = _mm256_set1_pd(b);
    size_t i = 0;
    for (; i + 3u < d; i += 4u) {
        __m256d uv = _mm256_loadu_pd(u + i);
        __m256d vv = _mm256_loadu_pd(v + i);
        __m256d r = _mm256_fmadd_pd(va, uv, _mm256_mul_pd(vb, vv));
        _mm256_storeu_pd(out + i, r);
    }
    for (; i < d; i++) out[i] = a * u[i] + b * v[i];
}

__attribute__((target("avx512f,fma")))
static void riem_lincomb_avx512(double *out, const double *u, double a,
                                const double *v, double b, size_t d)
{
    __m512d va = _mm512_set1_pd(a);
    __m512d vb = _mm512_set1_pd(b);
    size_t i = 0;
    for (; i + 7u < d; i += 8u) {
        __m512d uv = _mm512_loadu_pd(u + i);
        __m512d vv = _mm512_loadu_pd(v + i);
        __m512d r = _mm512_fmadd_pd(va, uv, _mm512_mul_pd(vb, vv));
        _mm512_storeu_pd(out + i, r);
    }
    for (; i < d; i++) out[i] = a * u[i] + b * v[i];
}

__attribute__((target("avx2,fma")))
static void riem_axpy3_avx2(double *out, const double *w, const double *u,
                            double a, const double *v, double b, size_t d)
{
    __m256d va = _mm256_set1_pd(a);
    __m256d vb = _mm256_set1_pd(b);
    size_t i = 0;
    for (; i + 3u < d; i += 4u) {
        __m256d wv = _mm256_loadu_pd(w + i);
        __m256d uv = _mm256_loadu_pd(u + i);
        __m256d vv = _mm256_loadu_pd(v + i);
        __m256d r = _mm256_fmadd_pd(va, uv, _mm256_fmadd_pd(vb, vv, wv));
        _mm256_storeu_pd(out + i, r);
    }
    for (; i < d; i++) out[i] = w[i] + a * u[i] + b * v[i];
}

__attribute__((target("avx512f,fma")))
static void riem_axpy3_avx512(double *out, const double *w, const double *u,
                              double a, const double *v, double b, size_t d)
{
    __m512d va = _mm512_set1_pd(a);
    __m512d vb = _mm512_set1_pd(b);
    size_t i = 0;
    for (; i + 7u < d; i += 8u) {
        __m512d wv = _mm512_loadu_pd(w + i);
        __m512d uv = _mm512_loadu_pd(u + i);
        __m512d vv = _mm512_loadu_pd(v + i);
        __m512d r = _mm512_fmadd_pd(va, uv, _mm512_fmadd_pd(vb, vv, wv));
        _mm512_storeu_pd(out + i, r);
    }
    for (; i < d; i++) out[i] = w[i] + a * u[i] + b * v[i];
}

__attribute__((target("avx2,fma")))
static void riem_scale_clamp_avx2(const double *in, double *out, double s, size_t d)
{
    __m256d vs = _mm256_set1_pd(s);
    __m256d vz = _mm256_setzero_pd();
    __m256d vmax = _mm256_set1_pd(DBL_MAX);
    __m256d vmin = _mm256_set1_pd(-DBL_MAX);
    size_t i = 0;
    for (; i + 3u < d; i += 4u) {
        __m256d v = _mm256_mul_pd(_mm256_loadu_pd(in + i), vs);
        __m256d unord = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
        v = _mm256_blendv_pd(v, vz, unord);
        v = _mm256_min_pd(_mm256_max_pd(v, vmin), vmax);
        _mm256_storeu_pd(out + i, v);
    }
    for (; i < d; i++) out[i] = riem_clamp_finite(in[i] * s);
}

__attribute__((target("avx512f,fma")))
static void riem_scale_clamp_avx512(const double *in, double *out, double s, size_t d)
{
    __m512d vs = _mm512_set1_pd(s);
    __m512d vz = _mm512_setzero_pd();
    __m512d vmax = _mm512_set1_pd(DBL_MAX);
    __m512d vmin = _mm512_set1_pd(-DBL_MAX);
    size_t i = 0;
    for (; i + 7u < d; i += 8u) {
        __m512d v = _mm512_mul_pd(_mm512_loadu_pd(in + i), vs);
        __mmask8 unord = _mm512_cmp_pd_mask(v, v, _CMP_UNORD_Q);
        v = _mm512_mask_mov_pd(v, unord, vz);
        v = _mm512_min_pd(_mm512_max_pd(v, vmin), vmax);
        _mm512_storeu_pd(out + i, v);
    }
    for (; i < d; i++) out[i] = riem_clamp_finite(in[i] * s);
}
#endif /* RIEM_X86_DISPATCH */

static double riem_norm2(const double *x, size_t d)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) return riem_norm2_avx512(x, d);
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) return riem_norm2_avx2(x, d);
#endif
    (void)lvl;
    return riem_norm2_scalar(x, d);
}

static double riem_dot(const double *x, const double *y, size_t d)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) return riem_dot_avx512(x, y, d);
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) return riem_dot_avx2(x, y, d);
#endif
    (void)lvl;
    return riem_dot_scalar(x, y, d);
}

/* Blocked reductions keep the working set cache resident for large shapes. */
#define RIEM_BLOCK 256u

static double riem_blocked_norm2(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t b = 0; b < d; b += RIEM_BLOCK) {
        size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
        s += riem_norm2(x + b, n);
    }
    return s;
}

static double riem_blocked_dot(const double *x, const double *y, size_t d)
{
    double s = 0.0;
    for (size_t b = 0; b < d; b += RIEM_BLOCK) {
        size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
        s += riem_dot(x + b, y + b, n);
    }
    return s;
}

static void riem_scale_vec(const double *in, double *out, double s, size_t d)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) {
        riem_scale_avx512(in, out, s, d);
        return;
    }
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) {
        riem_scale_avx2(in, out, s, d);
        return;
    }
#endif
    (void)lvl;
    riem_scale_scalar(in, out, s, d);
}

static void riem_axpy_vec(double *out, const double *x, double a, size_t d)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) {
        riem_axpy_avx512(out, x, a, d);
        return;
    }
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) {
        riem_axpy_avx2(out, x, a, d);
        return;
    }
#endif
    (void)lvl;
    riem_axpy_scalar(out, x, a, d);
}

static void riem_lincomb_vec(double *out, const double *u, double a,
                             const double *v, double b, size_t d)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) {
        riem_lincomb_avx512(out, u, a, v, b, d);
        return;
    }
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) {
        riem_lincomb_avx2(out, u, a, v, b, d);
        return;
    }
#endif
    (void)lvl;
    for (size_t i = 0; i < d; i++) out[i] = a * u[i] + b * v[i];
}

static void riem_axpy3_vec(double *out, const double *w, const double *u,
                           double a, const double *v, double b, size_t d)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) {
        riem_axpy3_avx512(out, w, u, a, v, b, d);
        return;
    }
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) {
        riem_axpy3_avx2(out, w, u, a, v, b, d);
        return;
    }
#endif
    (void)lvl;
    for (size_t i = 0; i < d; i++) out[i] = w[i] + a * u[i] + b * v[i];
}

static void riem_scale_clamp_vec(const double *in, double *out, double s, size_t d)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) {
        riem_scale_clamp_avx512(in, out, s, d);
        return;
    }
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) {
        riem_scale_clamp_avx2(in, out, s, d);
        return;
    }
#endif
    (void)lvl;
    for (size_t i = 0; i < d; i++) out[i] = riem_clamp_finite(in[i] * s);
}

/* ======================================================================== */
/* Bounded 64-byte-aligned per-thread scratch arena                          */
/* ======================================================================== */
typedef struct {
    unsigned char *base;
    size_t cap;
    size_t used;
} RiemArena;

#define RIEM_ARENA_MAX_DEPTH 16

static _Thread_local RiemArena g_riem_arena = { NULL, 0u, 0u };
static _Thread_local size_t g_riem_arena_marks[RIEM_ARENA_MAX_DEPTH];
static _Thread_local int g_riem_arena_depth = 0;
static _Thread_local int g_riem_arena_registered = 0;

static void riem_arena_release(void)
{
    free(g_riem_arena.base);
    g_riem_arena.base = NULL;
    g_riem_arena.cap = 0u;
    g_riem_arena.used = 0u;
    g_riem_arena_depth = 0;
}

static int riem_arena_begin(size_t bytes)
{
    if (g_riem_arena_depth < 0 || g_riem_arena_depth >= RIEM_ARENA_MAX_DEPTH)
        return -1;
    if (g_riem_arena_depth == 0) {
        if (bytes < 4096u) bytes = 4096u;
        if (bytes > g_riem_arena.cap) {
            void *p = NULL;
            if (posix_memalign(&p, 64u, bytes) != 0 || !p) return -1;
            free(g_riem_arena.base);
            g_riem_arena.base = (unsigned char *)p;
            g_riem_arena.cap = bytes;
        }
        if (!g_riem_arena_registered) {
            atexit(riem_arena_release);
            g_riem_arena_registered = 1;
        }
        g_riem_arena.used = 0u;
    } else {
        size_t off = (g_riem_arena.used + 63u) & ~(size_t)63u;
        if (off < g_riem_arena.used || off > g_riem_arena.cap ||
            bytes > g_riem_arena.cap - off)
            return -1;
    }
    g_riem_arena_marks[g_riem_arena_depth] = g_riem_arena.used;
    g_riem_arena_depth++;
    return 0;
}

static void riem_arena_end(void)
{
    if (g_riem_arena_depth <= 0) return;
    g_riem_arena_depth--;
    g_riem_arena.used = g_riem_arena_marks[g_riem_arena_depth];
}

static void riem_arena_scope_cleanup(int *entered)
{
    if (entered && *entered) riem_arena_end();
}

#define RIEM_ARENA_SCOPE(name) \
    int name __attribute__((cleanup(riem_arena_scope_cleanup))) = 0

static void *riem_arena_take(size_t bytes)
{
    size_t off = (g_riem_arena.used + 63u) & ~(size_t)63u;
    if (off < g_riem_arena.used) return NULL;
    if (off > g_riem_arena.cap || bytes > g_riem_arena.cap - off) return NULL;
    g_riem_arena.used = off + bytes;
    return g_riem_arena.base + off;
}

#define RIEM_HEAP_POOL_MAX 8u
typedef struct {
    double *slots[RIEM_HEAP_POOL_MAX];
    size_t count;
} RiemHeapPool;

static void riem_heap_pool_cleanup(RiemHeapPool *pool)
{
    if (!pool) return;
    for (size_t i = 0; i < pool->count; i++) free(pool->slots[i]);
    pool->count = 0u;
}

static double *riem_heap_pool_add(RiemHeapPool *pool, size_t bytes)
{
    if (!pool || pool->count >= RIEM_HEAP_POOL_MAX) return NULL;
    double *p = (double *)malloc(bytes);
    if (!p) return NULL;
    pool->slots[pool->count++] = p;
    return p;
}

#define RIEM_HEAP_POOL(name) \
    RiemHeapPool name __attribute__((cleanup(riem_heap_pool_cleanup))) = { { NULL }, 0u }

static double *riem_scratch_take(int from_arena, RiemHeapPool *pool, size_t bytes)
{
    double *p = NULL;
    if (from_arena) p = (double *)riem_arena_take(bytes);
    if (!p) p = riem_heap_pool_add(pool, bytes);
    return p;
}

/* ======================================================================== */
/* Internal Poincare-ball geometry                                           */
/* ======================================================================== */

static int riem_finite_vec(const double *x, size_t d)
{
    for (size_t i = 0; i < d; i++)
        if (!isfinite(x[i])) return 0;
    return 1;
}

static double riem_norm_finite(const double *x, size_t d)
{
    double scale = 0.0;
    for (size_t i = 0; i < d; i++) {
        double a = fabs(x[i]);
        if (a > scale) scale = a;
    }
    if (!(scale > 0.0)) return 0.0;
    if (!isfinite(scale)) return DBL_MAX;
    double s = 0.0;
    for (size_t i = 0; i < d; i++) {
        double t = x[i] / scale;
        s += t * t;
    }
    double nrm = scale * sqrt(s);
    return isfinite(nrm) ? nrm : DBL_MAX;
}

static double riem_clamp_finite(double v)
{
    if (isfinite(v)) return v;
    if (isnan(v)) return 0.0;
    return (v > 0.0) ? DBL_MAX : -DBL_MAX;
}

static int riem_capacity_ok(size_t count, size_t elem_size)
{
    if (count == 0u || elem_size == 0u) return 1;
    return count <= SIZE_MAX / elem_size;
}

static double riem_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return 1.0 - u2 / 3.0 + (2.0 / 15.0) * u2 * u2
                      - (17.0 / 315.0) * u2 * u2 * u2;
    return tanh(u) / u;
}

static double riem_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return 1.0 + u2 / 3.0 + u2 * u2 / 5.0 + u2 * u2 * u2 / 7.0;
    return atanh(u) / u;
}

static double riem_acosh1p(double x)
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
    return acosh(1.0 + x);
}

double wubu_riem_conformal(double c, const double *x, size_t d)
{
    if (!x || d == 0u) return 2.0;
    if (!isfinite(c)) return 2.0;
    double n2 = riem_norm2(x, d);
    double denom = 1.0 - c * n2;
    if (!isfinite(denom)) denom = (denom > 0.0) ? DBL_MAX : 1e-12;
    if (denom < 1e-12) denom = 1e-12;
    double lam = 2.0 / denom;
    return isfinite(lam) ? lam : DBL_MAX;
}

void wubu_riem_project(double c, double *x, size_t d, double margin)
{
    if (!x || d == 0u) return;
    if (!isfinite(c) || c <= 0.0) return;
    if (!riem_finite_vec(x, d)) {
        memset(x, 0, d * sizeof(double));
        return;
    }
    if (!isfinite(margin) || margin < 0.0) margin = 0.0;
    if (margin >= 1.0) margin = 0.999999;
    double sc = sqrt(c);
    if (!(sc > 0.0) || !isfinite(sc)) return;
    double limit = (1.0 - margin) / sc;
    if (!isfinite(limit)) return;
    double nrm = riem_norm_finite(x, d);
    if (nrm > limit && nrm > 0.0) {
        double s = limit / nrm;
        for (size_t b = 0; b < d; b += RIEM_BLOCK) {
            size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
            riem_scale_vec(x + b, x + b, s, n);
        }
    }
}

static void riem_mobius_add(double c, const double *u, const double *v, double *out, size_t d)
{
    double uu = riem_norm2(u, d);
    double vv = riem_norm2(v, d);
    double uv = riem_dot(u, v, d);
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 1.0 / D;
    double aD = A * invD;
    double bD = B * invD;
    riem_lincomb_vec(out, u, aD, v, bD, d);
}

static void riem_exp_zero(double c, const double *v, double *out, size_t d)
{
    if (c <= 0.0) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double nv = sqrt(riem_norm2(v, d));
    if (nv < 1e-15) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double factor = riem_tanh_over_u(sc * nv);
    for (size_t b = 0; b < d; b += RIEM_BLOCK) {
        size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
        riem_scale_vec(v + b, out + b, factor, n);
    }
}

static void riem_log_zero(double c, const double *y, double *out, size_t d)
{
    if (c <= 0.0) {
        memcpy(out, y, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double ny = sqrt(riem_norm2(y, d));
    if (ny < 1e-15) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double arg = sc * ny;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double factor = riem_atanh_over_u(arg);
    for (size_t b = 0; b < d; b += RIEM_BLOCK) {
        size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
        riem_scale_vec(y + b, out + b, factor, n);
    }
}

void wubu_riem_mobius_add(double c, const double *u, const double *v, double *out, size_t d)
{
    if (!u || !v || !out || d == 0u) return;
    if (!riem_finite_vec(u, d) || !riem_finite_vec(v, d)) {
        memcpy(out, u, d * sizeof(double));
        return;
    }
    if (!isfinite(c)) c = 0.0;
    if (c <= 0.0) {
        for (size_t i = 0; i < d; i++) out[i] = riem_clamp_finite(u[i] + v[i]);
        return;
    }
    riem_mobius_add(c, u, v, out, d);
    if (!riem_finite_vec(out, d)) memcpy(out, u, d * sizeof(double));
}

void wubu_riem_exp_map(double c, const double *x, const double *v, double *out, size_t d)
{
    if (!x || !v || !out || d == 0u) return;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(v, d)) {
        memcpy(out, x, d * sizeof(double));
        return;
    }
    if (!isfinite(c)) c = 0.0;
    if (c <= 0.0) {
        for (size_t i = 0; i < d; i++) out[i] = riem_clamp_finite(x[i] + v[i]);
        return;
    }
    double nv = riem_norm_finite(v, d);
    if (nv < 1e-15) {
        memcpy(out, x, d * sizeof(double));
        return;
    }
    if (!riem_capacity_ok(d, sizeof(double))) return;
    double sc = sqrt(c);
    double lam_x = wubu_riem_conformal(c, x, d);
    if (!(sc > 0.0) || !isfinite(sc) || !(lam_x > 0.0) || !isfinite(lam_x)) {
        memcpy(out, x, d * sizeof(double));
        return;
    }
    double u = 0.5 * sc * lam_x * nv;
    double coeff;
    if (!isfinite(u)) {
        coeff = 0.0;
    } else if (u < 1e-3) {
        coeff = 0.5 * lam_x * riem_tanh_over_u(u);
    } else {
        double denom = sc * nv;
        coeff = isfinite(denom) && denom > 0.0 ? tanh(u) / denom : 0.0;
    }
    if (!isfinite(coeff)) coeff = 0.0;
    _Alignas(64) double stack_second[RIEM_STACK_CAP];
    RIEM_ARENA_SCOPE(arena_guard);
    double *second = stack_second;
    int second_heap = 0;
    if (d > RIEM_STACK_CAP) {
        size_t bytes = d * sizeof(double);
        second = NULL;
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            second = (double *)riem_arena_take(bytes);
        }
        if (!second) {
            second = (double *)malloc(bytes);
            second_heap = 1;
        }
        if (!second) return;
    }
    for (size_t b = 0; b < d; b += RIEM_BLOCK) {
        size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
        riem_scale_vec(v + b, second + b, coeff, n);
    }
    riem_mobius_add(c, x, second, out, d);
    if (second_heap) free(second);
    if (!riem_finite_vec(out, d)) memcpy(out, x, d * sizeof(double));
}

void wubu_riem_log_map(double c, const double *x, const double *y, double *out, size_t d)
{
    if (!x || !y || !out || d == 0u) return;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(y, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    if (!isfinite(c)) c = 0.0;
    if (c <= 0.0) {
        for (size_t i = 0; i < d; i++) out[i] = riem_clamp_finite(y[i] - x[i]);
        return;
    }
    if (!riem_capacity_ok(d, sizeof(double))) return;
    _Alignas(64) double stack_buf[2u * RIEM_STACK_CAP];
    RIEM_ARENA_SCOPE(arena_guard);
    double *buf = stack_buf;
    int buf_heap = 0;
    if (d > RIEM_STACK_CAP) {
        if (!riem_capacity_ok(d, 2u * sizeof(double))) return;
        size_t bytes = 2u * d * sizeof(double);
        buf = NULL;
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            buf = (double *)riem_arena_take(bytes);
        }
        if (!buf) {
            buf = (double *)malloc(bytes);
            buf_heap = 1;
        }
        if (!buf) {
            memset(out, 0, d * sizeof(double));
            return;
        }
    }
    double *neg_x = buf;
    double *u = buf + d;
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];
    riem_mobius_add(c, neg_x, y, u, d);
    double nu = riem_norm_finite(u, d);
    double sc = sqrt(c);
    double lam_x = wubu_riem_conformal(c, x, d);
    if (!(sc > 0.0) || !isfinite(sc) || !(lam_x > 0.0) || !isfinite(lam_x)) {
        memset(out, 0, d * sizeof(double));
    } else {
        double arg = sc * nu;
        if (!isfinite(arg) || arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
        double coeff = (2.0 / lam_x) * riem_atanh_over_u(arg);
        if (!isfinite(coeff)) coeff = 0.0;
        for (size_t b = 0; b < d; b += RIEM_BLOCK) {
            size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
            riem_scale_clamp_vec(u + b, out + b, coeff, n);
        }
    }
    if (buf_heap) free(buf);
}

static void riem_gyration(double c, const double *u, const double *v, const double *w,
                          double *out, size_t d)
{
    double uu = riem_norm2(u, d);
    double vv = riem_norm2(v, d);
    double uv = riem_dot(u, v, d);
    double uw = riem_dot(u, w, d);
    double vw = riem_dot(v, w, d);
    double c2 = c * c;
    double A = -c2 * uw * vv + c * vw + 2.0 * c2 * uv * vw;
    double B = -c2 * vw * uu - c * uw;
    double D = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 2.0 / D;
    riem_axpy3_vec(out, w, u, invD * A, v, invD * B, d);
}

void wubu_riem_parallel_transport(double c, const double *x, const double *y,
                                  const double *v, double *out, size_t d)
{
    if (!x || !y || !v || !out || d == 0u) return;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(y, d) || !riem_finite_vec(v, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    if (!isfinite(c)) c = 0.0;
    if (c <= 0.0) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    if (!riem_capacity_ok(d, sizeof(double))) return;
    _Alignas(64) double stack_buf[2u * RIEM_STACK_CAP];
    RIEM_ARENA_SCOPE(arena_guard);
    double *buf = stack_buf;
    int buf_heap = 0;
    if (d > RIEM_STACK_CAP) {
        if (!riem_capacity_ok(d, 2u * sizeof(double))) return;
        size_t bytes = 2u * d * sizeof(double);
        buf = NULL;
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            buf = (double *)riem_arena_take(bytes);
        }
        if (!buf) {
            buf = (double *)malloc(bytes);
            buf_heap = 1;
        }
        if (!buf) {
            memset(out, 0, d * sizeof(double));
            return;
        }
    }
    double *neg_x = buf;
    double *gyr = buf + d;
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];
    riem_gyration(c, y, neg_x, v, gyr, d);
    double lam_x = wubu_riem_conformal(c, x, d);
    double lam_y = wubu_riem_conformal(c, y, d);
    if (!(lam_y > 0.0) || !isfinite(lam_y)) {
        memset(out, 0, d * sizeof(double));
    } else {
        double ratio = lam_x / lam_y;
        if (!isfinite(ratio)) ratio = 0.0;
        for (size_t b = 0; b < d; b += RIEM_BLOCK) {
            size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
            riem_scale_clamp_vec(gyr + b, out + b, ratio, n);
        }
    }
    if (buf_heap) free(buf);
}

double wubu_riem_distance(double c, const double *x, const double *y, size_t d)
{
    if (!x || !y || d == 0u) return 0.0;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(y, d)) return 0.0;
    if (!isfinite(c) || c <= 0.0) {
        double best = 0.0;
        for (size_t i = 0; i < d; i++) {
            double diff = fabs(x[i] - y[i]);
            if (diff > best) best = diff;
        }
        if (!(best > 0.0)) return 0.0;
        double s = 0.0;
        for (size_t i = 0; i < d; i++) {
            double t = (x[i] - y[i]) / best;
            s += t * t;
        }
        double nrm = best * sqrt(s);
        return isfinite(nrm) ? nrm : DBL_MAX;
    }
    double xx = riem_norm2(x, d);
    double yy = riem_norm2(y, d);
    double dsq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double diff = x[i] - y[i];
        dsq += diff * diff;
    }
    double d1 = 1.0 - c * xx;
    double d2 = 1.0 - c * yy;
    if (!isfinite(d1)) d1 = 1e-12;
    if (!isfinite(d2)) d2 = 1e-12;
    if (d1 < 1e-12) d1 = 1e-12;
    if (d2 < 1e-12) d2 = 1e-12;
    double delta = 2.0 * c * dsq / (d1 * d2);
    if (!isfinite(delta)) delta = DBL_MAX;
    double dist = (1.0 / sqrt(c)) * riem_acosh1p(delta);
    return isfinite(dist) ? dist : DBL_MAX;
}

double wubu_riem_tangent_norm(double c, const double *x, const double *v, size_t d)
{
    if (!x || !v || d == 0u) return 0.0;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(v, d)) return 0.0;
    double nv = riem_norm_finite(v, d);
    if (!isfinite(c) || c <= 0.0) return nv;
    double lam = wubu_riem_conformal(c, x, d);
    if (!(lam > 0.0) || !isfinite(lam)) return DBL_MAX;
    double tn = lam * nv;
    return isfinite(tn) ? tn : DBL_MAX;
}

/* Conformal LR factor from WuBuMath wubu_lrsched.c: the scheduled LR is
 * damped by the inverse conformal factor at the current ball coordinate,
 * normalized so the origin (lambda = 2) keeps scale 1:
 *   (lambda(0)/lambda(x))^exponent = (1 - c x^2)^exponent. */
double wubu_riem_conformal_lr_scale(double c, double x, double exponent)
{
    return wubu_riem_conformal_lr_scale_min(c, x, exponent, 0.0);
}

/* Conformal tangent clip from WuBuMath wubu_hclip.c, per coordinate.  The
 * Riemannian gradient of the Euclidean gradient g is g_R = g / lambda^2, so
 * ||g_R||_x = lambda * |g_R| = |g| / lambda.  Clipping g so that norm is
 * <= max_norm yields the same bound at the origin and near the boundary. */
double wubu_riem_clip_tangent_coords(double c, const double *x, double *g,
                                     size_t d, double max_norm)
{
    if (!x || !g || d == 0u) return 0.0;
    if (!isfinite(c) || c <= 0.0) return 0.0;
    if (!isfinite(max_norm) || max_norm <= 0.0) return 0.0;
    double worst = 0.0;
    for (size_t i = 0; i < d; i++) {
        double xi = x[i];
        double gi = g[i];
        if (!isfinite(xi) || !isfinite(gi)) { g[i] = 0.0; continue; }
        g[i] = wubu_riem_clip_tangent_coord_min(c, xi, gi, max_norm, 0.0);
        double t = wubu_riem_conformal_t_min(c, xi, 0.0);
        double rn = fabs(g[i]) / (2.0 / t);
        if (rn > worst) worst = rn;
    }
    return isfinite(worst) ? worst : DBL_MAX;
}

int wubu_riem_einstein_midpoint(double c, const double *const *points,
                                 const double *weights, size_t n_points,
                                 double *out, size_t d)
{
    if (!points || !out || n_points == 0u || d == 0u) return -1;
    _Alignas(64) double stack_k[RIEM_STACK_CAP];
    RIEM_ARENA_SCOPE(arena_guard);
    double *k_acc = stack_k;
    int k_heap = 0;
    if (d > RIEM_STACK_CAP) {
        if (!riem_capacity_ok(d, sizeof(double))) return -1;
        size_t bytes = d * sizeof(double);
        k_acc = NULL;
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            k_acc = (double *)riem_arena_take(bytes);
        }
        if (!k_acc) {
            k_acc = (double *)malloc(bytes);
            k_heap = 1;
        }
        if (!k_acc) return -1;
    }
    memset(k_acc, 0, d * sizeof(double));
    double denom = 0.0;
    for (size_t p = 0; p < n_points; p++) {
        const double *x = points[p];
        if (!x) continue;
        double xx = riem_norm2(x, d);
        double w = weights ? weights[p] : 1.0;
        double pk_scale = 2.0 / (1.0 + c * xx);
        double one_minus = 1.0 - c * xx;
        if (one_minus < 1e-12) one_minus = 1e-12;
        double gamma = (1.0 + c * xx) / one_minus;
        double wg = w * gamma;
        denom += wg;
        for (size_t i = 0; i < d; i++) k_acc[i] += wg * (pk_scale * x[i]);
    }
    if (fabs(denom) < 1e-15) denom = 1e-15;
    double inv_denom = 1.0 / denom;
    for (size_t i = 0; i < d; i++) k_acc[i] *= inv_denom;
    double kk = riem_norm2(k_acc, d);
    double inside = 1.0 - c * kk;
    if (inside < 1e-15) inside = 1e-15;
    double kp_scale = 1.0 / (1.0 + sqrt(inside));
    for (size_t i = 0; i < d; i++) out[i] = kp_scale * k_acc[i];
    wubu_riem_project(c, out, d, 1e-12);
    if (k_heap) free(k_acc);
    for (size_t i = 0; i < d; i++) {
        if (!isfinite(out[i])) return -1;
    }
    return 0;
}

/* ======================================================================== */
/* Riemannian AdamW (W2500-2600 .. W2500-2605)                              */
/* ======================================================================== */

void wubu_riem_adam_cfg_default(WuBuRiemAdamCfg *cfg)
{
    if (!cfg) return;
    cfg->beta1 = 0.9;
    cfg->beta2 = 0.999;
    cfg->eps = 1e-8;
    cfg->weight_decay = 0.01;
    cfg->max_tangent_norm = 1.0;
    cfg->ball_margin = 1e-3;
    cfg->use_amsgrad = 0;
}

int wubu_riem_adam_init(WuBuRiemAdam *st, const WuBuRiemAdamCfg *cfg, size_t dim)
{
    if (!st || !cfg || dim == 0u) return -1;
    if (!riem_capacity_ok(dim, sizeof(double))) return -1;
    if (!isfinite(cfg->beta1) || cfg->beta1 < 0.0 || cfg->beta1 >= 1.0) return -1;
    if (!isfinite(cfg->beta2) || cfg->beta2 < 0.0 || cfg->beta2 >= 1.0) return -1;
    if (!isfinite(cfg->eps) || !(cfg->eps > 0.0)) return -1;
    if (!isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0) return -1;
    if (!isfinite(cfg->max_tangent_norm)) return -1;
    if (!isfinite(cfg->ball_margin) || cfg->ball_margin < 0.0 ||
        cfg->ball_margin >= 1.0) return -1;
    memset(st, 0, sizeof(*st));
    st->dim = dim;
    st->beta1 = cfg->beta1;
    st->beta2 = cfg->beta2;
    st->eps = cfg->eps;
    st->weight_decay = cfg->weight_decay;
    st->max_tangent_norm = cfg->max_tangent_norm;
    st->ball_margin = cfg->ball_margin;
    st->use_amsgrad = cfg->use_amsgrad;
    st->m = (double *)calloc(dim, sizeof(double));
    st->v_root = (double *)calloc(dim, sizeof(double));
    st->v_max = (double *)calloc(dim, sizeof(double));
    if (!st->m || !st->v_root || !st->v_max) {
        wubu_riem_adam_destroy(st);
        return -2;
    }
    return 0;
}

void wubu_riem_adam_destroy(WuBuRiemAdam *st)
{
    if (!st) return;
    free(st->m);
    free(st->v_root);
    free(st->v_max);
    memset(st, 0, sizeof(*st));
}

/* Metric-aware geodesic decay with exact projection back into the ball.
 * Uses 64-byte-aligned bounded arena scratch (no per-call heap allocation). */
void wubu_riem_decoupled_weight_decay(double c, double *x, size_t d, double lr, double wd)
{
    if (!x || d == 0u || !isfinite(c) || c <= 0.0) return;
    if (!isfinite(lr) || lr <= 0.0 || !isfinite(wd) || wd <= 0.0) return;
    if (!riem_finite_vec(x, d)) {
        memset(x, 0, d * sizeof(double));
        return;
    }
    if (!riem_capacity_ok(d, sizeof(double))) return;
    double keep = 1.0 - lr * wd;
    if (!(keep > 0.0) || !isfinite(keep)) keep = 0.0;
    if (keep > 1.0) keep = 1.0;
    _Alignas(64) double stack_v[RIEM_STACK_CAP];
    RIEM_ARENA_SCOPE(arena_guard);
    double *v = stack_v;
    int v_heap = 0;
    if (d > RIEM_STACK_CAP) {
        size_t bytes = d * sizeof(double);
        v = NULL;
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            v = (double *)riem_arena_take(bytes);
        }
        if (!v) {
            v = (double *)malloc(bytes);
            v_heap = 1;
        }
        if (!v) return;
    }
    riem_log_zero(c, x, v, d);
    for (size_t b = 0; b < d; b += RIEM_BLOCK) {
        size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
        riem_scale_clamp_vec(v + b, v + b, keep, n);
    }
    riem_exp_zero(c, v, x, d);
    double margin = (c > 0.0) ? 1e-6 : 0.0;
    wubu_riem_project(c, x, d, margin);
    if (!riem_finite_vec(x, d)) memset(x, 0, d * sizeof(double));
    if (v_heap) free(v);
}

/* Blocked AVX2/AVX-512 reduction with scalar oracle for the conformal
 * Riemannian gradient; conformal scaling uses aligned bounded scratch. */
double wubu_riem_riemannian_grad(double c, const double *x, const double *euc_grad,
                                 double *g_riem, size_t d)
{
    if (!x || !euc_grad || !g_riem || d == 0u) return 0.0;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(euc_grad, d)) {
        memset(g_riem, 0, d * sizeof(double));
        return 0.0;
    }
    double lam = wubu_riem_conformal(c, x, d);
    if (!(lam > 0.0) || !isfinite(lam)) {
        for (size_t i = 0; i < d; i++) g_riem[i] = riem_clamp_finite(euc_grad[i]);
        return wubu_riem_tangent_norm(c, x, g_riem, d);
    }
    double inv_lam2 = 1.0 / (lam * lam);
    if (!isfinite(inv_lam2)) inv_lam2 = DBL_MIN;
    for (size_t b = 0; b < d; b += RIEM_BLOCK) {
        size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
        riem_scale_vec(euc_grad + b, g_riem + b, inv_lam2, n);
    }
    double n2 = riem_blocked_norm2(g_riem, d);
    if (!isfinite(n2)) {
        for (size_t i = 0; i < d; i++) g_riem[i] = riem_clamp_finite(g_riem[i]);
        n2 = riem_blocked_norm2(g_riem, d);
    }
    double gn = sqrt(n2);
    double tn = lam * gn;
    return isfinite(tn) ? tn : DBL_MAX;
}

/* Single-pass metric-aware tangent clip: exact conformal scaling with blocked
 * AVX2/AVX-512 norm reduction and scalar oracle fallback. */
double wubu_riem_clip_tangent(double c, const double *x, double *g_riem,
                              size_t d, double max_norm)
{
    if (!x || !g_riem || d == 0u) return 0.0;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(g_riem, d)) {
        memset(g_riem, 0, d * sizeof(double));
        return 0.0;
    }
    double g2 = riem_blocked_norm2(g_riem, d);
    double nrm = sqrt(g2);
    if (!isfinite(nrm)) nrm = riem_norm_finite(g_riem, d);
    if (!(nrm > 0.0)) return 0.0;
    double lam = wubu_riem_conformal(c, x, d);
    if (!(lam > 0.0) || !isfinite(lam)) lam = 1.0;
    double tn = lam * nrm;
    if (!isfinite(tn)) tn = DBL_MAX;
    if (isfinite(max_norm) && max_norm > 0.0 && tn > max_norm) {
        double s = max_norm / tn;
        for (size_t b = 0; b < d; b += RIEM_BLOCK) {
            size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
            riem_scale_vec(g_riem + b, g_riem + b, s, n);
        }
        return max_norm;
    }
    return tn;
}

/* Curvature rebind: exact conformal parallel transport of first/second moments
 * across nested balls, with range/type guards and no allocation. */
int wubu_riem_adam_rebind_curvature(WuBuRiemAdam *st, double c_new)
{
    if (!st || !isfinite(c_new) || !(c_new > 0.0)) return -1;
    if (st->dim == 0u || !st->m || !st->v_root || !st->v_max) return -1;
    if (!riem_capacity_ok(st->dim, sizeof(double))) return -1;
    if (!isfinite(st->beta1) || !isfinite(st->beta2) || !isfinite(st->eps)) return -1;
    if (!riem_finite_vec(st->m, st->dim) ||
        !riem_finite_vec(st->v_root, st->dim) ||
        !riem_finite_vec(st->v_max, st->dim)) return -3;
    if (!(st->c_prev > 0.0) || !isfinite(st->c_prev)) {
        st->c_prev = c_new;
        return 0;
    }
    if (fabs(c_new - st->c_prev) <= 1e-15 * (c_new > st->c_prev ? c_new : st->c_prev)) {
        st->c_prev = c_new;
        return 0;
    }
    /* Exact conformal frame transport between nested ball curvatures. */
    double factor = sqrt(st->c_prev / c_new);
    if (!isfinite(factor)) return -3;
    double factor2 = factor * factor;
    if (!isfinite(factor2)) return -3;
    for (size_t i = 0; i < st->dim; i++) {
        st->m[i] = riem_clamp_finite(st->m[i] * factor);
        st->v_root[i] = riem_clamp_finite(st->v_root[i] * factor);
        st->v_max[i] = riem_clamp_finite(st->v_max[i] * factor2);
    }
    st->c_prev = c_new;
    return 0;
}

/* Fused Adam moment/payload update.  Scalar oracle + AVX2/AVX-512 kernels. */
static void riem_adam_apply_index(size_t i, const double *g, double *m,
                                  double *v_root, double *v_max, double *v_new,
                                  double *v_pre, double *step, double beta1,
                                  double beta2, double eps, double bc1, double bc2,
                                  double lr, int use_amsgrad)
{
    double gi = g[i];
    double old_root = v_root[i];
    double sign = (old_root < 0.0) ? -1.0 : 1.0;
    double v = beta2 * old_root * old_root + (1.0 - beta2) * gi * gi;
    if (!isfinite(v) || v < 0.0) v = isfinite(v) ? 0.0 : DBL_MAX;
    m[i] = riem_clamp_finite(beta1 * m[i] + (1.0 - beta1) * gi);
    v_root[i] = sign * sqrt(v);
    if (!isfinite(v_root[i])) v_root[i] = sign * sqrt(DBL_MAX);
    if (use_amsgrad) {
        if (v > v_max[i]) v_max[i] = v;
        v_new[i] = v_max[i];
    } else {
        v_new[i] = v;
    }
    v_pre[i] = v_root[i];
    double mhat = m[i] / bc1;
    double denom = sqrt(v_new[i] / bc2) + eps;
    if (!(denom > 0.0) || !isfinite(denom)) denom = DBL_EPSILON;
    double si = -lr * mhat / denom;
    step[i] = riem_clamp_finite(si);
}

static void riem_adam_apply_scalar(const double *g, double *m, double *v_root,
                                   double *v_max, double *v_new, double *v_pre,
                                   double *step, size_t d, double beta1, double beta2,
                                   double eps, double bc1, double bc2, double lr,
                                   int use_amsgrad)
{
    for (size_t i = 0; i < d; i++)
        riem_adam_apply_index(i, g, m, v_root, v_max, v_new, v_pre, step, beta1,
                             beta2, eps, bc1, bc2, lr, use_amsgrad);
}

#if RIEM_X86_DISPATCH
__attribute__((target("avx2,fma")))
static void riem_adam_apply_avx2(const double *g, double *m, double *v_root,
                                 double *v_max, double *v_new, double *v_pre,
                                 double *step, size_t d, double beta1, double beta2,
                                 double eps, double bc1, double bc2, double lr,
                                 int use_amsgrad)
{
    __m256d vb1 = _mm256_set1_pd(beta1);
    __m256d omb1 = _mm256_set1_pd(1.0 - beta1);
    __m256d vb2 = _mm256_set1_pd(beta2);
    __m256d omb2 = _mm256_set1_pd(1.0 - beta2);
    __m256d vz = _mm256_setzero_pd();
    __m256d vone = _mm256_set1_pd(1.0);
    __m256d vneg1 = _mm256_set1_pd(-1.0);
    __m256d vmaxd = _mm256_set1_pd(DBL_MAX);
    __m256d vnegd = _mm256_set1_pd(-DBL_MAX);
    __m256d vbc1 = _mm256_set1_pd(bc1);
    __m256d vbc2 = _mm256_set1_pd(bc2);
    __m256d veps = _mm256_set1_pd(eps);
    __m256d vneglr = _mm256_set1_pd(-lr);
    size_t i = 0;
    for (; i + 3u < d; i += 4u) {
        __m256d gv = _mm256_loadu_pd(g + i);
        __m256d mv = _mm256_loadu_pd(m + i);
        __m256d ov = _mm256_loadu_pd(v_root + i);
        __m256d v = _mm256_add_pd(_mm256_mul_pd(vb2, _mm256_mul_pd(ov, ov)),
                                  _mm256_mul_pd(omb2, _mm256_mul_pd(gv, gv)));
        v = _mm256_min_pd(_mm256_max_pd(v, vz), vmaxd);
        __m256d nm = _mm256_add_pd(_mm256_mul_pd(vb1, mv), _mm256_mul_pd(omb1, gv));
        nm = _mm256_min_pd(_mm256_max_pd(nm, vnegd), vmaxd);
        __m256d lt = _mm256_cmp_pd(ov, vz, _CMP_LT_OQ);
        __m256d sgn = _mm256_blendv_pd(vone, vneg1, lt);
        __m256d sroot = _mm256_mul_pd(sgn, _mm256_sqrt_pd(v));
        _mm256_storeu_pd(m + i, nm);
        _mm256_storeu_pd(v_root + i, sroot);
        _mm256_storeu_pd(v_pre + i, sroot);
        __m256d vuse = v;
        if (use_amsgrad) {
            __m256d vm = _mm256_loadu_pd(v_max + i);
            vuse = _mm256_max_pd(vm, v);
            _mm256_storeu_pd(v_max + i, vuse);
        }
        _mm256_storeu_pd(v_new + i, vuse);
        __m256d mhat = _mm256_div_pd(nm, vbc1);
        __m256d den = _mm256_add_pd(_mm256_sqrt_pd(_mm256_div_pd(vuse, vbc2)), veps);
        __m256d si = _mm256_div_pd(_mm256_mul_pd(vneglr, mhat), den);
        si = _mm256_min_pd(_mm256_max_pd(si, vnegd), vmaxd);
        _mm256_storeu_pd(step + i, si);
    }
    for (; i < d; i++)
        riem_adam_apply_index(i, g, m, v_root, v_max, v_new, v_pre, step, beta1,
                             beta2, eps, bc1, bc2, lr, use_amsgrad);
}

__attribute__((target("avx512f,fma")))
static void riem_adam_apply_avx512(const double *g, double *m, double *v_root,
                                   double *v_max, double *v_new, double *v_pre,
                                   double *step, size_t d, double beta1, double beta2,
                                   double eps, double bc1, double bc2, double lr,
                                   int use_amsgrad)
{
    __m512d vb1 = _mm512_set1_pd(beta1);
    __m512d omb1 = _mm512_set1_pd(1.0 - beta1);
    __m512d vb2 = _mm512_set1_pd(beta2);
    __m512d omb2 = _mm512_set1_pd(1.0 - beta2);
    __m512d vz = _mm512_setzero_pd();
    __m512d vone = _mm512_set1_pd(1.0);
    __m512d vneg1 = _mm512_set1_pd(-1.0);
    __m512d vmaxd = _mm512_set1_pd(DBL_MAX);
    __m512d vnegd = _mm512_set1_pd(-DBL_MAX);
    __m512d vbc1 = _mm512_set1_pd(bc1);
    __m512d vbc2 = _mm512_set1_pd(bc2);
    __m512d veps = _mm512_set1_pd(eps);
    __m512d vneglr = _mm512_set1_pd(-lr);
    size_t i = 0;
    for (; i + 7u < d; i += 8u) {
        __m512d gv = _mm512_loadu_pd(g + i);
        __m512d mv = _mm512_loadu_pd(m + i);
        __m512d ov = _mm512_loadu_pd(v_root + i);
        __m512d v = _mm512_add_pd(_mm512_mul_pd(vb2, _mm512_mul_pd(ov, ov)),
                                  _mm512_mul_pd(omb2, _mm512_mul_pd(gv, gv)));
        v = _mm512_min_pd(_mm512_max_pd(v, vz), vmaxd);
        __m512d nm = _mm512_add_pd(_mm512_mul_pd(vb1, mv), _mm512_mul_pd(omb1, gv));
        nm = _mm512_min_pd(_mm512_max_pd(nm, vnegd), vmaxd);
        __mmask8 lt = _mm512_cmp_pd_mask(ov, vz, _CMP_LT_OQ);
        __m512d sgn = _mm512_mask_blend_pd(lt, vone, vneg1);
        __m512d sroot = _mm512_mul_pd(sgn, _mm512_sqrt_pd(v));
        _mm512_storeu_pd(m + i, nm);
        _mm512_storeu_pd(v_root + i, sroot);
        _mm512_storeu_pd(v_pre + i, sroot);
        __m512d vuse = v;
        if (use_amsgrad) {
            __m512d vm = _mm512_loadu_pd(v_max + i);
            vuse = _mm512_max_pd(vm, v);
            _mm512_storeu_pd(v_max + i, vuse);
        }
        _mm512_storeu_pd(v_new + i, vuse);
        __m512d mhat = _mm512_div_pd(nm, vbc1);
        __m512d den = _mm512_add_pd(_mm512_sqrt_pd(_mm512_div_pd(vuse, vbc2)), veps);
        __m512d si = _mm512_div_pd(_mm512_mul_pd(vneglr, mhat), den);
        si = _mm512_min_pd(_mm512_max_pd(si, vnegd), vmaxd);
        _mm512_storeu_pd(step + i, si);
    }
    for (; i < d; i++)
        riem_adam_apply_index(i, g, m, v_root, v_max, v_new, v_pre, step, beta1,
                             beta2, eps, bc1, bc2, lr, use_amsgrad);
}
#endif

static void riem_adam_apply(const double *g, double *m, double *v_root,
                            double *v_max, double *v_new, double *v_pre,
                            double *step, size_t d, double beta1, double beta2,
                            double eps, double bc1, double bc2, double lr,
                            int use_amsgrad)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && d >= 8u) {
        riem_adam_apply_avx512(g, m, v_root, v_max, v_new, v_pre, step, d,
                               beta1, beta2, eps, bc1, bc2, lr, use_amsgrad);
        return;
    }
    if (lvl >= RIEM_ISA_AVX2 && d >= 4u) {
        riem_adam_apply_avx2(g, m, v_root, v_max, v_new, v_pre, step, d,
                             beta1, beta2, eps, bc1, bc2, lr, use_amsgrad);
        return;
    }
#endif
    (void)lvl;
    riem_adam_apply_scalar(g, m, v_root, v_max, v_new, v_pre, step, d,
                           beta1, beta2, eps, bc1, bc2, lr, use_amsgrad);
}

/* Hot path: fused AVX2/AVX-512 moment kernel with scalar oracle, blocked
 * reductions and 64-byte-aligned bounded scratch (no per-step heap allocation). */
int wubu_riem_adam_step(WuBuRiemAdam *st, double c, double *x,
                        const double *euc_grad, double lr)
{
    RIEM_ARENA_SCOPE(arena_guard);
    if (!st || !x || !euc_grad || !isfinite(lr) || !(lr > 0.0)) return -1;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    size_t d = st->dim;
    if (d == 0u || !st->m || !st->v_root || !st->v_max) return -1;
    if (!riem_capacity_ok(d, sizeof(double))) return -1;
    if (!isfinite(st->beta1) || !isfinite(st->beta2) || !isfinite(st->eps) ||
        !isfinite(st->weight_decay) || !isfinite(st->max_tangent_norm) ||
        !isfinite(st->ball_margin)) return -1;
    if (st->beta1 < 0.0 || st->beta1 >= 1.0 ||
        st->beta2 < 0.0 || st->beta2 >= 1.0) return -1;
    if (!(st->eps > 0.0)) return -1;
    if (!riem_finite_vec(x, d) || !riem_finite_vec(euc_grad, d)) return -3;
    if (!riem_finite_vec(st->m, d) || !riem_finite_vec(st->v_root, d) ||
        !riem_finite_vec(st->v_max, d)) return -3;

    if (st->c_prev <= 0.0 || !isfinite(st->c_prev)) {
        st->c_prev = c;
    } else if (fabs(c - st->c_prev) > 1e-15 * (c > st->c_prev ? c : st->c_prev)) {
        int rc = wubu_riem_adam_rebind_curvature(st, c);
        if (rc != 0) return rc;
    }

    _Alignas(64) double stack_old[RIEM_STACK_CAP], stack_gr[RIEM_STACK_CAP];
    _Alignas(64) double stack_step[RIEM_STACK_CAP], stack_mnew[RIEM_STACK_CAP];
    _Alignas(64) double stack_vnew[RIEM_STACK_CAP], stack_xnew[RIEM_STACK_CAP];
    _Alignas(64) double stack_vpre[RIEM_STACK_CAP];
    const int on_stack = (d <= RIEM_STACK_CAP);
    double *buf = NULL;
    int buf_heap = 0;
    double *x_old, *g_riem, *step, *m_new, *v_new, *x_new, *v_pre;
    if (on_stack) {
        x_old = stack_old;
        g_riem = stack_gr;
        step = stack_step;
        m_new = stack_mnew;
        v_new = stack_vnew;
        x_new = stack_xnew;
        v_pre = stack_vpre;
    } else {
        if (!riem_capacity_ok(d, 9u * sizeof(double))) return -1;
        size_t bytes = 9u * d * sizeof(double);
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            buf = (double *)riem_arena_take(7u * d * sizeof(double));
        }
        if (!buf) {
            buf = (double *)malloc(7u * d * sizeof(double));
            buf_heap = 1;
        }
        if (!buf) return -2;
        x_old = buf;
        g_riem = x_old + d;
        step = g_riem + d;
        m_new = step + d;
        v_new = m_new + d;
        x_new = v_new + d;
        v_pre = x_new + d;
    }

    memcpy(x_old, x, d * sizeof(double));
    double margin = st->ball_margin;
    if (!(margin > 0.0)) margin = DBL_EPSILON;
    wubu_riem_project(c, x_old, d, margin);
    if (!riem_finite_vec(x_old, d)) {
        if (buf_heap) free(buf);
        return -3;
    }

    if (st->weight_decay > 0.0) {
        wubu_riem_decoupled_weight_decay(c, x_old, d, lr, st->weight_decay);
        if (!riem_finite_vec(x_old, d)) {
            if (buf_heap) free(buf);
            return -3;
        }
    }
    (void)wubu_riem_riemannian_grad(c, x_old, euc_grad, g_riem, d);
    (void)wubu_riem_clip_tangent(c, x_old, g_riem, d, st->max_tangent_norm);

    st->t++;
    double bc1 = 1.0 - pow(st->beta1, (double)st->t);
    double bc2 = 1.0 - pow(st->beta2, (double)st->t);
    if (!(bc1 > 1e-12) || !isfinite(bc1)) bc1 = 1e-12;
    if (!(bc2 > 1e-12) || !isfinite(bc2)) bc2 = 1e-12;

    riem_adam_apply(g_riem, st->m, st->v_root, st->v_max, v_new, v_pre, step, d,
                    st->beta1, st->beta2, st->eps, bc1, bc2, lr, st->use_amsgrad);
    (void)wubu_riem_clip_tangent(c, x_old, step, d, st->max_tangent_norm);

    wubu_riem_exp_map(c, x_old, step, x_new, d);
    wubu_riem_project(c, x_new, d, margin);
    if (!riem_finite_vec(x_new, d)) {
        if (buf_heap) free(buf);
        return -3;
    }

    wubu_riem_parallel_transport(c, x_old, x_new, st->m, m_new, d);
    wubu_riem_parallel_transport(c, x_old, x_new, v_pre, v_new, d);
    if (st->use_amsgrad) {
        for (size_t i = 0; i < d; i++) {
            double vm = st->v_max[i];
            if (!(vm > 0.0) || !isfinite(vm)) {
                step[i] = 0.0;
            } else {
                double root = sqrt(vm);
                step[i] = (v_pre[i] < 0.0) ? -root : root;
            }
        }
        wubu_riem_parallel_transport(c, x_old, x_new, step, v_pre, d);
        for (size_t i = 0; i < d; i++)
            st->v_max[i] = riem_clamp_finite(v_pre[i] * v_pre[i]);
    }
    if (!riem_finite_vec(m_new, d) || !riem_finite_vec(v_new, d) ||
        !riem_finite_vec(st->v_max, d)) {
        if (buf_heap) free(buf);
        return -3;
    }
    memcpy(x, x_new, d * sizeof(double));
    memcpy(st->m, m_new, d * sizeof(double));
    memcpy(st->v_root, v_new, d * sizeof(double));
    st->c_prev = c;
    if (buf_heap) free(buf);
    return 0;
}

/* Row-wise full-vector Riemannian AdamW for vocabulary embedding / readout
 * tables. Each of n_rows rows is treated as one point of B_c^dim. The update
 * applies decoupled geodesic weight decay, maps the Euclidean gradient into
 * T_x B_c^dim, updates the moments there, retracts along the exp map, then
 * parallel transports both moments to the new point. The caller's parameter
 * and moment tables are float so existing checkpoint files round-trip the
 * optimizer state with no extra metadata. */
int wubu_riem_adamw_rows_step(double c, float *rows, float *m_state,
                              float *v_state, const double *grad,
                              size_t n_rows, size_t dim, double lr,
                              double inv_bc1, double inv_bc2,
                              double clip_scale,
                              const WuBuRiemAdamWRowsCfg *cfg)
{
    if (!rows || !m_state || !v_state || !grad || !cfg) return -1;
    if (n_rows == 0u || dim == 0u) return 0;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (!isfinite(lr) || !(lr > 0.0)) return -1;
    if (!isfinite(cfg->beta1) || !isfinite(cfg->beta2) || !(cfg->eps > 0.0)) return -1;
    if (cfg->beta1 < 0.0 || cfg->beta1 >= 1.0 ||
        cfg->beta2 < 0.0 || cfg->beta2 >= 1.0) return -1;
    if (!isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0) return -1;
    if (!isfinite(clip_scale)) clip_scale = 1.0;
    if (!isfinite(inv_bc1) || !(inv_bc1 > 0.0)) inv_bc1 = 1.0;
    if (!isfinite(inv_bc2) || !(inv_bc2 > 0.0)) inv_bc2 = 1.0;
    double margin = cfg->ball_margin;
    if (!isfinite(margin) || !(margin > 0.0)) margin = DBL_EPSILON;
    const double max_tn = (isfinite(cfg->max_tangent_norm) &&
                           cfg->max_tangent_norm > 0.0) ? cfg->max_tangent_norm : 0.0;
    const double lr_exp = (isfinite(cfg->lr_exp) && cfg->lr_exp > 0.0) ? cfg->lr_exp : 0.0;
    const double lr_floor = (isfinite(cfg->lr_floor) && cfg->lr_floor > 0.0) ? cfg->lr_floor : 0.0;
    const double beta1 = cfg->beta1, beta2 = cfg->beta2;
    const double om1 = 1.0 - beta1, om2 = 1.0 - beta2;
    const double eps = cfg->eps;
    const double wd = cfg->weight_decay;
    const size_t nbuf = 12u;
    if (!riem_capacity_ok(dim, nbuf * sizeof(double))) return -1;
    _Alignas(64) double stack_buf[12u * RIEM_STACK_CAP];
    int heap_buf = 0;
    double *buf = stack_buf;
    if (dim > RIEM_STACK_CAP) {
        buf = (double *)malloc(nbuf * dim * sizeof(double));
        if (!buf) return -2;
        heap_buf = 1;
    }
    double *x      = buf;
    double *xt     = x + dim;
    double *g_euc  = xt + dim;
    double *g_riem = g_euc + dim;
    double *m      = g_riem + dim;
    double *v      = m + dim;
    double *m_new  = v + dim;
    double *v_new  = m_new + dim;
    double *step   = v_new + dim;
    double *m_t    = step + dim;
    double *v_t    = m_t + dim;
    double *x_new  = v_t + dim;

    for (size_t r = 0; r < n_rows; r++) {
        const size_t base = r * dim;
        int bad = 0;
        for (size_t i = 0; i < dim; i++) {
            double xv = (double)rows[base + i];
            double mv = (double)m_state[base + i];
            double vv = (double)v_state[base + i];
            double gv = (double)grad[base + i] * clip_scale;
            if (!isfinite(xv) || !isfinite(mv) || !isfinite(vv) || !isfinite(gv))
                bad = 1;
            x[i] = xv; m[i] = mv; v[i] = vv; g_euc[i] = gv;
        }
        if (bad) {
            for (size_t i = 0; i < dim; i++) {
                rows[base + i] = 0.0f;
                m_state[base + i] = 0.0f;
                v_state[base + i] = 0.0f;
            }
            continue;
        }
        wubu_riem_project(c, x, dim, margin);
        double lr_row = lr;
        if (lr_exp > 0.0) {
            double nx2 = 0.0;
            for (size_t i = 0; i < dim; i++) nx2 += x[i] * x[i];
            lr_row *= wubu_riem_conformal_lr_scale_min(c, sqrt(nx2), lr_exp, lr_floor);
        }
        if (wd > 0.0) {
            memcpy(xt, x, dim * sizeof(double));
            wubu_riem_decoupled_weight_decay(c, xt, dim, lr, wd);
            wubu_riem_parallel_transport(c, x, xt, m, m_t, dim);
            wubu_riem_parallel_transport(c, x, xt, v, v_t, dim);
        } else {
            memcpy(xt, x, dim * sizeof(double));
            memcpy(m_t, m, dim * sizeof(double));
            memcpy(v_t, v, dim * sizeof(double));
        }
        (void)wubu_riem_riemannian_grad(c, xt, g_euc, g_riem, dim);
        if (max_tn > 0.0) (void)wubu_riem_clip_tangent(c, xt, g_riem, dim, max_tn);
        double max_v = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double gi = g_riem[i];
            double mi = beta1 * m_t[i] + om1 * gi;
            double vi = beta2 * v_t[i] + om2 * gi * gi;
            if (!isfinite(vi) || vi < 0.0) vi = 0.0;
            m_new[i] = mi;
            v_new[i] = vi;
            if (vi > max_v) max_v = vi;
        }
        (void)max_v;
        for (size_t i = 0; i < dim; i++) {
            double vh = v_new[i] * inv_bc2;
            if (!(vh > 0.0)) vh = 0.0;
            double denom = sqrt(vh) + eps;
            double u = -lr_row * (m_new[i] * inv_bc1) / denom;
            step[i] = isfinite(u) ? u : 0.0;
        }
        if (max_tn > 0.0) (void)wubu_riem_clip_tangent(c, xt, step, dim, max_tn);
        wubu_riem_exp_map(c, xt, step, x_new, dim);
        wubu_riem_project(c, x_new, dim, margin);
        wubu_riem_parallel_transport(c, xt, x_new, m_new, m_t, dim);
        wubu_riem_parallel_transport(c, xt, x_new, v_new, v_t, dim);
        int row_bad = 0;
        for (size_t i = 0; i < dim; i++) {
            if (!isfinite(x_new[i]) || !isfinite(m_t[i]) || !isfinite(v_t[i]))
                row_bad = 1;
        }
        if (row_bad) {
            for (size_t i = 0; i < dim; i++) {
                rows[base + i] = 0.0f;
                m_state[base + i] = 0.0f;
                v_state[base + i] = 0.0f;
            }
            continue;
        }
        for (size_t i = 0; i < dim; i++) {
            rows[base + i] = (float)x_new[i];
            m_state[base + i] = (float)m_t[i];
            v_state[base + i] = (float)v_t[i];
        }
    }
    if (heap_buf) free(buf);
    return 0;
}

/* Riemannian SGD with momentum on a table of ball points. This is the
 * row-wise port of the WuBuMath src/train/wubu_riemannian_sgd.c
 * wubu_sgd_step_hyperbolic step: project the point into B_c^dim, clip the
 * Euclidean gradient, add weight decay, convert to the Riemannian gradient
 * g_R = g_E / lambda(x)^2, accumulate momentum in the tangent space, scale by
 * -lr, retract with Mobius addition and re-project. The momentum buffer is the
 * caller's float table (same layout as the rows) so checkpoint serialization
 * round-trips it with no extra metadata. */
int wubu_riem_sgd_rows_step(double c, float *rows, float *momentum_state,
                            const double *grad, size_t n_rows, size_t dim,
                            double lr, double clip_scale,
                            const WuBuRiemSgdRowsCfg *cfg)
{
    if (!rows || !momentum_state || !grad || !cfg) return -1;
    if (n_rows == 0u || dim == 0u) return 0;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (!isfinite(lr) || !(lr > 0.0)) return -1;
    if (!isfinite(cfg->momentum) || cfg->momentum < 0.0 || cfg->momentum >= 1.0)
        return -1;
    if (!isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0) return -1;
    if (!isfinite(cfg->max_grad_norm) || cfg->max_grad_norm < 0.0) return -1;
    if (!isfinite(clip_scale)) clip_scale = 1.0;
    double margin = cfg->ball_margin;
    if (!isfinite(margin) || !(margin > 0.0)) margin = DBL_EPSILON;
    const double mom = cfg->momentum;
    const double wd = cfg->weight_decay;
    const double max_gn = cfg->max_grad_norm;
    const size_t nbuf = 6u;
    if (!riem_capacity_ok(dim, nbuf * sizeof(double))) return -1;
    _Alignas(64) double stack_buf[6u * RIEM_STACK_CAP];
    int heap_buf = 0;
    double *buf = stack_buf;
    if (dim > RIEM_STACK_CAP) {
        buf = (double *)malloc(nbuf * dim * sizeof(double));
        if (!buf) return -2;
        heap_buf = 1;
    }
    double *x      = buf;
    double *g      = x + dim;
    double *m      = g + dim;
    double *g_riem = m + dim;
    double *step   = g_riem + dim;
    double *x_new  = step + dim;

    for (size_t r = 0; r < n_rows; r++) {
        const size_t base = r * dim;
        int bad = 0;
        for (size_t i = 0; i < dim; i++) {
            double xv = (double)rows[base + i];
            double mv = (double)momentum_state[base + i];
            double gv = (double)grad[base + i] * clip_scale;
            if (!isfinite(xv) || !isfinite(mv) || !isfinite(gv)) bad = 1;
            x[i] = xv;
            m[i] = mv;
            g[i] = gv;
        }
        if (bad) {
            for (size_t i = 0; i < dim; i++) {
                rows[base + i] = 0.0f;
                momentum_state[base + i] = 0.0f;
            }
            continue;
        }
        wubu_riem_project(c, x, dim, margin);
        if (max_gn > 0.0) {
            double n2 = riem_norm2(g, dim);
            double nrm = sqrt(n2);
            if (!isfinite(nrm)) nrm = 0.0;
            if (nrm > max_gn && nrm > 0.0) {
                double s = max_gn / nrm;
                for (size_t i = 0; i < dim; i++) g[i] *= s;
            }
        }
        if (wd > 0.0) {
            for (size_t i = 0; i < dim; i++) g[i] += wd * x[i];
        }
        (void)wubu_riem_riemannian_grad(c, x, g, g_riem, dim);
        int row_bad = !riem_finite_vec(g_riem, dim);
        for (size_t i = 0; i < dim && !row_bad; i++) {
            double mi = mom * m[i] + g_riem[i];
            if (!isfinite(mi)) { row_bad = 1; break; }
            m[i] = mi;
        }
        if (row_bad) {
            for (size_t i = 0; i < dim; i++) {
                rows[base + i] = 0.0f;
                momentum_state[base + i] = 0.0f;
            }
            continue;
        }
        for (size_t i = 0; i < dim; i++) {
            double u = -lr * m[i];
            step[i] = isfinite(u) ? u : 0.0;
        }
        wubu_riem_mobius_add(c, x, step, x_new, dim);
        wubu_riem_project(c, x_new, dim, margin);
        if (!riem_finite_vec(x_new, dim)) {
            for (size_t i = 0; i < dim; i++) {
                rows[base + i] = 0.0f;
                momentum_state[base + i] = 0.0f;
            }
            continue;
        }
        for (size_t i = 0; i < dim; i++) {
            rows[base + i] = (float)x_new[i];
            momentum_state[base + i] = (float)m[i];
        }
    }
    if (heap_buf) free(buf);
    return 0;
}

const char *wubu_ball_optimizer_name(uint32_t opt)
{
    return (opt == (uint32_t)WUBU_BALL_OPT_RSGD) ? "rsgd" : "adamw";
}

int wubu_ball_optimizer_parse(const char *name, uint32_t *out)
{
    if (!name || !out) return -1;
    if (strcmp(name, "rsgd") == 0) {
        *out = (uint32_t)WUBU_BALL_OPT_RSGD;
        return 0;
    }
    if (strcmp(name, "adamw") == 0) {
        *out = (uint32_t)WUBU_BALL_OPT_ADAMW;
        return 0;
    }
    return -1;
}

/* ======================================================================== */
/* Riemannian Muon + Newton-Schulz (W2500-2606 .. W2500-2610)               */
/* ======================================================================== */

void wubu_riem_ns_cfg_default(WuBuNsCfg *cfg)
{
    if (!cfg) return;
    cfg->steps = 5;
    cfg->a = 3.4445;
    cfg->b = -4.7750;
    cfg->c = 2.0315;
    cfg->eps = 1e-7;
}

void wubu_riem_muon_cfg_default(WuBuRiemMuonCfg *cfg)
{
    if (!cfg) return;
    cfg->beta1 = 0.95;
    cfg->eps = 1e-8;
    cfg->max_tangent_norm = 1.0;
    cfg->ball_margin = 1e-3;
    cfg->spectral_scale = 1.0;
    wubu_riem_ns_cfg_default(&cfg->ns);
}

int wubu_riem_muon_init(WuBuRiemMuon *st, const WuBuRiemMuonCfg *cfg,
                        size_t rows, size_t cols)
{
    if (!st || !cfg || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    size_t n = rows * cols;
    if (!riem_capacity_ok(n, sizeof(double))) return -1;
    if (!isfinite(cfg->beta1) || cfg->beta1 < 0.0 || cfg->beta1 >= 1.0) return -1;
    if (!isfinite(cfg->eps) || !(cfg->eps > 0.0)) return -1;
    if (!isfinite(cfg->max_tangent_norm)) return -1;
    if (!isfinite(cfg->ball_margin) || cfg->ball_margin < 0.0 ||
        cfg->ball_margin >= 1.0) return -1;
    if (!isfinite(cfg->spectral_scale)) return -1;
    if (!isfinite(cfg->ns.a) || !isfinite(cfg->ns.b) || !isfinite(cfg->ns.c) ||
        !isfinite(cfg->ns.eps)) return -1;
    memset(st, 0, sizeof(*st));
    st->rows = rows;
    st->cols = cols;
    st->n = n;
    st->beta1 = cfg->beta1;
    st->eps = cfg->eps;
    st->max_tangent_norm = cfg->max_tangent_norm;
    st->ball_margin = cfg->ball_margin;
    st->spectral_scale = cfg->spectral_scale;
    st->ns = cfg->ns;
    st->mom = (double *)calloc(st->n, sizeof(double));
    if (!st->mom) return -2;
    return 0;
}

void wubu_riem_muon_destroy(WuBuRiemMuon *st)
{
    if (!st) return;
    free(st->mom);
    memset(st, 0, sizeof(*st));
}

int wubu_riem_newton_schulz(double *G, size_t rows, size_t cols, const WuBuNsCfg *cfg)
{
    if (!G || rows == 0u || cols == 0u || !cfg) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    size_t mn = rows * cols;
    if (!riem_capacity_ok(mn, sizeof(double))) return -1;
    if (cfg->steps <= 0) return 0;
    if (!riem_finite_vec(G, mn)) return -3;
    double nrm = riem_norm_finite(G, mn);
    if (!isfinite(nrm)) return -3;
    if (nrm <= 1e-15) return 0;
    double eps = (isfinite(cfg->eps) && cfg->eps > 0.0) ? cfg->eps : 1e-12;
    double inv_norm = 1.0 / (nrm + eps);

    const int transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mm = m * m;
    if (m > SIZE_MAX / m || n > SIZE_MAX / n) return -1;
    if (mm > SIZE_MAX / 3u || mn > SIZE_MAX / 2u) return -1;
    if (2u * mn > SIZE_MAX - 3u * mm) return -1;
    size_t buf_doubles = 2u * mn + 3u * mm;
    if (!riem_capacity_ok(buf_doubles, sizeof(double))) return -1;

    RIEM_ARENA_SCOPE(arena_guard);
    _Alignas(64) double stack_buf[1024u];
    double *buf = NULL;
    int buf_heap = 0;
    if (buf_doubles <= 1024u) {
        buf = stack_buf;
    } else {
        size_t bytes = buf_doubles * sizeof(double);
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            buf = (double *)riem_arena_take(bytes);
        }
        if (!buf) {
            buf = (double *)malloc(bytes);
            buf_heap = 1;
        }
        if (!buf) return -2;
    }
    double *X = buf;
    double *Xn = X + mn;
    double *A = Xn + mn;
    double *A2 = A + mm;
    double *B = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                X[k * rows + r] = G[r * cols + k] * inv_norm;
    } else {
        for (size_t i = 0; i < mn; i++) X[i] = G[i] * inv_norm;
    }

    for (int it = 0; it < cfg->steps; it++) {
        /* A = X X^T (m x m) */
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < m; j++) {
                double s = 0.0;
                for (size_t k = 0; k < n; k++) s += X[i * n + k] * X[j * n + k];
                A[i * m + j] = s;
            }
        /* A2 = A A */
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < m; j++) {
                double s = 0.0;
                for (size_t k = 0; k < m; k++) s += A[i * m + k] * A[k * m + j];
                A2[i * m + j] = s;
            }
        for (size_t i = 0; i < mm; i++) B[i] = cfg->b * A[i] + cfg->c * A2[i];
        /* Xn = a X + B X */
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0; k < m; k++) s += B[i * m + k] * X[k * n + j];
                Xn[i * n + j] = cfg->a * X[i * n + j] + s;
            }
        double *tmp = X;
        X = Xn;
        Xn = tmp;
    }

    if (!riem_finite_vec(X, mn)) {
        if (buf_heap) free(buf);
        return -3;
    }
    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                G[r * cols + k] = X[k * rows + r];
    } else {
        memcpy(G, X, mn * sizeof(double));
    }
    if (buf_heap) free(buf);
    return 0;
}

double wubu_riem_cautious_mask(double *u, const double *g, size_t n, double max_scale)
{
    if (!u || !g || n == 0u) return 1.0;
    if (!riem_finite_vec(u, n) || !riem_finite_vec(g, n)) {
        memset(u, 0, n * sizeof(double));
        return 0.0;
    }
    if (!isfinite(max_scale)) max_scale = 0.0;
    size_t active = 0u;
    for (size_t i = 0; i < n; i++) {
        if (u[i] * g[i] > 0.0) active++;
        else u[i] = 0.0;
    }
    if (active == 0u) return 0.0;
    double scale = (double)n / (double)active;
    if (!isfinite(scale)) scale = max_scale;
    if (max_scale > 0.0 && scale > max_scale) scale = max_scale;
    for (size_t i = 0; i < n; i++) u[i] = riem_clamp_finite(u[i] * scale);
    return (double)active / (double)n;
}

double wubu_riem_spectral_norm(const double *G, size_t rows, size_t cols, int iters)
{
    if (!G || rows == 0u || cols == 0u) return 0.0;
    if (rows > SIZE_MAX / cols) return 0.0;
    size_t mn = rows * cols;
    if (!riem_finite_vec(G, mn)) return 0.0;
    if (iters <= 0) iters = 1;
    if (rows > SIZE_MAX - cols) return 0.0;
    size_t total = rows + cols;
    RIEM_ARENA_SCOPE(arena_guard);
    _Alignas(64) double stack_buf[1024u];
    double *buf = NULL;
    int buf_heap = 0;
    if (total <= 1024u) {
        buf = stack_buf;
    } else {
        if (!riem_capacity_ok(total, sizeof(double))) return 0.0;
        size_t bytes = total * sizeof(double);
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            buf = (double *)riem_arena_take(bytes);
        }
        if (!buf) {
            buf = (double *)malloc(bytes);
            buf_heap = 1;
        }
        if (!buf) return 0.0;
    }
    double *u = buf;
    double *v = buf + rows;
    for (size_t j = 0; j < cols; j++) v[j] = 1.0 / (double)(j + 1u);
    double vn = riem_norm_finite(v, cols);
    if (vn > 0.0) for (size_t j = 0; j < cols; j++) v[j] /= vn;
    else v[0] = 1.0;
    double sigma = 0.0;
    for (int it = 0; it < iters; it++) {
        double un = 0.0;
        for (size_t r = 0; r < rows; r++) {
            double acc = 0.0;
            const double *row = G + r * cols;
            for (size_t j = 0; j < cols; j++) acc += row[j] * v[j];
            u[r] = acc;
            un += acc * acc;
        }
        sigma = sqrt(un);
        if (!isfinite(sigma)) sigma = DBL_MAX;
        if (sigma < 1e-15) break;
        for (size_t r = 0; r < rows; r++) u[r] /= sigma;
        double vnorm = 0.0;
        for (size_t j = 0; j < cols; j++) {
            double acc = 0.0;
            for (size_t r = 0; r < rows; r++) acc += G[r * cols + j] * u[r];
            v[j] = acc;
            vnorm += acc * acc;
        }
        vnorm = sqrt(vnorm);
        if (!isfinite(vnorm)) {
            sigma = DBL_MAX;
            break;
        }
        if (vnorm < 1e-15) break;
        for (size_t j = 0; j < cols; j++) v[j] /= vnorm;
        sigma = vnorm;
    }
    if (buf_heap) free(buf);
    return isfinite(sigma) ? sigma : DBL_MAX;
}

/* Metric-aware Muon step: transport to the origin, orthogonalize, transport
 * back; AVX2/AVX-512 blocked matrix kernels + 64-byte-aligned arena scratch. */
int wubu_riem_muon_step(WuBuRiemMuon *st, double c, double *X,
                        const double *euc_grad, double lr)
{
    RIEM_ARENA_SCOPE(arena_guard);
    if (!st || !X || !euc_grad || !isfinite(lr) || !(lr > 0.0)) return -1;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (st->rows == 0u || st->cols == 0u || st->rows > SIZE_MAX / st->cols) return -1;
    size_t n = st->rows * st->cols;
    if (st->n != n || !st->mom) return -1;
    if (!riem_capacity_ok(n, sizeof(double))) return -1;
    if (!isfinite(st->beta1) || st->beta1 < 0.0 || st->beta1 >= 1.0) return -1;
    if (!isfinite(st->eps) || !(st->eps > 0.0)) return -1;
    if (!isfinite(st->max_tangent_norm) || !isfinite(st->ball_margin) ||
        !isfinite(st->spectral_scale)) return -1;
    if (!riem_finite_vec(X, n) || !riem_finite_vec(euc_grad, n) ||
        !riem_finite_vec(st->mom, n)) return -3;

    _Alignas(64) double stack_buf[7u * RIEM_STACK_CAP];
    const int on_stack = (n <= RIEM_STACK_CAP);
    double *buf = NULL;
    int buf_heap = 0;
    if (on_stack) {
        buf = stack_buf;
    } else {
        if (!riem_capacity_ok(n, 9u * sizeof(double))) return -1;
        size_t min_dim = st->rows < st->cols ? st->rows : st->cols;
        if (min_dim > SIZE_MAX / min_dim) return -1;
        size_t mm = min_dim * min_dim;
        if (9u * n > SIZE_MAX - 3u * mm) return -1;
        size_t total_doubles = 9u * n + 3u * mm;
        if (!riem_capacity_ok(total_doubles, sizeof(double))) return -1;
        size_t bytes = total_doubles * sizeof(double);
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            buf = (double *)riem_arena_take(7u * n * sizeof(double));
        }
        if (!buf) {
            buf = (double *)malloc(7u * n * sizeof(double));
            buf_heap = 1;
        }
        if (!buf) return -2;
    }
    double *x_old = buf;
    double *g_riem = x_old + n;
    double *m_tmp = g_riem + n;
    double *work = m_tmp + n;
    double *step = work + n;
    double *x_new = step + n;
    double *zero = x_new + n;

    memcpy(x_old, X, n * sizeof(double));
    double margin = st->ball_margin;
    if (!(margin > 0.0)) margin = DBL_EPSILON;
    wubu_riem_project(c, x_old, n, margin);
    memset(zero, 0, n * sizeof(double));

    (void)wubu_riem_riemannian_grad(c, x_old, euc_grad, g_riem, n);
    (void)wubu_riem_clip_tangent(c, x_old, g_riem, n, st->max_tangent_norm);

    for (size_t i = 0; i < n; i++)
        m_tmp[i] = riem_clamp_finite(st->beta1 * st->mom[i] +
                                     (1.0 - st->beta1) * g_riem[i]);

    /* Move momentum into T_0 B_c^n (exact parallel transport to origin). */
    wubu_riem_parallel_transport(c, x_old, zero, m_tmp, work, n);
    if (wubu_riem_newton_schulz(work, st->rows, st->cols, &st->ns) != 0) {
        if (buf_heap) free(buf);
        return -3;
    }
    double sn = wubu_riem_spectral_norm(work, st->rows, st->cols, 8);
    double scale = lr * st->spectral_scale;
    if (!isfinite(scale)) scale = 0.0;
    if (sn > 1e-12 && isfinite(sn)) scale /= sn;
    if (!isfinite(scale)) scale = 0.0;
    for (size_t i = 0; i < n; i++) work[i] = riem_clamp_finite(work[i] * -scale);

    /* Push the orthogonalized tangent update back to T_x B_c^n. */
    wubu_riem_parallel_transport(c, zero, x_old, work, step, n);
    (void)wubu_riem_clip_tangent(c, x_old, step, n, st->max_tangent_norm);
    wubu_riem_exp_map(c, x_old, step, x_new, n);
    wubu_riem_project(c, x_new, n, margin);
    if (!riem_finite_vec(x_new, n)) {
        if (buf_heap) free(buf);
        return -3;
    }

    wubu_riem_parallel_transport(c, x_old, x_new, m_tmp, work, n);
    if (!riem_finite_vec(work, n)) {
        if (buf_heap) free(buf);
        return -3;
    }
    memcpy(X, x_new, n * sizeof(double));
    memcpy(st->mom, work, n * sizeof(double));
    st->t++;
    if (buf_heap) free(buf);
    return 0;
}

/* ======================================================================== */
/* SOAP / Shampoo Kronecker preconditioner (W2500-2611 .. W2500-2615)       */
/* ======================================================================== */

/* C = A B, blocked along the inner dimension for cache reuse and SIMD axpy. */
static void riem_mat_mul(const double *A, const double *B, size_t m, size_t k,
                         size_t n, double *C)
{
    memset(C, 0, m * n * sizeof(double));
    for (size_t p0 = 0; p0 < k; p0 += RIEM_BLOCK) {
        size_t p1 = p0 + RIEM_BLOCK < k ? p0 + RIEM_BLOCK : k;
        for (size_t i = 0; i < m; i++) {
            double *ci = C + i * n;
            for (size_t p = p0; p < p1; p++) {
                double a = A[i * k + p];
                if (a == 0.0) continue;
                riem_axpy_vec(ci, B + p * n, a, n);
            }
        }
    }
}

static void riem_mat_abt(const double *A, const double *B, size_t m, size_t k,
                         size_t n, double *C)
{
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++)
            C[i * n + j] = riem_blocked_dot(A + i * k, B + j * k, k);
}

/* C = A^T B, blocked along the shared dimension for cache reuse. */
static void riem_mat_atb(const double *A, const double *B, size_t m, size_t k,
                         size_t n, double *C)
{
    memset(C, 0, m * n * sizeof(double));
    for (size_t p0 = 0; p0 < k; p0 += RIEM_BLOCK) {
        size_t p1 = p0 + RIEM_BLOCK < k ? p0 + RIEM_BLOCK : k;
        for (size_t p = p0; p < p1; p++) {
            const double *brow = B + p * n;
            for (size_t i = 0; i < m; i++) {
                double a = A[p * m + i];
                if (a == 0.0) continue;
                riem_axpy_vec(C + i * n, brow, a, n);
            }
        }
    }
}

#if RIEM_X86_DISPATCH
__attribute__((target("avx2,fma")))
static void riem_rot_rows_avx2(double *rp, double *rq, double cc, double ss, size_t n)
{
    __m256d vcc = _mm256_set1_pd(cc);
    __m256d vss = _mm256_set1_pd(ss);
    size_t k = 0;
    for (; k + 3u < n; k += 4u) {
        __m256d p = _mm256_loadu_pd(rp + k);
        __m256d q = _mm256_loadu_pd(rq + k);
        __m256d np = _mm256_fnmadd_pd(vss, q, _mm256_mul_pd(vcc, p));
        __m256d nq = _mm256_fmadd_pd(vss, p, _mm256_mul_pd(vcc, q));
        _mm256_storeu_pd(rp + k, np);
        _mm256_storeu_pd(rq + k, nq);
    }
    for (; k < n; k++) {
        double p = rp[k], q = rq[k];
        rp[k] = cc * p - ss * q;
        rq[k] = ss * p + cc * q;
    }
}

__attribute__((target("avx512f,fma")))
static void riem_rot_rows_avx512(double *rp, double *rq, double cc, double ss, size_t n)
{
    __m512d vcc = _mm512_set1_pd(cc);
    __m512d vss = _mm512_set1_pd(ss);
    size_t k = 0;
    for (; k + 7u < n; k += 8u) {
        __m512d p = _mm512_loadu_pd(rp + k);
        __m512d q = _mm512_loadu_pd(rq + k);
        __m512d np = _mm512_fnmadd_pd(vss, q, _mm512_mul_pd(vcc, p));
        __m512d nq = _mm512_fmadd_pd(vss, p, _mm512_mul_pd(vcc, q));
        _mm512_storeu_pd(rp + k, np);
        _mm512_storeu_pd(rq + k, nq);
    }
    for (; k < n; k++) {
        double p = rp[k], q = rq[k];
        rp[k] = cc * p - ss * q;
        rq[k] = ss * p + cc * q;
    }
}
#endif

static void riem_rot_rows(double *rp, double *rq, double cc, double ss, size_t n)
{
    int lvl = riem_isa_level();
#if RIEM_X86_DISPATCH
    if (lvl >= RIEM_ISA_AVX512 && n >= 8u) {
        riem_rot_rows_avx512(rp, rq, cc, ss, n);
        return;
    }
    if (lvl >= RIEM_ISA_AVX2 && n >= 4u) {
        riem_rot_rows_avx2(rp, rq, cc, ss, n);
        return;
    }
#endif
    (void)lvl;
    for (size_t k = 0; k < n; k++) {
        double p = rp[k], q = rq[k];
        rp[k] = cc * p - ss * q;
        rq[k] = ss * p + cc * q;
    }
}

void wubu_riem_soap_cfg_default(WuBuRiemSoapCfg *cfg)
{
    if (!cfg) return;
    cfg->beta1 = 0.9;
    cfg->beta2 = 0.999;
    cfg->eps = 1e-8;
    cfg->factor_decay = 0.95;
    cfg->damping = 1e-2;
    cfg->power = 4.0;
    cfg->lr_scale = 1.0;
    cfg->max_tangent_norm = 1.0;
    cfg->ball_margin = 1e-3;
    cfg->eig_interval = 10;
    cfg->eig_max_sweeps = 12;
}

/* Warm-started Jacobi eigensolver: early-exit adaptive sweeps, canonical
 * eigenpair ordering, AVX2/AVX-512 row rotations and bounded aligned scratch. */
static int riem_jacobi_eigh_impl(const double *A, double *V, double *w, size_t n,
                                 int max_sweeps, int warm_start)
{
    if (!A || !V || !w || n == 0u || max_sweeps <= 0) return -1;
    if (n > SIZE_MAX / n) return -1;
    if (!riem_capacity_ok(n * n, sizeof(double))) return -1;
    if (!riem_finite_vec(A, n * n)) return -3;
    if (n == 1u) {
        if (!warm_start) V[0] = 1.0;
        w[0] = A[0];
        return 0;
    }
    size_t nn = n * n;
    size_t need = warm_start ? 2u * nn : nn;
    RIEM_ARENA_SCOPE(arena_guard);
    _Alignas(64) double stack_buf[1024u];
    double *buf = NULL;
    int buf_heap = 0;
    if (need <= 1024u) {
        buf = stack_buf;
    } else {
        if (!riem_capacity_ok(need, sizeof(double))) return -1;
        size_t bytes = need * sizeof(double);
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            buf = (double *)riem_arena_take(bytes);
        }
        if (!buf) {
            buf = (double *)malloc(bytes);
            buf_heap = 1;
        }
        if (!buf) return -2;
    }
    double *M = buf;
    double *AV = warm_start ? buf + nn : NULL;
    if (warm_start) {
        if (!riem_finite_vec(V, nn)) {
            if (buf_heap) free(buf);
            return -3;
        }
        riem_mat_mul(A, V, n, n, n, AV);
        riem_mat_atb(V, AV, n, n, n, M);
        for (size_t i = 0; i < n; i++)
            for (size_t j = i + 1u; j < n; j++) {
                double avg = 0.5 * (M[i * n + j] + M[j * n + i]);
                M[i * n + j] = avg;
                M[j * n + i] = avg;
            }
    } else {
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++)
                M[i * n + j] = 0.5 * (A[i * n + j] + A[j * n + i]);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++)
                V[i * n + j] = (i == j) ? 1.0 : 0.0;
    }

    double scale = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs(M[i * n + i]);
        if (d > scale) scale = d;
    }
    if (!(scale > 0.0)) {
        for (size_t i = 0; i < n; i++) w[i] = M[i * n + i];
        if (buf_heap) free(buf);
        return 0;
    }
    double tol = 1e-13 * scale;
    double tiny = 1e-16 * scale;

    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        double off = 0.0;
        for (size_t p = 0; p < n; p++)
            for (size_t q = p + 1u; q < n; q++) {
                double a = fabs(M[p * n + q]);
                if (a > off) off = a;
            }
        if (off <= tol) break;
        int rotated = 0;
        for (size_t p = 0; p < n; p++) {
            for (size_t q = p + 1u; q < n; q++) {
                double apq = M[p * n + q];
                if (fabs(apq) <= tiny) continue;
                double app = M[p * n + p];
                double aqq = M[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                if (!isfinite(tau)) continue;
                double t = (tau >= 0.0 ? 1.0 : -1.0) /
                           (fabs(tau) + sqrt(1.0 + tau * tau));
                double cc = 1.0 / sqrt(1.0 + t * t);
                double ss = t * cc;
                for (size_t k = 0; k < n; k++) {
                    double mkp = M[k * n + p], mkq = M[k * n + q];
                    M[k * n + p] = cc * mkp - ss * mkq;
                    M[k * n + q] = ss * mkp + cc * mkq;
                }
                riem_rot_rows(M + p * n, M + q * n, cc, ss, n);
                for (size_t k = 0; k < n; k++) {
                    double vkp = V[k * n + p], vkq = V[k * n + q];
                    V[k * n + p] = cc * vkp - ss * vkq;
                    V[k * n + q] = ss * vkp + cc * vkq;
                }
                rotated = 1;
            }
        }
        if (!rotated) break;
    }
    for (size_t i = 0; i < n; i++) w[i] = M[i * n + i];
    /* Canonical eigenpair ordering keeps warm and cold starts bit-compatible. */
    for (size_t i = 0; i < n; i++) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; j++)
            if (w[j] > w[best]) best = j;
        if (best != i) {
            double tmp_w = w[i];
            w[i] = w[best];
            w[best] = tmp_w;
            for (size_t k = 0; k < n; k++) {
                double tmp_v = V[k * n + i];
                V[k * n + i] = V[k * n + best];
                V[k * n + best] = tmp_v;
            }
        }
    }
    for (size_t i = 0; i < n; i++) {
        size_t pivot = 0;
        double best_abs = 0.0;
        for (size_t k = 0; k < n; k++) {
            double a = fabs(V[k * n + i]);
            if (a > best_abs) {
                best_abs = a;
                pivot = k;
            }
        }
        if (V[pivot * n + i] < 0.0) {
            for (size_t k = 0; k < n; k++) V[k * n + i] = -V[k * n + i];
        }
    }
    if (buf_heap) free(buf);
    return 0;
}

int wubu_riem_jacobi_eigh(const double *A, double *V, double *w, size_t n, int max_sweeps)
{
    return riem_jacobi_eigh_impl(A, V, w, n, max_sweeps, 0);
}

static int riem_jacobi_eigh_warm(const double *A, double *V, double *w, size_t n,
                                 int max_sweeps)
{
    return riem_jacobi_eigh_impl(A, V, w, n, max_sweeps, 1);
}

int wubu_riem_soap_init(WuBuRiemSoap *st, const WuBuRiemSoapCfg *cfg,
                        size_t rows, size_t cols)
{
    if (!st || !cfg || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols || rows > SIZE_MAX / rows || cols > SIZE_MAX / cols)
        return -1;
    size_t n = rows * cols;
    if (!riem_capacity_ok(n, sizeof(double)) ||
        !riem_capacity_ok(rows * rows, sizeof(double)) ||
        !riem_capacity_ok(cols * cols, sizeof(double))) return -1;
    if (!isfinite(cfg->beta1) || !(cfg->beta1 >= 0.0 && cfg->beta1 < 1.0)) return -1;
    if (!isfinite(cfg->beta2) || !(cfg->beta2 >= 0.0 && cfg->beta2 < 1.0)) return -1;
    if (!isfinite(cfg->eps) || !(cfg->eps > 0.0) ||
        !isfinite(cfg->damping) || !(cfg->damping > 0.0) ||
        !isfinite(cfg->power) || !(cfg->power > 0.0)) return -1;
    if (!isfinite(cfg->factor_decay) || cfg->factor_decay < 0.0 ||
        cfg->factor_decay > 1.0) return -1;
    if (!isfinite(cfg->lr_scale) || !isfinite(cfg->max_tangent_norm) ||
        !isfinite(cfg->ball_margin) || cfg->ball_margin < 0.0 ||
        cfg->ball_margin >= 1.0) return -1;
    if (cfg->eig_interval < 0 || cfg->eig_max_sweeps <= 0) return -1;
    memset(st, 0, sizeof(*st));
    st->rows = rows;
    st->cols = cols;
    st->cfg = *cfg;
    st->L = (double *)calloc(rows * rows, sizeof(double));
    st->R = (double *)calloc(cols * cols, sizeof(double));
    st->QL = (double *)calloc(rows * rows, sizeof(double));
    st->QR = (double *)calloc(cols * cols, sizeof(double));
    st->wL = (double *)calloc(rows, sizeof(double));
    st->wR = (double *)calloc(cols, sizeof(double));
    st->m_rot = (double *)calloc(n, sizeof(double));
    st->v_root = (double *)calloc(n, sizeof(double));
    st->amb = (double *)calloc(n, sizeof(double));
    st->tmp = (double *)calloc(n, sizeof(double));
    if (!st->L || !st->R || !st->QL || !st->QR || !st->wL || !st->wR ||
        !st->m_rot || !st->v_root || !st->amb || !st->tmp) {
        wubu_riem_soap_destroy(st);
        return -2;
    }
    for (size_t i = 0; i < rows; i++) {
        st->L[i * rows + i] = 1.0;
        st->QL[i * rows + i] = 1.0;
        st->wL[i] = 1.0;
    }
    for (size_t i = 0; i < cols; i++) {
        st->R[i * cols + i] = 1.0;
        st->QR[i * cols + i] = 1.0;
        st->wR[i] = 1.0;
    }
    return 0;
}

void wubu_riem_soap_destroy(WuBuRiemSoap *st)
{
    if (!st) return;
    free(st->L); free(st->R);
    free(st->QL); free(st->QR);
    free(st->wL); free(st->wR);
    free(st->m_rot); free(st->v_root);
    free(st->amb); free(st->tmp);
    memset(st, 0, sizeof(*st));
}

static void soap_rotate(const double *QL, const double *QR, size_t rows, size_t cols,
                        const double *in, double *amb, double *out)
{
    riem_mat_atb(QL, in, rows, rows, cols, amb);
    riem_mat_mul(amb, QR, rows, cols, cols, out);
}

static void soap_rotate_back(const double *QL, const double *QR, size_t rows, size_t cols,
                             const double *in, double *amb, double *out)
{
    riem_mat_mul(QL, in, rows, rows, cols, amb);
    riem_mat_abt(amb, QR, rows, cols, cols, out);
}

/* SOAP step: warm eigenbasis transport through the tangent frame, adaptive
 * sweep convergence, aligned tiled scratch and AVX2/AVX-512 matrix kernels. */
int wubu_riem_soap_step(WuBuRiemSoap *st, double c, double *X,
                        const double *euc_grad, double lr)
{
    if (!st || !X || !euc_grad || !isfinite(lr) || !(lr > 0.0)) return -1;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (st->rows == 0u || st->cols == 0u) return -1;
    if (st->rows > SIZE_MAX / st->cols) return -1;
    size_t rows = st->rows, cols = st->cols, n = rows * cols;
    if (rows > SIZE_MAX / rows || cols > SIZE_MAX / cols) return -1;
    if (!st->L || !st->R || !st->QL || !st->QR || !st->wL || !st->wR ||
        !st->m_rot || !st->v_root || !st->amb || !st->tmp) return -1;
    if (!riem_capacity_ok(n, sizeof(double)) ||
        !riem_capacity_ok(rows * rows, sizeof(double)) ||
        !riem_capacity_ok(cols * cols, sizeof(double))) return -1;
    if (!isfinite(st->cfg.beta1) || !isfinite(st->cfg.beta2) ||
        !isfinite(st->cfg.eps) || !(st->cfg.eps > 0.0) ||
        !isfinite(st->cfg.factor_decay) || !isfinite(st->cfg.damping) ||
        !isfinite(st->cfg.power) || !isfinite(st->cfg.lr_scale) ||
        !isfinite(st->cfg.max_tangent_norm) || !isfinite(st->cfg.ball_margin))
        return -1;
    if (!riem_finite_vec(X, n) || !riem_finite_vec(euc_grad, n)) return -3;
    if (!riem_finite_vec(st->L, rows * rows) || !riem_finite_vec(st->R, cols * cols) ||
        !riem_finite_vec(st->QL, rows * rows) || !riem_finite_vec(st->QR, cols * cols) ||
        !riem_finite_vec(st->wL, rows) || !riem_finite_vec(st->wR, cols) ||
        !riem_finite_vec(st->m_rot, n) || !riem_finite_vec(st->v_root, n)) return -3;

    RIEM_ARENA_SCOPE(arena_guard);
    RIEM_HEAP_POOL(heap_pool);
    size_t rr = rows * rows;
    size_t cc = cols * cols;
    if (rr > SIZE_MAX - cc) return -1;
    size_t mats = rr + cc;
    if (mats > (SIZE_MAX - 8u * n) / 4u) return -1;
    size_t arena_doubles = 8u * n + 4u * mats;
    if (!riem_capacity_ok(arena_doubles, sizeof(double))) return -1;
    if (riem_arena_begin(arena_doubles * sizeof(double)) == 0) arena_guard = 1;

    _Alignas(64) double stack_buf[6u * RIEM_STACK_CAP];
    const int on_stack = (n <= RIEM_STACK_CAP);
    double *small = stack_buf;
    if (!on_stack) {
        if (!riem_capacity_ok(n, 6u * sizeof(double))) return -1;
        small = riem_scratch_take(arena_guard, &heap_pool, 6u * n * sizeof(double));
        if (!small) return -2;
    }
    double *x_old = small;
    double *g_riem = x_old + n;
    double *Gr = g_riem + n;
    double *Y = Gr + n;
    double *U = Y + n;
    double *x_new = U + n;

    double *GGt = riem_scratch_take(arena_guard, &heap_pool, rr * sizeof(double));
    double *GtG = riem_scratch_take(arena_guard, &heap_pool, cc * sizeof(double));
    if (!GGt || !GtG) return -2;

    memcpy(x_old, X, n * sizeof(double));
    double margin = st->cfg.ball_margin;
    if (!(margin > 0.0)) margin = DBL_EPSILON;
    wubu_riem_project(c, x_old, n, margin);
    (void)wubu_riem_riemannian_grad(c, x_old, euc_grad, g_riem, n);
    (void)wubu_riem_clip_tangent(c, x_old, g_riem, n, st->cfg.max_tangent_norm);

    st->t++;
    double fd = st->cfg.factor_decay;
    riem_mat_abt(g_riem, g_riem, rows, cols, rows, GGt);
    riem_mat_atb(g_riem, g_riem, cols, rows, cols, GtG);
    if (!riem_finite_vec(GGt, rows * rows) || !riem_finite_vec(GtG, cols * cols))
        return -3;
    for (size_t i = 0; i < rows * rows; i++)
        st->L[i] = fd * st->L[i] + (1.0 - fd) * GGt[i];
    for (size_t i = 0; i < cols * cols; i++)
        st->R[i] = fd * st->R[i] + (1.0 - fd) * GtG[i];

    int refresh = (!st->eig_ready) ||
                  (st->cfg.eig_interval > 0 &&
                   (st->t % (uint64_t)st->cfg.eig_interval) == 0u);
    if (refresh) {
        double *oldQL = NULL;
        double *oldQR = NULL;
        if (st->eig_ready) {
            oldQL = riem_scratch_take(arena_guard, &heap_pool, rr * sizeof(double));
            oldQR = riem_scratch_take(arena_guard, &heap_pool, cc * sizeof(double));
            if (!oldQL || !oldQR) return -2;
            memcpy(oldQL, st->QL, rr * sizeof(double));
            memcpy(oldQR, st->QR, cc * sizeof(double));
        }
        int rc = riem_jacobi_eigh_warm(st->L, st->QL, st->wL, rows,
                                       st->cfg.eig_max_sweeps);
        if (rc == 0)
            rc = riem_jacobi_eigh_warm(st->R, st->QR, st->wR, cols,
                                       st->cfg.eig_max_sweeps);
        if (rc != 0) return rc;
        if (oldQL && oldQR) {
            /* Rebase first moment into the refreshed eigenbasis. */
            soap_rotate_back(oldQL, oldQR, rows, cols, st->m_rot, st->amb, st->tmp);
            soap_rotate(st->QL, st->QR, rows, cols, st->tmp, st->amb, st->m_rot);
            soap_rotate_back(oldQL, oldQR, rows, cols, st->v_root, st->amb, st->tmp);
            soap_rotate(st->QL, st->QR, rows, cols, st->tmp, st->amb, st->v_root);
        }
        if (!riem_finite_vec(st->m_rot, n) || !riem_finite_vec(st->v_root, n))
            return -3;
        st->eig_ready = 1;
    }

    soap_rotate(st->QL, st->QR, rows, cols, g_riem, st->amb, Gr);

    double bc1 = 1.0 - pow(st->cfg.beta1, (double)st->t);
    double bc2 = 1.0 - pow(st->cfg.beta2, (double)st->t);
    if (!(bc1 > 1e-12) || !isfinite(bc1)) bc1 = 1e-12;
    if (!(bc2 > 1e-12) || !isfinite(bc2)) bc2 = 1e-12;

    for (size_t i = 0; i < n; i++) {
        double g = Gr[i];
        double old_root = st->v_root[i];
        double sign = (old_root < 0.0) ? -1.0 : 1.0;
        double v = st->cfg.beta2 * old_root * old_root +
                   (1.0 - st->cfg.beta2) * g * g;
        if (!isfinite(v) || v < 0.0) v = isfinite(v) ? 0.0 : DBL_MAX;
        st->m_rot[i] = riem_clamp_finite(st->cfg.beta1 * st->m_rot[i] +
                                         (1.0 - st->cfg.beta1) * g);
        st->v_root[i] = sign * sqrt(v);
        if (!isfinite(st->v_root[i])) st->v_root[i] = sign * sqrt(DBL_MAX);
        double mhat = st->m_rot[i] / bc1;
        double denom = sqrt(v / bc2) + st->cfg.eps;
        if (!(denom > 0.0) || !isfinite(denom)) denom = DBL_EPSILON;
        Y[i] = riem_clamp_finite(mhat / denom);
    }
    for (size_t r = 0; r < rows; r++) {
        double a = pow(st->wL[r] + st->cfg.damping, -1.0 / st->cfg.power);
        if (!isfinite(a) || a < 0.0) a = 0.0;
        for (size_t q = 0; q < cols; q++) {
            double b = pow(st->wR[q] + st->cfg.damping, -1.0 / st->cfg.power);
            if (!isfinite(b) || b < 0.0) b = 0.0;
            Y[r * cols + q] = riem_clamp_finite(Y[r * cols + q] * a * b);
        }
    }
    soap_rotate_back(st->QL, st->QR, rows, cols, Y, st->amb, U);
    double scale = -lr * st->cfg.lr_scale;
    if (!isfinite(scale)) scale = 0.0;
    for (size_t b = 0; b < n; b += RIEM_BLOCK) {
        size_t nb = n - b < RIEM_BLOCK ? n - b : RIEM_BLOCK;
        riem_scale_clamp_vec(U + b, U + b, scale, nb);
    }
    (void)wubu_riem_clip_tangent(c, x_old, U, n, st->cfg.max_tangent_norm);

    wubu_riem_exp_map(c, x_old, U, x_new, n);
    wubu_riem_project(c, x_new, n, margin);
    if (!riem_finite_vec(x_new, n)) return -3;

    /* Parallel transport of the SOAP moments into T_X B_c^n. */
    soap_rotate_back(st->QL, st->QR, rows, cols, st->m_rot, st->amb, st->tmp);
    wubu_riem_parallel_transport(c, x_old, x_new, st->tmp, Y, n);
    soap_rotate(st->QL, st->QR, rows, cols, Y, st->amb, st->m_rot);

    soap_rotate_back(st->QL, st->QR, rows, cols, st->v_root, st->amb, st->tmp);
    wubu_riem_parallel_transport(c, x_old, x_new, st->tmp, Y, n);
    soap_rotate(st->QL, st->QR, rows, cols, Y, st->amb, st->v_root);
    if (!riem_finite_vec(st->m_rot, n) || !riem_finite_vec(st->v_root, n))
        return -3;

    memcpy(X, x_new, n * sizeof(double));
    return 0;
}

/* Transport an orthonormal tangent frame; blocked AVX2/AVX-512 reductions with
 * scalar oracle and bounded aligned scratch. */
int wubu_riem_transport_frame(double c, const double *x_old, const double *x_new,
                              double *frame, size_t n_basis, size_t d)
{
    if (!x_old || !x_new || !frame || n_basis == 0u || d == 0u) return -1;
    if (n_basis > d) return -1;
    if (!riem_capacity_ok(n_basis, d) || !riem_capacity_ok(d, sizeof(double)))
        return -1;
    if (!isfinite(c) || !riem_finite_vec(x_old, d) || !riem_finite_vec(x_new, d))
        return -3;
    if (!riem_finite_vec(frame, n_basis * d)) return -3;
    RIEM_ARENA_SCOPE(arena_guard);
    _Alignas(64) double stack_tmp[RIEM_STACK_CAP];
    double *tmp = stack_tmp;
    int tmp_heap = 0;
    if (d > RIEM_STACK_CAP) {
        if (!riem_capacity_ok(d, 3u * sizeof(double))) return -1;
        size_t bytes = 3u * d * sizeof(double);
        tmp = NULL;
        if (riem_arena_begin(bytes) == 0) {
            arena_guard = 1;
            tmp = (double *)riem_arena_take(d * sizeof(double));
        }
        if (!tmp) {
            tmp = (double *)malloc(d * sizeof(double));
            tmp_heap = 1;
        }
        if (!tmp) return -2;
    }
    double lam_new = wubu_riem_conformal(c, x_new, d);
    if (!(lam_new > 0.0) || !isfinite(lam_new)) {
        if (tmp_heap) free(tmp);
        return -3;
    }
    double target_norm = 1.0 / lam_new;
    if (!isfinite(target_norm)) target_norm = DBL_MIN;
    for (size_t k = 0; k < n_basis; k++) {
        double *row = frame + k * d;
        wubu_riem_parallel_transport(c, x_old, x_new, row, tmp, d);
        if (!riem_finite_vec(tmp, d)) {
            if (tmp_heap) free(tmp);
            return -3;
        }
        /* Riemannian Gram-Schmidt at x_new (Euclidean dot up to common conformal). */
        for (size_t j = 0; j < k; j++) {
            const double *prev = frame + j * d;
            double pn2 = riem_blocked_dot(prev, prev, d);
            if (!(pn2 > 1e-30)) continue;
            double proj = riem_blocked_dot(tmp, prev, d) / pn2;
            if (proj == 0.0) continue;
            for (size_t b = 0; b < d; b += RIEM_BLOCK) {
                size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
                riem_axpy_vec(tmp + b, prev + b, -proj, n);
            }
        }
        double nrm = riem_norm_finite(tmp, d);
        if (!(nrm > 1e-12)) {
            memset(row, 0, d * sizeof(double));
        } else {
            double s = target_norm / nrm;
            for (size_t b = 0; b < d; b += RIEM_BLOCK) {
                size_t n = d - b < RIEM_BLOCK ? d - b : RIEM_BLOCK;
                riem_scale_vec(tmp + b, row + b, s, n);
            }
            for (size_t i = 0; i < d; i++)
                row[i] = riem_clamp_finite(row[i]);
        }
    }
    if (tmp_heap) free(tmp);
    return 0;
}

/* ======================================================================== */
/* Curvature schedule, homeostat and barrier (W2500-2616 .. W2500-2622)     */
/* ======================================================================== */

void wubu_riem_homeostat_init(WuBuCurvHomeostat *h, double target_chi,
                              double kp, double ki, double kd,
                              double c_init, double c_min, double c_max)
{
    if (!h) return;
    memset(h, 0, sizeof(*h));
    h->target_chi = target_chi;
    h->kp = kp;
    h->ki = ki;
    h->kd = kd;
    h->c_min = (c_min > 0.0) ? c_min : 1e-8;
    h->c_max = (c_max > h->c_min) ? c_max : (h->c_min * 1e6);
    h->c = c_init;
    if (h->c < h->c_min) h->c = h->c_min;
    if (h->c > h->c_max) h->c = h->c_max;
}

double wubu_riem_homeostat_step(WuBuCurvHomeostat *h, const double *x, size_t d)
{
    if (!h || !x || d == 0u) return 0.0;
    double chi = sqrt(h->c) * sqrt(riem_norm2(x, d));
    double err = h->target_chi - chi;
    h->err_integral += err;
    if (h->err_integral > 100.0) h->err_integral = 100.0;
    if (h->err_integral < -100.0) h->err_integral = -100.0;
    double deriv = (h->steps == 0u) ? 0.0 : (err - h->err_prev);
    h->err_prev = err;
    double u = h->kp * err + h->ki * h->err_integral + h->kd * deriv;
    double lc = log(h->c) + u;
    double lmin = log(h->c_min);
    double lmax = log(h->c_max);
    if (lc < lmin) lc = lmin;
    if (lc > lmax) lc = lmax;
    h->c = exp(lc);
    h->steps++;
    return h->c;
}

double wubu_riem_boundary_barrier(double c, const double *x, size_t d,
                                  double beta, double softness, double *euc_grad)
{
    if (!x || d == 0u || beta <= 0.0 || c <= 0.0) return 0.0;
    double n2 = riem_norm2(x, d);
    double denom = 1.0 - c * n2;
    if (softness < 1e-15) softness = 1e-15;
    if (denom < softness) denom = softness;
    if (euc_grad) {
        double scale = 2.0 * beta * c / denom;
        for (size_t i = 0; i < d; i++) euc_grad[i] += scale * x[i];
    }
    return -beta * log(denom);
}

double wubu_riem_curvature_anneal(double c_start, double c_end, double progress,
                                  double c_min, double c_max)
{
    double p = progress;
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    double w = 0.5 * (1.0 + cos(k_pi * p));
    double c = c_end + (c_start - c_end) * w;
    return wubu_riem_curvature_cap(c, c_min, c_max);
}

double wubu_riem_curvature_floor_ladder(double base, double ratio, uint32_t shell,
                                        double c_min, double c_max)
{
    double r = (ratio > 0.0) ? ratio : 1.0;
    double c = base * pow(r, (double)shell);
    return wubu_riem_curvature_cap(c, c_min, c_max);
}

double wubu_riem_curvature_cap(double c, double c_min, double c_max)
{
    if (c_min > 0.0 && c < c_min) c = c_min;
    if (c_max > c_min && c > c_max) c = c_max;
    return c;
}

double wubu_riem_curvature_from_raw(double raw, double c_min)
{
    double sp;
    if (raw > 40.0) sp = raw;
    else if (raw < -40.0) sp = exp(-40.0);
    else sp = (raw > 0.0) ? (raw + log1p(exp(-raw))) : log1p(exp(raw));
    double c = c_min + sp;
    return (c > c_min) ? c : c_min;
}

double wubu_riem_curvature_grad_raw(double raw)
{
    if (raw >= 0.0) {
        double e = exp(-raw);
        return 1.0 / (1.0 + e);
    }
    double e = exp(raw);
    return e / (1.0 + e);
}

int wubu_riem_curvature_stats(const double *shell_c, size_t n_shells,
                              double rel_tol, double *out_min, double *out_max,
                              double *out_mean, double *out_spread,
                              bool *out_collapsed)
{
    if (!shell_c || n_shells == 0u) return -1;
    double mn = shell_c[0], mx = shell_c[0], sum = 0.0;
    for (size_t i = 0; i < n_shells; i++) {
        if (shell_c[i] < mn) mn = shell_c[i];
        if (shell_c[i] > mx) mx = shell_c[i];
        sum += shell_c[i];
    }
    double mean = sum / (double)n_shells;
    double spread = mx - mn;
    double denom = (fabs(mean) > 1e-15) ? fabs(mean) : 1e-15;
    if (out_min) *out_min = mn;
    if (out_max) *out_max = mx;
    if (out_mean) *out_mean = mean;
    if (out_spread) *out_spread = spread;
    if (out_collapsed) *out_collapsed = (spread <= rel_tol * denom);
    return 0;
}

/* ======================================================================== */
/* K-FAC Fisher scaling (W2500-2623 .. W2500-2625)                          */
/* ======================================================================== */

void wubu_riem_kfac_diag_scale(const double *g, const double *fisher_diag,
                               double *out, size_t n, double damping, double clip)
{
    if (!g || !fisher_diag || !out || n == 0u) return;
    double n2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double denom = fisher_diag[i] + damping;
        if (denom < 1e-15) denom = 1e-15;
        out[i] = g[i] / denom;
        n2 += out[i] * out[i];
    }
    if (clip > 0.0) {
        double nrm = sqrt(n2);
        if (nrm > clip && nrm > 1e-15) {
            double s = clip / nrm;
            for (size_t i = 0; i < n; i++) out[i] *= s;
        }
    }
}

int wubu_riem_spd_inv_root(const double *A, size_t n, double damping, double power,
                           size_t rank, int max_sweeps, double *out)
{
    if (!A || !out || n == 0u || max_sweeps <= 0) return -1;
    if (!(damping > 0.0) || !(power > 0.0)) return -1;
    if (rank == 0u || rank > n) rank = n;
    double *V = (double *)malloc(n * n * sizeof(double));
    double *w = (double *)malloc(n * sizeof(double));
    if (!V || !w) {
        free(V);
        free(w);
        return -2;
    }
    if (wubu_riem_jacobi_eigh(A, V, w, n, max_sweeps) != 0) {
        free(V);
        free(w);
        return -3;
    }
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double acc = 0.0;
            for (size_t k = 0; k < n; k++) {
                double val;
                if (k < rank) {
                    double wk = w[k];
                    if (wk < 0.0) wk = 0.0;
                    val = pow(wk + damping, -power);
                } else {
                    val = pow(damping, -power);
                }
                acc += V[i * n + k] * val * V[j * n + k];
            }
            out[i * n + j] = acc;
        }
    free(V);
    free(w);
    return 0;
}

int wubu_riem_kfac_factor_apply(const double *A, const double *B,
                                const double *G, double *out,
                                size_t rows, size_t cols,
                                double damping, double power, double clip,
                                int max_sweeps)
{
    if (!A || !B || !G || !out || rows == 0u || cols == 0u) return -1;
    if (!(damping > 0.0) || !(power > 0.0) || max_sweeps <= 0) return -1;
    double *VA = (double *)malloc(rows * rows * sizeof(double));
    double *wA = (double *)malloc(rows * sizeof(double));
    double *VB = (double *)malloc(cols * cols * sizeof(double));
    double *wB = (double *)malloc(cols * sizeof(double));
    double *t1 = (double *)malloc(rows * cols * sizeof(double));
    double *t2 = (double *)malloc(rows * cols * sizeof(double));
    if (!VA || !wA || !VB || !wB || !t1 || !t2) {
        free(VA); free(wA); free(VB); free(wB); free(t1); free(t2);
        return -2;
    }
    if (wubu_riem_jacobi_eigh(A, VA, wA, rows, max_sweeps) != 0 ||
        wubu_riem_jacobi_eigh(B, VB, wB, cols, max_sweeps) != 0) {
        free(VA); free(wA); free(VB); free(wB); free(t1); free(t2);
        return -3;
    }
    /* t1 = VA^T G VB */
    riem_mat_atb(VA, G, rows, rows, cols, t2);
    riem_mat_mul(t2, VB, rows, cols, cols, t1);
    for (size_t i = 0; i < rows; i++) {
        double ai = pow((wA[i] > 0.0 ? wA[i] : 0.0) + damping, -power);
        for (size_t j = 0; j < cols; j++) {
            double bj = pow((wB[j] > 0.0 ? wB[j] : 0.0) + damping, -power);
            t1[i * cols + j] *= ai * bj;
        }
    }
    /* out = VA t1 VB^T */
    riem_mat_mul(VA, t1, rows, rows, cols, t2);
    riem_mat_abt(t2, VB, rows, cols, cols, out);
    if (clip > 0.0) {
        double n2 = riem_norm2(out, rows * cols);
        double nrm = sqrt(n2);
        if (nrm > clip && nrm > 1e-15) {
            double s = clip / nrm;
            for (size_t i = 0; i < rows * cols; i++) out[i] *= s;
        }
    }
    free(VA); free(wA); free(VB); free(wB); free(t1); free(t2);
    return 0;
}

double wubu_riem_trust_clip(double *u, size_t n, double max_norm)
{
    if (!u || n == 0u) return 0.0;
    double nrm = sqrt(riem_norm2(u, n));
    if (max_norm > 0.0 && nrm > max_norm && nrm > 1e-15) {
        double s = max_norm / nrm;
        for (size_t i = 0; i < n; i++) u[i] *= s;
    }
    return nrm;
}

/* ======================================================================== */
/* Gradient-noise-scale controllers (W2500-2626 .. W2500-2628)              */
/* ======================================================================== */

void wubu_riem_noise_init(WuBuGradNoiseState *st, double beta)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->beta = (beta > 0.0 && beta < 1.0) ? beta : 0.9;
}

double wubu_riem_noise_observe(WuBuGradNoiseState *st, const double *g1,
                               const double *g2, size_t n)
{
    if (!st || !g1 || !g2 || n == 0u) return 0.0;
    double diff2 = 0.0, mean2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = g1[i] - g2[i];
        double m = 0.5 * (g1[i] + g2[i]);
        diff2 += d * d;
        mean2 += m * m;
    }
    double noise = (mean2 > 1e-18) ? (diff2 / (2.0 * mean2)) : 0.0;
    if (!isfinite(noise)) noise = 0.0;
    if (st->steps == 0u) {
        st->ema_noise = noise;
        st->ema_signal = mean2;
    } else {
        st->ema_noise = st->beta * st->ema_noise + (1.0 - st->beta) * noise;
        st->ema_signal = st->beta * st->ema_signal + (1.0 - st->beta) * mean2;
    }
    st->steps++;
    return noise;
}

uint32_t wubu_riem_noise_batch_next(const WuBuGradNoiseState *st, uint32_t cur_batch,
                                    uint32_t min_batch, uint32_t max_batch,
                                    double target_noise)
{
    if (!st || cur_batch == 0u) return cur_batch;
    if (min_batch == 0u) min_batch = 1u;
    if (max_batch < min_batch) max_batch = min_batch;
    uint32_t out = cur_batch;
    if (target_noise > 0.0) {
        if (st->ema_noise > 1.5 * target_noise) {
            if (out >= max_batch / 2u) out = max_batch;
            else out *= 2u;
            if (out > max_batch) out = max_batch;
        } else if (st->ema_noise < 0.5 * target_noise) {
            out = (out / 2u > min_batch) ? (out / 2u) : min_batch;
        }
    }
    if (out < min_batch) out = min_batch;
    if (out > max_batch) out = max_batch;
    return out;
}

double wubu_riem_noise_lr(const WuBuGradNoiseState *st, double base_lr,
                          double noise_ref, double min_ratio, double max_ratio)
{
    if (!st || noise_ref <= 0.0) return base_lr;
    if (min_ratio < 0.0) min_ratio = 0.0;
    if (max_ratio < min_ratio) max_ratio = min_ratio;
    double ratio = noise_ref / (noise_ref + st->ema_noise);
    if (ratio < min_ratio) ratio = min_ratio;
    if (ratio > max_ratio) ratio = max_ratio;
    return base_lr * ratio;
}

/* ======================================================================== */
/* Manifold EMA via Einstein midpoint (W2500-2629 .. W2500-2630)            */
/* ======================================================================== */

int wubu_riem_ema_init(WuBuRiemEma *st, size_t dim, double decay)
{
    if (!st || dim == 0u || !(decay >= 0.0 && decay < 1.0)) return -1;
    memset(st, 0, sizeof(*st));
    st->dim = dim;
    st->decay = decay;
    st->mean = (double *)calloc(dim, sizeof(double));
    if (!st->mean) return -2;
    return 0;
}

void wubu_riem_ema_destroy(WuBuRiemEma *st)
{
    if (!st) return;
    free(st->mean);
    memset(st, 0, sizeof(*st));
}

double wubu_riem_ema_effective_decay(uint64_t step, double decay)
{
    double warm = 1.0 - 1.0 / (double)(step + 1u);
    if (warm < 0.0) warm = 0.0;
    return (decay < warm) ? decay : warm;
}

int wubu_riem_ema_update(WuBuRiemEma *st, double c, const double *x)
{
    if (!st || !st->mean || !x) return -1;
    if (!st->initialized) {
        memcpy(st->mean, x, st->dim * sizeof(double));
        st->initialized = 1;
        st->steps = 1u;
        return 0;
    }
    double eff = wubu_riem_ema_effective_decay(st->steps, st->decay);
    const double *pts[2] = { st->mean, x };
    double wts[2] = { eff, 1.0 - eff };
    double *out = (double *)malloc(st->dim * sizeof(double));
    if (!out) return -2;
    if (wubu_riem_einstein_midpoint(c, pts, wts, 2u, out, st->dim) != 0) {
        free(out);
        return -2;
    }
    memcpy(st->mean, out, st->dim * sizeof(double));
    free(out);
    st->steps++;
    return 0;
}

void wubu_riem_ema_apply(const WuBuRiemEma *st, double c, double *x)
{
    (void)c;
    if (!st || !st->mean || !x || !st->initialized) return;
    memcpy(x, st->mean, st->dim * sizeof(double));
}

/* ======================================================================== */
/* Stability, line search, FD and telemetry (W2500-2631 .. W2500-2634)      */
/* ======================================================================== */

void wubu_riem_grad_clip_init(WuBuRiemGradClip *gc, double beta, double ratio,
                              double min_scale)
{
    if (!gc) return;
    memset(gc, 0, sizeof(*gc));
    gc->beta = (beta > 0.0 && beta < 1.0) ? beta : 0.9;
    gc->ratio = (ratio > 0.0) ? ratio : 2.0;
    gc->min_scale = (min_scale > 0.0 && min_scale <= 1.0) ? min_scale : 0.1;
}

double wubu_riem_grad_clip_scale(WuBuRiemGradClip *gc, double tangent_norm)
{
    if (!gc || !(tangent_norm >= 0.0) || !isfinite(tangent_norm)) return 1.0;
    if (gc->steps == 0u) {
        gc->ema = tangent_norm;
        gc->steps = 1u;
        return 1.0;
    }
    double cap = gc->ratio * gc->ema;
    double scale = 1.0;
    double effective = tangent_norm;
    if (cap > 1e-15 && tangent_norm > cap) {
        scale = cap / tangent_norm;
        if (scale < gc->min_scale) scale = gc->min_scale;
        effective = tangent_norm * scale;
    }
    gc->ema = gc->beta * gc->ema + (1.0 - gc->beta) * effective;
    gc->steps++;
    return scale;
}

int wubu_riem_line_search(double c, const double *x, const double *dir, size_t d,
                          double grad_dot_dir, double init_step, double c1,
                          double shrink, int max_iters, WuBuRiemObjectiveFn f,
                          void *ctx, double *out_x, double *out_step, double *out_f)
{
    if (!x || !dir || !f || d == 0u || init_step <= 0.0) return -1;
    if (!(shrink > 0.0 && shrink < 1.0) || max_iters <= 0) return -1;
    if (!(grad_dot_dir < 0.0)) return -2;
    double f0 = f(x, d, ctx);
    if (!isfinite(f0)) return -3;
    double *cand = (double *)malloc(d * sizeof(double));
    if (!cand) return -4;
    double *pt = (double *)malloc(d * sizeof(double));
    if (!pt) {
        free(cand);
        return -4;
    }
    double step = init_step;
    int rc = 1;
    for (int it = 0; it < max_iters; it++) {
        for (size_t i = 0; i < d; i++) cand[i] = step * dir[i];
        wubu_riem_exp_map(c, x, cand, pt, d);
        wubu_riem_project(c, pt, d, 1e-12);
        double fnew = f(pt, d, ctx);
        if (isfinite(fnew) && fnew <= f0 + c1 * step * grad_dot_dir) {
            if (out_x) memcpy(out_x, pt, d * sizeof(double));
            if (out_step) *out_step = step;
            if (out_f) *out_f = fnew;
            rc = 0;
            break;
        }
        step *= shrink;
    }
    free(pt);
    free(cand);
    return rc;
}

double wubu_riem_fd_gradient_check(const double *x, const double *euc_grad,
                                   size_t d, double eps, WuBuRiemObjectiveFn f,
                                   void *ctx)
{
    if (!x || !euc_grad || !f || d == 0u || eps <= 0.0) return NAN;
    double *xp = (double *)malloc(d * sizeof(double));
    if (!xp) return NAN;
    double max_err = 0.0;
    for (size_t i = 0; i < d; i++) {
        memcpy(xp, x, d * sizeof(double));
        xp[i] += eps;
        double fp = f(xp, d, ctx);
        memcpy(xp, x, d * sizeof(double));
        xp[i] -= eps;
        double fm = f(xp, d, ctx);
        if (!isfinite(fp) || !isfinite(fm)) {
            free(xp);
            return NAN;
        }
        double num = (fp - fm) / (2.0 * eps);
        double err = fabs(num - euc_grad[i]);
        if (err > max_err) max_err = err;
    }
    free(xp);
    return max_err;
}

double wubu_riem_fd_directional_check(double c, const double *x, const double *g_riem,
                                      const double *dir, size_t d, double eps,
                                      WuBuRiemObjectiveFn f, void *ctx)
{
    if (!x || !g_riem || !dir || !f || d == 0u || eps <= 0.0) return NAN;
    double *v = (double *)malloc(d * sizeof(double));
    double *xp = (double *)malloc(d * sizeof(double));
    double *xm = (double *)malloc(d * sizeof(double));
    if (!v || !xp || !xm) {
        free(v); free(xp); free(xm);
        return NAN;
    }
    double lam = wubu_riem_conformal(c, x, d);
    double inner = 0.0;
    for (size_t i = 0; i < d; i++) inner += g_riem[i] * dir[i];
    double analytic = lam * lam * inner;
    for (size_t i = 0; i < d; i++) v[i] = eps * dir[i];
    wubu_riem_exp_map(c, x, v, xp, d);
    for (size_t i = 0; i < d; i++) v[i] = -eps * dir[i];
    wubu_riem_exp_map(c, x, v, xm, d);
    wubu_riem_project(c, xp, d, 1e-12);
    wubu_riem_project(c, xm, d, 1e-12);
    double fp = f(xp, d, ctx);
    double fm = f(xm, d, ctx);
    free(v); free(xp); free(xm);
    if (!isfinite(fp) || !isfinite(fm)) return NAN;
    double num = (fp - fm) / (2.0 * eps);
    return fabs(num - analytic);
}

int wubu_riem_telemetry(double c, const double *x, const double *euc_grad,
                        size_t d, WuBuRiemTelemetry *out)
{
    if (!x || !out || d == 0u) return -1;
    double n2 = riem_norm2(x, d);
    double lam = wubu_riem_conformal(c, x, d);
    out->chi = sqrt(c) * sqrt(n2);
    out->conformal = lam;
    out->boundary_slack = 1.0 - c * n2;
    out->tangent_norm = euc_grad ? (sqrt(riem_norm2(euc_grad, d)) / lam) : 0.0;
    return 0;
}
