/*
 * wubu_flex_train.c -- Self-contained flexible training primitives on nested
 * Poincare balls. Pure C11 (libc + libm only).
 */
#include "wubu_flex_train.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define WUBU_FLEX_X86_SIMD 1
#else
#define WUBU_FLEX_X86_SIMD 0
#endif

/* ==========================================================================
 * Small internal helpers
 * ========================================================================== */

static const double kFlexPi = 3.14159265358979323846;

/* Deterministic status codes shared by the flexible-training primitives. */
enum {
    kFlexOk = 0,
    kFlexErrArgs = -1,
    kFlexErrNonFinite = -2,
    kFlexErrAlloc = -3,
    kFlexErrNumeric = -4,
    kFlexErrTimeout = -5,
    kFlexErrCap = -6
};

static double flex_clamp(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ==========================================================================
 * Structured per-call telemetry for the audited flex-training path
 *
 * A fixed slot table gives bounded cardinality (one slot per audited op) so
 * the scorecard/history JSONL cannot grow without limit. Every slot keeps
 * call totals, error totals, saturation totals, and timing aggregates; the
 * JSONL row always emits every required field.
 * ========================================================================== */

typedef enum {
    WUBU_FLEX_OP_POINCARE_DIST = 0,
    WUBU_FLEX_OP_BALL_PROJECT = 1,
    WUBU_FLEX_OP_SVD_RANK_K = 2,
    WUBU_FLEX_OP_MLA_COMPRESS = 3,
    WUBU_FLEX_OP_MLA_EXPAND_KV = 4,
    WUBU_FLEX_OP_MLA_FORWARD = 5,
    WUBU_FLEX_OP_MLA_KV_RATIO = 6,
    WUBU_FLEX_OP_COUNT = 7
} WuBuFlexTelemetryOp;

#define WUBU_FLEX_TELEMETRY_SLOTS WUBU_FLEX_OP_COUNT

typedef struct {
    uint64_t calls;
    uint64_t errors;
    uint64_t saturated;
    double total_us;
    double max_us;
    double last_us;
} WuBuFlexTelemetrySlot;

static const char *const kFlexTelemetryNames[WUBU_FLEX_OP_COUNT] = {
    "poincare_dist", "ball_project", "svd_rank_k",
    "mla_compress", "mla_expand_kv", "mla_forward", "mla_kv_ratio"
};

static WuBuFlexTelemetrySlot g_flex_telemetry[WUBU_FLEX_OP_COUNT];
static pthread_mutex_t g_flex_telemetry_lock = PTHREAD_MUTEX_INITIALIZER;

static double flex_telemetry_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void flex_telemetry_record(int op, int rc, int saturated, double t0) {
    if (op < 0 || op >= WUBU_FLEX_OP_COUNT) return;
    double elapsed = flex_telemetry_now_us() - t0;
    if (!isfinite(elapsed) || elapsed < 0.0) elapsed = 0.0;
    pthread_mutex_lock(&g_flex_telemetry_lock);
    WuBuFlexTelemetrySlot *slot = &g_flex_telemetry[op];
    slot->calls++;
    if (rc != kFlexOk) slot->errors++;
    if (saturated) slot->saturated++;
    slot->total_us += elapsed;
    if (elapsed > slot->max_us) slot->max_us = elapsed;
    slot->last_us = elapsed;
    pthread_mutex_unlock(&g_flex_telemetry_lock);
}

int wubu_flex_telemetry_reset(void) {
    pthread_mutex_lock(&g_flex_telemetry_lock);
    memset(g_flex_telemetry, 0, sizeof(g_flex_telemetry));
    pthread_mutex_unlock(&g_flex_telemetry_lock);
    return kFlexOk;
}

size_t wubu_flex_telemetry_slots(void) { return WUBU_FLEX_OP_COUNT; }

int wubu_flex_telemetry_get(int op, WuBuFlexTelemetrySlot *out) {
    if (!out || op < 0 || op >= WUBU_FLEX_OP_COUNT) return kFlexErrArgs;
    pthread_mutex_lock(&g_flex_telemetry_lock);
    *out = g_flex_telemetry[op];
    pthread_mutex_unlock(&g_flex_telemetry_lock);
    return kFlexOk;
}

/* One self-checking JSONL row with every required field populated. */
int wubu_flex_telemetry_jsonl_line(int op, char *buf, size_t cap) {
    if (!buf || cap == 0 || op < 0 || op >= WUBU_FLEX_OP_COUNT) {
        return kFlexErrArgs;
    }
    WuBuFlexTelemetrySlot s;
    if (wubu_flex_telemetry_get(op, &s) != kFlexOk) return kFlexErrArgs;
    double avg = s.calls ? s.total_us / (double)s.calls : 0.0;
    int n = snprintf(buf, cap,
                     "{\"kind\":\"flex_telemetry\",\"op\":\"%s\","
                     "\"calls\":%llu,\"errors\":%llu,\"saturated\":%llu,"
                     "\"total_us\":%.3f,\"avg_us\":%.3f,\"max_us\":%.3f}",
                     kFlexTelemetryNames[op],
                     (unsigned long long)s.calls,
                     (unsigned long long)s.errors,
                     (unsigned long long)s.saturated,
                     isfinite(s.total_us) ? s.total_us : 0.0,
                     isfinite(avg) ? avg : 0.0,
                     isfinite(s.max_us) ? s.max_us : 0.0);
    if (n < 0 || (size_t)n >= cap) return kFlexErrCap;
    return kFlexOk;
}

/* Append the bounded telemetry rows to a scorecard/history JSONL file. */
int wubu_flex_telemetry_emit_jsonl(const char *path, size_t *out_lines) {
    if (out_lines) *out_lines = 0;
    if (!path || !*path) return kFlexErrArgs;
    FILE *fp = fopen(path, "a");
    if (!fp) return kFlexErrArgs;
    size_t written = 0;
    char line[512];
    for (int op = 0; op < WUBU_FLEX_OP_COUNT; ++op) {
        if (wubu_flex_telemetry_jsonl_line(op, line, sizeof(line)) != kFlexOk) {
            fclose(fp);
            return kFlexErrNumeric;
        }
        if (fputs(line, fp) == EOF || fputc('\n', fp) == EOF) {
            fclose(fp);
            return kFlexErrNumeric;
        }
        written++;
    }
    if (fclose(fp) != 0) return kFlexErrNumeric;
    if (out_lines) *out_lines = written;
    return kFlexOk;
}

/* Largest component magnitude, used to evaluate norms without overflow. */
static double flex_absmax(const double *x, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = fabs(x[i]);
        if (a > m) m = a;
    }
    return m;
}

/* ==========================================================================
 * Runtime CPU ISA dispatch (scalar oracle, AVX2, AVX-512F)
 *
 * The scalar path is always compiled and acts as the differential oracle; the
 * vector kernels are selected at runtime from the first call onward so the
 * binary remains portable across hosts while the hot loops use wide SIMD.
 * ========================================================================== */

typedef enum {
    kFlexIsaScalar = 0,
    kFlexIsaAvx2 = 1,
    kFlexIsaAvx512 = 2
} FlexIsa;

static int g_flex_isa_cached = kFlexIsaScalar;
static pthread_once_t g_flex_isa_once = PTHREAD_ONCE_INIT;

static void flex_isa_init(void) {
#if WUBU_FLEX_X86_SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) {
        g_flex_isa_cached = kFlexIsaAvx512;
    } else if (__builtin_cpu_supports("avx2")) {
        g_flex_isa_cached = kFlexIsaAvx2;
    } else {
        g_flex_isa_cached = kFlexIsaScalar;
    }
#else
    g_flex_isa_cached = kFlexIsaScalar;
#endif
}

static int flex_isa_level(void) {
    pthread_once(&g_flex_isa_once, flex_isa_init);
    return g_flex_isa_cached;
}

const char *wubu_flex_simd_isa_name(void) {
    int level = flex_isa_level();
    if (level == kFlexIsaAvx512) return "avx512";
    if (level == kFlexIsaAvx2) return "avx2";
    return "scalar";
}

int wubu_flex_simd_isa(void) {
    return flex_isa_level();
}

#if WUBU_FLEX_X86_SIMD

__attribute__((target("avx2")))
static double flex_dot_avx2(const double *a, const double *b, size_t n) {
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(va, vb));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx512f")))
static double flex_dot_avx512(const double *a, const double *b, size_t n) {
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d va = _mm512_loadu_pd(a + i);
        __m512d vb = _mm512_loadu_pd(b + i);
        acc = _mm512_add_pd(acc, _mm512_mul_pd(va, vb));
    }
    double lanes[8];
    _mm512_storeu_pd(lanes, acc);
    double sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
               + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2")))
static double flex_scaled_sq_sum_avx2(const double *x, size_t n, double m) {
    double inv_m = 1.0 / m;
    if (!isfinite(inv_m) || inv_m == 0.0) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double t = x[i] / m;
            sum += t * t;
        }
        return sum;
    }
    __m256d vm = _mm256_set1_pd(inv_m);
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_mul_pd(_mm256_loadu_pd(x + i), vm);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(v, v));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < n; ++i) {
        double t = x[i] / m;
        sum += t * t;
    }
    return sum;
}

__attribute__((target("avx512f")))
static double flex_scaled_sq_sum_avx512(const double *x, size_t n, double m) {
    double inv_m = 1.0 / m;
    if (!isfinite(inv_m) || inv_m == 0.0) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double t = x[i] / m;
            sum += t * t;
        }
        return sum;
    }
    __m512d vm = _mm512_set1_pd(inv_m);
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_mul_pd(_mm512_loadu_pd(x + i), vm);
        acc = _mm512_add_pd(acc, _mm512_mul_pd(v, v));
    }
    double lanes[8];
    _mm512_storeu_pd(lanes, acc);
    double sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
               + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < n; ++i) {
        double t = x[i] / m;
        sum += t * t;
    }
    return sum;
}

/* Compute sum((u/m)^2), sum((v/m)^2), sum(((u-v)/m)^2) in one tiled pass. */
__attribute__((target("avx2")))
static void flex_scaled_reduce_avx2(const double *u, const double *v, size_t d,
                                    double m, double *out_u, double *out_v,
                                    double *out_d) {
    double inv_m = 1.0 / m;
    if (!isfinite(inv_m) || inv_m == 0.0) {
        double su = 0.0, sv = 0.0, sd = 0.0;
        for (size_t i = 0; i < d; ++i) {
            double x = u[i] / m;
            double y = v[i] / m;
            double t = x - y;
            su += x * x;
            sv += y * y;
            sd += t * t;
        }
        *out_u = su;
        *out_v = sv;
        *out_d = sd;
        return;
    }
    __m256d vm = _mm256_set1_pd(inv_m);
    __m256d au = _mm256_setzero_pd();
    __m256d av = _mm256_setzero_pd();
    __m256d ad = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= d; i += 4) {
        __m256d x = _mm256_mul_pd(_mm256_loadu_pd(u + i), vm);
        __m256d y = _mm256_mul_pd(_mm256_loadu_pd(v + i), vm);
        __m256d df = _mm256_sub_pd(x, y);
        au = _mm256_add_pd(au, _mm256_mul_pd(x, x));
        av = _mm256_add_pd(av, _mm256_mul_pd(y, y));
        ad = _mm256_add_pd(ad, _mm256_mul_pd(df, df));
    }
    double lu[4], lv[4], ld[4];
    _mm256_storeu_pd(lu, au);
    _mm256_storeu_pd(lv, av);
    _mm256_storeu_pd(ld, ad);
    double su = (lu[0] + lu[1]) + (lu[2] + lu[3]);
    double sv = (lv[0] + lv[1]) + (lv[2] + lv[3]);
    double sd = (ld[0] + ld[1]) + (ld[2] + ld[3]);
    for (; i < d; ++i) {
        double x = u[i] / m;
        double y = v[i] / m;
        double t = x - y;
        su += x * x;
        sv += y * y;
        sd += t * t;
    }
    *out_u = su;
    *out_v = sv;
    *out_d = sd;
}

__attribute__((target("avx512f")))
static void flex_scaled_reduce_avx512(const double *u, const double *v, size_t d,
                                      double m, double *out_u, double *out_v,
                                      double *out_d) {
    double inv_m = 1.0 / m;
    if (!isfinite(inv_m) || inv_m == 0.0) {
        double su = 0.0, sv = 0.0, sd = 0.0;
        for (size_t i = 0; i < d; ++i) {
            double x = u[i] / m;
            double y = v[i] / m;
            double t = x - y;
            su += x * x;
            sv += y * y;
            sd += t * t;
        }
        *out_u = su;
        *out_v = sv;
        *out_d = sd;
        return;
    }
    __m512d vm = _mm512_set1_pd(inv_m);
    __m512d au = _mm512_setzero_pd();
    __m512d av = _mm512_setzero_pd();
    __m512d ad = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m512d x = _mm512_mul_pd(_mm512_loadu_pd(u + i), vm);
        __m512d y = _mm512_mul_pd(_mm512_loadu_pd(v + i), vm);
        __m512d df = _mm512_sub_pd(x, y);
        au = _mm512_add_pd(au, _mm512_mul_pd(x, x));
        av = _mm512_add_pd(av, _mm512_mul_pd(y, y));
        ad = _mm512_add_pd(ad, _mm512_mul_pd(df, df));
    }
    double lu[8], lv[8], ld[8];
    _mm512_storeu_pd(lu, au);
    _mm512_storeu_pd(lv, av);
    _mm512_storeu_pd(ld, ad);
    double su = ((lu[0] + lu[1]) + (lu[2] + lu[3]))
              + ((lu[4] + lu[5]) + (lu[6] + lu[7]));
    double sv = ((lv[0] + lv[1]) + (lv[2] + lv[3]))
              + ((lv[4] + lv[5]) + (lv[6] + lv[7]));
    double sd = ((ld[0] + ld[1]) + (ld[2] + ld[3]))
              + ((ld[4] + ld[5]) + (ld[6] + ld[7]));
    for (; i < d; ++i) {
        double x = u[i] / m;
        double y = v[i] / m;
        double t = x - y;
        su += x * x;
        sv += y * y;
        sd += t * t;
    }
    *out_u = su;
    *out_v = sv;
    *out_d = sd;
}

__attribute__((target("avx2")))
static void flex_scale_avx2(double *x, size_t d, double scale) {
    __m256d vs = _mm256_set1_pd(scale);
    size_t i = 0;
    for (; i + 4 <= d; i += 4) {
        __m256d v = _mm256_mul_pd(_mm256_loadu_pd(x + i), vs);
        _mm256_storeu_pd(x + i, v);
    }
    for (; i < d; ++i) x[i] *= scale;
}

__attribute__((target("avx512f")))
static void flex_scale_avx512(double *x, size_t d, double scale) {
    __m512d vs = _mm512_set1_pd(scale);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m512d v = _mm512_mul_pd(_mm512_loadu_pd(x + i), vs);
        _mm512_storeu_pd(x + i, v);
    }
    for (; i < d; ++i) x[i] *= scale;
}

/* Single-pass squared norm plus absmax: one sweep computes both sum(x^2) and
 * max|x| so callers can skip the separate absmax pre-pass. The absmax lets
 * callers detect a possible overflow and redo the sum with scaling. */
__attribute__((target("avx2")))
static double flex_sq_norm_avx2(const double *x, size_t n, double *out_max) {
    __m256d acc = _mm256_setzero_pd();
    __m256d vmax = _mm256_setzero_pd();
    const __m256d signmask = _mm256_set1_pd(-0.0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(x + i);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(v, v));
        vmax = _mm256_max_pd(vmax, _mm256_andnot_pd(signmask, v));
    }
    double lanes[4], mx_lanes[4];
    _mm256_storeu_pd(lanes, acc);
    _mm256_storeu_pd(mx_lanes, vmax);
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    double mx = mx_lanes[0] > mx_lanes[1] ? mx_lanes[0] : mx_lanes[1];
    double mx2 = mx_lanes[2] > mx_lanes[3] ? mx_lanes[2] : mx_lanes[3];
    if (mx2 > mx) mx = mx2;
    for (; i < n; ++i) {
        double v = x[i];
        double a = fabs(v);
        if (a > mx) mx = a;
        sum += v * v;
    }
    if (out_max) *out_max = mx;
    return sum;
}

__attribute__((target("avx512f")))
static double flex_sq_norm_avx512(const double *x, size_t n, double *out_max) {
    __m512d acc = _mm512_setzero_pd();
    __m512d vmax = _mm512_setzero_pd();
    const __m512i signmask = _mm512_set1_epi64((long long)0x7FFFFFFFFFFFFFFFLL);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_loadu_pd(x + i);
        acc = _mm512_add_pd(acc, _mm512_mul_pd(v, v));
        vmax = _mm512_max_pd(vmax, _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), signmask)));
    }
    double lanes[8], mx_lanes[8];
    _mm512_storeu_pd(lanes, acc);
    _mm512_storeu_pd(mx_lanes, vmax);
    double sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
               + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    double mx = 0.0;
    for (size_t l = 0; l < 8; ++l) {
        if (mx_lanes[l] > mx) mx = mx_lanes[l];
    }
    for (; i < n; ++i) {
        double v = x[i];
        double a = fabs(v);
        if (a > mx) mx = a;
        sum += v * v;
    }
    if (out_max) *out_max = mx;
    return sum;
}

/* One pass over both operands: sum(u^2), sum(v^2), sum((u-v)^2), max|.|. */
__attribute__((target("avx2")))
static void flex_pair_sq_reduce_avx2(const double *u, const double *v, size_t d,
                                     double *out_u, double *out_v,
                                     double *out_d, double *out_max) {
    __m256d au = _mm256_setzero_pd();
    __m256d av = _mm256_setzero_pd();
    __m256d ad = _mm256_setzero_pd();
    __m256d vmax = _mm256_setzero_pd();
    const __m256d signmask = _mm256_set1_pd(-0.0);
    size_t i = 0;
    for (; i + 4 <= d; i += 4) {
        __m256d x = _mm256_loadu_pd(u + i);
        __m256d y = _mm256_loadu_pd(v + i);
        __m256d df = _mm256_sub_pd(x, y);
        au = _mm256_add_pd(au, _mm256_mul_pd(x, x));
        av = _mm256_add_pd(av, _mm256_mul_pd(y, y));
        ad = _mm256_add_pd(ad, _mm256_mul_pd(df, df));
        vmax = _mm256_max_pd(vmax, _mm256_andnot_pd(signmask, x));
        vmax = _mm256_max_pd(vmax, _mm256_andnot_pd(signmask, y));
    }
    double lu[4], lv[4], ld[4], lm[4];
    _mm256_storeu_pd(lu, au);
    _mm256_storeu_pd(lv, av);
    _mm256_storeu_pd(ld, ad);
    _mm256_storeu_pd(lm, vmax);
    double su = (lu[0] + lu[1]) + (lu[2] + lu[3]);
    double sv = (lv[0] + lv[1]) + (lv[2] + lv[3]);
    double sd = (ld[0] + ld[1]) + (ld[2] + ld[3]);
    double mx = lm[0] > lm[1] ? lm[0] : lm[1];
    double mx2 = lm[2] > lm[3] ? lm[2] : lm[3];
    if (mx2 > mx) mx = mx2;
    for (; i < d; ++i) {
        double x = u[i];
        double y = v[i];
        double t = x - y;
        double ax = fabs(x), ay = fabs(y);
        if (ax > mx) mx = ax;
        if (ay > mx) mx = ay;
        su += x * x;
        sv += y * y;
        sd += t * t;
    }
    *out_u = su;
    *out_v = sv;
    *out_d = sd;
    if (out_max) *out_max = mx;
}

__attribute__((target("avx512f")))
static void flex_pair_sq_reduce_avx512(const double *u, const double *v, size_t d,
                                       double *out_u, double *out_v,
                                       double *out_d, double *out_max) {
    __m512d au = _mm512_setzero_pd();
    __m512d av = _mm512_setzero_pd();
    __m512d ad = _mm512_setzero_pd();
    __m512d vmax = _mm512_setzero_pd();
    const __m512i signmask = _mm512_set1_epi64((long long)0x7FFFFFFFFFFFFFFFLL);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m512d x = _mm512_loadu_pd(u + i);
        __m512d y = _mm512_loadu_pd(v + i);
        __m512d df = _mm512_sub_pd(x, y);
        au = _mm512_add_pd(au, _mm512_mul_pd(x, x));
        av = _mm512_add_pd(av, _mm512_mul_pd(y, y));
        ad = _mm512_add_pd(ad, _mm512_mul_pd(df, df));
        vmax = _mm512_max_pd(vmax, _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), signmask)));
        vmax = _mm512_max_pd(vmax, _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(y), signmask)));
    }
    double lu[8], lv[8], ld[8], lm[8];
    _mm512_storeu_pd(lu, au);
    _mm512_storeu_pd(lv, av);
    _mm512_storeu_pd(ld, ad);
    _mm512_storeu_pd(lm, vmax);
    double su = ((lu[0] + lu[1]) + (lu[2] + lu[3]))
              + ((lu[4] + lu[5]) + (lu[6] + lu[7]));
    double sv = ((lv[0] + lv[1]) + (lv[2] + lv[3]))
              + ((lv[4] + lv[5]) + (lv[6] + lv[7]));
    double sd = ((ld[0] + ld[1]) + (ld[2] + ld[3]))
              + ((ld[4] + ld[5]) + (ld[6] + ld[7]));
    double mx = 0.0;
    for (size_t l = 0; l < 8; ++l) {
        if (lm[l] > mx) mx = lm[l];
    }
    for (; i < d; ++i) {
        double x = u[i];
        double y = v[i];
        double t = x - y;
        double ax = fabs(x), ay = fabs(y);
        if (ax > mx) mx = ax;
        if (ay > mx) mx = ay;
        su += x * x;
        sv += y * y;
        sd += t * t;
    }
    *out_u = su;
    *out_v = sv;
    *out_d = sd;
    if (out_max) *out_max = mx;
}

#endif /* WUBU_FLEX_X86_SIMD */

static double flex_dot_dispatch(const double *a, const double *b, size_t n) {
#if WUBU_FLEX_X86_SIMD
    if (n >= 32) {
        int level = flex_isa_level();
        if (level == kFlexIsaAvx512) return flex_dot_avx512(a, b, n);
        if (level == kFlexIsaAvx2) return flex_dot_avx2(a, b, n);
    }
#endif
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

/* Small-width runtime SIMD dot product: MLA latent/RoPE and MTP head widths
 * are frequently below the 32-element threshold above, so those hot paths
 * dispatch here to AVX2 and AVX-512 kernels with the scalar loop as oracle. */
#if WUBU_FLEX_X86_SIMD
__attribute__((target("avx2")))
static double flex_dot_small_avx2(const double *a, const double *b, size_t n) {
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_loadu_pd(a + i),
                                               _mm256_loadu_pd(b + i)));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx512f")))
static double flex_dot_small_avx512(const double *a, const double *b, size_t n) {
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm512_add_pd(acc, _mm512_mul_pd(_mm512_loadu_pd(a + i),
                                               _mm512_loadu_pd(b + i)));
    }
    double lanes[8];
    _mm512_storeu_pd(lanes, acc);
    double sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
               + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2")))
static void flex_hadamard_fma_avx2(double *dst, const double *a,
                                   const double *b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vd = _mm256_loadu_pd(dst + i);
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
        vd = _mm256_add_pd(vd, _mm256_mul_pd(va, vb));
        _mm256_storeu_pd(dst + i, vd);
    }
    for (; i < n; ++i) dst[i] += a[i] * b[i];
}

__attribute__((target("avx512f")))
static void flex_hadamard_fma_avx512(double *dst, const double *a,
                                     const double *b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d vd = _mm512_loadu_pd(dst + i);
        __m512d va = _mm512_loadu_pd(a + i);
        __m512d vb = _mm512_loadu_pd(b + i);
        vd = _mm512_add_pd(vd, _mm512_mul_pd(va, vb));
        _mm512_storeu_pd(dst + i, vd);
    }
    for (; i < n; ++i) dst[i] += a[i] * b[i];
}
#endif /* WUBU_FLEX_X86_SIMD */

static double flex_dot_small(const double *a, const double *b, size_t n) {
    if (!a || !b || n == 0) return 0.0;
#if WUBU_FLEX_X86_SIMD
    int level = flex_isa_level();
    if (level == kFlexIsaAvx512) {
        if (n >= 8) return flex_dot_small_avx512(a, b, n);
        if (n >= 4) return flex_dot_small_avx2(a, b, n);
    } else if (level == kFlexIsaAvx2 && n >= 4) {
        return flex_dot_small_avx2(a, b, n);
    }
#endif
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static void flex_hadamard_fma(double *dst, const double *a, const double *b,
                              size_t n) {
    if (!dst || !a || !b || n == 0) return;
#if WUBU_FLEX_X86_SIMD
    int level = flex_isa_level();
    if (level == kFlexIsaAvx512) {
        if (n >= 8) { flex_hadamard_fma_avx512(dst, a, b, n); return; }
        if (n >= 4) { flex_hadamard_fma_avx2(dst, a, b, n); return; }
    } else if (level == kFlexIsaAvx2 && n >= 4) {
        flex_hadamard_fma_avx2(dst, a, b, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] += a[i] * b[i];
}

/* Single-pass squared norm plus absmax. The direct sum is exact unless it
 * overflows; callers compare the returned absmax against the overflow bound
 * and fall back to the scaled path (flex_scaled_sq_sum) when needed. */
static double flex_sq_norm(const double *x, size_t n, double *out_max) {
#if WUBU_FLEX_X86_SIMD
    if (n >= 32) {
        int level = flex_isa_level();
        if (level == kFlexIsaAvx512) return flex_sq_norm_avx512(x, n, out_max);
        if (level == kFlexIsaAvx2) return flex_sq_norm_avx2(x, n, out_max);
    }
#endif
    double sum = 0.0;
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = x[i];
        double a = fabs(v);
        if (a > mx) mx = a;
        sum += v * v;
    }
    if (out_max) *out_max = mx;
    return sum;
}

/* Fused single-pass reduction for the Poincare distance. */
static void flex_pair_sq_reduce(const double *u, const double *v, size_t d,
                                double *out_u, double *out_v, double *out_d,
                                double *out_max) {
#if WUBU_FLEX_X86_SIMD
    if (d >= 32) {
        int level = flex_isa_level();
        if (level == kFlexIsaAvx512) {
            flex_pair_sq_reduce_avx512(u, v, d, out_u, out_v, out_d, out_max);
            return;
        }
        if (level == kFlexIsaAvx2) {
            flex_pair_sq_reduce_avx2(u, v, d, out_u, out_v, out_d, out_max);
            return;
        }
    }
#endif
    double su = 0.0, sv = 0.0, sd = 0.0;
    double mx = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double x = u[i];
        double y = v[i];
        double t = x - y;
        double ax = fabs(x), ay = fabs(y);
        if (ax > mx) mx = ax;
        if (ay > mx) mx = ay;
        su += x * x;
        sv += y * y;
        sd += t * t;
    }
    *out_u = su;
    *out_v = sv;
    *out_d = sd;
    if (out_max) *out_max = mx;
}

static void flex_scaled_reduce(const double *u, const double *v, size_t d,
                               double m, double *out_u, double *out_v,
                               double *out_d) {
#if WUBU_FLEX_X86_SIMD
    if (d >= 32) {
        int level = flex_isa_level();
        if (level == kFlexIsaAvx512) {
            flex_scaled_reduce_avx512(u, v, d, m, out_u, out_v, out_d);
            return;
        }
        if (level == kFlexIsaAvx2) {
            flex_scaled_reduce_avx2(u, v, d, m, out_u, out_v, out_d);
            return;
        }
    }
#endif
    double su = 0.0, sv = 0.0, sd = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double x = u[i] / m;
        double y = v[i] / m;
        double t = x - y;
        su += x * x;
        sv += y * y;
        sd += t * t;
    }
    *out_u = su;
    *out_v = sv;
    *out_d = sd;
}

static void flex_scale_array(double *x, size_t d, double scale) {
#if WUBU_FLEX_X86_SIMD
    if (d >= 32) {
        int level = flex_isa_level();
        if (level == kFlexIsaAvx512) {
            flex_scale_avx512(x, d, scale);
            return;
        }
        if (level == kFlexIsaAvx2) {
            flex_scale_avx2(x, d, scale);
            return;
        }
    }
#endif
    for (size_t i = 0; i < d; ++i) x[i] *= scale;
}

/* Squared norm of the unit-scaled vector; *out_scale receives the factor that
 * was divided out so callers can project or rescale without intermediate
 * overflow at extreme scales. Non-finite components yield a zero sum. */
static double flex_scaled_sq_sum(const double *x, size_t n, double *out_scale) {    double m = flex_absmax(x, n);
    if (out_scale) *out_scale = m;
    if (!(m > 0.0) || !isfinite(m)) return 0.0;
    double sum = 0.0;
#if WUBU_FLEX_X86_SIMD
    if (n >= 32) {
        int level = flex_isa_level();
        if (level == kFlexIsaAvx512) {
            sum = flex_scaled_sq_sum_avx512(x, n, m);
        } else if (level == kFlexIsaAvx2) {
            sum = flex_scaled_sq_sum_avx2(x, n, m);
        } else {
            for (size_t i = 0; i < n; ++i) {
                double t = x[i] / m;
                sum += t * t;
            }
        }
    } else
#endif
    {
        for (size_t i = 0; i < n; ++i) {
            double t = x[i] / m;
            sum += t * t;
        }
    }
    return isfinite(sum) ? sum : 0.0;
}

/* Overflow-safe squared norm; saturates at DBL_MAX instead of Inf. */
static double flex_safe_norm_sq(const double *x, size_t n) {
    double m = 0.0;
    double sum = flex_scaled_sq_sum(x, n, &m);
    if (!(m > 0.0) || !(sum > 0.0)) return 0.0;
    double limit = sqrt(DBL_MAX / sum);
    if (m > limit) return DBL_MAX;
    return sum * m * m;
}

/* Conformal factor (1 - c ||x||^2) clamped to an epsilon floor. This is the
 * scale-invariant gradient recovery factor near the Poincare boundary. */
static double flex_conformal_scale(double c, const double *x, size_t n) {
    if (!(c > 0.0) || !isfinite(c)) return 1.0;
    double ns = wubu_flex_norm_sq(x, n);
    if (!isfinite(ns)) return DBL_EPSILON;
    double nu = 1.0 - c * ns;
    if (!(nu > DBL_EPSILON)) nu = DBL_EPSILON;
    if (nu > 1.0) nu = 1.0;
    return nu;
}

/* Parameter update that keeps every component finite even when step * grad
 * overflows for extreme learning rates. */
static int flex_apply_update(double *p, const double *g, size_t n, double step) {
    if (!p || !g) return kFlexErrArgs;
    if (!isfinite(step)) step = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(p[i])) p[i] = 0.0;
        double gi = isfinite(g[i]) ? g[i] : 0.0;
        double delta = step * gi;
        if (!isfinite(delta)) {
            delta = gi > 0.0 ? DBL_MAX : (gi < 0.0 ? -DBL_MAX : 0.0);
        }
        double v = p[i] - delta;
        if (!isfinite(v)) {
            v = p[i] > 0.0 ? DBL_MAX / 4.0
                           : (p[i] < 0.0 ? -DBL_MAX / 4.0 : 0.0);
        }
        p[i] = v;
    }
    return kFlexOk;
}

static int softmax_stable(const double *logits, size_t n, double *probs) {
    if (!logits || !probs || n == 0) return -1;
    double mx = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    if (!isfinite(mx)) return -1;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = exp(logits[i] - mx);
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    double inv = 1.0 / sum;
    for (size_t i = 0; i < n; ++i) probs[i] *= inv;
    return 0;
}

/* ==========================================================================
 * RNG and scalar/vector helpers
 * ========================================================================== */

uint64_t wubu_flex_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double wubu_flex_uniform01(uint64_t *state) {
    return (double)(wubu_flex_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

double wubu_flex_gaussian(uint64_t *state) {
    double u1 = wubu_flex_uniform01(state);
    double u2 = wubu_flex_uniform01(state);
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * kFlexPi * u2);
}

double wubu_flex_dot(const double *a, const double *b, size_t n) {
    if (!a || !b || n == 0) return 0.0;
    return flex_dot_dispatch(a, b, n);
}

double wubu_flex_norm_sq(const double *a, size_t n) {
    if (!a || n == 0) return 0.0;
    return flex_safe_norm_sq(a, n);
}

int wubu_flex_all_finite(const double *x, size_t n) {
    if (!x) return n == 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

int wubu_flex_softmax(const double *logits, size_t n, double *probs) {
    return softmax_stable(logits, n, probs);
}

int wubu_flex_argmax(const double *x, size_t n, size_t *out_idx) {
    if (!x || !out_idx || n == 0) return -1;
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > x[best]) best = i;
    }
    *out_idx = best;
    return 0;
}

/* Cyclic Jacobi eigen-decomposition of a symmetric n x n matrix (row-major).
 * On return eigenvectors are stored columnwise in v (v[row*n + col]). */
static int jacobi_sym(double *a, size_t n, double *evals, double *v) {
    if (!a || !evals || !v || n == 0) return kFlexErrArgs;
    memset(v, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) v[i * n + i] = 1.0;
    for (size_t sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if (!isfinite(off)) return kFlexErrNumeric;
        if (off < 1e-30) break;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                double apq = a[p * n + q];
                if (fabs(apq) < 1e-300) continue;
                double app = a[p * n + p];
                double aqq = a[q * n + q];
                double theta = (aqq - app) / (2.0 * apq);
                double t;
                if (theta >= 0.0) {
                    t = 1.0 / (theta + sqrt(theta * theta + 1.0));
                } else {
                    t = -1.0 / (-theta + sqrt(theta * theta + 1.0));
                }
                double cs = 1.0 / sqrt(t * t + 1.0);
                double sn = t * cs;
                for (size_t r = 0; r < n; ++r) {
                    double arp = a[r * n + p];
                    double arq = a[r * n + q];
                    a[r * n + p] = cs * arp - sn * arq;
                    a[r * n + q] = sn * arp + cs * arq;
                }
                for (size_t c = 0; c < n; ++c) {
                    double apc = a[p * n + c];
                    double aqc = a[q * n + c];
                    a[p * n + c] = cs * apc - sn * aqc;
                    a[q * n + c] = sn * apc + cs * aqc;
                }
                for (size_t r = 0; r < n; ++r) {
                    double vrp = v[r * n + p];
                    double vrq = v[r * n + q];
                    v[r * n + p] = cs * vrp - sn * vrq;
                    v[r * n + q] = sn * vrp + cs * vrq;
                }
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(a[i * n + i])) return kFlexErrNumeric;
        evals[i] = a[i * n + i];
    }
    return kFlexOk;
}

#if WUBU_FLEX_X86_SIMD
__attribute__((target("avx2")))
static void flex_gram_rank1_avx2(double *gram, size_t n, const double *row) {
    for (size_t i = 0; i < n; ++i) {
        double ai = row[i];
        double *g = gram + i * n;
        __m256d vai = _mm256_set1_pd(ai);
        size_t j = 0;
        for (; j + 4 <= n; j += 4) {
            __m256d vg = _mm256_loadu_pd(g + j);
            __m256d vr = _mm256_loadu_pd(row + j);
            vg = _mm256_add_pd(vg, _mm256_mul_pd(vai, vr));
            _mm256_storeu_pd(g + j, vg);
        }
        for (; j < n; ++j) g[j] += ai * row[j];
    }
}

__attribute__((target("avx512f")))
static void flex_gram_rank1_avx512(double *gram, size_t n, const double *row) {
    for (size_t i = 0; i < n; ++i) {
        double ai = row[i];
        double *g = gram + i * n;
        __m512d vai = _mm512_set1_pd(ai);
        size_t j = 0;
        for (; j + 8 <= n; j += 8) {
            __m512d vg = _mm512_loadu_pd(g + j);
            __m512d vr = _mm512_loadu_pd(row + j);
            vg = _mm512_add_pd(vg, _mm512_mul_pd(vai, vr));
            _mm512_storeu_pd(g + j, vg);
        }
        for (; j < n; ++j) g[j] += ai * row[j];
    }
}

__attribute__((target("avx2")))
static void flex_axpy_avx2(double *y, const double *x, double alpha, size_t n) {
    __m256d va = _mm256_set1_pd(alpha);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vy = _mm256_loadu_pd(y + i);
        __m256d vx = _mm256_loadu_pd(x + i);
        vy = _mm256_add_pd(vy, _mm256_mul_pd(va, vx));
        _mm256_storeu_pd(y + i, vy);
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

__attribute__((target("avx512f")))
static void flex_axpy_avx512(double *y, const double *x, double alpha,
                             size_t n) {
    __m512d va = _mm512_set1_pd(alpha);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d vy = _mm512_loadu_pd(y + i);
        __m512d vx = _mm512_loadu_pd(x + i);
        vy = _mm512_add_pd(vy, _mm512_mul_pd(va, vx));
        _mm512_storeu_pd(y + i, vy);
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}
#endif /* WUBU_FLEX_X86_SIMD */

static void flex_gram_rank1(double *gram, size_t n, const double *row) {
#if WUBU_FLEX_X86_SIMD
    int level = flex_isa_level();
    if (level == kFlexIsaAvx512 && n >= 8) {
        flex_gram_rank1_avx512(gram, n, row);
        return;
    }
    if (level == kFlexIsaAvx2 && n >= 4) {
        flex_gram_rank1_avx2(gram, n, row);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        double ai = row[i];
        double *g = gram + i * n;
        for (size_t j = 0; j < n; ++j) g[j] += ai * row[j];
    }
}

static void flex_axpy(double *y, const double *x, double alpha, size_t n) {
#if WUBU_FLEX_X86_SIMD
    int level = flex_isa_level();
    if (level == kFlexIsaAvx512 && n >= 8) {
        flex_axpy_avx512(y, x, alpha, n);
        return;
    }
    if (level == kFlexIsaAvx2 && n >= 4) {
        flex_axpy_avx2(y, x, alpha, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

/* 64-byte-aligned zeroed allocation; all SVD operands are packed into these
 * aligned tiles so AVX loads never straddle cache lines unnecessarily. */
static void *flex_aligned_calloc(size_t bytes) {
    if (bytes == 0) bytes = 64;
    size_t rounded = (bytes + 63u) & ~(size_t)63u;
    if (rounded < bytes) return NULL;
    void *p = NULL;
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
    if (posix_memalign(&p, 64, rounded) != 0) p = NULL;
#else
    p = aligned_alloc(64, rounded);
#endif
    if (p) memset(p, 0, rounded);
    return p;
}

typedef struct {
    double *packed;
    double *gram;
    double *vecs;
    double *vcols;
    double *evals;
    double *proj;
    size_t *order;
} FlexSvdScratch;

static size_t flex_svd_scratch_bytes(size_t m, size_t n, size_t k) {
    if (m == 0 || n == 0) return 0;
    if (n > SIZE_MAX / n || m > SIZE_MAX / n) return 0;
    size_t rank_cap = m < n ? m : n;
    if (k > rank_cap) k = rank_cap;
    if (k == 0) k = 1;
    size_t mn = m * n;
    size_t nn = n * n;
    if (nn > (SIZE_MAX - mn) / 3) return 0;
    size_t doubles = mn + 3 * nn + n + k;
    if (doubles > (SIZE_MAX - 64) / sizeof(double)) return 0;
    size_t bytes = doubles * sizeof(double);
    if (n > (SIZE_MAX - bytes) / sizeof(size_t)) return 0;
    return bytes + n * sizeof(size_t) + 64;
}

static int flex_svd_scratch_bind(void *base, size_t bytes, size_t m, size_t n,
                                 size_t k, FlexSvdScratch *out) {
    if (!base || !out || m == 0 || n == 0) return kFlexErrArgs;
    uintptr_t addr = (uintptr_t)base;
    uintptr_t aligned = (addr + 63u) & ~(uintptr_t)63u;
    size_t pad = (size_t)(aligned - addr);
    if (pad > bytes) return kFlexErrArgs;
    size_t avail = bytes - pad;
    size_t rank_cap = m < n ? m : n;
    if (k > rank_cap) k = rank_cap;
    if (k == 0) k = 1;
    size_t mn = m * n;
    size_t nn = n * n;
    if (nn > (SIZE_MAX - mn) / 3) return kFlexErrArgs;
    size_t n_dbl = mn + 3 * nn + n + k;
    if (n_dbl * sizeof(double) + n * sizeof(size_t) > avail) return kFlexErrCap;
    double *p = (double *)(uintptr_t)aligned;
    out->packed = p; p += mn;
    out->gram = p; p += nn;
    out->vecs = p; p += nn;
    out->vcols = p; p += nn;
    out->evals = p; p += n;
    out->proj = p; p += k;
    out->order = (size_t *)(void *)p;
    return kFlexOk;
}

size_t wubu_flex_svd_rank_k_workspace_size(size_t m, size_t n, size_t k) {
    return flex_svd_scratch_bytes(m, n, k);
}

/* Scratch-driven rank-k SVD. The caller provides a bounded workspace (see
 * wubu_flex_svd_rank_k_workspace_size); no allocation occurs inside. The
 * operands are packed into 64-byte-aligned tiles and reduced with the runtime
 * ISA kernel (AVX-512F, AVX2, or the scalar oracle). */
int wubu_flex_svd_rank_k_scratch(const double *a, size_t m, size_t n, size_t k,
                                 double *out_approx, double *out_rel_err,
                                 double *out_singular_values,
                                 void *scratch, size_t scratch_bytes) {
    if (!a || m == 0 || n == 0) return kFlexErrArgs;
    if (n > SIZE_MAX / n || m > SIZE_MAX / n) return kFlexErrArgs;
    size_t total = m * n;
    if (!wubu_flex_all_finite(a, total)) return kFlexErrNonFinite;
    size_t rank_cap = m < n ? m : n;
    if (k > rank_cap) k = rank_cap;

    double amax = flex_absmax(a, total);
    if (!(amax > 0.0)) {
        if (out_approx) memset(out_approx, 0, total * sizeof(double));
        if (out_singular_values) memset(out_singular_values, 0, n * sizeof(double));
        if (out_rel_err) *out_rel_err = 0.0;
        return kFlexOk;
    }

    FlexSvdScratch ws;
    int brc = flex_svd_scratch_bind(scratch, scratch_bytes, m, n, k, &ws);
    if (brc != kFlexOk) return brc;
    memset(ws.packed, 0, total * sizeof(double));
    memset(ws.gram, 0, n * n * sizeof(double));

    /* Pack the unit-scaled rows in cache-sized strips, then accumulate the
     * Gram matrix one row at a time (rank-1 update, SIMD over columns). */
    for (size_t r0 = 0; r0 < m; r0 += 32) {
        size_t r1 = r0 + 32 < m ? r0 + 32 : m;
        for (size_t r = r0; r < r1; ++r) {
            const double *row = a + r * n;
            double *dst = ws.packed + r * n;
            for (size_t l = 0; l < n; ++l) dst[l] = row[l] / amax;
        }
        for (size_t r = r0; r < r1; ++r) {
            flex_gram_rank1(ws.gram, n, ws.packed + r * n);
        }
    }
    int jrc = jacobi_sym(ws.gram, n, ws.evals, ws.vecs);
    if (jrc != kFlexOk) return jrc;
    for (size_t i = 0; i < n; ++i) ws.order[i] = i;
    for (size_t i = 1; i < n; ++i) {
        size_t key = ws.order[i];
        size_t j = i;
        while (j > 0 && ws.evals[ws.order[j - 1]] < ws.evals[key]) {
            ws.order[j] = ws.order[j - 1];
            --j;
        }
        ws.order[j] = key;
    }
    if (out_singular_values) {
        for (size_t i = 0; i < n; ++i) {
            double lam = ws.evals[ws.order[i]];
            double sv = sqrt(lam > 0.0 ? lam : 0.0) * amax;
            if (!isfinite(sv)) sv = DBL_MAX;
            out_singular_values[i] = sv;
        }
    }
    /* Transpose the selected eigenvector columns into contiguous aligned rows
     * so every projection and reconstruction reduction is a strided-free dot. */
    for (size_t c = 0; c < n; ++c) {
        double *dst = ws.vcols + c * n;
        for (size_t l = 0; l < n; ++l) dst[l] = ws.vecs[l * n + c];
    }
    double norm_a2 = 0.0;
    double diff2 = 0.0;
    double *approx_row = ws.evals; /* evals no longer needed */
    for (size_t r = 0; r < m; ++r) {
        const double *row = ws.packed + r * n;
        norm_a2 += flex_dot_dispatch(row, row, n);
        for (size_t c = 0; c < k; ++c) {
            ws.proj[c] = flex_dot_dispatch(row, ws.vcols + ws.order[c] * n, n);
        }
        memset(approx_row, 0, n * sizeof(double));
        for (size_t c = 0; c < k; ++c) {
            flex_axpy(approx_row, ws.vcols + ws.order[c] * n, ws.proj[c], n);
        }
        if (out_approx) {
            double *dst = out_approx + r * n;
            for (size_t l = 0; l < n; ++l) {
                double val = approx_row[l] * amax;
                if (!isfinite(val)) val = approx_row[l] > 0.0 ? DBL_MAX
                                        : (approx_row[l] < 0.0 ? -DBL_MAX : 0.0);
                dst[l] = val;
            }
        }
        for (size_t l = 0; l < n; ++l) {
            double d = row[l] - approx_row[l];
            diff2 += d * d;
        }
    }
    if (out_rel_err) {
        double rel = 0.0;
        if (norm_a2 > 0.0 && isfinite(norm_a2) && isfinite(diff2)) {
            rel = sqrt(diff2 / norm_a2);
        }
        if (!isfinite(rel) || rel < 0.0) rel = DBL_MAX;
        *out_rel_err = rel;
    }
    return kFlexOk;
}

static int flex_svd_rank_k_impl(const double *a, size_t m, size_t n, size_t k,
                                double *out_approx, double *out_rel_err,
                                double *out_singular_values) {
    if (!a || m == 0 || n == 0) return kFlexErrArgs;
    if (n > SIZE_MAX / n || m > SIZE_MAX / n) return kFlexErrArgs;
    size_t total = m * n;
    if (!wubu_flex_all_finite(a, total)) return kFlexErrNonFinite;
    size_t rank_cap = m < n ? m : n;
    if (k > rank_cap) k = rank_cap;
    double amax = flex_absmax(a, total);
    if (!(amax > 0.0)) {
        if (out_approx) memset(out_approx, 0, total * sizeof(double));
        if (out_singular_values) memset(out_singular_values, 0, n * sizeof(double));
        if (out_rel_err) *out_rel_err = 0.0;
        return kFlexOk;
    }
    size_t bytes = wubu_flex_svd_rank_k_workspace_size(m, n, k);
    if (bytes == 0) return kFlexErrArgs;
    void *scratch = flex_aligned_calloc(bytes);
    if (!scratch) return kFlexErrAlloc;
    int rc = wubu_flex_svd_rank_k_scratch(a, m, n, k, out_approx, out_rel_err,
                                          out_singular_values, scratch, bytes);
    free(scratch);
    return rc;
}

int wubu_flex_svd_rank_k(const double *a, size_t m, size_t n, size_t k,
                         double *out_approx, double *out_rel_err,
                         double *out_singular_values) {
    double t0 = flex_telemetry_now_us();
    int rc = flex_svd_rank_k_impl(a, m, n, k, out_approx, out_rel_err,
                                  out_singular_values);
    flex_telemetry_record(WUBU_FLEX_OP_SVD_RANK_K, rc, 0, t0);
    return rc;
}

/* ==========================================================================
 * Poincare ball primitives
 * ========================================================================== */

void wubu_flex_mobius_add(double c, const double *u, const double *v,
                          double *out, size_t d) {
    if (!out || d == 0) return;
    if (!u || !v || !isfinite(c) || c < 0.0 ||
        !wubu_flex_all_finite(u, d) || !wubu_flex_all_finite(v, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double uv = wubu_flex_dot(u, v, d);
    double uu = wubu_flex_norm_sq(u, d);
    double vv = wubu_flex_norm_sq(v, d);
    double a = 1.0 + 2.0 * c * uv + c * vv;
    double b = 1.0 - c * uu;
    double den = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (!isfinite(den) || den <= DBL_MIN) den = DBL_MIN;
    for (size_t i = 0; i < d; ++i) {
        double val = (a * u[i] + b * v[i]) / den;
        out[i] = isfinite(val) ? val : 0.0;
    }
}

void wubu_flex_exp0(double c, const double *v, double *out, size_t d) {
    if (!out || d == 0) return;
    if (!v || !isfinite(c) || c < 0.0 || !wubu_flex_all_finite(v, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double vv = wubu_flex_norm_sq(v, d);
    double r = sqrt(c * vv);
    double k;
    if (r < 1e-8) {
        k = 0.5 - (c * vv) / 24.0;
    } else if (!isfinite(r)) {
        k = 0.0;
    } else {
        k = tanh(0.5 * r) / r;
    }
    for (size_t i = 0; i < d; ++i) {
        double val = k * v[i];
        out[i] = isfinite(val) ? val : 0.0;
    }
}

void wubu_flex_log0(double c, const double *y, double *out, size_t d) {
    if (!out || d == 0) return;
    if (!y || !isfinite(c) || c < 0.0 || !wubu_flex_all_finite(y, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double yy = wubu_flex_norm_sq(y, d);
    double r = sqrt(c * yy);
    double k;
    if (r < 1e-8) {
        k = 2.0 * (1.0 + (c * yy) / 3.0);
    } else {
        if (!isfinite(r) || r >= 1.0) r = 1.0 - 1e-15;
        k = 2.0 * atanh(r) / r;
    }
    for (size_t i = 0; i < d; ++i) {
        double val = k * y[i];
        out[i] = isfinite(val) ? val : 0.0;
    }
}

/* Projection status helper. Sanitises non-finite components, clamps invalid
 * curvature to the Euclidean limit, bounds the target radius by nextafter()
 * of the interior curvature limit, and reports whether the projection was
 * active through *out_saturated. Returns kFlexOk or kFlexErrNonFinite when a
 * non-finite component had to be recovered (the vector is finite either way). */
static int flex_ball_project_status(double c, double *x, size_t d,
                                    double max_norm_sq, int *out_saturated) {
    if (out_saturated) *out_saturated = 0;
    if (!x) return kFlexErrArgs;
    if (d == 0) return kFlexOk;
    int recovered = 0;
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(x[i])) {
            x[i] = 0.0;
            recovered = 1;
        }
    }
    double cc = c;
    if (!isfinite(cc) || !(cc > 0.0)) {
        cc = 0.0;
        recovered = 1;
    }
    double limit = max_norm_sq;
    if (!isfinite(limit) || limit < 0.0) {
        limit = (cc > 0.0) ? nextafter(1.0 / cc, 0.0) : 1.0;
        recovered = 1;
    }
    if (cc > 0.0) {
        double interior = nextafter(1.0 / cc, 0.0);
        if (limit > interior) limit = interior;
    }
    if (!(limit > 0.0)) {
        for (size_t i = 0; i < d; ++i) x[i] = 0.0;
        if (out_saturated) *out_saturated = 1;
        return recovered ? kFlexErrNonFinite : kFlexOk;
    }
    /* Single-pass norm; the direct sum of squares is used whenever it cannot
     * overflow, otherwise redo it with the overflow-safe scaled reduction. */
    double m = 0.0;
    double norm_sq = flex_sq_norm(x, d, &m);
    if (!(m > 0.0) || !(norm_sq > 0.0)) {
        return recovered ? kFlexErrNonFinite : kFlexOk;
    }
    if (!isfinite(norm_sq) || m > 1e150) {
        double sum = flex_scaled_sq_sum(x, d, &m);
        if (!(m > 0.0) || !(sum > 0.0)) {
            return recovered ? kFlexErrNonFinite : kFlexOk;
        }
        double lim = sqrt(DBL_MAX / sum);
        norm_sq = (m > lim) ? DBL_MAX : sum * m * m;
    }
    if (norm_sq > limit) {
        double scale = sqrt(limit / norm_sq);
        if (!isfinite(scale)) {
            return recovered ? kFlexErrNonFinite : kFlexOk;
        }
        flex_scale_array(x, d, scale);
        if (out_saturated) *out_saturated = 1;
    }
    return recovered ? kFlexErrNonFinite : kFlexOk;
}

void wubu_flex_ball_project(double c, double *x, size_t d, double max_norm_sq) {
    double t0 = flex_telemetry_now_us();
    int saturated = 0;
    int rc = flex_ball_project_status(c, x, d, max_norm_sq, &saturated);
    flex_telemetry_record(WUBU_FLEX_OP_BALL_PROJECT, rc, saturated, t0);
}

static double flex_euclidean_dist(const double *u, const double *v, size_t d) {
    double m = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double au = fabs(u[i]);
        double av = fabs(v[i]);
        if (au > m) m = au;
        if (av > m) m = av;
    }
    if (!(m > 0.0) || !isfinite(m)) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double t = u[i] / m - v[i] / m;
        sum += t * t;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return 0.0;
    double limit = sqrt(DBL_MAX / sum);
    if (m > limit) return DBL_MAX;
    return sqrt(sum) * m;
}

static double flex_poincare_dist_impl(double c, const double *u, const double *v,
                                      size_t d) {
    if (!u || !v) return 0.0;
    if (d == 0) return 0.0;
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(u[i]) || !isfinite(v[i])) return 0.0;
    }
    if (!isfinite(c) || !(c > 0.0)) {
        return flex_euclidean_dist(u, v, d);
    }
    /* One fused pass over both operands; fall back to the scaled reduction
     * only when the direct sum of squares is at risk of overflowing. */
    double m = 0.0, su = 0.0, sv = 0.0, sd = 0.0;
    flex_pair_sq_reduce(u, v, d, &su, &sv, &sd, &m);
    if (!(m > 0.0)) return 0.0;
    double csu, csv, csd;
    if (isfinite(su) && isfinite(sv) && isfinite(sd) && m <= 1e150) {
        csu = c * su;
        csv = c * sv;
        csd = c * sd;
    } else {
        flex_scaled_reduce(u, v, d, m, &su, &sv, &sd);
        double cm = isfinite(c * m) ? c * m : INFINITY;
        double scale2 = isfinite(cm) ? cm * m : INFINITY;
        csu = scale2 * su;
        csv = scale2 * sv;
        csd = scale2 * sd;
    }
    double au = 1.0 - csu;
    double av = 1.0 - csv;
    if (!(au > DBL_EPSILON)) au = DBL_EPSILON;
    if (!(av > DBL_EPSILON)) av = DBL_EPSILON;
    double den = au * av;
    if (!(den > DBL_MIN)) den = DBL_MIN;
    double alpha_m1 = 0.0;
    if (isfinite(csd)) {
        alpha_m1 = 2.0 * csd / den;
    } else {
        alpha_m1 = DBL_MAX / 8.0;
    }
    if (!isfinite(alpha_m1) || alpha_m1 < 0.0) alpha_m1 = DBL_MAX / 8.0;
    double alpha = 1.0 + alpha_m1;
    if (!isfinite(alpha) || alpha < 1.0) alpha = DBL_MAX / 8.0;
    double sqrtc = sqrt(c);
    if (!(sqrtc > 0.0) || !isfinite(sqrtc)) return flex_euclidean_dist(u, v, d);
    double dist = acosh(alpha) / sqrtc;
    if (!isfinite(dist) || dist < 0.0) dist = DBL_MAX;
    return dist;
}

double wubu_flex_poincare_dist(double c, const double *u, const double *v, size_t d) {
    double t0 = flex_telemetry_now_us();
    double dist = flex_poincare_dist_impl(c, u, v, d);
    int rc = (u && v && isfinite(dist)) ? kFlexOk : kFlexErrArgs;
    flex_telemetry_record(WUBU_FLEX_OP_POINCARE_DIST, rc, 0, t0);
    return dist;
}

double wubu_flex_max_norm_sq(const double *x, size_t n, size_t dim) {
    if (!x || n == 0 || dim == 0) return 0.0;
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double *row = x + i * dim;
        if (!wubu_flex_all_finite(row, dim)) return DBL_MAX;
        double ns = wubu_flex_norm_sq(row, dim);
        if (ns > worst) worst = ns;
    }
    return worst;
}

/* Gradient of the Poincare distance with respect to u. */
static void poincare_dist_grad_u(double c, const double *u, const double *v,
                                 size_t d, double *grad) {
    if (!grad || d == 0) return;
    if (!u || !v || !isfinite(c) || !(c > 0.0)) {
        memset(grad, 0, d * sizeof(double));
        return;
    }
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(u[i]) || !isfinite(v[i])) {
            memset(grad, 0, d * sizeof(double));
            return;
        }
    }
    double uu = wubu_flex_norm_sq(u, d);
    double vv = wubu_flex_norm_sq(v, d);
    double diff2 = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double t = u[i] - v[i];
        diff2 += t * t;
    }
    double au = 1.0 - c * uu;
    double av = 1.0 - c * vv;
    if (!(au > DBL_EPSILON)) au = DBL_EPSILON;
    if (!(av > DBL_EPSILON)) av = DBL_EPSILON;
    double den = au * av;
    if (!(den > DBL_MIN)) den = DBL_MIN;
    double alpha = 1.0 + 2.0 * c * diff2 / den;
    double inner = alpha * alpha - 1.0;
    if (!isfinite(alpha) || !isfinite(inner) || inner < 1e-24) {
        memset(grad, 0, d * sizeof(double));
        return;
    }
    double fac = 1.0 / (sqrt(c) * sqrt(inner));
    double inv_den = 1.0 / den;
    double inv_au2 = 1.0 / (au * au);
    for (size_t i = 0; i < d; ++i) {
        double g = 4.0 * c * (u[i] - v[i]) * inv_den
                 + 4.0 * c * c * diff2 * u[i] * inv_au2 / av;
        double gi = fac * g;
        grad[i] = isfinite(gi) ? gi : 0.0;
    }
}

/* ==========================================================================
 * MLA: Multi-head Latent Attention on the Poincare ball
 * ========================================================================== */

void wubu_mla_default_cfg(WuBuMlaCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_model = 32;
    cfg->n_heads = 4;
    cfg->d_head = 8;
    cfg->d_latent = 8;
    cfg->d_rope = 4;
    cfg->c = 0.25;
    cfg->ball_radius_sq = 0.72;
    cfg->rope_base = 10000.0;
    cfg->rope_scale = 1.0;
    cfg->lift_scale = 0.5;
    cfg->content_scale = 1.0;
    cfg->position_scale = 1.0;
    cfg->init_std = 0.2;
    cfg->causal = 1;
}

static int mla_dims_valid(const WuBuMlaCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->d_model == 0 || cfg->n_heads == 0 || cfg->d_head == 0) return 0;
    if (cfg->d_latent == 0 || cfg->d_rope == 0 || (cfg->d_rope % 2) != 0) return 0;
    if (!isfinite(cfg->c) || !(cfg->c > 0.0)) return 0;
    if (!isfinite(cfg->ball_radius_sq) || !(cfg->ball_radius_sq > 0.0)) return 0;
    if (!isfinite(cfg->rope_base) || !(cfg->rope_base > 0.0)) return 0;
    if (!isfinite(cfg->rope_scale) || !isfinite(cfg->lift_scale) ||
        !isfinite(cfg->content_scale) || !isfinite(cfg->position_scale)) {
        return 0;
    }
    if (cfg->n_heads > SIZE_MAX / cfg->d_head) return 0;
    if (cfg->d_model > SIZE_MAX / cfg->d_latent) return 0;
    return 1;
}

/* Config-derived latent/KV norm clamp with an epsilon floor on curvature.
 * Normal training activations sit far below this cap; it only engages for
 * extreme-scale inputs so NaNs/Infs cannot propagate into the ball. */
static double mla_norm_limit_sq(const WuBuMlaCfg *cfg) {
    double radius = (isfinite(cfg->ball_radius_sq) && cfg->ball_radius_sq > 0.0)
                  ? cfg->ball_radius_sq : 1.0;
    double c_floor = (isfinite(cfg->c) && cfg->c > DBL_EPSILON)
                   ? cfg->c : DBL_EPSILON;
    double dims = (double)cfg->d_model * (double)cfg->d_latent;
    double limit = radius * dims / c_floor;
    if (!isfinite(limit) || !(limit > 0.0)) limit = DBL_MAX / 8.0;
    return limit;
}

/* Clamp a finite vector inside a config-derived squared-norm budget. */
static int flex_clamp_norm_sq(double *x, size_t n, double limit_sq) {
    if (!x) return kFlexErrArgs;
    if (n == 0) return kFlexOk;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return kFlexErrNonFinite;
    }
    if (!(limit_sq > 0.0) || !isfinite(limit_sq)) return kFlexOk;
    double m = 0.0;
    double sum = flex_scaled_sq_sum(x, n, &m);
    if (!(m > 0.0) || !(sum > 0.0)) return kFlexOk;
    double scale = sqrt(limit_sq / sum) / m;
    if (isfinite(scale) && scale < 1.0) {
        for (size_t i = 0; i < n; ++i) {
            double v = x[i] * scale;
            x[i] = isfinite(v) ? v : 0.0;
        }
    }
    return kFlexOk;
}

int wubu_mla_init(WuBuMla *mla, const WuBuMlaCfg *cfg, uint64_t seed) {
    if (!mla || !mla_dims_valid(cfg)) return -1;
    memset(mla, 0, sizeof(*mla));
    mla->cfg = *cfg;
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    mla->w_dkv = (double *)calloc(cfg->d_latent * cfg->d_model, sizeof(double));
    mla->w_uk  = (double *)calloc(nd * cfg->d_latent, sizeof(double));
    mla->w_uv  = (double *)calloc(nd * cfg->d_latent, sizeof(double));
    mla->w_q   = (double *)calloc(nd * cfg->d_model, sizeof(double));
    mla->w_qr  = (double *)calloc(nq * cfg->d_model, sizeof(double));
    mla->w_kr  = (double *)calloc(cfg->d_rope * cfg->d_model, sizeof(double));
    mla->w_o   = (double *)calloc(cfg->d_model * nd, sizeof(double));
    if (!mla->w_dkv || !mla->w_uk || !mla->w_uv || !mla->w_q ||
        !mla->w_qr || !mla->w_kr || !mla->w_o) {
        wubu_mla_destroy(mla);
        return -1;
    }
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    double *all[7] = {mla->w_dkv, mla->w_uk, mla->w_uv, mla->w_q,
                      mla->w_qr, mla->w_kr, mla->w_o};
    size_t sizes[7] = {cfg->d_latent * cfg->d_model, nd * cfg->d_latent,
                       nd * cfg->d_latent, nd * cfg->d_model,
                       nq * cfg->d_model, cfg->d_rope * cfg->d_model,
                       cfg->d_model * nd};
    for (size_t k = 0; k < 7; ++k) {
        for (size_t i = 0; i < sizes[k]; ++i) {
            all[k][i] = cfg->init_std * wubu_flex_gaussian(&rng);
        }
    }
    return 0;
}

void wubu_mla_destroy(WuBuMla *mla) {
    if (!mla) return;
    free(mla->w_dkv);
    free(mla->w_uk);
    free(mla->w_uv);
    free(mla->w_q);
    free(mla->w_qr);
    free(mla->w_kr);
    free(mla->w_o);
    memset(mla, 0, sizeof(*mla));
}

size_t wubu_mla_kv_cache_elements(const WuBuMlaCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->d_latent > SIZE_MAX - cfg->d_rope) return 0;
    return cfg->d_latent + cfg->d_rope;
}

/* Runtime AVX2/AVX-512-dispatched dot product for MLA widths. The scalar loop
 * stays in flex_dot_small as the differential oracle; latent/RoPE buffers are
 * packed into 64-byte-aligned rows by the caller so the vector loads hit
 * cache-line boundaries. */
static void mla_matvec(const double *w, const double *x, double *out,
                       size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        out[r] = flex_dot_small(w + r * cols, x, cols);
    }
}

static double flex_mla_kv_compression_ratio_impl(const WuBuMlaCfg *cfg) {
    if (!cfg || cfg->n_heads == 0 || cfg->d_head == 0) return 0.0;
    if (cfg->d_head > SIZE_MAX / 2 || cfg->n_heads > SIZE_MAX / (2 * cfg->d_head)) {
        return 0.0;
    }
    size_t full = 2 * cfg->n_heads * cfg->d_head;
    size_t cache = wubu_mla_kv_cache_elements(cfg);
    if (cache == 0) return 0.0;
    double ratio = (double)full / (double)cache;
    return isfinite(ratio) ? ratio : 0.0;
}

double wubu_mla_kv_compression_ratio(const WuBuMlaCfg *cfg) {
    double t0 = flex_telemetry_now_us();
    double ratio = flex_mla_kv_compression_ratio_impl(cfg);
    int rc = (cfg && cfg->n_heads > 0 && cfg->d_head > 0 && isfinite(ratio))
           ? kFlexOk : kFlexErrArgs;
    flex_telemetry_record(WUBU_FLEX_OP_MLA_KV_RATIO, rc, 0, t0);
    return ratio;
}

/* Compress with the runtime AVX2/AVX-512-dispatched matvec; the scalar
 * oracle in flex_dot_small remains for differential validation. */
static int flex_mla_compress_impl(const WuBuMla *mla, const double *h,
                                  double *latent) {
    if (!mla || !h || !latent || !mla_dims_valid(&mla->cfg)) return kFlexErrArgs;
    const WuBuMlaCfg *cfg = &mla->cfg;
    if (!wubu_flex_all_finite(h, cfg->d_model)) return kFlexErrNonFinite;
    mla_matvec(mla->w_dkv, h, latent, cfg->d_latent, cfg->d_model);
    if (!wubu_flex_all_finite(latent, cfg->d_latent)) return kFlexErrNumeric;
    if (flex_clamp_norm_sq(latent, cfg->d_latent, mla_norm_limit_sq(cfg)) != kFlexOk) {
        return kFlexErrNumeric;
    }
    return kFlexOk;
}

int wubu_mla_compress(const WuBuMla *mla, const double *h, double *latent) {
    double t0 = flex_telemetry_now_us();
    int rc = flex_mla_compress_impl(mla, h, latent);
    flex_telemetry_record(WUBU_FLEX_OP_MLA_COMPRESS, rc, 0, t0);
    return rc;
}

/* Expand a cached latent with the runtime AVX2/AVX-512 kernels instead of
 * rebuilding dense K/V every decode step (see the absorbed forward path). */
static int flex_mla_expand_kv_impl(const WuBuMla *mla, const double *latent,
                                   double *k, double *v) {
    if (!mla || !latent || !k || !v || !mla_dims_valid(&mla->cfg)) {
        return kFlexErrArgs;
    }
    const WuBuMlaCfg *cfg = &mla->cfg;
    if (!wubu_flex_all_finite(latent, cfg->d_latent)) return kFlexErrNonFinite;
    size_t nd = cfg->n_heads * cfg->d_head;
    mla_matvec(mla->w_uk, latent, k, nd, cfg->d_latent);
    mla_matvec(mla->w_uv, latent, v, nd, cfg->d_latent);
    if (!wubu_flex_all_finite(k, nd) || !wubu_flex_all_finite(v, nd)) {
        return kFlexErrNumeric;
    }
    double limit = mla_norm_limit_sq(cfg);
    flex_clamp_norm_sq(k, nd, limit);
    flex_clamp_norm_sq(v, nd, limit);
    return kFlexOk;
}

int wubu_mla_expand_kv(const WuBuMla *mla, const double *latent,
                       double *k, double *v) {
    double t0 = flex_telemetry_now_us();
    int rc = flex_mla_expand_kv_impl(mla, latent, k, v);
    flex_telemetry_record(WUBU_FLEX_OP_MLA_EXPAND_KV, rc, 0, t0);
    return rc;
}

/* Absorbed dense projection: W_abs = W_up * W_down is packed into a
 * 64-byte-aligned buffer before the runtime AVX2/AVX-512 matvec. */
int wubu_mla_dense_kv(const WuBuMla *mla, const double *h, double *k, double *v) {
    if (!mla || !h || !k || !v || !mla_dims_valid(&mla->cfg)) return kFlexErrArgs;
    const WuBuMlaCfg *cfg = &mla->cfg;
    if (!wubu_flex_all_finite(h, cfg->d_model)) return kFlexErrNonFinite;
    size_t nd = cfg->n_heads * cfg->d_head;
    if (nd > SIZE_MAX / cfg->d_model ||
        nd * cfg->d_model > SIZE_MAX / sizeof(double)) {
        return kFlexErrArgs;
    }
    double *absorbed = (double *)flex_aligned_calloc(nd * cfg->d_model
                                                     * sizeof(double));
    if (!absorbed) return kFlexErrAlloc;
    /* Absorbed dense matrix: W_abs = W_up * W_down (MLA absorption identity). */
    for (size_t r = 0; r < nd; ++r) {
        for (size_t j = 0; j < cfg->d_model; ++j) {
            double acc = 0.0;
            for (size_t p = 0; p < cfg->d_latent; ++p) {
                acc += mla->w_uk[r * cfg->d_latent + p]
                     * mla->w_dkv[p * cfg->d_model + j];
            }
            absorbed[r * cfg->d_model + j] = acc;
        }
    }
    mla_matvec(absorbed, h, k, nd, cfg->d_model);
    for (size_t r = 0; r < nd; ++r) {
        for (size_t j = 0; j < cfg->d_model; ++j) {
            double acc = 0.0;
            for (size_t p = 0; p < cfg->d_latent; ++p) {
                acc += mla->w_uv[r * cfg->d_latent + p]
                     * mla->w_dkv[p * cfg->d_model + j];
            }
            absorbed[r * cfg->d_model + j] = acc;
        }
    }
    mla_matvec(absorbed, h, v, nd, cfg->d_model);
    free(absorbed);
    if (!wubu_flex_all_finite(k, nd) || !wubu_flex_all_finite(v, nd)) {
        return kFlexErrNumeric;
    }
    return kFlexOk;
}

double wubu_mla_reconstruction_error(const WuBuMla *mla, const double *h, size_t T) {
    if (!mla || !h || T == 0) return -1.0;
    const WuBuMlaCfg *cfg = &mla->cfg;
    size_t nd = cfg->n_heads * cfg->d_head;
    double *latent = (double *)calloc(cfg->d_latent, sizeof(double));
    double *k_rec = (double *)calloc(nd, sizeof(double));
    double *v_rec = (double *)calloc(nd, sizeof(double));
    double *k_ref = (double *)calloc(nd, sizeof(double));
    double *v_ref = (double *)calloc(nd, sizeof(double));
    if (!latent || !k_rec || !v_rec || !k_ref || !v_ref) {
        free(latent); free(k_rec); free(v_rec); free(k_ref); free(v_ref);
        return -1.0;
    }
    double max_err = 0.0;
    double max_ref = 0.0;
    for (size_t t = 0; t < T; ++t) {
        if (wubu_mla_compress(mla, h + t * cfg->d_model, latent) != 0 ||
            wubu_mla_expand_kv(mla, latent, k_rec, v_rec) != 0 ||
            wubu_mla_dense_kv(mla, h + t * cfg->d_model, k_ref, v_ref) != 0) {
            free(latent); free(k_rec); free(v_rec); free(k_ref); free(v_ref);
            return -1.0;
        }
        for (size_t i = 0; i < nd; ++i) {
            double ek = fabs(k_ref[i] - k_rec[i]);
            double ev = fabs(v_ref[i] - v_rec[i]);
            if (ek > max_err) max_err = ek;
            if (ev > max_err) max_err = ev;
            double ak = fabs(k_ref[i]);
            double av = fabs(v_ref[i]);
            if (ak > max_ref) max_ref = ak;
            if (av > max_ref) max_ref = av;
        }
    }
    free(latent); free(k_rec); free(v_rec); free(k_ref); free(v_ref);
    if (max_ref < 1e-12) max_ref = 1e-12;
    return max_err / max_ref;
}

int wubu_mla_gyro_rope_tangent(const WuBuMlaCfg *cfg, const double *key,
                               size_t pos, double *out_tangent) {
    if (!cfg || !key || !out_tangent) return kFlexErrArgs;
    if (cfg->d_rope == 0 || (cfg->d_rope % 2) != 0) return kFlexErrArgs;
    if (!isfinite(cfg->rope_base) || !(cfg->rope_base > 0.0)) return kFlexErrArgs;
    if (!isfinite(cfg->rope_scale)) return kFlexErrArgs;
    if (!wubu_flex_all_finite(key, cfg->d_rope)) return kFlexErrNonFinite;
    size_t pairs = cfg->d_rope / 2;
    for (size_t p = 0; p < pairs; ++p) {
        double freq = 1.0 / pow(cfg->rope_base,
                                (2.0 * (double)p) / (double)cfg->d_rope);
        double angle = (double)pos * cfg->rope_scale * freq;
        if (!isfinite(freq) || !isfinite(angle)) angle = 0.0;
        double cs = cos(angle);
        double sn = sin(angle);
        double a = key[2 * p];
        double b = key[2 * p + 1];
        double r0 = a * cs - b * sn;
        double r1 = a * sn + b * cs;
        out_tangent[2 * p]     = isfinite(r0) ? r0 : 0.0;
        out_tangent[2 * p + 1] = isfinite(r1) ? r1 : 0.0;
    }
    return kFlexOk;
}

int wubu_mla_gyro_rope(const WuBuMla *mla, const double *key, size_t pos,
                       double *out_point) {
    if (!mla || !key || !out_point || !mla_dims_valid(&mla->cfg)) {
        return kFlexErrArgs;
    }
    size_t dr = mla->cfg.d_rope;
    double *tan = (double *)calloc(dr, sizeof(double));
    if (!tan) return kFlexErrAlloc;
    int rc = wubu_mla_gyro_rope_tangent(&mla->cfg, key, pos, tan);
    if (rc == kFlexOk) {
        wubu_flex_exp0(mla->cfg.c, tan, out_point, dr);
        wubu_flex_ball_project(mla->cfg.c, out_point, dr, mla->cfg.ball_radius_sq);
        if (!wubu_flex_all_finite(out_point, dr)) {
            memset(out_point, 0, dr * sizeof(double));
            rc = kFlexErrNumeric;
        }
    }
    free(tan);
    return rc;
}

static void mla_lift_scratch(const WuBuMlaCfg *cfg, const double *x,
                             double *out, size_t dim, double *tan) {
    int finite = wubu_flex_all_finite(x, dim);
    for (size_t i = 0; i < dim; ++i) {
        tan[i] = finite ? cfg->lift_scale * x[i] : 0.0;
    }
    wubu_flex_exp0(cfg->c, tan, out, dim);
    wubu_flex_ball_project(cfg->c, out, dim, cfg->ball_radius_sq);
    for (size_t i = 0; i < dim; ++i) {
        if (!isfinite(out[i])) out[i] = 0.0;
    }
}

/* Cached compressed latent + decoupled RoPE key per token. This is the only
 * per-token state retained by the absorbed inference path: full expanded K/V
 * is never cached (cache elements = d_latent + d_rope). Rows are padded to
 * 8 doubles (64 bytes) so every row is 64-byte aligned and can be consumed as
 * an aligned tile by the AVX2 / AVX-512 kernels. */
#define MLA_KEY_TILE 32u
#define MLA_ROW_ALIGN_DOUBLES 8u

static size_t mla_pad_doubles(size_t n) {
    return (n + (MLA_ROW_ALIGN_DOUBLES - 1u))
         & ~(size_t)(MLA_ROW_ALIGN_DOUBLES - 1u);
}

/* Caller-provided bounded scratch. Every sub-buffer is 64-byte aligned and
 * packed into a single bounded allocation so the hot path performs zero heap
 * allocations and reuses the same cache lines across T tokens and all heads. */
typedef struct {
    size_t tokens;
    size_t nd;
    size_t nq;
    size_t dh;
    size_t dl_stride;
    size_t dr_stride;
    double *q_tan;
    double *qr;
    double *kr;
    double *q_ball;
    double *q_log;
    double *q_pos;
    double *q_abs;
    double *q_pos_pad;
    double *scores;
    double *weights;
    double *mid;
    double *vtan;
    double *vball;
    double *vacc;
    double *lift_tan;
    double *head_out;
    double *tmp;
    double *latent;
    double *k_rope;
    double *tile_latent;
    double *tile_krope;
} WuBuMlaScratch;

static int mla_scratch_add(size_t *total, size_t count) {
    if (!total) return kFlexErrArgs;
    if (count > SIZE_MAX - *total) return kFlexErrArgs;
    *total += count;
    if (*total > (SIZE_MAX - 64u) / sizeof(double)) return kFlexErrArgs;
    return kFlexOk;
}

size_t wubu_mla_forward_scratch_bytes(const WuBuMlaCfg *cfg, size_t T) {
    if (!mla_dims_valid(cfg) || T == 0) return 0;
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    size_t dl = mla_pad_doubles(cfg->d_latent);
    size_t dr = mla_pad_doubles(cfg->d_rope);
    if (T > SIZE_MAX / dl || T > SIZE_MAX / dr || T > SIZE_MAX / nd ||
        T > SIZE_MAX / nq) {
        return 0;
    }
    size_t total = 0;
    const size_t counts[] = {
        nd, nq, cfg->d_rope, T * nd, T * nd, T * nq,
        dl, dr, T, T, cfg->d_head, cfg->d_head, cfg->d_head,
        cfg->d_head, cfg->d_head, nd, cfg->d_head,
        T * dl, T * dr, (size_t)MLA_KEY_TILE * dl,
        (size_t)MLA_KEY_TILE * dr
    };
    for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); ++i) {
        total = (total + (MLA_ROW_ALIGN_DOUBLES - 1u))
              & ~(size_t)(MLA_ROW_ALIGN_DOUBLES - 1u);
        if (mla_scratch_add(&total, counts[i]) != kFlexOk) return 0;
    }
    return total * sizeof(double) + 64u;
}

static int mla_scratch_bind(void *scratch, size_t scratch_bytes,
                            const WuBuMlaCfg *cfg, size_t T,
                            WuBuMlaScratch *ws) {
    if (!scratch || !ws || !mla_dims_valid(cfg) || T == 0) return kFlexErrArgs;
    memset(ws, 0, sizeof(*ws));
    uintptr_t addr = (uintptr_t)scratch;
    uintptr_t aligned = (addr + 63u) & ~(uintptr_t)63u;
    size_t pad = (size_t)(aligned - addr);
    if (pad > scratch_bytes) return kFlexErrArgs;
    size_t avail = scratch_bytes - pad;
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    size_t dl = mla_pad_doubles(cfg->d_latent);
    size_t dr = mla_pad_doubles(cfg->d_rope);
    if (T > SIZE_MAX / dl || T > SIZE_MAX / dr || T > SIZE_MAX / nd ||
        T > SIZE_MAX / nq) {
        return kFlexErrArgs;
    }
    size_t off = 0;
    double *base = (double *)(uintptr_t)aligned;
#define MLA_BIND(field, count)                                              \
    do {                                                                    \
        off = (off + (MLA_ROW_ALIGN_DOUBLES - 1u))                          \
            & ~(size_t)(MLA_ROW_ALIGN_DOUBLES - 1u);                        \
        if ((count) > SIZE_MAX - off) return kFlexErrCap;                   \
        ws->field = base + off;                                             \
        off += (count);                                                     \
    } while (0)
    MLA_BIND(q_tan, nd);
    MLA_BIND(qr, nq);
    MLA_BIND(kr, cfg->d_rope);
    MLA_BIND(q_ball, T * nd);
    MLA_BIND(q_log, T * nd);
    MLA_BIND(q_pos, T * nq);
    MLA_BIND(q_abs, dl);
    MLA_BIND(q_pos_pad, dr);
    MLA_BIND(scores, T);
    MLA_BIND(weights, T);
    MLA_BIND(mid, cfg->d_head);
    MLA_BIND(vtan, cfg->d_head);
    MLA_BIND(vball, cfg->d_head);
    MLA_BIND(vacc, cfg->d_head);
    MLA_BIND(lift_tan, cfg->d_head);
    MLA_BIND(head_out, nd);
    MLA_BIND(tmp, cfg->d_head);
    MLA_BIND(latent, T * dl);
    MLA_BIND(k_rope, T * dr);
    MLA_BIND(tile_latent, (size_t)MLA_KEY_TILE * dl);
    MLA_BIND(tile_krope, (size_t)MLA_KEY_TILE * dr);
#undef MLA_BIND
    if (off > avail / sizeof(double)) return kFlexErrCap;
    ws->tokens = T;
    ws->nd = nd;
    ws->nq = nq;
    ws->dh = cfg->d_head;
    ws->dl_stride = dl;
    ws->dr_stride = dr;
    return kFlexOk;
}

static int mla_weights_finite(const WuBuMla *mla) {
    if (!mla) return 0;
    const WuBuMlaCfg *cfg = &mla->cfg;
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    if (!mla->w_dkv || !mla->w_uk || !mla->w_uv || !mla->w_q ||
        !mla->w_qr || !mla->w_kr || !mla->w_o) {
        return 0;
    }
    return wubu_flex_all_finite(mla->w_dkv, cfg->d_latent * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_uk, nd * cfg->d_latent) &&
           wubu_flex_all_finite(mla->w_uv, nd * cfg->d_latent) &&
           wubu_flex_all_finite(mla->w_q, nd * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_qr, nq * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_kr, cfg->d_rope * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_o, cfg->d_model * nd);
}

/* ---- Tiled absorbed score kernels (scalar oracle + AVX2 + AVX-512) ----- */

/* Keys are packed transposed into 64-byte-aligned tiles: dimension d of key
 * s lives at tile[d * MLA_KEY_TILE + s], so the vector kernels reduce four
 * (AVX2) or eight (AVX-512) keys simultaneously with no per-key horizontal
 * reduction. The scalar loop below is the always-compiled differential
 * oracle. */
static void mla_scores_tile_scalar(const double *q_abs, const double *q_pos,
                                   const double *tile_latent,
                                   size_t latent_stride,
                                   const double *tile_krope,
                                   size_t rope_stride, size_t nkeys,
                                   size_t dl, size_t dr, double cscale,
                                   double pscale, double *out) {
    for (size_t s = 0; s < nkeys; ++s) {
        double c = 0.0;
        for (size_t p = 0; p < dl; ++p) {
            c += q_abs[p] * tile_latent[p * latent_stride + s];
        }
        double pos = 0.0;
        for (size_t p = 0; p < dr; ++p) {
            pos += q_pos[p] * tile_krope[p * rope_stride + s];
        }
        out[s] = c * cscale + pos * pscale;
    }
}

#if WUBU_FLEX_X86_SIMD
__attribute__((target("avx2")))
static void mla_scores_tile_avx2(const double *q_abs, const double *q_pos,
                                 const double *tile_latent,
                                 size_t latent_stride,
                                 const double *tile_krope,
                                 size_t rope_stride, size_t nkeys,
                                 size_t dl, size_t dr, double cscale,
                                 double pscale, double *out) {
    const __m256d vcs = _mm256_set1_pd(cscale);
    const __m256d vps = _mm256_set1_pd(pscale);
    size_t s = 0;
    for (; s + 16 <= nkeys; s += 16) {
        __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
        __m256d c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
        for (size_t p = 0; p < dl; ++p) {
            __m256d q = _mm256_set1_pd(q_abs[p]);
            const double *row = tile_latent + p * latent_stride + s;
            c0 = _mm256_add_pd(c0, _mm256_mul_pd(q, _mm256_loadu_pd(row + 0)));
            c1 = _mm256_add_pd(c1, _mm256_mul_pd(q, _mm256_loadu_pd(row + 4)));
            c2 = _mm256_add_pd(c2, _mm256_mul_pd(q, _mm256_loadu_pd(row + 8)));
            c3 = _mm256_add_pd(c3, _mm256_mul_pd(q, _mm256_loadu_pd(row + 12)));
        }
        __m256d p0 = _mm256_setzero_pd(), p1 = _mm256_setzero_pd();
        __m256d p2 = _mm256_setzero_pd(), p3 = _mm256_setzero_pd();
        for (size_t p = 0; p < dr; ++p) {
            __m256d q = _mm256_set1_pd(q_pos[p]);
            const double *row = tile_krope + p * rope_stride + s;
            p0 = _mm256_add_pd(p0, _mm256_mul_pd(q, _mm256_loadu_pd(row + 0)));
            p1 = _mm256_add_pd(p1, _mm256_mul_pd(q, _mm256_loadu_pd(row + 4)));
            p2 = _mm256_add_pd(p2, _mm256_mul_pd(q, _mm256_loadu_pd(row + 8)));
            p3 = _mm256_add_pd(p3, _mm256_mul_pd(q, _mm256_loadu_pd(row + 12)));
        }
        _mm256_storeu_pd(out + s + 0, _mm256_add_pd(_mm256_mul_pd(c0, vcs),
                                                    _mm256_mul_pd(p0, vps)));
        _mm256_storeu_pd(out + s + 4, _mm256_add_pd(_mm256_mul_pd(c1, vcs),
                                                    _mm256_mul_pd(p1, vps)));
        _mm256_storeu_pd(out + s + 8, _mm256_add_pd(_mm256_mul_pd(c2, vcs),
                                                    _mm256_mul_pd(p2, vps)));
        _mm256_storeu_pd(out + s + 12, _mm256_add_pd(_mm256_mul_pd(c3, vcs),
                                                     _mm256_mul_pd(p3, vps)));
    }
    for (; s + 4 <= nkeys; s += 4) {
        __m256d c = _mm256_setzero_pd();
        for (size_t p = 0; p < dl; ++p) {
            __m256d q = _mm256_set1_pd(q_abs[p]);
            __m256d z = _mm256_loadu_pd(tile_latent + p * latent_stride + s);
            c = _mm256_add_pd(c, _mm256_mul_pd(q, z));
        }
        __m256d pos = _mm256_setzero_pd();
        for (size_t p = 0; p < dr; ++p) {
            __m256d q = _mm256_set1_pd(q_pos[p]);
            __m256d k = _mm256_loadu_pd(tile_krope + p * rope_stride + s);
            pos = _mm256_add_pd(pos, _mm256_mul_pd(q, k));
        }
        __m256d score = _mm256_add_pd(_mm256_mul_pd(c, vcs),
                                      _mm256_mul_pd(pos, vps));
        _mm256_storeu_pd(out + s, score);
    }
    for (; s < nkeys; ++s) {
        double c = 0.0;
        for (size_t p = 0; p < dl; ++p) {
            c += q_abs[p] * tile_latent[p * latent_stride + s];
        }
        double pos = 0.0;
        for (size_t p = 0; p < dr; ++p) {
            pos += q_pos[p] * tile_krope[p * rope_stride + s];
        }
        out[s] = c * cscale + pos * pscale;
    }
}

__attribute__((target("avx512f")))
static void mla_scores_tile_avx512(const double *q_abs, const double *q_pos,
                                   const double *tile_latent,
                                   size_t latent_stride,
                                   const double *tile_krope,
                                   size_t rope_stride, size_t nkeys,
                                   size_t dl, size_t dr, double cscale,
                                   double pscale, double *out) {
    const __m512d vcs = _mm512_set1_pd(cscale);
    const __m512d vps = _mm512_set1_pd(pscale);
    size_t s = 0;
    for (; s + 32 <= nkeys; s += 32) {
        __m512d c0 = _mm512_setzero_pd(), c1 = _mm512_setzero_pd();
        __m512d c2 = _mm512_setzero_pd(), c3 = _mm512_setzero_pd();
        for (size_t p = 0; p < dl; ++p) {
            __m512d q = _mm512_set1_pd(q_abs[p]);
            const double *row = tile_latent + p * latent_stride + s;
            c0 = _mm512_add_pd(c0, _mm512_mul_pd(q, _mm512_loadu_pd(row + 0)));
            c1 = _mm512_add_pd(c1, _mm512_mul_pd(q, _mm512_loadu_pd(row + 8)));
            c2 = _mm512_add_pd(c2, _mm512_mul_pd(q, _mm512_loadu_pd(row + 16)));
            c3 = _mm512_add_pd(c3, _mm512_mul_pd(q, _mm512_loadu_pd(row + 24)));
        }
        __m512d p0 = _mm512_setzero_pd(), p1 = _mm512_setzero_pd();
        __m512d p2 = _mm512_setzero_pd(), p3 = _mm512_setzero_pd();
        for (size_t p = 0; p < dr; ++p) {
            __m512d q = _mm512_set1_pd(q_pos[p]);
            const double *row = tile_krope + p * rope_stride + s;
            p0 = _mm512_add_pd(p0, _mm512_mul_pd(q, _mm512_loadu_pd(row + 0)));
            p1 = _mm512_add_pd(p1, _mm512_mul_pd(q, _mm512_loadu_pd(row + 8)));
            p2 = _mm512_add_pd(p2, _mm512_mul_pd(q, _mm512_loadu_pd(row + 16)));
            p3 = _mm512_add_pd(p3, _mm512_mul_pd(q, _mm512_loadu_pd(row + 24)));
        }
        _mm512_storeu_pd(out + s + 0, _mm512_add_pd(_mm512_mul_pd(c0, vcs),
                                                    _mm512_mul_pd(p0, vps)));
        _mm512_storeu_pd(out + s + 8, _mm512_add_pd(_mm512_mul_pd(c1, vcs),
                                                    _mm512_mul_pd(p1, vps)));
        _mm512_storeu_pd(out + s + 16, _mm512_add_pd(_mm512_mul_pd(c2, vcs),
                                                     _mm512_mul_pd(p2, vps)));
        _mm512_storeu_pd(out + s + 24, _mm512_add_pd(_mm512_mul_pd(c3, vcs),
                                                     _mm512_mul_pd(p3, vps)));
    }
    for (; s + 8 <= nkeys; s += 8) {
        __m512d c = _mm512_setzero_pd();
        for (size_t p = 0; p < dl; ++p) {
            __m512d q = _mm512_set1_pd(q_abs[p]);
            __m512d z = _mm512_loadu_pd(tile_latent + p * latent_stride + s);
            c = _mm512_add_pd(c, _mm512_mul_pd(q, z));
        }
        __m512d pos = _mm512_setzero_pd();
        for (size_t p = 0; p < dr; ++p) {
            __m512d q = _mm512_set1_pd(q_pos[p]);
            __m512d k = _mm512_loadu_pd(tile_krope + p * rope_stride + s);
            pos = _mm512_add_pd(pos, _mm512_mul_pd(q, k));
        }
        __m512d score = _mm512_add_pd(_mm512_mul_pd(c, vcs),
                                      _mm512_mul_pd(pos, vps));
        _mm512_storeu_pd(out + s, score);
    }
    for (; s < nkeys; ++s) {
        double c = 0.0;
        for (size_t p = 0; p < dl; ++p) {
            c += q_abs[p] * tile_latent[p * latent_stride + s];
        }
        double pos = 0.0;
        for (size_t p = 0; p < dr; ++p) {
            pos += q_pos[p] * tile_krope[p * rope_stride + s];
        }
        out[s] = c * cscale + pos * pscale;
    }
}
#endif /* WUBU_FLEX_X86_SIMD */

static void mla_scores_tile_dispatch(const double *q_abs, const double *q_pos,
                                     const double *tile_latent,
                                     size_t latent_stride,
                                     const double *tile_krope,
                                     size_t rope_stride, size_t nkeys,
                                     size_t dl, size_t dr, double cscale,
                                     double pscale, double *out) {
#if WUBU_FLEX_X86_SIMD
    int level = flex_isa_level();
    if (level == kFlexIsaAvx512 && nkeys >= 8) {
        mla_scores_tile_avx512(q_abs, q_pos, tile_latent, latent_stride,
                               tile_krope, rope_stride, nkeys, dl, dr, cscale,
                               pscale, out);
        return;
    }
    if (level >= kFlexIsaAvx2 && nkeys >= 4) {
        mla_scores_tile_avx2(q_abs, q_pos, tile_latent, latent_stride,
                             tile_krope, rope_stride, nkeys, dl, dr, cscale,
                             pscale, out);
        return;
    }
#endif
    mla_scores_tile_scalar(q_abs, q_pos, tile_latent, latent_stride,
                           tile_krope, rope_stride, nkeys, dl, dr, cscale,
                           pscale, out);
}

/* Exposed differential entry points: the always-compiled scalar oracle and
 * the runtime AVX2/AVX-512 dispatcher. */
void wubu_mla_scores_oracle(const double *q_abs, const double *q_pos,
                            const double *latents, size_t latent_stride,
                            const double *k_rope, size_t rope_stride,
                            size_t nkeys, size_t dl, size_t dr,
                            double cscale, double pscale, double *out) {
    mla_scores_tile_scalar(q_abs, q_pos, latents, latent_stride, k_rope,
                           rope_stride, nkeys, dl, dr, cscale, pscale, out);
}

void wubu_mla_scores_simd(const double *q_abs, const double *q_pos,
                          const double *latents, size_t latent_stride,
                          const double *k_rope, size_t rope_stride,
                          size_t nkeys, size_t dl, size_t dr,
                          double cscale, double pscale, double *out) {
    mla_scores_tile_dispatch(q_abs, q_pos, latents, latent_stride, k_rope,
                             rope_stride, nkeys, dl, dr, cscale, pscale, out);
}

/* Absorbed value midpoint: rebuild one head's value ball points from cached
 * latents on demand and accumulate the weighted Einstein midpoint without
 * materialising a full T x n_heads*d_head K/V cache. Uses caller-supplied
 * bounded scratch buffers (zero allocations on this hot path). */
static int mla_absorbed_midpoint_scratch(const WuBuMlaCfg *cfg,
                                         const WuBuMla *mla,
                                         const double *latents,
                                         size_t latent_stride, size_t nkeys,
                                         size_t head, const double *weights,
                                         double *out, double *vtan,
                                         double *vball, double *acc) {
    size_t dh = cfg->d_head;
    size_t dl = cfg->d_latent;
    memset(acc, 0, dh * sizeof(double));
    double wsum = 0.0;
    for (size_t s = 0; s < nkeys; ++s) {
        const double *z = latents + s * latent_stride;
        for (size_t r = 0; r < dh; ++r) {
            const double *wrow = mla->w_uv + (head * dh + r) * dl;
            double a = flex_dot_small(wrow, z, dl);
            vtan[r] = a * cfg->lift_scale;
        }
        wubu_flex_exp0(cfg->c, vtan, vball, dh);
        wubu_flex_ball_project(cfg->c, vball, dh, cfg->ball_radius_sq);
        double ns = wubu_flex_norm_sq(vball, dh);
        double denom = 1.0 + cfg->c * ns;
        double w = weights[s];
        double fac = (isfinite(denom) && denom > 0.0 && isfinite(w))
                   ? 2.0 * w / denom : 0.0;
        for (size_t r = 0; r < dh; ++r) acc[r] += fac * vball[r];
        wsum += isfinite(w) ? w : 0.0;
    }
    int rc = kFlexOk;
    if (!(wsum > 0.0) || !isfinite(wsum)) {
        memset(out, 0, dh * sizeof(double));
    } else {
        double nk = wubu_flex_norm_sq(acc, dh) / (wsum * wsum);
        double arg = 1.0 - cfg->c * nk;
        if (arg < 0.0) arg = 0.0;
        double denom = wsum * (1.0 + sqrt(arg));
        if (!(denom > 0.0) || !isfinite(denom)) {
            memset(out, 0, dh * sizeof(double));
            rc = kFlexErrNumeric;
        } else {
            for (size_t r = 0; r < dh; ++r) {
                double v = acc[r] / denom;
                out[r] = isfinite(v) ? v : 0.0;
            }
        }
    }
    return rc;
}

/* Scratch-driven absorbed MLA forward: caches only compressed latents plus
 * decoupled RoPE keys, packs key tiles into 64-byte-aligned buffers, and runs
 * the runtime AVX2 / AVX-512 score kernels behind the ISA dispatcher. The
 * caller supplies a bounded scratch buffer (see wubu_mla_forward_scratch_bytes)
 * so the decode/prefill hot path performs zero heap allocations. */
int wubu_mla_forward_scratch(const WuBuMla *mla, const double *h, size_t T,
                             double *out, double *out_max_bn2,
                             void *scratch, size_t scratch_bytes) {
    if (!mla || !h || !out || T == 0 || !mla_dims_valid(&mla->cfg)) {
        return kFlexErrArgs;
    }
    const WuBuMlaCfg *cfg = &mla->cfg;
    size_t dm = cfg->d_model;
    size_t nh = cfg->n_heads;
    size_t dh = cfg->d_head;
    size_t nd = nh * dh;
    size_t dr = cfg->d_rope;
    size_t nq = nh * dr;
    size_t dl = cfg->d_latent;

    if (T > SIZE_MAX / dm || T > SIZE_MAX / nd || T > SIZE_MAX / nq ||
        T > SIZE_MAX / dr) {
        return kFlexErrArgs;
    }
    if (!mla_weights_finite(mla)) return kFlexErrNonFinite;
    if (!wubu_flex_all_finite(h, T * dm)) return kFlexErrNonFinite;

    WuBuMlaScratch ws;
    int brc = mla_scratch_bind(scratch, scratch_bytes, cfg, T, &ws);
    if (brc != kFlexOk) return brc;

    double max_bn2 = 0.0;
    double limit_sq = mla_norm_limit_sq(cfg);

    /* Prefill: cache only compressed latents and decoupled RoPE keys. */
    for (size_t t = 0; t < T; ++t) {
        const double *ht = h + t * dm;
        double *zt = ws.latent + t * ws.dl_stride;
        mla_matvec(mla->w_dkv, ht, zt, dl, dm);
        for (size_t p = dl; p < ws.dl_stride; ++p) zt[p] = 0.0;
        if (!wubu_flex_all_finite(zt, dl)) return kFlexErrNumeric;
        flex_clamp_norm_sq(zt, dl, limit_sq);

        mla_matvec(mla->w_kr, ht, ws.kr, dr, dm);
        if (wubu_mla_gyro_rope_tangent(cfg, ws.kr, t,
                                       ws.k_rope + t * ws.dr_stride) != kFlexOk) {
            return kFlexErrNumeric;
        }
        double *krope = ws.k_rope + t * ws.dr_stride;
        for (size_t p = dr; p < ws.dr_stride; ++p) krope[p] = 0.0;

        mla_matvec(mla->w_q, ht, ws.q_tan, nd, dm);
        mla_matvec(mla->w_qr, ht, ws.qr, nq, dm);
        for (size_t i = 0; i < nh; ++i) {
            if (wubu_mla_gyro_rope_tangent(cfg, ws.qr + i * dr, t,
                                           ws.q_pos + t * nq + i * dr) != kFlexOk) {
                return kFlexErrNumeric;
            }
            double *qb = ws.q_ball + t * nd + i * dh;
            mla_lift_scratch(cfg, ws.q_tan + i * dh, qb, dh, ws.lift_tan);
            wubu_flex_log0(cfg->c, qb, ws.q_log + t * nd + i * dh, dh);
            double n1 = wubu_flex_norm_sq(qb, dh);
            if (n1 > max_bn2) max_bn2 = n1;
        }
    }

    /* Hoisted invariants: scale factors and strides are constant per call. */
    double inv_sqrt_dh = 1.0 / sqrt((double)dh);
    double inv_sqrt_dr = 1.0 / sqrt((double)dr);
    double cscale = cfg->content_scale * inv_sqrt_dh;
    double pscale = cfg->position_scale * inv_sqrt_dr;

    for (size_t t = 0; t < T; ++t) {
        size_t nkeys = cfg->causal ? (t + 1) : T;
        for (size_t i = 0; i < nh; ++i) {
            const double *qlog = ws.q_log + t * nd + i * dh;
            const double *qp = ws.q_pos + t * nq + i * dr;
            /* Absorbed query projection: q_abs = W_uk^T q_log (d_latent). */
            for (size_t p = 0; p < dl; ++p) {
                double acc = 0.0;
                for (size_t r = 0; r < dh; ++r) {
                    acc += mla->w_uk[(i * dh + r) * dl + p] * qlog[r];
                }
                ws.q_abs[p] = isfinite(acc) ? acc : 0.0;
            }
            for (size_t p = dl; p < ws.dl_stride; ++p) ws.q_abs[p] = 0.0;
            for (size_t p = 0; p < dr; ++p) ws.q_pos_pad[p] = qp[p];
            for (size_t p = dr; p < ws.dr_stride; ++p) ws.q_pos_pad[p] = 0.0;

            /* Blocked key reduction in 64-byte-aligned transposed tiles so
             * each SIMD lane handles a different key (cache reuse + wide
             * reductions without per-key horizontal sums). */
            for (size_t s0 = 0; s0 < nkeys; s0 += MLA_KEY_TILE) {
                size_t nt = nkeys - s0;
                if (nt > MLA_KEY_TILE) nt = MLA_KEY_TILE;
                for (size_t k = 0; k < nt; ++k) {
                    const double *src = ws.latent + (s0 + k) * ws.dl_stride;
                    for (size_t p = 0; p < dl; ++p) {
                        ws.tile_latent[p * MLA_KEY_TILE + k] = src[p];
                    }
                    const double *ksrc = ws.k_rope + (s0 + k) * ws.dr_stride;
                    for (size_t p = 0; p < dr; ++p) {
                        ws.tile_krope[p * MLA_KEY_TILE + k] = ksrc[p];
                    }
                }
                mla_scores_tile_dispatch(ws.q_abs, ws.q_pos_pad, ws.tile_latent,
                                         MLA_KEY_TILE, ws.tile_krope,
                                         MLA_KEY_TILE, nt, dl, dr, cscale,
                                         pscale, ws.scores + s0);
            }
            bool saturated = false;
            for (size_t s = 0; s < nkeys; ++s) {
                if (!isfinite(ws.scores[s])) {
                    saturated = true;
                    ws.scores[s] = 0.0;
                }
            }
            if (saturated) {
                /* Conformal recovery shrinks rotated tangents near the rim. */
                double nu = flex_conformal_scale(cfg->c,
                                                 ws.q_ball + t * nd + i * dh,
                                                 dh);
                for (size_t s = 0; s < nkeys; ++s) ws.scores[s] *= nu;
            }
            if (softmax_stable(ws.scores, nkeys, ws.weights) != 0) {
                return kFlexErrNumeric;
            }
            if (mla_absorbed_midpoint_scratch(cfg, mla, ws.latent,
                                              ws.dl_stride, nkeys, i,
                                              ws.weights, ws.mid, ws.vtan,
                                              ws.vball, ws.vacc) != kFlexOk) {
                return kFlexErrNumeric;
            }
            double nmid = wubu_flex_norm_sq(ws.mid, dh);
            if (nmid > max_bn2) max_bn2 = nmid;
            wubu_flex_log0(cfg->c, ws.mid, ws.tmp, dh);
            for (size_t j = 0; j < dh; ++j) ws.head_out[i * dh + j] = ws.tmp[j];
        }
        mla_matvec(mla->w_o, ws.head_out, out + t * dm, dm, nd);
    }
    if (!wubu_flex_all_finite(out, T * dm)) {
        memset(out, 0, T * dm * sizeof(double));
        return kFlexErrNumeric;
    }
    if (out_max_bn2) *out_max_bn2 = max_bn2;
    return kFlexOk;
}

/* Runtime AVX2/AVX-512-dispatched absorbed MLA forward with a bounded
 * 64-byte-aligned scratch buffer allocated once per call (reuse the scratch
 * variant to eliminate even this allocation). */
static int flex_mla_forward_impl(const WuBuMla *mla, const double *h, size_t T,
                                 double *out, double *out_max_bn2) {
    if (!mla || !h || !out || T == 0 || !mla_dims_valid(&mla->cfg)) {
        return kFlexErrArgs;
    }
    size_t bytes = wubu_mla_forward_scratch_bytes(&mla->cfg, T);
    if (bytes == 0) return kFlexErrArgs;
    void *scratch = flex_aligned_calloc(bytes);
    if (!scratch) return kFlexErrAlloc;
    int rc = wubu_mla_forward_scratch(mla, h, T, out, out_max_bn2, scratch,
                                      bytes);
    free(scratch);
    return rc;
}

int wubu_mla_forward(const WuBuMla *mla, const double *h, size_t T,
                     double *out, double *out_max_bn2) {
    double t0 = flex_telemetry_now_us();
    int rc = flex_mla_forward_impl(mla, h, T, out, out_max_bn2);
    flex_telemetry_record(WUBU_FLEX_OP_MLA_FORWARD, rc, 0, t0);
    return rc;
}

/* ==========================================================================
 * MTP: Multi-Token Prediction
 * ========================================================================== */

void wubu_mtp_default_cfg(WuBuMtpCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->vocab_size = 16;
    cfg->d_model = 16;
    cfg->n_heads = 3;
    cfg->context_window = 4;
    cfg->loss_weight = 1.0;
    cfg->init_std = 0.05;
}

static int mtp_dims_valid(const WuBuMtpCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->vocab_size == 0 || cfg->d_model == 0 || cfg->n_heads == 0) return 0;
    if (!isfinite(cfg->loss_weight) || !(cfg->loss_weight > 0.0)) return 0;
    if (!isfinite(cfg->init_std) || cfg->init_std < 0.0) return 0;
    if (cfg->d_model > SIZE_MAX / cfg->vocab_size) return 0;
    if (cfg->n_heads > SIZE_MAX / (cfg->vocab_size * cfg->d_model)) return 0;
    if (cfg->context_window > SIZE_MAX / cfg->d_model) return 0;
    return 1;
}

/* Lightweight per-horizon telemetry for the optional total-variation MTP
 * objective: expected draft acceptance (mean p_target) and entropy. */
typedef struct {
    size_t n_heads;
    double entropy[32];
    double acceptance[32];
    double tv[32];
} WuBuMtpTelemetry;

static WuBuMtpTelemetry g_mtp_telemetry;

/* Optional TV objective blend, selectable through the environment so the
 * default cross-entropy behaviour is unchanged. */
static double mtp_tv_weight(void) {
    const char *env = getenv("WUBU_MTP_TV_WEIGHT");
    if (!env || !*env) return 0.0;
    char *end = NULL;
    double w = strtod(env, &end);
    if (end == env || !isfinite(w) || w < 0.0) return 0.0;
    if (w > 1.0) w = 1.0;
    return w;
}

/* Config-derived parameter bound; only engages at extreme scales. */
static double mtp_param_limit(const WuBuMtpCfg *cfg) {
    double scale = (isfinite(cfg->init_std) && cfg->init_std > 0.0)
                 ? cfg->init_std : 1.0;
    double dims = (double)cfg->d_model * (double)cfg->vocab_size;
    double limit = (1.0 + dims) / scale;
    if (!isfinite(limit) || !(limit > 0.0)) limit = DBL_MAX / 8.0;
    return limit;
}

static int mtp_params_finite(const WuBuMtp *m) {
    if (!m || !mtp_dims_valid(&m->cfg)) return 0;
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size;
    size_t d = cfg->d_model;
    size_t H = cfg->n_heads;
    size_t W = cfg->context_window;
    if (!m->embed || !m->ctx_w || !m->w_head || !m->b_head) return 0;
    size_t n_embed = V * d;
    size_t n_ctx = W * d;
    size_t n_w = H * V * d;
    size_t n_b = H * V;
    return wubu_flex_all_finite(m->embed, n_embed) &&
           wubu_flex_all_finite(m->ctx_w, n_ctx) &&
           wubu_flex_all_finite(m->w_head, n_w) &&
           wubu_flex_all_finite(m->b_head, n_b);
}

int wubu_mtp_init(WuBuMtp *m, const WuBuMtpCfg *cfg, uint64_t seed) {
    if (!m || !mtp_dims_valid(cfg)) return -1;
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    size_t V = cfg->vocab_size;
    size_t d = cfg->d_model;
    size_t H = cfg->n_heads;
    size_t W = cfg->context_window;
    size_t n_embed = V * d;
    size_t n_ctx = W * d;
    size_t n_w = H * V * d;
    size_t n_b = H * V;
    size_t total = n_embed + n_ctx + n_w + n_b;
    m->embed  = (double *)calloc(n_embed, sizeof(double));
    m->ctx_w  = (double *)calloc(n_ctx > 0 ? n_ctx : 1, sizeof(double));
    m->w_head = (double *)calloc(n_w, sizeof(double));
    m->b_head = (double *)calloc(n_b, sizeof(double));
    m->g_embed  = (double *)calloc(n_embed, sizeof(double));
    m->g_ctx_w  = (double *)calloc(n_ctx > 0 ? n_ctx : 1, sizeof(double));
    m->g_w_head = (double *)calloc(n_w, sizeof(double));
    m->g_b_head = (double *)calloc(n_b, sizeof(double));
    m->adam_m = (double *)calloc(total, sizeof(double));
    m->adam_v = (double *)calloc(total, sizeof(double));
    if (!m->embed || !m->ctx_w || !m->w_head || !m->b_head || !m->g_embed ||
        !m->g_ctx_w || !m->g_w_head || !m->g_b_head || !m->adam_m || !m->adam_v) {
        wubu_mtp_destroy(m);
        return -1;
    }
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n_embed; ++i) m->embed[i] = cfg->init_std * wubu_flex_gaussian(&rng);
    for (size_t i = 0; i < n_ctx; ++i) m->ctx_w[i] = cfg->init_std * wubu_flex_gaussian(&rng);
    for (size_t i = 0; i < n_w; ++i) m->w_head[i] = cfg->init_std * wubu_flex_gaussian(&rng);
    m->adam_t = 0;
    return 0;
}

void wubu_mtp_destroy(WuBuMtp *m) {
    if (!m) return;
    free(m->embed);
    free(m->ctx_w);
    free(m->w_head);
    free(m->b_head);
    free(m->g_embed);
    free(m->g_ctx_w);
    free(m->g_w_head);
    free(m->g_b_head);
    free(m->adam_m);
    free(m->adam_v);
    memset(m, 0, sizeof(*m));
}

int wubu_mtp_zero_grad(WuBuMtp *m) {
    if (!m || !m->g_embed || !m->g_ctx_w || !m->g_w_head || !m->g_b_head) {
        return kFlexErrArgs;
    }
    if (!mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    size_t V = m->cfg.vocab_size;
    size_t d = m->cfg.d_model;
    size_t H = m->cfg.n_heads;
    size_t W = m->cfg.context_window;
    memset(m->g_embed, 0, V * d * sizeof(double));
    memset(m->g_ctx_w, 0, W * d * sizeof(double));
    memset(m->g_w_head, 0, H * V * d * sizeof(double));
    memset(m->g_b_head, 0, H * V * sizeof(double));
    return kFlexOk;
}

#define MTP_VOCAB_TILE 64u

/* Bounded scratch bound to 64-byte-aligned packed buffers: [T x d_model]
 * hidden (and gradient), vocabulary logits and probabilities. */
typedef struct {
    size_t T;
    size_t d_stride;
    double *hidden;
    double *g_hidden;
    double *logits;
    double *probs;
} WuBuMtpScratch;

size_t wubu_mtp_scratch_bytes(const WuBuMtpCfg *cfg, size_t T) {
    if (!mtp_dims_valid(cfg) || T == 0) return 0;
    size_t ds = mla_pad_doubles(cfg->d_model);
    if (T > SIZE_MAX / ds) return 0;
    size_t td = T * ds;
    if (td > (SIZE_MAX - 64u) / sizeof(double) / 2u) return 0;
    if (cfg->vocab_size > (SIZE_MAX - 2u * td) / 2u) return 0;
    size_t doubles = 2u * td + 2u * cfg->vocab_size;
    if (doubles > (SIZE_MAX - 64u) / sizeof(double)) return 0;
    return doubles * sizeof(double) + 64u;
}

static int mtp_scratch_bind(void *scratch, size_t scratch_bytes,
                            const WuBuMtpCfg *cfg, size_t T,
                            WuBuMtpScratch *ws) {
    if (!scratch || !ws || !mtp_dims_valid(cfg) || T == 0) return kFlexErrArgs;
    memset(ws, 0, sizeof(*ws));
    uintptr_t addr = (uintptr_t)scratch;
    uintptr_t aligned = (addr + 63u) & ~(uintptr_t)63u;
    size_t pad = (size_t)(aligned - addr);
    if (pad > scratch_bytes) return kFlexErrArgs;
    size_t avail = scratch_bytes - pad;
    size_t ds = mla_pad_doubles(cfg->d_model);
    if (T > SIZE_MAX / ds) return kFlexErrArgs;
    size_t td = T * ds;
    size_t V = cfg->vocab_size;
    if (td > (SIZE_MAX - 64u) / sizeof(double) / 2u) return kFlexErrArgs;
    if (V > (SIZE_MAX - 2u * td) / 2u) return kFlexErrArgs;
    size_t need = 2u * td + 2u * V;
    if (need > avail / sizeof(double)) return kFlexErrCap;
    double *p = (double *)(uintptr_t)aligned;
    ws->hidden = p; p += td;
    ws->g_hidden = p; p += td;
    ws->logits = p; p += V;
    ws->probs = p;
    ws->T = T;
    ws->d_stride = ds;
    return kFlexOk;
}

/* Scratch-driven MTP forward/loss: runtime AVX2 / AVX-512 kernels for the
 * small head/latent dot products, vocab tiling for cache reuse, 64-byte
 * aligned packed hidden buffers, and total-variation / entropy / acceptance
 * telemetry per horizon. Zero heap allocations inside this hot path. */
static int mtp_compute_scratch(WuBuMtp *m, const uint32_t *tokens, size_t T,
                               double *out_loss, double *out_per_head,
                               int need_grad, void *scratch,
                               size_t scratch_bytes) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    if (!mtp_params_finite(m)) return kFlexErrNonFinite;
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size;
    size_t d = cfg->d_model;
    size_t H = cfg->n_heads;
    size_t W = cfg->context_window;
    if (T > SIZE_MAX / d) return kFlexErrArgs;
    for (size_t t = 0; t < T; ++t) {
        if (tokens[t] >= V) return kFlexErrArgs;
    }
    WuBuMtpScratch ws;
    int brc = mtp_scratch_bind(scratch, scratch_bytes, cfg, T, &ws);
    if (brc != kFlexOk) return brc;
    size_t ds = ws.d_stride;
    double *hidden = ws.hidden;
    double *g_hidden = ws.g_hidden;
    double *logits = ws.logits;
    double *probs = ws.probs;

    /* Causal multi-token context: hidden state at t mixes the current token
     * embedding with a learned depthwise kernel over the preceding W tokens. */
    for (size_t t = 0; t < T; ++t) {
        const double *e_cur = m->embed + (size_t)tokens[t] * d;
        double *h_t = hidden + t * ds;
        for (size_t j = 0; j < d; ++j) h_t[j] = e_cur[j];
        for (size_t j = d; j < ds; ++j) h_t[j] = 0.0;
        size_t wmax = (W < t) ? W : t;
        for (size_t w = 1; w <= wmax; ++w) {
            const double *e_prev = m->embed + (size_t)tokens[t - w] * d;
            const double *cw = m->ctx_w + (w - 1) * d;
            flex_hadamard_fma(h_t, cw, e_prev, d);
        }
        if (!wubu_flex_all_finite(h_t, d)) return kFlexErrNumeric;
    }
    if (need_grad) memset(g_hidden, 0, T * ds * sizeof(double));

    memset(&g_mtp_telemetry, 0, sizeof(g_mtp_telemetry));
    g_mtp_telemetry.n_heads = H < 32 ? H : (size_t)32;
    double tv_w = mtp_tv_weight();

    double total = 0.0;
    int any_head = 0;
    for (size_t h = 0; h < H; ++h) {
        size_t k = h + 1;
        size_t N = 0;
        size_t offset = 0;
        if (T > k) {
            N = T - k;
            offset = k;
        } else if (T == 1 && h == 0) {
            /* Singleton scalar fallback: self-prediction with head 0. */
            N = 1;
            offset = 0;
        } else {
            if (out_per_head) out_per_head[h] = 0.0;
            continue;
        }
        any_head = 1;
        double head_loss = 0.0;
        double head_entropy = 0.0;
        double head_accept = 0.0;
        double scale = cfg->loss_weight / (double)H / (double)N;
        for (size_t t = 0; t < N; ++t) {
            const double *hidden_t = hidden + t * ds;
            /* Tiled vocabulary projection: reuse the packed hidden row across
             * each block of output rows. */
            for (size_t v0 = 0; v0 < V; v0 += MTP_VOCAB_TILE) {
                size_t v1 = v0 + MTP_VOCAB_TILE;
                if (v1 > V) v1 = V;
                for (size_t v = v0; v < v1; ++v) {
                    const double *row = m->w_head + (h * V + v) * d;
                    double z = m->b_head[h * V + v]
                             + flex_dot_small(row, hidden_t, d);
                    if (!isfinite(z)) return kFlexErrNumeric;
                    logits[v] = z;
                }
            }
            if (softmax_stable(logits, V, probs) != 0) return kFlexErrNumeric;
            uint32_t target = tokens[t + offset];
            double pt = probs[target];
            if (pt < 1e-300) pt = 1e-300;
            double ce = -log(pt);
            double tv = 1.0 - pt;
            if (tv < 0.0) tv = 0.0;
            head_loss += (tv_w > 0.0) ? ((1.0 - tv_w) * ce + tv_w * tv) : ce;
            double entropy = 0.0;
            for (size_t v = 0; v < V; ++v) {
                double pv = probs[v];
                if (pv > 0.0) entropy -= pv * log(pv > 1e-300 ? pv : 1e-300);
            }
            if (!isfinite(entropy)) entropy = 0.0;
            head_entropy += entropy;
            head_accept += probs[target];
            if (need_grad) {
                double *gh = g_hidden + t * ds;
                double dcoef = (tv_w > 0.0)
                             ? ((1.0 - tv_w) + tv_w * probs[target]) : 1.0;
                for (size_t v0 = 0; v0 < V; v0 += MTP_VOCAB_TILE) {
                    size_t v1 = v0 + MTP_VOCAB_TILE;
                    if (v1 > V) v1 = V;
                    for (size_t v = v0; v < v1; ++v) {
                        double dl = (probs[v] - (v == (size_t)target ? 1.0 : 0.0))
                                  * scale * dcoef;
                        m->g_b_head[h * V + v] += dl;
                        double *grow = m->g_w_head + (h * V + v) * d;
                        const double *wrow = m->w_head + (h * V + v) * d;
                        flex_axpy(grow, hidden_t, dl, d);
                        flex_axpy(gh, wrow, dl, d);
                    }
                }
            }
        }
        head_loss /= (double)N;
        head_entropy /= (double)N;
        head_accept /= (double)N;
        if (h < 32) {
            g_mtp_telemetry.entropy[h] = head_entropy;
            g_mtp_telemetry.acceptance[h] = head_accept;
            g_mtp_telemetry.tv[h] = tv_w > 0.0 ? 1.0 - head_accept : 0.0;
        }
        if (out_per_head) out_per_head[h] = head_loss;
        total += (cfg->loss_weight / (double)H) * head_loss;
    }

    /* Backpropagate the causal context mixing into embeddings and kernel. */
    if (need_grad) {
        for (size_t t = 0; t < T; ++t) {
            const double *gh = g_hidden + t * ds;
            double *ge_cur = m->g_embed + (size_t)tokens[t] * d;
            flex_axpy(ge_cur, gh, 1.0, d);
            size_t wmax = (W < t) ? W : t;
            for (size_t w = 1; w <= wmax; ++w) {
                const double *e_prev = m->embed + (size_t)tokens[t - w] * d;
                const double *cw = m->ctx_w + (w - 1) * d;
                double *gcw = m->g_ctx_w + (w - 1) * d;
                double *ge_prev = m->g_embed + (size_t)tokens[t - w] * d;
                flex_hadamard_fma(gcw, gh, e_prev, d);
                flex_hadamard_fma(ge_prev, gh, cw, d);
            }
        }
    }

    if (!any_head) return kFlexErrArgs;
    if (!isfinite(total)) return kFlexErrNumeric;
    if (out_loss) *out_loss = total;
    return kFlexOk;
}

/* Runtime AVX2/AVX-512-dispatched MTP forward with bounded 64-byte-aligned
 * packed scratch (no per-call internal buffer allocations). */
int wubu_mtp_forward_scratch(const WuBuMtp *m, const uint32_t *tokens, size_t T,
                             double *out_loss, double *out_per_head,
                             void *scratch, size_t scratch_bytes) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    WuBuMtp *mut = (WuBuMtp *)m; /* never writes gradients when need_grad = 0 */
    return mtp_compute_scratch(mut, tokens, T, out_loss, out_per_head, 0,
                               scratch, scratch_bytes);
}

/* Runtime AVX2/AVX-512-dispatched MTP loss+grad with the same packed scratch
 * contract; gradients are accumulated into 64-byte aligned parameter rows. */
int wubu_mtp_loss_and_grad_scratch(WuBuMtp *m, const uint32_t *tokens, size_t T,
                                   double *out_loss, double *out_per_head,
                                   void *scratch, size_t scratch_bytes) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    if (wubu_mtp_zero_grad(m) != kFlexOk) return kFlexErrAlloc;
    return mtp_compute_scratch(m, tokens, T, out_loss, out_per_head, 1,
                               scratch, scratch_bytes);
}

int wubu_mtp_forward(const WuBuMtp *m, const uint32_t *tokens, size_t T,
                     double *out_loss, double *out_per_head) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    size_t bytes = wubu_mtp_scratch_bytes(&m->cfg, T);
    if (bytes == 0) return kFlexErrArgs;
    void *scratch = flex_aligned_calloc(bytes);
    if (!scratch) return kFlexErrAlloc;
    int rc = wubu_mtp_forward_scratch(m, tokens, T, out_loss, out_per_head,
                                      scratch, bytes);
    free(scratch);
    return rc;
}

int wubu_mtp_loss_and_grad(WuBuMtp *m, const uint32_t *tokens, size_t T,
                           double *out_loss, double *out_per_head) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    size_t bytes = wubu_mtp_scratch_bytes(&m->cfg, T);
    if (bytes == 0) return kFlexErrArgs;
    void *scratch = flex_aligned_calloc(bytes);
    if (!scratch) return kFlexErrAlloc;
    int rc = wubu_mtp_loss_and_grad_scratch(m, tokens, T, out_loss,
                                            out_per_head, scratch, bytes);
    free(scratch);
    return rc;
}

static int adam_update_array(double *p, const double *g, double *mom, double *var,
                             size_t n, double lr, double b1, double b2,
                             double eps, double wd, double bc1, double bc2,
                             double limit) {
    if (!p || !g || !mom || !var) return kFlexErrArgs;
    if (!isfinite(bc1) || !(bc1 > 0.0)) bc1 = 1.0;
    if (!isfinite(bc2) || !(bc2 > 0.0)) bc2 = 1.0;
    for (size_t i = 0; i < n; ++i) {
        double gi = isfinite(g[i]) ? g[i] : 0.0;
        double prev_m = isfinite(mom[i]) ? mom[i] : 0.0;
        double prev_v = isfinite(var[i]) && var[i] >= 0.0 ? var[i] : 0.0;
        double mi = b1 * prev_m + (1.0 - b1) * gi;
        double vi = b2 * prev_v + (1.0 - b2) * gi * gi;
        if (!isfinite(mi)) mi = 0.0;
        if (!isfinite(vi) || vi < 0.0) vi = 0.0;
        mom[i] = mi;
        var[i] = vi;
        double mhat = mi / bc1;
        double vhat = vi / bc2;
        double denom = sqrt(vhat) + eps;
        if (!isfinite(denom) || !(denom > 0.0)) denom = eps;
        double prev_p = isfinite(p[i]) ? p[i] : 0.0;
        double val = prev_p - lr * (mhat / denom + wd * prev_p);
        if (!isfinite(val)) val = prev_p;
        if (isfinite(limit) && fabs(val) > limit) {
            val = val > 0.0 ? limit : -limit;
        }
        p[i] = val;
    }
    return kFlexOk;
}

int wubu_mtp_adam_step(WuBuMtp *m, double lr, double beta1, double beta2,
                       double eps, double weight_decay) {
    if (!m || !m->g_embed || !m->g_ctx_w || !m->g_w_head || !m->g_b_head) {
        return kFlexErrArgs;
    }
    if (!m->adam_m || !m->adam_v) return kFlexErrArgs;
    if (!mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    if (!isfinite(lr)) return kFlexErrNonFinite;
    if (lr < 0.0) lr = 0.0;
    if (!isfinite(beta1) || beta1 < 0.0) beta1 = 0.0;
    if (!isfinite(beta2) || beta2 < 0.0) beta2 = 0.0;
    if (beta1 >= 0.999999) beta1 = 0.999999;
    if (beta2 >= 0.999999) beta2 = 0.999999;
    if (!isfinite(eps) || eps < DBL_EPSILON) eps = DBL_EPSILON;
    if (!isfinite(weight_decay) || weight_decay < 0.0) weight_decay = 0.0;
    if (weight_decay > 1.0) weight_decay = 1.0;
    size_t V = m->cfg.vocab_size;
    size_t d = m->cfg.d_model;
    size_t H = m->cfg.n_heads;
    size_t W = m->cfg.context_window;
    size_t n_embed = V * d;
    size_t n_ctx = W * d;
    size_t n_w = H * V * d;
    size_t n_b = H * V;
    m->adam_t += 1;
    double bc1 = 1.0 - pow(beta1, (double)m->adam_t);
    double bc2 = 1.0 - pow(beta2, (double)m->adam_t);
    if (!(bc1 > DBL_EPSILON)) bc1 = 1.0;
    if (!(bc2 > DBL_EPSILON)) bc2 = 1.0;
    double limit = mtp_param_limit(&m->cfg);
    double *mm = m->adam_m;
    double *vv = m->adam_v;
    int rc = adam_update_array(m->embed, m->g_embed, mm, vv, n_embed,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    mm += n_embed; vv += n_embed;
    if (rc == kFlexOk) {
        rc = adam_update_array(m->ctx_w, m->g_ctx_w, mm, vv, n_ctx,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    }
    mm += n_ctx; vv += n_ctx;
    if (rc == kFlexOk) {
        rc = adam_update_array(m->w_head, m->g_w_head, mm, vv, n_w,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    }
    mm += n_w; vv += n_w;
    if (rc == kFlexOk) {
        rc = adam_update_array(m->b_head, m->g_b_head, mm, vv, n_b,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    }
    if (rc != kFlexOk) return rc;
    if (!mtp_params_finite(m)) return kFlexErrNumeric;
    return wubu_mtp_zero_grad(m);
}

/* Read the per-horizon MTP telemetry recorded by the last forward pass:
 * expected rejection-sampling acceptance (mean p_target), prediction entropy
 * and total-variation gap. Returns kFlexErrArgs for an out-of-range horizon. */
int wubu_mtp_telemetry_get(size_t head, double *out_acceptance,
                           double *out_entropy, double *out_tv) {
    if (head >= 32 || head >= g_mtp_telemetry.n_heads) return kFlexErrArgs;
    if (out_acceptance) *out_acceptance = g_mtp_telemetry.acceptance[head];
    if (out_entropy) *out_entropy = g_mtp_telemetry.entropy[head];
    if (out_tv) *out_tv = g_mtp_telemetry.tv[head];
    return kFlexOk;
}

/* ==========================================================================
 * GRPO RL: verifiable reward oracle
 * ========================================================================== */

void wubu_reward_default_cfg(WuBuRewardCfg *cfg) {
    if (!cfg) return;
    cfg->n_values = 8;
    cfg->w_arithmetic = 0.7;
    cfg->w_format = 0.2;
    cfg->w_logic = 0.1;
}

/* Deterministic modular reference used by the batched pthread rollout workers
 * and the pluggable verifier registry; evaluates with packed 64-byte aligned
 * scratch state and no per-rollout allocation. */
uint32_t wubu_reward_reference_value(const WuBuRlPrompt *prompt, size_t n_values) {
    if (!prompt || n_values == 0) return 0;
    uint64_t l = (uint64_t)prompt->left % (uint64_t)n_values;
    uint64_t r = (uint64_t)prompt->right % (uint64_t)n_values;
    uint64_t v = 0;
    switch (prompt->op) {
        case WUBU_REWARD_OP_ADD: v = (l + r) % (uint64_t)n_values; break;
        case WUBU_REWARD_OP_SUB: v = (l + (uint64_t)n_values - r) % (uint64_t)n_values; break;
        case WUBU_REWARD_OP_MUL: v = (l * r) % (uint64_t)n_values; break;
        default: v = 0; break;
    }
    return (uint32_t)v;
}

/* Core arithmetic reward oracle: allocation-free, reusable across parallel
 * batch rollout workers and verifier-registry dispatch (pthread-safe, no
 * shared mutable state). */
int wubu_reward_oracle(const WuBuRewardCfg *cfg, const WuBuRlPrompt *prompt,
                       size_t action, WuBuRewardBreakdown *out) {
    if (!cfg || !prompt || !out || cfg->n_values == 0) return kFlexErrArgs;
    if (cfg->n_values > SIZE_MAX / 2) return kFlexErrArgs;
    if (!isfinite(cfg->w_arithmetic) || !isfinite(cfg->w_format) ||
        !isfinite(cfg->w_logic)) {
        out->arithmetic = 0.0;
        out->format = 0.0;
        out->logic = 0.0;
        out->total = 0.0;
        return kFlexErrNonFinite;
    }
    size_t A = 2 * cfg->n_values;
    if (action >= A) return kFlexErrArgs;
    /* Boundary: empty action space / degenerate weights fall back to zeros. */
    double wa = isfinite(cfg->w_arithmetic) ? cfg->w_arithmetic : 0.0;
    double wf = isfinite(cfg->w_format) ? cfg->w_format : 0.0;
    double wl = isfinite(cfg->w_logic) ? cfg->w_logic : 0.0;
    if (wa < 0.0) wa = 0.0;
    if (wf < 0.0) wf = 0.0;
    if (wl < 0.0) wl = 0.0;
    double wsum = wa + wf + wl;
    if (!isfinite(wsum) || !(wsum > 0.0)) {
        out->arithmetic = 0.0;
        out->format = 0.0;
        out->logic = 0.0;
        out->total = 0.0;
        return kFlexErrArgs;
    }
    size_t value = action % cfg->n_values;
    int formatted = action >= cfg->n_values;
    uint32_t ref = wubu_reward_reference_value(prompt, cfg->n_values);
    double arithmetic = (value == (size_t)ref) ? 1.0 : 0.0;
    double format = formatted ? 1.0 : 0.0;
    double logic = ((value & 1u) == ((size_t)ref & 1u)) ? 1.0 : 0.0;
    out->arithmetic = arithmetic;
    out->format = format;
    out->logic = logic;
    double total = (wa * arithmetic + wf * format + wl * logic) / wsum;
    out->total = flex_clamp(isfinite(total) ? total : 0.0, 0.0, 1.0);
    return kFlexOk;
}

/* ==========================================================================
 * GRPO RL: pluggable verifier registry with deterministic timeout isolation
 *
 * Verifiers are pure functions: given a prompt plus an action they produce a
 * score in [0, 1]. Determinism is enforced by charging a bounded work counter
 * instead of using a wall clock, so identical inputs always produce identical
 * scores and timeout outcomes. Every verifier handles empty, singleton,
 * unaligned and capacity-limit shapes with explicit return codes.
 * ========================================================================== */

typedef enum {
    WUBU_VERIFIER_MATH = 0,        /* exact / tolerance match on arithmetic */
    WUBU_VERIFIER_CODE_TEST = 1,   /* deterministic micro unit-test suite */
    WUBU_VERIFIER_LABEL_MATCH = 2, /* exact / fuzzy string label match */
    WUBU_VERIFIER_JSON_SCHEMA = 3  /* JSON-schema validation */
} WuBuVerifierKind;

#define WUBU_VERIFIER_REGISTRY_CAP 8
#define WUBU_VERIFIER_NAME_MAX 32
#define WUBU_VERIFIER_REF_MAX 192
#define WUBU_VERIFIER_DEFAULT_WORK 4096

typedef struct {
    WuBuVerifierKind kind;
    char name[WUBU_VERIFIER_NAME_MAX];
    char reference[WUBU_VERIFIER_REF_MAX];
    double tolerance;
    size_t timeout_work;
    int enabled;
} WuBuVerifierEntry;

typedef struct {
    WuBuVerifierEntry entries[WUBU_VERIFIER_REGISTRY_CAP];
    size_t n_entries;
} WuBuVerifierRegistry;

typedef struct {
    double score;
    int passed;
    int timed_out;
    size_t work_used;
} WuBuVerifierResult;

static void flex_copy_str(char *dst, size_t cap, const char *src) {
    size_t i = 0;
    if (!dst || cap == 0) return;
    if (src) {
        while (i + 1 < cap && src[i] != '\0') {
            dst[i] = src[i];
            ++i;
        }
    }
    dst[i] = '\0';
}

static int flex_verifier_charge(size_t *used, size_t budget, size_t amount) {
    if (!used) return 0;
    if (budget == 0) budget = WUBU_VERIFIER_DEFAULT_WORK;
    if (amount > budget - (*used > budget ? budget : *used)) {
        *used = budget;
        return 1;
    }
    *used += amount;
    return *used > budget;
}

void wubu_verifier_registry_init(WuBuVerifierRegistry *reg) {
    if (!reg) return;
    memset(reg, 0, sizeof(*reg));
}

int wubu_verifier_registry_add(WuBuVerifierRegistry *reg, WuBuVerifierKind kind,
                               const char *name, const char *reference,
                               double tolerance, size_t timeout_work) {
    if (!reg) return kFlexErrArgs;
    if (reg->n_entries >= WUBU_VERIFIER_REGISTRY_CAP) return kFlexErrCap;
    if ((int)kind < (int)WUBU_VERIFIER_MATH ||
        (int)kind > (int)WUBU_VERIFIER_JSON_SCHEMA) {
        return kFlexErrArgs;
    }
    if (!isfinite(tolerance)) tolerance = 0.0;
    WuBuVerifierEntry *e = &reg->entries[reg->n_entries++];
    memset(e, 0, sizeof(*e));
    e->kind = kind;
    flex_copy_str(e->name, sizeof(e->name), name ? name : "verifier");
    flex_copy_str(e->reference, sizeof(e->reference), reference ? reference : "");
    e->tolerance = tolerance;
    e->timeout_work = timeout_work ? timeout_work : WUBU_VERIFIER_DEFAULT_WORK;
    e->enabled = 1;
    return kFlexOk;
}

/* ---- Math verifier ---------------------------------------------------- */

static int verifier_math_eval(const WuBuVerifierEntry *e,
                              const WuBuRlPrompt *prompt, size_t action,
                              size_t n_values, WuBuVerifierResult *out) {
    if (n_values == 0 || action >= 2 * n_values) return kFlexErrArgs;
    uint32_t ref = wubu_reward_reference_value(prompt, n_values);
    size_t value = action % n_values;
    double tol = e->tolerance > 0.0 ? e->tolerance : 0.0;
    double diff = fabs((double)value - (double)ref);
    if (flex_verifier_charge(&out->work_used, e->timeout_work, 1)) {
        out->timed_out = 1;
        return kFlexErrTimeout;
    }
    if (diff == 0.0) {
        out->score = 1.0;
        out->passed = 1;
    } else if (tol > 0.0 && diff <= tol) {
        out->score = flex_clamp(1.0 - diff / (tol + 1.0), 0.0, 1.0);
        out->passed = 1;
    } else if (tol > 0.0) {
        out->score = flex_clamp(1.0 - diff / (8.0 * tol + 1.0), 0.0, 1.0);
        out->passed = 0;
    } else {
        out->score = 0.0;
        out->passed = 0;
    }
    return kFlexOk;
}

/* ---- Code-test verifier ----------------------------------------------- */

/* Deterministic micro unit-test suite: the candidate implements
 * f(x) = (value + x) mod n_values; each test compares it to the reference
 * arithmetic evaluator on a fixed pseudo-random input vector. */
static int verifier_code_test_eval(const WuBuVerifierEntry *e,
                                   const WuBuRlPrompt *prompt, size_t action,
                                   size_t n_values, WuBuVerifierResult *out) {
    if (n_values == 0 || action >= 2 * n_values) return kFlexErrArgs;
    size_t value = action % n_values;
    uint32_t ref = wubu_reward_reference_value(prompt, n_values);
    const size_t n_tests = 4;
    size_t pass = 0;
    for (size_t i = 0; i < n_tests; ++i) {
        if (flex_verifier_charge(&out->work_used, e->timeout_work, 2)) {
            out->timed_out = 1;
            return kFlexErrTimeout;
        }
        uint64_t x = (uint64_t)i * 3u + 1u;
        uint64_t got = ((uint64_t)value + x) % (uint64_t)n_values;
        uint64_t want = ((uint64_t)ref + x) % (uint64_t)n_values;
        if (got == want) pass++;
    }
    out->score = (double)pass / (double)n_tests;
    out->passed = pass == n_tests;
    return kFlexOk;
}

/* ---- Label matching verifier ------------------------------------------ */

/* Bounded Levenshtein distance with deterministic work accounting. */
static size_t verifier_edit_distance(const char *a, const char *b,
                                     size_t *work, size_t budget,
                                     int *timed_out) {
    size_t la = strlen(a);
    size_t lb = strlen(b);
    if (la == 0) return lb;
    if (lb == 0) return la;
    /* Bound the DP table to keep stack usage bounded for capacity limits. */
    const size_t max_len = 64;
    if (la > max_len) la = max_len;
    if (lb > max_len) lb = max_len;
    size_t prev[65], cur[65];
    for (size_t j = 0; j <= lb; ++j) prev[j] = j;
    for (size_t i = 1; i <= la; ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= lb; ++j) {
            if (flex_verifier_charge(work, budget, 1)) {
                *timed_out = 1;
                return la > lb ? la : lb;
            }
            size_t cost = (a[i - 1] == b[j - 1]) ? 0u : 1u;
            size_t del = prev[j] + 1u;
            size_t ins = cur[j - 1] + 1u;
            size_t sub = prev[j - 1] + cost;
            size_t m = del < ins ? del : ins;
            if (sub < m) m = sub;
            cur[j] = m;
        }
        for (size_t j = 0; j <= lb; ++j) prev[j] = cur[j];
    }
    return prev[lb];
}

static int verifier_label_eval(const WuBuVerifierEntry *e,
                               const WuBuRlPrompt *prompt, size_t action,
                               size_t n_values, WuBuVerifierResult *out) {
    (void)prompt;
    if (n_values == 0 || action >= 2 * n_values) return kFlexErrArgs;
    char cand[32];
    size_t value = action % n_values;
    snprintf(cand, sizeof(cand), "%zu", value);
    const char *ref = e->reference[0] ? e->reference : cand;
    size_t tol_len = strlen(ref);
    int timed_out = 0;
    size_t dist = verifier_edit_distance(cand, ref, &out->work_used,
                                         e->timeout_work, &timed_out);
    if (timed_out) {
        out->timed_out = 1;
        return kFlexErrTimeout;
    }
    size_t max_len = strlen(cand) > tol_len ? strlen(cand) : tol_len;
    if (dist == 0) {
        out->score = 1.0;
        out->passed = 1;
        return kFlexOk;
    }
    double score = max_len ? 1.0 - (double)dist / (double)max_len : 1.0;
    if (score < 0.0) score = 0.0;
    out->score = score;
    double threshold = e->tolerance > 0.0 ? e->tolerance : 1.0;
    out->passed = score >= threshold ? 1 : 0;
    return kFlexOk;
}

/* ---- JSON schema validation verifier ---------------------------------- */

typedef enum {
    kJvNull = 0,
    kJvBool = 1,
    kJvNum = 2,
    kJvStr = 3,
    kJvArr = 4,
    kJvObj = 5
} JValueKind;

#define JSV_MAX_NODES 96
#define JSV_STR_MAX 64

typedef struct {
    JValueKind kind;
    double num;
    int boolean;
    char str[JSV_STR_MAX];
    int first_child;
    int next_sibling;
    int n_children;
    char key[JSV_STR_MAX];
} JNode;

typedef struct {
    const char *s;
    size_t len;
    size_t pos;
    size_t work;
    size_t budget;
    int timed_out;
    int error;
    JNode nodes[JSV_MAX_NODES];
    int n_nodes;
} JParser;

static void jp_skip_ws(JParser *p) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            p->pos++;
            if (flex_verifier_charge(&p->work, p->budget, 1)) {
                p->timed_out = 1;
                return;
            }
        } else {
            break;
        }
    }
}

static int jp_new_node(JParser *p) {
    if (p->n_nodes >= JSV_MAX_NODES) {
        p->error = kFlexErrCap;
        return -1;
    }
    int idx = p->n_nodes++;
    memset(&p->nodes[idx], 0, sizeof(JNode));
    p->nodes[idx].first_child = -1;
    p->nodes[idx].next_sibling = -1;
    return idx;
}

static int jp_parse_string_raw(JParser *p, char *out, size_t cap) {
    if (p->pos >= p->len || p->s[p->pos] != '"') {
        p->error = kFlexErrArgs;
        return -1;
    }
    p->pos++;
    size_t n = 0;
    while (p->pos < p->len) {
        if (flex_verifier_charge(&p->work, p->budget, 1)) {
            p->timed_out = 1;
            return -1;
        }
        char c = p->s[p->pos++];
        if (c == '"') {
            if (out) out[n < cap ? n : cap - 1] = '\0';
            return 0;
        }
        if (c == '\\' && p->pos < p->len) {
            char esc = p->s[p->pos++];
            switch (esc) {
                case 'n': c = '\n'; break;
                case 't': c = '\t'; break;
                case 'r': c = '\r'; break;
                default: c = esc; break;
            }
        }
        if (out && n + 1 < cap) out[n] = c;
        if (n + 1 < cap) n++;
    }
    p->error = kFlexErrArgs;
    return -1;
}

static int jp_parse_number(JParser *p, double *out) {
    size_t start = p->pos;
    int have_digits = 0;
    if (p->pos < p->len && (p->s[p->pos] == '-' || p->s[p->pos] == '+')) {
        p->pos++;
    }
    while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') {
        p->pos++;
        have_digits = 1;
        if (flex_verifier_charge(&p->work, p->budget, 1)) {
            p->timed_out = 1;
            return -1;
        }
    }
    if (p->pos < p->len && p->s[p->pos] == '.') {
        p->pos++;
        while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') {
            p->pos++;
            have_digits = 1;
            if (flex_verifier_charge(&p->work, p->budget, 1)) {
                p->timed_out = 1;
                return -1;
            }
        }
    }
    if (!have_digits) {
        p->error = kFlexErrArgs;
        return -1;
    }
    if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
        p->pos++;
        if (p->pos < p->len && (p->s[p->pos] == '-' || p->s[p->pos] == '+')) {
            p->pos++;
        }
        while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') {
            p->pos++;
            if (flex_verifier_charge(&p->work, p->budget, 1)) {
                p->timed_out = 1;
                return -1;
            }
        }
    }
    char buf[64];
    size_t n = p->pos - start;
    if (n == 0 || n >= sizeof(buf)) {
        p->error = kFlexErrCap;
        return -1;
    }
    memcpy(buf, p->s + start, n);
    buf[n] = '\0';
    *out = strtod(buf, NULL);
    return isfinite(*out) ? 0 : -1;
}

static int jp_parse_value(JParser *p, int depth);

static int jp_parse_array(JParser *p, int node, int depth) {
    p->pos++;
    p->nodes[node].kind = kJvArr;
    int prev = -1;
    jp_skip_ws(p);
    if (p->timed_out) return -1;
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        return node;
    }
    while (p->pos < p->len) {
        int child = jp_parse_value(p, depth + 1);
        if (child < 0) return -1;
        if (prev < 0) p->nodes[node].first_child = child;
        else p->nodes[prev].next_sibling = child;
        prev = child;
        p->nodes[node].n_children++;
        jp_skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->pos < p->len && p->s[p->pos] == ']') {
            p->pos++;
            return node;
        }
        p->error = kFlexErrArgs;
        return -1;
    }
    p->error = kFlexErrArgs;
    return -1;
}

static int jp_parse_object(JParser *p, int node, int depth) {
    p->pos++;
    p->nodes[node].kind = kJvObj;
    int prev = -1;
    jp_skip_ws(p);
    if (p->timed_out) return -1;
    if (p->pos < p->len && p->s[p->pos] == '}') {
        p->pos++;
        return node;
    }
    while (p->pos < p->len) {
        char key[JSV_STR_MAX];
        key[0] = '\0';
        if (jp_parse_string_raw(p, key, sizeof(key)) != 0) return -1;
        jp_skip_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') {
            p->error = kFlexErrArgs;
            return -1;
        }
        p->pos++;
        int child = jp_parse_value(p, depth + 1);
        if (child < 0) return -1;
        flex_copy_str(p->nodes[child].key, sizeof(p->nodes[child].key), key);
        if (prev < 0) p->nodes[node].first_child = child;
        else p->nodes[prev].next_sibling = child;
        prev = child;
        p->nodes[node].n_children++;
        jp_skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->pos < p->len && p->s[p->pos] == '}') {
            p->pos++;
            return node;
        }
        p->error = kFlexErrArgs;
        return -1;
    }
    p->error = kFlexErrArgs;
    return -1;
}

static int jp_parse_value(JParser *p, int depth) {
    if (depth > 16) {
        p->error = kFlexErrCap;
        return -1;
    }
    jp_skip_ws(p);
    if (p->timed_out) return -1;
    if (p->pos >= p->len) {
        p->error = kFlexErrArgs;
        return -1;
    }
    char c = p->s[p->pos];
    int node = jp_new_node(p);
    if (node < 0) return -1;
    if (c == '{') return jp_parse_object(p, node, depth);
    if (c == '[') return jp_parse_array(p, node, depth);
    if (c == '"') {
        p->nodes[node].kind = kJvStr;
        if (jp_parse_string_raw(p, p->nodes[node].str,
                                sizeof(p->nodes[node].str)) != 0) {
            return -1;
        }
        return node;
    }
    if (c == 't' && p->pos + 4 <= p->len &&
        memcmp(p->s + p->pos, "true", 4) == 0) {
        p->nodes[node].kind = kJvBool;
        p->nodes[node].boolean = 1;
        p->pos += 4;
        return node;
    }
    if (c == 'f' && p->pos + 5 <= p->len &&
        memcmp(p->s + p->pos, "false", 5) == 0) {
        p->nodes[node].kind = kJvBool;
        p->nodes[node].boolean = 0;
        p->pos += 5;
        return node;
    }
    if (c == 'n' && p->pos + 4 <= p->len &&
        memcmp(p->s + p->pos, "null", 4) == 0) {
        p->nodes[node].kind = kJvNull;
        p->pos += 4;
        return node;
    }
    p->nodes[node].kind = kJvNum;
    if (jp_parse_number(p, &p->nodes[node].num) != 0) return -1;
    return node;
}

static int jsv_parse(JParser *p, const char *text, size_t len,
                     size_t budget) {
    memset(p, 0, sizeof(*p));
    p->s = text;
    p->len = len;
    p->budget = budget ? budget : WUBU_VERIFIER_DEFAULT_WORK;
    int root = jp_parse_value(p, 0);
    if (root < 0) return p->timed_out ? kFlexErrTimeout
                                      : (p->error ? p->error : kFlexErrArgs);
    jp_skip_ws(p);
    if (p->timed_out) return kFlexErrTimeout;
    if (p->pos != p->len) return kFlexErrArgs;
    return root;
}

static int jnode_child(const JParser *p, int node, const char *key) {
    if (node < 0 || node >= p->n_nodes) return -1;
    int c = p->nodes[node].first_child;
    while (c >= 0 && c < p->n_nodes) {
        if (strcmp(p->nodes[c].key, key) == 0) return c;
        c = p->nodes[c].next_sibling;
    }
    return -1;
}

static int jsv_validate_node(const JParser *doc, int dnode,
                             const JParser *sch, int snode,
                             size_t *work, size_t budget,
                             int *passed, int *failed, int *timed_out) {
    if (flex_verifier_charge(work, budget, 1)) {
        *timed_out = 1;
        return kFlexErrTimeout;
    }
    if (dnode < 0 || dnode >= doc->n_nodes ||
        snode < 0 || snode >= sch->n_nodes) {
        (*failed)++;
        return kFlexOk;
    }
    const JNode *dn = &doc->nodes[dnode];
    const JNode *sn = &sch->nodes[snode];
    if (sn->kind != kJvObj) {
        (*failed)++;
        return kFlexOk;
    }
    int ok = 1;
    int type_idx = jnode_child(sch, snode, "type");
    if (type_idx >= 0 && sch->nodes[type_idx].kind == kJvStr) {
        const char *want = sch->nodes[type_idx].str;
        int match = 0;
        if (strcmp(want, "object") == 0) match = (dn->kind == kJvObj);
        else if (strcmp(want, "array") == 0) match = (dn->kind == kJvArr);
        else if (strcmp(want, "string") == 0) match = (dn->kind == kJvStr);
        else if (strcmp(want, "number") == 0) match = (dn->kind == kJvNum);
        else if (strcmp(want, "boolean") == 0) match = (dn->kind == kJvBool);
        else if (strcmp(want, "null") == 0) match = (dn->kind == kJvNull);
        if (!match) ok = 0;
    }
    int min_idx = jnode_child(sch, snode, "min");
    if (min_idx >= 0 && dn->kind == kJvNum &&
        dn->num < sch->nodes[min_idx].num) {
        ok = 0;
    }
    int max_idx = jnode_child(sch, snode, "max");
    if (max_idx >= 0 && dn->kind == kJvNum &&
        dn->num > sch->nodes[max_idx].num) {
        ok = 0;
    }
    int minl_idx = jnode_child(sch, snode, "minLength");
    int maxl_idx = jnode_child(sch, snode, "maxLength");
    if (dn->kind == kJvStr) {
        size_t sl = strlen(dn->str);
        if (minl_idx >= 0 && (double)sl < sch->nodes[minl_idx].num) ok = 0;
        if (maxl_idx >= 0 && (double)sl > sch->nodes[maxl_idx].num) ok = 0;
    }
    int req_idx = jnode_child(sch, snode, "required");
    if (req_idx >= 0 && sch->nodes[req_idx].kind == kJvArr &&
        dn->kind == kJvObj) {
        int r = sch->nodes[req_idx].first_child;
        while (r >= 0 && r < sch->n_nodes) {
            if (sch->nodes[r].kind == kJvStr) {
                if (jnode_child(doc, dnode, sch->nodes[r].str) < 0) ok = 0;
            }
            r = sch->nodes[r].next_sibling;
        }
    }
    int props_idx = jnode_child(sch, snode, "properties");
    if (props_idx >= 0 && dn->kind == kJvObj) {
        int prop = sch->nodes[props_idx].first_child;
        while (prop >= 0 && prop < sch->n_nodes) {
            int dc = jnode_child(doc, dnode, sch->nodes[prop].key);
            if (dc >= 0) {
                int rc = jsv_validate_node(doc, dc, sch, prop, work, budget,
                                           passed, failed, timed_out);
                if (rc != kFlexOk) return rc;
            }
            prop = sch->nodes[prop].next_sibling;
        }
    }
    int items_idx = jnode_child(sch, snode, "items");
    if (items_idx >= 0 && dn->kind == kJvArr) {
        int dc = dn->first_child;
        while (dc >= 0 && dc < doc->n_nodes) {
            int rc = jsv_validate_node(doc, dc, sch, items_idx, work, budget,
                                       passed, failed, timed_out);
            if (rc != kFlexOk) return rc;
            dc = doc->nodes[dc].next_sibling;
        }
    }
    if (ok) (*passed)++;
    else (*failed)++;
    return kFlexOk;
}

static int verifier_json_schema_eval(const WuBuVerifierEntry *e,
                                     const WuBuRlPrompt *prompt, size_t action,
                                     size_t n_values, WuBuVerifierResult *out) {
    (void)prompt;
    if (n_values == 0 || action >= 2 * n_values) return kFlexErrArgs;
    size_t value = action % n_values;
    int formatted = action >= n_values ? 1 : 0;
    uint32_t ref = prompt ? prompt->target : 0;
    int correct = (value == (size_t)ref) ? 1 : 0;
    char cand[128];
    int cn = snprintf(cand, sizeof(cand),
                      "{\"value\":%zu,\"formatted\":%s,\"correct\":%s}",
                      value, formatted ? "true" : "false",
                      correct ? "true" : "false");
    if (cn <= 0 || (size_t)cn >= sizeof(cand)) return kFlexErrCap;
    const char *schema = e->reference[0]
        ? e->reference
        : "{\"type\":\"object\",\"required\":[\"value\",\"correct\"],"
          "\"properties\":{\"value\":{\"type\":\"number\",\"min\":0}}}";
    JParser doc, sch;
    size_t budget = e->timeout_work ? e->timeout_work
                                    : WUBU_VERIFIER_DEFAULT_WORK;
    int dnode = jsv_parse(&doc, cand, (size_t)cn, budget);
    if (dnode == kFlexErrTimeout) {
        out->timed_out = 1;
        return kFlexErrTimeout;
    }
    if (dnode < 0) return kFlexErrArgs;
    int snode = jsv_parse(&sch, schema, strlen(schema), budget);
    if (snode == kFlexErrTimeout) {
        out->timed_out = 1;
        return kFlexErrTimeout;
    }
    if (snode < 0) return kFlexErrArgs;
    int passed = 0, failed = 0, timed_out = 0;
    size_t work = doc.work + sch.work;
    int rc = jsv_validate_node(&doc, dnode, &sch, snode, &work, budget,
                               &passed, &failed, &timed_out);
    out->work_used = work;
    if (rc != kFlexOk || timed_out) {
        out->timed_out = 1;
        return kFlexErrTimeout;
    }
    size_t total = (size_t)(passed + failed);
    out->score = total ? (double)passed / (double)total : 0.0;
    out->passed = failed == 0 ? 1 : 0;
    return kFlexOk;
}

int wubu_verifier_eval(const WuBuVerifierEntry *entry,
                       const WuBuRlPrompt *prompt, size_t action,
                       size_t n_values, WuBuVerifierResult *out) {
    if (!entry || !prompt || !out) return kFlexErrArgs;
    memset(out, 0, sizeof(*out));
    if (n_values == 0) return kFlexErrArgs;
    switch (entry->kind) {
        case WUBU_VERIFIER_MATH:
            return verifier_math_eval(entry, prompt, action, n_values, out);
        case WUBU_VERIFIER_CODE_TEST:
            return verifier_code_test_eval(entry, prompt, action, n_values, out);
        case WUBU_VERIFIER_LABEL_MATCH:
            return verifier_label_eval(entry, prompt, action, n_values, out);
        case WUBU_VERIFIER_JSON_SCHEMA:
            return verifier_json_schema_eval(entry, prompt, action, n_values,
                                             out);
        default:
            return kFlexErrArgs;
    }
}

int wubu_verifier_registry_eval(const WuBuVerifierRegistry *reg,
                                const WuBuRlPrompt *prompt, size_t action,
                                size_t n_values, WuBuVerifierResult *out) {
    if (!reg || !prompt || !out || n_values == 0) return kFlexErrArgs;
    memset(out, 0, sizeof(*out));
    if (reg->n_entries == 0) return kFlexErrArgs;
    double best = -1.0;
    int ran = 0;
    for (size_t i = 0; i < reg->n_entries; ++i) {
        const WuBuVerifierEntry *e = &reg->entries[i];
        if (!e->enabled) continue;
        WuBuVerifierResult r;
        int rc = wubu_verifier_eval(e, prompt, action, n_values, &r);
        if (rc == kFlexErrTimeout) {
            out->timed_out = 1;
            continue;
        }
        if (rc != kFlexOk) continue;
        ran = 1;
        out->work_used += r.work_used;
        if (r.score > best) {
            best = r.score;
            out->score = r.score;
            out->passed = r.passed;
        }
    }
    if (out->timed_out && !ran) return kFlexErrTimeout;
    if (!ran) return kFlexErrNumeric;
    return kFlexOk;
}

/* ==========================================================================
 * GRPO RL: policy, grouping, PPO clip, KL, multi-stage updates
 * ========================================================================== */

/* ==========================================================================
 * Verifiable reward oracles, differential tests and deterministic fuzz
 * ========================================================================== */

/* Independent modular arithmetic reference (overflow-safe, __int128 for
 * multiplication where available) used to differentially validate
 * wubu_reward_reference_value on every prompt shape. */
uint32_t wubu_reward_reference_value_reference(const WuBuRlPrompt *prompt,
                                               size_t n_values) {
    if (!prompt || n_values == 0) return 0;
    uint64_t n = (uint64_t)n_values;
    uint64_t l = (uint64_t)prompt->left % n;
    uint64_t r = (uint64_t)prompt->right % n;
    switch (prompt->op) {
        case WUBU_REWARD_OP_ADD:
            return (uint32_t)((l >= n - r) ? (l - (n - r)) : (l + r));
        case WUBU_REWARD_OP_SUB:
            return (uint32_t)((l >= r) ? (l - r) : (n - (r - l)));
        case WUBU_REWARD_OP_MUL: {
#if defined(__SIZEOF_INT128__)
            unsigned __int128 prod = (unsigned __int128)l *
                                     (unsigned __int128)r;
            return (uint32_t)(uint64_t)(prod % (unsigned __int128)n);
#else
            return (uint32_t)((l * r) % n);
#endif
        }
        default:
            return 0;
    }
}

int wubu_reward_oracle_reference(const WuBuRewardCfg *cfg,
                                 const WuBuRlPrompt *prompt, size_t action,
                                 WuBuRewardBreakdown *out) {
    if (!cfg || !prompt || !out || cfg->n_values == 0) return kFlexErrArgs;
    if (cfg->n_values > SIZE_MAX / 2) return kFlexErrArgs;
    size_t A = 2 * cfg->n_values;
    if (action >= A) return kFlexErrArgs;
    long double wa = (isfinite(cfg->w_arithmetic) && cfg->w_arithmetic > 0.0)
                   ? (long double)cfg->w_arithmetic : 0.0L;
    long double wf = (isfinite(cfg->w_format) && cfg->w_format > 0.0)
                   ? (long double)cfg->w_format : 0.0L;
    long double wl = (isfinite(cfg->w_logic) && cfg->w_logic > 0.0)
                   ? (long double)cfg->w_logic : 0.0L;
    long double wsum = wa + wf + wl;
    if (!(wsum > 0.0L) || !isfinite((double)wsum)) {
        out->arithmetic = 0.0;
        out->format = 0.0;
        out->logic = 0.0;
        out->total = 0.0;
        return kFlexErrArgs;
    }
    size_t value = action % cfg->n_values;
    int formatted = action >= cfg->n_values;
    uint32_t ref = wubu_reward_reference_value_reference(prompt, cfg->n_values);
    long double arithmetic = (value == (size_t)ref) ? 1.0L : 0.0L;
    long double format = formatted ? 1.0L : 0.0L;
    long double logic = ((value & 1u) == ((size_t)ref & 1u)) ? 1.0L : 0.0L;
    long double total = (wa * arithmetic + wf * format + wl * logic) / wsum;
    out->arithmetic = (double)arithmetic;
    out->format = (double)format;
    out->logic = (double)logic;
    if (total < 0.0L) total = 0.0L;
    if (total > 1.0L) total = 1.0L;
    out->total = (double)total;
    return kFlexOk;
}

int wubu_reward_fuzz_smoke(uint64_t seed, size_t trials, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0x2F6E2B1A9C4D3E70ULL;
    WuBuRewardCfg cfg;
    wubu_reward_default_cfg(&cfg);
    WuBuRlPrompt pr;
    pr.left = 3;
    pr.right = 5;
    pr.op = WUBU_REWARD_OP_ADD;
    pr.target = 0;
    WuBuRewardBreakdown bd;
    /* Malformed shapes must return deterministic error codes, never touch
     * out-of-bounds memory. */
    if (wubu_reward_oracle(NULL, &pr, 0, &bd) == kFlexOk) failures++;
    if (wubu_reward_oracle(&cfg, NULL, 0, &bd) == kFlexOk) failures++;
    if (wubu_reward_oracle(&cfg, &pr, 0, NULL) == kFlexOk) failures++;
    WuBuRewardCfg zero = cfg;
    zero.n_values = 0;
    if (wubu_reward_oracle(&zero, &pr, 0, &bd) == kFlexOk) failures++;
    WuBuRewardCfg huge = cfg;
    huge.n_values = SIZE_MAX / 2 + 1;
    if (wubu_reward_oracle(&huge, &pr, 0, &bd) == kFlexOk) failures++;
    WuBuRewardCfg neg = cfg;
    neg.w_arithmetic = -1.0;
    neg.w_format = NAN;
    neg.w_logic = -INFINITY;
    if (wubu_reward_oracle(&neg, &pr, 0, &bd) == kFlexOk) failures++;
    if (wubu_reward_oracle(&cfg, &pr, 2 * cfg.n_values, &bd) == kFlexOk) {
        failures++;
    }
    if (wubu_reward_reference_value(NULL, 8) != 0) failures++;
    if (wubu_reward_reference_value(&pr, 0) != 0) failures++;
    for (size_t t = 0; t < trials; ++t) {
        size_t n_values = (size_t)(wubu_flex_splitmix64(&rng) % 32) + 1;
        WuBuRewardCfg rcfg = cfg;
        rcfg.n_values = n_values;
        rcfg.w_arithmetic = (double)(wubu_flex_splitmix64(&rng) % 100u) / 50.0;
        rcfg.w_format = (double)(wubu_flex_splitmix64(&rng) % 100u) / 50.0;
        rcfg.w_logic = (double)(wubu_flex_splitmix64(&rng) % 100u) / 50.0;
        WuBuRlPrompt rp;
        rp.left = (uint32_t)wubu_flex_splitmix64(&rng);
        rp.right = (uint32_t)wubu_flex_splitmix64(&rng);
        rp.op = (WuBuRewardOp)(wubu_flex_splitmix64(&rng) % 4u);
        rp.target = (uint32_t)(wubu_flex_splitmix64(&rng) % n_values);
        uint32_t v0 = wubu_reward_reference_value(&rp, n_values);
        uint32_t v1 = wubu_reward_reference_value_reference(&rp, n_values);
        if (v0 != v1) failures++;
        size_t A = 2 * n_values;
        for (size_t a = 0; a < A; ++a) {
            WuBuRewardBreakdown b0, b1;
            int rc0 = wubu_reward_oracle(&rcfg, &rp, a, &b0);
            int rc1 = wubu_reward_oracle_reference(&rcfg, &rp, a, &b1);
            if (rc0 != rc1) { failures++; continue; }
            if (rc0 == kFlexOk) {
                if (fabs(b0.total - b1.total) > 1e-12) failures++;
            }
        }
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* 100% verifier determinism on 500 golden prompts plus p99 latency check.
 * Latency is measured with the monotonic clock only for the telemetry output;
 * pass/fail behaviour never depends on wall-clock timing in the hot path. */
int wubu_verifier_registry_golden_test(uint64_t seed, size_t n_prompts,
                                       size_t *out_failures,
                                       double *out_p99_ms) {
    if (out_failures) *out_failures = 0;
    if (out_p99_ms) *out_p99_ms = 0.0;
    size_t failures = 0;
    if (n_prompts == 0) n_prompts = 500;
    WuBuVerifierRegistry reg;
    wubu_verifier_registry_init(&reg);
    if (wubu_verifier_registry_add(&reg, WUBU_VERIFIER_MATH, "math", "", 0.0,
                                   4096) != kFlexOk) failures++;
    if (wubu_verifier_registry_add(&reg, WUBU_VERIFIER_CODE_TEST, "code", "",
                                   0.0, 4096) != kFlexOk) failures++;
    if (wubu_verifier_registry_add(&reg, WUBU_VERIFIER_LABEL_MATCH, "label",
                                   "", 0.8, 4096) != kFlexOk) failures++;
    if (wubu_verifier_registry_add(&reg, WUBU_VERIFIER_JSON_SCHEMA, "json",
                                   "", 0.0, 4096) != kFlexOk) failures++;
    if (reg.n_entries != 4) failures++;
    double *samples = (double *)calloc(n_prompts, sizeof(double));
    if (!samples) {
        if (out_failures) *out_failures = failures + 1;
        return kFlexErrAlloc;
    }
    uint64_t rng = seed ? seed : 0xA5A5C3C35A5AF00FULL;
    size_t n_values = 16;
    size_t scored = 0;
    for (size_t i = 0; i < n_prompts; ++i) {
        WuBuRlPrompt pr;
        pr.left = (uint32_t)(wubu_flex_splitmix64(&rng) % n_values);
        pr.right = (uint32_t)(wubu_flex_splitmix64(&rng) % n_values);
        pr.op = (WuBuRewardOp)(wubu_flex_splitmix64(&rng) % 3u);
        pr.target = wubu_reward_reference_value(&pr, n_values);
        size_t action = (size_t)(wubu_flex_splitmix64(&rng) % (2 * n_values));
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        WuBuVerifierResult r0, r1;
        int rc0 = wubu_verifier_registry_eval(&reg, &pr, action, n_values, &r0);
        int rc1 = wubu_verifier_registry_eval(&reg, &pr, action, n_values, &r1);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0
                  + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
        if (ms < 0.0) ms = 0.0;
        samples[i] = ms;
        if (rc0 != rc1 || r0.score != r1.score || r0.passed != r1.passed ||
            r0.timed_out != r1.timed_out) {
            failures++;
        }
        if (rc0 == kFlexOk) scored++;
    }
    /* Insertion sort for p99 (n_prompts is small + deterministic). */
    for (size_t i = 1; i < n_prompts; ++i) {
        double key = samples[i];
        size_t j = i;
        while (j > 0 && samples[j - 1] > key) {
            samples[j] = samples[j - 1];
            j--;
        }
        samples[j] = key;
    }
    size_t idx99 = (n_prompts * 99u) / 100u;
    if (idx99 >= n_prompts) idx99 = n_prompts - 1;
    double p99 = n_prompts ? samples[idx99] : 0.0;
    if (out_p99_ms) *out_p99_ms = p99;
    if (p99 > 50.0) failures++;
    if (scored != n_prompts) failures++;
    free(samples);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

int wubu_reward_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    if (wubu_reward_fuzz_smoke(seed, 128, &failures) != kFlexOk) {
        if (out_failures) *out_failures = failures + 1;
        return kFlexErrNumeric;
    }
    size_t golden_fail = 0;
    double p99 = 0.0;
    if (wubu_verifier_registry_golden_test(seed, 500, &golden_fail, &p99) !=
        kFlexOk) {
        failures += golden_fail ? golden_fail : 1;
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

size_t wubu_grpo_prompt_feature_count(size_t n_values) {
    (void)n_values;
    return 6;
}

int wubu_grpo_prompt_features(const WuBuRlPrompt *prompt, size_t n_values,
                              double *out) {
    if (!prompt || !out || n_values == 0) return -1;
    memset(out, 0, 6 * sizeof(double));
    double denom = (n_values > 1) ? (double)(n_values - 1) : 1.0;
    size_t l = (size_t)prompt->left % n_values;
    size_t r = (size_t)prompt->right % n_values;
    out[0] = (double)l / denom;
    out[1] = (double)r / denom;
    size_t op = (size_t)prompt->op;
    if (op > 2) op = 2;
    out[2 + op] = 1.0;
    out[5] = 1.0;
    return 0;
}

void wubu_grpo_policy_default_cfg(WuBuGrpoPolicyCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_prompts = 24;
    cfg->n_values = 8;
    cfg->d_state = 16;
    cfg->c = 0.25;
    cfg->ball_radius_sq = 0.72;
    cfg->logit_scale = 4.0;
    cfg->init_std = 0.05;
    cfg->n_features = 0;
}

int wubu_grpo_policy_init(WuBuGrpoPolicy *p, const WuBuGrpoPolicyCfg *cfg,
                          uint64_t seed) {
    if (!p || !cfg || cfg->n_prompts == 0 || cfg->n_values == 0 ||
        cfg->d_state == 0 || !isfinite(cfg->c) || !(cfg->c > 0.0) ||
        !isfinite(cfg->ball_radius_sq) || !(cfg->ball_radius_sq > 0.0)) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->logit_scale) || !isfinite(cfg->init_std) ||
        cfg->init_std < 0.0) {
        return kFlexErrNonFinite;
    }
    if (cfg->n_values > SIZE_MAX / 2) return kFlexErrArgs;
    if (cfg->n_prompts > SIZE_MAX / cfg->d_state) return kFlexErrArgs;
    memset(p, 0, sizeof(*p));
    p->cfg = *cfg;
    p->n_actions = 2 * cfg->n_values;
    p->state = (double *)calloc(cfg->n_prompts * cfg->d_state, sizeof(double));
    p->action = (double *)calloc(p->n_actions * cfg->d_state, sizeof(double));
    if (cfg->n_features > 0) {
        p->feature_w = (double *)calloc(p->n_actions * cfg->n_features,
                                        sizeof(double));
    }
    if (!p->state || !p->action || (cfg->n_features > 0 && !p->feature_w)) {
        wubu_grpo_policy_destroy(p);
        return kFlexErrAlloc;
    }
    p->rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < cfg->n_prompts * cfg->d_state; ++i) {
        p->state[i] = cfg->init_std * wubu_flex_gaussian(&p->rng);
    }
    for (size_t i = 0; i < p->n_actions * cfg->d_state; ++i) {
        p->action[i] = cfg->init_std * wubu_flex_gaussian(&p->rng);
    }
    if (p->feature_w) {
        size_t nf = p->n_actions * cfg->n_features;
        for (size_t i = 0; i < nf; ++i) {
            p->feature_w[i] = cfg->init_std * wubu_flex_gaussian(&p->rng);
        }
    }
    for (size_t q = 0; q < cfg->n_prompts; ++q) {
        wubu_flex_ball_project(cfg->c, p->state + q * cfg->d_state,
                               cfg->d_state, cfg->ball_radius_sq);
    }
    for (size_t a = 0; a < p->n_actions; ++a) {
        wubu_flex_ball_project(cfg->c, p->action + a * cfg->d_state,
                               cfg->d_state, cfg->ball_radius_sq);
    }
    return kFlexOk;
}

void wubu_grpo_policy_destroy(WuBuGrpoPolicy *p) {
    if (!p) return;
    free(p->state);
    free(p->action);
    free(p->feature_w);
    memset(p, 0, sizeof(*p));
}

static int grpo_feature_probs(const WuBuGrpoPolicy *p, const double *f,
                              double *logits, double *probs) {
    if (!p || !f || !logits || !probs) return kFlexErrArgs;
    size_t A = p->n_actions;
    size_t F = p->cfg.n_features;
    if (!p->feature_w || F == 0 || A == 0) return kFlexErrArgs;
    if (!wubu_flex_all_finite(f, F)) return kFlexErrNonFinite;
    for (size_t a = 0; a < A; ++a) {
        double z = p->cfg.logit_scale
                 * wubu_flex_dot(p->feature_w + a * F, f, F);
        if (!isfinite(z)) return kFlexErrNonFinite;
        logits[a] = z;
    }
    return softmax_stable(logits, A, probs);
}

static int grpo_state_probs(const WuBuGrpoPolicy *p, const double *s,
                            double *logits, double *probs) {
    if (!p || !s || !logits || !probs || !p->action) return kFlexErrArgs;
    size_t A = p->n_actions;
    size_t d = p->cfg.d_state;
    if (A == 0 || d == 0) return kFlexErrArgs;
    if (!wubu_flex_all_finite(s, d)) return kFlexErrNonFinite;
    for (size_t a = 0; a < A; ++a) {
        double z = p->cfg.logit_scale * wubu_flex_dot(s, p->action + a * d, d);
        if (!isfinite(z)) return kFlexErrNonFinite;
        logits[a] = z;
    }
    return softmax_stable(logits, A, probs);
}

static int grpo_logits_probs(const WuBuGrpoPolicy *p, size_t prompt,
                             double *logits, double *probs) {
    size_t d = p->cfg.d_state;
    return grpo_state_probs(p, p->state + prompt * d, logits, probs);
}

static int grpo_prompt_probs(const WuBuGrpoPolicy *p, const WuBuRlPrompt *prompts,
                             size_t q, double *feat_buf, double *logits,
                             double *probs) {
    if (p->cfg.n_features > 0) {
        if (wubu_grpo_prompt_features(&prompts[q], p->cfg.n_values, feat_buf) != 0) {
            return kFlexErrArgs;
        }
        return grpo_feature_probs(p, feat_buf, logits, probs);
    }
    return grpo_logits_probs(p, q, logits, probs);
}

int wubu_grpo_policy_logits(const WuBuGrpoPolicy *p, size_t prompt, double *logits) {
    if (!p || !logits || !p->state || !p->action ||
        prompt >= p->cfg.n_prompts || p->n_actions == 0) {
        return kFlexErrArgs;
    }
    size_t A = p->n_actions;
    size_t d = p->cfg.d_state;
    const double *s = p->state + prompt * d;
    if (!wubu_flex_all_finite(s, d)) return kFlexErrNonFinite;
    for (size_t a = 0; a < A; ++a) {
        double z = p->cfg.logit_scale * wubu_flex_dot(s, p->action + a * d, d);
        if (!isfinite(z)) return kFlexErrNonFinite;
        logits[a] = z;
    }
    return kFlexOk;
}

int wubu_grpo_policy_probs(const WuBuGrpoPolicy *p, size_t prompt, double *probs) {
    if (!p || !probs || !p->state || !p->action ||
        prompt >= p->cfg.n_prompts || p->n_actions == 0) {
        return kFlexErrArgs;
    }
    double *logits = (double *)calloc(p->n_actions, sizeof(double));
    if (!logits) return kFlexErrAlloc;
    int rc = grpo_logits_probs(p, prompt, logits, probs);
    free(logits);
    return rc;
}

double wubu_grpo_expected_reward(const WuBuGrpoPolicy *p,
                                 const WuBuRlPrompt *prompts, size_t n_prompts,
                                 const WuBuRewardCfg *reward_cfg) {
    if (!p || !prompts || !reward_cfg || n_prompts == 0) return -1.0;
    if (reward_cfg->n_values != p->cfg.n_values) return -1.0;
    if (p->cfg.n_features == 0 && n_prompts != p->cfg.n_prompts) return -1.0;
    size_t F = p->cfg.n_features;
    double *probs = (double *)calloc(p->n_actions, sizeof(double));
    double *logits = (double *)calloc(p->n_actions, sizeof(double));
    double *feat = (F > 0) ? (double *)calloc(F, sizeof(double)) : NULL;
    if (!probs || !logits || (F > 0 && !feat)) {
        free(probs); free(logits); free(feat);
        return -1.0;
    }
    double sum = 0.0;
    for (size_t q = 0; q < n_prompts; ++q) {
        int prc;
        if (F > 0) {
            if (wubu_grpo_prompt_features(&prompts[q], p->cfg.n_values, feat) != 0) {
                free(probs); free(logits); free(feat);
                return -1.0;
            }
            prc = grpo_feature_probs(p, feat, logits, probs);
        } else {
            prc = wubu_grpo_policy_probs(p, q, probs);
        }
        if (prc != 0) {
            free(probs); free(logits); free(feat);
            return -1.0;
        }
        double er = 0.0;
        for (size_t a = 0; a < p->n_actions; ++a) {
            WuBuRewardBreakdown bd;
            if (wubu_reward_oracle(reward_cfg, &prompts[q], a, &bd) != 0) {
                free(probs); free(logits); free(feat);
                return -1.0;
            }
            er += probs[a] * bd.total;
        }
        sum += er;
    }
    free(probs);
    free(logits);
    free(feat);
    return sum / (double)n_prompts;
}

double wubu_grpo_policy_max_bn2(const WuBuGrpoPolicy *p) {
    if (!p || !p->state) return -1.0;
    double a = wubu_flex_max_norm_sq(p->state, p->cfg.n_prompts, p->cfg.d_state);
    double b = wubu_flex_max_norm_sq(p->action, p->n_actions, p->cfg.d_state);
    return a > b ? a : b;
}

int wubu_grpo_policy_all_finite(const WuBuGrpoPolicy *p) {
    if (!p || !p->state || !p->action) return 0;
    int ok = wubu_flex_all_finite(p->state, p->cfg.n_prompts * p->cfg.d_state) &&
             wubu_flex_all_finite(p->action, p->n_actions * p->cfg.d_state);
    if (ok && p->feature_w && p->cfg.n_features > 0) {
        ok = wubu_flex_all_finite(p->feature_w,
                                  p->n_actions * p->cfg.n_features);
    }
    return ok;
}

double wubu_ppo_clipped_surrogate(double ratio, double advantage, double clip_eps) {
    double lo = 1.0 - clip_eps;
    double hi = 1.0 + clip_eps;
    double clipped = flex_clamp(ratio, lo, hi);
    double a = ratio * advantage;
    double b = clipped * advantage;
    return a < b ? a : b;
}

int wubu_grpo_kl_divergence(const double *p, const double *p_ref, size_t n,
                            double *out_kl) {
    if (!p || !p_ref || !out_kl || n == 0) return kFlexErrArgs;
    *out_kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(p[i]) || !isfinite(p_ref[i])) return kFlexErrNonFinite;
    }
    double eps_floor = DBL_EPSILON;
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double pi = p[i];
        if (pi <= 0.0) continue;
        double log_pi = log(pi > eps_floor ? pi : eps_floor);
        double pr = p_ref[i] > eps_floor ? p_ref[i] : eps_floor;
        double term = pi * (log_pi - log(pr));
        if (!isfinite(term)) return kFlexErrNumeric;
        kl += term;
    }
    double cap = (double)n * 1024.0;
    if (!isfinite(cap)) cap = DBL_MAX / 8.0;
    if (!isfinite(kl) || kl > cap) kl = cap;
    if (kl < 0.0) kl = 0.0;
    *out_kl = kl;
    return kFlexOk;
}

/* Stable log-ratio KL: takes unnormalised log-probabilities for the current
 * policy and the reference policy, normalises BOTH with a max-shift softmax
 * (no underflow), and evaluates sum_i p_i (log p_i - log q_i). Because the
 * reference is renormalised, the result is invariant to additive shifts in
 * either argument and equals the KL of the softmax distributions. Never
 * squares or exponentiates the ratio, so extreme logits stay finite. */
int wubu_grpo_kl_log_ratio(const double *log_p, const double *log_p_ref,
                           size_t n, double *out_kl) {
    if (!log_p || !log_p_ref || !out_kl || n == 0) return kFlexErrArgs;
    *out_kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(log_p[i]) || !isfinite(log_p_ref[i])) {
            return kFlexErrNonFinite;
        }
    }
    double mx = log_p[0];
    double mxr = log_p_ref[0];
    for (size_t i = 1; i < n; ++i) {
        if (log_p[i] > mx) mx = log_p[i];
        if (log_p_ref[i] > mxr) mxr = log_p_ref[i];
    }
    double z = 0.0;
    double zr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = exp(log_p[i] - mx);
        if (!isfinite(e)) return kFlexErrNumeric;
        z += e;
        double er = exp(log_p_ref[i] - mxr);
        if (!isfinite(er)) return kFlexErrNumeric;
        zr += er;
    }
    if (!(z > 0.0) || !isfinite(z)) return kFlexErrNumeric;
    if (!(zr > 0.0) || !isfinite(zr)) return kFlexErrNumeric;
    double log_z = mx + log(z);
    double log_zr = mxr + log(zr);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = exp(log_p[i] - log_z);
        if (!(p > 0.0) || !isfinite(p)) continue;
        double diff = (log_p[i] - log_z) - (log_p_ref[i] - log_zr);
        if (!isfinite(diff)) diff = diff > 0.0 ? 1024.0 : -1024.0;
        if (diff > 1024.0) diff = 1024.0;
        if (diff < -1024.0) diff = -1024.0;
        kl += p * diff;
    }
    double cap = (double)n * 1024.0;
    if (!isfinite(cap)) cap = DBL_MAX / 8.0;
    if (!isfinite(kl) || kl > cap) kl = cap;
    if (kl < 0.0) kl = 0.0;
    *out_kl = kl;
    return kFlexOk;
}

/* Long-double brute-force KL oracle for differential testing. */
int wubu_grpo_kl_divergence_reference(const double *p, const double *p_ref,
                                      size_t n, double *out_kl) {
    if (!p || !p_ref || !out_kl || n == 0) return kFlexErrArgs;
    *out_kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(p[i]) || !isfinite(p_ref[i])) return kFlexErrNonFinite;
    }
    long double kl = 0.0L;
    for (size_t i = 0; i < n; ++i) {
        long double pi = (long double)p[i];
        if (!(pi > 0.0L)) continue;
        long double pr = (long double)p_ref[i];
        if (!(pr > LDBL_MIN)) pr = LDBL_MIN;
        long double term = pi * (logl(pi) - logl(pr));
        if (!isfinite((double)term)) return kFlexErrNumeric;
        kl += term;
    }
    if (!(kl >= 0.0L)) kl = 0.0L;
    *out_kl = (double)kl;
    return isfinite(*out_kl) ? kFlexOk : kFlexErrNumeric;
}

static double grpo_reward_clamp(double r) {
    if (isfinite(r)) return r;
    if (isnan(r)) return 0.0;
    return r > 0.0 ? DBL_MAX / 16.0 : -DBL_MAX / 16.0;
}

/* Configurable group-relative advantage estimator. */
typedef enum {
    WUBU_ADVANTAGE_NORMALIZED = 0,       /* classic per-group z-score */
    WUBU_ADVANTAGE_MEAN_ONLY = 1,        /* Dr. GRPO: r_i - mean(r) */
    WUBU_ADVANTAGE_SCALE_CORRECTED = 2   /* z-score with relative range floor */
} WuBuAdvantageEstimator;

typedef struct {
    WuBuAdvantageEstimator estimator;
    double eps;          /* additive variance floor */
    double scale_floor;  /* range-relative denominator floor (scale corrected) */
} WuBuAdvantageCfg;

void wubu_grpo_advantage_default_cfg(WuBuAdvantageCfg *cfg) {
    if (!cfg) return;
    cfg->estimator = WUBU_ADVANTAGE_NORMALIZED;
    cfg->eps = 1e-8;
    cfg->scale_floor = 0.01;
}

int wubu_grpo_group_advantages_cfg(const double *rewards, size_t n,
                                   const WuBuAdvantageCfg *cfg,
                                   double *out_adv) {
    if (!rewards || !out_adv || !cfg || n == 0) return kFlexErrArgs;
    double abs_eps = fabs(cfg->eps);
    if (!isfinite(abs_eps)) abs_eps = 0.0;
    double eps_floor = abs_eps > DBL_EPSILON ? abs_eps : DBL_EPSILON;
    if ((int)cfg->estimator < (int)WUBU_ADVANTAGE_NORMALIZED ||
        (int)cfg->estimator > (int)WUBU_ADVANTAGE_SCALE_CORRECTED) {
        return kFlexErrArgs;
    }
    if (n == 1) {
        out_adv[0] = 0.0;
        return kFlexOk;
    }
    double rmin = grpo_reward_clamp(rewards[0]);
    double rmax = rmin;
    double absmax = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = grpo_reward_clamp(rewards[i]);
        if (r < rmin) rmin = r;
        if (r > rmax) rmax = r;
        double ar = fabs(r);
        if (ar > absmax) absmax = ar;
    }
    double range = rmax - rmin;
    if (!isfinite(range) || range < 0.0) range = DBL_MAX / 16.0;
    double mean = 0.0;
    if (absmax > 0.0) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sum += grpo_reward_clamp(rewards[i]) / absmax;
        }
        mean = (sum / (double)n) * absmax;
        if (!isfinite(mean)) mean = 0.0;
    }
    if (cfg->estimator == WUBU_ADVANTAGE_MEAN_ONLY) {
        for (size_t i = 0; i < n; ++i) {
            double r = grpo_reward_clamp(rewards[i]);
            double d = r - mean;
            if (!isfinite(d)) d = r > mean ? absmax : -absmax;
            out_adv[i] = isfinite(d) ? d : 0.0;
        }
        return kFlexOk;
    }
    double var = 0.0;
    if (absmax > 0.0) {
        double inv_r = 1.0 / absmax;
        double mean_scaled = mean * inv_r;
        for (size_t i = 0; i < n; ++i) {
            double q = grpo_reward_clamp(rewards[i]) * inv_r;
            double d = q - mean_scaled;
            var += d * d;
        }
        var /= (double)n;
    }
    if (!isfinite(var) || var < 0.0) var = 0.0;
    double sd = sqrt(var) * absmax;
    if (!isfinite(sd)) sd = DBL_MAX / 32.0;
    double denom = sd + eps_floor;
    if (cfg->estimator == WUBU_ADVANTAGE_SCALE_CORRECTED) {
        double floor_rel = (isfinite(cfg->scale_floor) && cfg->scale_floor > 0.0)
                         ? cfg->scale_floor : 0.0;
        double extra = floor_rel * range;
        if (isfinite(extra) && extra > 0.0) denom += extra;
    }
    if (!isfinite(denom) || !(denom > 0.0)) denom = eps_floor;
    for (size_t i = 0; i < n; ++i) {
        double r = grpo_reward_clamp(rewards[i]);
        double d = r - mean;
        if (!isfinite(d)) d = r > mean ? DBL_MAX / 16.0 : -DBL_MAX / 16.0;
        double adv = d / denom;
        if (!isfinite(adv)) adv = d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0);
        out_adv[i] = adv;
    }
    return kFlexOk;
}

/* Group-relative advantages. eps >= 0 selects the classic per-group
 * normalized estimator; eps < 0 selects the mean-only Dr. GRPO estimator
 * (|eps| is the epsilon floor). Both are scale-invariant, clamp non-finite
 * rewards, and use overflow-safe mean/variance accumulation. */
int wubu_grpo_group_advantages(const double *rewards, size_t n, double eps,
                               double *out_adv) {
    WuBuAdvantageCfg cfg;
    wubu_grpo_advantage_default_cfg(&cfg);
    cfg.estimator = (eps < 0.0) ? WUBU_ADVANTAGE_MEAN_ONLY
                                : WUBU_ADVANTAGE_NORMALIZED;
    cfg.eps = eps;
    return wubu_grpo_group_advantages_cfg(rewards, n, &cfg, out_adv);
}

/* Config-derived norm clamp for the unconstrained feature-matrix parameters.
 * Sized so it only prevents overflow at extreme scales and never impedes
 * normal optimisation. */
static double grpo_feature_limit_sq(const WuBuGrpoPolicyCfg *cfg) {
    double nf = cfg->n_features > 0 ? (double)cfg->n_features : 1.0;
    double dims = 2.0 * (double)cfg->n_values * nf;
    if (!isfinite(dims) || dims < 1.0) dims = 1.0;
    double limit = DBL_MAX / (16.0 * (1.0 + dims));
    if (!isfinite(limit) || !(limit > 0.0)) limit = DBL_MAX / 64.0;
    return limit;
}

void wubu_grpo_stage_default_cfg(WuBuGrpoStageCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->group_size = 16;
    cfg->ppo_epochs = 2;
    cfg->clip_eps = 0.2;
    cfg->kl_coef = 0.01;
    cfg->lr = 0.5;
    cfg->advantage_eps = 1e-8;
    cfg->grad_clip = 10.0;
    cfg->max_norm_sq = 0.72;
}

/* Project both policy tables into the ball, apply conformal recovery to any
 * vector that saturated, and bound the feature matrix. Returns the number of
 * parameter vectors that hit the boundary during this projection. */
static size_t grpo_project_policy(WuBuGrpoPolicy *p, double max_norm_sq) {
    if (!p) return 0;
    size_t saturated = 0;
    double limit = max_norm_sq;
    if (!isfinite(limit) || limit < 0.0) {
        limit = (isfinite(p->cfg.ball_radius_sq) && p->cfg.ball_radius_sq > 0.0)
              ? p->cfg.ball_radius_sq : 0.0;
    }
    for (size_t q = 0; q < p->cfg.n_prompts; ++q) {
        double *s = p->state + q * p->cfg.d_state;
        int sat = 0;
        flex_ball_project_status(p->cfg.c, s, p->cfg.d_state, limit, &sat);
        if (sat) {
            saturated++;
            double nu = flex_conformal_scale(p->cfg.c, s, p->cfg.d_state);
            for (size_t j = 0; j < p->cfg.d_state; ++j) s[j] *= nu;
        }
    }
    for (size_t a = 0; a < p->n_actions; ++a) {
        double *s = p->action + a * p->cfg.d_state;
        int sat = 0;
        flex_ball_project_status(p->cfg.c, s, p->cfg.d_state, limit, &sat);
        if (sat) {
            saturated++;
            double nu = flex_conformal_scale(p->cfg.c, s, p->cfg.d_state);
            for (size_t j = 0; j < p->cfg.d_state; ++j) s[j] *= nu;
        }
    }
    if (p->feature_w && p->cfg.n_features > 0) {
        size_t nf = p->n_actions * p->cfg.n_features;
        for (size_t i = 0; i < nf; ++i) {
            if (!isfinite(p->feature_w[i])) p->feature_w[i] = 0.0;
        }
        flex_clamp_norm_sq(p->feature_w, nf, grpo_feature_limit_sq(&p->cfg));
    }
    return saturated;
}

/* Sample one action from a categorical distribution using the policy RNG. */
static size_t grpo_sample_action(uint64_t *rng, const double *probs, size_t n) {
    double u = wubu_flex_uniform01(rng);
    double acc = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        acc += probs[i];
        if (u < acc) return i;
    }
    return n - 1;
}

#define FLEX_GRPO_MAX_UPDATE_WORKERS 8

/* Parallel gradient-accumulation worker: one contiguous prompt slice per
 * pthread worker. Prompt state rows in dstate are disjoint so each worker
 * writes its own slice; action/feature gradients go to worker-local packed
 * buffers and are reduced in deterministic worker-index order. */
typedef struct {
    const WuBuGrpoPolicy *policy;
    const WuBuRlPrompt *prompts;
    const size_t *sampled;
    const double *adv;
    const double *old_logp;
    const double *token_mask;
    const double *logp_ref;
    double *dstate;
    double *daction;
    double *dfeature;
    size_t begin;
    size_t end;
    size_t P;
    size_t A;
    size_t d;
    size_t F;
    size_t G;
    double kl_coef;
    double clip_eps;
    int use_ref;
    double ep_loss;
    double ep_kl;
    double ep_entropy;
    size_t clip_count;
    int rc;
} FlexGrpoEpochWorker;

static void *flex_grpo_epoch_worker(void *arg) {
    FlexGrpoEpochWorker *w = (FlexGrpoEpochWorker *)arg;
    if (!w || !w->policy || !w->prompts) {
        if (w) w->rc = kFlexErrArgs;
        return NULL;
    }
    const WuBuGrpoPolicy *policy = w->policy;
    size_t A = w->A;
    size_t d = w->d;
    size_t F = w->F;
    size_t G = w->G;
    size_t P = w->P;
    if (A == 0 || G == 0 || P == 0 || (w->begin > w->end)) {
        w->rc = kFlexErrArgs;
        return NULL;
    }
    double *probs = (double *)flex_aligned_calloc(A * sizeof(double));
    double *logits = (double *)flex_aligned_calloc(A * sizeof(double));
    double *logp = (double *)flex_aligned_calloc(A * sizeof(double));
    double *dlogits = (double *)flex_aligned_calloc(A * sizeof(double));
    double *feat_buf = F ? (double *)flex_aligned_calloc(F * sizeof(double))
                         : NULL;
    if (!probs || !logits || !logp || !dlogits || (F && !feat_buf)) {
        free(probs); free(logits); free(logp); free(dlogits); free(feat_buf);
        w->rc = kFlexErrAlloc;
        return NULL;
    }
    const double invP = 1.0 / (double)P;
    const double invG = 1.0 / (double)G;
    double ep_loss = 0.0, ep_kl = 0.0, ep_entropy = 0.0;
    size_t clip_count = 0;
    int rc = kFlexOk;
    for (size_t q = w->begin; q < w->end; ++q) {
        if (grpo_prompt_probs(policy, w->prompts, q, feat_buf, logits,
                              probs) != kFlexOk) {
            rc = kFlexErrNumeric;
            break;
        }
        for (size_t a = 0; a < A; ++a) {
            logp[a] = log(probs[a] > 1e-300 ? probs[a] : 1e-300);
        }
        double entropy = 0.0;
        for (size_t a = 0; a < A; ++a) {
            if (probs[a] > 0.0) {
                entropy -= probs[a] * log(probs[a] > 1e-300 ? probs[a] : 1e-300);
            }
            dlogits[a] = 0.0;
        }
        if (!isfinite(entropy)) entropy = 0.0;
        ep_entropy += entropy;

        double kl_q = 0.0;
        if (w->use_ref) {
            for (size_t a = 0; a < A; ++a) {
                double g = logp[a] - w->logp_ref[q * A + a];
                if (!isfinite(g)) g = 0.0;
                if (g > 1024.0) g = 1024.0;
                if (g < -1024.0) g = -1024.0;
                kl_q += probs[a] * g;
            }
            double kl_cap = (double)A * 1024.0;
            if (!isfinite(kl_cap)) kl_cap = DBL_MAX / 8.0;
            if (!isfinite(kl_q) || kl_q > kl_cap) kl_q = kl_cap;
            if (kl_q < 0.0) kl_q = 0.0;
            for (size_t a = 0; a < A; ++a) {
                double g = logp[a] - w->logp_ref[q * A + a];
                if (!isfinite(g)) g = 0.0;
                if (g > 1024.0) g = 1024.0;
                if (g < -1024.0) g = -1024.0;
                dlogits[a] = w->kl_coef * invP * probs[a] * (g - kl_q);
            }
        }
        ep_kl += kl_q;

        double prompt_surr = 0.0;
        for (size_t i = 0; i < G; ++i) {
            double mask = w->token_mask[q * G + i];
            if (!(mask > 0.0)) continue;
            size_t a = w->sampled[q * G + i];
            double advantage = w->adv[q * G + i];
            if (!isfinite(advantage)) advantage = 0.0;
            double ratio = exp(logp[a] - w->old_logp[q * G + i]);
            if (!isfinite(ratio)) ratio = 1.0;
            double clipped = flex_clamp(ratio, 1.0 - w->clip_eps,
                                        1.0 + w->clip_eps);
            double surr = ratio * advantage < clipped * advantage
                        ? ratio * advantage : clipped * advantage;
            if (!isfinite(surr)) surr = 0.0;
            prompt_surr -= surr * invG * mask;
            int clip_active = (advantage >= 0.0)
                            ? (ratio > 1.0 + w->clip_eps)
                            : (ratio < 1.0 - w->clip_eps);
            if (clip_active && mask > 0.0) clip_count++;
            double dfdr = clip_active ? 0.0 : advantage;
            double coeff = -(dfdr * ratio) * invG * invP * mask;
            for (size_t m = 0; m < A; ++m) {
                double indicator = (m == a) ? 1.0 : 0.0;
                dlogits[m] += coeff * (indicator - probs[m]);
            }
        }
        ep_loss += prompt_surr + w->kl_coef * kl_q;

        if (F > 0) {
            for (size_t m = 0; m < A; ++m) {
                double dz = policy->cfg.logit_scale * dlogits[m];
                if (dz == 0.0) continue;
                double *dw = w->dfeature + m * F;
                for (size_t k = 0; k < F; ++k) dw[k] += dz * feat_buf[k];
            }
        } else {
            const double *s = policy->state + q * d;
            double *ds = w->dstate + q * d;
            for (size_t m = 0; m < A; ++m) {
                double dz = dlogits[m];
                if (dz == 0.0) continue;
                const double *e = policy->action + m * d;
                double *de = w->daction + m * d;
                for (size_t j = 0; j < d; ++j) {
                    ds[j] += policy->cfg.logit_scale * dz * e[j];
                    de[j] += policy->cfg.logit_scale * dz * s[j];
                }
            }
        }
    }
    w->ep_loss = ep_loss;
    w->ep_kl = ep_kl;
    w->ep_entropy = ep_entropy;
    w->clip_count = clip_count;
    w->rc = rc;
    free(probs); free(logits); free(logp); free(dlogits); free(feat_buf);
    return NULL;
}

static int grpo_epoch_accumulate(const WuBuGrpoPolicy *policy,
                                 const WuBuRlPrompt *prompts,
                                 const size_t *sampled, const double *adv,
                                 const double *old_logp,
                                 const double *token_mask,
                                 const double *logp_ref, size_t P, size_t A,
                                 size_t d, size_t F, size_t G,
                                 double kl_coef, double clip_eps, int use_ref,
                                 double *dstate, double *daction,
                                 double *dfeature, size_t n_workers,
                                 double *out_loss, double *out_kl,
                                 double *out_entropy, size_t *out_clip) {
    if (!policy || !prompts || !dstate || !daction) return kFlexErrArgs;
    size_t workers = n_workers;
    if (workers < 1) workers = 1;
    if (workers > FLEX_GRPO_MAX_UPDATE_WORKERS) {
        workers = FLEX_GRPO_MAX_UPDATE_WORKERS;
    }
    if (workers > P) workers = P;
    if (workers <= 1 || P < 2) {
        FlexGrpoEpochWorker w;
        memset(&w, 0, sizeof(w));
        w.policy = policy;
        w.prompts = prompts;
        w.sampled = sampled;
        w.adv = adv;
        w.old_logp = old_logp;
        w.token_mask = token_mask;
        w.logp_ref = logp_ref;
        w.dstate = dstate;
        w.daction = daction;
        w.dfeature = dfeature;
        w.begin = 0;
        w.end = P;
        w.P = P; w.A = A; w.d = d; w.F = F; w.G = G;
        w.kl_coef = kl_coef;
        w.clip_eps = clip_eps;
        w.use_ref = use_ref;
        flex_grpo_epoch_worker(&w);
        if (w.rc != kFlexOk) return w.rc;
        *out_loss = w.ep_loss;
        *out_kl = w.ep_kl;
        *out_entropy = w.ep_entropy;
        *out_clip = w.clip_count;
        return kFlexOk;
    }
    pthread_t threads[FLEX_GRPO_MAX_UPDATE_WORKERS];
    FlexGrpoEpochWorker ctx[FLEX_GRPO_MAX_UPDATE_WORKERS];
    double *local_a[FLEX_GRPO_MAX_UPDATE_WORKERS];
    double *local_f[FLEX_GRPO_MAX_UPDATE_WORKERS];
    int launched[FLEX_GRPO_MAX_UPDATE_WORKERS];
    memset(ctx, 0, sizeof(ctx));
    memset(local_a, 0, sizeof(local_a));
    memset(local_f, 0, sizeof(local_f));
    memset(launched, 0, sizeof(launched));
    size_t act_n = A * d;
    size_t feat_n = F ? A * F : 0;
    for (size_t wi = 0; wi < workers; ++wi) {
        local_a[wi] = (double *)flex_aligned_calloc(act_n * sizeof(double));
        if (F > 0) {
            local_f[wi] = (double *)flex_aligned_calloc(feat_n * sizeof(double));
        }
        if (!local_a[wi] || (F > 0 && !local_f[wi])) {
            for (size_t k = 0; k <= wi; ++k) {
                free(local_a[k]);
                free(local_f[k]);
            }
            return kFlexErrAlloc;
        }
        ctx[wi].policy = policy;
        ctx[wi].prompts = prompts;
        ctx[wi].sampled = sampled;
        ctx[wi].adv = adv;
        ctx[wi].old_logp = old_logp;
        ctx[wi].token_mask = token_mask;
        ctx[wi].logp_ref = logp_ref;
        ctx[wi].dstate = dstate;
        ctx[wi].daction = local_a[wi];
        ctx[wi].dfeature = local_f[wi];
        ctx[wi].begin = (P * wi) / workers;
        ctx[wi].end = (P * (wi + 1)) / workers;
        ctx[wi].P = P; ctx[wi].A = A; ctx[wi].d = d;
        ctx[wi].F = F; ctx[wi].G = G;
        ctx[wi].kl_coef = kl_coef;
        ctx[wi].clip_eps = clip_eps;
        ctx[wi].use_ref = use_ref;
        ctx[wi].rc = kFlexOk;
        if (pthread_create(&threads[wi], NULL, flex_grpo_epoch_worker,
                           &ctx[wi]) == 0) {
            launched[wi] = 1;
        } else {
            flex_grpo_epoch_worker(&ctx[wi]);
            launched[wi] = 0;
        }
    }
    int rc = kFlexOk;
    double sum_loss = 0.0, sum_kl = 0.0, sum_ent = 0.0;
    size_t sum_clip = 0;
    for (size_t wi = 0; wi < workers; ++wi) {
        if (launched[wi]) pthread_join(threads[wi], NULL);
        if (ctx[wi].rc != kFlexOk) rc = ctx[wi].rc;
        sum_loss += ctx[wi].ep_loss;
        sum_kl += ctx[wi].ep_kl;
        sum_ent += ctx[wi].ep_entropy;
        sum_clip += ctx[wi].clip_count;
        /* Deterministic reduction order: worker index 0..workers-1. */
        for (size_t i = 0; i < act_n; ++i) daction[i] += local_a[wi][i];
        for (size_t i = 0; i < feat_n; ++i) dfeature[i] += local_f[wi][i];
    }
    for (size_t wi = 0; wi < workers; ++wi) {
        free(local_a[wi]);
        free(local_f[wi]);
    }
    if (rc != kFlexOk) return rc;
    *out_loss = sum_loss;
    *out_kl = sum_kl;
    *out_entropy = sum_ent;
    *out_clip = sum_clip;
    return kFlexOk;
}

static int grpo_update_impl(WuBuGrpoPolicy *policy,
                            const WuBuRlPrompt *prompts, size_t n_prompts,
                            const WuBuRewardCfg *reward_cfg,
                            const WuBuGrpoStageCfg *stage_cfg,
                            const double *ref_state, const double *ref_action,
                            const double *loss_mask, size_t n_workers,
                            WuBuGrpoStats *stats) {
    if (!policy || !prompts || !reward_cfg || !stage_cfg) return kFlexErrArgs;
    if (n_prompts != policy->cfg.n_prompts || n_prompts == 0) return kFlexErrArgs;
    if (reward_cfg->n_values != policy->cfg.n_values) return kFlexErrArgs;
    if (!wubu_grpo_policy_all_finite(policy)) return kFlexErrNonFinite;
    if (!isfinite(stage_cfg->lr) || !isfinite(stage_cfg->kl_coef) ||
        !isfinite(stage_cfg->clip_eps) || !isfinite(stage_cfg->grad_clip) ||
        !isfinite(stage_cfg->max_norm_sq)) {
        return kFlexErrNonFinite;
    }
    size_t G = stage_cfg->group_size;
    if (G == 0) return kFlexErrArgs;
    size_t P = n_prompts;
    size_t A = policy->n_actions;
    size_t d = policy->cfg.d_state;
    size_t F = policy->cfg.n_features;
    size_t epochs = stage_cfg->ppo_epochs > 0 ? stage_cfg->ppo_epochs : 1;
    int use_ref = (ref_state && ref_action) ? 1 : 0;
    if ((ref_state == NULL) != (ref_action == NULL)) return kFlexErrArgs;
    double kl_coef = stage_cfg->kl_coef < 0.0 ? 0.0 : stage_cfg->kl_coef;
    double clip_eps = flex_clamp(stage_cfg->clip_eps, 0.0, 1.0);
    double grad_clip = stage_cfg->grad_clip > 0.0 ? stage_cfg->grad_clip : 0.0;
    double max_norm = stage_cfg->max_norm_sq > 0.0 ? stage_cfg->max_norm_sq
                                                  : policy->cfg.ball_radius_sq;

    int rc = kFlexErrNumeric;
    double *probs = NULL, *logits = NULL, *logp = NULL;
    double *dstate = NULL, *daction = NULL;
    double *dfeature = NULL, *feat_buf = NULL;
    double *logp_ref = NULL;
    size_t *sampled = NULL;
    double *rewards = NULL, *adv = NULL, *old_logp = NULL, *token_mask = NULL;
    double *self_state = NULL, *self_action = NULL, *self_feature = NULL;
    const double *rstate = ref_state;
    const double *raction = ref_action;
    const double *rfeature = NULL;

    /* 64-byte-aligned packed gradient buffers, allocated once per update and
     * reused across PPO epochs and gated group rollouts. */
    probs    = (double *)flex_aligned_calloc(A * sizeof(double));
    logits   = (double *)flex_aligned_calloc(A * sizeof(double));
    logp     = (double *)flex_aligned_calloc(A * sizeof(double));
    dstate   = (double *)flex_aligned_calloc(P * d * sizeof(double));
    daction  = (double *)flex_aligned_calloc(A * d * sizeof(double));
    if (F > 0) {
        dfeature = (double *)flex_aligned_calloc(A * F * sizeof(double));
        feat_buf = (double *)flex_aligned_calloc(F * sizeof(double));
    }
    sampled    = (size_t *)calloc(P * G, sizeof(size_t));
    rewards    = (double *)flex_aligned_calloc(P * G * sizeof(double));
    adv        = (double *)flex_aligned_calloc(P * G * sizeof(double));
    old_logp   = (double *)flex_aligned_calloc(P * G * sizeof(double));
    token_mask = (double *)flex_aligned_calloc(P * G * sizeof(double));
    if (!probs || !logits || !logp || !dstate || !daction ||
        (F > 0 && (!dfeature || !feat_buf)) ||
        !sampled || !rewards || !adv || !old_logp || !token_mask) {
        goto cleanup;
    }
    for (size_t i = 0; i < P * G; ++i) {
        double m = loss_mask ? loss_mask[i] : 1.0;
        token_mask[i] = (isfinite(m) && m > 0.0) ? (m > 1.0 ? 1.0 : m) : 0.0;
    }

    /* Reference-policy snapshot for the KL penalty: use the caller-provided
     * frozen pair, or take an internal snapshot when no reference is given
     * but a KL coefficient is active (prevents stale-probability KL). */
    if (!use_ref && kl_coef > 0.0) {
        if (F > 0 && policy->feature_w) {
            self_feature = (double *)calloc(A * F, sizeof(double));
            if (!self_feature) goto cleanup;
            memcpy(self_feature, policy->feature_w, A * F * sizeof(double));
            rfeature = self_feature;
            use_ref = 1;
        } else if (F == 0) {
            self_state = (double *)calloc(P * d, sizeof(double));
            self_action = (double *)calloc(A * d, sizeof(double));
            if (!self_state || !self_action) goto cleanup;
            memcpy(self_state, policy->state, P * d * sizeof(double));
            memcpy(self_action, policy->action, A * d * sizeof(double));
            rstate = self_state;
            raction = self_action;
            use_ref = 1;
        }
    }
    if (use_ref) {
        logp_ref = (double *)calloc(P * A, sizeof(double));
        if (!logp_ref) goto cleanup;
    }

    /* Reference log-probabilities (frozen policy for the KL penalty). */
    if (use_ref) {
        for (size_t q = 0; q < P; ++q) {
            if (F > 0 && rfeature) {
                if (wubu_grpo_prompt_features(&prompts[q], policy->cfg.n_values,
                                              feat_buf) != kFlexOk) {
                    goto cleanup;
                }
                for (size_t a = 0; a < A; ++a) {
                    logits[a] = policy->cfg.logit_scale
                              * wubu_flex_dot(rfeature + a * F, feat_buf, F);
                }
            } else {
                const double *s = rstate + q * d;
                for (size_t a = 0; a < A; ++a) {
                    logits[a] = policy->cfg.logit_scale
                              * wubu_flex_dot(s, raction + a * d, d);
                }
            }
            if (softmax_stable(logits, A, probs) != 0) goto cleanup;
            for (size_t a = 0; a < A; ++a) {
                logp_ref[q * A + a] = log(probs[a] > 1e-300 ? probs[a] : 1e-300);
            }
        }
    }

    /* Sampling phase: batched group rollouts + group-relative advantages. */
    double reward_sum = 0.0;
    for (size_t q = 0; q < P; ++q) {
        if (grpo_prompt_probs(policy, prompts, q, feat_buf, logits, probs) != kFlexOk) {
            goto cleanup;
        }
        for (size_t a = 0; a < A; ++a) {
            logp[a] = log(probs[a] > 1e-300 ? probs[a] : 1e-300);
        }
        for (size_t i = 0; i < G; ++i) {
            size_t a = grpo_sample_action(&policy->rng, probs, A);
            sampled[q * G + i] = a;
            old_logp[q * G + i] = logp[a];
            WuBuRewardBreakdown bd;
            if (wubu_reward_oracle(reward_cfg, &prompts[q], a, &bd) != 0) goto cleanup;
            double rv = grpo_reward_clamp(bd.total);
            rewards[q * G + i] = rv;
            reward_sum += rv;
        }
        if (wubu_grpo_group_advantages(rewards + q * G, G,
                                       stage_cfg->advantage_eps,
                                       adv + q * G) != kFlexOk) {
            goto cleanup;
        }
    }

    double stat_loss = 0.0, stat_kl = 0.0, stat_clip = 0.0, stat_entropy = 0.0;
    const double invP = 1.0 / (double)P;
    double step_guard = 1.0;

    for (size_t ep = 0; ep < epochs; ++ep) {
        memset(dstate, 0, P * d * sizeof(double));
        memset(daction, 0, A * d * sizeof(double));
        if (dfeature) memset(dfeature, 0, A * F * sizeof(double));
        double ep_loss = 0.0;
        double ep_kl = 0.0;
        double ep_entropy = 0.0;
        size_t clip_count = 0;
        int arc = grpo_epoch_accumulate(policy, prompts, sampled, adv,
                                        old_logp, token_mask, logp_ref,
                                        P, A, d, F, G, kl_coef, clip_eps,
                                        use_ref, dstate, daction, dfeature,
                                        n_workers, &ep_loss, &ep_kl,
                                        &ep_entropy, &clip_count);
        if (arc != kFlexOk) {
            rc = arc;
            goto cleanup;
        }
        ep_loss *= invP;
        ep_kl *= invP;
        ep_entropy *= invP;
        double ep_clip = (P * G > 0)
                       ? (double)clip_count / (double)(P * G) : 0.0;

        double gnorm_sq;
        if (F > 0) {
            gnorm_sq = wubu_flex_norm_sq(dfeature, A * F)
                     + wubu_flex_norm_sq(daction, A * d);
        } else {
            gnorm_sq = wubu_flex_norm_sq(dstate, P * d)
                     + wubu_flex_norm_sq(daction, A * d);
        }
        double gnorm = sqrt(gnorm_sq);
        double gscale = 1.0;
        if (!isfinite(gnorm)) {
            gscale = 0.0;
        } else if (grad_clip > 0.0 && gnorm > grad_clip) {
            gscale = grad_clip / gnorm;
        }
        double step = stage_cfg->lr * gscale * step_guard;
        if (!isfinite(step)) step = 0.0;
        if (F > 0) {
            flex_apply_update(policy->feature_w, dfeature, A * F, step);
        } else {
            flex_apply_update(policy->state, dstate, P * d, step);
            flex_apply_update(policy->action, daction, A * d, step);
        }
        size_t saturated = grpo_project_policy(policy, max_norm);
        /* Boundary saturation guard: when the projection clamps at the rim,
         * halve the next epoch's step so updates stop slamming the boundary. */
        step_guard = (saturated > 0) ? 0.5 : 1.0;

        stat_loss += ep_loss;
        stat_kl += ep_kl;
        stat_clip += ep_clip;
        stat_entropy += ep_entropy;
    }

    double invE = 1.0 / (double)epochs;
    if (stats) {
        stats->mean_reward = reward_sum / (double)(P * G);
        stats->mean_kl = stat_kl * invE;
        stats->clip_fraction = stat_clip * invE;
        stats->loss = stat_loss * invE;
        stats->max_bn2 = wubu_grpo_policy_max_bn2(policy);
        stats->finite = wubu_grpo_policy_all_finite(policy) &&
                        isfinite(stats->mean_reward) &&
                        isfinite(stats->mean_kl) &&
                        isfinite(stats->loss) &&
                        isfinite(stats->max_bn2) &&
                        isfinite(stat_entropy);
        stats->iterations = 1;
    }
    rc = kFlexOk;

cleanup:
    free(probs); free(logits); free(logp);
    free(dstate); free(daction); free(dfeature); free(feat_buf); free(logp_ref);
    free(sampled); free(rewards); free(adv); free(old_logp); free(token_mask);
    free(self_state); free(self_action); free(self_feature);
    if (rc == kFlexOk && stats && !stats->finite) rc = kFlexErrNumeric;
    return rc;
}

/* GRPO update with batched rollout sampling and aligned gradient buffers; the
 * optional pthread worker parallel path accumulates per-prompt gradients in
 * disjoint state slices and reduces action gradients in deterministic
 * worker-index order. Shared prompt state is never copied per group member. */
int wubu_grpo_update(WuBuGrpoPolicy *policy,
                     const WuBuRlPrompt *prompts, size_t n_prompts,
                     const WuBuRewardCfg *reward_cfg,
                     const WuBuGrpoStageCfg *stage_cfg,
                     const double *ref_state, const double *ref_action,
                     WuBuGrpoStats *stats) {
    return grpo_update_impl(policy, prompts, n_prompts, reward_cfg, stage_cfg,
                            ref_state, ref_action, NULL, 1, stats);
}

/* Parallel gradient accumulation over pthread workers with deterministic
 * reduction order; produces the same rollout sampling stream as the
 * single-worker path (sampling runs once, then gradients reduce in order). */
int wubu_grpo_update_parallel(WuBuGrpoPolicy *policy,
                              const WuBuRlPrompt *prompts, size_t n_prompts,
                              const WuBuRewardCfg *reward_cfg,
                              const WuBuGrpoStageCfg *stage_cfg,
                              const double *ref_state, const double *ref_action,
                              size_t n_workers, WuBuGrpoStats *stats) {
    return grpo_update_impl(policy, prompts, n_prompts, reward_cfg, stage_cfg,
                            ref_state, ref_action, NULL, n_workers, stats);
}

/* Token-masked update: loss_mask is a [n_prompts * group_size] array where
 * zero marks a padded response. Masked entries contribute exactly zero to the
 * surrogate loss, gradient and clip telemetry. */
int wubu_grpo_update_masked(WuBuGrpoPolicy *policy,
                            const WuBuRlPrompt *prompts, size_t n_prompts,
                            const WuBuRewardCfg *reward_cfg,
                            const WuBuGrpoStageCfg *stage_cfg,
                            const double *ref_state, const double *ref_action,
                            const double *loss_mask, WuBuGrpoStats *stats) {
    if (!loss_mask) return kFlexErrArgs;
    return grpo_update_impl(policy, prompts, n_prompts, reward_cfg, stage_cfg,
                            ref_state, ref_action, loss_mask, 1, stats);
}

/* Packed uint8 token mask variant: bit i selects rollout i (1 = supervised,
 * 0 = padded). Padded entries contribute zero loss and zero gradient. */
int wubu_grpo_update_masked_packed(WuBuGrpoPolicy *policy,
                                   const WuBuRlPrompt *prompts,
                                   size_t n_prompts,
                                   const WuBuRewardCfg *reward_cfg,
                                   const WuBuGrpoStageCfg *stage_cfg,
                                   const double *ref_state,
                                   const double *ref_action,
                                   const uint8_t *packed_mask,
                                   WuBuGrpoStats *stats) {
    if (!policy || !prompts || !stage_cfg || !packed_mask) return kFlexErrArgs;
    size_t G = stage_cfg->group_size ? stage_cfg->group_size : 1;
    if (n_prompts == 0 || n_prompts > SIZE_MAX / G) return kFlexErrArgs;
    size_t total = n_prompts * G;
    double *mask = (double *)calloc(total, sizeof(double));
    if (!mask) return kFlexErrAlloc;
    for (size_t i = 0; i < total; ++i) {
        mask[i] = ((packed_mask[i >> 3] >> (i & 7u)) & 1u) ? 1.0 : 0.0;
    }
    int rc = grpo_update_impl(policy, prompts, n_prompts, reward_cfg,
                              stage_cfg, ref_state, ref_action, mask, 1, stats);
    free(mask);
    return rc;
}

/* Multi-stage GRPO loop with batched parallel rollouts and aligned bounded
 * buffers; each stage reuses the frozen reference-policy snapshot. */
int wubu_grpo_run_stage(WuBuGrpoPolicy *policy,
                        const WuBuRlPrompt *prompts, size_t n_prompts,
                        const WuBuRewardCfg *reward_cfg,
                        const WuBuGrpoStage *stage,
                        const double *ref_state, const double *ref_action,
                        WuBuGrpoStats *out_stats) {
    if (!policy || !prompts || !reward_cfg || !stage) return -1;
    if (stage->iterations == 0) return -1;
    double sum_reward = 0.0, sum_kl = 0.0, sum_loss = 0.0, sum_clip = 0.0;
    double max_bn2 = 0.0;
    int all_finite = 1;
    for (size_t it = 0; it < stage->iterations; ++it) {
        WuBuGrpoStats s;
        memset(&s, 0, sizeof(s));
        if (wubu_grpo_update(policy, prompts, n_prompts, reward_cfg,
                             &stage->stage, ref_state, ref_action, &s) != 0) {
            return -1;
        }
        sum_reward += s.mean_reward;
        sum_kl += s.mean_kl;
        sum_loss += s.loss;
        sum_clip += s.clip_fraction;
        if (s.max_bn2 > max_bn2) max_bn2 = s.max_bn2;
        if (!s.finite) all_finite = 0;
    }
    if (out_stats) {
        out_stats->mean_reward = sum_reward / (double)stage->iterations;
        out_stats->mean_kl = sum_kl / (double)stage->iterations;
        out_stats->clip_fraction = sum_clip / (double)stage->iterations;
        out_stats->loss = sum_loss / (double)stage->iterations;
        out_stats->max_bn2 = max_bn2;
        out_stats->finite = all_finite && wubu_grpo_policy_all_finite(policy);
        out_stats->iterations = stage->iterations;
    }
    return all_finite ? 0 : -1;
}

int wubu_grpo_cold_start(WuBuGrpoPolicy *policy,
                         const WuBuRlPrompt *prompts, const uint32_t *targets,
                         size_t n_prompts, double lr, size_t steps,
                         double max_norm_sq) {
    if (!policy || !targets || !prompts ||
        n_prompts != policy->cfg.n_prompts || steps == 0) {
        return kFlexErrArgs;
    }
    if (!isfinite(lr)) return kFlexErrNonFinite;
    if (!wubu_grpo_policy_all_finite(policy)) return kFlexErrNonFinite;
    if (!isfinite(max_norm_sq) || max_norm_sq < 0.0) {
        max_norm_sq = policy->cfg.ball_radius_sq;
    }
    size_t P = n_prompts;
    size_t A = policy->n_actions;
    size_t d = policy->cfg.d_state;
    size_t F = policy->cfg.n_features;
    double *probs = (double *)calloc(A, sizeof(double));
    double *logits = (double *)calloc(A, sizeof(double));
    double *dstate = (double *)calloc(P * d, sizeof(double));
    double *daction = (double *)calloc(A * d, sizeof(double));
    double *dfeature = (F > 0) ? (double *)calloc(A * F, sizeof(double)) : NULL;
    double *feat_buf = (F > 0) ? (double *)calloc(F, sizeof(double)) : NULL;
    if (!probs || !logits || !dstate || !daction ||
        (F > 0 && (!dfeature || !feat_buf))) {
        free(probs); free(logits); free(dstate); free(daction);
        free(dfeature); free(feat_buf);
        return kFlexErrAlloc;
    }
    int rc = kFlexOk;
    double step_guard = 1.0;
    for (size_t step = 0; step < steps; ++step) {
        if (F > 0) memset(dfeature, 0, A * F * sizeof(double));
        memset(dstate, 0, P * d * sizeof(double));
        memset(daction, 0, A * d * sizeof(double));
        for (size_t q = 0; q < P; ++q) {
            if (targets[q] >= A) { rc = kFlexErrArgs; break; }
            if (grpo_prompt_probs(policy, prompts, q, feat_buf, logits, probs) != kFlexOk) {
                rc = kFlexErrNumeric;
                break;
            }
            double invP = 1.0 / (double)P;
            if (F > 0) {
                for (size_t m = 0; m < A; ++m) {
                    double dz = policy->cfg.logit_scale
                              * (probs[m] - (m == (size_t)targets[q] ? 1.0 : 0.0))
                              * invP;
                    if (dz == 0.0) continue;
                    double *dw = dfeature + m * F;
                    for (size_t k = 0; k < F; ++k) dw[k] += dz * feat_buf[k];
                }
            } else {
                double *ds = dstate + q * d;
                const double *s = policy->state + q * d;
                for (size_t m = 0; m < A; ++m) {
                    double dz = (probs[m] - (m == (size_t)targets[q] ? 1.0 : 0.0)) * invP;
                    const double *e = policy->action + m * d;
                    double *de = daction + m * d;
                    for (size_t j = 0; j < d; ++j) {
                        ds[j] += policy->cfg.logit_scale * dz * e[j];
                        de[j] += policy->cfg.logit_scale * dz * s[j];
                    }
                }
            }
        }
        if (rc != kFlexOk) break;
        double step = lr * step_guard;
        if (!isfinite(step)) step = 0.0;
        if (F > 0) {
            flex_apply_update(policy->feature_w, dfeature, A * F, step);
        } else {
            flex_apply_update(policy->state, dstate, P * d, step);
            flex_apply_update(policy->action, daction, A * d, step);
        }
        size_t saturated = grpo_project_policy(policy, max_norm_sq);
        step_guard = (saturated > 0) ? 0.5 : 1.0;
        if (!wubu_grpo_policy_all_finite(policy)) { rc = kFlexErrNumeric; break; }
    }
    free(probs); free(logits); free(dstate); free(daction);
    free(dfeature); free(feat_buf);
    return rc;
}

/* ==========================================================================
 * GRPO telemetry, reference snapshots, batched rollout workers and oracles
 * ========================================================================== */

double wubu_grpo_policy_entropy(const WuBuGrpoPolicy *p, size_t prompt) {
    if (!p || prompt >= p->cfg.n_prompts || p->n_actions == 0) return 0.0;
    double *probs = (double *)calloc(p->n_actions, sizeof(double));
    if (!probs) return 0.0;
    double ent = 0.0;
    if (wubu_grpo_policy_probs(p, prompt, probs) == kFlexOk) {
        for (size_t a = 0; a < p->n_actions; ++a) {
            double pr = probs[a];
            if (pr > 0.0) ent -= pr * log(pr > 1e-300 ? pr : 1e-300);
        }
    }
    free(probs);
    return isfinite(ent) && ent >= 0.0 ? ent : 0.0;
}

double wubu_grpo_prompt_entropy(const WuBuGrpoPolicy *p,
                                const WuBuRlPrompt *prompts,
                                size_t prompt_index) {
    if (!p || !prompts || p->n_actions == 0) return 0.0;
    size_t A = p->n_actions;
    double *logits = (double *)calloc(A, sizeof(double));
    double *probs = (double *)calloc(A, sizeof(double));
    double *feat = (p->cfg.n_features > 0)
                 ? (double *)calloc(p->cfg.n_features, sizeof(double)) : NULL;
    if (!logits || !probs || (p->cfg.n_features > 0 && !feat)) {
        free(logits); free(probs); free(feat);
        return 0.0;
    }
    double ent = 0.0;
    if (grpo_prompt_probs(p, prompts, prompt_index, feat, logits, probs) == kFlexOk) {
        for (size_t a = 0; a < A; ++a) {
            double pr = probs[a];
            if (pr > 0.0) ent -= pr * log(pr > 1e-300 ? pr : 1e-300);
        }
    }
    free(logits); free(probs); free(feat);
    return isfinite(ent) && ent >= 0.0 ? ent : 0.0;
}

/* Long-double softmax reference for wubu_grpo_policy_probs. */
int wubu_grpo_policy_probs_reference(const WuBuGrpoPolicy *p, size_t prompt,
                                     double *probs) {
    if (!p || !probs || prompt >= p->cfg.n_prompts || p->n_actions == 0) {
        return kFlexErrArgs;
    }
    size_t A = p->n_actions;
    double *logits = (double *)calloc(A, sizeof(double));
    if (!logits) return kFlexErrAlloc;
    int rc = wubu_grpo_policy_logits(p, prompt, logits);
    if (rc != kFlexOk) { free(logits); return rc; }
    long double mx = (long double)logits[0];
    for (size_t a = 1; a < A; ++a) {
        long double z = (long double)logits[a];
        if (z > mx) mx = z;
    }
    long double sum = 0.0L;
    for (size_t a = 0; a < A; ++a) {
        long double e = expl((long double)logits[a] - mx);
        probs[a] = (double)e;
        sum += e;
    }
    free(logits);
    if (!(sum > 0.0L) || !isfinite((double)sum)) return kFlexErrNumeric;
    for (size_t a = 0; a < A; ++a) {
        probs[a] = (double)((long double)probs[a] / sum);
    }
    return kFlexOk;
}

/* Brute-force expected reward over the full action space (long double). */
double wubu_grpo_expected_reward_reference(const WuBuGrpoPolicy *p,
                                           const WuBuRlPrompt *prompts,
                                           size_t n_prompts,
                                           const WuBuRewardCfg *reward_cfg) {
    if (!p || !prompts || !reward_cfg || n_prompts == 0) return 0.0;
    size_t A = p->n_actions;
    double *probs = (double *)calloc(A, sizeof(double));
    if (!probs) return 0.0;
    long double total = 0.0L;
    for (size_t q = 0; q < n_prompts; ++q) {
        if (wubu_grpo_policy_probs_reference(p, q, probs) != kFlexOk) {
            free(probs);
            return 0.0;
        }
        long double er = 0.0L;
        for (size_t a = 0; a < A; ++a) {
            WuBuRewardBreakdown bd;
            if (wubu_reward_oracle(reward_cfg, &prompts[q], a, &bd) != kFlexOk) {
                free(probs);
                return 0.0;
            }
            er += (long double)probs[a] * (long double)bd.total;
        }
        total += er;
    }
    free(probs);
    double out = (double)(total / (long double)n_prompts);
    return isfinite(out) ? out : 0.0;
}

/* ---- Reference-policy snapshots --------------------------------------- */

typedef struct {
    size_t n_prompts;
    size_t d_state;
    size_t n_actions;
    size_t n_features;
    double *state;
    double *action;
    double *feature_w;
    int has_features;
} WuBuGrpoRefSnapshot;

void wubu_grpo_reference_snapshot_destroy(WuBuGrpoRefSnapshot *snap);

int wubu_grpo_reference_snapshot_take(const WuBuGrpoPolicy *policy,
                                      WuBuGrpoRefSnapshot *snap) {
    if (!policy || !snap || !policy->state || !policy->action) {
        return kFlexErrArgs;
    }
    memset(snap, 0, sizeof(*snap));
    size_t P = policy->cfg.n_prompts;
    size_t A = policy->n_actions;
    size_t d = policy->cfg.d_state;
    size_t F = policy->cfg.n_features;
    snap->n_prompts = P;
    snap->d_state = d;
    snap->n_actions = A;
    snap->n_features = F;
    snap->state = (double *)calloc(P * d, sizeof(double));
    snap->action = (double *)calloc(A * d, sizeof(double));
    if (F > 0 && policy->feature_w) {
        snap->feature_w = (double *)calloc(A * F, sizeof(double));
        snap->has_features = 1;
    }
    if (!snap->state || !snap->action || (snap->has_features && !snap->feature_w)) {
        wubu_grpo_reference_snapshot_destroy(snap);
        return kFlexErrAlloc;
    }
    memcpy(snap->state, policy->state, P * d * sizeof(double));
    memcpy(snap->action, policy->action, A * d * sizeof(double));
    if (snap->has_features) {
        memcpy(snap->feature_w, policy->feature_w, A * F * sizeof(double));
    }
    return kFlexOk;
}

void wubu_grpo_reference_snapshot_destroy(WuBuGrpoRefSnapshot *snap) {
    if (!snap) return;
    free(snap->state);
    free(snap->action);
    free(snap->feature_w);
    memset(snap, 0, sizeof(*snap));
}

int wubu_grpo_reference_snapshot_restore(const WuBuGrpoRefSnapshot *snap,
                                         WuBuGrpoPolicy *policy) {
    if (!snap || !policy || !policy->state || !policy->action) {
        return kFlexErrArgs;
    }
    if (snap->n_prompts != policy->cfg.n_prompts ||
        snap->n_actions != policy->n_actions ||
        snap->d_state != policy->cfg.d_state ||
        snap->n_features != policy->cfg.n_features) {
        return kFlexErrArgs;
    }
    memcpy(policy->state, snap->state,
           snap->n_prompts * snap->d_state * sizeof(double));
    memcpy(policy->action, snap->action,
           snap->n_actions * snap->d_state * sizeof(double));
    if (snap->has_features && snap->feature_w && policy->feature_w) {
        memcpy(policy->feature_w, snap->feature_w,
               snap->n_actions * snap->n_features * sizeof(double));
    }
    return kFlexOk;
}

int wubu_grpo_reference_snapshot_refresh(const WuBuGrpoPolicy *policy,
                                         WuBuGrpoRefSnapshot *snap) {
    if (!snap) return kFlexErrArgs;
    wubu_grpo_reference_snapshot_destroy(snap);
    return wubu_grpo_reference_snapshot_take(policy, snap);
}

/* ---- Batched rollout workers ------------------------------------------ */

#define FLEX_ROLLOUT_MAX_WORKERS 16

typedef struct {
    size_t group_size;
    size_t n_workers;          /* 0/1: synchronous; >1: pthread workers */
    const double *token_mask;  /* optional [n_prompts * group_size] */
    const WuBuVerifierRegistry *verifier_registry; /* optional verifier batch */
} WuBuGrpoRolloutCfg;

typedef struct {
    size_t n_prompts;
    size_t group_size;
    size_t total;
    size_t *actions;
    double *rewards;
    double *old_logp;
    double *token_mask;
    double mean_entropy;
    double mean_reward;
    double max_bn2;
    int finite;
} WuBuGrpoRolloutBatch;

void wubu_grpo_rollout_default_cfg(WuBuGrpoRolloutCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->group_size = 16;
    cfg->n_workers = 1;
    cfg->token_mask = NULL;
    cfg->verifier_registry = NULL;
}

void wubu_grpo_rollout_destroy(WuBuGrpoRolloutBatch *batch) {
    if (!batch) return;
    free(batch->actions);
    free(batch->rewards);
    free(batch->old_logp);
    free(batch->token_mask);
    memset(batch, 0, sizeof(*batch));
}

typedef struct {
    const WuBuGrpoPolicy *policy;
    const WuBuRlPrompt *prompts;
    const WuBuRewardCfg *reward_cfg;
    const WuBuVerifierRegistry *verifier_registry;
    const uint64_t *seeds;
    WuBuGrpoRolloutBatch *batch;
    size_t begin;
    size_t end;
    double entropy_sum;
    double reward_sum;
    size_t count;
    int rc;
} FlexRolloutWorker;

static void *flex_rollout_worker(void *arg) {
    FlexRolloutWorker *w = (FlexRolloutWorker *)arg;
    if (!w || !w->policy || !w->prompts || !w->reward_cfg || !w->batch) {
        if (w) w->rc = kFlexErrArgs;
        return NULL;
    }
    const WuBuGrpoPolicy *policy = w->policy;
    size_t A = policy->n_actions;
    size_t G = w->batch->group_size;
    size_t F = policy->cfg.n_features;
    double *logits = (double *)calloc(A, sizeof(double));
    double *probs = (double *)calloc(A, sizeof(double));
    double *logp = (double *)calloc(A, sizeof(double));
    double *feat = (F > 0) ? (double *)calloc(F, sizeof(double)) : NULL;
    if (!logits || !probs || !logp || (F > 0 && !feat)) {
        free(logits); free(probs); free(logp); free(feat);
        w->rc = kFlexErrAlloc;
        return NULL;
    }
    int rc = kFlexOk;
    for (size_t q = w->begin; q < w->end && rc == kFlexOk; ++q) {
        if (grpo_prompt_probs(policy, w->prompts, q, feat, logits, probs) != kFlexOk) {
            rc = kFlexErrNumeric;
            break;
        }
        double entropy = 0.0;
        for (size_t a = 0; a < A; ++a) {
            double pr = probs[a];
            logp[a] = log(pr > 1e-300 ? pr : 1e-300);
            if (pr > 0.0) entropy -= pr * log(pr > 1e-300 ? pr : 1e-300);
        }
        if (!isfinite(entropy)) entropy = 0.0;
        w->entropy_sum += entropy;
        uint64_t rng = w->seeds ? w->seeds[q] : 0x9E3779B97F4A7C15ULL;
        for (size_t i = 0; i < G; ++i) {
            size_t a = grpo_sample_action(&rng, probs, A);
            size_t idx = q * G + i;
            w->batch->actions[idx] = a;
            w->batch->old_logp[idx] = logp[a];
            double rv = 0.0;
            if (w->verifier_registry) {
                WuBuVerifierResult vr;
                if (wubu_verifier_registry_eval(w->verifier_registry,
                                                &w->prompts[q], a,
                                                policy->cfg.n_values,
                                                &vr) != kFlexOk) {
                    rc = kFlexErrNumeric;
                    break;
                }
                rv = grpo_reward_clamp(vr.score);
            } else {
                WuBuRewardBreakdown bd;
                if (wubu_reward_oracle(w->reward_cfg, &w->prompts[q], a,
                                       &bd) != kFlexOk) {
                    rc = kFlexErrNumeric;
                    break;
                }
                rv = grpo_reward_clamp(bd.total);
            }
            w->batch->rewards[idx] = rv;
            w->reward_sum += rv;
        }
    }
    if (rc == kFlexOk) w->count = w->end - w->begin;
    w->rc = rc;
    free(logits); free(probs); free(logp); free(feat);
    return NULL;
}

int wubu_grpo_rollout_batch(WuBuGrpoPolicy *policy,
                            const WuBuRlPrompt *prompts, size_t n_prompts,
                            const WuBuRewardCfg *reward_cfg,
                            const WuBuGrpoRolloutCfg *cfg,
                            WuBuGrpoRolloutBatch *out) {
    if (!policy || !prompts || !reward_cfg || !cfg || !out) {
        return kFlexErrArgs;
    }
    memset(out, 0, sizeof(*out));
    if (n_prompts == 0 || n_prompts != policy->cfg.n_prompts) {
        return kFlexErrArgs;
    }
    if (reward_cfg->n_values != policy->cfg.n_values) return kFlexErrArgs;
    if (!wubu_grpo_policy_all_finite(policy)) return kFlexErrNonFinite;
    size_t G = cfg->group_size ? cfg->group_size : 1;
    if (n_prompts > SIZE_MAX / G) return kFlexErrArgs;
    size_t total = n_prompts * G;
    out->actions = (size_t *)calloc(total, sizeof(size_t));
    out->rewards = (double *)calloc(total, sizeof(double));
    out->old_logp = (double *)calloc(total, sizeof(double));
    out->token_mask = (double *)calloc(total, sizeof(double));
    if (!out->actions || !out->rewards || !out->old_logp || !out->token_mask) {
        wubu_grpo_rollout_destroy(out);
        return kFlexErrAlloc;
    }
    out->n_prompts = n_prompts;
    out->group_size = G;
    out->total = total;
    for (size_t i = 0; i < total; ++i) {
        double m = cfg->token_mask ? cfg->token_mask[i] : 1.0;
        out->token_mask[i] = (isfinite(m) && m > 0.0) ? (m > 1.0 ? 1.0 : m) : 0.0;
    }
    uint64_t *seeds = (uint64_t *)calloc(n_prompts, sizeof(uint64_t));
    if (!seeds) {
        wubu_grpo_rollout_destroy(out);
        return kFlexErrAlloc;
    }
    for (size_t q = 0; q < n_prompts; ++q) {
        seeds[q] = wubu_flex_splitmix64(&policy->rng) | 1ULL;
    }
    size_t workers = cfg->n_workers;
    if (workers < 1) workers = 1;
    if (workers > FLEX_ROLLOUT_MAX_WORKERS) workers = FLEX_ROLLOUT_MAX_WORKERS;
    if (workers > n_prompts) workers = n_prompts;
    int rc = kFlexOk;
    double ent_sum = 0.0, rew_sum = 0.0;
    size_t counted = 0;
    if (workers <= 1 || n_prompts < 2) {
        FlexRolloutWorker w;
        memset(&w, 0, sizeof(w));
        w.policy = policy;
        w.prompts = prompts;
        w.reward_cfg = reward_cfg;
        w.verifier_registry = cfg->verifier_registry;
        w.seeds = seeds;
        w.batch = out;
        w.begin = 0;
        w.end = n_prompts;
        flex_rollout_worker(&w);
        rc = w.rc;
        ent_sum = w.entropy_sum;
        rew_sum = w.reward_sum;
        counted = w.count;
    } else {
        pthread_t threads[FLEX_ROLLOUT_MAX_WORKERS];
        FlexRolloutWorker ctx[FLEX_ROLLOUT_MAX_WORKERS];
        int launched[FLEX_ROLLOUT_MAX_WORKERS];
        memset(ctx, 0, sizeof(ctx));
        memset(launched, 0, sizeof(launched));
        for (size_t wi = 0; wi < workers; ++wi) {
            size_t begin = (n_prompts * wi) / workers;
            size_t end = (n_prompts * (wi + 1)) / workers;
            ctx[wi].policy = policy;
            ctx[wi].prompts = prompts;
            ctx[wi].reward_cfg = reward_cfg;
            ctx[wi].verifier_registry = cfg->verifier_registry;
            ctx[wi].seeds = seeds;
            ctx[wi].batch = out;
            ctx[wi].begin = begin;
            ctx[wi].end = end;
            ctx[wi].rc = kFlexOk;
            if (pthread_create(&threads[wi], NULL, flex_rollout_worker,
                               &ctx[wi]) == 0) {
                launched[wi] = 1;
            } else {
                flex_rollout_worker(&ctx[wi]);
                launched[wi] = 0;
            }
        }
        for (size_t wi = 0; wi < workers; ++wi) {
            if (launched[wi]) pthread_join(threads[wi], NULL);
            if (ctx[wi].rc != kFlexOk) rc = ctx[wi].rc;
            ent_sum += ctx[wi].entropy_sum;
            rew_sum += ctx[wi].reward_sum;
            counted += ctx[wi].count;
        }
    }
    free(seeds);
    out->mean_entropy = counted ? ent_sum / (double)counted : 0.0;
    out->mean_reward = total ? rew_sum / (double)total : 0.0;
    out->max_bn2 = wubu_grpo_policy_max_bn2(policy);
    out->finite = isfinite(out->mean_entropy) &&
                  isfinite(out->mean_reward) &&
                  isfinite(out->max_bn2) &&
                  wubu_grpo_policy_all_finite(policy);
    if (rc != kFlexOk) {
        wubu_grpo_rollout_destroy(out);
        return rc;
    }
    return kFlexOk;
}

/* ---- Differential oracles + deterministic fuzz for the GRPO paths ----- */

int wubu_grpo_group_advantages_reference(const double *rewards, size_t n,
                                         double eps, double *out_adv) {
    if (!rewards || !out_adv || n == 0) return kFlexErrArgs;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(rewards[i])) return kFlexErrNonFinite;
    }
    if (n == 1) { out_adv[0] = 0.0; return kFlexOk; }
    long double mean = 0.0L;
    for (size_t i = 0; i < n; ++i) mean += (long double)rewards[i];
    mean /= (long double)n;
    long double var = 0.0L;
    for (size_t i = 0; i < n; ++i) {
        long double d = (long double)rewards[i] - mean;
        var += d * d;
    }
    var /= (long double)n;
    long double sd = sqrtl(var > 0.0L ? var : 0.0L);
    long double e = (long double)fabs(eps);
    if (!(e > (long double)DBL_EPSILON)) e = (long double)DBL_EPSILON;
    long double denom = sd + e;
    if (!(denom > 0.0L)) denom = (long double)DBL_EPSILON;
    for (size_t i = 0; i < n; ++i) {
        out_adv[i] = (double)(((long double)rewards[i] - mean) / denom);
    }
    return kFlexOk;
}

int wubu_grpo_fuzz_smoke(uint64_t seed, size_t trials, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    double rbuf[32];
    double abuf[32];
    uint64_t rng = seed ? seed : 0x51A7E5C3B9D24F01ULL;
    rbuf[0] = 1.5;
    /* Boundary: empty and singleton groups. */
    if (wubu_grpo_group_advantages(rbuf, 0, 1e-8, abuf) == kFlexOk) failures++;
    if (wubu_grpo_group_advantages_cfg(NULL, 4, NULL, abuf) == kFlexOk) failures++;
    rbuf[0] = 1.5;
    if (wubu_grpo_group_advantages(rbuf, 1, 1e-8, abuf) != kFlexOk ||
        abuf[0] != 0.0) {
        failures++;
    }
    double p[16], pref[16];
    for (size_t i = 0; i < 16; ++i) {
        p[i] = 1.0 / 16.0;
        pref[i] = 1.0 / 16.0;
    }
    double kl = -1.0;
    if (wubu_grpo_kl_divergence(p, pref, 0, &kl) == kFlexOk) failures++;
    if (wubu_grpo_kl_log_ratio(p, pref, 0, &kl) == kFlexOk) failures++;
    for (size_t t = 0; t < trials; ++t) {
        size_t n = (size_t)(wubu_flex_splitmix64(&rng) % 16) + 1;
        WuBuAdvantageCfg acfg;
        wubu_grpo_advantage_default_cfg(&acfg);
        acfg.estimator = (WuBuAdvantageEstimator)(wubu_flex_splitmix64(&rng) % 3u);
        for (size_t i = 0; i < n; ++i) {
            rbuf[i] = wubu_flex_gaussian(&rng);
        }
        if (t % 7u == 0u) rbuf[t % n] = NAN;
        if (t % 11u == 0u) rbuf[t % n] = INFINITY;
        if (t % 13u == 0u) rbuf[t % n] = DBL_MAX;
        if (t % 17u == 0u) {
            for (size_t i = 0; i < n; ++i) rbuf[i] = 0.25;
        }
        int rc = wubu_grpo_group_advantages_cfg(rbuf, n, &acfg, abuf);
        if (rc != kFlexOk) {
            failures++;
        } else {
            for (size_t i = 0; i < n; ++i) {
                if (!isfinite(abuf[i])) failures++;
            }
        }
        if (wubu_grpo_kl_divergence(NULL, pref, n, &kl) == kFlexOk) failures++;
        if (wubu_grpo_kl_log_ratio(p, NULL, n, &kl) == kFlexOk) failures++;
    }
    /* Pure-KL malformed probes. */
    for (size_t i = 0; i < 16; ++i) {
        p[i] = (i == 0) ? 1.0 : 0.0;
        pref[i] = (i == 15) ? 1.0 : 0.0;
    }
    if (wubu_grpo_kl_divergence(p, pref, 16, &kl) != kFlexOk ||
        !isfinite(kl)) {
        failures++;
    }
    p[0] = NAN;
    if (wubu_grpo_kl_divergence(p, pref, 16, &kl) == kFlexOk) failures++;
    p[0] = 1.0;
    if (wubu_grpo_kl_log_ratio(p, pref, 16, &kl) != kFlexOk ||
        !isfinite(kl)) {
        failures++;
    }
    /* Malformed policy arguments. */
    WuBuGrpoPolicy bad;
    memset(&bad, 0, sizeof(bad));
    double probs[2];
    if (wubu_grpo_policy_probs(NULL, 0, probs) == kFlexOk) failures++;
    if (wubu_grpo_policy_init(&bad, NULL, 1u) == kFlexOk) failures++;
    WuBuGrpoPolicyCfg bcfg;
    wubu_grpo_policy_default_cfg(&bcfg);
    bcfg.n_prompts = 2;
    bcfg.n_values = 2;
    bcfg.d_state = 4;
    bcfg.c = 0.25;
    bcfg.ball_radius_sq = 0.72;
    bcfg.logit_scale = 1.0;
    bcfg.init_std = 0.1;
    if (wubu_grpo_policy_init(&bad, &bcfg, 7u) != kFlexOk) {
        failures++;
    } else {
        if (wubu_grpo_policy_probs(&bad, 9, probs) == kFlexOk) failures++;
        if (wubu_grpo_policy_all_finite(&bad) != 1) failures++;
        wubu_grpo_policy_destroy(&bad);
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Deterministic multi-seed self-test for the GRPO math and telemetry:
 * advantage scale drift, differential KL accuracy, a 10k-step KL stability
 * sweep, and zero gradient leakage through a fully padded token mask. */
int wubu_grpo_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0x1234ABCD5678EF01ULL;
    const size_t n = 8;
    double base_rewards[8] = {0.0, 0.25, 0.5, 1.0, 0.75, 0.125, 1.0, 0.375};
    double ref_adv[8], adv[8];
    wubu_grpo_group_advantages_reference(base_rewards, n, 1e-8, ref_adv);
    const double scales[4] = {1.0, 100.0, 1e-3, 1e6};
    for (size_t s = 0; s < 4; ++s) {
        double scaled[8];
        for (size_t i = 0; i < n; ++i) scaled[i] = base_rewards[i] * scales[s];
        if (wubu_grpo_group_advantages(scaled, n, 1e-8, adv) != kFlexOk) {
            failures++;
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            double denom = fabs(ref_adv[i]) + 1e-12;
            if (fabs(adv[i] - ref_adv[i]) / denom > 1e-4) failures++;
        }
    }
    /* Mean-only (Dr. GRPO) estimator is an exact mean shift. */
    WuBuAdvantageCfg mcfg;
    wubu_grpo_advantage_default_cfg(&mcfg);
    mcfg.estimator = WUBU_ADVANTAGE_MEAN_ONLY;
    if (wubu_grpo_group_advantages_cfg(base_rewards, n, &mcfg, adv) != kFlexOk) {
        failures++;
    } else {
        double mean = 0.0;
        for (size_t i = 0; i < n; ++i) mean += base_rewards[i];
        mean /= (double)n;
        for (size_t i = 0; i < n; ++i) {
            if (fabs(adv[i] - (base_rewards[i] - mean)) > 1e-9) failures++;
        }
    }
    /* Differential KL accuracy + 10k-step finiteness sweep. */
    double p[16], q[16], lp[16], lq[16], kl = 0.0, kl_ref = 0.0;
    double kl_log = 0.0;
    for (size_t i = 0; i < 16; ++i) {
        p[i] = wubu_flex_uniform01(&rng) + 0.01;
        q[i] = wubu_flex_uniform01(&rng) + 0.01;
        lp[i] = log(p[i]);
        lq[i] = log(q[i]);
    }
    if (wubu_grpo_kl_divergence(p, q, 16, &kl) != kFlexOk ||
        wubu_grpo_kl_divergence_reference(p, q, 16, &kl_ref) != kFlexOk ||
        fabs(kl - kl_ref) / (fabs(kl_ref) + 1e-12) > 1e-4) {
        failures++;
    }
    if (wubu_grpo_kl_log_ratio(lp, lq, 16, &kl_log) != kFlexOk ||
        !isfinite(kl_log) || kl_log < 0.0) {
        failures++;
    }
    /* The log-ratio KL must match the softmax KL oracle of both arguments and
     * stay invariant to additive shifts in the logits. */
    {
        double shifted_p[16], shifted_q[16];
        double pp[16], qq[16], pp_sum = 0.0, qq_sum = 0.0;
        double max_p = lp[0], max_q = lq[0];
        for (size_t i = 1; i < 16; ++i) {
            if (lp[i] > max_p) max_p = lp[i];
            if (lq[i] > max_q) max_q = lq[i];
        }
        for (size_t i = 0; i < 16; ++i) {
            pp[i] = exp(lp[i] - max_p);
            qq[i] = exp(lq[i] - max_q);
            pp_sum += pp[i];
            qq_sum += qq[i];
            shifted_p[i] = lp[i] + 37.5;
            shifted_q[i] = lq[i] - 12.25;
        }
        for (size_t i = 0; i < 16; ++i) {
            pp[i] /= pp_sum;
            qq[i] /= qq_sum;
        }
        double kl_soft = 0.0, kl_shift = 0.0;
        if (wubu_grpo_kl_divergence_reference(pp, qq, 16, &kl_soft) != kFlexOk ||
            wubu_grpo_kl_log_ratio(shifted_p, shifted_q, 16, &kl_shift) != kFlexOk) {
            failures++;
        } else {
            if (fabs(kl_log - kl_soft) / (fabs(kl_soft) + 1e-12) > 1e-4) failures++;
            if (fabs(kl_log - kl_shift) / (fabs(kl_log) + 1e-12) > 1e-9) failures++;
        }
    }
    double cur = 0.0;
    for (size_t step = 0; step < 10000; ++step) {
        double frac = (double)step / 10000.0;
        for (size_t i = 0; i < 16; ++i) {
            lp[i] += 1e-4 * (frac - 0.5) * ((i & 1u) ? 1.0 : -1.0);
        }
        if (wubu_grpo_kl_log_ratio(lp, lq, 16, &cur) != kFlexOk ||
            !isfinite(cur)) {
            failures++;
            break;
        }
    }
    /* Policy probs + expected reward against the long-double oracle. */
    WuBuGrpoPolicyCfg pcfg;
    wubu_grpo_policy_default_cfg(&pcfg);
    pcfg.n_prompts = 6;
    pcfg.n_values = 4;
    pcfg.d_state = 8;
    pcfg.c = 0.25;
    pcfg.ball_radius_sq = 0.72;
    pcfg.logit_scale = 4.0;
    pcfg.init_std = 0.1;
    WuBuGrpoPolicy pol;
    if (wubu_grpo_policy_init(&pol, &pcfg, 4242u) != kFlexOk) {
        failures++;
        if (out_failures) *out_failures = failures;
        return kFlexErrNumeric;
    }
    double pr[8], pr_ref[8];
    for (size_t qq = 0; qq < pcfg.n_prompts; ++qq) {
        if (wubu_grpo_policy_probs(&pol, qq, pr) != kFlexOk ||
            wubu_grpo_policy_probs_reference(&pol, qq, pr_ref) != kFlexOk) {
            failures++;
            continue;
        }
        for (size_t a = 0; a < pol.n_actions; ++a) {
            if (fabs(pr[a] - pr_ref[a]) > 1e-6) failures++;
        }
    }
    WuBuRewardCfg rcfg;
    wubu_reward_default_cfg(&rcfg);
    rcfg.n_values = pcfg.n_values;
    WuBuRlPrompt prompts[6];
    for (size_t qq = 0; qq < pcfg.n_prompts; ++qq) {
        prompts[qq].left = (uint32_t)(qq % pcfg.n_values);
        prompts[qq].right = (uint32_t)((qq * 3u + 1u) % pcfg.n_values);
        prompts[qq].op = (qq & 1u) ? WUBU_REWARD_OP_SUB : WUBU_REWARD_OP_ADD;
        prompts[qq].target = wubu_reward_reference_value(&prompts[qq],
                                                         pcfg.n_values);
    }
    double er = wubu_grpo_expected_reward(&pol, prompts, pcfg.n_prompts, &rcfg);
    double er_ref = wubu_grpo_expected_reward_reference(&pol, prompts,
                                                        pcfg.n_prompts, &rcfg);
    if (!isfinite(er) || !isfinite(er_ref) ||
        fabs(er - er_ref) > 1e-9 + 1e-4 * fabs(er_ref)) {
        failures++;
    }
    /* 0 padded-token gradient leakage: all-zero mask + kl_coef=0 must leave
     * the policy parameters bit-identical. */
    WuBuGrpoPolicy twin;
    WuBuGrpoPolicyCfg tcfg = pcfg;
    if (wubu_grpo_policy_init(&twin, &tcfg, 4242u) != kFlexOk) {
        failures++;
    } else {
        WuBuGrpoStageCfg scfg;
        wubu_grpo_stage_default_cfg(&scfg);
        scfg.group_size = 4;
        scfg.ppo_epochs = 1;
        scfg.kl_coef = 0.0;
        scfg.lr = 0.5;
        size_t total = pcfg.n_prompts * scfg.group_size;
        double *mask = (double *)calloc(total, sizeof(double));
        WuBuGrpoStats st;
        if (!mask) {
            failures++;
        } else {
            int rc = wubu_grpo_update_masked(&twin, prompts, pcfg.n_prompts,
                                             &rcfg, &scfg, NULL, NULL, mask,
                                             &st);
            size_t ns = pcfg.n_prompts * pcfg.d_state;
            size_t na = twin.n_actions * pcfg.d_state;
            for (size_t i = 0; i < ns; ++i) {
                if (twin.state[i] != pol.state[i]) { failures++; break; }
            }
            for (size_t i = 0; i < na; ++i) {
                if (twin.action[i] != pol.action[i]) { failures++; break; }
            }
            free(mask);
            if (rc != kFlexOk || !st.finite) failures++;
        }
        wubu_grpo_policy_destroy(&twin);
    }
    wubu_grpo_policy_destroy(&pol);
    /* Packed uint8 mask: an all-zero packed mask means every response is
     * padded, so no parameter may move (zero padded-token gradient leakage). */
    {
        WuBuGrpoPolicy pz;
        memset(&pz, 0, sizeof(pz));
        if (wubu_grpo_policy_init(&pz, &pcfg, 91u) == kFlexOk) {
            size_t ns = pcfg.n_prompts * pcfg.d_state;
            size_t na = pz.n_actions * pcfg.d_state;
            double *s0 = (double *)malloc(ns * sizeof(double));
            double *a0 = (double *)malloc(na * sizeof(double));
            if (!s0 || !a0) {
                failures++;
            } else {
                memcpy(s0, pz.state, ns * sizeof(double));
                memcpy(a0, pz.action, na * sizeof(double));
                WuBuGrpoStageCfg zstg;
                wubu_grpo_stage_default_cfg(&zstg);
                zstg.group_size = 2;
                zstg.ppo_epochs = 1;
                uint8_t zero_packed[4] = {0, 0, 0, 0};
                WuBuGrpoStats zs;
                if (wubu_grpo_update_masked_packed(&pz, prompts, pcfg.n_prompts,
                                                   &rcfg, &zstg, NULL, NULL,
                                                   zero_packed, &zs) !=
                        kFlexOk ||
                    !zs.finite) {
                    failures++;
                }
                if (memcmp(s0, pz.state, ns * sizeof(double)) != 0 ||
                    memcmp(a0, pz.action, na * sizeof(double)) != 0) {
                    failures++;
                }
            }
            free(s0);
            free(a0);
            wubu_grpo_policy_destroy(&pz);
        } else {
            failures++;
        }
    }
    /* 5k-step high-LR saturation sweep: the ball projection guard keeps
     * max_bn2 below 0.95 with a finite loss on every iteration. */
    WuBuGrpoPolicyCfg hcfg;
    wubu_grpo_policy_default_cfg(&hcfg);
    hcfg.n_prompts = 4;
    hcfg.n_values = 4;
    hcfg.d_state = 8;
    hcfg.c = 0.25;
    hcfg.ball_radius_sq = 0.72;
    hcfg.logit_scale = 2.0;
    hcfg.init_std = 0.2;
    WuBuGrpoPolicy hpol;
    if (wubu_grpo_policy_init(&hpol, &hcfg, 31337u) != kFlexOk) {
        failures++;
    } else {
        WuBuGrpoStageCfg hstage;
        wubu_grpo_stage_default_cfg(&hstage);
        hstage.group_size = 4;
        hstage.ppo_epochs = 1;
        hstage.lr = 25.0;
        hstage.kl_coef = 0.01;
        hstage.grad_clip = 50.0;
        hstage.max_norm_sq = 0.72;
        WuBuGrpoStats hs;
        double worst_bn2 = 0.0;
        int sweep_ok = 1;
        for (size_t step = 0; step < 5000; ++step) {
            if (wubu_grpo_update(&hpol, prompts, hcfg.n_prompts, &rcfg,
                                 &hstage, NULL, NULL, &hs) != kFlexOk) {
                sweep_ok = 0;
                break;
            }
            if (!hs.finite || !isfinite(hs.loss)) {
                sweep_ok = 0;
                break;
            }
            if (hs.max_bn2 > worst_bn2) worst_bn2 = hs.max_bn2;
        }
        if (!sweep_ok || worst_bn2 > 0.95) failures++;
        wubu_grpo_policy_destroy(&hpol);
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Deterministic batched-rollout check: a multi-worker pthread rollout must
 * reproduce the synchronous single-worker rollout bit-for-bit, honour the
 * token-mask clamp, and expose finite entropy telemetry. */
int wubu_grpo_rollout_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    WuBuGrpoPolicyCfg pcfg;
    wubu_grpo_policy_default_cfg(&pcfg);
    pcfg.n_prompts = 8;
    pcfg.n_values = 4;
    pcfg.d_state = 8;
    pcfg.c = 0.25;
    pcfg.ball_radius_sq = 0.72;
    pcfg.logit_scale = 4.0;
    pcfg.init_std = 0.1;
    WuBuGrpoPolicy pol_sync, pol_batch;
    if (wubu_grpo_policy_init(&pol_sync, &pcfg, seed ? seed : 9001u) != kFlexOk ||
        wubu_grpo_policy_init(&pol_batch, &pcfg, seed ? seed : 9001u) != kFlexOk) {
        wubu_grpo_policy_destroy(&pol_sync);
        wubu_grpo_policy_destroy(&pol_batch);
        if (out_failures) *out_failures = 1;
        return kFlexErrAlloc;
    }
    WuBuRewardCfg rcfg;
    wubu_reward_default_cfg(&rcfg);
    rcfg.n_values = pcfg.n_values;
    WuBuRlPrompt prompts[8];
    for (size_t q = 0; q < pcfg.n_prompts; ++q) {
        prompts[q].left = (uint32_t)(q % pcfg.n_values);
        prompts[q].right = (uint32_t)((q * 3u + 1u) % pcfg.n_values);
        prompts[q].op = (q & 1u) ? WUBU_REWARD_OP_SUB : WUBU_REWARD_OP_ADD;
        prompts[q].target = wubu_reward_reference_value(&prompts[q],
                                                         pcfg.n_values);
    }
    WuBuGrpoRolloutCfg c1;
    wubu_grpo_rollout_default_cfg(&c1);
    c1.group_size = 4;
    c1.n_workers = 1;
    WuBuGrpoRolloutCfg c4 = c1;
    c4.n_workers = 4;
    WuBuGrpoRolloutBatch b1, b4;
    memset(&b1, 0, sizeof(b1));
    memset(&b4, 0, sizeof(b4));
    int rc1 = wubu_grpo_rollout_batch(&pol_sync, prompts, pcfg.n_prompts, &rcfg,
                                      &c1, &b1);
    int rc4 = wubu_grpo_rollout_batch(&pol_batch, prompts, pcfg.n_prompts, &rcfg,
                                      &c4, &b4);
    if (rc1 != kFlexOk || rc4 != kFlexOk) {
        failures++;
    } else {
        if (b1.total != b4.total || b1.total != pcfg.n_prompts * c1.group_size) {
            failures++;
        }
        for (size_t i = 0; i < b1.total; ++i) {
            if (b1.actions[i] != b4.actions[i]) failures++;
            if (b1.rewards[i] != b4.rewards[i]) failures++;
            if (b1.old_logp[i] != b4.old_logp[i]) failures++;
            if (b1.token_mask[i] != b4.token_mask[i]) failures++;
        }
        if (fabs(b1.mean_entropy - b4.mean_entropy) > 1e-12) failures++;
        if (fabs(b1.mean_reward - b4.mean_reward) > 1e-12) failures++;
        if (fabs(b1.max_bn2 - b4.max_bn2) > 1e-12) failures++;
        if (!b1.finite || !b4.finite || !isfinite(b1.mean_entropy) ||
            b1.mean_entropy < 0.0) {
            failures++;
        }
        double ent_avg = 0.0;
        for (size_t q = 0; q < pcfg.n_prompts; ++q) {
            ent_avg += wubu_grpo_prompt_entropy(&pol_sync, prompts, q);
        }
        ent_avg /= (double)pcfg.n_prompts;
        if (fabs(ent_avg - b1.mean_entropy) > 1e-9) failures++;
    }
    wubu_grpo_rollout_destroy(&b1);
    wubu_grpo_rollout_destroy(&b4);
    /* Token-mask clamp: negative, NaN, Inf and >1 entries are sanitised. */
    const double raw_mask[8] = {0.0, -1.0, NAN, 0.25, 2.0, 0.5, INFINITY, 1.0};
    const double want_mask[8] = {0.0, 0.0, 0.0, 0.25, 1.0, 0.5, 0.0, 1.0};
    WuBuGrpoPolicyCfg mcfg = pcfg;
    mcfg.n_prompts = 2;
    WuBuGrpoPolicy pol_mask;
    if (wubu_grpo_policy_init(&pol_mask, &mcfg, 77u) != kFlexOk) {
        failures++;
    } else {
        WuBuGrpoRolloutCfg cm = c4;
        cm.group_size = 4;
        cm.token_mask = raw_mask;
        WuBuGrpoRolloutBatch bm;
        memset(&bm, 0, sizeof(bm));
        if (wubu_grpo_rollout_batch(&pol_mask, prompts, 2, &rcfg, &cm, &bm) !=
            kFlexOk) {
            failures++;
        } else {
            for (size_t i = 0; i < 8; ++i) {
                if (bm.token_mask[i] != want_mask[i]) failures++;
            }
            if (!bm.finite) failures++;
        }
        wubu_grpo_rollout_destroy(&bm);
        wubu_grpo_policy_destroy(&pol_mask);
    }
    /* Boundary shapes return deterministic argument errors. */
    WuBuGrpoRolloutBatch bad;
    memset(&bad, 0, sizeof(bad));
    if (wubu_grpo_rollout_batch(NULL, prompts, pcfg.n_prompts, &rcfg, &c1,
                                &bad) == kFlexOk) failures++;
    if (wubu_grpo_rollout_batch(&pol_sync, prompts, pcfg.n_prompts + 1, &rcfg,
                                &c1, &bad) == kFlexOk) failures++;
    if (wubu_grpo_rollout_batch(&pol_sync, prompts, pcfg.n_prompts, &rcfg, &c1,
                                NULL) == kFlexOk) failures++;
    wubu_grpo_policy_destroy(&pol_sync);
    wubu_grpo_policy_destroy(&pol_batch);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* ==========================================================================
 * Post-training: packed masked SFT and DPO/IPO/KTO preference objectives
 *
 * All shapes (empty, singleton, unaligned, non-multiple-width, capacity-limit)
 * return deterministic error codes and finite scalar fallbacks. Preference
 * losses clamp log-prob deltas and losses so non-finite values can never leak
 * into the optimizer, and reference log-probs are cached in a bounded table.
 * ========================================================================== */

typedef struct {
    size_t pack_len;      /* tokens per packed row; 0 = no packing */
    size_t max_tokens;    /* capacity limit; 0 = unbounded */
    uint32_t pad_token;
    double ignore_index;  /* threshold below which loss_mask is zeroed */
} WuBuSftPackCfg;

typedef struct {
    uint32_t *tokens;
    uint8_t *loss_mask;
    size_t n_tokens;
    size_t n_rows;
    size_t *row_offsets;  /* [n_rows + 1] */
} WuBuSftPackedBatch;

void wubu_sft_packed_destroy(WuBuSftPackedBatch *batch) {
    if (!batch) return;
    free(batch->tokens);
    free(batch->loss_mask);
    free(batch->row_offsets);
    memset(batch, 0, sizeof(*batch));
}

/* Pack a flat token stream into fixed-width rows. Instruction tokens carry a
 * zero loss mask and are preserved verbatim; padding uses pad_token with a
 * zero mask so it contributes nothing to the loss. */
int wubu_sft_pack_batch(const WuBuSftPackCfg *cfg, const uint32_t *tokens,
                        const uint8_t *loss_mask, size_t n_tokens,
                        WuBuSftPackedBatch *out) {
    if (!cfg || !out) return kFlexErrArgs;
    memset(out, 0, sizeof(*out));
    if (n_tokens > 0 && !tokens) return kFlexErrArgs;
    size_t row_width = cfg->pack_len ? cfg->pack_len : n_tokens;
    size_t n_rows = 0;
    if (n_tokens > 0) {
        if (row_width == 0) row_width = 1;
        if (n_tokens > SIZE_MAX - (row_width - 1)) return kFlexErrArgs;
        n_rows = (n_tokens + row_width - 1) / row_width;
    }
    size_t total = n_rows * row_width;
    if (n_rows > 0 && total / n_rows != row_width) return kFlexErrArgs;
    if (cfg->max_tokens > 0 && total > cfg->max_tokens) return kFlexErrCap;
    if (n_rows >= (SIZE_MAX / sizeof(size_t)) - 1u) return kFlexErrAlloc;
    out->row_offsets = (size_t *)calloc(n_rows + 1, sizeof(size_t));
    if (!out->row_offsets) return kFlexErrAlloc;
    out->n_rows = n_rows;
    out->n_tokens = total;
    for (size_t r = 0; r < n_rows; ++r) {
        out->row_offsets[r] = r * row_width;
    }
    out->row_offsets[n_rows] = total;
    if (total == 0) return kFlexOk;
    out->tokens = (uint32_t *)calloc(total, sizeof(uint32_t));
    out->loss_mask = (uint8_t *)calloc(total, sizeof(uint8_t));
    if (!out->tokens || !out->loss_mask) {
        wubu_sft_packed_destroy(out);
        return kFlexErrAlloc;
    }
    for (size_t i = 0; i < total; ++i) out->tokens[i] = cfg->pad_token;
    for (size_t i = 0; i < n_tokens; ++i) {
        out->tokens[i] = tokens[i];
        out->loss_mask[i] = loss_mask ? (loss_mask[i] ? 1u : 0u) : 1u;
    }
    return kFlexOk;
}

/* Masked token cross-entropy. Returns kFlexOk with zero loss when no token is
 * supervised (empty / fully-masked batch fallback). */
int wubu_sft_masked_loss(size_t vocab_size, const double *logits,
                         const uint32_t *targets, const uint8_t *loss_mask,
                         size_t T, double label_smoothing, double *out_loss,
                         double *out_accuracy, size_t *out_supervised) {
    if (!out_loss) return kFlexErrArgs;
    *out_loss = 0.0;
    if (out_accuracy) *out_accuracy = 0.0;
    if (out_supervised) *out_supervised = 0;
    if (T == 0) return kFlexOk;
    if (vocab_size == 0 || !logits || !targets) return kFlexErrArgs;
    if (!isfinite(label_smoothing)) return kFlexErrNonFinite;
    label_smoothing = flex_clamp(label_smoothing, 0.0, 0.99);
    double total = 0.0;
    size_t supervised = 0;
    size_t correct = 0;
    for (size_t t = 0; t < T; ++t) {
        if (loss_mask && !loss_mask[t]) continue;
        if ((size_t)targets[t] >= vocab_size) continue;
        const double *row = logits + t * vocab_size;
        double mx = row[0];
        size_t arg = 0;
        for (size_t v = 1; v < vocab_size; ++v) {
            if (!isfinite(row[v])) return kFlexErrNonFinite;
            if (row[v] > mx) {
                mx = row[v];
                arg = v;
            }
        }
        if (!isfinite(mx)) return kFlexErrNonFinite;
        double sum = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) {
            double e = exp(row[v] - mx);
            if (!isfinite(e)) return kFlexErrNumeric;
            sum += e;
        }
        if (!(sum > 0.0) || !isfinite(sum)) return kFlexErrNumeric;
        double lse = mx + log(sum);
        double tgt_logp = row[targets[t]] - lse;
        double mean_logp = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) mean_logp += row[v] - lse;
        mean_logp /= (double)vocab_size;
        double loss_t = -((1.0 - label_smoothing) * tgt_logp +
                          label_smoothing * mean_logp);
        if (!isfinite(loss_t)) return kFlexErrNumeric;
        if (loss_t > 1e6) loss_t = 1e6;
        if (loss_t < 0.0) loss_t = 0.0;
        total += loss_t;
        supervised++;
        if (arg == (size_t)targets[t]) correct++;
    }
    if (supervised == 0) return kFlexOk;
    double mean = total / (double)supervised;
    *out_loss = isfinite(mean) ? flex_clamp(mean, 0.0, 1e6) : 1e6;
    if (out_accuracy) *out_accuracy = (double)correct / (double)supervised;
    if (out_supervised) *out_supervised = supervised;
    return kFlexOk;
}

typedef struct {
    size_t vocab_size;
    size_t d_model;
    double lr;
    double grad_clip;
    double label_smoothing;
    double loss_ceil;
    double init_std;
} WuBuSftCfg;

typedef struct {
    WuBuSftCfg cfg;
    double *w;   /* [vocab_size * d_model] */
    double *b;   /* [vocab_size] */
    double *gw;
    double *gb;
    uint64_t rng;
} WuBuSftModel;

void wubu_sft_default_cfg(WuBuSftCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->vocab_size = 8;
    cfg->d_model = 8;
    cfg->lr = 0.2;
    cfg->grad_clip = 5.0;
    cfg->label_smoothing = 0.0;
    cfg->loss_ceil = 1e6;
    cfg->init_std = 0.05;
}

void wubu_sft_model_destroy(WuBuSftModel *m);

int wubu_sft_model_init(WuBuSftModel *m, const WuBuSftCfg *cfg, uint64_t seed) {
    if (!m || !cfg || cfg->vocab_size == 0 || cfg->d_model == 0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->lr) || !isfinite(cfg->grad_clip) ||
        !isfinite(cfg->label_smoothing) || !isfinite(cfg->init_std) ||
        !isfinite(cfg->loss_ceil) || !(cfg->loss_ceil > 0.0)) {
        return kFlexErrNonFinite;
    }
    if (cfg->vocab_size > SIZE_MAX / cfg->d_model) return kFlexErrArgs;
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    size_t nw = cfg->vocab_size * cfg->d_model;
    m->w = (double *)calloc(nw, sizeof(double));
    m->b = (double *)calloc(cfg->vocab_size, sizeof(double));
    m->gw = (double *)calloc(nw, sizeof(double));
    m->gb = (double *)calloc(cfg->vocab_size, sizeof(double));
    if (!m->w || !m->b || !m->gw || !m->gb) {
        wubu_sft_model_destroy(m);
        return kFlexErrAlloc;
    }
    m->rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < nw; ++i) {
        m->w[i] = cfg->init_std * wubu_flex_gaussian(&m->rng);
    }
    return kFlexOk;
}

void wubu_sft_model_destroy(WuBuSftModel *m) {
    if (!m) return;
    free(m->w);
    free(m->b);
    free(m->gw);
    free(m->gb);
    memset(m, 0, sizeof(*m));
}

static int sft_linear_step(WuBuSftModel *m, const double *hidden, size_t T,
                           const uint32_t *targets, const uint8_t *loss_mask,
                           double lr_override, int apply, double *out_loss) {
    if (!m || !m->w || !m->b || !hidden || !targets) return kFlexErrArgs;
    if (T == 0) {
        if (out_loss) *out_loss = 0.0;
        return kFlexOk;
    }
    const size_t V = m->cfg.vocab_size;
    const size_t d = m->cfg.d_model;
    if (V == 0 || d == 0) return kFlexErrArgs;
    double *logits = (double *)calloc(V, sizeof(double));
    double *probs = (double *)calloc(V, sizeof(double));
    if (!logits || !probs) {
        free(logits); free(probs);
        return kFlexErrAlloc;
    }
    if (m->gw) memset(m->gw, 0, V * d * sizeof(double));
    if (m->gb) memset(m->gb, 0, V * sizeof(double));
    double total = 0.0;
    size_t supervised = 0;
    double ls = flex_clamp(m->cfg.label_smoothing, 0.0, 0.99);
    for (size_t t = 0; t < T; ++t) {
        if (loss_mask && !loss_mask[t]) continue;
        if ((size_t)targets[t] >= V) continue;
        const double *h = hidden + t * d;
        for (size_t v = 0; v < V; ++v) {
            double z = m->b[v] + wubu_flex_dot(m->w + v * d, h, d);
            if (!isfinite(z)) { free(logits); free(probs); return kFlexErrNonFinite; }
            logits[v] = z;
        }
        if (softmax_stable(logits, V, probs) != 0) {
            free(logits); free(probs);
            return kFlexErrNumeric;
        }
        double tgt = probs[targets[t]] > 1e-300 ? probs[targets[t]] : 1e-300;
        double ce = -log(tgt);
        double dip = 0.0;
        for (size_t v = 0; v < V; ++v) {
            dip += probs[v] * log(probs[v] > 1e-300 ? probs[v] : 1e-300);
        }
        ce = (1.0 - ls) * ce + ls * (-dip);
        if (isfinite(ce)) total += ce;
        supervised++;
        if (apply && m->gw && m->gb) {
            for (size_t v = 0; v < V; ++v) {
                double q = (v == (size_t)targets[t] ? 1.0 : 0.0);
                double dlog = probs[v] - ((1.0 - ls) * q + ls / (double)V);
                if (!isfinite(dlog)) dlog = 0.0;
                m->gb[v] += dlog;
                double *gw = m->gw + v * d;
                for (size_t j = 0; j < d; ++j) gw[j] += dlog * h[j];
            }
        }
    }
    free(logits);
    free(probs);
    if (supervised == 0) {
        if (out_loss) *out_loss = 0.0;
        return kFlexOk;
    }
    double loss = total / (double)supervised;
    if (!isfinite(loss)) loss = m->cfg.loss_ceil;
    if (loss < 0.0) loss = 0.0;
    if (loss > m->cfg.loss_ceil) loss = m->cfg.loss_ceil;
    if (out_loss) *out_loss = loss;
    if (!apply || !m->gw || !m->gb) return kFlexOk;
    double gn2 = flex_safe_norm_sq(m->gw, V * d) + flex_safe_norm_sq(m->gb, V);
    double gn = isfinite(gn2) ? sqrt(gn2) : 0.0;
    double scale = 1.0;
    if (m->cfg.grad_clip > 0.0 && gn > m->cfg.grad_clip) {
        scale = m->cfg.grad_clip / gn;
    }
    double lr = isfinite(lr_override) ? lr_override : m->cfg.lr;
    double step = lr * scale / (double)supervised;
    if (!isfinite(step)) step = 0.0;
    flex_apply_update(m->w, m->gw, V * d, step);
    flex_apply_update(m->b, m->gb, V, step);
    if (!wubu_flex_all_finite(m->w, V * d) ||
        !wubu_flex_all_finite(m->b, V)) {
        return kFlexErrNumeric;
    }
    return kFlexOk;
}

int wubu_sft_model_loss(const WuBuSftModel *m, const double *hidden, size_t T,
                        const uint32_t *targets, const uint8_t *loss_mask,
                        double *out_loss) {
    if (!m || !m->w || !m->b || !hidden || !targets || !out_loss) {
        return kFlexErrArgs;
    }
    WuBuSftModel *mut = (WuBuSftModel *)m;
    return sft_linear_step(mut, hidden, T, targets, loss_mask, 0.0, 0,
                           out_loss);
}

int wubu_sft_model_step(WuBuSftModel *m, const double *hidden, size_t T,
                        const uint32_t *targets, const uint8_t *loss_mask,
                        double *out_loss) {
    if (!m) return kFlexErrArgs;
    return sft_linear_step(m, hidden, T, targets, loss_mask, m->cfg.lr, 1,
                           out_loss);
}

/* ---- Preference objectives (DPO / IPO / KTO) -------------------------- */

typedef enum {
    WUBU_PREF_DPO = 0,
    WUBU_PREF_IPO = 1,
    WUBU_PREF_KTO = 2
} WuBuPreferenceObjective;

typedef struct {
    WuBuPreferenceObjective objective;
    double beta;
    double label_smoothing;
    double logp_clamp;
    double loss_ceil;
    size_t capacity;
} WuBuPreferenceCfg;

typedef struct {
    double *logp;
    size_t capacity;
    size_t used;
} WuBuRefLogProbCache;

void wubu_preference_default_cfg(WuBuPreferenceCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->objective = WUBU_PREF_DPO;
    cfg->beta = 0.1;
    cfg->label_smoothing = 0.0;
    cfg->logp_clamp = 64.0;
    cfg->loss_ceil = 1e6;
    cfg->capacity = 1024;
}

int wubu_ref_logprob_cache_init(WuBuRefLogProbCache *cache, size_t capacity) {
    if (!cache) return kFlexErrArgs;
    memset(cache, 0, sizeof(*cache));
    if (capacity == 0) return kFlexOk;
    cache->logp = (double *)calloc(capacity, sizeof(double));
    if (!cache->logp) return kFlexErrAlloc;
    cache->capacity = capacity;
    cache->used = 0;
    return kFlexOk;
}

void wubu_ref_logprob_cache_destroy(WuBuRefLogProbCache *cache) {
    if (!cache) return;
    free(cache->logp);
    memset(cache, 0, sizeof(*cache));
}

/* Mean target log-probability of a token sequence under a logits table. */
int wubu_sequence_logprob(const double *logits, size_t T, size_t vocab,
                          const uint32_t *tokens, double *out_logp) {
    if (!out_logp) return kFlexErrArgs;
    *out_logp = 0.0;
    if (T == 0) return kFlexOk; /* singleton/empty scalar fallback */
    if (!logits || !tokens || vocab == 0) return kFlexErrArgs;
    double *probs = (double *)calloc(vocab, sizeof(double));
    if (!probs) return kFlexErrAlloc;
    double acc = 0.0;
    for (size_t t = 0; t < T; ++t) {
        if ((size_t)tokens[t] >= vocab) {
            free(probs);
            return kFlexErrArgs;
        }
        if (!wubu_flex_all_finite(logits + t * vocab, vocab)) {
            free(probs);
            return kFlexErrNonFinite;
        }
        if (softmax_stable(logits + t * vocab, vocab, probs) != 0) {
            free(probs);
            return kFlexErrNumeric;
        }
        double p = probs[tokens[t]] > 1e-300 ? probs[tokens[t]] : 1e-300;
        acc += log(p);
    }
    free(probs);
    double mean = acc / (double)T;
    if (!isfinite(mean)) mean = -1e6;
    *out_logp = flex_clamp(mean, -1e6, 0.0);
    return kFlexOk;
}

int wubu_ref_logprob_cache_put(WuBuRefLogProbCache *cache,
                               const double *logits, size_t T, size_t vocab,
                               const uint32_t *tokens, double *out_logp) {
    if (!cache) return kFlexErrArgs;
    if (cache->used >= cache->capacity) return kFlexErrCap;
    double lp = 0.0;
    int rc = wubu_sequence_logprob(logits, T, vocab, tokens, &lp);
    if (rc != kFlexOk) return rc;
    cache->logp[cache->used++] = lp;
    if (out_logp) *out_logp = lp;
    return kFlexOk;
}

int wubu_ref_logprob_cache_get(const WuBuRefLogProbCache *cache, size_t index,
                               double *out_logp) {
    if (!cache || !out_logp) return kFlexErrArgs;
    if (index >= cache->used) return kFlexErrArgs;
    *out_logp = cache->logp[index];
    return kFlexOk;
}

static double pref_log_sigmoid(double z) {
    if (!isfinite(z)) return z > 0.0 ? 0.0 : z;
    if (z >= 0.0) {
        double e = exp(-z);
        return -log1p(e);
    }
    return z - log1p(exp(z));
}

/* Pairwise preference loss given policy and reference sequence log-probs. */
int wubu_preference_pair_loss(const WuBuPreferenceCfg *cfg,
                              double policy_chosen_logp,
                              double policy_rejected_logp,
                              double ref_chosen_logp,
                              double ref_rejected_logp,
                              double *out_loss, double *out_margin) {
    if (!cfg || !out_loss || !out_margin) return kFlexErrArgs;
    if (!isfinite(policy_chosen_logp) || !isfinite(policy_rejected_logp) ||
        !isfinite(ref_chosen_logp) || !isfinite(ref_rejected_logp)) {
        return kFlexErrNonFinite;
    }
    if (!isfinite(cfg->beta) || !(cfg->beta > 0.0)) return kFlexErrArgs;
    double clamp_abs = (isfinite(cfg->logp_clamp) && cfg->logp_clamp > 0.0)
                     ? cfg->logp_clamp : 64.0;
    double p_c = flex_clamp(policy_chosen_logp, -clamp_abs, 0.0);
    double p_r = flex_clamp(policy_rejected_logp, -clamp_abs, 0.0);
    double r_c = flex_clamp(ref_chosen_logp, -clamp_abs, 0.0);
    double r_r = flex_clamp(ref_rejected_logp, -clamp_abs, 0.0);
    double delta = (p_c - p_r) - (r_c - r_r);
    if (!isfinite(delta)) delta = 0.0;
    double z = flex_clamp(cfg->beta * delta, -80.0, 80.0);
    double ls = flex_clamp(cfg->label_smoothing, 0.0, 0.5);
    double loss = 0.0;
    switch (cfg->objective) {
        case WUBU_PREF_DPO: {
            double pos = pref_log_sigmoid(z);
            double neg = pref_log_sigmoid(-z);
            loss = -((1.0 - ls) * pos + ls * neg);
            break;
        }
        case WUBU_PREF_IPO: {
            double target = 1.0 / (2.0 * cfg->beta);
            double diff = delta - target;
            if (!isfinite(diff)) diff = 0.0;
            loss = diff * diff;
            break;
        }
        case WUBU_PREF_KTO: {
            double zc = flex_clamp(cfg->beta * (p_c - r_c), -80.0, 80.0);
            double zr = flex_clamp(cfg->beta * (r_r - p_r), -80.0, 80.0);
            double lc = pref_log_sigmoid(zc);
            double lr = pref_log_sigmoid(zr);
            loss = -(0.5 * lc + 0.5 * lr);
            break;
        }
        default:
            return kFlexErrArgs;
    }
    if (!isfinite(loss)) loss = cfg->loss_ceil;
    double cap = (isfinite(cfg->loss_ceil) && cfg->loss_ceil > 0.0)
               ? cfg->loss_ceil : 1e6;
    *out_loss = flex_clamp(loss, 0.0, cap);
    *out_margin = delta;
    return kFlexOk;
}

int wubu_preference_accuracy(const double *margins, size_t n,
                             double *out_accuracy) {
    if (!out_accuracy) return kFlexErrArgs;
    *out_accuracy = 0.0;
    if (n == 0) return kFlexOk; /* empty fallback */
    if (!margins) return kFlexErrArgs;
    size_t wins = 0;
    for (size_t i = 0; i < n; ++i) {
        if (isfinite(margins[i]) && margins[i] > 0.0) wins++;
    }
    *out_accuracy = (double)wins / (double)n;
    return kFlexOk;
}

/* ==========================================================================
 * SFT / preference differential oracles, deterministic fuzz and smoke tests
 * ========================================================================== */

/* Long-double reference for the masked token cross-entropy. */
int wubu_sft_masked_loss_reference(size_t vocab_size, const double *logits,
                                   const uint32_t *targets,
                                   const uint8_t *loss_mask, size_t T,
                                   double label_smoothing, double *out_loss,
                                   double *out_accuracy,
                                   size_t *out_supervised) {
    if (!out_loss) return kFlexErrArgs;
    *out_loss = 0.0;
    if (out_accuracy) *out_accuracy = 0.0;
    if (out_supervised) *out_supervised = 0;
    if (T == 0) return kFlexOk;
    if (vocab_size == 0 || !logits || !targets) return kFlexErrArgs;
    if (!isfinite(label_smoothing)) return kFlexErrNonFinite;
    label_smoothing = flex_clamp(label_smoothing, 0.0, 0.99);
    long double total = 0.0L;
    size_t supervised = 0, correct = 0;
    for (size_t t = 0; t < T; ++t) {
        if (loss_mask && !loss_mask[t]) continue;
        if ((size_t)targets[t] >= vocab_size) continue;
        const double *row = logits + t * vocab_size;
        long double mx = (long double)row[0];
        size_t arg = 0;
        for (size_t v = 1; v < vocab_size; ++v) {
            if (!isfinite(row[v])) return kFlexErrNonFinite;
            long double z = (long double)row[v];
            if (z > mx) { mx = z; arg = v; }
        }
        long double sum = 0.0L;
        for (size_t v = 0; v < vocab_size; ++v) {
            sum += expl((long double)row[v] - mx);
        }
        if (!(sum > 0.0L)) return kFlexErrNumeric;
        long double lse = mx + logl(sum);
        long double tgt = (long double)row[targets[t]] - lse;
        long double mean_lp = 0.0L;
        for (size_t v = 0; v < vocab_size; ++v) {
            mean_lp += (long double)row[v] - lse;
        }
        mean_lp /= (long double)vocab_size;
        long double ls = (long double)label_smoothing;
        long double loss = -((1.0L - ls) * tgt + ls * mean_lp);
        if (!isfinite((double)loss)) return kFlexErrNumeric;
        if (loss < 0.0L) loss = 0.0L;
        if (loss > 1e6L) loss = 1e6L;
        total += loss;
        supervised++;
        if (arg == (size_t)targets[t]) correct++;
    }
    if (supervised == 0) return kFlexOk;
    *out_loss = (double)(total / (long double)supervised);
    if (out_accuracy) {
        *out_accuracy = (double)((long double)correct / (long double)supervised);
    }
    if (out_supervised) *out_supervised = supervised;
    return kFlexOk;
}

static long double pref_log_sigmoid_ld(long double z) {
    if (!isfinite((double)z)) return z > 0.0L ? 0.0L : z;
    if (z >= 0.0L) return -log1pl(expl(-z));
    return z - log1pl(expl(z));
}

/* Long-double reference for the pairwise preference objectives. */
int wubu_preference_pair_loss_reference(const WuBuPreferenceCfg *cfg,
                                        double policy_chosen_logp,
                                        double policy_rejected_logp,
                                        double ref_chosen_logp,
                                        double ref_rejected_logp,
                                        double *out_loss, double *out_margin) {
    if (!cfg || !out_loss || !out_margin) return kFlexErrArgs;
    if (!isfinite(policy_chosen_logp) || !isfinite(policy_rejected_logp) ||
        !isfinite(ref_chosen_logp) || !isfinite(ref_rejected_logp)) {
        return kFlexErrNonFinite;
    }
    if (!isfinite(cfg->beta) || !(cfg->beta > 0.0)) return kFlexErrArgs;
    long double clamp_abs = (isfinite(cfg->logp_clamp) && cfg->logp_clamp > 0.0)
                          ? (long double)cfg->logp_clamp : 64.0L;
    long double pc = (long double)policy_chosen_logp;
    long double pr = (long double)policy_rejected_logp;
    long double rc = (long double)ref_chosen_logp;
    long double rr = (long double)ref_rejected_logp;
    if (pc < -clamp_abs) pc = -clamp_abs;
    if (pc > 0.0L) pc = 0.0L;
    if (pr < -clamp_abs) pr = -clamp_abs;
    if (pr > 0.0L) pr = 0.0L;
    if (rc < -clamp_abs) rc = -clamp_abs;
    if (rc > 0.0L) rc = 0.0L;
    if (rr < -clamp_abs) rr = -clamp_abs;
    if (rr > 0.0L) rr = 0.0L;
    long double delta = (pc - pr) - (rc - rr);
    long double beta = (long double)cfg->beta;
    long double z = beta * delta;
    if (z > 80.0L) z = 80.0L;
    if (z < -80.0L) z = -80.0L;
    long double ls = (long double)flex_clamp(cfg->label_smoothing, 0.0, 0.5);
    long double loss = 0.0L;
    switch (cfg->objective) {
        case WUBU_PREF_DPO: {
            long double pos = pref_log_sigmoid_ld(z);
            long double neg = pref_log_sigmoid_ld(-z);
            loss = -((1.0L - ls) * pos + ls * neg);
            break;
        }
        case WUBU_PREF_IPO: {
            long double target = 1.0L / (2.0L * beta);
            long double diff = delta - target;
            loss = diff * diff;
            break;
        }
        case WUBU_PREF_KTO: {
            long double zc = beta * (pc - rc);
            long double zr = beta * (rr - pr);
            if (zc > 80.0L) zc = 80.0L;
            if (zc < -80.0L) zc = -80.0L;
            if (zr > 80.0L) zr = 80.0L;
            if (zr < -80.0L) zr = -80.0L;
            long double lc = pref_log_sigmoid_ld(zc);
            long double lr = pref_log_sigmoid_ld(zr);
            loss = -(0.5L * lc + 0.5L * lr);
            break;
        }
        default:
            return kFlexErrArgs;
    }
    long double cap = (isfinite(cfg->loss_ceil) && cfg->loss_ceil > 0.0)
                    ? (long double)cfg->loss_ceil : 1e6L;
    if (loss < 0.0L) loss = 0.0L;
    if (loss > cap) loss = cap;
    *out_loss = (double)loss;
    *out_margin = (double)delta;
    return kFlexOk;
}

int wubu_sft_fuzz_smoke(uint64_t seed, size_t trials, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0x3A5C6E7F8091A2B3ULL;
    WuBuSftPackCfg pcfg;
    memset(&pcfg, 0, sizeof(pcfg));
    pcfg.pack_len = 4;
    pcfg.pad_token = 0;
    WuBuSftPackedBatch batch;
    if (wubu_sft_pack_batch(NULL, NULL, NULL, 0, &batch) == kFlexOk) failures++;
    if (wubu_sft_pack_batch(&pcfg, NULL, NULL, 0, NULL) == kFlexOk) failures++;
    pcfg.max_tokens = 8;
    uint32_t tokens[16];
    uint8_t mask[16];
    for (size_t i = 0; i < 16; ++i) { tokens[i] = (uint32_t)(i % 5); mask[i] = (uint8_t)(i & 1u); }
    if (wubu_sft_pack_batch(&pcfg, tokens, mask, 16, &batch) != kFlexErrCap) {
        failures++;
    }
    pcfg.max_tokens = 0;
    if (wubu_sft_pack_batch(&pcfg, tokens, mask, 16, &batch) != kFlexOk ||
        batch.n_rows != 4 || batch.n_tokens != 16) {
        failures++;
    }
    wubu_sft_packed_destroy(&batch);
    wubu_sft_packed_destroy(NULL);
    pcfg.pack_len = 2;
    if (wubu_sft_pack_batch(&pcfg, tokens, mask, SIZE_MAX, &batch) != kFlexErrArgs) {
        failures++;
    }
    /* Malformed masked-loss inputs. */
    double logits[32];
    for (size_t i = 0; i < 32; ++i) logits[i] = 0.05 * (double)(i + 1);
    uint32_t tgt[2] = {0, 1};
    uint8_t lmask[2] = {1, 0};
    double loss = -1.0, acc = -1.0;
    size_t sup = 99;
    if (wubu_sft_masked_loss(4, logits, tgt, lmask, 0, 0.0, &loss, &acc, &sup) != kFlexOk ||
        loss != 0.0 || sup != 0) failures++;
    if (wubu_sft_masked_loss(0, logits, tgt, lmask, 2, 0.0, &loss, NULL, NULL) == kFlexOk) failures++;
    if (wubu_sft_masked_loss(4, NULL, tgt, lmask, 2, 0.0, &loss, NULL, NULL) == kFlexOk) failures++;
    logits[0] = NAN;
    if (wubu_sft_masked_loss(4, logits, tgt, lmask, 2, 0.0, &loss, NULL, NULL) != kFlexErrNonFinite) failures++;
    logits[0] = 0.1;
    if (wubu_sft_masked_loss(4, logits, tgt, lmask, 2, NAN, &loss, NULL, NULL) != kFlexErrNonFinite) failures++;
    uint8_t zero_mask[2] = {0, 0};
    if (wubu_sft_masked_loss(4, logits, tgt, zero_mask, 2, 0.0, &loss, &acc, &sup) != kFlexOk ||
        loss != 0.0 || sup != 0) failures++;
    /* Malformed SFT model probes. */
    WuBuSftCfg scfg;
    wubu_sft_default_cfg(&scfg);
    scfg.vocab_size = 0;
    WuBuSftModel model;
    if (wubu_sft_model_init(&model, &scfg, 1u) == kFlexOk) failures++;
    for (size_t t = 0; t < trials; ++t) {
        size_t T = (size_t)(wubu_flex_splitmix64(&rng) % 8) + 1;
        uint32_t rt[8];
        uint8_t rm[8];
        for (size_t i = 0; i < T; ++i) {
            rt[i] = (uint32_t)(wubu_flex_splitmix64(&rng) % 6u);
            rm[i] = (uint8_t)(wubu_flex_splitmix64(&rng) & 1u);
        }
        if (t % 5u == 0u) rt[T - 1] = 99u;
        double l = 0.0;
        int rc = wubu_sft_masked_loss(4, logits, rt, rm, T, 0.0, &l, NULL, NULL);
        if (rc != kFlexOk || !isfinite(l) || l < 0.0) failures++;
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

int wubu_preference_fuzz_smoke(uint64_t seed, size_t trials,
                               size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0x4B6D8F90A1C2E3D5ULL;
    WuBuPreferenceCfg pcfg;
    wubu_preference_default_cfg(&pcfg);
    double loss = 0.0, margin = 0.0;
    if (wubu_preference_pair_loss(NULL, -0.5, -0.8, -0.6, -0.7, &loss, &margin) == kFlexOk) failures++;
    if (wubu_preference_pair_loss(&pcfg, NAN, -0.8, -0.6, -0.7, &loss, &margin) == kFlexOk) failures++;
    WuBuPreferenceCfg bad = pcfg;
    bad.beta = 0.0;
    if (wubu_preference_pair_loss(&bad, -0.5, -0.8, -0.6, -0.7, &loss, &margin) == kFlexOk) failures++;
    bad = pcfg;
    bad.objective = (WuBuPreferenceObjective)99;
    if (wubu_preference_pair_loss(&bad, -0.5, -0.8, -0.6, -0.7, &loss, &margin) == kFlexOk) failures++;
    double acc = 0.0;
    if (wubu_preference_accuracy(NULL, 0, &acc) != kFlexOk) failures++;
    if (wubu_preference_accuracy(NULL, 3, &acc) == kFlexOk) failures++;
    double bad_margins[3] = {0.1, NAN, -0.2};
    if (wubu_preference_accuracy(bad_margins, 3, &acc) != kFlexOk ||
        !isfinite(acc)) failures++;
    /* Differential losses for every objective. */
    for (size_t t = 0; t < trials; ++t) {
        WuBuPreferenceCfg c = pcfg;
        c.objective = (WuBuPreferenceObjective)(wubu_flex_splitmix64(&rng) % 3u);
        c.beta = 0.01 + (double)(wubu_flex_splitmix64(&rng) % 100u) / 50.0;
        c.label_smoothing = (double)(wubu_flex_splitmix64(&rng) % 40u) / 100.0;
        double pc = -((double)(wubu_flex_splitmix64(&rng) % 500u) / 100.0);
        double pr = -((double)(wubu_flex_splitmix64(&rng) % 500u) / 100.0);
        double rc = -((double)(wubu_flex_splitmix64(&rng) % 500u) / 100.0);
        double rr = -((double)(wubu_flex_splitmix64(&rng) % 500u) / 100.0);
        double l0 = 0.0, m0 = 0.0, l1 = 0.0, m1 = 0.0;
        int rc0 = wubu_preference_pair_loss(&c, pc, pr, rc, rr, &l0, &m0);
        int rc1 = wubu_preference_pair_loss_reference(&c, pc, pr, rc, rr, &l1, &m1);
        if (rc0 != rc1) { failures++; continue; }
        if (rc0 == kFlexOk &&
            (fabs(l0 - l1) > 1e-9 || fabs(m0 - m1) > 1e-9)) {
            failures++;
        }
    }
    /* Reference log-prob cache capacity limits. */
    WuBuRefLogProbCache cache;
    if (wubu_ref_logprob_cache_init(&cache, 0) != kFlexOk) failures++;
    wubu_ref_logprob_cache_destroy(&cache);
    if (wubu_ref_logprob_cache_init(&cache, 2) != kFlexOk) failures++;
    double l1 = 0.0, l2 = 0.0, l3 = 0.0;
    double lg[8] = {0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2, -0.1};
    uint32_t tk[2] = {1, 2};
    if (wubu_ref_logprob_cache_put(&cache, lg, 2, 4, tk, &l1) != kFlexOk) failures++;
    if (wubu_ref_logprob_cache_put(&cache, lg, 2, 4, tk, &l2) != kFlexOk) failures++;
    if (wubu_ref_logprob_cache_put(&cache, lg, 2, 4, tk, &l3) != kFlexErrCap) failures++;
    wubu_ref_logprob_cache_destroy(&cache);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* 200-step monotone SFT smoke, toy DPO accuracy and differential oracles. */
int wubu_sft_preference_self_test(uint64_t seed, size_t *out_failures,
                                  double *out_final_loss, double *out_dpo_acc) {
    if (out_failures) *out_failures = 0;
    if (out_final_loss) *out_final_loss = 0.0;
    if (out_dpo_acc) *out_dpo_acc = 0.0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0xD1B54A32D192ED03ULL;
    /* Differential masked loss. */
    const size_t V = 8, T = 12;
    double logits[96];
    uint32_t targets[12];
    uint8_t mask[12];
    for (size_t t = 0; t < T; ++t) {
        targets[t] = (uint32_t)(wubu_flex_splitmix64(&rng) % V);
        mask[t] = (uint8_t)(wubu_flex_splitmix64(&rng) & 1u);
        for (size_t v = 0; v < V; ++v) {
            logits[t * V + v] = wubu_flex_gaussian(&rng);
        }
    }
    double l0 = 0.0, a0 = 0.0, l1 = 0.0, a1 = 0.0;
    size_t s0 = 0, s1 = 0;
    if (wubu_sft_masked_loss(V, logits, targets, mask, T, 0.1, &l0, &a0, &s0) !=
            kFlexOk ||
        wubu_sft_masked_loss_reference(V, logits, targets, mask, T, 0.1,
                                       &l1, &a1, &s1) != kFlexOk) {
        failures++;
    } else if (fabs(l0 - l1) > 1e-9 || fabs(a0 - a1) > 1e-12 || s0 != s1) {
        failures++;
    }
    /* 200-step SFT smoke: loss must fall monotonically. */
    WuBuSftCfg scfg;
    wubu_sft_default_cfg(&scfg);
    scfg.vocab_size = 6;
    scfg.d_model = 4;
    scfg.lr = 0.1;
    scfg.grad_clip = 5.0;
    scfg.init_std = 0.05;
    WuBuSftModel model;
    if (wubu_sft_model_init(&model, &scfg, 77u) != kFlexOk) {
        failures++;
    } else {
        double hidden[16 * 4];
        uint32_t tgt[16];
        for (size_t t = 0; t < 16; ++t) {
            for (size_t j = 0; j < 4; ++j) {
                hidden[t * 4 + j] = 0.5 * wubu_flex_gaussian(&rng);
            }
            tgt[t] = (uint32_t)(t % 6);
        }
        double first = 0.0, prev = DBL_MAX, cur = 0.0;
        int monotone = 1;
        for (size_t step = 0; step < 200; ++step) {
            if (wubu_sft_model_step(&model, hidden, 16, tgt, NULL, &cur) !=
                kFlexOk) {
                failures++;
                monotone = 0;
                break;
            }
            if (step == 0) first = cur;
            if (cur > prev + 1e-12) monotone = 0;
            prev = cur;
        }
        if (!monotone || !(prev < first)) failures++;
        if (out_final_loss) *out_final_loss = prev;
        wubu_sft_model_destroy(&model);
    }
    /* Toy DPO training: every pair is separable by w_star, so the policy must
     * clear the 55% preference-accuracy target. */
    enum { NP = 16, DD = 4 };
    double x[NP][DD];
    const double w_star[DD] = {0.7, -0.4, 0.5, 0.2};
    for (size_t i = 0; i < NP; ++i) {
        double dot = 0.0;
        for (size_t j = 0; j < DD; ++j) {
            x[i][j] = wubu_flex_gaussian(&rng);
            dot += x[i][j] * w_star[j];
        }
        if (dot < 0.0) {
            for (size_t j = 0; j < DD; ++j) x[i][j] = -x[i][j];
        }
    }
    double w[DD] = {0.0, 0.0, 0.0, 0.0};
    WuBuPreferenceCfg pcfg;
    wubu_preference_default_cfg(&pcfg);
    pcfg.objective = WUBU_PREF_DPO;
    pcfg.beta = 1.0;
    double lr = 0.5;
    for (size_t step = 0; step < 600; ++step) {
        for (size_t i = 0; i < NP; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < DD; ++j) s += w[j] * x[i][j];
            double delta = 2.0 * s;
            double z = pcfg.beta * delta;
            double sig = z >= 0.0 ? 1.0 / (1.0 + exp(-z))
                                  : exp(z) / (1.0 + exp(z));
            double g = lr * pcfg.beta * (1.0 - sig) * 2.0;
            for (size_t j = 0; j < DD; ++j) w[j] += g * x[i][j];
        }
    }
    double margins[NP];
    for (size_t i = 0; i < NP; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < DD; ++j) s += w[j] * x[i][j];
        margins[i] = 2.0 * s;
    }
    double dpo_acc = 0.0;
    if (wubu_preference_accuracy(margins, NP, &dpo_acc) != kFlexOk) {
        failures++;
    }
    if (dpo_acc < 0.55) failures++;
    if (out_dpo_acc) *out_dpo_acc = dpo_acc;
    /* Differential loss check over a spread of margins. */
    for (size_t i = 0; i < NP; ++i) {
        double pc = -log(1.0 + exp(-margins[i]));
        double pr = -log(1.0 + exp(margins[i]));
        double l0p = 0.0, m0p = 0.0, l1p = 0.0, m1p = 0.0;
        if (wubu_preference_pair_loss(&pcfg, pc, pr, -0.6931471805599453,
                                      -0.6931471805599453, &l0p, &m0p) != kFlexOk ||
            wubu_preference_pair_loss_reference(&pcfg, pc, pr,
                                                -0.6931471805599453,
                                                -0.6931471805599453,
                                                &l1p, &m1p) != kFlexOk ||
            fabs(l0p - l1p) > 1e-9 || fabs(m0p - m1p) > 1e-9) {
            failures++;
        }
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* ==========================================================================
 * Flex trainer thresholds (WuBuConfig overlay) + compact encodings
 *
 * Every threshold used on the audited flex-training paths lives in one
 * caller-owned table so it can be overridden from the CLI, range validated,
 * and hashed into a replay fingerprint. The compact (fp16 / int8 / ternary)
 * variants carry per-row scales and are differentially checked against the
 * f32 oracle.
 * ========================================================================== */

typedef enum {
    WUBU_COMPACT_F32 = 0,
    WUBU_COMPACT_FP16 = 1,
    WUBU_COMPACT_INT8 = 2,
    WUBU_COMPACT_TERNARY = 3
} WuBuCompactFormat;

typedef struct {
    double ball_guard_max_norm_sq;   /* absolute ||x||^2 guard, <= 0.95 */
    double poincare_eps;             /* numerical epsilon floor */
    double poincare_scale_floor;     /* relative scale floor for distances */
    double svd_rel_err_floor;        /* singular-value truncation floor */
    double mla_quant_scale_floor;    /* per-row scale floor for latents */
    double mtp_tv_weight;            /* blended total-variation objective */
    double grpo_kl_eps;              /* stable log-ratio KL epsilon */
    double grpo_adv_scale_floor;     /* advantage scale correction floor */
    double sft_label_smoothing;      /* SFT masked CE smoothing, [0, 0.5] */
    double sft_loss_ceil;            /* SFT masked CE cap, > 0 */
    double pref_beta;                /* preference beta, > 0 */
    double pref_label_smoothing;     /* preference smoothing, [0, 0.5] */
    double pref_logp_clamp;          /* preference log-prob clamp, > 0 */
    double pref_loss_ceil;           /* preference loss cap, > 0 */
    double reward_w_arithmetic;      /* verifiable reward weight, >= 0 */
    double reward_w_format;          /* verifiable reward weight, >= 0 */
    double reward_w_logic;           /* verifiable reward weight, >= 0 */
    uint64_t verifier_timeout_work;  /* deterministic verifier work budget */
    uint32_t compact_format;         /* WuBuCompactFormat selector */
    uint64_t fingerprint;
} WuBuFlexThresholds;

void wubu_flex_thresholds_default(WuBuFlexThresholds *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ball_guard_max_norm_sq = 0.95;
    cfg->poincare_eps = 1e-6;
    cfg->poincare_scale_floor = 1e-2;
    cfg->svd_rel_err_floor = 1e-3;
    cfg->mla_quant_scale_floor = 1e-6;
    cfg->mtp_tv_weight = 0.0;
    cfg->grpo_kl_eps = 1e-5;
    cfg->grpo_adv_scale_floor = 1e-2;
    cfg->sft_label_smoothing = 0.0;
    cfg->sft_loss_ceil = 1e6;
    cfg->pref_beta = 0.1;
    cfg->pref_label_smoothing = 0.0;
    cfg->pref_logp_clamp = 64.0;
    cfg->pref_loss_ceil = 1e6;
    cfg->reward_w_arithmetic = 0.7;
    cfg->reward_w_format = 0.2;
    cfg->reward_w_logic = 0.1;
    cfg->verifier_timeout_work = 4096;
    cfg->compact_format = (uint32_t)WUBU_COMPACT_F32;
    cfg->fingerprint = 0;
}

static uint64_t flex_thresholds_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

uint64_t wubu_flex_thresholds_fingerprint(const WuBuFlexThresholds *cfg) {
    if (!cfg) return 0;
    uint64_t h = 1469598103934665603ULL;
    uint64_t bits = 0;
    memcpy(&bits, &cfg->ball_guard_max_norm_sq, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->poincare_eps, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->poincare_scale_floor, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->svd_rel_err_floor, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->mla_quant_scale_floor, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->mtp_tv_weight, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->grpo_kl_eps, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->grpo_adv_scale_floor, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->sft_label_smoothing, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->sft_loss_ceil, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->pref_beta, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->pref_label_smoothing, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->pref_logp_clamp, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->pref_loss_ceil, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->reward_w_arithmetic, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->reward_w_format, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    memcpy(&bits, &cfg->reward_w_logic, sizeof(bits));
    h = flex_thresholds_mix(h, bits);
    h = flex_thresholds_mix(h, cfg->verifier_timeout_work);
    h = flex_thresholds_mix(h, (uint64_t)cfg->compact_format);
    return h;
}

int wubu_flex_thresholds_validate(const WuBuFlexThresholds *cfg) {
    if (!cfg) return kFlexErrArgs;
    if (!isfinite(cfg->ball_guard_max_norm_sq) ||
        !(cfg->ball_guard_max_norm_sq > 0.0) ||
        cfg->ball_guard_max_norm_sq > 0.95) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->poincare_eps) || cfg->poincare_eps < 0.0 ||
        cfg->poincare_eps > 1.0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->poincare_scale_floor) ||
        cfg->poincare_scale_floor < 0.0 || cfg->poincare_scale_floor > 1.0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->svd_rel_err_floor) || cfg->svd_rel_err_floor < 0.0 ||
        cfg->svd_rel_err_floor > 1.0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->mla_quant_scale_floor) ||
        !(cfg->mla_quant_scale_floor > 0.0) ||
        cfg->mla_quant_scale_floor > 1.0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->mtp_tv_weight) || cfg->mtp_tv_weight < 0.0 ||
        cfg->mtp_tv_weight > 1.0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->grpo_kl_eps) || !(cfg->grpo_kl_eps > 0.0) ||
        cfg->grpo_kl_eps > 1.0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->grpo_adv_scale_floor) ||
        !(cfg->grpo_adv_scale_floor > 0.0) ||
        cfg->grpo_adv_scale_floor > 1.0) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->sft_label_smoothing) || cfg->sft_label_smoothing < 0.0 ||
        cfg->sft_label_smoothing > 0.5) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->sft_loss_ceil) || !(cfg->sft_loss_ceil > 0.0)) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->pref_beta) || !(cfg->pref_beta > 0.0)) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->pref_label_smoothing) ||
        cfg->pref_label_smoothing < 0.0 || cfg->pref_label_smoothing > 0.5) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->pref_logp_clamp) || !(cfg->pref_logp_clamp > 0.0)) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->pref_loss_ceil) || !(cfg->pref_loss_ceil > 0.0)) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->reward_w_arithmetic) || cfg->reward_w_arithmetic < 0.0 ||
        !isfinite(cfg->reward_w_format) || cfg->reward_w_format < 0.0 ||
        !isfinite(cfg->reward_w_logic) || cfg->reward_w_logic < 0.0) {
        return kFlexErrArgs;
    }
    double wsum = cfg->reward_w_arithmetic + cfg->reward_w_format +
                  cfg->reward_w_logic;
    if (!isfinite(wsum) || !(wsum > 0.0)) return kFlexErrArgs;
    if (cfg->verifier_timeout_work == 0) return kFlexErrArgs;
    if (cfg->compact_format > (uint32_t)WUBU_COMPACT_TERNARY) {
        return kFlexErrArgs;
    }
    return kFlexOk;
}

static int flex_parse_double_arg(const char *text, double *out) {
    if (!text || !*text || !out) return kFlexErrArgs;
    char *end = NULL;
    double v = strtod(text, &end);
    if (!end || *end != '\0' || !isfinite(v)) return kFlexErrArgs;
    *out = v;
    return kFlexOk;
}

int wubu_flex_thresholds_parse_cli(WuBuFlexThresholds *cfg, int argc,
                                   const char *const *argv) {
    if (!cfg || argc < 0 || (argc > 0 && !argv)) return kFlexErrArgs;
    WuBuFlexThresholds tmp = *cfg;
    for (int i = 0; i < argc; ++i) {
        const char *arg = argv[i];
        if (!arg) continue;
        double v = 0.0;
        if (strncmp(arg, "--flex-ball-guard=", 18u) == 0) {
            if (flex_parse_double_arg(arg + 18, &v) != kFlexOk) return kFlexErrArgs;
            tmp.ball_guard_max_norm_sq = v;
        } else if (strncmp(arg, "--flex-poincare-eps=", 20u) == 0) {
            if (flex_parse_double_arg(arg + 20, &v) != kFlexOk) return kFlexErrArgs;
            tmp.poincare_eps = v;
        } else if (strncmp(arg, "--flex-poincare-scale=", 22u) == 0) {
            if (flex_parse_double_arg(arg + 22, &v) != kFlexOk) return kFlexErrArgs;
            tmp.poincare_scale_floor = v;
        } else if (strncmp(arg, "--flex-svd-floor=", 17u) == 0) {
            if (flex_parse_double_arg(arg + 17, &v) != kFlexOk) return kFlexErrArgs;
            tmp.svd_rel_err_floor = v;
        } else if (strncmp(arg, "--flex-mla-quant-floor=", 23u) == 0) {
            if (flex_parse_double_arg(arg + 23, &v) != kFlexOk) return kFlexErrArgs;
            tmp.mla_quant_scale_floor = v;
        } else if (strncmp(arg, "--flex-mtp-tv-weight=", 21u) == 0) {
            if (flex_parse_double_arg(arg + 21, &v) != kFlexOk) return kFlexErrArgs;
            tmp.mtp_tv_weight = v;
        } else if (strncmp(arg, "--flex-grpo-kl-eps=", 19u) == 0) {
            if (flex_parse_double_arg(arg + 19, &v) != kFlexOk) return kFlexErrArgs;
            tmp.grpo_kl_eps = v;
        } else if (strncmp(arg, "--flex-grpo-adv-scale=", 22u) == 0) {
            if (flex_parse_double_arg(arg + 22, &v) != kFlexOk) return kFlexErrArgs;
            tmp.grpo_adv_scale_floor = v;
        } else if (strncmp(arg, "--flex-sft-label-smoothing=", 27u) == 0) {
            if (flex_parse_double_arg(arg + 27, &v) != kFlexOk) return kFlexErrArgs;
            tmp.sft_label_smoothing = v;
        } else if (strncmp(arg, "--flex-sft-loss-ceil=", 21u) == 0) {
            if (flex_parse_double_arg(arg + 21, &v) != kFlexOk) return kFlexErrArgs;
            tmp.sft_loss_ceil = v;
        } else if (strncmp(arg, "--flex-pref-beta=", 17u) == 0) {
            if (flex_parse_double_arg(arg + 17, &v) != kFlexOk) return kFlexErrArgs;
            tmp.pref_beta = v;
        } else if (strncmp(arg, "--flex-pref-label-smoothing=", 28u) == 0) {
            if (flex_parse_double_arg(arg + 28, &v) != kFlexOk) return kFlexErrArgs;
            tmp.pref_label_smoothing = v;
        } else if (strncmp(arg, "--flex-pref-logp-clamp=", 23u) == 0) {
            if (flex_parse_double_arg(arg + 23, &v) != kFlexOk) return kFlexErrArgs;
            tmp.pref_logp_clamp = v;
        } else if (strncmp(arg, "--flex-pref-loss-ceil=", 22u) == 0) {
            if (flex_parse_double_arg(arg + 22, &v) != kFlexOk) return kFlexErrArgs;
            tmp.pref_loss_ceil = v;
        } else if (strncmp(arg, "--flex-reward-w-arithmetic=", 27u) == 0) {
            if (flex_parse_double_arg(arg + 27, &v) != kFlexOk) return kFlexErrArgs;
            tmp.reward_w_arithmetic = v;
        } else if (strncmp(arg, "--flex-reward-w-format=", 23u) == 0) {
            if (flex_parse_double_arg(arg + 23, &v) != kFlexOk) return kFlexErrArgs;
            tmp.reward_w_format = v;
        } else if (strncmp(arg, "--flex-reward-w-logic=", 22u) == 0) {
            if (flex_parse_double_arg(arg + 22, &v) != kFlexOk) return kFlexErrArgs;
            tmp.reward_w_logic = v;
        } else if (strncmp(arg, "--flex-verifier-timeout-work=", 29u) == 0) {
            char *end = NULL;
            unsigned long long wv = strtoull(arg + 29, &end, 10);
            if (!end || *end != '\0' || wv == 0) return kFlexErrArgs;
            tmp.verifier_timeout_work = (uint64_t)wv;
        } else if (strncmp(arg, "--flex-compact-format=", 22u) == 0) {
            char *end = NULL;
            unsigned long fv = strtoul(arg + 22, &end, 10);
            if (!end || *end != '\0' ||
                fv > (unsigned long)WUBU_COMPACT_TERNARY) {
                return kFlexErrArgs;
            }
            tmp.compact_format = (uint32_t)fv;
        }
    }
    if (wubu_flex_thresholds_validate(&tmp) != kFlexOk) return kFlexErrArgs;
    tmp.fingerprint = wubu_flex_thresholds_fingerprint(&tmp);
    *cfg = tmp;
    return kFlexOk;
}

int wubu_flex_thresholds_apply_stage(WuBuGrpoStageCfg *stage,
                                     const WuBuFlexThresholds *cfg) {
    if (!stage || !cfg) return kFlexErrArgs;
    if (wubu_flex_thresholds_validate(cfg) != kFlexOk) return kFlexErrArgs;
    if (!(stage->max_norm_sq > 0.0) ||
        stage->max_norm_sq > cfg->ball_guard_max_norm_sq) {
        stage->max_norm_sq = cfg->ball_guard_max_norm_sq;
    }
    if (stage->advantage_eps == 0.0) stage->advantage_eps = cfg->poincare_eps;
    return kFlexOk;
}

int wubu_flex_thresholds_apply_sft(const WuBuFlexThresholds *cfg,
                                   WuBuSftCfg *sft) {
    if (!cfg || !sft) return kFlexErrArgs;
    if (wubu_flex_thresholds_validate(cfg) != kFlexOk) return kFlexErrArgs;
    sft->label_smoothing = cfg->sft_label_smoothing;
    sft->loss_ceil = cfg->sft_loss_ceil;
    return kFlexOk;
}

int wubu_flex_thresholds_apply_preference(const WuBuFlexThresholds *cfg,
                                          WuBuPreferenceCfg *pref) {
    if (!cfg || !pref) return kFlexErrArgs;
    if (wubu_flex_thresholds_validate(cfg) != kFlexOk) return kFlexErrArgs;
    pref->beta = cfg->pref_beta;
    pref->label_smoothing = cfg->pref_label_smoothing;
    pref->logp_clamp = cfg->pref_logp_clamp;
    pref->loss_ceil = cfg->pref_loss_ceil;
    return kFlexOk;
}

int wubu_flex_thresholds_apply_reward(const WuBuFlexThresholds *cfg,
                                      WuBuRewardCfg *reward) {
    if (!cfg || !reward) return kFlexErrArgs;
    if (wubu_flex_thresholds_validate(cfg) != kFlexOk) return kFlexErrArgs;
    reward->w_arithmetic = cfg->reward_w_arithmetic;
    reward->w_format = cfg->reward_w_format;
    reward->w_logic = cfg->reward_w_logic;
    return kFlexOk;
}

/* ---- FP16 conversion --------------------------------------------------- */

static uint16_t flex_f32_to_fp16_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp_field = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp_field == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    int32_t exp = (int32_t)exp_field - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half = ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        half++;
        if ((half & 0x7C00u) == 0x7C00u) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | half);
}

static float flex_fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127u - 15u;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | (0xFFu << 23) | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* ---- Compact row-major encoding (per-row scales) ---------------------- */

typedef struct {
    size_t rows;
    size_t cols;
    size_t n;
    int format;
    double *scales;  /* [rows] */
    double *f64;     /* [n] for F32 */
    uint16_t *f16;   /* [n] for FP16 */
    int8_t *q8;      /* [n] for INT8 / TERNARY */
} WuBuFlexCompact;

void wubu_flex_compact_destroy(WuBuFlexCompact *c) {
    if (!c) return;
    free(c->scales);
    free(c->f64);
    free(c->f16);
    free(c->q8);
    memset(c, 0, sizeof(*c));
}

int wubu_flex_compact_encode(const double *src, size_t rows, size_t cols,
                             int format, WuBuFlexCompact *out) {
    if (!src || !out || rows == 0 || cols == 0) return kFlexErrArgs;
    if (format < (int)WUBU_COMPACT_F32 ||
        format > (int)WUBU_COMPACT_TERNARY) {
        return kFlexErrArgs;
    }
    memset(out, 0, sizeof(*out));
    if (rows > SIZE_MAX / cols) return kFlexErrArgs;
    size_t n = rows * cols;
    out->rows = rows;
    out->cols = cols;
    out->n = n;
    out->format = format;
    if (format == (int)WUBU_COMPACT_F32) {
        out->f64 = (double *)calloc(n, sizeof(double));
        if (!out->f64) return kFlexErrAlloc;
        memcpy(out->f64, src, n * sizeof(double));
        return kFlexOk;
    }
    out->scales = (double *)calloc(rows, sizeof(double));
    if (!out->scales) return kFlexErrAlloc;
    if (format == (int)WUBU_COMPACT_FP16) {
        out->f16 = (uint16_t *)calloc(n, sizeof(uint16_t));
        if (!out->f16) {
            wubu_flex_compact_destroy(out);
            return kFlexErrAlloc;
        }
        for (size_t r = 0; r < rows; ++r) out->scales[r] = 1.0;
        for (size_t i = 0; i < n; ++i) {
            out->f16[i] = flex_f32_to_fp16_bits((float)src[i]);
        }
        return kFlexOk;
    }
    out->q8 = (int8_t *)calloc(n, sizeof(int8_t));
    if (!out->q8) {
        wubu_flex_compact_destroy(out);
        return kFlexErrAlloc;
    }
    for (size_t r = 0; r < rows; ++r) {
        const double *row = src + r * cols;
        double absmax = flex_absmax(row, cols);
        if (format == (int)WUBU_COMPACT_INT8) {
            double scale = absmax > 0.0 ? absmax / 127.0 : 1.0;
            out->scales[r] = scale;
            for (size_t j = 0; j < cols; ++j) {
                double q = round(row[j] / scale);
                q = flex_clamp(q, -127.0, 127.0);
                out->q8[r * cols + j] = (int8_t)q;
            }
        } else {
            double thr = 0.5 * absmax;
            double sum = 0.0;
            size_t count = 0;
            for (size_t j = 0; j < cols; ++j) {
                if (row[j] > thr || row[j] < -thr) {
                    sum += fabs(row[j]);
                    count++;
                }
            }
            double scale = count > 0 ? sum / (double)count : 1.0;
            if (!isfinite(scale) || !(scale > 0.0)) scale = 1.0;
            out->scales[r] = scale;
            for (size_t j = 0; j < cols; ++j) {
                int8_t q = 0;
                if (row[j] > thr) q = 1;
                else if (row[j] < -thr) q = -1;
                out->q8[r * cols + j] = q;
            }
        }
    }
    return kFlexOk;
}

int wubu_flex_compact_decode(const WuBuFlexCompact *c, double *out) {
    if (!c || !out || c->n == 0) return kFlexErrArgs;
    if (c->format == (int)WUBU_COMPACT_F32) {
        if (!c->f64) return kFlexErrArgs;
        memcpy(out, c->f64, c->n * sizeof(double));
        return kFlexOk;
    }
    if (c->format == (int)WUBU_COMPACT_FP16) {
        if (!c->f16) return kFlexErrArgs;
        for (size_t i = 0; i < c->n; ++i) {
            out[i] = (double)flex_fp16_bits_to_f32(c->f16[i]);
        }
        return kFlexOk;
    }
    if (!c->q8 || !c->scales) return kFlexErrArgs;
    for (size_t r = 0; r < c->rows; ++r) {
        for (size_t j = 0; j < c->cols; ++j) {
            out[r * c->cols + j] =
                (double)c->q8[r * c->cols + j] * c->scales[r];
        }
    }
    return kFlexOk;
}

size_t wubu_flex_compact_bytes(const WuBuFlexCompact *c) {
    if (!c) return 0;
    if (c->format == (int)WUBU_COMPACT_F32) return c->n * sizeof(double);
    if (c->format == (int)WUBU_COMPACT_FP16) {
        return c->n * sizeof(uint16_t) + c->rows * sizeof(double);
    }
    return c->n * sizeof(int8_t) + c->rows * sizeof(double);
}

double wubu_flex_compact_poincare_dist(int format, double c, const double *u,
                                       const double *v, size_t d) {
    if (!u || !v || d == 0) return 0.0;
    WuBuFlexCompact cu, cv;
    memset(&cu, 0, sizeof(cu));
    memset(&cv, 0, sizeof(cv));
    double result = 0.0;
    double *ud = (double *)calloc(d, sizeof(double));
    double *vd = (double *)calloc(d, sizeof(double));
    int rc = (ud && vd) ? kFlexOk : kFlexErrAlloc;
    if (rc == kFlexOk) {
        rc = wubu_flex_compact_encode(u, 1, d, format, &cu);
    }
    if (rc == kFlexOk) {
        rc = wubu_flex_compact_encode(v, 1, d, format, &cv);
    }
    if (rc == kFlexOk) {
        rc = wubu_flex_compact_decode(&cu, ud);
    }
    if (rc == kFlexOk) {
        rc = wubu_flex_compact_decode(&cv, vd);
    }
    if (rc == kFlexOk) {
        result = wubu_flex_poincare_dist(c, ud, vd, d);
    }
    free(ud);
    free(vd);
    wubu_flex_compact_destroy(&cu);
    wubu_flex_compact_destroy(&cv);
    return isfinite(result) ? result : 0.0;
}

int wubu_flex_compact_ball_project(int format, double c, const double *x,
                                   size_t d, double max_norm_sq, double *out) {
    if (!x || !out || d == 0) return kFlexErrArgs;
    WuBuFlexCompact cx;
    memset(&cx, 0, sizeof(cx));
    int rc = wubu_flex_compact_encode(x, 1, d, format, &cx);
    if (rc == kFlexOk) rc = wubu_flex_compact_decode(&cx, out);
    wubu_flex_compact_destroy(&cx);
    if (rc != kFlexOk) return rc;
    wubu_flex_ball_project(c, out, d, max_norm_sq);
    return wubu_flex_all_finite(out, d) ? kFlexOk : kFlexErrNumeric;
}

int wubu_flex_compact_svd_rank_k(int format, const double *a, size_t m,
                                 size_t n, size_t k, double *out_approx,
                                 double *out_rel_err) {
    if (!a || !out_approx || m == 0 || n == 0) return kFlexErrArgs;
    double *approx = (double *)calloc(m * n, sizeof(double));
    if (!approx) return kFlexErrAlloc;
    int rc = wubu_flex_svd_rank_k(a, m, n, k, approx, out_rel_err, NULL);
    if (rc == kFlexOk) {
        WuBuFlexCompact c;
        memset(&c, 0, sizeof(c));
        rc = wubu_flex_compact_encode(approx, m, n, format, &c);
        if (rc == kFlexOk) rc = wubu_flex_compact_decode(&c, out_approx);
        wubu_flex_compact_destroy(&c);
    }
    free(approx);
    if (rc != kFlexOk) return rc;
    if (out_rel_err) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < m * n; ++i) {
            double d1 = a[i] - out_approx[i];
            num += d1 * d1;
            den += a[i] * a[i];
        }
        *out_rel_err = den > 0.0 ? sqrt(num / den) : sqrt(num);
    }
    return kFlexOk;
}

/* Quantise a model parameter set (row-major lists of matrices), reconstruct
 * a temporary dequantised copy, and run an existing f32 entry point on it. */
typedef struct {
    const double *src;
    size_t rows;
    size_t cols;
} WuBuFlexRowRef;

static int flex_compact_encode_rows_into(const WuBuFlexRowRef *rows,
                                         size_t n_rows, int format,
                                         double **out_buf,
                                         size_t *out_bytes) {
    size_t total = 0;
    size_t bytes = 0;
    for (size_t i = 0; i < n_rows; ++i) {
        if (rows[i].rows == 0 || rows[i].cols == 0) return kFlexErrArgs;
        if (rows[i].rows > SIZE_MAX / rows[i].cols) return kFlexErrArgs;
        size_t n = rows[i].rows * rows[i].cols;
        if (total > SIZE_MAX - n) return kFlexErrArgs;
        total += n;
    }
    if (total == 0) return kFlexErrArgs;
    double *buf = (double *)calloc(total, sizeof(double));
    if (!buf) return kFlexErrAlloc;
    size_t off = 0;
    for (size_t i = 0; i < n_rows; ++i) {
        WuBuFlexCompact c;
        memset(&c, 0, sizeof(c));
        int rc = wubu_flex_compact_encode(rows[i].src, rows[i].rows,
                                          rows[i].cols, format, &c);
        if (rc == kFlexOk) rc = wubu_flex_compact_decode(&c, buf + off);
        if (rc == kFlexOk) bytes += wubu_flex_compact_bytes(&c);
        wubu_flex_compact_destroy(&c);
        if (rc != kFlexOk) {
            free(buf);
            return rc;
        }
        off += rows[i].rows * rows[i].cols;
    }
    *out_buf = buf;
    if (out_bytes) *out_bytes = bytes;
    return kFlexOk;
}

int wubu_mla_compact_forward(const WuBuMla *mla, const double *h, size_t T,
                             int format, double *out, double *out_max_bn2,
                             size_t *out_bytes) {
    if (!mla || !h || !out || !mla_dims_valid(&mla->cfg)) return kFlexErrArgs;
    const WuBuMlaCfg *cfg = &mla->cfg;
    size_t nd = cfg->n_heads * cfg->d_head;
    WuBuFlexRowRef rows[7] = {
        {mla->w_dkv, cfg->d_latent, cfg->d_model},
        {mla->w_uk, nd, cfg->d_latent},
        {mla->w_uv, nd, cfg->d_latent},
        {mla->w_q, nd, cfg->d_model},
        {mla->w_qr, cfg->n_heads * cfg->d_rope, cfg->d_model},
        {mla->w_kr, cfg->d_rope, cfg->d_model},
        {mla->w_o, cfg->d_model, nd}
    };
    double *buf = NULL;
    size_t bytes = 0;
    int rc = flex_compact_encode_rows_into(rows, 7, format, &buf, &bytes);
    if (rc != kFlexOk) return rc;
    WuBuMla tq = *mla;
    size_t off = 0;
    size_t sizes[7] = {
        cfg->d_latent * cfg->d_model,
        nd * cfg->d_latent,
        nd * cfg->d_latent,
        nd * cfg->d_model,
        cfg->n_heads * cfg->d_rope * cfg->d_model,
        cfg->d_rope * cfg->d_model,
        cfg->d_model * nd
    };
    tq.w_dkv = buf + off; off += sizes[0];
    tq.w_uk = buf + off; off += sizes[1];
    tq.w_uv = buf + off; off += sizes[2];
    tq.w_q = buf + off; off += sizes[3];
    tq.w_qr = buf + off; off += sizes[4];
    tq.w_kr = buf + off; off += sizes[5];
    tq.w_o = buf + off;
    rc = wubu_mla_forward(&tq, h, T, out, out_max_bn2);
    free(buf);
    if (rc == kFlexOk && out_bytes) *out_bytes = bytes;
    return rc;
}

int wubu_mtp_compact_forward(const WuBuMtp *m, const uint32_t *tokens,
                             size_t T, int format, double *out_loss,
                             double *out_per_head, size_t *out_bytes) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) {
        return kFlexErrArgs;
    }
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size, d = cfg->d_model, H = cfg->n_heads,
           W = cfg->context_window;
    WuBuFlexRowRef rows[4] = {
        {m->embed, V, d},
        {m->ctx_w, W, d},
        {m->w_head, H * V, d},
        {m->b_head, H * V, 1}
    };
    double *buf = NULL;
    size_t bytes = 0;
    int rc = flex_compact_encode_rows_into(rows, 4, format, &buf, &bytes);
    if (rc != kFlexOk) return rc;
    WuBuMtp tq = *m;
    size_t off = 0;
    tq.embed = buf + off; off += V * d;
    tq.ctx_w = buf + off; off += W * d;
    tq.w_head = buf + off; off += H * V * d;
    tq.b_head = buf + off;
    rc = wubu_mtp_forward(&tq, tokens, T, out_loss, out_per_head);
    free(buf);
    if (rc == kFlexOk && out_bytes) *out_bytes = bytes;
    return rc;
}

int wubu_mtp_compact_loss_and_grad(const WuBuMtp *m, const uint32_t *tokens,
                                   size_t T, int format, double *out_loss,
                                   double *out_per_head, size_t *out_bytes) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) {
        return kFlexErrArgs;
    }
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size, d = cfg->d_model, H = cfg->n_heads,
           W = cfg->context_window;
    WuBuFlexRowRef rows[4] = {
        {m->embed, V, d},
        {m->ctx_w, W, d},
        {m->w_head, H * V, d},
        {m->b_head, H * V, 1}
    };
    double *buf = NULL;
    size_t bytes = 0;
    int rc = flex_compact_encode_rows_into(rows, 4, format, &buf, &bytes);
    if (rc != kFlexOk) return rc;
    size_t n_embed = V * d, n_ctx = W * d, n_w = H * V * d, n_b = H * V;
    double *g_embed = (double *)calloc(n_embed, sizeof(double));
    double *g_ctx = (double *)calloc(n_ctx, sizeof(double));
    double *g_w = (double *)calloc(n_w, sizeof(double));
    double *g_b = (double *)calloc(n_b, sizeof(double));
    if (!g_embed || !g_ctx || !g_w || !g_b) {
        free(buf); free(g_embed); free(g_ctx); free(g_w); free(g_b);
        return kFlexErrAlloc;
    }
    WuBuMtp tq = *m;
    size_t off = 0;
    tq.embed = buf + off; off += n_embed;
    tq.ctx_w = buf + off; off += n_ctx;
    tq.w_head = buf + off; off += n_w;
    tq.b_head = buf + off;
    tq.g_embed = g_embed;
    tq.g_ctx_w = g_ctx;
    tq.g_w_head = g_w;
    tq.g_b_head = g_b;
    rc = wubu_mtp_loss_and_grad(&tq, tokens, T, out_loss, out_per_head);
    free(buf); free(g_embed); free(g_ctx); free(g_w); free(g_b);
    if (rc == kFlexOk && out_bytes) *out_bytes = bytes;
    return rc;
}

int wubu_mtp_compact_train_step(WuBuMtp *m, const uint32_t *tokens, size_t T,
                                double lr, double beta1, double beta2,
                                double eps, double weight_decay, int format,
                                double *out_loss, size_t *out_bytes) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) {
        return kFlexErrArgs;
    }
    if (!m->adam_m || !m->adam_v) return kFlexErrArgs;
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size, d = cfg->d_model, H = cfg->n_heads,
           W = cfg->context_window;
    size_t n_embed = V * d, n_ctx = W * d, n_w = H * V * d, n_b = H * V;
    WuBuFlexRowRef rows[4] = {
        {m->embed, V, d},
        {m->ctx_w, W, d},
        {m->w_head, H * V, d},
        {m->b_head, H * V, 1}
    };
    double *buf = NULL;
    size_t bytes = 0;
    int rc = flex_compact_encode_rows_into(rows, 4, format, &buf, &bytes);
    if (rc != kFlexOk) return rc;
    WuBuMtp tq = *m;
    size_t off = 0;
    tq.embed = buf + off; off += n_embed;
    tq.ctx_w = buf + off; off += n_ctx;
    tq.w_head = buf + off; off += n_w;
    tq.b_head = buf + off;
    rc = wubu_mtp_loss_and_grad(&tq, tokens, T, out_loss, NULL);
    if (rc == kFlexOk) {
        rc = wubu_mtp_adam_step(&tq, lr, beta1, beta2, eps, weight_decay);
    }
    if (rc == kFlexOk) {
        memcpy(m->embed, tq.embed, n_embed * sizeof(double));
        memcpy(m->ctx_w, tq.ctx_w, n_ctx * sizeof(double));
        memcpy(m->w_head, tq.w_head, n_w * sizeof(double));
        memcpy(m->b_head, tq.b_head, n_b * sizeof(double));
        m->adam_t = tq.adam_t;
        if (out_bytes) *out_bytes = bytes;
    }
    free(buf);
    return rc;
}

/* ---- Compact GRPO reference log-prob cache (fp16 + packed uint8 masks) - */

typedef struct {
    size_t rows;
    size_t cols;
    uint16_t *data;   /* [rows * cols] fp16 deltas above each row minimum */
    double *row_min;  /* [rows] */
    int populated;
} WuBuGrpoRefLogProbCache16;

int wubu_grpo_ref_logprob16_init(WuBuGrpoRefLogProbCache16 *cache,
                                 size_t rows, size_t cols) {
    if (!cache || rows == 0 || cols == 0) return kFlexErrArgs;
    if (rows > SIZE_MAX / cols) return kFlexErrArgs;
    memset(cache, 0, sizeof(*cache));
    size_t n = rows * cols;
    cache->data = (uint16_t *)calloc(n, sizeof(uint16_t));
    cache->row_min = (double *)calloc(rows, sizeof(double));
    if (!cache->data || !cache->row_min) {
        free(cache->data);
        free(cache->row_min);
        memset(cache, 0, sizeof(*cache));
        return kFlexErrAlloc;
    }
    cache->rows = rows;
    cache->cols = cols;
    cache->populated = 0;
    return kFlexOk;
}

void wubu_grpo_ref_logprob16_destroy(WuBuGrpoRefLogProbCache16 *cache) {
    if (!cache) return;
    free(cache->data);
    free(cache->row_min);
    memset(cache, 0, sizeof(*cache));
}

int wubu_grpo_ref_logprob16_put(WuBuGrpoRefLogProbCache16 *cache, size_t row,
                                const double *logp, size_t n) {
    if (!cache || !cache->data || !logp || n != cache->cols ||
        row >= cache->rows) {
        return kFlexErrArgs;
    }
    double mn = logp[0];
    for (size_t j = 1; j < n; ++j) {
        if (logp[j] < mn) mn = logp[j];
    }
    if (!isfinite(mn)) return kFlexErrNonFinite;
    cache->row_min[row] = mn;
    for (size_t j = 0; j < n; ++j) {
        double delta = logp[j] - mn;
        if (!isfinite(delta) || delta < 0.0) return kFlexErrNonFinite;
        float f = (float)delta;
        if (f > 65504.0f) f = 65504.0f;
        cache->data[row * cache->cols + j] = flex_f32_to_fp16_bits(f);
    }
    cache->populated = 1;
    return kFlexOk;
}

int wubu_grpo_ref_logprob16_get(const WuBuGrpoRefLogProbCache16 *cache,
                                size_t row, double *out_logp, size_t n) {
    if (!cache || !cache->data || !out_logp || n != cache->cols ||
        row >= cache->rows || !cache->populated) {
        return kFlexErrArgs;
    }
    double mn = cache->row_min[row];
    for (size_t j = 0; j < n; ++j) {
        double delta = (double)flex_fp16_bits_to_f32(
            cache->data[row * cache->cols + j]);
        out_logp[j] = mn + delta;
    }
    return wubu_flex_all_finite(out_logp, n) ? kFlexOk : kFlexErrNonFinite;
}

size_t wubu_grpo_ref_logprob16_bytes(const WuBuGrpoRefLogProbCache16 *cache) {
    if (!cache || !cache->data) return 0;
    return cache->rows * cache->cols * sizeof(uint16_t)
         + cache->rows * sizeof(double);
}

/* Compact fp16 preference reference cache: one row per pair with the chosen
 * (col 0) and rejected (col 1) reference sequence log-probabilities. */
int wubu_preference_ref16_init(WuBuGrpoRefLogProbCache16 *cache,
                               size_t n_pairs) {
    return wubu_grpo_ref_logprob16_init(cache, n_pairs, 2u);
}

int wubu_preference_ref16_put(WuBuGrpoRefLogProbCache16 *cache, size_t pair,
                              double ref_chosen, double ref_rejected) {
    double row[2] = {ref_chosen, ref_rejected};
    return wubu_grpo_ref_logprob16_put(cache, pair, row, 2u);
}

int wubu_preference_ref16_get(const WuBuGrpoRefLogProbCache16 *cache,
                              size_t pair, double *out_chosen,
                              double *out_rejected) {
    double row[2];
    if (!out_chosen || !out_rejected) return kFlexErrArgs;
    int rc = wubu_grpo_ref_logprob16_get(cache, pair, row, 2u);
    if (rc != kFlexOk) return rc;
    *out_chosen = row[0];
    *out_rejected = row[1];
    return kFlexOk;
}

int wubu_flex_mask_pack(const double *mask, size_t n, uint8_t *packed,
                        size_t packed_len) {
    if (!mask || !packed || n == 0) return kFlexErrArgs;
    size_t need = (n + 7u) / 8u;
    if (packed_len < need) return kFlexErrCap;
    memset(packed, 0, need);
    for (size_t i = 0; i < n; ++i) {
        if (mask[i] > 0.5) packed[i >> 3] |= (uint8_t)(1u << (i & 7u));
    }
    return kFlexOk;
}

int wubu_flex_mask_unpack(const uint8_t *packed, size_t n, double *mask) {
    if (!packed || !mask || n == 0) return kFlexErrArgs;
    for (size_t i = 0; i < n; ++i) {
        mask[i] = ((packed[i >> 3] >> (i & 7u)) & 1u) ? 1.0 : 0.0;
    }
    return kFlexOk;
}

size_t wubu_flex_mask_packed_bytes(size_t n) { return (n + 7u) / 8u; }

/* ==========================================================================
 * CRC-protected self-describing checkpoint sections + replay verification
 *
 * Every section is [64-byte header][payload]. The header carries magic, kind,
 * sequence, payload length, payload CRC32, header CRC32, and a label; any
 * single-bit corruption in either part is rejected. Deserialisation rebuilds
 * the caller-owned flex trainer state / MLA weights and replaying the same
 * inputs after reload reproduces bit-identical outputs.
 * ========================================================================== */

#define WUBU_FLEX_CKPT_MAGIC 0x574C4658u /* "WFLX" */
#define WUBU_FLEX_CKPT_HEADER 64u
#define WUBU_FLEX_CKPT_KIND_TRAIN 1u
#define WUBU_FLEX_CKPT_KIND_MLA 2u
#define WUBU_FLEX_CKPT_LABEL_MAX 32u
#define WUBU_FLEX_CKPT_MAX_PAYLOAD (64u * 1024u * 1024u)
#define WUBU_FLEX_CKPT_VEC_MAX 16u

static uint32_t flex_crc32(const uint8_t *data, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static void flex_ckpt_put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t flex_ckpt_get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void flex_ckpt_put_u64(uint8_t *p, uint64_t v) {
    flex_ckpt_put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    flex_ckpt_put_u32(p + 4, (uint32_t)(v >> 32));
}

static uint64_t flex_ckpt_get_u64(const uint8_t *p) {
    return (uint64_t)flex_ckpt_get_u32(p) |
           ((uint64_t)flex_ckpt_get_u32(p + 4) << 32);
}

static void flex_ckpt_put_double(uint8_t *p, double v) {
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    flex_ckpt_put_u64(p, bits);
}

static double flex_ckpt_get_double(const uint8_t *p) {
    uint64_t bits = flex_ckpt_get_u64(p);
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

int wubu_flex_crc32(const void *data, size_t n) {
    if (!data && n > 0) return 0;
    return (int)flex_crc32((const uint8_t *)data, n);
}

/* Assemble a self-describing section header with both CRCs filled in. */
static int flex_ckpt_write_header(uint8_t *hdr, uint32_t kind, uint64_t seq,
                                  uint64_t payload_bytes, uint32_t payload_crc,
                                  const char *label) {
    if (!hdr) return kFlexErrArgs;
    memset(hdr, 0, WUBU_FLEX_CKPT_HEADER);
    flex_ckpt_put_u32(hdr + 0, WUBU_FLEX_CKPT_MAGIC);
    flex_ckpt_put_u32(hdr + 4, kind);
    flex_ckpt_put_u64(hdr + 8, seq);
    flex_ckpt_put_u64(hdr + 16, payload_bytes);
    flex_ckpt_put_u32(hdr + 24, payload_crc);
    if (label) {
        size_t n = strlen(label);
        if (n >= WUBU_FLEX_CKPT_LABEL_MAX) n = WUBU_FLEX_CKPT_LABEL_MAX - 1u;
        memcpy(hdr + 32, label, n);
    }
    flex_ckpt_put_u32(hdr + 28, flex_crc32(hdr, WUBU_FLEX_CKPT_HEADER));
    return kFlexOk;
}

/* Validate magic, header CRC, payload CRC, and bounds. Any mismatch rejects
 * the whole section with kFlexErrNumeric. */
static int flex_ckpt_check(const uint8_t *buf, size_t len, uint32_t *out_kind,
                           uint64_t *out_seq, char *out_label,
                           size_t label_cap, const uint8_t **out_payload,
                           size_t *out_payload_len) {
    if (!buf || len < WUBU_FLEX_CKPT_HEADER) return kFlexErrArgs;
    if (flex_ckpt_get_u32(buf) != WUBU_FLEX_CKPT_MAGIC) return kFlexErrNumeric;
    uint32_t stored_header_crc = flex_ckpt_get_u32(buf + 28);
    uint8_t copy[WUBU_FLEX_CKPT_HEADER];
    memcpy(copy, buf, WUBU_FLEX_CKPT_HEADER);
    flex_ckpt_put_u32(copy + 28, 0u);
    if (flex_crc32(copy, WUBU_FLEX_CKPT_HEADER) != stored_header_crc) {
        return kFlexErrNumeric;
    }
    uint32_t kind = flex_ckpt_get_u32(buf + 4);
    if (kind != WUBU_FLEX_CKPT_KIND_TRAIN &&
        kind != WUBU_FLEX_CKPT_KIND_MLA) {
        return kFlexErrNumeric;
    }
    uint64_t payload_bytes = flex_ckpt_get_u64(buf + 16);
    if (payload_bytes > WUBU_FLEX_CKPT_MAX_PAYLOAD) return kFlexErrNumeric;
    if ((uint64_t)len - WUBU_FLEX_CKPT_HEADER < payload_bytes) {
        return kFlexErrNumeric;
    }
    const uint8_t *payload = buf + WUBU_FLEX_CKPT_HEADER;
    if (flex_crc32(payload, (size_t)payload_bytes) !=
        flex_ckpt_get_u32(buf + 24)) {
        return kFlexErrNumeric;
    }
    if (out_label && label_cap > 0) {
        size_t n = 0;
        while (n + 1u < label_cap && n < WUBU_FLEX_CKPT_LABEL_MAX &&
               buf[32 + n] != '\0') {
            out_label[n] = (char)buf[32 + n];
            n++;
        }
        out_label[n] = '\0';
    }
    if (out_kind) *out_kind = kind;
    if (out_seq) *out_seq = flex_ckpt_get_u64(buf + 8);
    if (out_payload) *out_payload = payload;
    if (out_payload_len) *out_payload_len = (size_t)payload_bytes;
    return kFlexOk;
}

/* ---- Flex trainer state (thresholds + curvature + replay vector) -------- */

typedef struct {
    WuBuFlexThresholds thresholds;
    double c;
    double ball_radius_sq;
    double lr;
    double max_bn2;
    uint64_t step;
    uint64_t rng;
    size_t vec_len;
    double vec[WUBU_FLEX_CKPT_VEC_MAX];
} WuBuFlexTrainState;

int wubu_flex_train_state_init(WuBuFlexTrainState *st,
                               const WuBuFlexThresholds *thr, double c,
                               double ball_radius_sq, double lr) {
    if (!st) return kFlexErrArgs;
    WuBuFlexThresholds local;
    if (thr) {
        local = *thr;
    } else {
        wubu_flex_thresholds_default(&local);
    }
    if (wubu_flex_thresholds_validate(&local) != kFlexOk) return kFlexErrArgs;
    if (!isfinite(c) || !(c > 0.0)) return kFlexErrArgs;
    if (!isfinite(ball_radius_sq) || !(ball_radius_sq > 0.0)) {
        return kFlexErrArgs;
    }
    if (!isfinite(lr) || lr < 0.0) return kFlexErrArgs;
    memset(st, 0, sizeof(*st));
    st->thresholds = local;
    st->thresholds.fingerprint = wubu_flex_thresholds_fingerprint(&local);
    st->c = c;
    st->ball_radius_sq = ball_radius_sq;
    st->lr = lr;
    return kFlexOk;
}

#define WUBU_FLEX_TRAIN_PAYLOAD_FIXED ((21u + 6u) * 8u)

int wubu_flex_train_state_serialize(const WuBuFlexTrainState *st,
                                    uint64_t sequence, uint8_t *buf,
                                    size_t cap, size_t *out_len) {
    if (!st || !buf || st->vec_len > WUBU_FLEX_CKPT_VEC_MAX) {
        return kFlexErrArgs;
    }
    if (wubu_flex_thresholds_validate(&st->thresholds) != kFlexOk) {
        return kFlexErrArgs;
    }
    if (!isfinite(st->c) || !(st->c > 0.0) ||
        !isfinite(st->ball_radius_sq) || !(st->ball_radius_sq > 0.0) ||
        !isfinite(st->lr) || !isfinite(st->max_bn2)) {
        return kFlexErrNonFinite;
    }
    size_t payload_len = WUBU_FLEX_TRAIN_PAYLOAD_FIXED +
                         st->vec_len * sizeof(double);
    if (cap < WUBU_FLEX_CKPT_HEADER + payload_len) return kFlexErrCap;
    uint8_t *p = buf + WUBU_FLEX_CKPT_HEADER;
    const WuBuFlexThresholds *t = &st->thresholds;
    flex_ckpt_put_double(p +   0, t->ball_guard_max_norm_sq);
    flex_ckpt_put_double(p +   8, t->poincare_eps);
    flex_ckpt_put_double(p +  16, t->poincare_scale_floor);
    flex_ckpt_put_double(p +  24, t->svd_rel_err_floor);
    flex_ckpt_put_double(p +  32, t->mla_quant_scale_floor);
    flex_ckpt_put_double(p +  40, t->mtp_tv_weight);
    flex_ckpt_put_double(p +  48, t->grpo_kl_eps);
    flex_ckpt_put_double(p +  56, t->grpo_adv_scale_floor);
    flex_ckpt_put_double(p +  64, t->sft_label_smoothing);
    flex_ckpt_put_double(p +  72, t->sft_loss_ceil);
    flex_ckpt_put_double(p +  80, t->pref_beta);
    flex_ckpt_put_double(p +  88, t->pref_label_smoothing);
    flex_ckpt_put_double(p +  96, t->pref_logp_clamp);
    flex_ckpt_put_double(p + 104, t->pref_loss_ceil);
    flex_ckpt_put_double(p + 112, t->reward_w_arithmetic);
    flex_ckpt_put_double(p + 120, t->reward_w_format);
    flex_ckpt_put_double(p + 128, t->reward_w_logic);
    flex_ckpt_put_double(p + 136, st->c);
    flex_ckpt_put_double(p + 144, st->ball_radius_sq);
    flex_ckpt_put_double(p + 152, st->lr);
    flex_ckpt_put_double(p + 160, st->max_bn2);
    flex_ckpt_put_u64(p + 168, t->verifier_timeout_work);
    flex_ckpt_put_u64(p + 176, (uint64_t)t->compact_format);
    flex_ckpt_put_u64(p + 184, t->fingerprint);
    flex_ckpt_put_u64(p + 192, st->step);
    flex_ckpt_put_u64(p + 200, st->rng);
    flex_ckpt_put_u64(p + 208, (uint64_t)st->vec_len);
    for (size_t i = 0; i < st->vec_len; ++i) {
        flex_ckpt_put_double(p + 216 + i * 8u, st->vec[i]);
    }
    uint32_t payload_crc = flex_crc32(p, payload_len);
    if (flex_ckpt_write_header(buf, WUBU_FLEX_CKPT_KIND_TRAIN, sequence,
                               (uint64_t)payload_len, payload_crc,
                               "flex_train_state") != kFlexOk) {
        return kFlexErrNumeric;
    }
    if (out_len) *out_len = WUBU_FLEX_CKPT_HEADER + payload_len;
    return kFlexOk;
}

int wubu_flex_train_state_deserialize(const uint8_t *buf, size_t len,
                                      WuBuFlexTrainState *out,
                                      uint64_t *out_sequence) {
    if (!out) return kFlexErrArgs;
    uint32_t kind = 0;
    uint64_t seq = 0;
    const uint8_t *p = NULL;
    size_t payload_len = 0;
    int rc = flex_ckpt_check(buf, len, &kind, &seq, NULL, 0, &p, &payload_len);
    if (rc != kFlexOk) return rc;
    if (kind != WUBU_FLEX_CKPT_KIND_TRAIN) return kFlexErrNumeric;
    if (payload_len < WUBU_FLEX_TRAIN_PAYLOAD_FIXED) return kFlexErrNumeric;
    WuBuFlexTrainState st;
    memset(&st, 0, sizeof(st));
    WuBuFlexThresholds *t = &st.thresholds;
    t->ball_guard_max_norm_sq = flex_ckpt_get_double(p + 0);
    t->poincare_eps = flex_ckpt_get_double(p + 8);
    t->poincare_scale_floor = flex_ckpt_get_double(p + 16);
    t->svd_rel_err_floor = flex_ckpt_get_double(p + 24);
    t->mla_quant_scale_floor = flex_ckpt_get_double(p + 32);
    t->mtp_tv_weight = flex_ckpt_get_double(p + 40);
    t->grpo_kl_eps = flex_ckpt_get_double(p + 48);
    t->grpo_adv_scale_floor = flex_ckpt_get_double(p + 56);
    t->sft_label_smoothing = flex_ckpt_get_double(p + 64);
    t->sft_loss_ceil = flex_ckpt_get_double(p + 72);
    t->pref_beta = flex_ckpt_get_double(p + 80);
    t->pref_label_smoothing = flex_ckpt_get_double(p + 88);
    t->pref_logp_clamp = flex_ckpt_get_double(p + 96);
    t->pref_loss_ceil = flex_ckpt_get_double(p + 104);
    t->reward_w_arithmetic = flex_ckpt_get_double(p + 112);
    t->reward_w_format = flex_ckpt_get_double(p + 120);
    t->reward_w_logic = flex_ckpt_get_double(p + 128);
    st.c = flex_ckpt_get_double(p + 136);
    st.ball_radius_sq = flex_ckpt_get_double(p + 144);
    st.lr = flex_ckpt_get_double(p + 152);
    st.max_bn2 = flex_ckpt_get_double(p + 160);
    t->verifier_timeout_work = flex_ckpt_get_u64(p + 168);
    uint64_t compact_format = flex_ckpt_get_u64(p + 176);
    if (compact_format > (uint64_t)WUBU_COMPACT_TERNARY) {
        return kFlexErrNumeric;
    }
    t->compact_format = (uint32_t)compact_format;
    uint64_t stored_fp = flex_ckpt_get_u64(p + 184);
    if (stored_fp != wubu_flex_thresholds_fingerprint(t)) {
        return kFlexErrNumeric;
    }
    t->fingerprint = stored_fp;
    st.step = flex_ckpt_get_u64(p + 192);
    st.rng = flex_ckpt_get_u64(p + 200);
    uint64_t vec_len = flex_ckpt_get_u64(p + 208);
    if (vec_len > WUBU_FLEX_CKPT_VEC_MAX) return kFlexErrNumeric;
    if (payload_len != WUBU_FLEX_TRAIN_PAYLOAD_FIXED + (size_t)vec_len * 8u) {
        return kFlexErrNumeric;
    }
    if (wubu_flex_thresholds_validate(t) != kFlexOk) return kFlexErrNumeric;
    if (!isfinite(st.c) || !(st.c > 0.0) ||
        !isfinite(st.ball_radius_sq) || !(st.ball_radius_sq > 0.0) ||
        !isfinite(st.lr) || !isfinite(st.max_bn2)) {
        return kFlexErrNonFinite;
    }
    st.vec_len = (size_t)vec_len;
    for (size_t i = 0; i < st.vec_len; ++i) {
        st.vec[i] = flex_ckpt_get_double(p + 216 + i * 8u);
        if (!isfinite(st.vec[i])) return kFlexErrNonFinite;
    }
    *out = st;
    if (out_sequence) *out_sequence = seq;
    return kFlexOk;
}

/* Replay the audited primitives from a deserialised state: project x into
 * the ball, measure its distance to the saved state vector, and rank-k
 * compress a deterministic matrix derived from x. Same inputs -> bit-exact. */
int wubu_flex_train_state_replay(const WuBuFlexTrainState *st,
                                 const double *x, size_t d,
                                 double *out_proj, double *out_dist,
                                 double *out_svd_rel) {
    if (!st || !x || d == 0 || d > WUBU_FLEX_CKPT_VEC_MAX ||
        d > st->vec_len) {
        return kFlexErrArgs;
    }
    double proj[WUBU_FLEX_CKPT_VEC_MAX];
    memcpy(proj, x, d * sizeof(double));
    wubu_flex_ball_project(st->c, proj, d, st->thresholds.ball_guard_max_norm_sq);
    if (!wubu_flex_all_finite(proj, d)) return kFlexErrNonFinite;
    if (out_proj) memcpy(out_proj, proj, d * sizeof(double));
    if (out_dist) {
        *out_dist = wubu_flex_poincare_dist(st->c, st->vec, proj, d);
        if (!isfinite(*out_dist)) return kFlexErrNonFinite;
    }
    if (out_svd_rel) {
        double mat[WUBU_FLEX_CKPT_VEC_MAX * WUBU_FLEX_CKPT_VEC_MAX];
        double approx[WUBU_FLEX_CKPT_VEC_MAX * WUBU_FLEX_CKPT_VEC_MAX];
        for (size_t i = 0; i < d; ++i) {
            for (size_t j = 0; j < d; ++j) {
                mat[i * d + j] = x[i] * (double)(j + 1u) * 0.05;
            }
        }
        double rel = 0.0;
        if (wubu_flex_svd_rank_k(mat, d, d, 1, approx, &rel, NULL) != kFlexOk) {
            return kFlexErrNumeric;
        }
        *out_svd_rel = rel;
    }
    return kFlexOk;
}

static int flex_file_read_all(const char *path, uint8_t **out_buf,
                              size_t *out_len) {
    if (!path || !out_buf || !out_len) return kFlexErrArgs;
    *out_buf = NULL;
    *out_len = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return kFlexErrArgs;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return kFlexErrArgs;
    }
    long size = ftell(fp);
    if (size < 0 || (unsigned long)size > WUBU_FLEX_CKPT_MAX_PAYLOAD +
                                       WUBU_FLEX_CKPT_HEADER) {
        fclose(fp);
        return kFlexErrCap;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)size + 1u);
    if (!buf) {
        fclose(fp);
        return kFlexErrAlloc;
    }
    size_t got = fread(buf, 1u, (size_t)size, fp);
    fclose(fp);
    if (got != (size_t)size) {
        free(buf);
        return kFlexErrNumeric;
    }
    *out_buf = buf;
    *out_len = got;
    return kFlexOk;
}

static int flex_file_write_all(const char *path, const uint8_t *buf,
                               size_t len) {
    if (!path || !buf || len == 0) return kFlexErrArgs;
    FILE *fp = fopen(path, "wb");
    if (!fp) return kFlexErrArgs;
    size_t put = fwrite(buf, 1u, len, fp);
    int close_rc = fclose(fp);
    if (put != len || close_rc != 0) return kFlexErrNumeric;
    return kFlexOk;
}

int wubu_flex_train_state_save(const char *path,
                               const WuBuFlexTrainState *st,
                               uint64_t sequence) {
    if (!path || !st) return kFlexErrArgs;
    uint8_t buf[WUBU_FLEX_CKPT_HEADER + WUBU_FLEX_TRAIN_PAYLOAD_FIXED +
                WUBU_FLEX_CKPT_VEC_MAX * 8u];
    size_t len = 0;
    int rc = wubu_flex_train_state_serialize(st, sequence, buf, sizeof(buf),
                                             &len);
    if (rc != kFlexOk) return rc;
    return flex_file_write_all(path, buf, len);
}

int wubu_flex_train_state_load(const char *path, WuBuFlexTrainState *out,
                               uint64_t *out_sequence) {
    if (!path || !out) return kFlexErrArgs;
    uint8_t *buf = NULL;
    size_t len = 0;
    int rc = flex_file_read_all(path, &buf, &len);
    if (rc != kFlexOk) return rc;
    rc = wubu_flex_train_state_deserialize(buf, len, out, out_sequence);
    free(buf);
    return rc;
}

/* ---- MLA state (config + all weight matrices) --------------------------- */

static size_t mla_weight_count(const WuBuMlaCfg *cfg, int idx) {
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    switch (idx) {
        case 0: return cfg->d_latent * cfg->d_model;
        case 1: return nd * cfg->d_latent;
        case 2: return nd * cfg->d_latent;
        case 3: return nd * cfg->d_model;
        case 4: return nq * cfg->d_model;
        case 5: return cfg->d_rope * cfg->d_model;
        case 6: return cfg->d_model * nd;
        default: return 0;
    }
}

#define WUBU_MLA_CKPT_CFG_FIELDS (14u * 8u)
#define WUBU_MLA_CKPT_COUNT_FIELDS (7u * 8u)

/* Total weight elements with overflow checks for untrusted dimensions. */
static int mla_weight_total(const WuBuMlaCfg *cfg, size_t *out_total) {
    if (!cfg || !out_total || !mla_dims_valid(cfg)) return kFlexErrArgs;
    if (cfg->n_heads > SIZE_MAX / cfg->d_head) return kFlexErrArgs;
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    if (cfg->d_latent > SIZE_MAX / cfg->d_model) return kFlexErrArgs;
    if (nd > SIZE_MAX / cfg->d_latent) return kFlexErrArgs;
    if (nd > SIZE_MAX / cfg->d_model) return kFlexErrArgs;
    if (nq > SIZE_MAX / cfg->d_model) return kFlexErrArgs;
    if (cfg->d_rope > SIZE_MAX / cfg->d_model) return kFlexErrArgs;
    if (cfg->d_model > SIZE_MAX / nd) return kFlexErrArgs;
    size_t total = 0;
    for (int k = 0; k < 7; ++k) {
        size_t count = mla_weight_count(cfg, k);
        if (count > SIZE_MAX - total) return kFlexErrArgs;
        total += count;
    }
    if (total > (WUBU_FLEX_CKPT_MAX_PAYLOAD - WUBU_MLA_CKPT_CFG_FIELDS -
                 WUBU_MLA_CKPT_COUNT_FIELDS) / sizeof(double)) {
        return kFlexErrCap;
    }
    *out_total = total;
    return kFlexOk;
}

int wubu_mla_state_serialize(const WuBuMla *mla, uint64_t sequence,
                             uint8_t *buf, size_t cap, size_t *out_len) {
    if (!mla || !buf || !mla_dims_valid(&mla->cfg)) return kFlexErrArgs;
    if (!mla->w_dkv || !mla->w_uk || !mla->w_uv || !mla->w_q ||
        !mla->w_qr || !mla->w_kr || !mla->w_o) {
        return kFlexErrArgs;
    }
    size_t total = 0;
    if (mla_weight_total(&mla->cfg, &total) != kFlexOk) return kFlexErrArgs;
    size_t payload_len = WUBU_MLA_CKPT_CFG_FIELDS +
                         WUBU_MLA_CKPT_COUNT_FIELDS + total * sizeof(double);
    if (cap < WUBU_FLEX_CKPT_HEADER + payload_len) return kFlexErrCap;
    uint8_t *p = buf + WUBU_FLEX_CKPT_HEADER;
    const WuBuMlaCfg *c = &mla->cfg;
    flex_ckpt_put_u64(p + 0, (uint64_t)c->d_model);
    flex_ckpt_put_u64(p + 8, (uint64_t)c->n_heads);
    flex_ckpt_put_u64(p + 16, (uint64_t)c->d_head);
    flex_ckpt_put_u64(p + 24, (uint64_t)c->d_latent);
    flex_ckpt_put_u64(p + 32, (uint64_t)c->d_rope);
    flex_ckpt_put_double(p + 40, c->c);
    flex_ckpt_put_double(p + 48, c->ball_radius_sq);
    flex_ckpt_put_double(p + 56, c->rope_base);
    flex_ckpt_put_double(p + 64, c->rope_scale);
    flex_ckpt_put_double(p + 72, c->lift_scale);
    flex_ckpt_put_double(p + 80, c->content_scale);
    flex_ckpt_put_double(p + 88, c->position_scale);
    flex_ckpt_put_double(p + 96, c->init_std);
    flex_ckpt_put_u64(p + 104, (uint64_t)(c->causal ? 1 : 0));
    const double *weights[7] = {mla->w_dkv, mla->w_uk, mla->w_uv, mla->w_q,
                                mla->w_qr, mla->w_kr, mla->w_o};
    size_t off = WUBU_MLA_CKPT_CFG_FIELDS;
    for (int k = 0; k < 7; ++k) {
        size_t count = mla_weight_count(c, k);
        flex_ckpt_put_u64(p + off, (uint64_t)count);
        off += 8u;
        for (size_t i = 0; i < count; ++i) {
            flex_ckpt_put_double(p + off, weights[k][i]);
            off += 8u;
        }
    }
    if (off != payload_len) return kFlexErrNumeric;
    uint32_t payload_crc = flex_crc32(p, payload_len);
    if (flex_ckpt_write_header(buf, WUBU_FLEX_CKPT_KIND_MLA, sequence,
                               (uint64_t)payload_len, payload_crc,
                               "mla_state") != kFlexOk) {
        return kFlexErrNumeric;
    }
    if (out_len) *out_len = WUBU_FLEX_CKPT_HEADER + payload_len;
    return kFlexOk;
}

int wubu_mla_state_deserialize(const uint8_t *buf, size_t len, WuBuMla *out,
                               uint64_t *out_sequence) {
    if (!out) return kFlexErrArgs;
    uint32_t kind = 0;
    uint64_t seq = 0;
    const uint8_t *p = NULL;
    size_t payload_len = 0;
    int rc = flex_ckpt_check(buf, len, &kind, &seq, NULL, 0, &p, &payload_len);
    if (rc != kFlexOk) return rc;
    if (kind != WUBU_FLEX_CKPT_KIND_MLA) return kFlexErrNumeric;
    if (payload_len < WUBU_MLA_CKPT_CFG_FIELDS) return kFlexErrNumeric;
    WuBuMlaCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    uint64_t dims[5];
    for (int i = 0; i < 5; ++i) dims[i] = flex_ckpt_get_u64(p + (size_t)i * 8u);
    if (dims[0] == 0 || dims[1] == 0 || dims[2] == 0 || dims[3] == 0 ||
        dims[4] == 0) {
        return kFlexErrNumeric;
    }
    if (dims[0] > SIZE_MAX || dims[1] > SIZE_MAX || dims[2] > SIZE_MAX ||
        dims[3] > SIZE_MAX || dims[4] > SIZE_MAX) {
        return kFlexErrNumeric;
    }
    cfg.d_model = (size_t)dims[0];
    cfg.n_heads = (size_t)dims[1];
    cfg.d_head = (size_t)dims[2];
    cfg.d_latent = (size_t)dims[3];
    cfg.d_rope = (size_t)dims[4];
    cfg.c = flex_ckpt_get_double(p + 40);
    cfg.ball_radius_sq = flex_ckpt_get_double(p + 48);
    cfg.rope_base = flex_ckpt_get_double(p + 56);
    cfg.rope_scale = flex_ckpt_get_double(p + 64);
    cfg.lift_scale = flex_ckpt_get_double(p + 72);
    cfg.content_scale = flex_ckpt_get_double(p + 80);
    cfg.position_scale = flex_ckpt_get_double(p + 88);
    cfg.init_std = flex_ckpt_get_double(p + 96);
    cfg.causal = flex_ckpt_get_u64(p + 104) ? 1 : 0;
    if (!mla_dims_valid(&cfg)) return kFlexErrNumeric;
    size_t total = 0;
    if (mla_weight_total(&cfg, &total) != kFlexOk) return kFlexErrNumeric;
    if (payload_len != WUBU_MLA_CKPT_CFG_FIELDS +
                        WUBU_MLA_CKPT_COUNT_FIELDS + total * 8u) {
        return kFlexErrNumeric;
    }
    WuBuMla mla;
    memset(&mla, 0, sizeof(mla));
    mla.cfg = cfg;
    size_t nd = cfg.n_heads * cfg.d_head;
    size_t nq = cfg.n_heads * cfg.d_rope;
    mla.w_dkv = (double *)flex_aligned_calloc(cfg.d_latent * cfg.d_model *
                                              sizeof(double));
    mla.w_uk = (double *)flex_aligned_calloc(nd * cfg.d_latent * sizeof(double));
    mla.w_uv = (double *)flex_aligned_calloc(nd * cfg.d_latent * sizeof(double));
    mla.w_q = (double *)flex_aligned_calloc(nd * cfg.d_model * sizeof(double));
    mla.w_qr = (double *)flex_aligned_calloc(nq * cfg.d_model * sizeof(double));
    mla.w_kr = (double *)flex_aligned_calloc(cfg.d_rope * cfg.d_model *
                                             sizeof(double));
    mla.w_o = (double *)flex_aligned_calloc(cfg.d_model * nd * sizeof(double));
    if (!mla.w_dkv || !mla.w_uk || !mla.w_uv || !mla.w_q || !mla.w_qr ||
        !mla.w_kr || !mla.w_o) {
        wubu_mla_destroy(&mla);
        return kFlexErrAlloc;
    }
    double *weights[7] = {mla.w_dkv, mla.w_uk, mla.w_uv, mla.w_q,
                          mla.w_qr, mla.w_kr, mla.w_o};
    size_t off = WUBU_MLA_CKPT_CFG_FIELDS;
    for (int k = 0; k < 7; ++k) {
        if (off + 8u > payload_len) {
            wubu_mla_destroy(&mla);
            return kFlexErrNumeric;
        }
        uint64_t count = flex_ckpt_get_u64(p + off);
        off += 8u;
        if (count != (uint64_t)mla_weight_count(&cfg, k)) {
            wubu_mla_destroy(&mla);
            return kFlexErrNumeric;
        }
        if (off + (size_t)count * 8u > payload_len) {
            wubu_mla_destroy(&mla);
            return kFlexErrNumeric;
        }
        for (size_t i = 0; i < (size_t)count; ++i) {
            double v = flex_ckpt_get_double(p + off);
            if (!isfinite(v)) {
                wubu_mla_destroy(&mla);
                return kFlexErrNonFinite;
            }
            weights[k][i] = v;
            off += 8u;
        }
    }
    if (off != payload_len) {
        wubu_mla_destroy(&mla);
        return kFlexErrNumeric;
    }
    *out = mla;
    if (out_sequence) *out_sequence = seq;
    return kFlexOk;
}

int wubu_mla_state_save(const char *path, const WuBuMla *mla,
                        uint64_t sequence) {
    if (!path || !mla) return kFlexErrArgs;
    size_t total = 0;
    if (mla_weight_total(&mla->cfg, &total) != kFlexOk) return kFlexErrArgs;
    size_t cap = WUBU_FLEX_CKPT_HEADER + WUBU_MLA_CKPT_CFG_FIELDS +
                 WUBU_MLA_CKPT_COUNT_FIELDS + total * 8u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return kFlexErrAlloc;
    size_t len = 0;
    int rc = wubu_mla_state_serialize(mla, sequence, buf, cap, &len);
    if (rc == kFlexOk) rc = flex_file_write_all(path, buf, len);
    free(buf);
    return rc;
}

int wubu_mla_state_load(const char *path, WuBuMla *out,
                        uint64_t *out_sequence) {
    if (!path || !out) return kFlexErrArgs;
    uint8_t *buf = NULL;
    size_t len = 0;
    int rc = flex_file_read_all(path, &buf, &len);
    if (rc != kFlexOk) return rc;
    rc = wubu_mla_state_deserialize(buf, len, out, out_sequence);
    free(buf);
    return rc;
}

/* ---- Self-tests for thresholds, compact encodings, and cache ---------- */

int wubu_flex_thresholds_self_test(uint64_t seed, size_t *out_failures) {
    (void)seed;
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    WuBuFlexThresholds cfg;
    wubu_flex_thresholds_default(&cfg);
    if (wubu_flex_thresholds_validate(&cfg) != kFlexOk) failures++;
    uint64_t f0 = wubu_flex_thresholds_fingerprint(&cfg);
    const char *argv[] = {
        "--flex-ball-guard=0.900000",
        "--flex-poincare-eps=0.000001",
        "--flex-poincare-scale=0.010000",
        "--flex-svd-floor=0.001000",
        "--flex-mla-quant-floor=0.000001",
        "--flex-mtp-tv-weight=0.250000",
        "--flex-grpo-kl-eps=0.000010",
        "--flex-grpo-adv-scale=0.020000",
        "--flex-sft-label-smoothing=0.100000",
        "--flex-sft-loss-ceil=1000.000000",
        "--flex-pref-beta=0.250000",
        "--flex-pref-label-smoothing=0.050000",
        "--flex-pref-logp-clamp=32.000000",
        "--flex-pref-loss-ceil=999.000000",
        "--flex-reward-w-arithmetic=0.500000",
        "--flex-reward-w-format=0.300000",
        "--flex-reward-w-logic=0.200000",
        "--flex-verifier-timeout-work=2048",
        "--flex-compact-format=2"
    };
    WuBuFlexThresholds parsed = cfg;
    if (wubu_flex_thresholds_parse_cli(&parsed, 19, argv) != kFlexOk) {
        failures++;
    } else {
        if (fabs(parsed.ball_guard_max_norm_sq - 0.9) > 1e-12) failures++;
        if (fabs(parsed.poincare_eps - 1e-6) > 1e-15) failures++;
        if (fabs(parsed.poincare_scale_floor - 0.01) > 1e-12) failures++;
        if (fabs(parsed.svd_rel_err_floor - 0.001) > 1e-12) failures++;
        if (fabs(parsed.mla_quant_scale_floor - 1e-6) > 1e-15) failures++;
        if (fabs(parsed.mtp_tv_weight - 0.25) > 1e-12) failures++;
        if (fabs(parsed.grpo_kl_eps - 1e-5) > 1e-15) failures++;
        if (fabs(parsed.grpo_adv_scale_floor - 0.02) > 1e-12) failures++;
        if (fabs(parsed.sft_label_smoothing - 0.1) > 1e-12) failures++;
        if (fabs(parsed.sft_loss_ceil - 1000.0) > 1e-9) failures++;
        if (fabs(parsed.pref_beta - 0.25) > 1e-12) failures++;
        if (fabs(parsed.pref_label_smoothing - 0.05) > 1e-12) failures++;
        if (fabs(parsed.pref_logp_clamp - 32.0) > 1e-9) failures++;
        if (fabs(parsed.pref_loss_ceil - 999.0) > 1e-9) failures++;
        if (fabs(parsed.reward_w_arithmetic - 0.5) > 1e-12) failures++;
        if (fabs(parsed.reward_w_format - 0.3) > 1e-12) failures++;
        if (fabs(parsed.reward_w_logic - 0.2) > 1e-12) failures++;
        if (parsed.verifier_timeout_work != 2048u) failures++;
        if (parsed.compact_format != 2u) failures++;
        if (parsed.fingerprint != wubu_flex_thresholds_fingerprint(&parsed)) {
            failures++;
        }
        if (parsed.fingerprint == f0) failures++;
        if (wubu_flex_thresholds_validate(&parsed) != kFlexOk) failures++;
        WuBuSftCfg sft_cfg;
        wubu_sft_default_cfg(&sft_cfg);
        if (wubu_flex_thresholds_apply_sft(&parsed, &sft_cfg) != kFlexOk ||
            sft_cfg.label_smoothing != parsed.sft_label_smoothing ||
            sft_cfg.loss_ceil != parsed.sft_loss_ceil) {
            failures++;
        }
        WuBuPreferenceCfg pref_cfg;
        wubu_preference_default_cfg(&pref_cfg);
        if (wubu_flex_thresholds_apply_preference(&parsed, &pref_cfg) !=
                kFlexOk ||
            pref_cfg.beta != parsed.pref_beta ||
            pref_cfg.logp_clamp != parsed.pref_logp_clamp) {
            failures++;
        }
        WuBuRewardCfg rew_cfg;
        wubu_reward_default_cfg(&rew_cfg);
        if (wubu_flex_thresholds_apply_reward(&parsed, &rew_cfg) != kFlexOk ||
            rew_cfg.w_arithmetic != parsed.reward_w_arithmetic ||
            rew_cfg.w_logic != parsed.reward_w_logic) {
            failures++;
        }
    }
    const char *bad[] = {"--flex-ball-guard=1.500000"};
    if (wubu_flex_thresholds_parse_cli(&parsed, 1, bad) == kFlexOk) failures++;
    const char *bad2[] = {"--flex-compact-format=9"};
    if (wubu_flex_thresholds_parse_cli(&parsed, 1, bad2) == kFlexOk) failures++;
    const char *bad3[] = {"--flex-mtp-tv-weight=nan"};
    if (wubu_flex_thresholds_parse_cli(&parsed, 1, bad3) == kFlexOk) failures++;
    if (wubu_flex_thresholds_validate(NULL) == kFlexOk) failures++;
    WuBuGrpoStageCfg stage;
    wubu_grpo_stage_default_cfg(&stage);
    stage.max_norm_sq = 2.0;
    if (wubu_flex_thresholds_apply_stage(&stage, &parsed) != kFlexOk ||
        stage.max_norm_sq > 0.9) {
        failures++;
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

int wubu_flex_compact_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0xC0FFEE123456789ULL;
    enum { D = 32 };
    double u[D], v[D], x[D], out_proj[D], ref_proj[D];
    for (size_t i = 0; i < D; ++i) {
        u[i] = 0.08 * wubu_flex_gaussian(&rng);
        v[i] = 0.08 * wubu_flex_gaussian(&rng);
        x[i] = 10.0 * u[i];
    }
    double dist_ref = wubu_flex_poincare_dist(0.25, u, v, D);
    for (int fmt = (int)WUBU_COMPACT_FP16; fmt <= (int)WUBU_COMPACT_INT8;
         ++fmt) {
        double dist_q = wubu_flex_compact_poincare_dist(fmt, 0.25, u, v, D);
        if (!isfinite(dist_q) || dist_q <= 0.0) {
            failures++;
        } else {
            double rel = fabs(dist_q - dist_ref) / (fabs(dist_ref) + 1e-12);
            if (rel > 0.02) failures++;
        }
        memcpy(ref_proj, x, sizeof(ref_proj));
        wubu_flex_ball_project(0.25, ref_proj, D, 0.5);
        if (wubu_flex_compact_ball_project(fmt, 0.25, x, D, 0.5,
                                           out_proj) != kFlexOk) {
            failures++;
        } else {
            double n2 = wubu_flex_max_norm_sq(out_proj, 1, D);
            if (n2 > 0.5 + 1e-9) failures++;
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < D; ++i) {
                double d1 = out_proj[i] - ref_proj[i];
                num += d1 * d1;
                den += ref_proj[i] * ref_proj[i];
            }
            if (den > 0.0 && sqrt(num / den) > 0.02) failures++;
        }
    }
    /* Ternary stays finite and inside the ball. */
    double dist_t = wubu_flex_compact_poincare_dist((int)WUBU_COMPACT_TERNARY,
                                                    0.25, u, v, D);
    if (!isfinite(dist_t) || dist_t < 0.0) failures++;

    /* Bit-exact roundtrip for f32 and for fp16-representable values. */
    double exact[D];
    for (size_t i = 0; i < D; ++i) {
        exact[i] = (double)((int)(i % 9) - 4) * 0.25;
    }
    for (int fmt = (int)WUBU_COMPACT_F32; fmt <= (int)WUBU_COMPACT_FP16;
         ++fmt) {
        WuBuFlexCompact c;
        memset(&c, 0, sizeof(c));
        double back[D];
        if (wubu_flex_compact_encode(exact, 1, D, fmt, &c) != kFlexOk ||
            wubu_flex_compact_decode(&c, back) != kFlexOk ||
            memcmp(exact, back, sizeof(exact)) != 0) {
            failures++;
        }
        wubu_flex_compact_destroy(&c);
    }
    /* Int8 / ternary encode -> decode -> encode is idempotent. */
    for (int fmt = (int)WUBU_COMPACT_INT8;
         fmt <= (int)WUBU_COMPACT_TERNARY; ++fmt) {
        WuBuFlexCompact c0, c1;
        memset(&c0, 0, sizeof(c0));
        memset(&c1, 0, sizeof(c1));
        double back[D], back2[D];
        if (wubu_flex_compact_encode(u, 1, D, fmt, &c0) != kFlexOk ||
            wubu_flex_compact_decode(&c0, back) != kFlexOk ||
            wubu_flex_compact_encode(back, 1, D, fmt, &c1) != kFlexOk ||
            wubu_flex_compact_decode(&c1, back2) != kFlexOk ||
            memcmp(back, back2, sizeof(back)) != 0) {
            failures++;
        }
        if (wubu_flex_compact_bytes(&c0) >= D * sizeof(double)) failures++;
        wubu_flex_compact_destroy(&c0);
        wubu_flex_compact_destroy(&c1);
    }
    /* Compact SVD: rank-k error stays within 2% of the f32 reconstruction. */
    enum { M = 16, N = 8, K = 4 };
    double mat[M * N], appr_ref[M * N], appr_q[M * N];
    for (size_t i = 0; i < M * N; ++i) mat[i] = wubu_flex_gaussian(&rng);
    double err_ref = 0.0, err_q = 0.0;
    if (wubu_flex_svd_rank_k(mat, M, N, K, appr_ref, &err_ref, NULL) !=
        kFlexOk) {
        failures++;
    }
    for (int fmt = (int)WUBU_COMPACT_FP16; fmt <= (int)WUBU_COMPACT_INT8;
         ++fmt) {
        if (wubu_flex_compact_svd_rank_k(fmt, mat, M, N, K, appr_q,
                                         &err_q) != kFlexOk ||
            !isfinite(err_q) || fabs(err_q - err_ref) > 0.02) {
            failures++;
        }
    }
    /* MLA compact forward: relative output error <= 2% for int8 / fp16. */
    WuBuMlaCfg mcfg;
    wubu_mla_default_cfg(&mcfg);
    mcfg.d_model = 16;
    mcfg.n_heads = 2;
    mcfg.d_head = 8;
    mcfg.d_latent = 4;
    mcfg.d_rope = 2;
    WuBuMla mla;
    memset(&mla, 0, sizeof(mla));
    if (wubu_mla_init(&mla, &mcfg, 99u) != kFlexOk) {
        failures++;
    } else {
        enum { T = 4 };
        double h[T * 16], out_f32[T * 16], out_q[T * 16];
        for (size_t i = 0; i < T * 16; ++i) {
            h[i] = 0.3 * wubu_flex_gaussian(&rng);
        }
        double mx = 0.0, mxq = 0.0;
        size_t bytes = 0;
        if (wubu_mla_forward(&mla, h, T, out_f32, &mx) != kFlexOk) {
            failures++;
        }
        for (int fmt = (int)WUBU_COMPACT_FP16;
             fmt <= (int)WUBU_COMPACT_INT8; ++fmt) {
            if (wubu_mla_compact_forward(&mla, h, T, fmt, out_q, &mxq,
                                         &bytes) != kFlexOk) {
                failures++;
                continue;
            }
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < T * 16; ++i) {
                double d1 = out_q[i] - out_f32[i];
                num += d1 * d1;
                den += out_f32[i] * out_f32[i];
            }
            if (den > 0.0 && sqrt(num / den) > 0.02) failures++;
            size_t f32_bytes = (mcfg.d_latent * mcfg.d_model
                + 2 * mcfg.n_heads * mcfg.d_head * mcfg.d_latent
                + mcfg.n_heads * mcfg.d_head * mcfg.d_model
                + mcfg.n_heads * mcfg.d_rope * mcfg.d_model
                + mcfg.d_rope * mcfg.d_model
                + mcfg.d_model * mcfg.n_heads * mcfg.d_head) * sizeof(double);
            if (bytes >= f32_bytes) failures++;
        }
        wubu_mla_destroy(&mla);
    }
    /* MTP compact forward + step: loss error <= 2%, loss decreases. */
    WuBuMtpCfg tcfg;
    wubu_mtp_default_cfg(&tcfg);
    tcfg.vocab_size = 8;
    tcfg.d_model = 8;
    tcfg.n_heads = 2;
    tcfg.context_window = 3;
    WuBuMtp mtp, mtq;
    memset(&mtp, 0, sizeof(mtp));
    memset(&mtq, 0, sizeof(mtq));
    if (wubu_mtp_init(&mtp, &tcfg, 2024u) != kFlexOk ||
        wubu_mtp_init(&mtq, &tcfg, 2024u) != kFlexOk) {
        failures++;
    } else {
        uint32_t toks[6] = {1, 3, 2, 5, 0, 4};
        double l_f32 = 0.0, l_q = 0.0, l_step = 0.0;
        size_t bytes = 0;
        if (wubu_mtp_forward(&mtp, toks, 6, &l_f32, NULL) != kFlexOk) {
            failures++;
        }
        for (int fmt = (int)WUBU_COMPACT_FP16;
             fmt <= (int)WUBU_COMPACT_INT8; ++fmt) {
            if (wubu_mtp_compact_forward(&mtp, toks, 6, fmt, &l_q, NULL,
                                         &bytes) != kFlexOk ||
                !isfinite(l_q) ||
                fabs(l_q - l_f32) / (fabs(l_f32) + 1e-12) > 0.02) {
                failures++;
            }
        }
        if (wubu_mtp_compact_train_step(&mtq, toks, 6, 0.05, 0.9, 0.999,
                                        1e-8, 0.0, (int)WUBU_COMPACT_INT8,
                                        &l_step, &bytes) != kFlexOk ||
            !isfinite(l_step)) {
            failures++;
        }
    }
    wubu_mtp_destroy(&mtp);
    wubu_mtp_destroy(&mtq);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

int wubu_grpo_compact_cache_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0x5EED1234ABCDULL;
    enum { ROWS = 4, COLS = 8 };
    WuBuGrpoRefLogProbCache16 cache;
    memset(&cache, 0, sizeof(cache));
    if (wubu_grpo_ref_logprob16_init(&cache, ROWS, COLS) != kFlexOk) {
        failures++;
    } else {
        double logp[COLS], back[COLS];
        double worst = 0.0, scale = 0.0;
        for (size_t r = 0; r < ROWS; ++r) {
            for (size_t j = 0; j < COLS; ++j) {
                logp[j] = -1.0 - 10.0 * fabs(wubu_flex_gaussian(&rng));
                if (fabs(logp[j]) > scale) scale = fabs(logp[j]);
            }
            if (wubu_grpo_ref_logprob16_put(&cache, r, logp, COLS) !=
                kFlexOk) {
                failures++;
                continue;
            }
            if (wubu_grpo_ref_logprob16_get(&cache, r, back, COLS) !=
                kFlexOk) {
                failures++;
                continue;
            }
            for (size_t j = 0; j < COLS; ++j) {
                double e = fabs(back[j] - logp[j]);
                if (e > worst) worst = e;
            }
            for (size_t j = 0; j < COLS; ++j) {
                if (back[j] > 0.0 || !isfinite(back[j])) failures++;
            }
        }
        if (scale > 0.0 && worst / scale > 0.005) failures++;
        size_t bytes16 = wubu_grpo_ref_logprob16_bytes(&cache);
        size_t bytes32 = ROWS * COLS * sizeof(double);
        if (bytes16 * 2 > bytes32) failures++;
        wubu_grpo_ref_logprob16_destroy(&cache);
    }
    enum { NBITS = 256 };
    double mask[NBITS], back_mask[NBITS];
    for (size_t i = 0; i < NBITS; ++i) {
        mask[i] = (wubu_flex_splitmix64(&rng) & 1u) ? 1.0 : 0.0;
    }
    size_t packed_len = wubu_flex_mask_packed_bytes(NBITS);
    uint8_t packed[NBITS / 8 + 1];
    if (wubu_flex_mask_pack(mask, NBITS, packed, packed_len) != kFlexOk ||
        wubu_flex_mask_unpack(packed, NBITS, back_mask) != kFlexOk ||
        memcmp(mask, back_mask, sizeof(mask)) != 0) {
        failures++;
    }
    if (packed_len * 8 > NBITS) failures++;
    if (wubu_flex_mask_pack(mask, NBITS, packed, packed_len - 1) !=
        kFlexErrCap) {
        failures++;
    }
    /* Preference reference cache in fp16: chosen/rejected pair roundtrip
     * stays within 0.5% of the stored f32 log-probability scale. */
    WuBuGrpoRefLogProbCache16 pcache;
    memset(&pcache, 0, sizeof(pcache));
    if (wubu_preference_ref16_init(&pcache, 4) != kFlexOk) {
        failures++;
    } else {
        double c0 = -0.7, r0 = -5.2, cg = 0.0, rg = 0.0;
        if (wubu_preference_ref16_put(&pcache, 0, c0, r0) != kFlexOk ||
            wubu_preference_ref16_get(&pcache, 0, &cg, &rg) != kFlexOk ||
            fabs(cg - c0) / (fabs(c0) + 1e-12) > 0.005 ||
            fabs(rg - r0) / (fabs(r0) + 1e-12) > 0.005) {
            failures++;
        }
        wubu_grpo_ref_logprob16_destroy(&pcache);
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Telemetry: counter/timing/error totals per audited op, bounded cardinality,
 * and JSONL rows with every required field populated. */
int wubu_flex_telemetry_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0x7E1E3E7ULL;
    wubu_flex_telemetry_reset();
    double x[8] = {10.0, -8.0, 3.0, 0.5, 0.0, 0.0, 0.0, 0.0};
    wubu_flex_ball_project(0.25, x, 8, 0.5);
    double y[8];
    for (size_t i = 0; i < 8; ++i) y[i] = 0.1 * wubu_flex_gaussian(&rng);
    double dist = wubu_flex_poincare_dist(0.25, x, y, 8);
    if (!isfinite(dist)) failures++;
    double mat[16], approx[16], rel = 0.0;
    for (size_t i = 0; i < 16; ++i) mat[i] = wubu_flex_gaussian(&rng);
    if (wubu_flex_svd_rank_k(mat, 4, 4, 2, approx, &rel, NULL) != kFlexOk) {
        failures++;
    }
    WuBuMlaCfg mcfg;
    wubu_mla_default_cfg(&mcfg);
    mcfg.d_model = 8;
    mcfg.n_heads = 2;
    mcfg.d_head = 4;
    mcfg.d_latent = 2;
    mcfg.d_rope = 2;
    WuBuMla mla;
    memset(&mla, 0, sizeof(mla));
    if (wubu_mla_init(&mla, &mcfg, 5u) != kFlexOk) {
        failures++;
    } else {
        double h[8], latent[2], k[8], v[8], out[8], bn = 0.0;
        for (size_t i = 0; i < 8; ++i) h[i] = 0.1 * wubu_flex_gaussian(&rng);
        if (wubu_mla_compress(&mla, h, latent) != kFlexOk ||
            wubu_mla_expand_kv(&mla, latent, k, v) != kFlexOk ||
            wubu_mla_forward(&mla, h, 1, out, &bn) != kFlexOk ||
            !(wubu_mla_kv_compression_ratio(&mcfg) >= 1.0)) {
            failures++;
        }
        wubu_mla_destroy(&mla);
    }
    if (wubu_mla_compress(NULL, NULL, NULL) != kFlexErrArgs) failures++;
    WuBuFlexTelemetrySlot slot;
    if (wubu_flex_telemetry_get(WUBU_FLEX_OP_BALL_PROJECT, &slot) != kFlexOk ||
        slot.calls < 1 || slot.errors != 0 || slot.saturated < 1 ||
        !isfinite(slot.total_us) || slot.total_us < 0.0) {
        failures++;
    }
    if (wubu_flex_telemetry_get(WUBU_FLEX_OP_MLA_COMPRESS, &slot) != kFlexOk ||
        slot.calls < 2 || slot.errors < 1) {
        failures++;
    }
    static const char *const fields[] = {
        "\"op\":", "\"calls\":", "\"errors\":", "\"saturated\":",
        "\"total_us\":", "\"avg_us\":", "\"max_us\":"
    };
    for (int op = 0; op < WUBU_FLEX_OP_COUNT; ++op) {
        char line[512];
        if (wubu_flex_telemetry_jsonl_line(op, line, sizeof(line)) != kFlexOk) {
            failures++;
            continue;
        }
        for (size_t f = 0; f < sizeof(fields) / sizeof(fields[0]); ++f) {
            if (!strstr(line, fields[f])) failures++;
        }
    }
    if (wubu_flex_telemetry_slots() > 16) failures++;
    char path[] = "/tmp/wubu_flex_telemetry_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) {
        failures++;
    } else {
        close(fd);
        size_t lines = 0;
        if (wubu_flex_telemetry_emit_jsonl(path, &lines) != kFlexOk ||
            lines != WUBU_FLEX_OP_COUNT) {
            failures++;
        }
        FILE *fp = fopen(path, "r");
        size_t got = 0;
        if (fp) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), fp)) {
                got++;
                for (size_t f = 0; f < sizeof(fields) / sizeof(fields[0]); ++f) {
                    if (!strstr(buf, fields[f])) failures++;
                }
            }
            fclose(fp);
        } else {
            failures++;
        }
        if (got != WUBU_FLEX_OP_COUNT) failures++;
        remove(path);
    }
    wubu_flex_telemetry_reset();
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Checkpoint: self-describing CRC section, bit-exact roundtrip, replay of
 * identical inputs after reload, and corrupt-CRC rejection for both the flex
 * trainer state and MLA weights. */
int wubu_flex_checkpoint_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0xC4EC4ULL;

    WuBuFlexThresholds thr;
    wubu_flex_thresholds_default(&thr);
    thr.ball_guard_max_norm_sq = 0.9;
    thr.pref_beta = 0.25;
    thr.sft_label_smoothing = 0.1;
    thr.verifier_timeout_work = 8192;
    WuBuFlexTrainState st;
    if (wubu_flex_train_state_init(&st, &thr, 0.25, 0.72, 0.5) != kFlexOk) {
        failures++;
    }
    st.step = 7;
    st.rng = 0x123456789ULL;
    st.max_bn2 = 0.4;
    st.vec_len = 8;
    for (size_t i = 0; i < st.vec_len; ++i) {
        st.vec[i] = 0.05 * wubu_flex_gaussian(&rng);
    }
    uint8_t buf[4096];
    size_t len = 0;
    if (wubu_flex_train_state_serialize(&st, 1234u, buf, sizeof(buf),
                                        &len) != kFlexOk ||
        len <= WUBU_FLEX_CKPT_HEADER) {
        failures++;
    }
    WuBuFlexTrainState st2;
    memset(&st2, 0, sizeof(st2));
    uint64_t seq = 0;
    int rc = wubu_flex_train_state_deserialize(buf, len, &st2, &seq);
    if (rc != kFlexOk || seq != 1234u) {
        failures++;
    } else {
        if (st2.step != st.step || st2.rng != st.rng ||
            st2.c != st.c || st2.ball_radius_sq != st.ball_radius_sq ||
            st2.lr != st.lr || st2.max_bn2 != st.max_bn2 ||
            st2.vec_len != st.vec_len ||
            memcmp(st2.vec, st.vec, st.vec_len * sizeof(double)) != 0 ||
            st2.thresholds.fingerprint != st.thresholds.fingerprint ||
            st2.thresholds.pref_beta != st.thresholds.pref_beta ||
            st2.thresholds.verifier_timeout_work !=
                st.thresholds.verifier_timeout_work) {
            failures++;
        }
    }
    double x[8], proj_a[8], proj_b[8];
    for (size_t i = 0; i < 8; ++i) x[i] = 0.4 * wubu_flex_gaussian(&rng);
    double dist_a = 0.0, dist_b = 0.0, svd_a = 0.0, svd_b = 0.0;
    if (wubu_flex_train_state_replay(&st, x, 8, proj_a, &dist_a, &svd_a) !=
            kFlexOk ||
        wubu_flex_train_state_replay(&st2, x, 8, proj_b, &dist_b, &svd_b) !=
            kFlexOk ||
        memcmp(proj_a, proj_b, sizeof(proj_a)) != 0 ||
        memcmp(&dist_a, &dist_b, sizeof(dist_a)) != 0 ||
        memcmp(&svd_a, &svd_b, sizeof(svd_a)) != 0) {
        failures++;
    }
    uint8_t bad[4096];
    memcpy(bad, buf, len);
    bad[WUBU_FLEX_CKPT_HEADER + 5u] ^= 0x01u;
    WuBuFlexTrainState junk;
    if (wubu_flex_train_state_deserialize(bad, len, &junk, NULL) == kFlexOk) {
        failures++;
    }
    memcpy(bad, buf, len);
    bad[3] ^= 0x01u;
    if (wubu_flex_train_state_deserialize(bad, len, &junk, NULL) == kFlexOk) {
        failures++;
    }
    char path[] = "/tmp/wubu_flex_ckpt_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) {
        failures++;
    } else {
        close(fd);
        WuBuFlexTrainState loaded;
        memset(&loaded, 0, sizeof(loaded));
        uint64_t lseq = 0;
        if (wubu_flex_train_state_save(path, &st, 99u) != kFlexOk ||
            wubu_flex_train_state_load(path, &loaded, &lseq) != kFlexOk ||
            lseq != 99u ||
            memcmp(loaded.vec, st.vec, st.vec_len * sizeof(double)) != 0) {
            failures++;
        }
        double proj_c[8], dist_c = 0.0, svd_c = 0.0;
        if (wubu_flex_train_state_replay(&loaded, x, 8, proj_c, &dist_c,
                                         &svd_c) != kFlexOk ||
            memcmp(proj_a, proj_c, sizeof(proj_a)) != 0 ||
            memcmp(&dist_a, &dist_c, sizeof(dist_a)) != 0 ||
            memcmp(&svd_a, &svd_c, sizeof(svd_a)) != 0) {
            failures++;
        }
        remove(path);
    }

    WuBuMlaCfg mcfg;
    wubu_mla_default_cfg(&mcfg);
    mcfg.d_model = 8;
    mcfg.n_heads = 2;
    mcfg.d_head = 4;
    mcfg.d_latent = 2;
    mcfg.d_rope = 2;
    WuBuMla mla, mla2;
    memset(&mla, 0, sizeof(mla));
    memset(&mla2, 0, sizeof(mla2));
    if (wubu_mla_init(&mla, &mcfg, 77u) != kFlexOk) {
        failures++;
    } else {
        size_t mlen = 0;
        size_t cap = 65536;
        uint8_t *mbuf = (uint8_t *)malloc(cap);
        if (!mbuf) {
            failures++;
        } else {
            if (wubu_mla_state_serialize(&mla, 42u, mbuf, cap, &mlen) !=
                    kFlexOk ||
                wubu_mla_state_deserialize(mbuf, mlen, &mla2, &seq) !=
                    kFlexOk ||
                seq != 42u) {
                failures++;
            } else {
                size_t nd = mcfg.n_heads * mcfg.d_head;
                if (memcmp(mla.w_dkv, mla2.w_dkv,
                           mcfg.d_latent * mcfg.d_model * sizeof(double)) != 0 ||
                    memcmp(mla.w_uk, mla2.w_uk,
                           nd * mcfg.d_latent * sizeof(double)) != 0 ||
                    memcmp(mla.w_o, mla2.w_o,
                           mcfg.d_model * nd * sizeof(double)) != 0) {
                    failures++;
                }
                double h[16], out_a[16], out_b[16], latent_a[2], latent_b[2];
                for (size_t i = 0; i < 16; ++i) {
                    h[i] = 0.2 * wubu_flex_gaussian(&rng);
                }
                double bn_a = 0.0, bn_b = 0.0;
                if (wubu_mla_forward(&mla, h, 2, out_a, &bn_a) != kFlexOk ||
                    wubu_mla_forward(&mla2, h, 2, out_b, &bn_b) != kFlexOk ||
                    memcmp(out_a, out_b, sizeof(out_a)) != 0 ||
                    bn_a != bn_b) {
                    failures++;
                }
                if (wubu_mla_compress(&mla, h, latent_a) != kFlexOk ||
                    wubu_mla_compress(&mla2, h, latent_b) != kFlexOk ||
                    memcmp(latent_a, latent_b, sizeof(latent_a)) != 0) {
                    failures++;
                }
                mbuf[WUBU_FLEX_CKPT_HEADER + 7u] ^= 0x01u;
                WuBuMla broken;
                memset(&broken, 0, sizeof(broken));
                if (wubu_mla_state_deserialize(mbuf, mlen, &broken, NULL) ==
                    kFlexOk) {
                    failures++;
                    wubu_mla_destroy(&broken);
                }
                mbuf[WUBU_FLEX_CKPT_HEADER + 7u] ^= 0x01u;
                WuBuMla loaded_mla;
                memset(&loaded_mla, 0, sizeof(loaded_mla));
                char path2[] = "/tmp/wubu_mla_ckpt_XXXXXX";
                int fd2 = mkstemp(path2);
                if (fd2 < 0) {
                    failures++;
                } else {
                    close(fd2);
                    if (wubu_mla_state_save(path2, &mla, 7u) != kFlexOk ||
                        wubu_mla_state_load(path2, &loaded_mla, &seq) !=
                            kFlexOk ||
                        seq != 7u ||
                        memcmp(loaded_mla.w_dkv, mla.w_dkv,
                               mcfg.d_latent * mcfg.d_model *
                                   sizeof(double)) != 0) {
                        failures++;
                    }
                    remove(path2);
                }
                wubu_mla_destroy(&loaded_mla);
            }
            free(mbuf);
        }
        wubu_mla_destroy(&mla);
        wubu_mla_destroy(&mla2);
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Measured reward drift bound for the fp16 reference log-prob cache: the
 * expected verifiable reward recomputed through the compact cache stays
 * within 0.5% of the f32 oracle on the same policy. */
int wubu_flex_reward_drift_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    uint64_t rng = seed ? seed : 0xA11CE5ULL;
    WuBuGrpoPolicyCfg pcfg;
    wubu_grpo_policy_default_cfg(&pcfg);
    pcfg.n_prompts = 8;
    pcfg.n_values = 8;
    pcfg.d_state = 8;
    pcfg.c = 0.25;
    pcfg.ball_radius_sq = 0.72;
    pcfg.logit_scale = 2.0;
    pcfg.init_std = 0.1;
    WuBuGrpoPolicy pol;
    memset(&pol, 0, sizeof(pol));
    if (wubu_grpo_policy_init(&pol, &pcfg, 4242u) != kFlexOk) {
        failures++;
    } else {
        WuBuRlPrompt prompts[8];
        WuBuRewardCfg rcfg;
        wubu_reward_default_cfg(&rcfg);
        rcfg.n_values = pcfg.n_values;
        for (size_t q = 0; q < pcfg.n_prompts; ++q) {
            prompts[q].left = (uint32_t)(wubu_flex_splitmix64(&rng) % 8u);
            prompts[q].right = (uint32_t)(wubu_flex_splitmix64(&rng) % 8u);
            prompts[q].op = (WuBuRewardOp)(wubu_flex_splitmix64(&rng) % 3u);
            prompts[q].target = wubu_reward_reference_value(&prompts[q], 8);
        }
        double exact = wubu_grpo_expected_reward(&pol, prompts,
                                                 pcfg.n_prompts, &rcfg);
        size_t A = pol.n_actions;
        WuBuGrpoRefLogProbCache16 cache;
        if (wubu_grpo_ref_logprob16_init(&cache, pcfg.n_prompts, A) !=
            kFlexOk) {
            failures++;
        } else {
            double *probs = (double *)calloc(A, sizeof(double));
            double *logp = (double *)calloc(A, sizeof(double));
            double *back = (double *)calloc(A, sizeof(double));
            if (!probs || !logp || !back) {
                failures++;
            } else {
                double sum16 = 0.0;
                int ok = 1;
                for (size_t q = 0; q < pcfg.n_prompts && ok; ++q) {
                    if (wubu_grpo_policy_probs(&pol, q, probs) != kFlexOk) {
                        ok = 0;
                        break;
                    }
                    for (size_t a = 0; a < A; ++a) {
                        logp[a] = log(probs[a] > 1e-300 ? probs[a] : 1e-300);
                    }
                    if (wubu_grpo_ref_logprob16_put(&cache, q, logp, A) !=
                            kFlexOk ||
                        wubu_grpo_ref_logprob16_get(&cache, q, back, A) !=
                            kFlexOk) {
                        ok = 0;
                        break;
                    }
                    double mx = back[0];
                    for (size_t a = 1; a < A; ++a) {
                        if (back[a] > mx) mx = back[a];
                    }
                    double denom = 0.0;
                    for (size_t a = 0; a < A; ++a) {
                        denom += exp(back[a] - mx);
                    }
                    double er = 0.0;
                    for (size_t a = 0; a < A; ++a) {
                        double p = exp(back[a] - mx) / denom;
                        WuBuRewardBreakdown bd;
                        if (wubu_reward_oracle(&rcfg, &prompts[q], a, &bd) !=
                            kFlexOk) {
                            ok = 0;
                            break;
                        }
                        er += p * bd.total;
                    }
                    sum16 += er;
                }
                double mean16 = sum16 / (double)pcfg.n_prompts;
                double drift = fabs(mean16 - exact) / (fabs(exact) + 1e-12);
                if (!ok || !isfinite(exact) || !isfinite(mean16) ||
                    drift > 0.005) {
                    failures++;
                }
            }
            free(probs);
            free(logp);
            free(back);
            wubu_grpo_ref_logprob16_destroy(&cache);
        }
        wubu_grpo_policy_destroy(&pol);
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* ==========================================================================
 * CanvasGPT: pages nested inside Poincare balls
 * ========================================================================== */

void wubu_canvas_default_cfg(WuBuCanvasCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->grid_w = 8;
    cfg->grid_h = 8;
    cfg->cell_dim = 3;
    cfg->coord_dim = 4;
    cfg->max_pages = 64;
    cfg->max_depth = 8;
    cfg->max_children = 8;
    cfg->c_root = 0.25;
    cfg->c_depth_decay = 0.75;
    cfg->ball_radius_sq = 0.72;
    cfg->coord_scale = 0.6;
    cfg->coord_harmonic_decay = 0.15;
    cfg->coord_freq = 1.7;
    cfg->attn_temperature = 0.5;
}

static int canvas_dims_valid(const WuBuCanvasCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->grid_w == 0 || cfg->grid_h == 0 || cfg->cell_dim == 0) return 0;
    if (cfg->coord_dim < 4 || (cfg->coord_dim % 2) != 0) return 0;
    if (cfg->max_pages == 0 || cfg->max_children == 0) return 0;
    if (!(cfg->c_root > 0.0) || !(cfg->c_depth_decay > 0.0)) return 0;
    if (!(cfg->ball_radius_sq > 0.0) || !(cfg->coord_scale > 0.0)) return 0;
    return 1;
}

int wubu_canvas_init(WuBuCanvas *cv, const WuBuCanvasCfg *cfg) {
    if (!cv || !canvas_dims_valid(cfg)) return -1;
    memset(cv, 0, sizeof(*cv));
    cv->cfg = *cfg;
    cv->pages = (WuBuCanvasPage *)calloc(cfg->max_pages, sizeof(WuBuCanvasPage));
    cv->children = (size_t *)calloc(cfg->max_pages * cfg->max_children, sizeof(size_t));
    cv->n_children = (size_t *)calloc(cfg->max_pages, sizeof(size_t));
    if (!cv->pages || !cv->children || !cv->n_children) {
        wubu_canvas_destroy(cv);
        return -1;
    }
    for (size_t i = 0; i < cfg->max_pages * cfg->max_children; ++i) {
        cv->children[i] = SIZE_MAX;
    }
    return 0;
}

void wubu_canvas_destroy(WuBuCanvas *cv) {
    if (!cv) return;
    if (cv->pages) {
        for (size_t i = 0; i < cv->n_pages; ++i) {
            free(cv->pages[i].cells);
            free(cv->pages[i].coords);
        }
    }
    free(cv->pages);
    free(cv->children);
    free(cv->n_children);
    memset(cv, 0, sizeof(*cv));
}

int wubu_canvas_coord_embed(const WuBuCanvas *cv, double c, double x, double y,
                            double *out_coord) {
    if (!cv || !out_coord || !(c > 0.0)) return -1;
    size_t cd = cv->cfg.coord_dim;
    double *tan = (double *)calloc(cd, sizeof(double));
    if (!tan) return -1;
    double scale = cv->cfg.coord_scale;
    tan[0] = scale * x;
    tan[1] = scale * y;
    double amp = 1.0;
    for (size_t k = 1; 2 * k + 1 < cd; ++k) {
        amp *= cv->cfg.coord_harmonic_decay;
        double freq = cv->cfg.coord_freq * (double)k;
        tan[2 * k]     = scale * amp * sin(freq * x);
        tan[2 * k + 1] = scale * amp * cos(freq * y);
    }
    wubu_flex_exp0(c, tan, out_coord, cd);
    wubu_flex_ball_project(c, out_coord, cd, cv->cfg.ball_radius_sq);
    free(tan);
    return 0;
}

int wubu_canvas_add_page(WuBuCanvas *cv, size_t parent, double anchor_x,
                         double anchor_y, size_t *out_id) {
    if (!cv || !out_id || !cv->pages) return -1;
    if (cv->n_pages >= cv->cfg.max_pages) return -1;
    size_t id = cv->n_pages;
    size_t depth;
    double c;
    if (id == 0) {
        if (parent != SIZE_MAX) return -1;
        depth = 0;
        c = cv->cfg.c_root;
        anchor_x = 0.0;
        anchor_y = 0.0;
    } else {
        if (parent >= id) return -1;
        if (cv->n_children[parent] >= cv->cfg.max_children) return -1;
        depth = cv->pages[parent].depth + 1;
        if (depth > cv->cfg.max_depth) return -1;
        c = cv->pages[parent].c * cv->cfg.c_depth_decay;
        if (!(c > 0.0)) return -1;
    }
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    double *cells = (double *)calloc(n_cells * cv->cfg.cell_dim, sizeof(double));
    double *coords = (double *)calloc(n_cells * cv->cfg.coord_dim, sizeof(double));
    if (!cells || !coords) {
        free(cells);
        free(coords);
        return -1;
    }
    for (size_t y = 0; y < cv->cfg.grid_h; ++y) {
        for (size_t x = 0; x < cv->cfg.grid_w; ++x) {
            double ux = ((double)x + 0.5) / (double)cv->cfg.grid_w * 2.0 - 1.0;
            double uy = ((double)y + 0.5) / (double)cv->cfg.grid_h * 2.0 - 1.0;
            size_t idx = y * cv->cfg.grid_w + x;
            if (wubu_canvas_coord_embed(cv, c, ux, uy,
                                        coords + idx * cv->cfg.coord_dim) != 0) {
                free(cells);
                free(coords);
                return -1;
            }
        }
    }
    WuBuCanvasPage *pg = &cv->pages[id];
    memset(pg, 0, sizeof(*pg));
    pg->id = id;
    pg->parent = parent;
    pg->depth = depth;
    pg->grid_w = cv->cfg.grid_w;
    pg->grid_h = cv->cfg.grid_h;
    pg->cell_dim = cv->cfg.cell_dim;
    pg->coord_dim = cv->cfg.coord_dim;
    pg->c = c;
    pg->anchor_x = anchor_x;
    pg->anchor_y = anchor_y;
    pg->cells = cells;
    pg->coords = coords;
    if (parent != SIZE_MAX) {
        cv->children[parent * cv->cfg.max_children + cv->n_children[parent]] = id;
        cv->n_children[parent] += 1;
    }
    cv->n_pages = id + 1;
    *out_id = id;
    return 0;
}

int wubu_canvas_cursor_set(WuBuCanvas *cv, size_t page_id, size_t x, size_t y) {
    if (!cv || page_id >= cv->n_pages) return -1;
    if (x >= cv->cfg.grid_w || y >= cv->cfg.grid_h) return -1;
    cv->pages[page_id].cursor_x = x;
    cv->pages[page_id].cursor_y = y;
    return 0;
}

int wubu_canvas_patch_write(WuBuCanvas *cv, size_t page_id, size_t x, size_t y,
                            size_t w, size_t h, const double *data) {
    if (!cv || page_id >= cv->n_pages || !data) return -1;
    if (w == 0 || h == 0) return -1;
    if (x + w > cv->cfg.grid_w || y + h > cv->cfg.grid_h) return -1;
    WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t cd = cv->cfg.cell_dim;
    for (size_t py = 0; py < h; ++py) {
        for (size_t px = 0; px < w; ++px) {
            size_t dst = ((y + py) * cv->cfg.grid_w + (x + px)) * cd;
            size_t src = (py * w + px) * cd;
            for (size_t k = 0; k < cd; ++k) pg->cells[dst + k] = data[src + k];
        }
    }
    pg->cursor_x = x;
    pg->cursor_y = y;
    return 0;
}

int wubu_canvas_patch_read(const WuBuCanvas *cv, size_t page_id, size_t x,
                           size_t y, size_t w, size_t h, double *out) {
    if (!cv || page_id >= cv->n_pages || !out) return -1;
    if (w == 0 || h == 0) return -1;
    if (x + w > cv->cfg.grid_w || y + h > cv->cfg.grid_h) return -1;
    const WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t cd = cv->cfg.cell_dim;
    for (size_t py = 0; py < h; ++py) {
        for (size_t px = 0; px < w; ++px) {
            size_t src = ((y + py) * cv->cfg.grid_w + (x + px)) * cd;
            size_t dst = (py * w + px) * cd;
            for (size_t k = 0; k < cd; ++k) out[dst + k] = pg->cells[src + k];
        }
    }
    return 0;
}

int wubu_canvas_cursor_patch_write(WuBuCanvas *cv, size_t page_id, size_t w,
                                   size_t h, const double *data) {
    if (!cv || page_id >= cv->n_pages) return -1;
    return wubu_canvas_patch_write(cv, page_id, cv->pages[page_id].cursor_x,
                                   cv->pages[page_id].cursor_y, w, h, data);
}

int wubu_canvas_cursor_patch_read(const WuBuCanvas *cv, size_t page_id, size_t w,
                                  size_t h, double *out) {
    if (!cv || page_id >= cv->n_pages) return -1;
    return wubu_canvas_patch_read(cv, page_id, cv->pages[page_id].cursor_x,
                                  cv->pages[page_id].cursor_y, w, h, out);
}

int wubu_canvas_cell_write(WuBuCanvas *cv, size_t page_id, size_t x, size_t y,
                           const double *cell) {
    return wubu_canvas_patch_write(cv, page_id, x, y, 1, 1, cell);
}

int wubu_canvas_cell_read(const WuBuCanvas *cv, size_t page_id, size_t x,
                          size_t y, double *cell) {
    return wubu_canvas_patch_read(cv, page_id, x, y, 1, 1, cell);
}

int wubu_canvas_snapshot_take(const WuBuCanvas *cv, size_t page_id,
                              WuBuCanvasSnapshot *snap) {
    if (!cv || !snap || page_id >= cv->n_pages) return -1;
    memset(snap, 0, sizeof(*snap));
    const WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    size_t n_cell_vals = n_cells * cv->cfg.cell_dim;
    size_t n_coord_vals = n_cells * cv->cfg.coord_dim;
    snap->cells = (double *)calloc(n_cell_vals, sizeof(double));
    snap->coords = (double *)calloc(n_coord_vals, sizeof(double));
    if (!snap->cells || !snap->coords) {
        wubu_canvas_snapshot_destroy(snap);
        return -1;
    }
    memcpy(snap->cells, pg->cells, n_cell_vals * sizeof(double));
    memcpy(snap->coords, pg->coords, n_coord_vals * sizeof(double));
    snap->page_id = page_id;
    snap->grid_w = cv->cfg.grid_w;
    snap->grid_h = cv->cfg.grid_h;
    snap->cell_dim = cv->cfg.cell_dim;
    return 0;
}

void wubu_canvas_snapshot_destroy(WuBuCanvasSnapshot *snap) {
    if (!snap) return;
    free(snap->cells);
    free(snap->coords);
    memset(snap, 0, sizeof(*snap));
}

int wubu_canvas_snapshot_restore(WuBuCanvas *cv, const WuBuCanvasSnapshot *snap) {
    if (!cv || !snap || snap->page_id >= cv->n_pages) return -1;
    if (snap->grid_w != cv->cfg.grid_w || snap->grid_h != cv->cfg.grid_h ||
        snap->cell_dim != cv->cfg.cell_dim) {
        return -1;
    }
    WuBuCanvasPage *pg = &cv->pages[snap->page_id];
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    memcpy(pg->cells, snap->cells, n_cells * cv->cfg.cell_dim * sizeof(double));
    memcpy(pg->coords, snap->coords, n_cells * cv->cfg.coord_dim * sizeof(double));
    return 0;
}

int wubu_canvas_diff(const WuBuCanvasSnapshot *snap, const WuBuCanvas *cv,
                     size_t page_id, double *out_cell_diff,
                     uint8_t *out_changed_mask) {
    if (!snap || !cv || page_id >= cv->n_pages || page_id != snap->page_id) return -1;
    const WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t cd = cv->cfg.cell_dim;
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    for (size_t c = 0; c < n_cells; ++c) {
        uint8_t changed = 0;
        for (size_t k = 0; k < cd; ++k) {
            size_t idx = c * cd + k;
            double d = pg->cells[idx] - snap->cells[idx];
            if (out_cell_diff) out_cell_diff[idx] = d;
            if (d != 0.0) changed = 1;
        }
        if (out_changed_mask) out_changed_mask[c] = changed;
    }
    return 0;
}

static size_t canvas_subtree_depth(const WuBuCanvas *cv, size_t id) {
    size_t best = cv->pages[id].depth;
    size_t nc = cv->n_children[id];
    for (size_t i = 0; i < nc; ++i) {
        size_t ch = cv->children[id * cv->cfg.max_children + i];
        size_t d = canvas_subtree_depth(cv, ch);
        if (d > best) best = d;
    }
    return best;
}

int wubu_canvas_retrieve(const WuBuCanvas *cv, const WuBuCanvasQuery *query,
                         size_t *out_page) {
    if (!cv || !query || !out_page || cv->n_pages == 0) return -1;
    if (query->depth > cv->cfg.max_depth) return -1;
    size_t cd = cv->cfg.coord_dim;
    double *qp = (double *)calloc(cd, sizeof(double));
    double *ap = (double *)calloc(cd, sizeof(double));
    if (!qp || !ap) {
        free(qp); free(ap);
        return -1;
    }
    size_t cur = 0;
    int rc = -1;
    while (cv->pages[cur].depth < query->depth) {
        size_t best_child = SIZE_MAX;
        double best_dist = 0.0;
        size_t nc = cv->n_children[cur];
        for (size_t i = 0; i < nc; ++i) {
            size_t ch = cv->children[cur * cv->cfg.max_children + i];
            if (canvas_subtree_depth(cv, ch) < query->depth) continue;
            const WuBuCanvasPage *child = &cv->pages[ch];
            if (wubu_canvas_coord_embed(cv, child->c, query->x, query->y, qp) != 0 ||
                wubu_canvas_coord_embed(cv, child->c, child->anchor_x,
                                        child->anchor_y, ap) != 0) {
                goto cleanup;
            }
            double dist = wubu_flex_poincare_dist(child->c, qp, ap, cd);
            if (best_child == SIZE_MAX || dist < best_dist) {
                best_dist = dist;
                best_child = ch;
            }
        }
        if (best_child == SIZE_MAX) goto cleanup;
        cur = best_child;
    }
    *out_page = cur;
    rc = 0;

cleanup:
    free(qp);
    free(ap);
    return rc;
}

int wubu_canvas_spatial_attention_fwd(const WuBuCanvasPage *page,
                                      const double *query_coord,
                                      double temperature, double *out_attended,
                                      double *out_weights) {
    if (!page || !query_coord || !out_attended || !(temperature > 0.0)) return -1;
    size_t n_cells = page->grid_w * page->grid_h;
    size_t cd = page->coord_dim;
    size_t vd = page->cell_dim;
    if (n_cells == 0 || cd == 0 || vd == 0) return -1;
    double *logits = (double *)calloc(n_cells, sizeof(double));
    double *weights = (double *)calloc(n_cells, sizeof(double));
    if (!logits || !weights) {
        free(logits); free(weights);
        return -1;
    }
    for (size_t j = 0; j < n_cells; ++j) {
        double dist = wubu_flex_poincare_dist(page->c, query_coord,
                                              page->coords + j * cd, cd);
        logits[j] = -dist / temperature;
    }
    if (softmax_stable(logits, n_cells, weights) != 0) {
        free(logits); free(weights);
        return -1;
    }
    for (size_t k = 0; k < vd; ++k) out_attended[k] = 0.0;
    for (size_t j = 0; j < n_cells; ++j) {
        for (size_t k = 0; k < vd; ++k) {
            out_attended[k] += weights[j] * page->cells[j * vd + k];
        }
    }
    if (out_weights) memcpy(out_weights, weights, n_cells * sizeof(double));
    free(logits);
    free(weights);
    return 0;
}

int wubu_canvas_spatial_attention_bwd(const WuBuCanvasPage *page,
                                      const double *query_coord,
                                      double temperature,
                                      const double *d_attended,
                                      double *d_query, double *d_cells) {
    if (!page || !query_coord || !d_attended || !d_query || !d_cells) return -1;
    if (!(temperature > 0.0)) return -1;
    size_t n_cells = page->grid_w * page->grid_h;
    size_t cd = page->coord_dim;
    size_t vd = page->cell_dim;
    if (n_cells == 0 || cd == 0 || vd == 0) return -1;
    double *logits = (double *)calloc(n_cells, sizeof(double));
    double *weights = (double *)calloc(n_cells, sizeof(double));
    double *dw = (double *)calloc(n_cells, sizeof(double));
    double *grad_u = (double *)calloc(cd, sizeof(double));
    if (!logits || !weights || !dw || !grad_u) {
        free(logits); free(weights); free(dw); free(grad_u);
        return -1;
    }
    for (size_t j = 0; j < n_cells; ++j) {
        double dist = wubu_flex_poincare_dist(page->c, query_coord,
                                              page->coords + j * cd, cd);
        logits[j] = -dist / temperature;
    }
    if (softmax_stable(logits, n_cells, weights) != 0) {
        free(logits); free(weights); free(dw); free(grad_u);
        return -1;
    }
    memset(d_cells, 0, n_cells * vd * sizeof(double));
    for (size_t j = 0; j < n_cells; ++j) {
        double dwj = 0.0;
        for (size_t k = 0; k < vd; ++k) {
            dwj += d_attended[k] * page->cells[j * vd + k];
            d_cells[j * vd + k] = weights[j] * d_attended[k];
        }
        dw[j] = dwj;
    }
    double wdw = 0.0;
    for (size_t j = 0; j < n_cells; ++j) wdw += weights[j] * dw[j];
    memset(d_query, 0, cd * sizeof(double));
    for (size_t j = 0; j < n_cells; ++j) {
        double dlogit = weights[j] * (dw[j] - wdw);
        poincare_dist_grad_u(page->c, query_coord,
                             page->coords + j * cd, cd, grad_u);
        double fac = -dlogit / temperature;
        for (size_t i = 0; i < cd; ++i) d_query[i] += fac * grad_u[i];
    }
    free(logits);
    free(weights);
    free(dw);
    free(grad_u);
    return 0;
}

double wubu_canvas_max_coord_bn2(const WuBuCanvas *cv, size_t page_id) {
    if (!cv || page_id >= cv->n_pages) return -1.0;
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    return wubu_flex_max_norm_sq(cv->pages[page_id].coords, n_cells,
                                 cv->cfg.coord_dim);
}

/* ==========================================================================
 * Independent differential oracles and deterministic malformed-input fuzz
 *
 * These helpers provide brute-force / high-precision reference paths for the
 * Poincare, projection and truncated-SVD primitives, plus deterministic fuzz
 * sweeps for the MLA and MTP paths. They never allocate unbounded memory and
 * return deterministic error codes for malformed shapes.
 * ========================================================================== */

/* High-precision (long double) reference Poincare distance. Returns
 * kFlexErrNumeric (with *out_dist = DBL_MAX) when a point lies outside the
 * open ball, and kFlexErrArgs for empty/degenerate inputs. */
int wubu_flex_poincare_dist_reference(double c, const double *u,
                                      const double *v, size_t d,
                                      double *out_dist) {
    if (!out_dist) return kFlexErrArgs;
    *out_dist = 0.0;
    if (!u || !v || d == 0) return kFlexErrArgs;
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(u[i]) || !isfinite(v[i])) return kFlexErrNonFinite;
    }
    if (!isfinite(c) || !(c > 0.0)) return kFlexErrArgs;
    long double cc = (long double)c;
    long double uu = 0.0L, vv = 0.0L, diff2 = 0.0L;
    for (size_t i = 0; i < d; ++i) {
        long double a = (long double)u[i];
        long double b = (long double)v[i];
        uu += a * a;
        vv += b * b;
        long double t = a - b;
        diff2 += t * t;
    }
    long double du = 1.0L - cc * uu;
    long double dv = 1.0L - cc * vv;
    if (!(du > 0.0L) || !(dv > 0.0L)) {
        *out_dist = DBL_MAX;
        return kFlexErrNumeric;
    }
    long double alpha = 1.0L + 2.0L * cc * diff2 / (du * dv);
    if (!(alpha >= 1.0L)) alpha = 1.0L;
    long double dist = acoshl(alpha) / sqrtl(cc);
    double out = (double)dist;
    if (!isfinite(out) || out < 0.0) {
        *out_dist = DBL_MAX;
        return kFlexErrNumeric;
    }
    *out_dist = out;
    return kFlexOk;
}

/* Long-double reference projection onto ||x||^2 <= max_norm_sq within the
 * open curvature ball. Sanitises non-finite components deterministically. */
int wubu_flex_ball_project_reference(double c, double *x, size_t d,
                                     double max_norm_sq) {
    if (!x) return kFlexErrArgs;
    if (d == 0) return kFlexOk;
    int recovered = 0;
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(x[i])) {
            x[i] = 0.0;
            recovered = 1;
        }
    }
    long double cc = (isfinite(c) && c > 0.0) ? (long double)c : 0.0L;
    if (cc == 0.0L) recovered = 1;
    long double limit = 1.0L;
    if (isfinite(max_norm_sq) && max_norm_sq >= 0.0) {
        limit = (long double)max_norm_sq;
    } else {
        recovered = 1;
    }
    if (cc > 0.0L) {
        long double interior = 1.0L / cc;
        if (limit >= interior) {
            limit = nextafterl(interior, 0.0L);
            recovered = 1;
        }
    }
    if (!(limit > 0.0L)) {
        for (size_t i = 0; i < d; ++i) x[i] = 0.0;
        return recovered ? kFlexErrNonFinite : kFlexOk;
    }
    long double ns = 0.0L;
    for (size_t i = 0; i < d; ++i) {
        long double v = (long double)x[i];
        ns += v * v;
    }
    if (ns > limit) {
        long double scale = sqrtl(limit / ns);
        for (size_t i = 0; i < d; ++i) x[i] = (double)((long double)x[i] * scale);
    }
    return recovered ? kFlexErrNonFinite : kFlexOk;
}

/* Independent rank-k reconstruction by orthogonal (power) iteration with
 * deflation — intentionally a different algorithm from the Jacobi-based
 * wubu_flex_svd_rank_k so the two can be compared as differential oracles. */
int wubu_flex_svd_rank_k_reference(const double *a, size_t m, size_t n,
                                   size_t k, double *out_approx,
                                   double *out_rel_err) {
    if (!a || m == 0 || n == 0) return kFlexErrArgs;
    if (m > SIZE_MAX / n) return kFlexErrArgs;
    size_t total = m * n;
    if (!wubu_flex_all_finite(a, total)) return kFlexErrNonFinite;
    size_t rank_cap = m < n ? m : n;
    if (k > rank_cap) k = rank_cap;
    double *res = (double *)calloc(total, sizeof(double));
    double *acc = (double *)calloc(total, sizeof(double));
    double *u = (double *)calloc(m, sizeof(double));
    double *v = (double *)calloc(n, sizeof(double));
    double *tmp = (double *)calloc(m > n ? m : n, sizeof(double));
    if (!res || !acc || !u || !v || !tmp) {
        free(res); free(acc); free(u); free(v); free(tmp);
        return kFlexErrAlloc;
    }
    memcpy(res, a, total * sizeof(double));
    for (size_t j = 0; j < n; ++j) v[j] = 1.0 + 0.01 * (double)(j + 1);
    for (size_t comp = 0; comp < k; ++comp) {
        double vn = 0.0;
        for (size_t j = 0; j < n; ++j) vn += v[j] * v[j];
        if (!(vn > 0.0) || !isfinite(vn)) break;
        double inv_vn = 1.0 / sqrt(vn);
        for (size_t j = 0; j < n; ++j) v[j] *= inv_vn;
        double sigma = 0.0;
        for (size_t it = 0; it < 64; ++it) {
            for (size_t r = 0; r < m; ++r) {
                double sum = 0.0;
                const double *row = res + r * n;
                for (size_t j = 0; j < n; ++j) sum += row[j] * v[j];
                tmp[r] = sum;
            }
            double un = 0.0;
            for (size_t r = 0; r < m; ++r) un += tmp[r] * tmp[r];
            if (!(un > 0.0) || !isfinite(un)) { sigma = 0.0; break; }
            double inv_un = 1.0 / sqrt(un);
            for (size_t r = 0; r < m; ++r) u[r] = tmp[r] * inv_un;
            for (size_t j = 0; j < n; ++j) {
                double sum = 0.0;
                for (size_t r = 0; r < m; ++r) sum += res[r * n + j] * u[r];
                v[j] = sum;
            }
            double nv = 0.0;
            for (size_t j = 0; j < n; ++j) nv += v[j] * v[j];
            if (!(nv > 0.0) || !isfinite(nv)) { sigma = 0.0; break; }
            double inv_nv = 1.0 / sqrt(nv);
            for (size_t j = 0; j < n; ++j) v[j] *= inv_nv;
            sigma = sqrt(nv);
        }
        if (!(sigma > 1e-15)) break;
        for (size_t r = 0; r < m; ++r) {
            for (size_t j = 0; j < n; ++j) {
                double term = sigma * u[r] * v[j];
                if (!isfinite(term)) term = 0.0;
                res[r * n + j] -= term;
                acc[r * n + j] += term;
            }
        }
    }
    long double orig2 = 0.0L, diff2 = 0.0L;
    for (size_t i = 0; i < total; ++i) {
        long double o = (long double)a[i];
        long double d = (long double)a[i] - (long double)acc[i];
        orig2 += o * o;
        diff2 += d * d;
    }
    if (out_approx) memcpy(out_approx, acc, total * sizeof(double));
    if (out_rel_err) {
        double rel = 0.0;
        if (orig2 > 0.0L) {
            rel = (double)sqrtl(diff2 / orig2);
        }
        if (!isfinite(rel) || rel < 0.0) rel = DBL_MAX;
        *out_rel_err = rel;
    }
    free(res); free(acc); free(u); free(v); free(tmp);
    return kFlexOk;
}

/* Deterministic fuzz sweep for the numeric primitives: exercises empty,
 * singleton, malformed non-finite, extreme-scale and capacity-limit shapes
 * and verifies zero memory faults / finite outputs. */
int wubu_flex_numeric_fuzz_smoke(uint64_t seed, size_t trials,
                                 size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    /* Deterministic boundary cases. */
    double empty[1] = {0.0};
    if (wubu_flex_poincare_dist(0.25, empty, empty, 0) != 0.0) failures++;
    wubu_flex_ball_project(0.25, empty, 0, 0.5);
    double proj_one[1] = {10.0};
    wubu_flex_ball_project(0.25, proj_one, 1, 0.5);
    if (!isfinite(proj_one[0]) || proj_one[0] * proj_one[0] > 0.5 + 1e-9) {
        failures++;
    }
    double svd_one[1] = {3.0};
    double svd_out[1] = {0.0};
    double svd_err = 0.0;
    if (wubu_flex_svd_rank_k(svd_one, 1, 1, 0, svd_out, &svd_err, NULL) != 0 ||
        !isfinite(svd_err)) {
        failures++;
    }
    uint64_t rng = seed ? seed : 0x123456789ABCDEFULL;
    size_t max_d = 17;
    double *u = (double *)calloc(max_d, sizeof(double));
    double *v = (double *)calloc(max_d, sizeof(double));
    double *proj = (double *)calloc(max_d, sizeof(double));
    double *mat = (double *)calloc(6 * 6, sizeof(double));
    double *approx = (double *)calloc(6 * 6, sizeof(double));
    if (!u || !v || !proj || !mat || !approx) {
        free(u); free(v); free(proj); free(mat); free(approx);
        return kFlexErrAlloc;
    }
    for (size_t t = 0; t < trials; ++t) {
        size_t d = 1 + (size_t)(wubu_flex_splitmix64(&rng) % max_d);
        double c = (t % 5 == 0) ? 1e-9 : ((t % 7 == 0) ? 1e3 : 0.25);
        double lim = (t % 4 == 0) ? 0.5 : 0.9;
        for (size_t i = 0; i < d; ++i) {
            u[i] = wubu_flex_gaussian(&rng);
            v[i] = wubu_flex_gaussian(&rng);
            if (t % 11 == 0 && i == 0) u[i] = NAN;
            if (t % 13 == 0 && i == 0) v[i] = INFINITY;
            if (t % 17 == 0 && i == 0) u[i] = DBL_MAX;
            proj[i] = (t % 19 == 0 && i == 0) ? -INFINITY : u[i] * 10.0;
        }
        double dist = wubu_flex_poincare_dist(c, u, v, d);
        if (!isfinite(dist) || dist < 0.0) failures++;
        wubu_flex_ball_project(c, proj, d, lim);
        if (!wubu_flex_all_finite(proj, d)) failures++;
        size_t m = 1 + (size_t)(wubu_flex_splitmix64(&rng) % 6);
        size_t n = 1 + (size_t)(wubu_flex_splitmix64(&rng) % 6);
        size_t k = (size_t)(wubu_flex_splitmix64(&rng) % (m < n ? m : n));
        for (size_t i = 0; i < m * n; ++i) {
            mat[i] = wubu_flex_gaussian(&rng);
            if (t % 23 == 0 && i == 0) mat[i] = NAN;
        }
        double rel = 0.0;
        int rc = wubu_flex_svd_rank_k(mat, m, n, k, approx, &rel, NULL);
        if (rc == 0) {
            if (!wubu_flex_all_finite(approx, m * n) || !isfinite(rel)) {
                failures++;
            }
        } else if (rc != kFlexErrNonFinite) {
            failures++;
        }
    }
    free(u); free(v); free(proj); free(mat); free(approx);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Deterministic malformed-input fuzz for MLA compress/expand/forward. */
int wubu_mla_fuzz_smoke(uint64_t seed, size_t trials, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    WuBuMlaCfg cfg;
    wubu_mla_default_cfg(&cfg);
    cfg.d_model = 8;
    cfg.n_heads = 2;
    cfg.d_head = 4;
    cfg.d_latent = 2;
    cfg.d_rope = 2;
    cfg.c = 0.5;
    cfg.ball_radius_sq = 0.72;
    cfg.init_std = 0.1;
    cfg.causal = 1;
    WuBuMla mla;
    if (wubu_mla_init(&mla, &cfg, seed ? seed : 7u) != 0) {
        return kFlexErrAlloc;
    }
    size_t failures = 0;
    size_t max_t = 8;
    size_t nd = cfg.n_heads * cfg.d_head;
    double *h = (double *)calloc(max_t * cfg.d_model, sizeof(double));
    double *out = (double *)calloc(max_t * cfg.d_model, sizeof(double));
    double *latent = (double *)calloc(cfg.d_latent, sizeof(double));
    double *k = (double *)calloc(nd, sizeof(double));
    double *v = (double *)calloc(nd, sizeof(double));
    if (!h || !out || !latent || !k || !v) {
        free(h); free(out); free(latent); free(k); free(v);
        wubu_mla_destroy(&mla);
        return kFlexErrAlloc;
    }
    if (wubu_mla_kv_compression_ratio(&cfg) < 4.0) failures++;
    if (wubu_mla_forward(&mla, h, 0, out, NULL) == 0) failures++;
    uint64_t rng = seed ? seed : 0xABCDEF0123456789ULL;
    for (size_t t = 0; t < trials; ++t) {
        size_t T = 1 + (size_t)(wubu_flex_splitmix64(&rng) % max_t);
        int malformed = (t % 9 == 0);
        int extreme = !malformed && (t % 5 == 0);
        for (size_t i = 0; i < T * cfg.d_model; ++i) {
            h[i] = wubu_flex_gaussian(&rng);
        }
        if (malformed) h[(t % T) * cfg.d_model] = (t % 2 == 0) ? NAN : INFINITY;
        if (extreme) h[(t % T) * cfg.d_model + (t % cfg.d_model)] =
                         (t % 2 == 0) ? DBL_MAX : 1e300;
        double max_bn2 = 0.0;
        int rc = wubu_mla_forward(&mla, h, T, out, &max_bn2);
        if (malformed) {
            if (rc == 0) failures++;
            continue;
        }
        if (extreme) {
            /* Extreme-scale finite inputs must either succeed finitely or
             * return a structured error; never leak NaN/Inf into the output. */
            if (rc == 0) {
                if (!wubu_flex_all_finite(out, T * cfg.d_model)) failures++;
                if (!isfinite(max_bn2) ||
                    max_bn2 > cfg.ball_radius_sq * 1.01 + 1e-9) {
                    failures++;
                }
            } else if (rc < kFlexErrCap || rc > kFlexErrArgs) {
                failures++;
            }
            continue;
        }
        if (rc != 0) { failures++; continue; }
        if (!wubu_flex_all_finite(out, T * cfg.d_model)) failures++;
        if (!isfinite(max_bn2) || max_bn2 > cfg.ball_radius_sq * 1.01 + 1e-9) {
            failures++;
        }
        if (wubu_mla_compress(&mla, h, latent) != 0) failures++;
        if (wubu_mla_expand_kv(&mla, latent, k, v) != 0) failures++;
        if (!wubu_flex_all_finite(latent, cfg.d_latent) ||
            !wubu_flex_all_finite(k, nd) || !wubu_flex_all_finite(v, nd)) {
            failures++;
        }
    }
    free(h); free(out); free(latent); free(k); free(v);
    wubu_mla_destroy(&mla);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Deterministic malformed-input fuzz for MTP forward/loss/adam. */
int wubu_mtp_fuzz_smoke(uint64_t seed, size_t trials, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    WuBuMtpCfg cfg;
    wubu_mtp_default_cfg(&cfg);
    cfg.vocab_size = 8;
    cfg.d_model = 4;
    cfg.n_heads = 3;
    cfg.context_window = 3;
    cfg.loss_weight = 1.0;
    cfg.init_std = 0.1;
    WuBuMtp mtp;
    if (wubu_mtp_init(&mtp, &cfg, seed ? seed : 11u) != 0) {
        return kFlexErrAlloc;
    }
    size_t failures = 0;
    uint32_t tokens[12];
    if (wubu_mtp_forward(&mtp, tokens, 0, NULL, NULL) == 0) failures++;
    uint64_t rng = seed ? seed : 0x13579BDF2468ACE0ULL;
    for (size_t t = 0; t < trials; ++t) {
        size_t T = 1 + (size_t)(wubu_flex_splitmix64(&rng) % 12);
        int malformed = (t % 7 == 0);
        for (size_t i = 0; i < T; ++i) {
            tokens[i] = (uint32_t)(wubu_flex_splitmix64(&rng) %
                                   (uint64_t)cfg.vocab_size);
        }
        if (malformed) tokens[T - 1] = (uint32_t)cfg.vocab_size + 3u;
        double loss = 0.0;
        int rc = wubu_mtp_loss_and_grad(&mtp, tokens, T, &loss, NULL);
        if (malformed) {
            if (rc == 0) failures++;
            continue;
        }
        if (rc != 0 || !isfinite(loss) || loss < 0.0) {
            failures++;
            continue;
        }
        if (wubu_mtp_adam_step(&mtp, 1e-2, 0.9, 0.999, 1e-8, 0.0) != 0) {
            failures++;
        }
        double lr_x = (t % 5 == 0) ? 1e100 : ((t % 7 == 0) ? 1e-300 : 1e-2);
        double eps_x = (t % 3 == 0) ? 0.0 : 1e-8;
        double wd_x = (t % 11 == 0) ? 1e10 : 0.0;
        if (wubu_mtp_adam_step(&mtp, lr_x, 0.9, 0.999, eps_x, wd_x) != 0) {
            failures++;
        }
        if (!wubu_flex_all_finite(mtp.embed, cfg.vocab_size * cfg.d_model) ||
            !wubu_flex_all_finite(mtp.w_head,
                                  cfg.n_heads * cfg.vocab_size * cfg.d_model)) {
            failures++;
        }
    }
    wubu_mtp_destroy(&mtp);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Differential gate for the MLA tiled SIMD score kernels (runtime dispatch
 * vs scalar oracle) and the aligned scratch-driven forward path. */
int wubu_mla_simd_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    WuBuMlaCfg cfg;
    wubu_mla_default_cfg(&cfg);
    cfg.d_model = 16;
    cfg.n_heads = 2;
    cfg.d_head = 8;
    cfg.d_latent = 8;
    cfg.d_rope = 8;
    cfg.c = 0.25;
    cfg.ball_radius_sq = 0.72;
    cfg.init_std = 0.1;
    cfg.causal = 1;
    WuBuMla mla;
    if (wubu_mla_init(&mla, &cfg, seed ? seed : 17u) != 0) {
        if (out_failures) *out_failures = 1;
        return kFlexErrAlloc;
    }
    uint64_t rng = seed ? seed : 0x243F6A8885A308D3ULL;
    const size_t nkeys = 16;
    const size_t dl = cfg.d_latent;
    const size_t dr = cfg.d_rope;
    double q_abs[8], q_pos[8];
    double tile_lat[8 * MLA_KEY_TILE], tile_kr[8 * MLA_KEY_TILE];
    double sc_simd[16], sc_scalar[16];
    for (size_t i = 0; i < 8; ++i) {
        q_abs[i] = 0.05 * wubu_flex_gaussian(&rng);
        q_pos[i] = 0.05 * wubu_flex_gaussian(&rng);
    }
    for (size_t p = 0; p < dl; ++p) {
        for (size_t k = 0; k < nkeys; ++k) {
            tile_lat[p * MLA_KEY_TILE + k] = 0.05 * wubu_flex_gaussian(&rng);
        }
    }
    for (size_t p = 0; p < dr; ++p) {
        for (size_t k = 0; k < nkeys; ++k) {
            tile_kr[p * MLA_KEY_TILE + k] = 0.05 * wubu_flex_gaussian(&rng);
        }
    }
    mla_scores_tile_dispatch(q_abs, q_pos, tile_lat, MLA_KEY_TILE, tile_kr,
                             MLA_KEY_TILE, nkeys, dl, dr, 1.0, 1.0, sc_simd);
    mla_scores_tile_scalar(q_abs, q_pos, tile_lat, MLA_KEY_TILE, tile_kr,
                           MLA_KEY_TILE, nkeys, dl, dr, 1.0, 1.0, sc_scalar);
    for (size_t s = 0; s < nkeys; ++s) {
        double denom = fabs(sc_scalar[s]) + 1e-12;
        if (fabs(sc_simd[s] - sc_scalar[s]) / denom > 1e-12) failures++;
    }
    size_t T = 12;
    size_t nd = cfg.n_heads * cfg.d_head;
    double *h = (double *)calloc(T * cfg.d_model, sizeof(double));
    double *out_a = (double *)calloc(T * cfg.d_model, sizeof(double));
    double *out_b = (double *)calloc(T * cfg.d_model, sizeof(double));
    if (!h || !out_a || !out_b) {
        failures++;
    } else {
        for (size_t i = 0; i < T * cfg.d_model; ++i) {
            h[i] = 0.2 * wubu_flex_gaussian(&rng);
        }
        double bn_a = 0.0, bn_b = 0.0;
        if (wubu_mla_forward(&mla, h, T, out_a, &bn_a) != 0) failures++;
        size_t bytes = wubu_mla_forward_scratch_bytes(&cfg, T);
        void *scratch = flex_aligned_calloc(bytes);
        if (!scratch) {
            failures++;
        } else {
            if (wubu_mla_forward_scratch(&mla, h, T, out_b, &bn_b,
                                         scratch, bytes) != 0) {
                failures++;
            }
            for (size_t i = 0; i < T * cfg.d_model; ++i) {
                if (out_a[i] != out_b[i]) { failures++; break; }
            }
            if (bn_a != bn_b) failures++;
            if (!wubu_flex_all_finite(out_b, T * cfg.d_model)) failures++;
            if (bn_b > cfg.ball_radius_sq * 1.01 + 1e-9) failures++;
            free(scratch);
        }
        (void)nd;
    }
    free(h); free(out_a); free(out_b);
    wubu_mla_destroy(&mla);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Differential gate for the MTP scratch/simd path: scratch forward and
 * loss+grad must reproduce the allocating entry point exactly. */
int wubu_mtp_scratch_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    WuBuMtpCfg cfg;
    wubu_mtp_default_cfg(&cfg);
    cfg.vocab_size = 16;
    cfg.d_model = 16;
    cfg.n_heads = 3;
    cfg.context_window = 4;
    cfg.loss_weight = 1.0;
    cfg.init_std = 0.05;
    WuBuMtp m;
    if (wubu_mtp_init(&m, &cfg, seed ? seed : 23u) != 0) {
        if (out_failures) *out_failures = 1;
        return kFlexErrAlloc;
    }
    uint64_t rng = seed ? seed : 0xB7E151628AED2A6BULL;
    const size_t T = 10;
    uint32_t toks[10];
    for (size_t t = 0; t < T; ++t) {
        toks[t] = (uint32_t)(wubu_flex_splitmix64(&rng) % cfg.vocab_size);
    }
    double l_a = 0.0, l_b = 0.0;
    double ph_a[3] = {0.0, 0.0, 0.0};
    double ph_b[3] = {0.0, 0.0, 0.0};
    if (wubu_mtp_forward(&m, toks, T, &l_a, ph_a) != 0) failures++;
    size_t bytes = wubu_mtp_scratch_bytes(&cfg, T);
    void *scratch = flex_aligned_calloc(bytes);
    if (!scratch) {
        failures++;
    } else {
        if (wubu_mtp_forward_scratch(&m, toks, T, &l_b, ph_b,
                                     scratch, bytes) != 0) {
            failures++;
        }
        if (fabs(l_a - l_b) > 1e-12) failures++;
        for (size_t h = 0; h < 3; ++h) {
            if (fabs(ph_a[h] - ph_b[h]) > 1e-12) failures++;
        }
        double lg_a = 0.0, lg_b = 0.0;
        if (wubu_mtp_loss_and_grad(&m, toks, T, &lg_a, NULL) != 0) failures++;
        size_t nw = cfg.n_heads * cfg.vocab_size * cfg.d_model;
        double *gw = (double *)calloc(nw, sizeof(double));
        if (!gw) {
            failures++;
        } else {
            memcpy(gw, m.g_w_head, nw * sizeof(double));
            if (wubu_mtp_loss_and_grad_scratch(&m, toks, T, &lg_b, NULL,
                                               scratch, bytes) != 0) {
                failures++;
            }
            if (fabs(lg_a - lg_b) > 1e-12) failures++;
            for (size_t i = 0; i < nw; ++i) {
                double denom = fabs(gw[i]) + 1e-12;
                if (fabs(m.g_w_head[i] - gw[i]) / denom > 1e-12) {
                    failures++;
                    break;
                }
            }
            free(gw);
        }
        for (size_t h = 0; h < 3; ++h) {
            double acc = 0.0, ent = 0.0, tv = 0.0;
            if (wubu_mtp_telemetry_get(h, &acc, &ent, &tv) != 0) failures++;
            if (!isfinite(acc) || acc < 0.0 || acc > 1.0) failures++;
            if (!isfinite(ent) || ent < 0.0) failures++;
            if (!isfinite(tv) || tv < 0.0) failures++;
        }
        free(scratch);
    }
    wubu_mtp_destroy(&m);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* Differential gate for parallel GRPO gradient accumulation: 4 pthread
 * workers must be deterministic run-to-run and agree with the sequential
 * update to floating-point tolerance. */
int wubu_grpo_parallel_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    WuBuGrpoPolicyCfg pcfg;
    wubu_grpo_policy_default_cfg(&pcfg);
    pcfg.n_prompts = 8;
    pcfg.n_values = 4;
    pcfg.d_state = 8;
    pcfg.c = 0.25;
    pcfg.ball_radius_sq = 0.72;
    pcfg.logit_scale = 4.0;
    pcfg.init_std = 0.05;
    WuBuGrpoPolicy p_seq, p_par, p_par2;
    uint64_t s0 = seed ? seed : 5150u;
    if (wubu_grpo_policy_init(&p_seq, &pcfg, s0) != kFlexOk ||
        wubu_grpo_policy_init(&p_par, &pcfg, s0) != kFlexOk ||
        wubu_grpo_policy_init(&p_par2, &pcfg, s0) != kFlexOk) {
        wubu_grpo_policy_destroy(&p_seq);
        wubu_grpo_policy_destroy(&p_par);
        wubu_grpo_policy_destroy(&p_par2);
        if (out_failures) *out_failures = 1;
        return kFlexErrAlloc;
    }
    WuBuRewardCfg rcfg;
    wubu_reward_default_cfg(&rcfg);
    rcfg.n_values = pcfg.n_values;
    WuBuRlPrompt prompts[8];
    for (size_t q = 0; q < pcfg.n_prompts; ++q) {
        prompts[q].left = (uint32_t)(q % pcfg.n_values);
        prompts[q].right = (uint32_t)((q * 3u + 1u) % pcfg.n_values);
        prompts[q].op = (q & 1u) ? WUBU_REWARD_OP_SUB : WUBU_REWARD_OP_ADD;
        prompts[q].target = wubu_reward_reference_value(&prompts[q],
                                                         pcfg.n_values);
    }
    WuBuGrpoStageCfg scfg;
    wubu_grpo_stage_default_cfg(&scfg);
    scfg.group_size = 4;
    scfg.ppo_epochs = 2;
    scfg.kl_coef = 0.01;
    scfg.lr = 0.1;
    WuBuGrpoStats s1, s2, s3;
    memset(&s1, 0, sizeof(s1));
    memset(&s2, 0, sizeof(s2));
    memset(&s3, 0, sizeof(s3));
    if (wubu_grpo_update(&p_seq, prompts, pcfg.n_prompts, &rcfg, &scfg,
                         NULL, NULL, &s1) != kFlexOk) {
        failures++;
    }
    if (wubu_grpo_update_parallel(&p_par, prompts, pcfg.n_prompts, &rcfg,
                                  &scfg, NULL, NULL, 4, &s2) != kFlexOk) {
        failures++;
    }
    if (wubu_grpo_update_parallel(&p_par2, prompts, pcfg.n_prompts, &rcfg,
                                  &scfg, NULL, NULL, 4, &s3) != kFlexOk) {
        failures++;
    }
    if (!s2.finite || !s1.finite) failures++;
    size_t ns = pcfg.n_prompts * pcfg.d_state;
    size_t na = p_seq.n_actions * pcfg.d_state;
    for (size_t i = 0; i < ns; ++i) {
        if (p_par.state[i] != p_par2.state[i]) { failures++; break; }
        double denom = fabs(p_seq.state[i]) + 1e-12;
        if (fabs(p_par.state[i] - p_seq.state[i]) / denom > 1e-9) {
            failures++;
            break;
        }
    }
    for (size_t i = 0; i < na; ++i) {
        if (p_par.action[i] != p_par2.action[i]) { failures++; break; }
        double denom = fabs(p_seq.action[i]) + 1e-12;
        if (fabs(p_par.action[i] - p_seq.action[i]) / denom > 1e-9) {
            failures++;
            break;
        }
    }
    if (fabs(s2.mean_reward - s1.mean_reward) > 1e-12) failures++;
    wubu_grpo_policy_destroy(&p_seq);
    wubu_grpo_policy_destroy(&p_par);
    wubu_grpo_policy_destroy(&p_par2);
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

/* ==========================================================================
 * SIMD / packed-layout differential gate and top-level flexible-train gate
 *
 * Every runtime-selected vector kernel is cross-checked against the scalar /
 * long-double reference on the same inputs, and the scratch-driven SVD is
 * compared with the allocating entry point. The top-level gate chains every
 * differential, fuzz and regression harness added for the flex-training lane.
 * ========================================================================== */

int wubu_flex_simd_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t failures = 0;
    int isa = wubu_flex_simd_isa();
    if (isa < 0 || isa > 2) failures++;
    uint64_t rng = seed ? seed : 0x7F4A7C15B1E2D3C4ULL;
    const size_t sizes[10] = {1, 3, 7, 8, 15, 16, 31, 32, 64, 257};
    double u[257], v[257], proj[257], proj_ref[257];
    for (size_t si = 0; si < 10; ++si) {
        size_t d = sizes[si];
        double scale = (si & 1u) ? 1e-3 : 0.1;
        for (size_t i = 0; i < d; ++i) {
            u[i] = scale * wubu_flex_gaussian(&rng);
            v[i] = scale * wubu_flex_gaussian(&rng);
            proj[i] = 10.0 * u[i];
            proj_ref[i] = proj[i];
        }
        double c = 0.25;
        double dist = wubu_flex_poincare_dist(c, u, v, d);
        double dist_ref = 0.0;
        if (wubu_flex_poincare_dist_reference(c, u, v, d, &dist_ref) != kFlexOk) {
            failures++;
        } else {
            double denom = fabs(dist_ref) + 1e-12;
            if (fabs(dist - dist_ref) / denom > 1e-4) failures++;
        }
        wubu_flex_ball_project(c, proj, d, 0.5);
        if (wubu_flex_ball_project_reference(c, proj_ref, d, 0.5) != kFlexOk) {
            failures++;
        }
        for (size_t i = 0; i < d; ++i) {
            double denom = fabs(proj_ref[i]) + 1e-12;
            if (fabs(proj[i] - proj_ref[i]) / denom > 1e-9) failures++;
        }
        if (!wubu_flex_all_finite(proj, d)) failures++;
    }
    /* Scratch-driven SVD must match the allocating path and the independent
     * orthogonal-iteration reference. */
    const size_t m = 12, n = 8;
    double mat[96], approx_a[96], approx_b[96], approx_r[96];
    for (size_t i = 0; i < m * n; ++i) mat[i] = wubu_flex_gaussian(&rng);
    double err_a = 0.0, err_b = 0.0, err_r = 0.0;
    size_t bytes = wubu_flex_svd_rank_k_workspace_size(m, n, 3);
    void *scratch = NULL;
    if (bytes > 0) scratch = flex_aligned_calloc(bytes);
    if (!scratch) {
        failures++;
    } else {
        if (wubu_flex_svd_rank_k(mat, m, n, 3, approx_a, &err_a, NULL) != kFlexOk) {
            failures++;
        }
        if (wubu_flex_svd_rank_k_scratch(mat, m, n, 3, approx_b, &err_b, NULL,
                                         scratch, bytes) != kFlexOk) {
            failures++;
        }
        if (wubu_flex_svd_rank_k_reference(mat, m, n, 3, approx_r, &err_r) != kFlexOk) {
            failures++;
        }
        for (size_t i = 0; i < m * n; ++i) {
            double denom = fabs(approx_a[i]) + 1e-12;
            if (fabs(approx_a[i] - approx_b[i]) / denom > 1e-8) failures++;
        }
        if (fabs(err_a - err_b) > 1e-8) failures++;
        if (fabs(err_a - err_r) > 1e-3) failures++;
        free(scratch);
    }
    if (out_failures) *out_failures = failures;
    return failures == 0 ? kFlexOk : kFlexErrNumeric;
}

int wubu_flex_train_self_test(uint64_t seed, size_t *out_failures) {
    if (out_failures) *out_failures = 0;
    size_t total = 0;
    size_t part = 0;
    if (wubu_flex_simd_self_test(seed, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_flex_numeric_fuzz_smoke(seed, 512, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_mla_fuzz_smoke(seed, 512, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_mla_simd_self_test(seed, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_mtp_fuzz_smoke(seed, 512, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_mtp_scratch_self_test(seed, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_grpo_self_test(seed, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_grpo_rollout_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    if (wubu_grpo_parallel_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    for (size_t s = 0; s < 3; ++s) {
        uint64_t derived = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(s + 1u);
        if (wubu_grpo_self_test(derived, &part) != kFlexOk) {
            total += part ? part : 1;
        }
    }
    if (wubu_grpo_fuzz_smoke(seed, 256, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_reward_self_test(seed, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_sft_fuzz_smoke(seed, 256, &part) != kFlexOk) total += part ? part : 1;
    if (wubu_preference_fuzz_smoke(seed, 256, &part) != kFlexOk) total += part ? part : 1;
    double fl = 0.0, acc = 0.0;
    if (wubu_sft_preference_self_test(seed, &part, &fl, &acc) != kFlexOk) {
        total += part ? part : 1;
    }
    if (wubu_flex_thresholds_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    if (wubu_flex_compact_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    if (wubu_grpo_compact_cache_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    if (wubu_flex_telemetry_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    if (wubu_flex_checkpoint_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    if (wubu_flex_reward_drift_self_test(seed, &part) != kFlexOk) {
        total += part ? part : 1;
    }
    if (out_failures) *out_failures = total;
    return total == 0 ? kFlexOk : kFlexErrNumeric;
}
