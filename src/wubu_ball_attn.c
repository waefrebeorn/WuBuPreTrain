#include "wubu_ball_attn.h"
#include "wubu_kernels.h"
#include "wubu_space.h"

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#define WUBU_BALL_ATTN_USE_KERNELS 1
#else
#define WUBU_BALL_ATTN_USE_KERNELS 0
#endif
#include "wubu_tiling.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WBA_STACK_D 64u

/* Deterministic, structured status codes. Every public entry point returns
 * one of these (success is always 0). */
#define WBA_OK              0
#define WBA_ERR_INVALID   (-1)
#define WBA_ERR_NONFINITE (-2)
#define WBA_ERR_CAPACITY  (-3)
#define WBA_ERR_ALLOC     (-4)

/* Numerical safety envelope. These are guards (not manifold constants): every
 * curvature/scale is still supplied by config + learnable parameters. */
#define WBA_BALL_Q_BOUND   0.998
#define WBA_QTILE          64u
#define WBA_LOG_BETA_LIMIT 20.0

static int wba_finite_f32(const float *x, size_t n)
{
    if (!x) return 0;
    for (size_t i = 0; i < n; i++) if (!isfinite((double)x[i])) return 0;
    return 1;
}

static int wba_finite_f64(const double *x, size_t n)
{
    if (!x) return 0;
    for (size_t i = 0; i < n; i++) if (!isfinite(x[i])) return 0;
    return 1;
}

/* ---------------- Runtime ISA dispatch for the geodesic reductions --------- */
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define WBA_X86_DISPATCH 1
#else
#define WBA_X86_DISPATCH 0
#endif

enum {
    WBA_ISA_SCALAR = 0,
    WBA_ISA_AVX2   = 1,
    WBA_ISA_AVX512 = 2
};

static _Thread_local int g_wba_force_isa = -1;

static int wba_isa_detect(void)
{
#if WBA_X86_DISPATCH && defined(__GNUC__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return WBA_ISA_AVX512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return WBA_ISA_AVX2;
#endif
    return WBA_ISA_SCALAR;
}

static int wba_isa_level(void)
{
    static _Thread_local int cached = -1;
    if (g_wba_force_isa >= 0) return g_wba_force_isa;
    if (cached < 0) cached = wba_isa_detect();
    return cached;
}

static void wba_geo_stats_scalar(const double *q, const double *k, size_t d,
                                 double *out_diff2, double *out_q2, double *out_k2)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dq = q[j] - k[j];
        diff2 += dq * dq;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    *out_diff2 = diff2; *out_q2 = q2; *out_k2 = k2;
}

static double wba_dot_scalar(const double *a, const double *b, size_t d)
{
    double s = 0.0;
    for (size_t j = 0; j < d; j++) s += a[j] * b[j];
    return s;
}

#if WBA_X86_DISPATCH
__attribute__((target("avx2,fma")))
static double wba_hsum256(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

__attribute__((target("avx2,fma")))
static void wba_geo_stats_avx2(const double *q, const double *k, size_t d,
                               double *out_diff2, double *out_q2, double *out_k2)
{
    __m256d vd = _mm256_setzero_pd();
    __m256d vq = _mm256_setzero_pd();
    __m256d vk = _mm256_setzero_pd();
    size_t j = 0;
    for (; j + 3u < d; j += 4u) {
        __m256d qj = _mm256_loadu_pd(q + j);
        __m256d kj = _mm256_loadu_pd(k + j);
        __m256d dj = _mm256_sub_pd(qj, kj);
        vd = _mm256_fmadd_pd(dj, dj, vd);
        vq = _mm256_fmadd_pd(qj, qj, vq);
        vk = _mm256_fmadd_pd(kj, kj, vk);
    }
    double diff2 = wba_hsum256(vd);
    double q2 = wba_hsum256(vq);
    double k2 = wba_hsum256(vk);
    for (; j < d; j++) {
        double dq = q[j] - k[j];
        diff2 += dq * dq; q2 += q[j] * q[j]; k2 += k[j] * k[j];
    }
    *out_diff2 = diff2; *out_q2 = q2; *out_k2 = k2;
}

__attribute__((target("avx2,fma")))
static double wba_dot_avx2(const double *a, const double *b, size_t d)
{
    __m256d acc = _mm256_setzero_pd();
    size_t j = 0;
    for (; j + 3u < d; j += 4u)
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + j), _mm256_loadu_pd(b + j), acc);
    double s = wba_hsum256(acc);
    for (; j < d; j++) s += a[j] * b[j];
    return s;
}

__attribute__((target("avx512f,fma")))
static void wba_geo_stats_avx512(const double *q, const double *k, size_t d,
                                 double *out_diff2, double *out_q2, double *out_k2)
{
    __m512d vd = _mm512_setzero_pd();
    __m512d vq = _mm512_setzero_pd();
    __m512d vk = _mm512_setzero_pd();
    size_t j = 0;
    for (; j + 7u < d; j += 8u) {
        __m512d qj = _mm512_loadu_pd(q + j);
        __m512d kj = _mm512_loadu_pd(k + j);
        __m512d dj = _mm512_sub_pd(qj, kj);
        vd = _mm512_fmadd_pd(dj, dj, vd);
        vq = _mm512_fmadd_pd(qj, qj, vq);
        vk = _mm512_fmadd_pd(kj, kj, vk);
    }
    double diff2 = _mm512_reduce_add_pd(vd);
    double q2 = _mm512_reduce_add_pd(vq);
    double k2 = _mm512_reduce_add_pd(vk);
    for (; j < d; j++) {
        double dq = q[j] - k[j];
        diff2 += dq * dq; q2 += q[j] * q[j]; k2 += k[j] * k[j];
    }
    *out_diff2 = diff2; *out_q2 = q2; *out_k2 = k2;
}

__attribute__((target("avx512f,fma")))
static double wba_dot_avx512(const double *a, const double *b, size_t d)
{
    __m512d acc = _mm512_setzero_pd();
    size_t j = 0;
    for (; j + 7u < d; j += 8u)
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(a + j), _mm512_loadu_pd(b + j), acc);
    double s = _mm512_reduce_add_pd(acc);
    for (; j < d; j++) s += a[j] * b[j];
    return s;
}
#endif

static void wba_geo_stats(const double *q, const double *k, size_t d,
                          double *out_diff2, double *out_q2, double *out_k2)
{
    int lvl = wba_isa_level();
#if WBA_X86_DISPATCH
    if (lvl >= WBA_ISA_AVX512 && d >= 8u) {
        wba_geo_stats_avx512(q, k, d, out_diff2, out_q2, out_k2);
        return;
    }
    if (lvl >= WBA_ISA_AVX2 && d >= 4u) {
        wba_geo_stats_avx2(q, k, d, out_diff2, out_q2, out_k2);
        return;
    }
#endif
    (void)lvl;
    wba_geo_stats_scalar(q, k, d, out_diff2, out_q2, out_k2);
}

static double wba_dot(const double *a, const double *b, size_t d)
{
    int lvl = wba_isa_level();
#if WBA_X86_DISPATCH
    if (lvl >= WBA_ISA_AVX512 && d >= 8u) return wba_dot_avx512(a, b, d);
    if (lvl >= WBA_ISA_AVX2 && d >= 4u) return wba_dot_avx2(a, b, d);
#endif
    (void)lvl;
    return wba_dot_scalar(a, b, d);
}

/* ---------------- Bounded per-call scratch arena (reused, grow-only) ------- */
typedef struct {
    unsigned char *base;
    size_t cap;
    size_t used;
} WbaArena;

static _Thread_local WbaArena g_wba_arena = { NULL, 0u, 0u };
static int g_wba_arena_registered = 0;

static void wba_arena_release(void)
{
    free(g_wba_arena.base);
    g_wba_arena.base = NULL;
    g_wba_arena.cap = 0u;
    g_wba_arena.used = 0u;
}

static int wba_arena_begin(size_t bytes)
{
    if (bytes < 4096u) bytes = 4096u;
    if (bytes > g_wba_arena.cap) {
        void *p = NULL;
        if (posix_memalign(&p, 64u, bytes) != 0 || !p) return WBA_ERR_ALLOC;
        free(g_wba_arena.base);
        g_wba_arena.base = (unsigned char *)p;
        g_wba_arena.cap = bytes;
    }
    if (!g_wba_arena_registered) {
        atexit(wba_arena_release);
        g_wba_arena_registered = 1;
    }
    g_wba_arena.used = 0u;
    return WBA_OK;
}

static void *wba_arena_take(size_t bytes)
{
    size_t off = (g_wba_arena.used + 63u) & ~(size_t)63u;
    if (off > g_wba_arena.cap || bytes > g_wba_arena.cap - off) return NULL;
    g_wba_arena.used = off + bytes;
    return g_wba_arena.base + off;
}

/* ---------------- Curvature tables (per-head, scheduled) ---------------- */
typedef struct {
    size_t n_heads;
    double c[WUBU_BALL_ATTN_MAX_HEADS];
} WbaCurvTable;

static int wba_curvature_envelope(const WuBuBallAttnCfg *cfg, double *lo, double *hi)
{
    if (!cfg) return WBA_ERR_INVALID;
    if (!isfinite(cfg->c_min) || !isfinite(cfg->c_max)) return WBA_ERR_NONFINITE;
    double cmin = cfg->c_min;
    double cmax = cfg->c_max;
    if (cmax <= 0.0) return WBA_ERR_INVALID;
    if (cmin < 0.0) cmin = 0.0;
    if (cmin > cmax) { double swap = cmin; cmin = cmax; cmax = swap; }
    /* Config-derived floor: never divide by a vanishing curvature. */
    double floor = cmax * 1e-6;
    if (floor < 1e-12) floor = 1e-12;
    if (cmin < floor) cmin = floor;
    *lo = cmin;
    *hi = cmax;
    return WBA_OK;
}

static double wba_curvature_clamp(const WuBuBallAttnCfg *cfg, double c)
{
    double lo = 1e-12, hi = 1.0;
    if (wba_curvature_envelope(cfg, &lo, &hi) != WBA_OK) return 1e-12;
    if (!isfinite(c)) return lo;
    if (c < lo) c = lo;
    if (c > hi) c = hi;
    return c;
}

/* Fill a per-head curvature table. Explicit per-head raw alphas are used when
 * supplied; otherwise every head shares the single learned alpha. */
static int wba_curv_table_fill(const WuBuBallAttnCfg *cfg,
                               const float *alpha_scalar,
                               const double *alpha_heads,
                               size_t n_heads,
                               WbaCurvTable *tbl)
{
    if (!cfg || !tbl || n_heads == 0u || n_heads > WUBU_BALL_ATTN_MAX_HEADS) return WBA_ERR_INVALID;
    double lo = 0.0, hi = 0.0;
    int erc = wba_curvature_envelope(cfg, &lo, &hi);
    if (erc != WBA_OK) return erc;
    (void)lo; (void)hi;
    tbl->n_heads = n_heads;
    if (alpha_heads) {
        if (!wba_finite_f64(alpha_heads, n_heads)) return WBA_ERR_NONFINITE;
        for (size_t h = 0; h < n_heads; h++) {
            double c = wubu_ball_attn_curvature(cfg->c_min, cfg->c_max, alpha_heads[h]);
            tbl->c[h] = wba_curvature_clamp(cfg, c);
        }
    } else {
        if (!alpha_scalar || !isfinite((double)*alpha_scalar)) return WBA_ERR_NONFINITE;
        double c = wubu_ball_attn_curvature(cfg->c_min, cfg->c_max, (double)*alpha_scalar);
        c = wba_curvature_clamp(cfg, c);
        for (size_t h = 0; h < n_heads; h++) tbl->c[h] = c;
    }
    return WBA_OK;
}

/* Time-varying schedule: rotate the per-head curvature table once per period.
 * period == 0 selects the unrotated table. */
static void wba_curv_table_rotate(WbaCurvTable *tbl, uint32_t step, uint32_t period)
{
    if (!tbl || period == 0u || tbl->n_heads <= 1u) return;
    size_t shift = (size_t)((step / period) % (uint32_t)tbl->n_heads);
    if (shift == 0u) return;
    double tmp[WUBU_BALL_ATTN_MAX_HEADS];
    for (size_t h = 0; h < tbl->n_heads; h++) tmp[h] = tbl->c[(h + shift) % tbl->n_heads];
    for (size_t h = 0; h < tbl->n_heads; h++) tbl->c[h] = tmp[h];
}

/* Clamp a ball point so c*||p||^2 <= WBA_BALL_Q_BOUND. Returns c*||p||^2. */
static double wba_clamp_ball_point(double c, double *p, size_t d)
{
    double r2 = 0.0;
    for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
    if (!isfinite(r2)) return r2;
    double q = c * r2;
    if (q > WBA_BALL_Q_BOUND) {
        double s = sqrt(WBA_BALL_Q_BOUND / q);
        for (size_t j = 0; j < d; j++) p[j] *= s;
        q = WBA_BALL_Q_BOUND;
    }
    return q;
}

/* ---------------- Scalar helpers ---------------- */
static double wba_sigmoid(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

double wubu_ball_attn_curvature(double c_min, double c_max, double alpha_c)
{
    return c_min + (c_max - c_min) * wba_sigmoid(alpha_c);
}

double wubu_ball_attn_curvature_deriv(double c_min, double c_max, double alpha_c)
{
    double s = wba_sigmoid(alpha_c);
    return (c_max - c_min) * s * (1.0 - s);
}

/* ---------------- Recurrent slot state ---------------- */
int wubu_ball_attn_slot_init(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg)
{
    if (!st || !cfg || cfg->attn_window == 0u || cfg->d_model == 0u) return -1;
    memset(st, 0, sizeof(*st));
    size_t D = cfg->d_model;
    size_t W = cfg->attn_window;
    st->k_ring = (float *)calloc(W * D, sizeof(float));
    st->v_ring = (float *)calloc(W * D, sizeof(float));
    st->k_nest = (float *)calloc(D, sizeof(float));
    st->v_nest = (float *)calloc(D, sizeof(float));
    if (!st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest) {
        wubu_ball_attn_slot_free(st);
        return -1;
    }
    return 0;
}

void wubu_ball_attn_slot_reset(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg)
{
    if (!st || !cfg) return;
    size_t D = cfg->d_model;
    size_t W = cfg->attn_window;
    if (st->k_ring) memset(st->k_ring, 0, W * D * sizeof(float));
    if (st->v_ring) memset(st->v_ring, 0, W * D * sizeof(float));
    if (st->k_nest) memset(st->k_nest, 0, D * sizeof(float));
    if (st->v_nest) memset(st->v_nest, 0, D * sizeof(float));
    st->count = 0;
    st->nest_count = 0;
}

void wubu_ball_attn_slot_free(WuBuBallAttnSlotState *st)
{
    if (!st) return;
    free(st->k_ring);
    free(st->v_ring);
    free(st->k_nest);
    free(st->v_nest);
    memset(st, 0, sizeof(*st));
}

/* ---------------- Local rmsnorm (matches wubu_model.c) ---------------- */
static void wba_rmsnorm_fwd(const float *x, const float *w, float *y,
                            float *rrms_out, size_t T, size_t D)
{
    const float eps = 1e-5f;
#if WUBU_BALL_ATTN_USE_KERNELS
    for (size_t t = 0; t < T; t++) {
        float r = wubu_krmsnorm_f32_rrms(x + t * D, w, y + t * D, D, eps);
        if (rrms_out) rrms_out[t] = r;
    }
#else
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        float *yt = y + t * D;
        double ss = 0.0;
        for (size_t j = 0; j < D; j++) ss += (double)xt[j] * (double)xt[j];
        float r = (float)(1.0 / sqrt(ss / (double)D + (double)eps));
        if (rrms_out) rrms_out[t] = r;
        for (size_t j = 0; j < D; j++) yt[j] = xt[j] * r * w[j];
    }
#endif
}

static void wba_rmsnorm_bwd(const float *x, const float *w, const float *rrms,
                            const float *dy, float *dx_acc, double *dw,
                            size_t T, size_t D)
{
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        const float *dyt = dy + t * D;
        float *dxt = dx_acc + t * D;
        double r = (double)rrms[t];
        double dot = 0.0;
        for (size_t j = 0; j < D; j++) {
            double g = (double)dyt[j];
            dw[j] += g * (double)xt[j] * r;
            dot += g * (double)w[j] * (double)xt[j];
        }
        double scale = (r * r * dot) / (double)D;
        for (size_t j = 0; j < D; j++) {
            dxt[j] += (float)(r * ((double)dyt[j] * (double)w[j] - (double)xt[j] * scale));
        }
    }
}

/* ---------------- Tangent lift u -> exp_0(u / sqrt(1 + tau||u||^2)) ---------------- */
static void wba_lift_fwd(double c, double tau, const double *u, double *p, size_t d)
{
    double u2 = 0.0;
    for (size_t j = 0; j < d; j++) u2 += u[j] * u[j];
    if (!isfinite(u2)) {
        for (size_t j = 0; j < d; j++) p[j] = 0.0;
        return;
    }
    double denom = 1.0 + tau * u2;
    double inv_s = (denom > 0.0 && isfinite(denom)) ? 1.0 / sqrt(denom) : 0.0;
    double w[WBA_STACK_D] = {0};
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    wubu_exp_map_zero(c, w, p, d);
    (void)wba_clamp_ball_point(c, p, d);
}

static void wba_lift_bwd(double c, double tau, const double *u, const double *dp,
                         double *du_out, double *dc_acc, size_t d)
{
    double u2 = 0.0;
    for (size_t j = 0; j < d; j++) u2 += u[j] * u[j];
    double s = sqrt(1.0 + tau * u2);
    double inv_s = 1.0 / s;
    double w[WBA_STACK_D] = {0};
    double dw[WBA_STACK_D] = {0};
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    double dc_exp = 0.0;
    wubu_exp_map_zero_bwd(c, w, dp, dw, &dc_exp, d);
    *dc_acc += dc_exp;
    double udw = 0.0;
    for (size_t j = 0; j < d; j++) udw += u[j] * dw[j];
    double inv_s3 = inv_s * inv_s * inv_s;
    for (size_t j = 0; j < d; j++) {
        du_out[j] = inv_s * dw[j] - tau * inv_s3 * udw * u[j];
    }
}

/* ---------------- Exact Klein-Poincare Einstein midpoint ---------------- */
static void wba_midpoint_fwd(double c, const double *const *pts, const double *w,
                             int n, double *out, size_t d)
{
    double mK[WBA_STACK_D];
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    double S = 0.0;
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < 1e-12) a = 1e-12;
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
    (void)wba_clamp_ball_point(c, out, d);
}

static void wba_midpoint_bwd(double c, const double *const *pts, const double *w,
                             int n, const double *dmP, double *const *dpts,
                             double *dw, double *dc_acc, size_t d)
{
    double mK[WBA_STACK_D];
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    double S = 0.0;
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < 1e-12) a = 1e-12;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabs(S) < 1e-15) S = 1e-15;
    double invS = 1.0 / S;
    for (size_t j = 0; j < d; j++) mK[j] *= invS;

    double k2 = 0.0;
    for (size_t j = 0; j < d; j++) k2 += mK[j] * mK[j];
    double inside = 1.0 - c * k2;
    if (inside < 1e-15) inside = 1e-15;
    double rad = sqrt(inside);
    double q = 1.0 + rad;

    double gdotM = 0.0;
    for (size_t j = 0; j < d; j++) gdotM += dmP[j] * mK[j];

    double A = 1.0 / q;
    double B = c / (q * q * (rad > 1e-15 ? rad : 1e-15));
    double gK[WBA_STACK_D];
    for (size_t j = 0; j < d; j++) gK[j] = A * dmP[j] + B * gdotM * mK[j];

    *dc_acc += gdotM * k2 / (2.0 * rad * q * q);

    double hdotM = 0.0;
    for (size_t j = 0; j < d; j++) hdotM += gK[j] * mK[j];

    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < 1e-12) a = 1e-12;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        double hdotv = 0.0;
        for (size_t j = 0; j < d; j++) hdotv += gK[j] * p[j];
        double diff = hdotv - hdotM;
        if (dw) {
            double t = 0.0;
            for (size_t j = 0; j < d; j++) {
                t += gK[j] * ((2.0 / a) * p[j] - gamma * mK[j]);
            }
            dw[i] += t * invS;
        }
        double vcoef = 4.0 * c * wi / (a * a);
        double acc_coef = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) {
            dpts[i][j] += invS * (acc_coef * gK[j] + vcoef * diff * p[j]);
        }
        *dc_acc += invS * (2.0 * wi * r2 / (a * a)) * diff;
    }
}

/* ---------------- Smooth squared Poincare geodesic distance score ---------------- */
static double wba_geo_score_fwd(double c, double beta, const double *q,
                                const double *k, size_t d)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    wba_geo_stats(q, k, d, &diff2, &q2, &k2);
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0)) return 0.0;
    double d1 = 1.0 - c * q2;
    if (d1 < 1e-9) d1 = 1e-9;
    double d2 = 1.0 - c * k2;
    if (d2 < 1e-9) d2 = 1e-9;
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

static void wba_geo_score_bwd(double c, double beta, const double *q, const double *k,
                              size_t d, double dL_ds, double *dq, double *dk,
                              double *dc_acc, double *dbeta_acc)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    wba_geo_stats(q, k, d, &diff2, &q2, &k2);
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0) ||
        !isfinite(dL_ds)) {
        return;
    }
    double d1 = 1.0 - c * q2;
    if (d1 < 1e-9) d1 = 1e-9;
    double d2 = 1.0 - c * k2;
    if (d2 < 1e-9) d2 = 1e-9;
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
    *dc_acc += dL_ds * s_c + L_delta * pdelta_pc;
    *dbeta_acc += dL_ds * s_beta;

    double g = 4.0 * c / (d1 * d2);
    double cdiff_d1 = c * diff2 / d1;
    double cdiff_d2 = c * diff2 / d2;
    for (size_t j = 0; j < d; j++) {
        double qk = q[j] - k[j];
        dq[j] += L_delta * g * (qk + cdiff_d1 * q[j]);
        dk[j] += L_delta * g * (-qk + cdiff_d2 * k[j]);
    }
}

/* ---------------- Sequence cache ---------------- */
typedef struct WuBuMlaAttnCache WuBuMlaAttnCache;
static void wubu_mla_internal_cache_free(WuBuMlaAttnCache *m);

struct WuBuBallAttnCache {
    size_t T, D, H, DH, W, max_slots, nnest;
    double c;
    double alpha_c;
    double *c_head;   /* [H] per-head curvature actually used */
    double *beta;     /* [H] */
    float  *x;
    float  *ln_w;
    float  *xn;
    float  *rrms;
    float  *Uq, *Uk, *Uv;
    double *q, *k, *v;
    float  *y;
    double *knest, *vnest;
    float  *p;        /* [T*H*max_slots] attention probabilities (f32) */
    float  *Uq_raw, *Uk_raw;
    float  *rrms_q, *rrms_k;
    double *th_cap;
    float  *y_raw;
    /* MLA payload (non-NULL when this cache was produced by the MLA path). */
    WuBuMlaAttnCache *mla;
};

void wubu_ball_attn_cache_free(WuBuBallAttnCache *c)
{
    if (!c) return;
    if (c->mla) {
        wubu_mla_internal_cache_free(c->mla);
        c->mla = NULL;
    }
    free(c->c_head);
    free(c->beta);
    free(c->x);
    free(c->ln_w);
    free(c->xn);
    free(c->rrms);
    free(c->Uq);
    free(c->Uk);
    free(c->Uv);
    free(c->q);
    free(c->k);
    free(c->v);
    free(c->y);
    free(c->knest);
    free(c->vnest);
    free(c->p);
    free(c->Uq_raw);
    free(c->Uk_raw);
    free(c->rrms_q);
    free(c->rrms_k);
    free(c->th_cap);
    free(c->y_raw);
    free(c);
}

static WuBuTileConfig wba_tile_cfg(void)
{
    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 64u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;
    tcfg.use_register_f16 = false;
    return tcfg;
}

/* Ball-attention matmuls routed through the dispatched wubu_kernels SIMD GEMM. */
static int wba_gemm(size_t M, size_t N, size_t K,
                    const float *A, bool trans_a,
                    const float *B, bool trans_b,
                    float *C, bool accumulate,
                    const WuBuTileConfig *cfg, WuBuTileStats *stats)
{
#if WUBU_BALL_ATTN_USE_KERNELS
    (void)cfg;
    (void)stats;
    return wubu_kmatmul_f32(M, N, K, A, trans_a, B, trans_b, C, accumulate);
#else
    return wubu_tiled_gemm(M, N, K, A, trans_a, B, trans_b, C, accumulate, cfg, stats);
#endif
}

/* Build slot pointers for token t, head h. rho_pos indicates nesting active. */
static int wba_slot_map(size_t t, size_t W, int rho_pos, size_t h, size_t D, size_t DH,
                        const double *k, const double *v,
                        const double *knest, const double *vnest,
                        const double **kp, const double **vp)
{
    if (t < W) {
        for (size_t i = 0; i <= t; i++) {
            kp[i] = k + i * D + h * DH;
            vp[i] = v + i * D + h * DH;
        }
        return (int)(t + 1u);
    }
    if (rho_pos) {
        kp[0] = knest + (t - W) * D + h * DH;
        vp[0] = vnest + (t - W) * D + h * DH;
        for (size_t i = 1; i <= W; i++) {
            size_t s = t - W + i;
            kp[i] = k + s * D + h * DH;
            vp[i] = v + s * D + h * DH;
        }
        return (int)(W + 1u);
    }
    for (size_t i = 0; i < W; i++) {
        size_t s = t - W + 1u + i;
        kp[i] = k + s * D + h * DH;
        vp[i] = v + s * D + h * DH;
    }
    return (int)W;
}

/* ---------------- Sequence forward ---------------- */
/* Wave 4B: GQA KV-head mapping (W2500-0256) */
static inline size_t wba_kv_head(const WuBuBallAttnCfg *cfg, size_t h)
{
    if (cfg && cfg->kv_groups > 0u && cfg->kv_groups < cfg->n_heads &&
        (cfg->n_heads % cfg->kv_groups) == 0u) {
        size_t gsz = (size_t)(cfg->n_heads / cfg->kv_groups);
        return h / gsz;
    }
    return h;
}

/* Wave 4B: Smooth algebraic Poincare-distance eviction weight (W2500-1452).
 * Uses the exact Poincare distance invariant u = ||a - b||^2 / ((1 - c||a||^2)(1 - c||b||^2)):
 *   novelty = (2 c u) / (1 + 2 c u) in [0, 1)
 *   w_ev = 0.5 + novelty in [0.5, 1.5), w_nest = rho.
 * Completely smooth at a == b (no acosh singularity) for exact analytical BPTT! */
static double wba_hyp_evict_w_fwd(double c, const double *a, const double *b, size_t d)
{
    double diff2 = 0.0, na2 = 0.0, nb2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dj = a[j] - b[j];
        diff2 += dj * dj;
        na2 += a[j] * a[j];
        nb2 += b[j] * b[j];
    }
    double da = 1.0 - c * na2; if (da < 1e-7) da = 1e-7;
    double db = 1.0 - c * nb2; if (db < 1e-7) db = 1e-7;
    double z = (2.0 * c * diff2) / (da * db);
    return 0.5 + z / (1.0 + z);
}

static void wba_hyp_evict_w_bwd(double c, const double *a, const double *b, size_t d,
                                double d_wev, double *da_acc, double *db_acc, double *dc_acc)
{
    double diff2 = 0.0, na2 = 0.0, nb2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dj = a[j] - b[j];
        diff2 += dj * dj;
        na2 += a[j] * a[j];
        nb2 += b[j] * b[j];
    }
    double da = 1.0 - c * na2; if (da < 1e-7) da = 1e-7;
    double db = 1.0 - c * nb2; if (db < 1e-7) db = 1e-7;
    double denom = da * db;
    double z = (2.0 * c * diff2) / denom;
    double opz = 1.0 + z;
    double dz = d_wev / (opz * opz);
    double inv_denom = 1.0 / denom;
    double c2_inv = (2.0 * c) * inv_denom;
    double z_da = z / da;
    double z_db = z / db;
    for (size_t j = 0; j < d; j++) {
        double dj = a[j] - b[j];
        da_acc[j] += dz * (2.0 * c2_inv * dj + z_da * 2.0 * c * a[j]);
        db_acc[j] += dz * (-2.0 * c2_inv * dj + z_db * 2.0 * c * b[j]);
    }
    if (dc_acc) {
        *dc_acc += dz * (2.0 * diff2 * inv_denom + z_da * na2 + z_db * nb2);
    }
}

static int wba_forward_core(const WuBuBallAttnCfg *cfg,
                            const WbaCurvTable *ct,
                            const float *x, const float *ln_w,
                            const float *w_q, const float *w_k,
                            const float *w_v, const float *w_o,
                            const float *log_beta, double alpha_scalar,
                            size_t T, float *out, double *out_max_bn2,
                            WuBuBallAttnCache **out_cache)
{
    if (!cfg || !ct || !x || !ln_w || !w_q || !w_k || !w_v || !w_o ||
        !log_beta || !out || T == 0u || cfg->attn_window == 0u) {
        return WBA_ERR_INVALID;
    }
    const size_t D  = cfg->d_model;
    const size_t H  = cfg->n_heads;
    const size_t DH = cfg->d_head;
    const size_t W  = cfg->attn_window;
    if (D == 0u || H == 0u || DH == 0u || DH > WBA_STACK_D ||
        H > WUBU_BALL_ATTN_MAX_HEADS || ct->n_heads != H || DH * H != D) {
        return WBA_ERR_INVALID;
    }
    if (!isfinite(cfg->tangent_beta) || !isfinite(cfg->nest_decay) ||
        !isfinite(cfg->score_softcap) || !isfinite(cfg->mix_scale)) {
        return WBA_ERR_NONFINITE;
    }
    if (T > SIZE_MAX / D || (T * D) > SIZE_MAX / (sizeof(double) * 8u)) {
        return WBA_ERR_CAPACITY;
    }
    memset(out, 0, T * D * sizeof(float));
    if (!wba_finite_f32(x, T * D) || !wba_finite_f32(ln_w, D) ||
        !wba_finite_f32(w_q, D * D) || !wba_finite_f32(w_k, D * D) ||
        !wba_finite_f32(w_v, D * D) || !wba_finite_f32(w_o, D * D) ||
        !wba_finite_f32(log_beta, H) ||
        (cfg->qk_scale && !wba_finite_f32(cfg->qk_scale, H))) {
        return WBA_ERR_NONFINITE;
    }

    const bool euc = (cfg->euclidean_mode != 0);
    const double tau = cfg->tangent_beta;
    const double rho = cfg->nest_decay;
    const bool use_nest = (!euc && rho > 0.0 && T > W);
    const size_t win_eff = (T < W) ? T : W;
    const size_t max_slots = win_eff + (use_nest ? 1u : 0u);
    if (max_slots == 0u) return WBA_ERR_INVALID;

    WuBuBallAttnCache *cache = (WuBuBallAttnCache *)calloc(1, sizeof(*cache));
    if (!cache) return WBA_ERR_ALLOC;
    cache->T = T; cache->D = D; cache->H = H; cache->DH = DH;
    cache->W = W; cache->max_slots = max_slots;
    cache->nnest = use_nest ? (T - W) : 0u;
    cache->c = ct->c[0];
    cache->alpha_c = alpha_scalar;

    size_t TD = T * D;
    cache->c_head = (double *)malloc(H * sizeof(double));
    cache->beta   = (double *)malloc(H * sizeof(double));
    cache->x      = (float *)malloc(TD * sizeof(float));
    cache->ln_w   = (float *)malloc(D * sizeof(float));
    cache->xn     = (float *)malloc(TD * sizeof(float));
    cache->rrms   = (float *)malloc(T * sizeof(float));
    cache->Uq     = (float *)malloc(TD * sizeof(float));
    cache->Uk     = (float *)malloc(TD * sizeof(float));
    cache->Uv     = (float *)malloc(TD * sizeof(float));
    cache->q      = (double *)malloc(TD * sizeof(double));
    cache->k      = (double *)malloc(TD * sizeof(double));
    cache->v      = (double *)malloc(TD * sizeof(double));
    cache->y      = (float *)malloc(TD * sizeof(float));
    cache->knest  = cache->nnest ? (double *)malloc(cache->nnest * D * sizeof(double)) : NULL;
    cache->vnest  = cache->nnest ? (double *)malloc(cache->nnest * D * sizeof(double)) : NULL;
    cache->p      = (float *)malloc(T * H * max_slots * sizeof(float));
    if (cfg->qk_norm) {
        cache->Uq_raw = (float *)malloc(TD * sizeof(float));
        cache->Uk_raw = (float *)malloc(TD * sizeof(float));
        cache->rrms_q = (float *)malloc(T * H * sizeof(float));
        cache->rrms_k = (float *)malloc(T * H * sizeof(float));
    }
    if (cfg->score_softcap > 0.0) {
        cache->th_cap = (double *)calloc(T * H * max_slots, sizeof(double));
    }

    size_t scratch = max_slots * (2u * sizeof(const double *) + 2u * sizeof(double)) + 4096u;
    int rc = (wba_arena_begin(scratch) == WBA_OK) ? WBA_OK : WBA_ERR_ALLOC;
    const double **kp = NULL;
    const double **vp = NULL;
    double *scores = NULL;
    double *pw = NULL;
    if (rc == WBA_OK) {
        kp = (const double **)wba_arena_take(max_slots * sizeof(*kp));
        vp = (const double **)wba_arena_take(max_slots * sizeof(*vp));
        scores = (double *)wba_arena_take(max_slots * sizeof(double));
        pw = (double *)wba_arena_take(max_slots * sizeof(double));
        if (!kp || !vp || !scores || !pw) rc = WBA_ERR_ALLOC;
    }
    if (!cache->c_head || !cache->beta || !cache->x || !cache->ln_w || !cache->xn ||
        !cache->rrms || !cache->Uq || !cache->Uk || !cache->Uv || !cache->q ||
        !cache->k || !cache->v || !cache->y || !cache->p ||
        (cfg->qk_norm && (!cache->Uq_raw || !cache->Uk_raw || !cache->rrms_q || !cache->rrms_k)) ||
        (cfg->score_softcap > 0.0 && !cache->th_cap) ||
        (cache->nnest && (!cache->knest || !cache->vnest))) {
        rc = WBA_ERR_ALLOC;
    }
    if (rc != WBA_OK) goto cleanup;

    for (size_t h = 0; h < H; h++) {
        cache->c_head[h] = ct->c[h];
        double lb = (double)log_beta[h];
        if (lb > WBA_LOG_BETA_LIMIT) lb = WBA_LOG_BETA_LIMIT;
        if (lb < -WBA_LOG_BETA_LIMIT) lb = -WBA_LOG_BETA_LIMIT;
        cache->beta[h] = exp(lb);
    }

    memcpy(cache->x, x, TD * sizeof(float));
    memcpy(cache->ln_w, ln_w, D * sizeof(float));

    wba_rmsnorm_fwd(x, ln_w, cache->xn, cache->rrms, T, D);

    WuBuTileConfig tcfg = wba_tile_cfg();
    if (wba_gemm(T, D, D, cache->xn, false, w_q, true, cache->Uq, false, &tcfg, NULL) != 0 ||
        wba_gemm(T, D, D, cache->xn, false, w_k, true, cache->Uk, false, &tcfg, NULL) != 0 ||
        wba_gemm(T, D, D, cache->xn, false, w_v, true, cache->Uv, false, &tcfg, NULL) != 0) {
        rc = WBA_ERR_INVALID;
        goto cleanup;
    }
    if (!wba_finite_f32(cache->Uq, TD) || !wba_finite_f32(cache->Uk, TD) ||
        !wba_finite_f32(cache->Uv, TD)) {
        rc = WBA_ERR_NONFINITE;
        goto cleanup;
    }
    if (cfg->qk_norm) {
        memcpy(cache->Uq_raw, cache->Uq, TD * sizeof(float));
        memcpy(cache->Uk_raw, cache->Uk, TD * sizeof(float));
        for (size_t t = 0; t < T; t++) {
            for (size_t h = 0; h < H; h++) {
                size_t base = t * D + h * DH;
                double s_h = cfg->qk_scale ? (double)cfg->qk_scale[h] : 1.0;
                double ssq = 0.0, ssk = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double qv = (double)cache->Uq_raw[base + j];
                    double kv = (double)cache->Uk_raw[base + j];
                    ssq += qv * qv;
                    ssk += kv * kv;
                }
                double rq = 1.0 / sqrt(ssq / (double)DH + 1e-5);
                double rk = 1.0 / sqrt(ssk / (double)DH + 1e-5);
                cache->rrms_q[t * H + h] = (float)rq;
                cache->rrms_k[t * H + h] = (float)rk;
                for (size_t j = 0; j < DH; j++) {
                    cache->Uq[base + j] = (float)((double)cache->Uq_raw[base + j] * rq * s_h);
                    cache->Uk[base + j] = (float)((double)cache->Uk_raw[base + j] * rk * s_h);
                }
            }
        }
    }

    double max_bn2 = 0.0;
    double uq[WBA_STACK_D], uk[WBA_STACK_D], uv[WBA_STACK_D];

    for (size_t h = 0; h < H; h++) {
        const double c_h = cache->c_head[h];
        for (size_t t = 0; t < T; t++) {
            size_t base = t * D + h * DH;
            if (euc) {
                for (size_t j = 0; j < DH; j++) {
                    cache->q[base + j] = (double)cache->Uq[base + j];
                    cache->k[base + j] = (double)cache->Uk[base + j];
                    cache->v[base + j] = (double)cache->Uv[base + j];
                }
            } else {
                for (size_t j = 0; j < DH; j++) {
                    uq[j] = (double)cache->Uq[base + j];
                    uk[j] = (double)cache->Uk[base + j];
                    uv[j] = (double)cache->Uv[base + j];
                }
                wba_lift_fwd(c_h, tau, uq, cache->q + base, DH);
                wba_lift_fwd(c_h, tau, uk, cache->k + base, DH);
                wba_lift_fwd(c_h, tau, uv, cache->v + base, DH);
                double qn2 = 0.0, kn2 = 0.0, vn2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double qv = cache->q[base + j];
                    double kv = cache->k[base + j];
                    double vv = cache->v[base + j];
                    if (!isfinite(qv) || !isfinite(kv) || !isfinite(vv)) {
                        rc = WBA_ERR_NONFINITE;
                        goto cleanup;
                    }
                    qn2 += qv * qv;
                    kn2 += kv * kv;
                    vn2 += vv * vv;
                }
                if (c_h * qn2 > max_bn2) max_bn2 = c_h * qn2;
                if (c_h * kn2 > max_bn2) max_bn2 = c_h * kn2;
                if (c_h * vn2 > max_bn2) max_bn2 = c_h * vn2;
            }
        }
    }

    if (use_nest) {
        double w2[2] = { rho, 1.0 };
        for (size_t e = 0; e < cache->nnest; e++) {
            for (size_t h = 0; h < H; h++) {
                const double c_h = cache->c_head[h];
                size_t ebase = e * D + h * DH;
                size_t nebase = e * D + h * DH;
                if (e == 0u) {
                    memcpy(cache->knest + nebase, cache->k + ebase, DH * sizeof(double));
                    memcpy(cache->vnest + nebase, cache->v + ebase, DH * sizeof(double));
                } else {
                    const double *kpts[2] = {
                        cache->knest + (e - 1u) * D + h * DH,
                        cache->k + ebase
                    };
                    const double *vpts[2] = {
                        cache->vnest + (e - 1u) * D + h * DH,
                        cache->v + ebase
                    };
                    double w2_eff[2] = { w2[0], cfg->hyp_evict ? wba_hyp_evict_w_fwd(c_h, kpts[0], kpts[1], DH) : w2[1] };
                    wba_midpoint_fwd(c_h, kpts, w2_eff, 2, cache->knest + nebase, DH);
                    wba_midpoint_fwd(c_h, vpts, w2_eff, 2, cache->vnest + nebase, DH);
                }
                double knn2 = 0.0, vnn2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double kn = cache->knest[nebase + j];
                    double vn = cache->vnest[nebase + j];
                    if (!isfinite(kn) || !isfinite(vn)) { rc = WBA_ERR_NONFINITE; goto cleanup; }
                    knn2 += kn * kn;
                    vnn2 += vn * vn;
                }
                if (c_h * knn2 > max_bn2) max_bn2 = c_h * knn2;
                if (c_h * vnn2 > max_bn2) max_bn2 = c_h * vnn2;
            }
        }
    }

    const double inv_sqD = 1.0 / sqrt((double)DH);

    /* Stream geodesic scores one bounded query tile at a time: no T x T
     * distance buffer is ever materialized. */
    for (size_t t0 = 0; t0 < T; t0 += WBA_QTILE) {
        size_t t1 = t0 + WBA_QTILE;
        if (t1 > T) t1 = T;
        for (size_t t = t0; t < t1; t++) {
            for (size_t h = 0; h < H; h++) {
                const double c_h = cache->c_head[h];
                int nslots;
                size_t kh = wba_kv_head(cfg, h);
                if (!use_nest) {
                    nslots = wba_slot_map(t, W, 0, kh, D, DH,
                                          cache->k, cache->v, NULL, NULL, kp, vp);
                } else {
                    nslots = wba_slot_map(t, W, 1, kh, D, DH,
                                          cache->k, cache->v, cache->knest, cache->vnest, kp, vp);
                }
                const double *qt = cache->q + t * D + h * DH;
                float *pstore = cache->p + (t * H + h) * max_slots;

                for (int i = 0; i < nslots; i++) {
                    double sc;
                    if (euc) {
                        sc = cache->beta[h] * wba_dot(qt, kp[i], DH) * inv_sqD;
                    } else {
                        sc = wba_geo_score_fwd(c_h, cache->beta[h], qt, kp[i], DH);
                    }
                    if (cfg->score_softcap > 0.0) {
                        double th = tanh(sc / cfg->score_softcap);
                        cache->th_cap[(t * H + h) * max_slots + (size_t)i] = th;
                        sc = cfg->score_softcap * th;
                    }
                    scores[i] = sc;
                }
                double mx = -1e30;
                for (int i = 0; i < nslots; i++) if (scores[i] > mx) mx = scores[i];
                double sum = 0.0;
                for (int i = 0; i < nslots; i++) {
                    pw[i] = exp(scores[i] - mx);
                    sum += pw[i];
                }
                if (!(sum > 0.0) || !isfinite(sum)) {
                    double uni = 1.0 / (double)nslots;
                    for (int i = 0; i < nslots; i++) pw[i] = uni;
                } else {
                    for (int i = 0; i < nslots; i++) pw[i] /= sum;
                }
                for (int i = 0; i < nslots; i++) pstore[i] = (float)pw[i];

                if (euc) {
                    float *yt = cache->y + t * D + h * DH;
                    for (size_t j = 0; j < DH; j++) yt[j] = 0.0f;
                    for (int i = 0; i < nslots; i++) {
                        for (size_t j = 0; j < DH; j++) yt[j] += (float)(pw[i] * vp[i][j]);
                    }
                } else {
                    double mP_t[WBA_STACK_D];
                    wba_midpoint_fwd(c_h, vp, pw, nslots, mP_t, DH);
                    double mn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        if (!isfinite(mP_t[j])) { rc = WBA_ERR_NONFINITE; goto cleanup; }
                        mn2 += mP_t[j] * mP_t[j];
                    }
                    if (c_h * mn2 > max_bn2) max_bn2 = c_h * mn2;
                    double yh[WBA_STACK_D];
                    wubu_log_map_zero(c_h, mP_t, yh, DH);
                    for (size_t j = 0; j < DH; j++) {
                        if (!isfinite(yh[j])) { rc = WBA_ERR_NONFINITE; goto cleanup; }
                        cache->y[t * D + h * DH + j] = (float)yh[j];
                    }
                }
            }
        }
    }

    /* Differential Transformer paired-head subtraction (W2500-0334) */
    if (cfg->attn_diff && (H % 2u) == 0u) {
        cache->y_raw = (float *)malloc(T * D * sizeof(float));
        if (!cache->y_raw) { rc = WBA_ERR_ALLOC; goto cleanup; }
        memcpy(cache->y_raw, cache->y, T * D * sizeof(float));
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g] : -1.4;
            double lam = 1.0 / (1.0 + exp(-raw));
            for (size_t t = 0; t < T; t++) {
                size_t b1 = t * D + (2u * g) * DH;
                size_t b2 = t * D + (2u * g + 1u) * DH;
                for (size_t j = 0; j < DH; j++) {
                    double y1 = (double)cache->y_raw[b1 + j];
                    double y2 = (double)cache->y_raw[b2 + j];
                    cache->y[b1 + j] = (float)(y1 - lam * y2);
                    cache->y[b2 + j] = (float)(y2 - lam * y1);
                }
            }
        }
    }

    if (wba_gemm(T, D, D, cache->y, false, w_o, true, out, false, &tcfg, NULL) != 0) {
        rc = WBA_ERR_INVALID;
        goto cleanup;
    }
    if (cfg->mix_scale > 0.0) {
        float ms = (float)cfg->mix_scale;
        for (size_t i = 0; i < TD; i++) out[i] *= ms;
    }
    if (!wba_finite_f32(out, TD)) {
        rc = WBA_ERR_NONFINITE;
        goto cleanup;
    }

    if (out_max_bn2) *out_max_bn2 = max_bn2;

cleanup:
    if (rc == WBA_OK && out_cache) {
        *out_cache = cache;
    } else {
        wubu_ball_attn_cache_free(cache);
    }
    return rc;
}

int wubu_ball_attn_forward(const WuBuBallAttnCfg *cfg,
                           const float *x, const float *ln_w,
                           const float *w_q, const float *w_k,
                           const float *w_v, const float *w_o,
                           const float *alpha_c, const float *log_beta,
                           size_t T, float *out, double *out_max_bn2,
                           WuBuBallAttnCache **out_cache)
{
    if (!cfg || !alpha_c) return WBA_ERR_INVALID;
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc != WBA_OK) return rc;
    rc = wba_forward_core(cfg, &ct, x, ln_w, w_q, w_k, w_v, w_o,
                          log_beta, (double)*alpha_c, T, out, out_max_bn2,
                          out_cache);
    return rc;
}

/* ---------------- Sequence backward ---------------- */
/* Shared per-(query,key) row backward: one implementation used by both the
 * windowed sequence backward and the span-masked backward. */
static void wba_row_bwd(const WuBuBallAttnCfg *cfg, int euc, int nslots,
                        double c_h, double beta_h,
                        const double *qt,
                        const double *const *kp,
                        const double *const *vp,
                        double *const *dkp,
                        double *const *dvp,
                        const double *dyt,
                        const double *prow,
                        const double *thcap_row,
                        const double *mp_row,
                        double *dqt,
                        double *dp,
                        double *dbeta_out,
                        double *dc_acc)
{
    const size_t DH = (size_t)cfg->d_head;
    const double inv_sqD = 1.0 / sqrt((double)DH);
    const bool soft = (cfg->score_softcap > 0.0);

    if (euc) {
        for (int i = 0; i < nslots; i++) dp[i] = wba_dot(dyt, vp[i], DH);
        for (int i = 0; i < nslots; i++) {
            for (size_t j = 0; j < DH; j++) dvp[i][j] += prow[i] * dyt[j];
        }
        double sum_pdp = 0.0;
        for (int i = 0; i < nslots; i++) sum_pdp += prow[i] * dp[i];
        for (int i = 0; i < nslots; i++) {
            double ds = prow[i] * (dp[i] - sum_pdp);
            if (soft && thcap_row) ds *= (1.0 - thcap_row[i] * thcap_row[i]);
            double qk = wba_dot(qt, kp[i], DH);
            *dbeta_out += ds * qk * inv_sqD;
            double coef = ds * beta_h * inv_sqD;
            for (size_t j = 0; j < DH; j++) {
                dqt[j] += coef * kp[i][j];
                dkp[i][j] += coef * qt[j];
            }
        }
        return;
    }

    double dmP[WBA_STACK_D];
    double dc_log = 0.0;
    if (mp_row) {
        wubu_log_map_zero_bwd(c_h, mp_row, dyt, dmP, &dc_log, (size_t)DH);
    } else {
        for (size_t j = 0; j < DH; j++) dmP[j] = dyt[j];
    }
    *dc_acc += dc_log;
    for (int i = 0; i < nslots; i++) dp[i] = 0.0;
    wba_midpoint_bwd(c_h, vp, prow, nslots, dmP, dvp, dp, dc_acc, DH);

    double sum_pdp = 0.0;
    for (int i = 0; i < nslots; i++) sum_pdp += prow[i] * dp[i];
    for (int i = 0; i < nslots; i++) {
        double ds = prow[i] * (dp[i] - sum_pdp);
        if (soft && thcap_row) ds *= (1.0 - thcap_row[i] * thcap_row[i]);
        double dbeta_h = 0.0;
        wba_geo_score_bwd(c_h, beta_h, qt, kp[i], DH, ds,
                          dqt, dkp[i], dc_acc, &dbeta_h);
        *dbeta_out += dbeta_h;
    }
}

/* ---------------- Sequence backward ---------------- */
/* Forward declaration: span-masked backward shares the same math core. */
static void wba_backward_core(const WuBuBallAttnCfg *cfg,
                              const WuBuBallAttnCache *cache,
                              const uint8_t *attn_mask,
                              const float *d_out, size_t T,
                              float *dx_acc,
                              const float *w_q, const float *w_k,
                              const float *w_v, const float *w_o,
                              double *d_ln_w,
                              double *d_w_q, double *d_w_k,
                              double *d_w_v, double *d_w_o,
                              double *d_alpha_c, double *d_log_beta);

void wubu_ball_attn_backward(const WuBuBallAttnCfg *cfg,
                             const WuBuBallAttnCache *cache,
                             const float *d_out, size_t T,
                             float *dx_acc,
                             const float *w_q, const float *w_k,
                             const float *w_v, const float *w_o,
                             double *d_ln_w,
                             double *d_w_q, double *d_w_k,
                             double *d_w_v, double *d_w_o,
                             double *d_alpha_c, double *d_log_beta)
{
    wba_backward_core(cfg, cache, NULL, d_out, T, dx_acc, w_q, w_k, w_v, w_o,
                      d_ln_w, d_w_q, d_w_k, d_w_v, d_w_o, d_alpha_c, d_log_beta);
}

static void wba_backward_core(const WuBuBallAttnCfg *cfg,
                              const WuBuBallAttnCache *cache,
                              const uint8_t *attn_mask,
                              const float *d_out, size_t T,
                              float *dx_acc,
                              const float *w_q, const float *w_k,
                              const float *w_v, const float *w_o,
                              double *d_ln_w,
                              double *d_w_q, double *d_w_k,
                              double *d_w_v, double *d_w_o,
                              double *d_alpha_c, double *d_log_beta)
{
    if (!cfg || !cache || !d_out || !cache->x || !cache->q || !cache->k ||
        !cache->v || !cache->y || T == 0u || T != cache->T) return;
    if (!wba_finite_f32(d_out, T * cache->D)) return;
    const size_t D  = cache->D;
    const size_t H  = cache->H;
    const size_t DH = cache->DH;
    const size_t W  = cache->W;
    const size_t max_slots = cache->max_slots;
    const bool euc = (cfg->euclidean_mode != 0);
    const double tau = cfg->tangent_beta;
    const double rho = cfg->nest_decay;
    const size_t nnest = cache->nnest;
    const size_t TD = T * D;
    const bool masked = (attn_mask != NULL);
    const bool use_nest = (!euc && rho > 0.0 && nnest > 0u && !masked);
    const int rho_pos = use_nest ? 1 : 0;

    /* All scratch comes from the reused, grow-only arena. */
    size_t scratch = TD * (5u * sizeof(float) + 3u * sizeof(double)) +
                     D * D * sizeof(float) +
                     (nnest ? nnest : 1u) * D * sizeof(double) * 2u +
                     H * sizeof(double) * 2u +
                     max_slots * (4u * sizeof(void *) + 2u * sizeof(double)) +
                     TD * sizeof(float) + 4096u;
    if (wba_arena_begin(scratch) != WBA_OK) return;

    float *dy     = (float *)wba_arena_take(TD * sizeof(float));
    float *dw_tmp = (float *)wba_arena_take(D * D * sizeof(float));
    float *dUqF   = (float *)wba_arena_take(TD * sizeof(float));
    float *dUkF   = (float *)wba_arena_take(TD * sizeof(float));
    float *dUvF   = (float *)wba_arena_take(TD * sizeof(float));
    float *dxn    = (float *)wba_arena_take(TD * sizeof(float));
    double *dq    = (double *)wba_arena_take(TD * sizeof(double));
    double *dk    = (double *)wba_arena_take(TD * sizeof(double));
    double *dv    = (double *)wba_arena_take(TD * sizeof(double));
    double *dkN   = (double *)wba_arena_take((nnest ? nnest : 1u) * D * sizeof(double));
    double *dvN   = (double *)wba_arena_take((nnest ? nnest : 1u) * D * sizeof(double));
    double *dbeta = (double *)wba_arena_take(H * sizeof(double));
    double *dch   = (double *)wba_arena_take(H * sizeof(double));
    const double **kp = (const double **)wba_arena_take(max_slots * sizeof(*kp));
    const double **vp = (const double **)wba_arena_take(max_slots * sizeof(*vp));
    double **dkp = (double **)wba_arena_take(max_slots * sizeof(*dkp));
    double **dvp = (double **)wba_arena_take(max_slots * sizeof(*dvp));
    double *dp = (double *)wba_arena_take(max_slots * sizeof(double));
    double *pw = (double *)wba_arena_take(max_slots * sizeof(double));
    double *thbuf = (double *)wba_arena_take(max_slots * sizeof(double));
    float *d_out_eff_buf = (cfg->mix_scale > 0.0) ? (float *)wba_arena_take(TD * sizeof(float)) : NULL;

    if (!dy || !dw_tmp || !dUqF || !dUkF || !dUvF || !dxn || !dq || !dk || !dv ||
        !dkN || !dvN || !dbeta || !dch || !kp || !vp || !dkp || !dvp || !dp ||
        !pw || !thbuf || (cfg->mix_scale > 0.0 && !d_out_eff_buf)) {
        return;
    }
    memset(dUqF, 0, TD * sizeof(float));
    memset(dUkF, 0, TD * sizeof(float));
    memset(dUvF, 0, TD * sizeof(float));
    memset(dxn, 0, TD * sizeof(float));
    memset(dq, 0, TD * sizeof(double));
    memset(dk, 0, TD * sizeof(double));
    memset(dv, 0, TD * sizeof(double));
    memset(dkN, 0, (nnest ? nnest : 1u) * D * sizeof(double));
    memset(dvN, 0, (nnest ? nnest : 1u) * D * sizeof(double));
    memset(dbeta, 0, H * sizeof(double));
    memset(dch, 0, H * sizeof(double));

    WuBuTileConfig tcfg = wba_tile_cfg();
    double d_c_sum = 0.0;

    /* out projection: out = mix_scale * (y * W_o^T) */
    const float *d_out_use = d_out;
    if (cfg->mix_scale > 0.0) {
        if (cfg->d_mix_scale) {
            if (wba_gemm(T, D, D, cache->y, false, w_o, true, d_out_eff_buf, false, &tcfg, NULL) == 0) {
                double dm = 0.0;
                for (size_t i = 0; i < TD; i++) dm += (double)d_out[i] * (double)d_out_eff_buf[i];
                *cfg->d_mix_scale += dm;
            }
        }
        float ms = (float)cfg->mix_scale;
        for (size_t i = 0; i < TD; i++) d_out_eff_buf[i] = d_out[i] * ms;
        d_out_use = d_out_eff_buf;
    }
    if (wba_gemm(T, D, D, d_out_use, false, w_o, false, dy, false, &tcfg, NULL) != 0) return;
    if (wba_gemm(D, D, T, d_out_use, true, cache->y, false, dw_tmp, false, &tcfg, NULL) != 0) return;
    for (size_t i = 0; i < D * D; i++) d_w_o[i] += (double)dw_tmp[i];

    /* Differential Transformer paired-head subtraction backward (W2500-0334) */
    if (cfg->attn_diff && (H % 2u) == 0u && cache->y_raw) {
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g] : -1.4;
            double lam = 1.0 / (1.0 + exp(-raw));
            double d_lam = 0.0;
            for (size_t t = 0; t < T; t++) {
                size_t b1 = t * D + (2u * g) * DH;
                size_t b2 = t * D + (2u * g + 1u) * DH;
                for (size_t j = 0; j < DH; j++) {
                    double dy1 = (double)dy[b1 + j];
                    double dy2 = (double)dy[b2 + j];
                    double y1 = (double)cache->y_raw[b1 + j];
                    double y2 = (double)cache->y_raw[b2 + j];
                    d_lam += -dy1 * y2 - dy2 * y1;
                    dy[b1 + j] = (float)(dy1 - lam * dy2);
                    dy[b2 + j] = (float)(dy2 - lam * dy1);
                }
            }
            if (cfg->d_diff_lambda) {
                cfg->d_diff_lambda[g] += d_lam * lam * (1.0 - lam);
            }
        }
    }

    const float *y_pre = (cfg->attn_diff && (H % 2u) == 0u && cache->y_raw) ? cache->y_raw : cache->y;

    /* Stream per-query tiles. */
    for (size_t t0 = 0; t0 < T; t0 += WBA_QTILE) {
        size_t t1 = t0 + WBA_QTILE;
        if (t1 > T) t1 = T;
        for (size_t t = t0; t < t1; t++) {
            for (size_t h = 0; h < H; h++) {
                const double c_h = cache->c_head ? cache->c_head[h] : cache->c;
                const double beta_h = cache->beta ? cache->beta[h] : 1.0;
                size_t kh = wba_kv_head(cfg, h);
                int nslots;

                if (!masked) {
                    nslots = wba_slot_map(t, W, rho_pos, kh, D, DH,
                                          cache->k, cache->v, cache->knest, cache->vnest,
                                          kp, vp);
                    for (int i = 0; i < nslots; i++) {
                        if (t < W) {
                            size_t s = (size_t)i;
                            dkp[i] = dk + s * D + kh * DH;
                            dvp[i] = dv + s * D + kh * DH;
                        } else if (rho_pos) {
                            if (i == 0) {
                                dkp[i] = dkN + (t - W) * D + kh * DH;
                                dvp[i] = dvN + (t - W) * D + kh * DH;
                            } else {
                                size_t s = t - W + (size_t)i;
                                dkp[i] = dk + s * D + kh * DH;
                                dvp[i] = dv + s * D + kh * DH;
                            }
                        } else {
                            size_t s = t - W + 1u + (size_t)i;
                            dkp[i] = dk + s * D + kh * DH;
                            dvp[i] = dv + s * D + kh * DH;
                        }
                    }
                } else {
                    /* Span-masked path: allowed keys in ascending index order. */
                    const uint8_t *mrow = attn_mask + t * T;
                    nslots = 0;
                    for (size_t s = 0; s < T; s++) {
                        if (!mrow[s]) continue;
                        kp[nslots] = cache->k + s * D + h * DH;
                        vp[nslots] = cache->v + s * D + h * DH;
                        dkp[nslots] = dk + s * D + h * DH;
                        dvp[nslots] = dv + s * D + h * DH;
                        nslots++;
                    }
                }

                const double *qt = cache->q + t * D + h * DH;
                double dyt[WBA_STACK_D];
                for (size_t j = 0; j < DH; j++) dyt[j] = (double)dy[t * D + h * DH + j];

                /* Reconstruct probabilities: cached for windowed, recomputed
                 * from the same streamed score tile for the masked path. */
                if (masked) {
                    if (nslots == 0) continue;
                    double mx = -1e30;
                    for (int i = 0; i < nslots; i++) {
                        double sc;
                        if (euc) {
                            sc = beta_h * wba_dot(qt, kp[i], DH) / sqrt((double)DH);
                        } else {
                            sc = wba_geo_score_fwd(c_h, beta_h, qt, kp[i], DH);
                        }
                        thbuf[i] = 0.0;
                        if (cfg->score_softcap > 0.0) {
                            thbuf[i] = tanh(sc / cfg->score_softcap);
                            sc = cfg->score_softcap * thbuf[i];
                        }
                        pw[i] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double sum = 0.0;
                    for (int i = 0; i < nslots; i++) {
                        pw[i] = exp(pw[i] - mx);
                        sum += pw[i];
                    }
                    if (!(sum > 0.0) || !isfinite(sum)) {
                        double uni = 1.0 / (double)nslots;
                        for (int i = 0; i < nslots; i++) pw[i] = uni;
                    } else {
                        for (int i = 0; i < nslots; i++) pw[i] /= sum;
                    }
                } else {
                    const float *pstore = cache->p + (t * H + h) * max_slots;
                    for (int i = 0; i < nslots; i++) pw[i] = (double)pstore[i];
                }

                const double *thcap_row = NULL;
                if (cfg->score_softcap > 0.0) {
                    if (masked) {
                        thcap_row = thbuf;
                    } else {
                        thcap_row = cache->th_cap + (t * H + h) * max_slots;
                    }
                }

                double mP_t[WBA_STACK_D];
                const double *mp_row = NULL;
                if (!euc) {
                    double ytmp[WBA_STACK_D];
                    for (size_t j = 0; j < DH; j++)
                        ytmp[j] = (double)y_pre[t * D + h * DH + j];
                    wubu_exp_map_zero(c_h, ytmp, mP_t, DH);
                    mp_row = mP_t;
                }

                wba_row_bwd(cfg, euc ? 1 : 0, nslots, c_h, beta_h,
                            qt, kp, vp, dkp, dvp, dyt, pw,
                            thcap_row, mp_row, dq + t * D + h * DH, dp,
                            &dbeta[h], &dch[h]);
            }
        }
    }

    /* Nest recurrence BPTT (t = T-1 .. W) */
    if (use_nest) {
        double w2[2] = { rho, 1.0 };
        for (size_t ee = nnest; ee-- > 0u; ) {
            for (size_t h = 0; h < H; h++) {
                const double c_h = cache->c_head ? cache->c_head[h] : cache->c;
                double *dkn = dkN + ee * D + h * DH;
                double *dvn = dvN + ee * D + h * DH;
                if (ee == 0u) {
                    for (size_t j = 0; j < DH; j++) {
                        dk[h * DH + j] += dkn[j];
                        dv[h * DH + j] += dvn[j];
                    }
                } else {
                    const double *kpts[2] = {
                        cache->knest + (ee - 1u) * D + h * DH,
                        cache->k + ee * D + h * DH
                    };
                    const double *vpts[2] = {
                        cache->vnest + (ee - 1u) * D + h * DH,
                        cache->v + ee * D + h * DH
                    };
                    double *kdst[2] = {
                        dkN + (ee - 1u) * D + h * DH,
                        dk + ee * D + h * DH
                    };
                    double *vdst[2] = {
                        dvN + (ee - 1u) * D + h * DH,
                        dv + ee * D + h * DH
                    };
                    double w2_eff[2] = { w2[0], cfg->hyp_evict ? wba_hyp_evict_w_fwd(c_h, kpts[0], kpts[1], DH) : w2[1] };
                    double dw_k[2] = { 0.0, 0.0 }, dw_v[2] = { 0.0, 0.0 };
                    wba_midpoint_bwd(c_h, kpts, w2_eff, 2, dkn, kdst, dw_k, &dch[h], DH);
                    wba_midpoint_bwd(c_h, vpts, w2_eff, 2, dvn, vdst, dw_v, &dch[h], DH);
                    if (cfg->hyp_evict) {
                        wba_hyp_evict_w_bwd(c_h, kpts[0], kpts[1], DH, dw_k[1] + dw_v[1],
                                            kdst[0], kdst[1], &dch[h]);
                    }
                }
            }
        }
    }

    /* Tangent-lift backward (or identity in Euclidean mode) */
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            const double c_h = cache->c_head ? cache->c_head[h] : cache->c;
            size_t base = t * D + h * DH;
            if (euc) {
                for (size_t j = 0; j < DH; j++) {
                    dUqF[base + j] = (float)dq[base + j];
                    dUkF[base + j] = (float)dk[base + j];
                    dUvF[base + j] = (float)dv[base + j];
                }
            } else {
                double u[WBA_STACK_D], du[WBA_STACK_D];
                for (size_t j = 0; j < DH; j++) u[j] = (double)cache->Uq[base + j];
                wba_lift_bwd(c_h, tau, u, dq + base, du, &dch[h], DH);
                for (size_t j = 0; j < DH; j++) dUqF[base + j] = (float)du[j];

                for (size_t j = 0; j < DH; j++) u[j] = (double)cache->Uk[base + j];
                wba_lift_bwd(c_h, tau, u, dk + base, du, &dch[h], DH);
                for (size_t j = 0; j < DH; j++) dUkF[base + j] = (float)du[j];

                for (size_t j = 0; j < DH; j++) u[j] = (double)cache->Uv[base + j];
                wba_lift_bwd(c_h, tau, u, dv + base, du, &dch[h], DH);
                for (size_t j = 0; j < DH; j++) dUvF[base + j] = (float)du[j];
            }
        }
    }

    /* QK-Norm backward */
    if (cfg->qk_norm) {
        for (size_t t = 0; t < T; t++) {
            for (size_t h = 0; h < H; h++) {
                size_t base = t * D + h * DH;
                double s_h = cfg->qk_scale ? (double)cfg->qk_scale[h] : 1.0;
                double rq = (double)cache->rrms_q[t * H + h];
                double rk = (double)cache->rrms_k[t * H + h];
                double dot_q = 0.0, dot_k = 0.0, ds_h = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double gq = (double)dUqF[base + j];
                    double gk = (double)dUkF[base + j];
                    double uq_r = (double)cache->Uq_raw[base + j];
                    double uk_r = (double)cache->Uk_raw[base + j];
                    ds_h += gq * uq_r * rq + gk * uk_r * rk;
                    dot_q += gq * s_h * uq_r;
                    dot_k += gk * s_h * uk_r;
                }
                if (cfg->d_qk_scale) cfg->d_qk_scale[h] += ds_h;
                double scale_q = (rq * rq * dot_q) / (double)DH;
                double scale_k = (rk * rk * dot_k) / (double)DH;
                for (size_t j = 0; j < DH; j++) {
                    double gq = (double)dUqF[base + j];
                    double gk = (double)dUkF[base + j];
                    double uq_r = (double)cache->Uq_raw[base + j];
                    double uk_r = (double)cache->Uk_raw[base + j];
                    dUqF[base + j] = (float)(rq * (gq * s_h - uq_r * scale_q));
                    dUkF[base + j] = (float)(rk * (gk * s_h - uk_r * scale_k));
                }
            }
        }
    }

    /* Projection backward */
    if (wba_gemm(D, D, T, dUqF, true, cache->xn, false, dw_tmp, false, &tcfg, NULL) != 0) return;
    for (size_t i = 0; i < D * D; i++) d_w_q[i] += (double)dw_tmp[i];
    if (wba_gemm(D, D, T, dUkF, true, cache->xn, false, dw_tmp, false, &tcfg, NULL) != 0) return;
    for (size_t i = 0; i < D * D; i++) d_w_k[i] += (double)dw_tmp[i];
    if (wba_gemm(D, D, T, dUvF, true, cache->xn, false, dw_tmp, false, &tcfg, NULL) != 0) return;
    for (size_t i = 0; i < D * D; i++) d_w_v[i] += (double)dw_tmp[i];

    if (wba_gemm(T, D, D, dUqF, false, w_q, false, dxn, false, &tcfg, NULL) != 0) return;
    if (wba_gemm(T, D, D, dUkF, false, w_k, false, dxn, true, &tcfg, NULL) != 0) return;
    if (wba_gemm(T, D, D, dUvF, false, w_v, false, dxn, true, &tcfg, NULL) != 0) return;

    /* ln_attn rmsnorm backward (accumulates into dx_acc) */
    wba_rmsnorm_bwd(cache->x, cache->ln_w, cache->rrms, dxn, dx_acc, d_ln_w, T, D);

    for (size_t h = 0; h < H; h++) d_c_sum += dch[h];
    if (d_alpha_c) {
        *d_alpha_c += d_c_sum * wubu_ball_attn_curvature_deriv(cfg->c_min, cfg->c_max,
                                                                cache->alpha_c);
    }
    if (d_log_beta) {
        for (size_t h = 0; h < H; h++) {
            d_log_beta[h] += dbeta[h] * cache->beta[h];
        }
    }
}

/* ---------------- Recurrent single-token step ---------------- */
static void wba_matvec(const float *W, const float *x, float *y, size_t rows, size_t cols)
{
#if WUBU_BALL_ATTN_USE_KERNELS
    wubu_kmatmul_f32(1u, rows, cols, x, false, W, true, y, false);
#else
    for (size_t r = 0; r < rows; r++) {
        const float *wr = W + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) acc += (double)wr[c] * (double)x[c];
        y[r] = (float)acc;
    }
#endif
}

/* Compact the KV ring buffer to its live prefix. Returns the number of live
 * slots (>= 0) or a structured error code. */
int wubu_ball_attn_slot_compact(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg)
{
    if (!st || !cfg || !st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest)
        return WBA_ERR_INVALID;
    const size_t D = cfg->d_model;
    const size_t W = cfg->attn_window;
    if (D == 0u || W == 0u || W > SIZE_MAX / D) return WBA_ERR_INVALID;
    uint32_t live = (st->count < (uint32_t)W) ? st->count : (uint32_t)W;
    if (st->count >= (uint32_t)W) {
        size_t start = (size_t)(st->count % (uint32_t)W);
        if (start != 0u) {
            float *tk = (float *)malloc(W * D * sizeof(float));
            float *tv = (float *)malloc(W * D * sizeof(float));
            if (!tk || !tv) {
                free(tk); free(tv);
                return WBA_ERR_ALLOC;
            }
            for (size_t i = 0; i < W; i++) {
                size_t src = (start + i) % W;
                memcpy(tk + i * D, st->k_ring + src * D, D * sizeof(float));
                memcpy(tv + i * D, st->v_ring + src * D, D * sizeof(float));
            }
            memcpy(st->k_ring, tk, W * D * sizeof(float));
            memcpy(st->v_ring, tv, W * D * sizeof(float));
            free(tk); free(tv);
        }
        st->count = (uint32_t)W;
    } else {
        if (live < (uint32_t)W) {
            memset(st->k_ring + (size_t)live * D, 0, (W - (size_t)live) * D * sizeof(float));
            memset(st->v_ring + (size_t)live * D, 0, (W - (size_t)live) * D * sizeof(float));
        }
    }
    return (int)live;
}

/* Explicit reset schedule: reset when step_index is a multiple of reset_period.
 * Returns 1 if a reset happened, 0 otherwise, negative on invalid arguments. */
int wubu_ball_attn_slot_reset_schedule(WuBuBallAttnSlotState *st,
                                       const WuBuBallAttnCfg *cfg,
                                       uint32_t step_index, uint32_t reset_period)
{
    if (!st || !cfg || cfg->attn_window == 0u || cfg->d_model == 0u) return WBA_ERR_INVALID;
    if (reset_period == 0u) return 0;
    if ((step_index % reset_period) != 0u) return 0;
    wubu_ball_attn_slot_reset(st, cfg);
    return 1;
}

/* Public curvature-schedule helper: fill n_heads curvatures for a given step.
 * alpha_heads, when non-NULL, is a [n_heads] raw-alpha table; otherwise the
 * scalar alpha is shared. A non-zero reset_period rotates the table across
 * schedule segments so every head sees time-varying curvature. */
int wubu_ball_attn_curvature_schedule(const WuBuBallAttnCfg *cfg,
                                      const float *alpha_c,
                                      const float *alpha_c_heads,
                                      size_t n_heads, uint32_t step_index,
                                      uint32_t reset_period, double *c_out)
{
    if (!cfg || !c_out || n_heads == 0u || n_heads > WUBU_BALL_ATTN_MAX_HEADS)
        return WBA_ERR_INVALID;
    WbaCurvTable ct;
    double ah[WUBU_BALL_ATTN_MAX_HEADS];
    const double *ahp = NULL;
    if (alpha_c_heads) {
        for (size_t h = 0; h < n_heads; h++) {
            if (!isfinite((double)alpha_c_heads[h])) return WBA_ERR_NONFINITE;
            ah[h] = (double)alpha_c_heads[h];
        }
        ahp = ah;
    } else if (!alpha_c) {
        return WBA_ERR_INVALID;
    }
    int rc = wba_curv_table_fill(cfg, alpha_c, ahp, n_heads, &ct);
    if (rc != WBA_OK) return rc;
    if (reset_period > 0u) {
        wba_curv_table_rotate(&ct, step_index / reset_period, 1u);
    }
    for (size_t h = 0; h < n_heads; h++) c_out[h] = ct.c[h];
    return WBA_OK;
}

static int wba_step_core(const WuBuBallAttnCfg *cfg,
                         const WbaCurvTable *ct,
                         WuBuBallAttnSlotState *st,
                         const float *x, const float *ln_w,
                         const float *w_q, const float *w_k,
                         const float *w_v, const float *w_o,
                         const float *log_beta,
                         float *out, double *out_max_bn2)
{
    if (!cfg || !ct || !st || !x || !ln_w || !w_q || !w_k || !w_v || !w_o ||
        !log_beta || !out || cfg->attn_window == 0u) {
        return WBA_ERR_INVALID;
    }
    if (!st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest) return WBA_ERR_INVALID;
    const size_t D  = cfg->d_model;
    const size_t H  = cfg->n_heads;
    const size_t DH = cfg->d_head;
    const size_t W  = cfg->attn_window;
    if (D == 0u || H == 0u || DH == 0u || DH > WBA_STACK_D ||
        H > WUBU_BALL_ATTN_MAX_HEADS || DH * H != D || ct->n_heads != H ||
        W > SIZE_MAX / D) {
        return WBA_ERR_INVALID;
    }
    if (!isfinite(cfg->tangent_beta) || !isfinite(cfg->nest_decay) ||
        !isfinite(cfg->score_softcap)) {
        return WBA_ERR_NONFINITE;
    }
    if (st->count == UINT32_MAX) return WBA_ERR_CAPACITY;
    memset(out, 0, D * sizeof(float));
    if (!wba_finite_f32(x, D) || !wba_finite_f32(ln_w, D) ||
        !wba_finite_f32(w_q, D * D) || !wba_finite_f32(w_k, D * D) ||
        !wba_finite_f32(w_v, D * D) || !wba_finite_f32(w_o, D * D) ||
        !wba_finite_f32(log_beta, H) ||
        (cfg->qk_scale && !wba_finite_f32(cfg->qk_scale, H))) {
        return WBA_ERR_NONFINITE;
    }

    const bool euc = (cfg->euclidean_mode != 0);
    const double tau = cfg->tangent_beta;
    const double rho = cfg->nest_decay;

    size_t scratch = 5u * D * sizeof(float) + 4u * D * sizeof(double) +
                     (W + 1u) * D * sizeof(double) * 2u +
                     (W + 1u) * (2u * sizeof(double) + 2u * sizeof(void *)) + 4096u;
    if (wba_arena_begin(scratch) != WBA_OK) return WBA_ERR_ALLOC;

    float *xn   = (float *)wba_arena_take(D * sizeof(float));
    float *uq   = (float *)wba_arena_take(D * sizeof(float));
    float *uk   = (float *)wba_arena_take(D * sizeof(float));
    float *uv   = (float *)wba_arena_take(D * sizeof(float));
    double *qh  = (double *)wba_arena_take(D * sizeof(double));
    double *kh  = (double *)wba_arena_take(D * sizeof(double));
    double *vh  = (double *)wba_arena_take(D * sizeof(double));
    double *yh  = (double *)wba_arena_take(D * sizeof(double));
    const double **kp = (const double **)wba_arena_take((W + 1u) * sizeof(*kp));
    const double **vp = (const double **)wba_arena_take((W + 1u) * sizeof(*vp));
    double *slotK = (double *)wba_arena_take((W + 1u) * D * sizeof(double));
    double *slotV = (double *)wba_arena_take((W + 1u) * D * sizeof(double));
    double *scores = (double *)wba_arena_take((W + 1u) * sizeof(double));
    double *pw = (double *)wba_arena_take((W + 1u) * sizeof(double));
    float *otmp = (float *)wba_arena_take(D * sizeof(float));

    if (!xn || !uq || !uk || !uv || !qh || !kh || !vh || !yh || !kp || !vp ||
        !slotK || !slotV || !scores || !pw || !otmp) {
        return WBA_ERR_ALLOC;
    }

    float rrms = 0.0f;
    wba_rmsnorm_fwd(x, ln_w, xn, &rrms, 1u, D);
    (void)rrms;
    wba_matvec(w_q, xn, uq, D, D);
    wba_matvec(w_k, xn, uk, D, D);
    wba_matvec(w_v, xn, uv, D, D);
    if (!wba_finite_f32(uq, D) || !wba_finite_f32(uk, D) || !wba_finite_f32(uv, D))
        return WBA_ERR_NONFINITE;
    if (cfg->qk_norm) {
        for (size_t h = 0; h < H; h++) {
            size_t base = h * DH;
            double s_h = cfg->qk_scale ? (double)cfg->qk_scale[h] : 1.0;
            double ssq = 0.0, ssk = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double qv = (double)uq[base + j];
                double kv = (double)uk[base + j];
                ssq += qv * qv;
                ssk += kv * kv;
            }
            double rq = 1.0 / sqrt(ssq / (double)DH + 1e-5);
            double rk = 1.0 / sqrt(ssk / (double)DH + 1e-5);
            for (size_t j = 0; j < DH; j++) {
                uq[base + j] = (float)((double)uq[base + j] * rq * s_h);
                uk[base + j] = (float)((double)uk[base + j] * rk * s_h);
            }
        }
    }

    double max_bn2 = 0.0;
    double uvec[WBA_STACK_D];
    for (size_t h = 0; h < H; h++) {
        const double c_h = ct->c[h];
        size_t base = h * DH;
        if (euc) {
            for (size_t j = 0; j < DH; j++) {
                qh[base + j] = (double)uq[base + j];
                kh[base + j] = (double)uk[base + j];
                vh[base + j] = (double)uv[base + j];
            }
        } else {
            for (size_t j = 0; j < DH; j++) uvec[j] = (double)uq[base + j];
            wba_lift_fwd(c_h, tau, uvec, qh + base, DH);
            for (size_t j = 0; j < DH; j++) uvec[j] = (double)uk[base + j];
            wba_lift_fwd(c_h, tau, uvec, kh + base, DH);
            for (size_t j = 0; j < DH; j++) uvec[j] = (double)uv[base + j];
            wba_lift_fwd(c_h, tau, uvec, vh + base, DH);
            double qn2 = 0.0, kn2 = 0.0, vn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                if (!isfinite(qh[base + j]) || !isfinite(kh[base + j]) || !isfinite(vh[base + j]))
                    return WBA_ERR_NONFINITE;
                qn2 += qh[base + j] * qh[base + j];
                kn2 += kh[base + j] * kh[base + j];
                vn2 += vh[base + j] * vh[base + j];
            }
            if (c_h * qn2 > max_bn2) max_bn2 = c_h * qn2;
            if (c_h * kn2 > max_bn2) max_bn2 = c_h * kn2;
            if (c_h * vn2 > max_bn2) max_bn2 = c_h * vn2;
        }
    }

    uint32_t t = st->count;
    uint32_t pos = (uint32_t)(t % W);

    /* Evict oldest ring entry into nested summary ball (hyperbolic + nesting). */
    if (!euc && rho > 0.0 && t >= W) {
        for (size_t h = 0; h < H; h++) {
            const double c_h = ct->c[h];
            double ke[WBA_STACK_D], ve[WBA_STACK_D];
            double kn[WBA_STACK_D], vn[WBA_STACK_D];
            for (size_t j = 0; j < DH; j++) {
                ke[j] = (double)st->k_ring[(size_t)pos * D + h * DH + j];
                ve[j] = (double)st->v_ring[(size_t)pos * D + h * DH + j];
            }
            if (st->nest_count == 0u) {
                memcpy(kn, ke, DH * sizeof(double));
                memcpy(vn, ve, DH * sizeof(double));
            } else {
                double w2[2] = { rho, 1.0 };
                double kprev[WBA_STACK_D], vprev[WBA_STACK_D];
                for (size_t j = 0; j < DH; j++) {
                    kprev[j] = (double)st->k_nest[h * DH + j];
                    vprev[j] = (double)st->v_nest[h * DH + j];
                }
                const double *kpts[2] = { kprev, ke };
                const double *vpts[2] = { vprev, ve };
                double w2_eff[2] = { w2[0], cfg->hyp_evict ? wba_hyp_evict_w_fwd(c_h, kpts[0], kpts[1], DH) : w2[1] };
                wba_midpoint_fwd(c_h, kpts, w2_eff, 2, kn, DH);
                wba_midpoint_fwd(c_h, vpts, w2_eff, 2, vn, DH);
            }
            double knn2 = 0.0, vnn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                if (!isfinite(kn[j]) || !isfinite(vn[j])) return WBA_ERR_NONFINITE;
                st->k_nest[h * DH + j] = (float)kn[j];
                st->v_nest[h * DH + j] = (float)vn[j];
                knn2 += kn[j] * kn[j];
                vnn2 += vn[j] * vn[j];
            }
            if (c_h * knn2 > max_bn2) max_bn2 = c_h * knn2;
            if (c_h * vnn2 > max_bn2) max_bn2 = c_h * vnn2;
        }
        st->nest_count++;
    }

    /* Push current lifted key/value into ring. */
    for (size_t j = 0; j < D; j++) {
        st->k_ring[(size_t)pos * D + j] = (float)kh[j];
        st->v_ring[(size_t)pos * D + j] = (float)vh[j];
    }

    /* Build slot point arrays (into slotK/slotV) for the active window. */
    int nslots = 0;
    if (t < W) {
        nslots = (int)(t + 1u);
        for (uint32_t i = 0; i <= t; i++) {
            for (size_t j = 0; j < D; j++) {
                slotK[(size_t)i * D + j] = (double)st->k_ring[(size_t)i * D + j];
                slotV[(size_t)i * D + j] = (double)st->v_ring[(size_t)i * D + j];
            }
        }
    } else if (!euc && rho > 0.0) {
        nslots = (int)(W + 1u);
        for (size_t j = 0; j < D; j++) {
            slotK[j] = (double)st->k_nest[j];
            slotV[j] = (double)st->v_nest[j];
        }
        for (uint32_t i = 1; i <= W; i++) {
            uint32_t s = t - W + i;
            uint32_t ridx = (uint32_t)(s % W);
            for (size_t j = 0; j < D; j++) {
                slotK[(size_t)i * D + j] = (double)st->k_ring[(size_t)ridx * D + j];
                slotV[(size_t)i * D + j] = (double)st->v_ring[(size_t)ridx * D + j];
            }
        }
    } else {
        nslots = (int)W;
        for (uint32_t i = 0; i < W; i++) {
            uint32_t s = t - W + 1u + i;
            uint32_t ridx = (uint32_t)(s % W);
            for (size_t j = 0; j < D; j++) {
                slotK[(size_t)i * D + j] = (double)st->k_ring[(size_t)ridx * D + j];
                slotV[(size_t)i * D + j] = (double)st->v_ring[(size_t)ridx * D + j];
            }
        }
    }

    const double inv_sqD = 1.0 / sqrt((double)DH);
    for (size_t h = 0; h < H; h++) {
        const double c_h = ct->c[h];
        size_t kh_idx = wba_kv_head(cfg, h);
        for (int i = 0; i < nslots; i++) {
            kp[i] = slotK + (size_t)i * D + kh_idx * DH;
            vp[i] = slotV + (size_t)i * D + kh_idx * DH;
        }
        const double *qt = qh + h * DH;
        double lb = (double)log_beta[h];
        if (lb > WBA_LOG_BETA_LIMIT) lb = WBA_LOG_BETA_LIMIT;
        if (lb < -WBA_LOG_BETA_LIMIT) lb = -WBA_LOG_BETA_LIMIT;
        double beta_h = exp(lb);

        for (int i = 0; i < nslots; i++) {
            double sc;
            if (euc) {
                sc = beta_h * wba_dot(qt, kp[i], DH) * inv_sqD;
            } else {
                sc = wba_geo_score_fwd(c_h, beta_h, qt, kp[i], DH);
            }
            if (cfg->score_softcap > 0.0) sc = cfg->score_softcap * tanh(sc / cfg->score_softcap);
            scores[i] = sc;
        }
        double mx = -1e30;
        for (int i = 0; i < nslots; i++) if (scores[i] > mx) mx = scores[i];
        double sum = 0.0;
        for (int i = 0; i < nslots; i++) { pw[i] = exp(scores[i] - mx); sum += pw[i]; }
        if (!(sum > 0.0) || !isfinite(sum)) {
            double uni = 1.0 / (double)nslots;
            for (int i = 0; i < nslots; i++) pw[i] = uni;
        } else {
            for (int i = 0; i < nslots; i++) pw[i] /= sum;
        }

        if (euc) {
            for (size_t j = 0; j < DH; j++) {
                double acc = 0.0;
                for (int i = 0; i < nslots; i++) acc += pw[i] * vp[i][j];
                yh[h * DH + j] = acc;
            }
        } else {
            double mP_t[WBA_STACK_D];
            wba_midpoint_fwd(c_h, vp, pw, nslots, mP_t, DH);
            double mn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                if (!isfinite(mP_t[j])) return WBA_ERR_NONFINITE;
                mn2 += mP_t[j] * mP_t[j];
            }
            if (c_h * mn2 > max_bn2) max_bn2 = c_h * mn2;
            double y_t[WBA_STACK_D];
            wubu_log_map_zero(c_h, mP_t, y_t, DH);
            for (size_t j = 0; j < DH; j++) yh[h * DH + j] = y_t[j];
        }
    }

    /* Differential Transformer paired-head subtraction (W2500-0334) */
    if (cfg->attn_diff && (H % 2u) == 0u) {
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g] : -1.4;
            double lam = 1.0 / (1.0 + exp(-raw));
            size_t b1 = (2u * g) * DH;
            size_t b2 = (2u * g + 1u) * DH;
            for (size_t j = 0; j < DH; j++) {
                double y1 = yh[b1 + j];
                double y2 = yh[b2 + j];
                yh[b1 + j] = y1 - lam * y2;
                yh[b2 + j] = y2 - lam * y1;
            }
        }
    }

    for (size_t j = 0; j < D; j++) otmp[j] = (float)yh[j];
    wba_matvec(w_o, otmp, out, D, D);
    if (!wba_finite_f32(out, D)) return WBA_ERR_NONFINITE;

    st->count = t + 1u;
    if (out_max_bn2) *out_max_bn2 = max_bn2;
    return WBA_OK;
}

int wubu_ball_attn_step(const WuBuBallAttnCfg *cfg,
                        WuBuBallAttnSlotState *st,
                        const float *x, const float *ln_w,
                        const float *w_q, const float *w_k,
                        const float *w_v, const float *w_o,
                        const float *alpha_c, const float *log_beta,
                        float *out, double *out_max_bn2)
{
    if (!cfg || !alpha_c) return WBA_ERR_INVALID;
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc != WBA_OK) return rc;
    return wba_step_core(cfg, &ct, st, x, ln_w, w_q, w_k, w_v, w_o,
                         log_beta, out, out_max_bn2);
}

/* Per-head curvature table + explicit reset schedule for the incremental
 * cache. On a scheduled reset the cache restarts from a clean ring and the
 * head curvature table rotates to the next schedule segment. */
int wubu_ball_attn_step_scheduled(const WuBuBallAttnCfg *cfg,
                                  WuBuBallAttnSlotState *st,
                                  const float *alpha_c_heads,
                                  uint32_t step_index, uint32_t reset_period,
                                  const float *x, const float *ln_w,
                                  const float *w_q, const float *w_k,
                                  const float *w_v, const float *w_o,
                                  const float *log_beta,
                                  float *out, double *out_max_bn2)
{
    if (!cfg || !st || !alpha_c_heads) return WBA_ERR_INVALID;
    if (cfg->n_heads == 0u || cfg->n_heads > WUBU_BALL_ATTN_MAX_HEADS) return WBA_ERR_INVALID;
    double lo = 0.0, hi = 0.0;
    int erc = wba_curvature_envelope(cfg, &lo, &hi);
    if (erc != WBA_OK) return erc;
    (void)lo; (void)hi;
    WbaCurvTable base;
    base.n_heads = cfg->n_heads;
    for (size_t h = 0; h < cfg->n_heads; h++) {
        if (!isfinite((double)alpha_c_heads[h])) return WBA_ERR_NONFINITE;
        base.c[h] = wba_curvature_clamp(cfg, wubu_ball_attn_curvature(
                        cfg->c_min, cfg->c_max, (double)alpha_c_heads[h]));
    }
    if (reset_period > 0u && (step_index % reset_period) == 0u) {
        wubu_ball_attn_slot_reset(st, cfg);
        wba_curv_table_rotate(&base, step_index / reset_period, 1u);
    }
    return wba_step_core(cfg, &base, st, x, ln_w, w_q, w_k, w_v, w_o,
                         log_beta, out, out_max_bn2);
}

/* ── Span-aware masked Poincare Ball Attention forward (OMNI-022 / OMNI-034) ── */
static int wba_masked_forward_core(const WuBuBallAttnCfg *cfg,
                                   const WbaCurvTable *ct,
                                   const float *x, const float *ln_w,
                                   const float *w_q, const float *w_k,
                                   const float *w_v, const float *w_o,
                                   const float *log_beta, double alpha_scalar,
                                   const uint8_t *attn_mask,
                                   size_t T, float *out, double *out_max_bn2,
                                   WuBuBallAttnCache **out_cache, int keep_cache)
{
    if (!cfg || !ct || !x || !ln_w || !w_q || !w_k || !w_v || !w_o ||
        !log_beta || !out || T == 0u) {
        return WBA_ERR_INVALID;
    }
    const size_t D  = cfg->d_model;
    const size_t H  = cfg->n_heads;
    const size_t DH = cfg->d_head;
    if (D == 0u || H == 0u || DH == 0u || DH > WBA_STACK_D ||
        H > WUBU_BALL_ATTN_MAX_HEADS || ct->n_heads != H || DH * H != D) {
        return WBA_ERR_INVALID;
    }
    if (!isfinite(cfg->tangent_beta) || !isfinite(cfg->score_softcap)) return WBA_ERR_NONFINITE;
    if (T > SIZE_MAX / D || (T * D) > SIZE_MAX / (sizeof(double) * 8u)) return WBA_ERR_CAPACITY;
    memset(out, 0, T * D * sizeof(float));
    if (!wba_finite_f32(x, T * D) || !wba_finite_f32(ln_w, D) ||
        !wba_finite_f32(w_q, D * D) || !wba_finite_f32(w_k, D * D) ||
        !wba_finite_f32(w_v, D * D) || !wba_finite_f32(w_o, D * D) ||
        !wba_finite_f32(log_beta, H)) {
        return WBA_ERR_NONFINITE;
    }

    const bool euc = (cfg->euclidean_mode != 0);
    const double tau = cfg->tangent_beta;
    const double inv_sqD = 1.0 / sqrt((double)DH);
    const size_t TD = T * D;

    WuBuBallAttnCache *cache = NULL;
    if (keep_cache) {
        cache = (WuBuBallAttnCache *)calloc(1, sizeof(*cache));
        if (!cache) return WBA_ERR_ALLOC;
        cache->T = T; cache->D = D; cache->H = H; cache->DH = DH;
        cache->W = T; cache->max_slots = T; cache->nnest = 0u;
        cache->c = ct->c[0];
        cache->alpha_c = alpha_scalar;
        cache->c_head = (double *)malloc(H * sizeof(double));
        cache->beta   = (double *)malloc(H * sizeof(double));
        cache->x      = (float *)malloc(TD * sizeof(float));
        cache->ln_w   = (float *)malloc(D * sizeof(float));
        cache->xn     = (float *)malloc(TD * sizeof(float));
        cache->rrms   = (float *)malloc(T * sizeof(float));
        cache->Uq     = (float *)malloc(TD * sizeof(float));
        cache->Uk     = (float *)malloc(TD * sizeof(float));
        cache->Uv     = (float *)malloc(TD * sizeof(float));
        cache->q      = (double *)malloc(TD * sizeof(double));
        cache->k      = (double *)malloc(TD * sizeof(double));
        cache->v      = (double *)malloc(TD * sizeof(double));
        cache->y      = (float *)malloc(TD * sizeof(float));
        if (cfg->qk_norm) {
            cache->Uq_raw = (float *)malloc(TD * sizeof(float));
            cache->Uk_raw = (float *)malloc(TD * sizeof(float));
            cache->rrms_q = (float *)malloc(T * H * sizeof(float));
            cache->rrms_k = (float *)malloc(T * H * sizeof(float));
        }
        if (!cache->c_head || !cache->beta || !cache->x || !cache->ln_w ||
            !cache->xn || !cache->rrms || !cache->Uq || !cache->Uk ||
            !cache->Uv || !cache->q || !cache->k || !cache->v || !cache->y ||
            (cfg->qk_norm && (!cache->Uq_raw || !cache->Uk_raw ||
                              !cache->rrms_q || !cache->rrms_k))) {
            wubu_ball_attn_cache_free(cache);
            return WBA_ERR_ALLOC;
        }
        for (size_t h = 0; h < H; h++) {
            cache->c_head[h] = ct->c[h];
            double lb = (double)log_beta[h];
            if (lb > WBA_LOG_BETA_LIMIT) lb = WBA_LOG_BETA_LIMIT;
            if (lb < -WBA_LOG_BETA_LIMIT) lb = -WBA_LOG_BETA_LIMIT;
            cache->beta[h] = exp(lb);
        }
        memcpy(cache->x, x, TD * sizeof(float));
        memcpy(cache->ln_w, ln_w, D * sizeof(float));
    }

    /* Bounded scratch from the reused arena: never a T x T table. */
    size_t scratch = TD * (5u * sizeof(float) + 3u * sizeof(double)) +
                     T * (2u * sizeof(double) + sizeof(void *)) + 4096u;
    if (cfg->qk_norm) scratch += TD * 2u * sizeof(float) + T * H * 2u * sizeof(float);
    if (wba_arena_begin(scratch) != WBA_OK) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_ALLOC;
    }

    float  *xn   = (float *)wba_arena_take(TD * sizeof(float));
    float  *Uq   = (float *)wba_arena_take(TD * sizeof(float));
    float  *Uk   = (float *)wba_arena_take(TD * sizeof(float));
    float  *Uv   = (float *)wba_arena_take(TD * sizeof(float));
    double *q    = (double *)wba_arena_take(TD * sizeof(double));
    double *k    = (double *)wba_arena_take(TD * sizeof(double));
    double *v    = (double *)wba_arena_take(TD * sizeof(double));
    float  *y    = (float *)wba_arena_take(TD * sizeof(float));
    double *scores = (double *)wba_arena_take(T * sizeof(double));
    double *pw     = (double *)wba_arena_take(T * sizeof(double));
    const double **vp = (const double **)wba_arena_take(T * sizeof(const double *));
    float *Uq_raw = NULL, *Uk_raw = NULL, *rrms_q = NULL, *rrms_k = NULL;
    if (cfg->qk_norm) {
        Uq_raw = (float *)wba_arena_take(TD * sizeof(float));
        Uk_raw = (float *)wba_arena_take(TD * sizeof(float));
        rrms_q = (float *)wba_arena_take(T * H * sizeof(float));
        rrms_k = (float *)wba_arena_take(T * H * sizeof(float));
    }
    if (!xn || !Uq || !Uk || !Uv || !q || !k || !v || !y || !scores ||
        !pw || !vp || (cfg->qk_norm && (!Uq_raw || !Uk_raw || !rrms_q || !rrms_k))) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_ALLOC;
    }

    wba_rmsnorm_fwd(x, ln_w, xn, cache ? cache->rrms : NULL, T, D);

    WuBuTileConfig tcfg = wba_tile_cfg();
    if (wba_gemm(T, D, D, xn, false, w_q, true, Uq, false, &tcfg, NULL) != 0 ||
        wba_gemm(T, D, D, xn, false, w_k, true, Uk, false, &tcfg, NULL) != 0 ||
        wba_gemm(T, D, D, xn, false, w_v, true, Uv, false, &tcfg, NULL) != 0) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_INVALID;
    }
    if (!wba_finite_f32(Uq, TD) || !wba_finite_f32(Uk, TD) || !wba_finite_f32(Uv, TD)) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_NONFINITE;
    }
    if (cfg->qk_norm) {
        memcpy(Uq_raw, Uq, TD * sizeof(float));
        memcpy(Uk_raw, Uk, TD * sizeof(float));
        for (size_t t = 0; t < T; t++) {
            for (size_t h = 0; h < H; h++) {
                size_t base = t * D + h * DH;
                double s_h = cfg->qk_scale ? (double)cfg->qk_scale[h] : 1.0;
                double ssq = 0.0, ssk = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double qv = (double)Uq_raw[base + j];
                    double kv = (double)Uk_raw[base + j];
                    ssq += qv * qv;
                    ssk += kv * kv;
                }
                double rq = 1.0 / sqrt(ssq / (double)DH + 1e-5);
                double rk = 1.0 / sqrt(ssk / (double)DH + 1e-5);
                rrms_q[t * H + h] = (float)rq;
                rrms_k[t * H + h] = (float)rk;
                for (size_t j = 0; j < DH; j++) {
                    Uq[base + j] = (float)((double)Uq_raw[base + j] * rq * s_h);
                    Uk[base + j] = (float)((double)Uk_raw[base + j] * rk * s_h);
                }
            }
        }
        if (cache) {
            memcpy(cache->Uq_raw, Uq_raw, TD * sizeof(float));
            memcpy(cache->Uk_raw, Uk_raw, TD * sizeof(float));
            memcpy(cache->rrms_q, rrms_q, T * H * sizeof(float));
            memcpy(cache->rrms_k, rrms_k, T * H * sizeof(float));
        }
    }
    if (cache) {
        memcpy(cache->Uq, Uq, TD * sizeof(float));
        memcpy(cache->Uk, Uk, TD * sizeof(float));
        memcpy(cache->Uv, Uv, TD * sizeof(float));
        memcpy(cache->xn, xn, TD * sizeof(float));
    }

    double max_bn2 = 0.0;
    double uq_b[WBA_STACK_D], uk_b[WBA_STACK_D], uv_b[WBA_STACK_D];
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            const double c_h = ct->c[h];
            size_t base = t * D + h * DH;
            if (euc) {
                for (size_t j = 0; j < DH; j++) {
                    q[base + j] = (double)Uq[base + j];
                    k[base + j] = (double)Uk[base + j];
                    v[base + j] = (double)Uv[base + j];
                }
            } else {
                for (size_t j = 0; j < DH; j++) {
                    uq_b[j] = (double)Uq[base + j];
                    uk_b[j] = (double)Uk[base + j];
                    uv_b[j] = (double)Uv[base + j];
                }
                wba_lift_fwd(c_h, tau, uq_b, q + base, DH);
                wba_lift_fwd(c_h, tau, uk_b, k + base, DH);
                wba_lift_fwd(c_h, tau, uv_b, v + base, DH);
                double qn2 = 0.0, kn2 = 0.0, vn2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    if (!isfinite(q[base + j]) || !isfinite(k[base + j]) || !isfinite(v[base + j])) {
                        wubu_ball_attn_cache_free(cache);
                        return WBA_ERR_NONFINITE;
                    }
                    qn2 += q[base + j] * q[base + j];
                    kn2 += k[base + j] * k[base + j];
                    vn2 += v[base + j] * v[base + j];
                }
                if (c_h * qn2 > max_bn2) max_bn2 = c_h * qn2;
                if (c_h * kn2 > max_bn2) max_bn2 = c_h * kn2;
                if (c_h * vn2 > max_bn2) max_bn2 = c_h * vn2;
            }
        }
    }
    if (cache) {
        memcpy(cache->q, q, TD * sizeof(double));
        memcpy(cache->k, k, TD * sizeof(double));
        memcpy(cache->v, v, TD * sizeof(double));
    }

    /* Stream one query tile at a time; workspace is O(T), never O(T*T). */
    for (size_t t0 = 0; t0 < T; t0 += WBA_QTILE) {
        size_t t1 = t0 + WBA_QTILE;
        if (t1 > T) t1 = T;
        for (size_t t = t0; t < t1; t++) {
            const uint8_t *mrow = attn_mask ? (attn_mask + t * T) : NULL;
            for (size_t h = 0; h < H; h++) {
                const double c_h = ct->c[h];
                const double beta_h = exp((double)((log_beta[h] > WBA_LOG_BETA_LIMIT) ? WBA_LOG_BETA_LIMIT :
                                         ((log_beta[h] < -WBA_LOG_BETA_LIMIT) ? -WBA_LOG_BETA_LIMIT : log_beta[h])));
                const double *qt = q + t * D + h * DH;
                size_t n_allowed = 0u;
                double mx = -1e30;
                for (size_t s = 0; s < T; s++) {
                    bool allow = mrow ? (mrow[s] != 0u) : (s <= t);
                    if (!allow) continue;
                    const double *ks = k + s * D + h * DH;
                    const double *vs = v + s * D + h * DH;
                    double sc;
                    if (euc) {
                        sc = beta_h * wba_dot(qt, ks, DH) * inv_sqD;
                    } else {
                        sc = wba_geo_score_fwd(c_h, beta_h, qt, ks, DH);
                    }
                    if (cfg->score_softcap > 0.0)
                        sc = cfg->score_softcap * tanh(sc / cfg->score_softcap);
                    scores[n_allowed] = sc;
                    vp[n_allowed] = vs;
                    if (sc > mx) mx = sc;
                    n_allowed++;
                }
                float *yt = y + t * D + h * DH;
                if (n_allowed == 0u) {
                    for (size_t j = 0; j < DH; j++) yt[j] = 0.0f;
                    continue;
                }
                double sum = 0.0;
                for (size_t i = 0; i < n_allowed; i++) {
                    pw[i] = exp(scores[i] - mx);
                    sum += pw[i];
                }
                if (!(sum > 0.0) || !isfinite(sum)) {
                    double uni = 1.0 / (double)n_allowed;
                    for (size_t i = 0; i < n_allowed; i++) pw[i] = uni;
                } else {
                    for (size_t i = 0; i < n_allowed; i++) pw[i] /= sum;
                }

                if (euc) {
                    for (size_t j = 0; j < DH; j++) yt[j] = 0.0f;
                    for (size_t i = 0; i < n_allowed; i++)
                        for (size_t j = 0; j < DH; j++)
                            yt[j] += (float)(pw[i] * vp[i][j]);
                } else {
                    double mP_t[WBA_STACK_D], yh[WBA_STACK_D];
                    wba_midpoint_fwd(c_h, vp, pw, (int)n_allowed, mP_t, DH);
                    double mn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        if (!isfinite(mP_t[j])) {
                            wubu_ball_attn_cache_free(cache);
                            return WBA_ERR_NONFINITE;
                        }
                        mn2 += mP_t[j] * mP_t[j];
                    }
                    if (c_h * mn2 > max_bn2) max_bn2 = c_h * mn2;
                    wubu_log_map_zero(c_h, mP_t, yh, DH);
                    for (size_t j = 0; j < DH; j++) {
                        if (!isfinite(yh[j])) {
                            wubu_ball_attn_cache_free(cache);
                            return WBA_ERR_NONFINITE;
                        }
                        yt[j] = (float)yh[j];
                    }
                }
            }
        }
    }
    if (cache) memcpy(cache->y, y, TD * sizeof(float));

    if (wba_gemm(T, D, D, y, false, w_o, true, out, false, &tcfg, NULL) != 0) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_INVALID;
    }
    if (!wba_finite_f32(out, TD)) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_NONFINITE;
    }

    if (out_max_bn2) *out_max_bn2 = max_bn2;
    if (out_cache && keep_cache) *out_cache = cache;
    return WBA_OK;
}

int wubu_ball_attn_forward_masked(const WuBuBallAttnCfg *cfg,
                                  const float *x, const float *ln_w,
                                  const float *w_q, const float *w_k,
                                  const float *w_v, const float *w_o,
                                  const float *alpha_c, const float *log_beta,
                                  const uint8_t *attn_mask,
                                  size_t T, float *out, double *out_max_bn2)
{
    if (!cfg || !alpha_c) return WBA_ERR_INVALID;
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc != WBA_OK) return rc;
    return wba_masked_forward_core(cfg, &ct, x, ln_w, w_q, w_k, w_v, w_o,
                                   log_beta, (double)*alpha_c, attn_mask, T,
                                   out, out_max_bn2, NULL, 0);
}

/* Cached masked forward + shared-core masked backward (new internal API used
 * by the in-file differential oracle and available to callers that declare
 * the prototypes). */
int wubu_ball_attn_forward_masked_cached(const WuBuBallAttnCfg *cfg,
                                         const float *x, const float *ln_w,
                                         const float *w_q, const float *w_k,
                                         const float *w_v, const float *w_o,
                                         const float *alpha_c, const float *log_beta,
                                         const uint8_t *attn_mask,
                                         size_t T, float *out, double *out_max_bn2,
                                         WuBuBallAttnCache **out_cache)
{
    if (!cfg || !alpha_c || !out_cache) return WBA_ERR_INVALID;
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc != WBA_OK) return rc;
    return wba_masked_forward_core(cfg, &ct, x, ln_w, w_q, w_k, w_v, w_o,
                                   log_beta, (double)*alpha_c, attn_mask, T,
                                   out, out_max_bn2, out_cache, 1);
}

void wubu_ball_attn_backward_masked(const WuBuBallAttnCfg *cfg,
                                    const WuBuBallAttnCache *cache,
                                    const uint8_t *attn_mask,
                                    const float *d_out, size_t T,
                                    float *dx_acc,
                                    const float *w_q, const float *w_k,
                                    const float *w_v, const float *w_o,
                                    double *d_ln_w,
                                    double *d_w_q, double *d_w_k,
                                    double *d_w_v, double *d_w_o,
                                    double *d_alpha_c, double *d_log_beta)
{
    wba_backward_core(cfg, cache, attn_mask ? attn_mask : (const uint8_t *)NULL,
                      d_out, T, dx_acc, w_q, w_k, w_v, w_o, d_ln_w,
                      d_w_q, d_w_k, d_w_v, d_w_o, d_alpha_c, d_log_beta);
}

/* =====================================================================
 * Multi-Head Latent Attention (MLA) with compressed KV cache
 * ===================================================================== */

struct WuBuMlaAttnCache {
    size_t T, D, H, DH, R, r, W;
    double tau;
    double *beta;     /* [H] inverse temperature in score */
    double *x;        /* [T*D] normalized input */
    double *q;        /* [T*D] W_q x (raw, pre-RoPE) */
    double *latent;   /* [T*R] ball-closed c_KV (the compressed KV cache) */
    double *krope;    /* [T*r] RoPE(W_kr x) (shared decoupled key cache) */
    double *y;        /* [T*D] pre-W_o attention output */
    double *p;        /* [T*H*T] attention probabilities */
    float  *raw_x;    /* [T*D] pre-RMSNorm input (for rmsnorm_bwd) */
    float  *rrms;     /* [T] RMSNorm statistics */
    size_t  kv_elems; /* logical KV cache elements T*(R+r) */
};

static void wubu_mla_internal_cache_free(WuBuMlaAttnCache *c)
{
    if (!c) return;
    free(c->beta);
    free(c->x);
    free(c->q);
    free(c->latent);
    free(c->krope);
    free(c->y);
    free(c->p);
    free(c->raw_x);
    free(c->rrms);
    free(c);
}

size_t wubu_mla_attn_kv_cache_elems(const WuBuMlaAttnCfg *cfg)
{
    if (!cfg || cfg->mla_rank == 0u) return 0u;
    size_t rope = (size_t)cfg->rope_dim;
    if (rope > (size_t)cfg->d_head) rope = (size_t)cfg->d_head;
    return (size_t)cfg->mla_rank + rope;
}

double wubu_mla_attn_kv_compression_ratio(const WuBuMlaAttnCfg *cfg)
{
    if (!cfg || cfg->mla_rank == 0u) return 1.0;
    size_t full = 2u * (size_t)cfg->d_model;
    size_t comp = wubu_mla_attn_kv_cache_elems(cfg);
    return (comp > 0u) ? (double)full / (double)comp : 1.0;
}

size_t wubu_mla_attn_cache_kv_elems(const WuBuBallAttnCache *cache)
{
    if (!cache || !cache->mla) return 0u;
    return cache->mla->kv_elems;
}

void wubu_mla_attn_cache_set_norm(WuBuBallAttnCache *cache, const float *raw_x,
                                  const float *xn, const float *rrms,
                                  size_t T, size_t D)
{
    (void)xn; /* normalized copy already lives in cache->mla->x */
    if (!cache || !cache->mla || !raw_x || !rrms) return;
    WuBuMlaAttnCache *c = cache->mla;
    free(c->raw_x);
    free(c->rrms);
    c->raw_x = (float *)malloc(T * D * sizeof(float));
    c->rrms  = (float *)malloc(T * sizeof(float));
    if (c->raw_x) memcpy(c->raw_x, raw_x, T * D * sizeof(float));
    if (c->rrms)  memcpy(c->rrms, rrms, T * sizeof(float));
}

const float *wubu_mla_attn_cache_raw_x(const WuBuBallAttnCache *cache)
{
    return (cache && cache->mla) ? cache->mla->raw_x : NULL;
}

const float *wubu_mla_attn_cache_rrms(const WuBuBallAttnCache *cache)
{
    return (cache && cache->mla) ? cache->mla->rrms : NULL;
}

static double mla_sincos_angle(double base, size_t pair, size_t pairs, size_t pos)
{
    if (pairs == 0u) return 0.0;
    double freq = pow(base > 1.0 ? base : 2.0, -(2.0 * (double)pair) / (double)pairs);
    return (double)pos * freq;
}

static void mla_apply_rope_vec(double *v, size_t r, size_t pos, double base, int inverse)
{
    size_t pairs = r / 2u;
    for (size_t pr = 0; pr < pairs; pr++) {
        double ang = mla_sincos_angle(base, pr, pairs, pos);
        double cs = cos(ang), sn = sin(ang);
        if (inverse) sn = -sn;
        double a = v[2u * pr];
        double b = v[2u * pr + 1u];
        v[2u * pr]      = a * cs - b * sn;
        v[2u * pr + 1u] = a * sn + b * cs;
    }
}

static int mla_cfg_valid(const WuBuMlaAttnCfg *cfg)
{
    if (!cfg || cfg->n_heads == 0u || cfg->d_head == 0u || cfg->d_model == 0u) return 0;
    if ((size_t)cfg->n_heads * (size_t)cfg->d_head != (size_t)cfg->d_model) return 0;
    if (cfg->mla_rank == 0u) return 0;
    if ((cfg->rope_dim & 1u) != 0u) return 0;
    if (cfg->rope_dim > cfg->d_head) return 0;
    return 1;
}

/* Project h -> latent (with smooth Poincare ball closure) and expand to K, V. */
static void mla_expand_token(const WuBuMlaAttnCfg *cfg, const double *x,
                             const double *w_dkv, const double *w_uk,
                             const double *w_uv, double *latent,
                             double *k_out, double *v_out, double *u_raw)
{
    const size_t D = cfg->d_model;
    const size_t R = cfg->mla_rank;
    double u2 = 0.0;
    for (size_t r = 0; r < R; r++) {
        double acc = 0.0;
        const double *wr = w_dkv + r * D;
        for (size_t j = 0; j < D; j++) acc += wr[j] * x[j];
        u_raw[r] = acc;
        u2 += acc * acc;
    }
    double g = 1.0 / sqrt(1.0 + cfg->tangent_beta * u2);
    for (size_t r = 0; r < R; r++) latent[r] = u_raw[r] * g;
    for (size_t i = 0; i < D; i++) {
        double ak = 0.0, av = 0.0;
        const double *ruk = w_uk + i * R;
        const double *ruv = w_uv + i * R;
        for (size_t r = 0; r < R; r++) {
            ak += ruk[r] * latent[r];
            av += ruv[r] * latent[r];
        }
        k_out[i] = ak;
        v_out[i] = av;
    }
}

static void mla_rope_key_token(const WuBuMlaAttnCfg *cfg, const double *x,
                               const double *w_kr, size_t pos, double *krope_out)
{
    const size_t D = cfg->d_model;
    const size_t r = cfg->rope_dim;
    for (size_t j = 0; j < r; j++) {
        double acc = 0.0;
        const double *wr = w_kr + j * D;
        for (size_t d = 0; d < D; d++) acc += wr[d] * x[d];
        krope_out[j] = acc;
    }
    mla_apply_rope_vec(krope_out, r, pos, cfg->rope_base, 0);
}

static void mla_softmax(double *v, size_t n, double *mx_out)
{
    double mx = -1e300;
    for (size_t i = 0; i < n; i++) if (v[i] > mx) mx = v[i];
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) { v[i] = exp(v[i] - mx); sum += v[i]; }
    if (sum < 1e-300) sum = 1e-300;
    for (size_t i = 0; i < n; i++) v[i] /= sum;
    if (mx_out) *mx_out = mx;
}

int wubu_mla_attn_forward(const WuBuMlaAttnCfg *cfg,
                          const double *x,
                          const double *w_dkv, const double *w_uk,
                          const double *w_uv, const double *w_kr,
                          const double *w_q, const double *w_o,
                          const double *log_beta,
                          size_t T, double *out,
                          WuBuBallAttnCache **out_cache)
{
    if (!mla_cfg_valid(cfg) || !x || !w_dkv || !w_uk || !w_uv || !w_kr ||
        !w_q || !w_o || !out || T == 0u) return -1;
    const size_t D = cfg->d_model, H = cfg->n_heads, DH = cfg->d_head;
    const size_t R = cfg->mla_rank, r = cfg->rope_dim;
    size_t W = cfg->window;
    if (cfg->causal && (W == 0u || W > T)) W = T;

    WuBuMlaAttnCache *c = (WuBuMlaAttnCache *)calloc(1u, sizeof(*c));
    if (!c) return -1;
    c->T = T; c->D = D; c->H = H; c->DH = DH; c->R = R; c->r = r; c->W = W;
    c->tau = cfg->tangent_beta;
    c->beta = (double *)calloc(H, sizeof(double));
    c->x = (double *)malloc(T * D * sizeof(double));
    c->q = (double *)malloc(T * D * sizeof(double));
    c->latent = (double *)malloc(T * R * sizeof(double));
    c->krope = (double *)malloc(T * r * sizeof(double));
    c->y = (double *)malloc(T * D * sizeof(double));
    c->p = (double *)calloc(T * H * T, sizeof(double));
    double *kall = (double *)malloc(T * D * sizeof(double));
    double *vall = (double *)malloc(T * D * sizeof(double));
    double *uraw = (double *)malloc(R * sizeof(double));
    double *scores = (double *)malloc(T * sizeof(double));
    double *qrot = (double *)malloc(r * sizeof(double));
    if (!c->beta || !c->x || !c->q || !c->latent || !c->krope || !c->y || !c->p ||
        !kall || !vall || !uraw || !scores || !qrot) {
        wubu_mla_internal_cache_free(c);
        free(kall); free(vall); free(uraw); free(scores); free(qrot);
        return -1;
    }
    for (size_t h = 0; h < H; h++) c->beta[h] = log_beta ? exp(log_beta[h]) : 1.0;
    memcpy(c->x, x, T * D * sizeof(double));
    c->kv_elems = T * (R + r);

    for (size_t t = 0; t < T; t++) {
        const double *xt = x + t * D;
        mla_expand_token(cfg, xt, w_dkv, w_uk, w_uv,
                         c->latent + t * R, kall + t * D, vall + t * D, uraw);
        mla_rope_key_token(cfg, xt, w_kr, t, c->krope + t * r);
        double *qt = c->q + t * D;
        for (size_t i = 0; i < D; i++) {
            double acc = 0.0;
            const double *wq = w_q + i * D;
            for (size_t j = 0; j < D; j++) acc += wq[j] * xt[j];
            qt[i] = acc;
        }
    }

    const double inv_sq = 1.0 / sqrt((double)(DH + r));
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            const double *qh = c->q + t * D + h * DH;
            for (size_t j = 0; j < r; j++) qrot[j] = qh[j];
            mla_apply_rope_vec(qrot, r, t, cfg->rope_base, 0);
            size_t s0 = 0u, s1 = T - 1u;
            if (cfg->causal) {
                s1 = t;
                if (W > 0u && t + 1u > W) s0 = t + 1u - W;
            }
            size_t ns = 0u;
            for (size_t s = s0; s <= s1; s++) {
                const double *kh = kall + s * D + h * DH;
                double dot = 0.0;
                for (size_t j = 0; j < DH; j++) dot += qh[j] * kh[j];
                for (size_t j = 0; j < r; j++) dot += qrot[j] * c->krope[s * r + j];
                scores[ns++] = c->beta[h] * dot * inv_sq;
            }
            mla_softmax(scores, ns, NULL);
            double *prow = c->p + (t * H + h) * T;
            for (size_t i = 0; i < ns; i++) prow[s0 + i] = scores[i];
            double *yt = c->y + t * D + h * DH;
            for (size_t j = 0; j < DH; j++) yt[j] = 0.0;
            for (size_t i = 0; i < ns; i++) {
                size_t s = s0 + i;
                const double *vh = vall + s * D + h * DH;
                for (size_t j = 0; j < DH; j++) yt[j] += scores[i] * vh[j];
            }
        }
    }

    for (size_t t = 0; t < T; t++) {
        const double *yt = c->y + t * D;
        double *ot = out + t * D;
        for (size_t i = 0; i < D; i++) {
            double acc = 0.0;
            const double *wo = w_o + i * D;
            for (size_t j = 0; j < D; j++) acc += wo[j] * yt[j];
            ot[i] = acc;
        }
    }

    free(kall); free(vall); free(uraw); free(scores); free(qrot);

    if (out_cache) {
        WuBuBallAttnCache *shell = (WuBuBallAttnCache *)calloc(1u, sizeof(*shell));
        if (!shell) {
            wubu_mla_internal_cache_free(c);
            return -1;
        }
        shell->mla = c;
        shell->T = T; shell->D = D; shell->H = H; shell->DH = DH; shell->W = W;
        *out_cache = shell;
    } else {
        wubu_mla_internal_cache_free(c);
    }
    return 0;
}

void wubu_mla_attn_backward(const WuBuMlaAttnCfg *cfg,
                            const WuBuBallAttnCache *cache,
                            const double *w_dkv, const double *w_uk,
                            const double *w_uv, const double *w_kr,
                            const double *w_q, const double *w_o,
                            const double *d_out, size_t T,
                            double *dx_acc,
                            double *d_w_dkv, double *d_w_uk,
                            double *d_w_uv, double *d_w_kr,
                            double *d_w_q, double *d_w_o,
                            double *d_log_beta)
{
    if (!cfg || !cache || !cache->mla || !d_out || !dx_acc ||
        !w_dkv || !w_uk || !w_uv || !w_kr || !w_q || !w_o || T == 0u) return;
    WuBuMlaAttnCache *c = cache->mla;
    const size_t D = c->D, H = c->H, DH = c->DH, R = c->R, r = c->r;
    const size_t W = c->W;
    const double tau = c->tau;
    const double inv_sq = 1.0 / sqrt((double)(DH + r));

    double *dy = (double *)calloc(T * D, sizeof(double));
    double *kall = (double *)malloc(T * D * sizeof(double));
    double *vall = (double *)malloc(T * D * sizeof(double));
    double *dq = (double *)calloc(T * D, sizeof(double));
    double *dk = (double *)calloc(T * D, sizeof(double));
    double *dv = (double *)calloc(T * D, sizeof(double));
    double *dkrope = (double *)calloc(T * r, sizeof(double));
    double *dbeta = (double *)calloc(H, sizeof(double));
    double *uraw = (double *)malloc(R * sizeof(double));
    double *dc = (double *)malloc(R * sizeof(double));
    double *du = (double *)malloc(R * sizeof(double));
    double *scores = (double *)malloc(T * sizeof(double));
    double *dp = (double *)malloc(T * sizeof(double));
    double *qrot = (double *)malloc(r * sizeof(double));
    double *dqrope = (double *)malloc(r * sizeof(double));
    if (!dy || !kall || !vall || !dq || !dk || !dv || !dkrope || !dbeta || !uraw ||
        !dc || !du || !scores || !dp || !qrot || !dqrope) {
        free(dy); free(kall); free(vall); free(dq); free(dk); free(dv);
        free(dkrope); free(dbeta); free(uraw); free(dc); free(du);
        free(scores); free(dp); free(qrot); free(dqrope);
        return;
    }

    /* Recompute expanded K/V from the compressed latent cache. */
    for (size_t t = 0; t < T; t++) {
        const double *lat = c->latent + t * R;
        for (size_t i = 0; i < D; i++) {
            double ak = 0.0, av = 0.0;
            const double *ruk = w_uk + i * R;
            const double *ruv = w_uv + i * R;
            for (size_t q = 0; q < R; q++) { ak += ruk[q] * lat[q]; av += ruv[q] * lat[q]; }
            kall[t * D + i] = ak;
            vall[t * D + i] = av;
        }
    }

    /* out = W_o y: dW_o and dy. */
    for (size_t t = 0; t < T; t++) {
        const double *dot = d_out + t * D;
        const double *yt = c->y + t * D;
        for (size_t i = 0; i < D; i++) {
            double *dwo = d_w_o + i * D;
            for (size_t j = 0; j < D; j++) dwo[j] += dot[i] * yt[j];
        }
        double *dyt = dy + t * D;
        for (size_t j = 0; j < D; j++) {
            double acc = 0.0;
            for (size_t i = 0; i < D; i++) acc += w_o[i * D + j] * dot[i];
            dyt[j] = acc;
        }
    }

    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            const double *dyt = dy + t * D + h * DH;
            const double *qh = c->q + t * D + h * DH;
            const double *prow = c->p + (t * H + h) * T;
            size_t s0 = 0u, s1 = T - 1u;
            if (cfg->causal) {
                s1 = t;
                if (W > 0u && t + 1u > W) s0 = t + 1u - W;
            }
            size_t ns = s1 - s0 + 1u;
            for (size_t i = 0; i < ns; i++) {
                size_t s = s0 + i;
                const double *vh = vall + s * D + h * DH;
                double d = 0.0;
                for (size_t j = 0; j < DH; j++) d += dyt[j] * vh[j];
                dp[i] = d;
            }
            double sum_pdp = 0.0;
            for (size_t i = 0; i < ns; i++) sum_pdp += prow[s0 + i] * dp[i];

            for (size_t j = 0; j < r; j++) qrot[j] = qh[j];
            mla_apply_rope_vec(qrot, r, t, cfg->rope_base, 0);
            for (size_t j = 0; j < r; j++) dqrope[j] = 0.0;

            double *dqh = dq + t * D + h * DH;
            for (size_t i = 0; i < ns; i++) {
                size_t s = s0 + i;
                double ps = prow[s];
                double ds = ps * (dp[i] - sum_pdp);
                const double *kh = kall + s * D + h * DH;
                double raw = 0.0;
                for (size_t j = 0; j < DH; j++) raw += qh[j] * kh[j];
                for (size_t j = 0; j < r; j++) raw += qrot[j] * c->krope[s * r + j];
                dbeta[h] += ds * c->beta[h] * raw * inv_sq;
                double coef = ds * c->beta[h] * inv_sq;
                double *dkh = dk + s * D + h * DH;
                double *dvh = dv + s * D + h * DH;
                for (size_t j = 0; j < DH; j++) {
                    dqh[j] += coef * kh[j];
                    dkh[j] += coef * qh[j];
                    dvh[j] += ps * dyt[j];
                }
                for (size_t j = 0; j < r; j++) {
                    dqrope[j] += coef * c->krope[s * r + j];
                    dkrope[s * r + j] += coef * qrot[j];
                }
            }
            mla_apply_rope_vec(dqrope, r, t, cfg->rope_base, 1);
            for (size_t j = 0; j < r; j++) dqh[j] += dqrope[j];
        }
    }

    /* RoPE inverse on decoupled key gradients -> gradient of pre-rotation key. */
    for (size_t t = 0; t < T; t++) mla_apply_rope_vec(dkrope + t * r, r, t, cfg->rope_base, 1);

    double g = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double *xt = c->x + t * D;
        const double *lat = c->latent + t * R;
        const double *dk_t = dk + t * D;
        const double *dv_t = dv + t * D;
        for (size_t q = 0; q < R; q++) dc[q] = 0.0;

        for (size_t i = 0; i < D; i++) {
            double *duk = d_w_uk + i * R;
            double *duv = d_w_uv + i * R;
            double kvi = dk_t[i], vvi = dv_t[i];
            for (size_t q = 0; q < R; q++) {
                duk[q] += kvi * lat[q];
                duv[q] += vvi * lat[q];
            }
        }
        for (size_t q = 0; q < R; q++) {
            double s = 0.0;
            for (size_t i = 0; i < D; i++)
                s += w_uk[i * R + q] * dk_t[i] + w_uv[i * R + q] * dv_t[i];
            dc[q] = s;
        }
        double u2 = 0.0, udc = 0.0;
        for (size_t q = 0; q < R; q++) {
            double acc = 0.0;
            const double *wd = w_dkv + q * D;
            for (size_t j = 0; j < D; j++) acc += wd[j] * xt[j];
            uraw[q] = acc;
            u2 += acc * acc;
            udc += acc * dc[q];
        }
        g = 1.0 / sqrt(1.0 + tau * u2);
        double g3 = g * g * g;
        for (size_t q = 0; q < R; q++) du[q] = g * dc[q] - tau * g3 * udc * uraw[q];

        for (size_t q = 0; q < R; q++) {
            double *dwd = d_w_dkv + q * D;
            double *dx_t = dx_acc + t * D;
            for (size_t j = 0; j < D; j++) {
                dwd[j] += du[q] * xt[j];
                dx_t[j] += w_dkv[q * D + j] * du[q];
            }
        }
        const double *dkr = dkrope + t * r;
        for (size_t j = 0; j < r; j++) {
            double *dwkr = d_w_kr + j * D;
            double dkj = dkr[j];
            for (size_t d = 0; d < D; d++) {
                dwkr[d] += dkj * xt[d];
                dx_acc[t * D + d] += w_kr[j * D + d] * dkj;
            }
        }
        const double *dq_t = dq + t * D;
        for (size_t i = 0; i < D; i++) {
            double *dwq = d_w_q + i * D;
            double dqi = dq_t[i];
            for (size_t j = 0; j < D; j++) {
                dwq[j] += dqi * xt[j];
                dx_acc[t * D + j] += w_q[i * D + j] * dqi;
            }
        }
    }
    if (d_log_beta) {
        for (size_t h = 0; h < H; h++) d_log_beta[h] += dbeta[h];
    }

    free(dy); free(kall); free(vall); free(dq); free(dk); free(dv);
    free(dkrope); free(dbeta); free(uraw); free(dc); free(du);
    free(scores); free(dp); free(qrot); free(dqrope);
}

int wubu_mla_attn_slot_init(WuBuMlaSlotState *st, const WuBuMlaAttnCfg *cfg)
{
    if (!st || !cfg || cfg->mla_rank == 0u) return -1;
    memset(st, 0, sizeof(*st));
    size_t W = (cfg->window > 0u) ? (size_t)cfg->window : 1u;
    st->latent_ring = (double *)calloc(W * cfg->mla_rank, sizeof(double));
    st->krope_ring = (double *)calloc(W * (size_t)cfg->rope_dim, sizeof(double));
    if (!st->latent_ring || !st->krope_ring) {
        wubu_mla_attn_slot_free(st);
        return -1;
    }
    return 0;
}

void wubu_mla_attn_slot_reset(WuBuMlaSlotState *st)
{
    if (!st) return;
    st->count = 0u;
}

void wubu_mla_attn_slot_free(WuBuMlaSlotState *st)
{
    if (!st) return;
    free(st->latent_ring);
    free(st->krope_ring);
    memset(st, 0, sizeof(*st));
}

int wubu_mla_attn_step(const WuBuMlaAttnCfg *cfg, WuBuMlaSlotState *st,
                       const double *x,
                       const double *w_dkv, const double *w_uk,
                       const double *w_uv, const double *w_kr,
                       const double *w_q, const double *w_o,
                       const double *log_beta, uint32_t pos,
                       double *out)
{
    if (!mla_cfg_valid(cfg) || !st || !st->latent_ring || !x || !out) return -1;
    const size_t D = cfg->d_model, H = cfg->n_heads, DH = cfg->d_head;
    const size_t R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t W = (cfg->window > 0u) ? (size_t)cfg->window : 1u;

    double *q = (double *)malloc(D * sizeof(double));
    double *k = (double *)malloc(D * sizeof(double));
    double *v = (double *)malloc(D * sizeof(double));
    double *lat = (double *)malloc(R * sizeof(double));
    double *uraw = (double *)malloc(R * sizeof(double));
    double *krope = (double *)malloc(r * sizeof(double));
    double *qrot = (double *)malloc(r * sizeof(double));
    double *scores = (double *)malloc(W * sizeof(double));
    double *y = (double *)calloc(D, sizeof(double));
    double *kold = (double *)malloc(D * sizeof(double));
    double *vold = (double *)malloc(D * sizeof(double));
    if (!q || !k || !v || !lat || !uraw || !krope || !qrot || !scores || !y ||
        !kold || !vold) {
        free(q); free(k); free(v); free(lat); free(uraw); free(krope);
        free(qrot); free(scores); free(y); free(kold); free(vold);
        return -1;
    }

    mla_expand_token(cfg, x, w_dkv, w_uk, w_uv, lat, k, v, uraw);
    mla_rope_key_token(cfg, x, w_kr, (size_t)pos, krope);
    for (size_t i = 0; i < D; i++) {
        double acc = 0.0;
        const double *wq = w_q + i * D;
        for (size_t j = 0; j < D; j++) acc += wq[j] * x[j];
        q[i] = acc;
    }

    size_t slot = (size_t)pos % W;
    memcpy(st->latent_ring + slot * R, lat, R * sizeof(double));
    memcpy(st->krope_ring + slot * r, krope, r * sizeof(double));
    st->count = (st->count < W) ? (st->count + 1u) : W;

    double inv_sq = 1.0 / sqrt((double)(DH + r));
    for (size_t h = 0; h < H; h++) {
        const double *qh = q + h * DH;
        double beta = log_beta ? exp(log_beta[h]) : 1.0;
        for (size_t j = 0; j < r; j++) qrot[j] = qh[j];
        mla_apply_rope_vec(qrot, r, (size_t)pos, cfg->rope_base, 0);
        size_t ns = st->count;
        for (size_t back = 0; back < ns; back++) {
            size_t s = (size_t)pos - back;
            size_t sslot = s % W;
            const double *ls = st->latent_ring + sslot * R;
            for (size_t i = 0; i < D; i++) {
                double ak = 0.0;
                const double *ruk = w_uk + i * R;
                for (size_t qq = 0; qq < R; qq++) ak += ruk[qq] * ls[qq];
                kold[i] = ak;
            }
            const double *kh = kold + h * DH;
            double dot = 0.0;
            for (size_t j = 0; j < DH; j++) dot += qh[j] * kh[j];
            for (size_t j = 0; j < r; j++) dot += qrot[j] * st->krope_ring[sslot * r + j];
            scores[back] = beta * dot * inv_sq;
        }
        mla_softmax(scores, ns, NULL);
        for (size_t i = 0; i < DH; i++) y[h * DH + i] = 0.0;
        for (size_t back = 0; back < ns; back++) {
            size_t s = (size_t)pos - back;
            size_t sslot = s % W;
            const double *ls = st->latent_ring + sslot * R;
            for (size_t i = 0; i < D; i++) {
                double av = 0.0;
                const double *ruv = w_uv + i * R;
                for (size_t qq = 0; qq < R; qq++) av += ruv[qq] * ls[qq];
                vold[i] = av;
            }
            const double *vh = vold + h * DH;
            for (size_t i = 0; i < DH; i++) y[h * DH + i] += scores[back] * vh[i];
        }
    }
    for (size_t i = 0; i < D; i++) {
        double acc = 0.0;
        const double *wo = w_o + i * D;
        for (size_t j = 0; j < D; j++) acc += wo[j] * y[j];
        out[i] = acc;
    }
    free(q); free(k); free(v); free(lat); free(uraw); free(krope);
    free(qrot); free(scores); free(y); free(kold); free(vold);
    return 0;
}

/* =====================================================================
 * Deterministic in-file self-test + reference oracles.
 *
 * Exposed as wubu_ball_attn_self_test() (returns 0 on 100% pass). Covers
 * empty/singleton/unaligned/non-multiple-width/capacity-limit boundaries,
 * finite/norm guards at extreme curvature+scale, brute-force/FD reference
 * oracles over multiple seeds, per-head curvature schedules, KV compaction,
 * SIMD-vs-scalar parity and a 1,000-case deterministic fuzz corpus.
 * ===================================================================== */

int wubu_ball_attn_forward_heads(const WuBuBallAttnCfg *cfg,
                                 const float *alpha_c_heads,
                                 const float *x, const float *ln_w,
                                 const float *w_q, const float *w_k,
                                 const float *w_v, const float *w_o,
                                 const float *log_beta,
                                 size_t T, float *out, double *out_max_bn2,
                                 WuBuBallAttnCache **out_cache)
{
    if (!cfg || !alpha_c_heads) return WBA_ERR_INVALID;
    size_t H = cfg->n_heads;
    if (H == 0u || H > WUBU_BALL_ATTN_MAX_HEADS) return WBA_ERR_INVALID;
    double ah[WUBU_BALL_ATTN_MAX_HEADS];
    for (size_t h = 0; h < H; h++) {
        if (!isfinite((double)alpha_c_heads[h])) return WBA_ERR_NONFINITE;
        ah[h] = (double)alpha_c_heads[h];
    }
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, NULL, ah, H, &ct);
    if (rc != WBA_OK) return rc;
    return wba_forward_core(cfg, &ct, x, ln_w, w_q, w_k, w_v, w_o,
                            log_beta, 0.0, T, out, out_max_bn2, out_cache);
}

typedef struct { uint64_t s; } WbaRng;

static uint64_t wba_rng_next(WbaRng *r)
{
    r->s = r->s * 6364136223846793005ULL + 1442695040888963407ULL;
    return r->s;
}

static double wba_rng_sym(WbaRng *r)
{
    return (double)((wba_rng_next(r) >> 11) & 0x1fffffULL) / 2097152.0 - 0.5;
}

static WuBuBallAttnCfg wba_test_cfg(size_t D, size_t H, size_t DH, size_t W, int euc)
{
    WuBuBallAttnCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.attn_window = (uint32_t)W;
    cfg.n_heads = (uint32_t)H;
    cfg.d_head = (uint32_t)DH;
    cfg.d_model = (uint32_t)D;
    cfg.c_min = 0.05;
    cfg.c_max = 4.0;
    cfg.tangent_beta = 0.1;
    cfg.nest_decay = 0.5;
    cfg.euclidean_mode = euc;
    return cfg;
}

#define WBA_ST_CHECK(cond) do { if (!(cond)) fails++; } while (0)

/* ---------------- Boundary / capacity coverage ---------------- */
static int wba_st_boundaries(void)
{
    int fails = 0;
    WbaRng rng = { 0x9e3779b97f4a7c15ULL };
    const size_t Hs[] = { 1u, 2u, 3u, 8u };
    for (size_t li = 0; li < 40u; li++) {
        size_t DH = 1u + (li % 4u);
        size_t H = Hs[li % (sizeof(Hs) / sizeof(Hs[0]))];
        size_t D = DH * H;
        size_t W = 1u + (li % 7u);
        size_t T = li;
        WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, (int)(li % 5u == 0u));
        float *x = (float *)malloc((T ? T : 1u) * D * sizeof(float));
        float *ln = (float *)malloc(D * sizeof(float));
        float *wq = (float *)malloc(D * D * sizeof(float));
        float *wk = (float *)malloc(D * D * sizeof(float));
        float *wv = (float *)malloc(D * D * sizeof(float));
        float *wo = (float *)malloc(D * D * sizeof(float));
        float *lb = (float *)malloc(H * sizeof(float));
        float *out = (float *)malloc((T ? T : 1u) * D * sizeof(float));
        float alpha = 0.0f;
        if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !out) {
            free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
            free(lb); free(out);
            fails++;
            continue;
        }
        for (size_t i = 0; i < T * D; i++) x[i] = (float)wba_rng_sym(&rng);
        for (size_t i = 0; i < D; i++) ln[i] = 1.0f + 0.1f * (float)wba_rng_sym(&rng);
        for (size_t i = 0; i < D * D; i++) {
            wq[i] = 0.2f * (float)wba_rng_sym(&rng);
            wk[i] = 0.2f * (float)wba_rng_sym(&rng);
            wv[i] = 0.2f * (float)wba_rng_sym(&rng);
            wo[i] = 0.2f * (float)wba_rng_sym(&rng);
        }
        for (size_t h = 0; h < H; h++) lb[h] = 0.1f * (float)wba_rng_sym(&rng);

        WuBuBallAttnCache *cache = NULL;
        double bn2 = 0.0;
        int rc = wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha,
                                        lb, T, out, &bn2, &cache);
        if (T == 0u) {
            WBA_ST_CHECK(rc != 0);
        } else {
            WBA_ST_CHECK(rc == 0);
            if (rc == 0) {
                WBA_ST_CHECK(bn2 <= 0.999);
                WBA_ST_CHECK(wba_finite_f32(out, T * D));
                float *dout = (float *)malloc(T * D * sizeof(float));
                float *dx = (float *)calloc(T * D, sizeof(float));
                double *dln = (double *)calloc(D, sizeof(double));
                double *dwq = (double *)calloc(D * D, sizeof(double));
                double *dwk = (double *)calloc(D * D, sizeof(double));
                double *dwv = (double *)calloc(D * D, sizeof(double));
                double *dwo = (double *)calloc(D * D, sizeof(double));
                double *dlb = (double *)calloc(H, sizeof(double));
                double da = 0.0;
                if (dout && dx && dln && dwq && dwk && dwv && dwo && dlb) {
                    for (size_t i = 0; i < T * D; i++) dout[i] = (float)wba_rng_sym(&rng);
                    wubu_ball_attn_backward(&cfg, cache, dout, T, dx, wq, wk, wv, wo,
                                            dln, dwq, dwk, dwv, dwo, &da, dlb);
                    WBA_ST_CHECK(wba_finite_f32(dx, T * D));
                } else {
                    fails++;
                }
                free(dout); free(dx); free(dln); free(dwq); free(dwk);
                free(dwv); free(dwo); free(dlb);
            }
        }
        wubu_ball_attn_cache_free(cache);

        if (T > 0u) {
            float mout[8 * 64];
            double mbn2 = 0.0;
            uint8_t mask[64];
            size_t TT = T < 8u ? T : 8u;
            for (size_t i = 0; i < TT * TT; i++) mask[i] = (uint8_t)((i % 3u) != 0u);
            int mrc = wubu_ball_attn_forward_masked(&cfg, x, ln, wq, wk, wv, wo,
                                                    &alpha, lb, mask, TT, mout, &mbn2);
            WBA_ST_CHECK(mrc == 0);
            if (mrc == 0) {
                WBA_ST_CHECK(mbn2 <= 0.999);
                WBA_ST_CHECK(wba_finite_f32(mout, TT * D));
            }
        }
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(out);
    }

    /* Capacity-limit checks. */
    {
        WuBuBallAttnCfg cfg = wba_test_cfg(8u, 2u, 4u, 4u, 0);
        WuBuBallAttnSlotState st;
        WBA_ST_CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0);
        if (st.k_ring) {
            st.count = UINT32_MAX;
            float xv[8] = {0}, ln[8], wq[64] = {0}, out[8], lb[2] = {0};
            for (int i = 0; i < 8; i++) ln[i] = 1.0f;
            float alpha = 0.0f;
            int rc = wubu_ball_attn_step(&cfg, &st, xv, ln, wq, wq, wq, wq,
                                         &alpha, lb, out, NULL);
            WBA_ST_CHECK(rc == WBA_ERR_CAPACITY);
            wubu_ball_attn_slot_free(&st);
        }
        WuBuBallAttnCfg bad = wba_test_cfg(8u, 2u, 4u, 0u, 0);
        WuBuBallAttnSlotState st2;
        WBA_ST_CHECK(wubu_ball_attn_slot_init(&st2, &bad) != 0);
    }
    return fails;
}

/* ---------------- Incremental cache boundary / lifecycle coverage ---------- */
static int wba_st_step_lifecycle(void)
{
    int fails = 0;
    WbaRng rng = { 0x0c0ffee123456789ULL };
    const size_t DHs[] = { 1u, 2u, 3u, 5u, 7u };
    const size_t Hs[]  = { 1u, 2u, 3u, 8u };
    for (size_t li = 0; li < 60u; li++) {
        size_t DH = DHs[li % 5u];
        size_t H  = Hs[(li / 5u) % 4u];
        size_t D  = DH * H;
        size_t W  = 1u + ((li * 3u) % 9u);
        size_t T  = li % 7u;
        WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, (int)(li % 4u == 0u));
        WuBuBallAttnSlotState st;
        memset(&st, 0, sizeof(st));
        if (wubu_ball_attn_slot_init(&st, &cfg) != 0) { fails++; continue; }
        float *x = (float *)malloc((T ? T : 1u) * D * sizeof(float));
        float *ln = (float *)malloc(D * sizeof(float));
        float *wq = (float *)malloc(D * D * sizeof(float));
        float *wk = (float *)malloc(D * D * sizeof(float));
        float *wv = (float *)malloc(D * D * sizeof(float));
        float *wo = (float *)malloc(D * D * sizeof(float));
        float *lb = (float *)malloc(H * sizeof(float));
        float *out = (float *)malloc(D * sizeof(float));
        float alpha = 0.0f;
        if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !out) {
            free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
            free(lb); free(out);
            wubu_ball_attn_slot_free(&st);
            fails++;
            continue;
        }
        for (size_t i = 0; i < T * D; i++) x[i] = 0.4f * (float)wba_rng_sym(&rng);
        for (size_t i = 0; i < D; i++) ln[i] = 1.0f;
        for (size_t i = 0; i < D * D; i++) {
            wq[i] = 0.12f * (float)wba_rng_sym(&rng);
            wk[i] = 0.12f * (float)wba_rng_sym(&rng);
            wv[i] = 0.12f * (float)wba_rng_sym(&rng);
            wo[i] = 0.12f * (float)wba_rng_sym(&rng);
        }
        for (size_t h = 0; h < H; h++) lb[h] = 0.0f;
        for (size_t t = 0; t < T; t++) {
            double bn2 = 0.0;
            int rc = wubu_ball_attn_step(&cfg, &st, x + t * D, ln, wq, wk, wv, wo,
                                         &alpha, lb, out, &bn2);
            WBA_ST_CHECK(rc == 0);
            if (rc == 0) {
                WBA_ST_CHECK(wba_finite_f32(out, D));
                WBA_ST_CHECK(isfinite(bn2) && bn2 <= 0.999);
            }
        }
        WBA_ST_CHECK(st.count == (uint32_t)T);
        /* Compaction keeps the live prefix and never reports more than W. */
        int live = wubu_ball_attn_slot_compact(&st, &cfg);
        WBA_ST_CHECK(live >= 0);
        WBA_ST_CHECK((size_t)live == (T < W ? T : W));
        WBA_ST_CHECK((size_t)st.count == (T < W ? T : W));
        /* Explicit reset schedule: period 0 is a no-op; every k*period resets. */
        WBA_ST_CHECK(wubu_ball_attn_slot_reset_schedule(&st, &cfg, 3u, 0u) == 0);
        int did_reset = wubu_ball_attn_slot_reset_schedule(&st, &cfg, 6u, 3u);
        WBA_ST_CHECK(did_reset == 1);
        WBA_ST_CHECK(st.count == 0u && st.nest_count == 0u);
        WBA_ST_CHECK(wubu_ball_attn_slot_reset_schedule(&st, &cfg, 7u, 3u) == 0);
        WBA_ST_CHECK(wubu_ball_attn_slot_reset_schedule(&st, &cfg, 9u, 3u) == 1);
        wubu_ball_attn_slot_free(&st);
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(out);
    }
    /* Deterministic error codes for malformed incremental inputs. */
    {
        WuBuBallAttnCfg cfg = wba_test_cfg(8u, 2u, 4u, 4u, 0);
        WuBuBallAttnSlotState st;
        WBA_ST_CHECK(wubu_ball_attn_slot_init(NULL, &cfg) != 0);
        WBA_ST_CHECK(wubu_ball_attn_slot_init(&st, NULL) != 0);
        WBA_ST_CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0);
        float buf[8] = { 0 }, lb[2] = { 0 }, alpha = 0.0f;
        WBA_ST_CHECK(wubu_ball_attn_step(NULL, &st, buf, buf, buf, buf, buf, buf,
                                         &alpha, lb, buf, NULL) == WBA_ERR_INVALID);
        WBA_ST_CHECK(wubu_ball_attn_step(&cfg, NULL, buf, buf, buf, buf, buf, buf,
                                         &alpha, lb, buf, NULL) == WBA_ERR_INVALID);
        WBA_ST_CHECK(wubu_ball_attn_step(&cfg, &st, NULL, buf, buf, buf, buf, buf,
                                         &alpha, lb, buf, NULL) == WBA_ERR_INVALID);
        WBA_ST_CHECK(wubu_ball_attn_slot_reset_schedule(NULL, &cfg, 0u, 1u) == WBA_ERR_INVALID);
        WBA_ST_CHECK(wubu_ball_attn_slot_compact(NULL, &cfg) == WBA_ERR_INVALID);
        wubu_ball_attn_slot_free(&st);
    }
    return fails;
}

/* ---------------- Extreme curvature / scale finite guards ---------------- */
static int wba_st_guards(void)
{
    int fails = 0;
    WbaRng rng = { 0x123456789abcdefULL };
    const double cmin_arr[] = { 1e-12, 1e-6, 1.0, 1e4 };
    const double cmax_arr[] = { 1e-9, 1e-3, 1e3, 1e9 };
    const float scales[] = { 1e-12f, 1.0f, 1e6f, 1e18f };
    for (size_t i = 0; i < 10000u; i++) {
        size_t DH = 1u + (i % 8u);
        size_t H = 1u + (i % 4u);
        size_t D = DH * H;
        size_t T = 1u + (i % 9u);
        size_t W = 1u + (i % 5u);
        WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, (int)(i % 9u == 0u));
        cfg.c_min = cmin_arr[i % 4u];
        cfg.c_max = cmax_arr[(i / 4u) % 4u];
        if (cfg.c_max < cfg.c_min) { double tmp = cfg.c_max; cfg.c_max = cfg.c_min; cfg.c_min = tmp; }
        cfg.tangent_beta = (i % 3u == 0u) ? 1e6 : 0.1;
        float sc = scales[i % 4u];
        float *x = (float *)malloc(T * D * sizeof(float));
        float *ln = (float *)malloc(D * sizeof(float));
        float *wq = (float *)malloc(D * D * sizeof(float));
        float *wk = (float *)malloc(D * D * sizeof(float));
        float *wv = (float *)malloc(D * D * sizeof(float));
        float *wo = (float *)malloc(D * D * sizeof(float));
        float *lb = (float *)malloc(H * sizeof(float));
        float *out = (float *)malloc(T * D * sizeof(float));
        float alpha = (float)((i % 7u) - 3u) * 3.0f;
        if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !out) {
            free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
            free(lb); free(out); fails++; continue;
        }
        for (size_t j = 0; j < T * D; j++) x[j] = sc * (float)wba_rng_sym(&rng);
        for (size_t j = 0; j < D; j++) ln[j] = 1.0f;
        for (size_t j = 0; j < D * D; j++) {
            wq[j] = sc * 0.01f * (float)wba_rng_sym(&rng);
            wk[j] = sc * 0.01f * (float)wba_rng_sym(&rng);
            wv[j] = sc * 0.01f * (float)wba_rng_sym(&rng);
            wo[j] = sc * 0.01f * (float)wba_rng_sym(&rng);
        }
        for (size_t h = 0; h < H; h++) lb[h] = (float)((i % 5u) - 2u) * 10.0f;
        double bn2 = 0.0;
        WuBuBallAttnCache *cache = NULL;
        int rc = wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha,
                                        lb, T, out, &bn2, &cache);
        WBA_ST_CHECK(rc == 0 || rc == WBA_ERR_NONFINITE || rc == WBA_ERR_INVALID);
        if (rc == 0) {
            WBA_ST_CHECK(wba_finite_f32(out, T * D));
            WBA_ST_CHECK(isfinite(bn2) && bn2 <= 0.999);
        } else {
            WBA_ST_CHECK(wba_finite_f32(out, T * D));
        }
        wubu_ball_attn_cache_free(cache);
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(out);
    }

    /* Non-finite inputs must be rejected with a structured error. */
    {
        WuBuBallAttnCfg cfg = wba_test_cfg(8u, 2u, 4u, 4u, 0);
        float x[32], ln[8], wq[64], out[32], lb[2] = {0};
        float alpha = 0.0f;
        for (int i = 0; i < 32; i++) x[i] = 0.1f;
        for (int i = 0; i < 8; i++) ln[i] = 1.0f;
        for (int i = 0; i < 64; i++) wq[i] = 0.01f;
        x[3] = NAN;
        WBA_ST_CHECK(wubu_ball_attn_forward(&cfg, x, ln, wq, wq, wq, wq, &alpha,
                                            lb, 4u, out, NULL, NULL) == WBA_ERR_NONFINITE);
        x[3] = 0.1f; wq[5] = INFINITY;
        WBA_ST_CHECK(wubu_ball_attn_forward(&cfg, x, ln, wq, wq, wq, wq, &alpha,
                                            lb, 4u, out, NULL, NULL) == WBA_ERR_NONFINITE);
    }
    return fails;
}

/* ---------------- Reference oracles (brute force + finite differences) --- */
static double wba_st_obj(const WuBuBallAttnCfg *cfg, int masked,
                         const float *x, const float *ln,
                         const float *wq, const float *wk,
                         const float *wv, const float *wo,
                         const float *alpha, const float *lb,
                         const uint8_t *mask, size_t T, const float *dout)
{
    size_t D = cfg->d_model;
    float *o = (float *)malloc(T * D * sizeof(float));
    if (!o) return NAN;
    int rc = masked
        ? wubu_ball_attn_forward_masked(cfg, x, ln, wq, wk, wv, wo, alpha, lb,
                                        mask, T, o, NULL)
        : wubu_ball_attn_forward(cfg, x, ln, wq, wk, wv, wo, alpha, lb,
                                 T, o, NULL, NULL);
    if (rc != 0) { free(o); return NAN; }
    double s = 0.0;
    for (size_t i = 0; i < T * D; i++) s += (double)o[i] * (double)dout[i];
    free(o);
    return s;
}

static int wba_st_fd_case(uint64_t seed, int euc, int masked)
{
    int fails = 0;
    WbaRng rng = { seed };
    size_t DH = 4u, H = 2u, D = 8u, T = 6u, W = 4u;
    WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, euc);
    float *x = (float *)malloc(T * D * sizeof(float));
    float *ln = (float *)malloc(D * sizeof(float));
    float *wq = (float *)malloc(D * D * sizeof(float));
    float *wk = (float *)malloc(D * D * sizeof(float));
    float *wv = (float *)malloc(D * D * sizeof(float));
    float *wo = (float *)malloc(D * D * sizeof(float));
    float *lb = (float *)malloc(H * sizeof(float));
    float *dout = (float *)malloc(T * D * sizeof(float));
    float *dx = (float *)calloc(T * D, sizeof(float));
    double *dln = (double *)calloc(D, sizeof(double));
    double *dwq = (double *)calloc(D * D, sizeof(double));
    double *dwk = (double *)calloc(D * D, sizeof(double));
    double *dwv = (double *)calloc(D * D, sizeof(double));
    double *dwo = (double *)calloc(D * D, sizeof(double));
    double *dlb = (double *)calloc(H, sizeof(double));
    double da = 0.0;
    uint8_t mask[36];
    if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !dout || !dx ||
        !dln || !dwq || !dwk || !dwv || !dwo || !dlb) {
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(dout); free(dx); free(dln); free(dwq); free(dwk);
        free(dwv); free(dwo); free(dlb);
        return 1;
    }
    for (size_t i = 0; i < T * D; i++) x[i] = 0.35f * (float)wba_rng_sym(&rng);
    for (size_t i = 0; i < D; i++) ln[i] = 1.0f + 0.1f * (float)wba_rng_sym(&rng);
    for (size_t i = 0; i < D * D; i++) {
        wq[i] = 0.18f * (float)wba_rng_sym(&rng);
        wk[i] = 0.18f * (float)wba_rng_sym(&rng);
        wv[i] = 0.18f * (float)wba_rng_sym(&rng);
        wo[i] = 0.18f * (float)wba_rng_sym(&rng);
    }
    for (size_t h = 0; h < H; h++) lb[h] = 0.2f * (float)wba_rng_sym(&rng);
    for (size_t i = 0; i < T * D; i++) dout[i] = 0.2f * (float)wba_rng_sym(&rng);
    for (size_t t = 0; t < T; t++)
        for (size_t s = 0; s < T; s++)
            mask[t * T + s] = (uint8_t)(s <= t || ((t == 4u) && (s == 5u)));
    float alpha = 0.25f;

    WuBuBallAttnCache *cache = NULL;
    int rc;
    if (masked) {
        rc = wubu_ball_attn_forward_masked_cached(&cfg, x, ln, wq, wk, wv, wo,
                                                  &alpha, lb, mask, T, dx, NULL,
                                                  &cache);
    } else {
        rc = wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha, lb,
                                    T, dx, NULL, &cache);
    }
    if (rc != 0 || !cache) {
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(dout); free(dx); free(dln); free(dwq); free(dwk);
        free(dwv); free(dwo); free(dlb);
        return 1;
    }
    /* Use dx as the forward output buffer; reuse a zeroed accumulator. */
    float *dx_acc = (float *)calloc(T * D, sizeof(float));
    if (!dx_acc) {
        wubu_ball_attn_cache_free(cache);
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(dout); free(dx); free(dln); free(dwq); free(dwk);
        free(dwv); free(dwo); free(dlb);
        return 1;
    }
    if (masked) {
        wubu_ball_attn_backward_masked(&cfg, cache, mask, dout, T, dx_acc,
                                       wq, wk, wv, wo, dln, dwq, dwk, dwv,
                                       dwo, &da, dlb);
    } else {
        wubu_ball_attn_backward(&cfg, cache, dout, T, dx_acc,
                                wq, wk, wv, wo, dln, dwq, dwk, dwv, dwo,
                                &da, dlb);
    }
    wubu_ball_attn_cache_free(cache);

    double eps = 1e-3;
    double max_abs_err = 0.0, max_grad = 0.0;
    /* x gradient */
    for (size_t i = 0; i < T * D; i++) {
        float orig = x[i];
        x[i] = orig + (float)eps;
        double fp = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        x[i] = orig - (float)eps;
        double fm = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        x[i] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - (double)dx_acc[i]);
        if (err > max_abs_err) max_abs_err = err;
        if (fabs(fd) > max_grad) max_grad = fabs(fd);
    }
    /* w_o gradient (sample) */
    for (size_t i = 0; i < D * D; i += 7u) {
        float orig = wo[i];
        wo[i] = orig + (float)eps;
        double fp = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        wo[i] = orig - (float)eps;
        double fm = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        wo[i] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - dwo[i]);
        if (err > max_abs_err) max_abs_err = err;
        if (fabs(fd) > max_grad) max_grad = fabs(fd);
    }
    /* alpha + log_beta gradients */
    {
        float orig = alpha;
        alpha = orig + (float)eps;
        double fp = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        alpha = orig - (float)eps;
        double fm = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        alpha = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - da);
        if (err > max_abs_err) max_abs_err = err;
        if (fabs(fd) > max_grad) max_grad = fabs(fd);
    }
    for (size_t h = 0; h < H; h++) {
        float orig = lb[h];
        lb[h] = orig + (float)eps;
        double fp = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        lb[h] = orig - (float)eps;
        double fm = wba_st_obj(&cfg, masked, x, ln, wq, wk, wv, wo, &alpha, lb,
                               mask, T, dout);
        lb[h] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double err = fabs(fd - dlb[h]);
        if (err > max_abs_err) max_abs_err = err;
        if (fabs(fd) > max_grad) max_grad = fabs(fd);
    }
    WBA_ST_CHECK(max_abs_err <= 1e-4 * max_grad + 1e-5);
    WBA_ST_CHECK(wba_finite_f32(dx_acc, T * D));
    WBA_ST_CHECK(wba_finite_f64(dln, D));

    free(dx_acc);
    free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
    free(lb); free(dout); free(dx); free(dln); free(dwq); free(dwk);
    free(dwv); free(dwo); free(dlb);
    return fails;
}

/* Independent Euclidean brute-force reference: exact causal window attention. */
static int wba_st_euclid_oracle(uint64_t seed)
{
    int fails = 0;
    WbaRng rng = { seed };
    size_t DH = 4u, H = 2u, D = 8u, T = 7u, W = 4u;
    WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, 1);
    float *x = (float *)malloc(T * D * sizeof(float));
    float *ln = (float *)malloc(D * sizeof(float));
    float *wq = (float *)malloc(D * D * sizeof(float));
    float *wk = (float *)malloc(D * D * sizeof(float));
    float *wv = (float *)malloc(D * D * sizeof(float));
    float *wo = (float *)malloc(D * D * sizeof(float));
    float *lb = (float *)malloc(H * sizeof(float));
    float *out = (float *)malloc(T * D * sizeof(float));
    float *ref = (float *)calloc(T * D, sizeof(float));
    double *xn = (double *)malloc(T * D * sizeof(double));
    double *uq = (double *)malloc(T * D * sizeof(double));
    double *uk = (double *)malloc(T * D * sizeof(double));
    double *uv = (double *)malloc(T * D * sizeof(double));
    double *yy = (double *)malloc(T * D * sizeof(double));
    if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !out || !ref ||
        !xn || !uq || !uk || !uv || !yy) {
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(out); free(ref); free(xn); free(uq); free(uk);
        free(uv); free(yy);
        return 1;
    }
    for (size_t i = 0; i < T * D; i++) x[i] = 0.4f * (float)wba_rng_sym(&rng);
    for (size_t i = 0; i < D; i++) ln[i] = 1.0f;
    for (size_t i = 0; i < D * D; i++) {
        wq[i] = 0.15f * (float)wba_rng_sym(&rng);
        wk[i] = 0.15f * (float)wba_rng_sym(&rng);
        wv[i] = 0.15f * (float)wba_rng_sym(&rng);
        wo[i] = 0.15f * (float)wba_rng_sym(&rng);
    }
    for (size_t h = 0; h < H; h++) lb[h] = 0.1f;
    float alpha = 0.0f;
    int rc = wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha, lb,
                                    T, out, NULL, NULL);
    WBA_ST_CHECK(rc == 0);

    /* Brute force (double, independent loop structure). */
    for (size_t t = 0; t < T; t++) {
        double ss = 0.0;
        for (size_t d = 0; d < D; d++) ss += (double)x[t * D + d] * (double)x[t * D + d];
        double rr = 1.0 / sqrt(ss / (double)D + 1e-5);
        for (size_t d = 0; d < D; d++) xn[t * D + d] = (double)x[t * D + d] * rr * (double)ln[d];
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t o = 0; o < D; o++) {
            double sq = 0.0, sk = 0.0, sv = 0.0;
            for (size_t d = 0; d < D; d++) {
                sq += (double)wq[o * D + d] * xn[t * D + d];
                sk += (double)wk[o * D + d] * xn[t * D + d];
                sv += (double)wv[o * D + d] * xn[t * D + d];
            }
            uq[t * D + o] = sq; uk[t * D + o] = sk; uv[t * D + o] = sv;
        }
    }
    for (size_t t = 0; t < T; t++) {
        size_t s0 = (t + 1u > W) ? (t + 1u - W) : 0u;
        for (size_t h = 0; h < H; h++) {
            double beta = exp((double)lb[h]);
            double inv_sq = 1.0 / sqrt((double)DH);
            double scores[32], mx = -1e30;
            size_t ns = t + 1u - s0;
            for (size_t i = 0; i < ns; i++) {
                size_t s = s0 + i;
                double dot = 0.0;
                for (size_t j = 0; j < DH; j++)
                    dot += uq[t * D + h * DH + j] * uk[s * D + h * DH + j];
                scores[i] = beta * dot * inv_sq;
                if (scores[i] > mx) mx = scores[i];
            }
            double sum = 0.0;
            for (size_t i = 0; i < ns; i++) { scores[i] = exp(scores[i] - mx); sum += scores[i]; }
            for (size_t j = 0; j < DH; j++) {
                double acc = 0.0;
                for (size_t i = 0; i < ns; i++) {
                    size_t s = s0 + i;
                    acc += (scores[i] / sum) * uv[s * D + h * DH + j];
                }
                yy[t * D + h * DH + j] = acc;
            }
        }
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t o = 0; o < D; o++) {
            double acc = 0.0;
            for (size_t d = 0; d < D; d++) acc += (double)wo[o * D + d] * yy[t * D + d];
            ref[t * D + o] = (float)acc;
        }
    }
    double md = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)out[i] - (double)ref[i]);
        if (d > md) md = d;
    }
    WBA_ST_CHECK(md <= 1e-4);

    free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
    free(lb); free(out); free(ref); free(xn); free(uq); free(uk);
    free(uv); free(yy);
    return fails;
}

static int wba_st_step_oracle(uint64_t seed)
{
    int fails = 0;
    WbaRng rng = { seed };
    size_t DH = 4u, H = 2u, D = 8u, W = 4u, T = 11u;
    WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, 0);
    float *x = (float *)malloc(T * D * sizeof(float));
    float *ln = (float *)malloc(D * sizeof(float));
    float *wq = (float *)malloc(D * D * sizeof(float));
    float *wk = (float *)malloc(D * D * sizeof(float));
    float *wv = (float *)malloc(D * D * sizeof(float));
    float *wo = (float *)malloc(D * D * sizeof(float));
    float *lb = (float *)malloc(H * sizeof(float));
    float *of = (float *)malloc(T * D * sizeof(float));
    float *os = (float *)malloc(T * D * sizeof(float));
    if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !of || !os) {
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(of); free(os);
        return 1;
    }
    for (size_t i = 0; i < T * D; i++) x[i] = 0.35f * (float)wba_rng_sym(&rng);
    for (size_t i = 0; i < D; i++) ln[i] = 1.0f;
    for (size_t i = 0; i < D * D; i++) {
        wq[i] = 0.18f * (float)wba_rng_sym(&rng);
        wk[i] = 0.18f * (float)wba_rng_sym(&rng);
        wv[i] = 0.18f * (float)wba_rng_sym(&rng);
        wo[i] = 0.18f * (float)wba_rng_sym(&rng);
    }
    for (size_t h = 0; h < H; h++) lb[h] = 0.1f;
    float alpha = 0.2f;
    int rc = wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha, lb,
                                    T, of, NULL, NULL);
    WBA_ST_CHECK(rc == 0);
    WuBuBallAttnSlotState st;
    WBA_ST_CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0);
    int s_ok = 1;
    for (size_t t = 0; t < T; t++) {
        int sr = wubu_ball_attn_step(&cfg, &st, x + t * D, ln, wq, wk, wv, wo,
                                     &alpha, lb, os + t * D, NULL);
        if (sr != 0) s_ok = 0;
    }
    WBA_ST_CHECK(s_ok);
    double md = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)of[i] - (double)os[i]);
        if (d > md) md = d;
    }
    WBA_ST_CHECK(md <= 2e-4);

    /* Compaction must preserve the live ring order and not alter future steps. */
    WuBuBallAttnSlotState st2;
    WBA_ST_CHECK(wubu_ball_attn_slot_init(&st2, &cfg) == 0);
    for (size_t t = 0; t < 9u; t++)
        wubu_ball_attn_step(&cfg, &st2, x + (t % T) * D, ln, wq, wk, wv, wo,
                            &alpha, lb, os, NULL);
    int live = wubu_ball_attn_slot_compact(&st2, &cfg);
    WBA_ST_CHECK(live == (int)W);
    WBA_ST_CHECK(st2.count == (uint32_t)W);

    /* Scheduled reset + per-head curvatures: schedule resets every 2 steps. */
    {
        WuBuBallAttnSlotState sts;
        WBA_ST_CHECK(wubu_ball_attn_slot_init(&sts, &cfg) == 0);
        float ah[2] = { -1.5f, 1.5f };
        float so[8];
        for (uint32_t i = 0; i < 6u; i++) {
            int sr = wubu_ball_attn_step_scheduled(&cfg, &sts, ah, i, 2u,
                                                   x, ln, wq, wk, wv, wo, lb,
                                                   so, NULL);
            WBA_ST_CHECK(sr == 0);
            if (i % 2u == 0u) WBA_ST_CHECK(sts.count == 1u);
        }
        wubu_ball_attn_slot_free(&sts);
    }

    wubu_ball_attn_slot_free(&st);
    wubu_ball_attn_slot_free(&st2);
    free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
    free(lb); free(of); free(os);
    return fails;
}

/* Per-head curvature tables with 8 distinct curvatures + schedule. */
static int wba_st_per_head(void)
{
    int fails = 0;
    WbaRng rng = { 0xfeedfacecafebeefULL };
    size_t DH = 2u, H = 8u, D = 16u, W = 4u, T = 6u;
    WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, 0);
    float ah[8];
    for (size_t h = 0; h < H; h++) ah[h] = -2.5f + 0.7f * (float)h;
    double c0[8], c1[8];
    WBA_ST_CHECK(wubu_ball_attn_curvature_schedule(&cfg, NULL, ah, H, 0u, 0u, c0) == 0);
    WBA_ST_CHECK(wubu_ball_attn_curvature_schedule(&cfg, NULL, ah, H, 1u, 1u, c1) == 0);
    int have_dup = 0;
    for (size_t h = 0; h < H; h++) {
        WBA_ST_CHECK(isfinite(c0[h]) && c0[h] >= cfg.c_min && c0[h] <= cfg.c_max);
        for (size_t j = 0; j < h; j++)
            if (fabs(c0[j] - c0[h]) < 1e-6) have_dup = 1;
    }
    WBA_ST_CHECK(!have_dup);
    int rotated = 0;
    for (size_t h = 0; h < H; h++) if (fabs(c0[h] - c1[h]) > 1e-6) rotated = 1;
    WBA_ST_CHECK(rotated);

    float *x = (float *)malloc(T * D * sizeof(float));
    float *ln = (float *)malloc(D * sizeof(float));
    float *wq = (float *)malloc(D * D * sizeof(float));
    float *wk = (float *)malloc(D * D * sizeof(float));
    float *wv = (float *)malloc(D * D * sizeof(float));
    float *wo = (float *)malloc(D * D * sizeof(float));
    float *lb = (float *)malloc(H * sizeof(float));
    float *out = (float *)malloc(T * D * sizeof(float));
    if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !out) {
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(out);
        return fails + 1;
    }
    for (size_t i = 0; i < T * D; i++) x[i] = 0.3f * (float)wba_rng_sym(&rng);
    for (size_t i = 0; i < D; i++) ln[i] = 1.0f;
    for (size_t i = 0; i < D * D; i++) {
        wq[i] = 0.15f * (float)wba_rng_sym(&rng);
        wk[i] = 0.15f * (float)wba_rng_sym(&rng);
        wv[i] = 0.15f * (float)wba_rng_sym(&rng);
        wo[i] = 0.15f * (float)wba_rng_sym(&rng);
    }
    for (size_t h = 0; h < H; h++) lb[h] = 0.0f;
    double bn2 = 0.0;
    int rc = wubu_ball_attn_forward_heads(&cfg, ah, x, ln, wq, wk, wv, wo, lb,
                                          T, out, &bn2, NULL);
    WBA_ST_CHECK(rc == 0);
    WBA_ST_CHECK(wba_finite_f32(out, T * D));
    WBA_ST_CHECK(isfinite(bn2) && bn2 <= 0.999);
    free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
    free(lb); free(out);
    return fails;
}

/* ---------------- SIMD vs scalar oracle ---------------- */
static int wba_st_simd(void)
{
    int fails = 0;
    int saved = g_wba_force_isa;
    WbaRng rng = { 0xabcdef1234567890ULL };
    int hw = wba_isa_detect();
    if (hw == WBA_ISA_SCALAR) { g_wba_force_isa = saved; return 0; }
    for (size_t d = 1; d <= 17; d++) {
        double q[24], k[24];
        for (size_t j = 0; j < d; j++) { q[j] = wba_rng_sym(&rng); k[j] = wba_rng_sym(&rng); }
        double sd, sq, sk, ad, aq, ak;
        g_wba_force_isa = WBA_ISA_SCALAR;
        wba_geo_stats(q, k, d, &sd, &sq, &sk);
        double sdot = wba_dot(q, k, d);
        for (int lvl = WBA_ISA_AVX2; lvl <= hw; lvl++) {
            if (lvl > WBA_ISA_AVX512) continue;
            g_wba_force_isa = lvl;
            wba_geo_stats(q, k, d, &ad, &aq, &ak);
            double adot = wba_dot(q, k, d);
            WBA_ST_CHECK(fabs(sd - ad) < 1e-12 && fabs(sq - aq) < 1e-12 &&
                         fabs(sk - ak) < 1e-12 && fabs(sdot - adot) < 1e-12);
        }
    }
    g_wba_force_isa = saved;
    return fails;
}

/* ---------------- Deterministic 1,000-case fuzz corpus ---------------- */
static int wba_st_fuzz(void)
{
    int fails = 0;
    WbaRng rng = { 0x55aa55aa12345678ULL };
    static const float scales[] = { 1e-6f, 0.01f, 1.0f, 1e3f, 1e12f };
    for (size_t iter = 0; iter < 1000u; iter++) {
        size_t DH = 1u + (iter % 5u);
        size_t H = 1u + ((iter / 5u) % 4u);
        size_t D = DH * H;
        size_t T = (iter * 37u) % 65u;
        size_t W = 1u + ((iter * 11u) % 9u);
        WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, (int)((iter % 7u) == 0u));
        cfg.qk_norm = (iter % 13u == 0u) ? 1 : 0;
        cfg.score_softcap = (iter % 17u == 0u) ? 1.0 : 0.0;
        cfg.nest_decay = (iter % 3u == 0u) ? 0.0 : 0.5;
        float sc = scales[iter % 5u];
        float *x = (float *)malloc((T ? T : 1u) * D * sizeof(float));
        float *ln = (float *)malloc(D * sizeof(float));
        float *wq = (float *)malloc(D * D * sizeof(float));
        float *wk = (float *)malloc(D * D * sizeof(float));
        float *wv = (float *)malloc(D * D * sizeof(float));
        float *wo = (float *)malloc(D * D * sizeof(float));
        float *lb = (float *)malloc(H * sizeof(float));
        float *out = (float *)malloc((T ? T : 1u) * D * sizeof(float));
        float alpha = (float)((iter % 9u) - 4u);
        if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !out) {
            free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
            free(lb); free(out); fails++; continue;
        }
        for (size_t j = 0; j < T * D; j++) x[j] = sc * (float)wba_rng_sym(&rng);
        for (size_t j = 0; j < D; j++) ln[j] = 1.0f;
        for (size_t j = 0; j < D * D; j++) {
            wq[j] = 0.05f * (float)wba_rng_sym(&rng);
            wk[j] = 0.05f * (float)wba_rng_sym(&rng);
            wv[j] = 0.05f * (float)wba_rng_sym(&rng);
            wo[j] = 0.05f * (float)wba_rng_sym(&rng);
        }
        for (size_t h = 0; h < H; h++) lb[h] = (float)((iter % 5u) - 2u);
        WuBuBallAttnCache *cache = NULL;
        double bn2 = 0.0;
        int rc = wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha,
                                        lb, T, out, &bn2, &cache);
        if (T == 0u) {
            WBA_ST_CHECK(rc != 0);
        } else {
            WBA_ST_CHECK(rc == 0 || rc == WBA_ERR_NONFINITE || rc == WBA_ERR_INVALID);
            if (rc == 0) {
                WBA_ST_CHECK(wba_finite_f32(out, T * D));
                WBA_ST_CHECK(!isfinite(bn2) ? 0 : bn2 <= 0.999);
                double mbn2 = 0.0;
                int mrc = wubu_ball_attn_forward_masked(&cfg, x, ln, wq, wk, wv, wo,
                                                        &alpha, lb, NULL, T, out, &mbn2);
                WBA_ST_CHECK(mrc == 0 || mrc == WBA_ERR_NONFINITE || mrc == WBA_ERR_INVALID);
                if (mrc == 0) {
                    WBA_ST_CHECK(wba_finite_f32(out, T * D));
                    WBA_ST_CHECK(mbn2 <= 0.999);
                }
            }
        }
        wubu_ball_attn_cache_free(cache);
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo);
        free(lb); free(out);
    }
    return fails;
}

int wubu_ball_attn_self_test(void)
{
    int total = 0;
    int part = wba_st_boundaries();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] boundaries: %d\n", part);
    total += part;
    part = wba_st_step_lifecycle();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] step lifecycle: %d\n", part);
    total += part;
    part = wba_st_guards();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] guards: %d\n", part);
    total += part;
    for (uint64_t seed = 1u; seed <= 3u; seed++) {
        part = wba_st_fd_case(seed * 0x1234567ULL, 0, 0);
        if (part) fprintf(stderr, "[wubu_ball_attn_self_test] fd full seed %llu: %d\n",
                          (unsigned long long)seed, part);
        total += part;
        part = wba_st_fd_case(seed * 0x7654321ULL, 0, 1);
        if (part) fprintf(stderr, "[wubu_ball_attn_self_test] fd masked seed %llu: %d\n",
                          (unsigned long long)seed, part);
        total += part;
    }
    part = wba_st_euclid_oracle(0x9e3779b97f4a7c15ULL);
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] euclid oracle: %d\n", part);
    total += part;
    for (uint64_t seed = 1u; seed <= 3u; seed++) {
        part = wba_st_step_oracle(seed * 0x102030405ULL);
        if (part) fprintf(stderr, "[wubu_ball_attn_self_test] step oracle seed %llu: %d\n",
                          (unsigned long long)seed, part);
        total += part;
    }
    part = wba_st_per_head();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] per-head: %d\n", part);
    total += part;
    part = wba_st_simd();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] simd: %d\n", part);
    total += part;
    part = wba_st_fuzz();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] fuzz: %d\n", part);
    total += part;
    return total;
}
