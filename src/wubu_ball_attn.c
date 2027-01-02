#include "wubu_ball_attn.h"
#include "wubu_complex_block.h"
#include "wubu_fastpath.h"
#include "wubu_kernels.h"
#include "wubu_linear_attn.h"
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
#include <time.h>

#define WBA_STACK_D 64u

/* Deterministic, structured status codes. Every public entry point returns
 * one of these (success is always 0). */
#define WBA_OK              0
#define WBA_ERR_INVALID   (-1)
#define WBA_ERR_NONFINITE (-2)
#define WBA_ERR_CAPACITY  (-3)
#define WBA_ERR_ALLOC     (-4)
#define WBA_ERR_CORRUPT   (-5)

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

/* Numerical safety envelope. These are guards (not manifold constants): every
 * curvature/scale is still supplied by config + learnable parameters. The
 * defaults below are only the seed values for the tunable block; the hot path
 * reads them through wba_tun() so no threshold is hardcoded in an audited
 * path. See wubu_ball_attn_tunables_* for CLI parsing, range validation and
 * the config fingerprint. */
#define WBA_BALL_Q_BOUND   0.998
#define WBA_QTILE          64u
#define WBA_LOG_BETA_LIMIT 20.0

/* ---------------- Configurable attention thresholds ---------------- */
typedef struct {
    double   ball_q_bound;         /* clamp c*||p||^2, in (0,1) */
    double   log_beta_limit;       /* symmetric clamp on log_beta */
    double   geo_denom_eps;        /* 1 - c*||p||^2 floor */
    double   midpoint_eps;         /* Einstein midpoint denominator floor */
    double   rmsnorm_eps;          /* RMSNorm epsilon */
    double   qk_norm_eps;          /* QK-Norm epsilon */
    double   quant_clip;           /* 0 = per-row max-abs; >0 = abs clip */
    double   diff_lambda_default;  /* raw logit when diff_lambda is NULL */
    uint32_t query_tile;           /* score streaming tile size in tokens */
    uint32_t scratch_bytes;        /* bounded scratch floor */
    uint32_t telemetry_capacity;   /* bounded JSONL record capacity */
    uint32_t reset_period;         /* incremental cache reset period (0=off) */
    uint32_t curv_schedule_period; /* curvature schedule period (0=off) */
    uint32_t quant_bits;           /* 8 or 16 */
    uint32_t quant_enabled;        /* 0 = f32 hot path, 1 = quantized */
} WuBuBallAttnTunables;

static const WuBuBallAttnTunables g_wba_default_tunables = {
    WBA_BALL_Q_BOUND, WBA_LOG_BETA_LIMIT, 1e-9, 1e-12, 1e-5, 1e-5, 0.0, -1.4,
    WBA_QTILE, 64u * 1024u, 32u, 0u, 0u, 8u, 0u
};

static _Thread_local WuBuBallAttnTunables g_wba_tunables;
static _Thread_local int g_wba_tunables_active = 0;

static const WuBuBallAttnTunables *wba_tun(void)
{
    return g_wba_tunables_active ? &g_wba_tunables : &g_wba_default_tunables;
}

void wubu_ball_attn_tunables_default(WuBuBallAttnTunables *out)
{
    if (!out) return;
    *out = g_wba_default_tunables;
}

int wubu_ball_attn_tunables_validate(const WuBuBallAttnTunables *t)
{
    if (!t) return WBA_ERR_INVALID;
    if (!isfinite(t->ball_q_bound) || t->ball_q_bound <= 0.0 || t->ball_q_bound >= 1.0)
        return WBA_ERR_INVALID;
    if (!isfinite(t->log_beta_limit) || t->log_beta_limit <= 0.0 || t->log_beta_limit > 200.0)
        return WBA_ERR_INVALID;
    if (!isfinite(t->geo_denom_eps) || t->geo_denom_eps < 0.0 || t->geo_denom_eps >= 0.5)
        return WBA_ERR_INVALID;
    if (!isfinite(t->midpoint_eps) || t->midpoint_eps < 0.0 || t->midpoint_eps >= 0.5)
        return WBA_ERR_INVALID;
    if (!isfinite(t->rmsnorm_eps) || t->rmsnorm_eps < 0.0 || t->rmsnorm_eps >= 0.5)
        return WBA_ERR_INVALID;
    if (!isfinite(t->qk_norm_eps) || t->qk_norm_eps < 0.0 || t->qk_norm_eps >= 0.5)
        return WBA_ERR_INVALID;
    if (!isfinite(t->quant_clip) || t->quant_clip < 0.0)
        return WBA_ERR_INVALID;
    if (!isfinite(t->diff_lambda_default))
        return WBA_ERR_NONFINITE;
    if (t->query_tile == 0u || t->query_tile > 4096u) return WBA_ERR_INVALID;
    if (t->scratch_bytes < 4096u || t->scratch_bytes > (64u * 1024u * 1024u))
        return WBA_ERR_INVALID;
    if (t->telemetry_capacity == 0u || t->telemetry_capacity > 256u)
        return WBA_ERR_INVALID;
    if (t->quant_bits != 8u && t->quant_bits != 16u) return WBA_ERR_INVALID;
    if (t->quant_enabled > 1u) return WBA_ERR_INVALID;
    return WBA_OK;
}

static void wba_fnv_mix(uint64_t *h, const void *data, size_t n)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < n; i++) {
        *h ^= (uint64_t)p[i];
        *h *= 1099511628211ULL;
    }
}

uint64_t wubu_ball_attn_tunables_fingerprint(const WuBuBallAttnTunables *t)
{
    if (!t) return 0u;
    uint64_t h = 1469598103934665603ULL;
    wba_fnv_mix(&h, &t->ball_q_bound, sizeof(t->ball_q_bound));
    wba_fnv_mix(&h, &t->log_beta_limit, sizeof(t->log_beta_limit));
    wba_fnv_mix(&h, &t->geo_denom_eps, sizeof(t->geo_denom_eps));
    wba_fnv_mix(&h, &t->midpoint_eps, sizeof(t->midpoint_eps));
    wba_fnv_mix(&h, &t->rmsnorm_eps, sizeof(t->rmsnorm_eps));
    wba_fnv_mix(&h, &t->qk_norm_eps, sizeof(t->qk_norm_eps));
    wba_fnv_mix(&h, &t->quant_clip, sizeof(t->quant_clip));
    wba_fnv_mix(&h, &t->diff_lambda_default, sizeof(t->diff_lambda_default));
    wba_fnv_mix(&h, &t->query_tile, sizeof(t->query_tile));
    wba_fnv_mix(&h, &t->scratch_bytes, sizeof(t->scratch_bytes));
    wba_fnv_mix(&h, &t->telemetry_capacity, sizeof(t->telemetry_capacity));
    wba_fnv_mix(&h, &t->reset_period, sizeof(t->reset_period));
    wba_fnv_mix(&h, &t->curv_schedule_period, sizeof(t->curv_schedule_period));
    wba_fnv_mix(&h, &t->quant_bits, sizeof(t->quant_bits));
    wba_fnv_mix(&h, &t->quant_enabled, sizeof(t->quant_enabled));
    return h;
}

int wubu_ball_attn_tunables_set(const WuBuBallAttnTunables *t)
{
    int rc = wubu_ball_attn_tunables_validate(t);
    if (rc != WBA_OK) return rc;
    g_wba_tunables = *t;
    g_wba_tunables_active = 1;
    return WBA_OK;
}

int wubu_ball_attn_tunables_get(WuBuBallAttnTunables *out)
{
    if (!out) return WBA_ERR_INVALID;
    *out = *wba_tun();
    return WBA_OK;
}

void wubu_ball_attn_tunables_clear(void)
{
    g_wba_tunables_active = 0;
    memset(&g_wba_tunables, 0, sizeof(g_wba_tunables));
}

static int wba_cli_u32(const char *s, uint32_t *out)
{
    if (!s || !*s) return WBA_ERR_INVALID;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (end == s || *end != '\0' || v > UINT32_MAX) return WBA_ERR_INVALID;
    *out = (uint32_t)v;
    return WBA_OK;
}

static int wba_cli_f64(const char *s, double *out)
{
    if (!s || !*s) return WBA_ERR_INVALID;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v)) return WBA_ERR_INVALID;
    *out = v;
    return WBA_OK;
}

/* Parse one CLI override such as "--ball-attn-q-bound=0.99" (or the same
 * token split by whitespace). Returns 1 when consumed, 0 when the option is
 * not ours, and a structured error code on a malformed/out-of-range value. */
int wubu_ball_attn_tunables_parse_cli(WuBuBallAttnTunables *t, const char *arg)
{
    if (!t || !arg) return WBA_ERR_INVALID;
    static const char *const prefixes[] = {
        "--ball-attn-q-bound", "--ball-attn-log-beta-limit", "--ball-attn-query-tile",
        "--ball-attn-reset-period", "--ball-attn-curv-period", "--ball-attn-telemetry-cap",
        "--ball-attn-quant", "--ball-attn-quant-bits", "--ball-attn-quant-clip"
    };
    size_t plen = 0u;
    int which = -1;
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); i++) {
        size_t n = strlen(prefixes[i]);
        if (strncmp(arg, prefixes[i], n) == 0) {
            char sep = arg[n];
            if (sep == '=' || sep == ' ' || sep == '\t' || sep == '\0') {
                which = (int)i;
                plen = n;
                break;
            }
        }
    }
    if (which < 0) return 0;
    const char *val = arg + plen;
    while (*val == '=' || *val == ' ' || *val == '\t') val++;
    if (!*val) return WBA_ERR_INVALID;

    WuBuBallAttnTunables next = *t;
    int rc = WBA_OK;
    switch (which) {
    case 0: rc = wba_cli_f64(val, &next.ball_q_bound); break;
    case 1: rc = wba_cli_f64(val, &next.log_beta_limit); break;
    case 2: rc = wba_cli_u32(val, &next.query_tile); break;
    case 3: rc = wba_cli_u32(val, &next.reset_period); break;
    case 4: rc = wba_cli_u32(val, &next.curv_schedule_period); break;
    case 5: rc = wba_cli_u32(val, &next.telemetry_capacity); break;
    case 6: rc = wba_cli_u32(val, &next.quant_enabled); break;
    case 7: rc = wba_cli_u32(val, &next.quant_bits); break;
    case 8: rc = wba_cli_f64(val, &next.quant_clip); break;
    default: return 0;
    }
    if (rc != WBA_OK) return rc;
    rc = wubu_ball_attn_tunables_validate(&next);
    if (rc != WBA_OK) return rc;
    *t = next;
    return 1;
}

/* ---------------- Structured per-call telemetry (bounded JSONL) -------- */
#define WBA_TELEM_MAX_RECORDS 256u

typedef struct {
    char     op[16];
    uint64_t seq;
    uint64_t tokens;
    uint64_t slots;
    uint64_t errors;
    int      isa;
    double   seconds;
    double   max_bn2;
    double   error;
} WbaTelemetryRecord;

typedef struct {
    uint64_t calls;
    uint64_t errors;
    uint64_t tokens;
    uint64_t slots;
    uint64_t quant_ops;
    uint64_t isa_scalar;
    uint64_t isa_avx2;
    uint64_t isa_avx512;
    double   total_seconds;
    double   max_bn2;
    double   error_total;
    uint32_t n_records;
    uint32_t write_pos;
    WbaTelemetryRecord records[WBA_TELEM_MAX_RECORDS];
} WuBuBallAttnStats;

static _Thread_local WuBuBallAttnStats g_wba_stats;
static _Thread_local uint64_t g_wba_seq = 0u;

void wubu_ball_attn_stats_reset(void)
{
    memset(&g_wba_stats, 0, sizeof(g_wba_stats));
    g_wba_seq = 0u;
}

static double wba_now_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void wba_telemetry_record(const char *op, uint64_t tokens, uint64_t slots,
                                 int isa, double seconds, double max_bn2,
                                 double error, int is_err)
{
    WuBuBallAttnStats *s = &g_wba_stats;
    s->calls++;
    if (is_err) s->errors++;
    s->tokens += tokens;
    s->slots += slots;
    s->total_seconds += seconds;
    if (max_bn2 > s->max_bn2) s->max_bn2 = max_bn2;
    s->error_total += error;
    if (isa == WBA_ISA_SCALAR) s->isa_scalar++;
    else if (isa == WBA_ISA_AVX2) s->isa_avx2++;
    else s->isa_avx512++;
    uint32_t cap = wba_tun()->telemetry_capacity;
    if (cap > WBA_TELEM_MAX_RECORDS) cap = WBA_TELEM_MAX_RECORDS;
    if (cap == 0u) return;
    WbaTelemetryRecord *r = &s->records[s->write_pos % cap];
    memset(r, 0, sizeof(*r));
    snprintf(r->op, sizeof(r->op), "%s", op ? op : "unknown");
    r->seq = ++g_wba_seq;
    r->tokens = tokens;
    r->slots = slots;
    r->errors = is_err ? 1u : 0u;
    r->isa = isa;
    r->seconds = seconds;
    r->max_bn2 = max_bn2;
    r->error = error;
    s->write_pos = (s->write_pos + 1u) % cap;
    if (s->n_records < cap) s->n_records++;
}

int wubu_ball_attn_stats_get(WuBuBallAttnStats *out)
{
    if (!out) return WBA_ERR_INVALID;
    *out = g_wba_stats;
    return WBA_OK;
}

static const char *wba_isa_name(int isa)
{
    if (isa == WBA_ISA_AVX512) return "avx512";
    if (isa == WBA_ISA_AVX2) return "avx2";
    return "scalar";
}

/* Emit the bounded ring as JSONL (one object per line). path == NULL reads
 * WUBU_BALL_ATTN_TELEMETRY; "-" writes to stdout. */
int wubu_ball_attn_stats_emit_jsonl(const char *path)
{
    if (!path) path = getenv("WUBU_BALL_ATTN_TELEMETRY");
    if (!path || !*path) return WBA_ERR_INVALID;
    FILE *fp = (strcmp(path, "-") == 0) ? stdout : fopen(path, "a");
    if (!fp) return WBA_ERR_ALLOC;
    uint32_t cap = wba_tun()->telemetry_capacity;
    if (cap > WBA_TELEM_MAX_RECORDS) cap = WBA_TELEM_MAX_RECORDS;
    uint32_t n = g_wba_stats.n_records;
    uint32_t start = (n < cap) ? 0u : g_wba_stats.write_pos;
    for (uint32_t i = 0; i < n; i++) {
        const WbaTelemetryRecord *r = &g_wba_stats.records[(start + i) % cap];
        fprintf(fp,
                "{\"op\":\"%s\",\"seq\":%llu,\"isa\":\"%s\",\"tokens\":%llu,"
                "\"slots\":%llu,\"errors\":%llu,\"seconds\":%.9g,"
                "\"max_bn2\":%.9g,\"error\":%.9g}\n",
                r->op, (unsigned long long)r->seq, wba_isa_name(r->isa),
                (unsigned long long)r->tokens, (unsigned long long)r->slots,
                (unsigned long long)r->errors, r->seconds, r->max_bn2, r->error);
    }
    int rc = fflush(fp);
    if (fp != stdout) fclose(fp);
    return rc == 0 ? WBA_OK : WBA_ERR_INVALID;
}

/* ---------------- Compact / quantized encoding (per-row scales) -------- */
/* Bit-exact compact float16-style encoding (bfloat16 top-half). */
uint16_t wubu_ball_attn_f32_to_compact(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u); /* quiet NaN */
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

float wubu_ball_attn_compact_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

size_t wubu_ball_attn_quant_bytes(size_t rows, size_t cols)
{
    size_t n = rows * cols;
    return n * sizeof(int8_t) + rows * sizeof(float);
}

int wubu_ball_attn_quantize_rows(const float *src, int8_t *dst, float *scales,
                                 size_t rows, size_t cols)
{
    if (!src || !dst || !scales || rows == 0u || cols == 0u) return WBA_ERR_INVALID;
    const double clip = wba_tun()->quant_clip;
    for (size_t r = 0; r < rows; r++) {
        const float *srow = src + r * cols;
        int8_t *drow = dst + r * cols;
        double max_abs = 0.0;
        for (size_t c = 0; c < cols; c++) {
            if (!isfinite((double)srow[c])) return WBA_ERR_NONFINITE;
            double a = fabs((double)srow[c]);
            if (a > max_abs) max_abs = a;
        }
        if (clip > 0.0 && max_abs > clip) max_abs = clip;
        double scale = max_abs / 127.0;
        scales[r] = (float)scale;
        for (size_t c = 0; c < cols; c++) {
            double q = (scale > 0.0) ? (double)srow[c] / scale : 0.0;
            if (q > 127.0) q = 127.0;
            if (q < -127.0) q = -127.0;
            long qi = lrint(q);
            drow[c] = (int8_t)qi;
        }
    }
    return WBA_OK;
}

int wubu_ball_attn_dequantize_rows(const int8_t *src, const float *scales,
                                   float *dst, size_t rows, size_t cols)
{
    if (!src || !scales || !dst || rows == 0u || cols == 0u) return WBA_ERR_INVALID;
    for (size_t r = 0; r < rows; r++) {
        const int8_t *srow = src + r * cols;
        float *drow = dst + r * cols;
        double scale = (double)scales[r];
        for (size_t c = 0; c < cols; c++) drow[c] = (float)((double)srow[c] * scale);
    }
    return WBA_OK;
}

/* Relative L2 error between a reference and an approximation. */
static double wba_rel_l2(const float *ref, const float *approx, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)ref[i] - (double)approx[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    if (den <= 0.0) return sqrt(num);
    return sqrt(num / den);
}

/* ---------------- Bounded caller-provided scratch workspace ------------ */
typedef struct {
    void  *ptr;
    size_t bytes;
} WuBuBallAttnWorkspace;

/* ---------------- CRC32 + self-describing serialization envelope ------- */
static uint32_t wba_crc32_update(uint32_t crc, const void *data, size_t n)
{
    const unsigned char *p = (const unsigned char *)data;
    crc = ~crc;
    for (size_t i = 0; i < n; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++)
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
    return ~crc;
}

static uint32_t wba_crc32(const void *data, size_t n)
{
    return wba_crc32_update(0u, data, n);
}

#define WBA_SERIAL_MAGIC   0x57424131u /* 'WBA1' */
#define WBA_SERIAL_VERSION 1u
#define WBA_SERIAL_KIND_SLOT      1u
#define WBA_SERIAL_KIND_RECURRENT 2u
#define WBA_SERIAL_KIND_CACHE     3u
#define WBA_SERIAL_TRUNCATED (-7)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t kind;
    uint32_t header_bytes;
    uint64_t payload_bytes;
    uint64_t cfg_fingerprint;
    uint64_t dims[8];   /* kind-specific geometry */
    uint32_t crc32;     /* CRC over the header with crc32=0 plus payload */
    uint32_t reserved;
} WbaSerialHeader;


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

void wubu_ball_attn_force_isa(int isa)
{
    if (isa < WBA_ISA_SCALAR || isa > WBA_ISA_AVX512) isa = -1;
    g_wba_force_isa = isa;
}

int wubu_ball_attn_active_isa(void)
{
    return wba_isa_level();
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

/* Clamp a ball point so c*||p||^2 <= tunable ball_q_bound. */
static double wba_clamp_ball_point(double c, double *p, size_t d)
{
    double r2 = 0.0;
    for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
    if (!isfinite(r2)) return r2;
    double bound = wba_tun()->ball_q_bound;
    double q = c * r2;
    if (q > bound) {
        double s = sqrt(bound / q);
        for (size_t j = 0; j < d; j++) p[j] *= s;
        q = bound;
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
    size_t H = cfg->n_heads;
    size_t DH = (H > 0u) ? D / H : 0u;
    st->lin_kv = (float *)calloc(H * DH * DH, sizeof(float));
    st->lin_z = (float *)calloc(H * DH, sizeof(float));
    if (!st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest ||
        !st->lin_kv || !st->lin_z) {
        wubu_ball_attn_slot_free(st);
        return -1;
    }
    if (cfg->hyp_kv_cache && cfg->n_heads > 0u && cfg->d_head > 0u) {
        WuBuHypKvConfig hcfg;
        hcfg.n_heads = cfg->n_heads;
        hcfg.d_head = cfg->d_head;
        hcfg.cap_tokens = (cfg->hyp_kv_cap > 0u) ? cfg->hyp_kv_cap : cfg->attn_window;
        hcfg.store_f16 = 1;
        st->hyp_kv = (WuBuHypKvCache *)calloc(1, sizeof(*st->hyp_kv));
        if (!st->hyp_kv || wubu_hyp_kv_init(st->hyp_kv, &hcfg) != 0) {
            if (st->hyp_kv) free(st->hyp_kv);
            st->hyp_kv = NULL;
            wubu_ball_attn_slot_free(st);
            return -1;
        }
        st->hyp_kv->curvature = cfg->c_max;
        st->hyp_kv->tau = cfg->hyp_kv_tau;
    }
    return 0;
}

/* Reset schedule entry point (AVX2/AVX-512 step path shares this state; the
 * reset itself is a bounded aligned memset + telemetry counter). */
void wubu_ball_attn_slot_reset(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg)
{
    double t0 = wba_now_seconds();
    int is_err = (!st || !cfg);
    if (!is_err) {
        size_t D = cfg->d_model;
        size_t W = cfg->attn_window;
        if (st->k_ring) memset(st->k_ring, 0, W * D * sizeof(float));
        if (st->v_ring) memset(st->v_ring, 0, W * D * sizeof(float));
        if (st->k_nest) memset(st->k_nest, 0, D * sizeof(float));
        if (st->v_nest) memset(st->v_nest, 0, D * sizeof(float));
        if (st->lin_kv) {
            size_t H = cfg->n_heads;
            size_t DH = (H > 0u) ? D / H : 0u;
            memset(st->lin_kv, 0, H * DH * DH * sizeof(float));
            memset(st->lin_z, 0, H * DH * sizeof(float));
        }
        if (st->hyp_kv) wubu_hyp_kv_reset(st->hyp_kv);
        st->count = 0;
        st->nest_count = 0;
    }
    wba_telemetry_record("slot_reset", 0u, is_err ? 0u : cfg->attn_window,
                         wba_isa_level(), wba_now_seconds() - t0, 0.0, 0.0, is_err);
}

void wubu_ball_attn_slot_free(WuBuBallAttnSlotState *st)
{
    if (!st) return;
    free(st->k_ring);
    free(st->v_ring);
    free(st->k_nest);
    free(st->v_nest);
    free(st->lin_kv);
    free(st->lin_z);
    if (st->hyp_kv) {
        wubu_hyp_kv_free(st->hyp_kv);
        free(st->hyp_kv);
        st->hyp_kv = NULL;
    }
    memset(st, 0, sizeof(*st));
}

/* ---------------- Local rmsnorm (matches wubu_model.c) ---------------- */
static void wba_rmsnorm_fwd(const float *x, const float *w, float *y,
                            float *rrms_out, size_t T, size_t D)
{
    const float eps = (float)wba_tun()->rmsnorm_eps;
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
        double meps = wba_tun()->midpoint_eps;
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
        double meps = wba_tun()->midpoint_eps;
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
        double meps = wba_tun()->midpoint_eps;
        if (a < meps) a = meps;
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

/* ---------------- Value aggregation: tangent log_0 vs weighted gyromidpoint ----
 * The gyromidpoint path is the Klein-Poincare Einstein midpoint in wba_midpoint_*
 * (identical to the WuBuMath gyromidpoint contract, docs/MATH_GAP_MAP.md).
 * The tangent path keeps the matched control: each value is pushed to the
 * tangent space at the origin, averaged there, and exp_0'd back for the
 * on-ball bookkeeping (the cached y is the tangent average itself). */
static void wba_agg_fwd(const WuBuBallAttnCfg *cfg, double c,
                        const double *const *vp, const double *w, int n,
                        double *mP, double *y, size_t d)
{
    if (!cfg || cfg->agg_gyromid) {
        wba_midpoint_fwd(c, vp, w, n, mP, d);
        wubu_log_map_zero(c, mP, y, d);
        return;
    }
    for (size_t j = 0; j < d; j++) y[j] = 0.0;
    for (int i = 0; i < n; i++) {
        double u[WBA_STACK_D];
        wubu_log_map_zero(c, vp[i], u, d);
        for (size_t j = 0; j < d; j++) y[j] += w[i] * u[j];
    }
    wubu_exp_map_zero(c, y, mP, d);
    (void)wba_clamp_ball_point(c, mP, d);
}

static void wba_agg_bwd(const WuBuBallAttnCfg *cfg, double c,
                        const double *const *vp, const double *w, int n,
                        const double *dyt, const double *mP_row,
                        double *const *dvp, double *dp, double *dc_acc, size_t d)
{
    if (!cfg || cfg->agg_gyromid) {
        double dmP[WBA_STACK_D];
        double dc_log = 0.0;
        if (mP_row) {
            wubu_log_map_zero_bwd(c, mP_row, dyt, dmP, &dc_log, d);
        } else {
            for (size_t j = 0; j < d; j++) dmP[j] = dyt[j];
        }
        *dc_acc += dc_log;
        for (int i = 0; i < n; i++) dp[i] = 0.0;
        wba_midpoint_bwd(c, vp, w, n, dmP, dvp, dp, dc_acc, d);
        return;
    }
    for (int i = 0; i < n; i++) {
        double u[WBA_STACK_D];
        double du[WBA_STACK_D];
        double dc_log = 0.0;
        wubu_log_map_zero(c, vp[i], u, d);
        double dot = 0.0;
        for (size_t j = 0; j < d; j++) dot += dyt[j] * u[j];
        dp[i] = dot;
        wubu_log_map_zero_bwd(c, vp[i], dyt, du, &dc_log, d);
        *dc_acc += w[i] * dc_log;
        for (size_t j = 0; j < d; j++) dvp[i][j] += w[i] * du[j];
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
    double deps = wba_tun()->geo_denom_eps;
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
    double deps = wba_tun()->geo_denom_eps;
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
    float  *y_hop;      /* post-hop message output when hop_hops > 0 */
    WuBuMultihopCache *hop;
    double *knest, *vnest;
    float  *p;        /* [T*H*max_slots] attention probabilities (f32) */
    float  *Uq_raw, *Uk_raw;
    float  *rrms_q, *rrms_k;
    double *th_cap;
    float  *y_raw;
    float  *lin_den;  /* [T*H] linear-attention normalizer (linear_attn mode) */
    /* attention entropy telemetry (populated when the entropy floor is set) */
    double ent_sum, frob_sum, hinge_sum;
    size_t ent_rows, collapse_rows;
    double *ent_head;   /* [H] per-head entropy sums */
    double *frob_head;  /* [H] per-head Frobenius uniformity sums */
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
    free(c->y_hop);
    wubu_multihop_cache_free(c->hop);
    free(c->knest);
    free(c->vnest);
    free(c->p);
    free(c->Uq_raw);
    free(c->Uk_raw);
    free(c->rrms_q);
    free(c->rrms_k);
    free(c->th_cap);
    free(c->y_raw);
    free(c->lin_den);
    free(c->ent_head);
    free(c->frob_head);
    free(c);
}

/* Single posterior row: Shannon entropy (nats) and Frobenius uniformity
 * distance sum_i (p_i - 1/N)^2. Uniform -> H = log N, frob = 0;
 * one-hot -> H = 0, frob = 1 - 1/N. */
void wubu_ball_attn_row_entropy(const double *p, int nslots,
                                double *out_entropy,
                                double *out_frob_uniformity)
{
    double H = 0.0, f = 0.0;
    if (p && nslots > 0) {
        double inv_n = 1.0 / (double)nslots;
        for (int i = 0; i < nslots; i++) {
            double pi = p[i];
            if (pi < 0.0) pi = 0.0;
            if (pi > 1e-30) H -= pi * log(pi);
            double dev = pi - inv_n;
            f += dev * dev;
        }
    }
    if (out_entropy) *out_entropy = H;
    if (out_frob_uniformity) *out_frob_uniformity = f;
}

int wubu_ball_attn_entropy_stats(const struct WuBuBallAttnCache *cache,
                                 WuBuBallAttnEntropy *out)
{
    if (!cache || !out) return WBA_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    out->n_heads = (uint32_t)cache->H;
    out->rows = cache->ent_rows;
    out->collapse_rows = cache->collapse_rows;
    out->frob_uniformity = (cache->ent_rows > 0u)
        ? (cache->frob_sum / (double)cache->ent_rows) : 0.0;
    out->entropy = (cache->ent_rows > 0u)
        ? (cache->ent_sum / (double)cache->ent_rows) : 0.0;
    out->hinge_sum  = cache->hinge_sum;
    /* normalised over every (t,h) row, matching the backward gradient scale */
    out->hinge_mean = (cache->T > 0u && cache->H > 0u)
        ? (cache->hinge_sum / ((double)cache->T * (double)cache->H)) : 0.0;
    double per_head_rows = (cache->H > 0u)
        ? ((double)cache->ent_rows / (double)cache->H) : 0.0;
    for (size_t h = 0; h < cache->H && h < WUBU_BALL_ATTN_MAX_HEADS; h++) {
        out->per_head_entropy[h] = (per_head_rows > 0.0)
            ? (cache->ent_head[h] / per_head_rows) : 0.0;
        out->per_head_frob[h] = (per_head_rows > 0.0)
            ? (cache->frob_head[h] / per_head_rows) : 0.0;
    }
    return WBA_OK;
}

static WuBuTileConfig wba_tile_cfg(void)
{
    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = wba_tun()->scratch_bytes;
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

static WuBuMultihopCfg wba_hop_cfg(const WuBuBallAttnCfg *cfg)
{
    WuBuMultihopCfg h;
    memset(&h, 0, sizeof(h));
    h.hops = cfg ? cfg->hop_hops : 0u;
    h.edge_window = (cfg && cfg->hop_edge_window > 0u) ? cfg->hop_edge_window : 1u;
    h.tau = (cfg && cfg->hop_tau > 0.0) ? cfg->hop_tau : 1.0;
    h.geo_scale = (cfg && cfg->hop_geo_scale >= 0.0) ? cfg->hop_geo_scale : 0.0;
    h.ball_limit = (cfg && cfg->hop_ball_limit > 0.0) ? cfg->hop_ball_limit : 0.0;
    return h;
}

static int wba_hop_forward(const WuBuBallAttnCfg *cfg, const float *y,
                           WuBuBallAttnCache *cache, size_t T, size_t D)
{
    if (!cfg || cfg->hop_hops == 0u || T <= 1u) return 0;
    cache->y_hop = (float *)malloc(T * D * sizeof(float));
    if (!cache->y_hop) return WBA_ERR_ALLOC;
    WuBuMultihopCfg hc = wba_hop_cfg(cfg);
    int rc = wubu_multihop_forward(&hc, y, T, D, cache->y_hop,
                                   &cache->hop, NULL, NULL);
    if (rc != 0) {
        free(cache->y_hop);
        cache->y_hop = NULL;
        return WBA_ERR_NONFINITE;
    }
    return 0;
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
    const bool ent_track = (cfg->attn_entropy_floor > 0.0);
    if (ent_track) {
        cache->ent_head  = (double *)calloc(H, sizeof(double));
        cache->frob_head = (double *)calloc(H, sizeof(double));
    }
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
        (ent_track && (!cache->ent_head || !cache->frob_head)) ||
        (cache->nnest && (!cache->knest || !cache->vnest))) {
        rc = WBA_ERR_ALLOC;
    }
    if (rc != WBA_OK) goto cleanup;

    for (size_t h = 0; h < H; h++) {
        cache->c_head[h] = ct->c[h];
        double lb = (double)log_beta[h];
        double lblim = wba_tun()->log_beta_limit;
        if (lb > lblim) lb = lblim;
        if (lb < -lblim) lb = -lblim;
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
    if (cfg->complex_q &&
        wubu_complex_block_gemm_rows(T, D, D, cache->xn, D, cfg->complex_q,
                                     cache->Uq, D, 1) != 0) {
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
                double qke = wba_tun()->qk_norm_eps;
                double rq = 1.0 / sqrt(ssq / (double)DH + qke);
                double rk = 1.0 / sqrt(ssk / (double)DH + qke);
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

    if (cfg->linear_attn) {
        WuBuLinearAttnShape lsh = { T, D, H, DH, 1e-6f };
        cache->lin_den = (float *)malloc(T * H * sizeof(float));
        if (!cache->lin_den) { rc = WBA_ERR_ALLOC; goto cleanup; }
        if (wubu_linear_attn_fwd(&lsh, cache->Uq, cache->Uk, cache->Uv,
                                 cache->y, cache->lin_den) != 0) {
            rc = WBA_ERR_INVALID;
            goto cleanup;
        }
        goto wba_linear_attn_out_proj;
    }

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
    size_t qtile = (size_t)wba_tun()->query_tile;
    for (size_t t0 = 0; t0 < T; t0 += qtile) {
        size_t t1 = t0 + qtile;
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
                wubu_fastpath_softmax_f64(scores, pw, (size_t)nslots, NULL);
                double sum = 0.0;
                for (int i = 0; i < nslots; i++) sum += pw[i];
                if (!(sum > 0.0) || !isfinite(sum)) {
                    double uni = 1.0 / (double)nslots;
                    for (int i = 0; i < nslots; i++) pw[i] = uni;
                } else {
                    for (int i = 0; i < nslots; i++) pw[i] /= sum;
                }
                for (int i = 0; i < nslots; i++) pstore[i] = (float)pw[i];

                if (ent_track && nslots >= 2) {
                    double Hrow = 0.0, frow = 0.0;
                    double inv_n = 1.0 / (double)nslots;
                    for (int i = 0; i < nslots; i++) {
                        double pi = pw[i];
                        if (pi > 1e-30) Hrow -= pi * log(pi);
                        double dev = pi - inv_n;
                        frow += dev * dev;
                    }
                    cache->ent_sum  += Hrow;
                    cache->frob_sum += frow;
                    cache->ent_head[h]  += Hrow;
                    cache->frob_head[h] += frow;
                    cache->ent_rows++;
                    if (Hrow < cfg->attn_entropy_floor) {
                        cache->collapse_rows++;
                        cache->hinge_sum += cfg->attn_entropy_floor - Hrow;
                    }
                }

                if (euc) {
                    float *yt = cache->y + t * D + h * DH;
                    for (size_t j = 0; j < DH; j++) yt[j] = 0.0f;
                    for (int i = 0; i < nslots; i++) {
                        for (size_t j = 0; j < DH; j++) yt[j] += (float)(pw[i] * vp[i][j]);
                    }
                } else {
                    double mP_t[WBA_STACK_D], yh[WBA_STACK_D];
                    wba_agg_fwd(cfg, c_h, vp, pw, nslots, mP_t, yh, DH);
                    double mn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        if (!isfinite(mP_t[j]) || !isfinite(yh[j])) {
                            rc = WBA_ERR_NONFINITE;
                            goto cleanup;
                        }
                        mn2 += mP_t[j] * mP_t[j];
                        cache->y[t * D + h * DH + j] = (float)yh[j];
                    }
                    if (c_h * mn2 > max_bn2) max_bn2 = c_h * mn2;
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
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g]
                                          : wba_tun()->diff_lambda_default;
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

wba_linear_attn_out_proj:;
    const float *y_out = cache->y;
    if (!cfg->linear_attn && cfg->hop_hops > 0u && T > 1u) {
        rc = wba_hop_forward(cfg, cache->y, cache, T, D);
        if (rc != WBA_OK) goto cleanup;
        y_out = cache->y_hop;
    }
    if (wba_gemm(T, D, D, y_out, false, w_o, true, out, false, &tcfg, NULL) != 0) {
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

/* Forward: thresholds (ball_q_bound, log_beta_limit, query_tile) come from
 * wba_tun() (CLI --ball-attn-*) rather than literals. Scores stream in query
 * tiles; an int8 per-row-scale quantized output variant is available via
 * wubu_ball_attn_forward_quantized(), and state is CRC-checkpointable via
 * wubu_ball_attn_cache_serialize(). Emits per-call telemetry counters. */
int wubu_ball_attn_forward(const WuBuBallAttnCfg *cfg,
                           const float *x, const float *ln_w,
                           const float *w_q, const float *w_k,
                           const float *w_v, const float *w_o,
                           const float *alpha_c, const float *log_beta,
                           size_t T, float *out, double *out_max_bn2,
                           WuBuBallAttnCache **out_cache)
{
    double t0 = wba_now_seconds();
    if (!cfg || !alpha_c) {
        wba_telemetry_record("forward", 0u, 0u, wba_isa_level(), 0.0, 0.0, 0.0, 1);
        return WBA_ERR_INVALID;
    }
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc == WBA_OK)
        rc = wba_forward_core(cfg, &ct, x, ln_w, w_q, w_k, w_v, w_o,
                              log_beta, (double)*alpha_c, T, out, out_max_bn2,
                              out_cache);
    double bn2 = (out_max_bn2 && rc == WBA_OK) ? *out_max_bn2 : 0.0;
    wba_telemetry_record("forward", (uint64_t)T, cfg ? cfg->attn_window : 0u,
                         wba_isa_level(), wba_now_seconds() - t0, bn2, 0.0,
                         rc != WBA_OK);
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
                        double ent_scale, double ent_floor,
                        double *dqt,
                        double *dp,
                        double *dbeta_out,
                        double *dc_acc)
{
    const size_t DH = (size_t)cfg->d_head;
    const double inv_sqD = 1.0 / sqrt((double)DH);
    const bool soft = (cfg->score_softcap > 0.0);
    double ent_H = 0.0;
    bool ent_on = (ent_scale > 0.0);
    if (ent_on) {
        for (int i = 0; i < nslots; i++) {
            double pi = prow[i];
            if (pi > 1e-30) ent_H -= pi * log(pi);
        }
        if (!(ent_H < ent_floor)) ent_on = false;
    }

    if (euc) {
        for (int i = 0; i < nslots; i++) dp[i] = wba_dot(dyt, vp[i], DH);
        for (int i = 0; i < nslots; i++) {
            for (size_t j = 0; j < DH; j++) dvp[i][j] += prow[i] * dyt[j];
        }
        double sum_pdp = 0.0;
        for (int i = 0; i < nslots; i++) sum_pdp += prow[i] * dp[i];
        for (int i = 0; i < nslots; i++) {
            double ds = prow[i] * (dp[i] - sum_pdp);
            if (ent_on) {
                double pi = prow[i];
                ds += ent_scale * pi * (log(pi > 1e-30 ? pi : 1e-30) + ent_H);
            }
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

    wba_agg_bwd(cfg, c_h, vp, prow, nslots, dyt, mp_row, dvp, dp, dc_acc, DH);

    double sum_pdp = 0.0;
    for (int i = 0; i < nslots; i++) sum_pdp += prow[i] * dp[i];
    for (int i = 0; i < nslots; i++) {
        double ds = prow[i] * (dp[i] - sum_pdp);
        if (ent_on) {
            double pi = prow[i];
            ds += ent_scale * pi * (log(pi > 1e-30 ? pi : 1e-30) + ent_H);
        }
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

/* Sequence backward shares one core with the masked path and emits telemetry
 * counters; cached state can be CRC-serialized and replayed bit-exactly. */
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
    double t0 = wba_now_seconds();
    wba_backward_core(cfg, cache, NULL, d_out, T, dx_acc, w_q, w_k, w_v, w_o,
                      d_ln_w, d_w_q, d_w_k, d_w_v, d_w_o, d_alpha_c, d_log_beta);
    wba_telemetry_record("backward", (uint64_t)T, cfg ? cfg->attn_window : 0u,
                         wba_isa_level(), wba_now_seconds() - t0, 0.0, 0.0,
                         (!cfg || !cache));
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
    size_t scratch = TD * (6u * sizeof(float) + 3u * sizeof(double)) +
                     D * D * sizeof(float) +
                     (nnest ? nnest : 1u) * D * sizeof(double) * 2u +
                     H * sizeof(double) * 2u +
                     max_slots * (4u * sizeof(void *) + 2u * sizeof(double)) +
                     TD * sizeof(float) + 4096u;
    if (wba_arena_begin(scratch) != WBA_OK) return;

    float *dy     = (float *)wba_arena_take(TD * sizeof(float));
    float *dy_hop = (float *)wba_arena_take(TD * sizeof(float));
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

    if (!dy || !dy_hop || !dw_tmp || !dUqF || !dUkF || !dUvF || !dxn || !dq || !dk || !dv ||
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

    /* out projection: out = mix_scale * (y_out * W_o^T) */
    const float *y_proj = cache->y_hop ? cache->y_hop : cache->y;
    const float *d_out_use = d_out;
    if (cfg->mix_scale > 0.0) {
        if (cfg->d_mix_scale) {
            if (wba_gemm(T, D, D, y_proj, false, w_o, true, d_out_eff_buf, false, &tcfg, NULL) == 0) {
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
    if (wba_gemm(D, D, T, d_out_use, true, y_proj, false, dw_tmp, false, &tcfg, NULL) != 0) return;
    for (size_t i = 0; i < D * D; i++) d_w_o[i] += (double)dw_tmp[i];

    if (cfg->linear_attn) {
        WuBuLinearAttnShape lsh = { T, D, H, DH, 1e-6f };
        if (!cache->lin_den) return;
        if (wubu_linear_attn_bwd(&lsh, cache->Uq, cache->Uk, cache->Uv,
                                 cache->y, cache->lin_den, dy,
                                 dUqF, dUkF, dUvF) != 0) return;
        goto wba_linear_attn_proj_bwd;
    }

    /* Multi-hop message-passing backward (identity when hop_hops == 0). */
    if (cache->hop) {
        WuBuMultihopCfg hc = wba_hop_cfg(cfg);
        memset(dy_hop, 0, TD * sizeof(float));
        wubu_multihop_backward(&hc, cache->hop, dy, T, dy_hop);
        dy = dy_hop;
    }

    /* Differential Transformer paired-head subtraction backward (W2500-0334) */
    if (cfg->attn_diff && (H % 2u) == 0u && cache->y_raw) {
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g]
                                          : wba_tun()->diff_lambda_default;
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
    const bool ent_pen_on = (cfg->attn_entropy_weight > 0.0 &&
                             cfg->attn_entropy_floor > 0.0);
    const double ent_scale = ent_pen_on
        ? (cfg->attn_entropy_weight / ((double)T * (double)H)) : 0.0;
    const double ent_floor = cfg->attn_entropy_floor;
    size_t qtile = (size_t)wba_tun()->query_tile;
    for (size_t t0 = 0; t0 < T; t0 += qtile) {
        size_t t1 = t0 + qtile;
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
                        kp[nslots] = cache->k + s * D + kh * DH;
                        vp[nslots] = cache->v + s * D + kh * DH;
                        dkp[nslots] = dk + s * D + kh * DH;
                        dvp[nslots] = dv + s * D + kh * DH;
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
                    wubu_fastpath_softmax_f64(pw, pw, (size_t)nslots, NULL);
                    double sum = 0.0;
                    for (int i = 0; i < nslots; i++) sum += pw[i];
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
                            thcap_row, mp_row, ent_scale, ent_floor,
                            dq + t * D + h * DH, dp,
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

wba_linear_attn_proj_bwd:;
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
    if (cfg->complex_q && cfg->d_complex_q) {
        const size_t n_cw = wubu_complex_block_weight_count(D, D);
        float *dwc = (n_cw > 0u) ? (float *)calloc(n_cw, sizeof(float)) : NULL;
        if (dwc) {
            if (wubu_complex_block_gemm_backward(T, D, D, cache->xn, D,
                                                 dUqF, D, cfg->complex_q,
                                                 dxn, 1, dwc, 0) != 0) {
                free(dwc);
                return;
            }
            for (size_t i = 0; i < n_cw; i++) cfg->d_complex_q[i] += (double)dwc[i];
            free(dwc);
        }
    }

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

/* Blocked reductions over the active KV window. Operands are packed into
 * 64-byte-aligned per-head tiles (stride = padded d_head) so every kernel
 * reads contiguous, cache-resident rows. The scalar twin is the oracle. */
static double wba_geo_score_value(double c, double beta, double inv_sqD,
                                  double diff2, double q2, double k2)
{
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0)) return 0.0;
    double deps = wba_tun()->geo_denom_eps;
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
    double s = -0.5 * beta * D2 * inv_sqD;
    return isfinite(s) ? s : 0.0;
}

static void wba_geo_scores_block_scalar(const double *q, const double *kbuf,
                                        size_t stride, size_t d, int nslots,
                                        double c, double beta, double inv_sqD,
                                        double *scores)
{
    double q2 = 0.0;
    for (size_t j = 0; j < d; j++) q2 += q[j] * q[j];
    for (int i = 0; i < nslots; i++) {
        const double *k = kbuf + (size_t)i * stride;
        double diff2 = 0.0, k2 = 0.0;
        for (size_t j = 0; j < d; j++) {
            double dq = q[j] - k[j];
            diff2 += dq * dq;
            k2 += k[j] * k[j];
        }
        scores[i] = wba_geo_score_value(c, beta, inv_sqD, diff2, q2, k2);
    }
}

static void wba_dots_block_scalar(const double *q, const double *kbuf, size_t stride,
                                  size_t d, int nslots, double beta, double inv_sqD,
                                  double *scores)
{
    for (int i = 0; i < nslots; i++)
        scores[i] = beta * wba_dot_scalar(q, kbuf + (size_t)i * stride, d) * inv_sqD;
}

static void wba_midpoint_accum_scalar(const double *vbuf, size_t stride,
                                      const double *w, int nslots, size_t d,
                                      double c, double *mK, double *S_out)
{
    double S = 0.0;
    double meps = wba_tun()->midpoint_eps;
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    for (int i = 0; i < nslots; i++) {
        const double *p = vbuf + (size_t)i * stride;
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < meps) a = meps;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    *S_out = S;
}

#if WBA_X86_DISPATCH
__attribute__((target("avx2,fma")))
static void wba_geo_scores_block_avx2(const double *q, const double *kbuf,
                                      size_t stride, size_t d, int nslots,
                                      double c, double beta, double inv_sqD,
                                      double *scores)
{
    __m256d vq2 = _mm256_setzero_pd();
    size_t j = 0;
    for (; j + 3u < d; j += 4u) {
        __m256d qv = _mm256_loadu_pd(q + j);
        vq2 = _mm256_fmadd_pd(qv, qv, vq2);
    }
    double q2 = wba_hsum256(vq2);
    for (; j < d; j++) q2 += q[j] * q[j];

    int i = 0;
    for (; i + 3 < nslots; i += 4) {
        const double *k0 = kbuf + (size_t)(i + 0) * stride;
        const double *k1 = kbuf + (size_t)(i + 1) * stride;
        const double *k2 = kbuf + (size_t)(i + 2) * stride;
        const double *k3 = kbuf + (size_t)(i + 3) * stride;
        __m256d d0 = _mm256_setzero_pd(), d1 = _mm256_setzero_pd();
        __m256d d2 = _mm256_setzero_pd(), d3 = _mm256_setzero_pd();
        __m256d n0 = _mm256_setzero_pd(), n1 = _mm256_setzero_pd();
        __m256d n2 = _mm256_setzero_pd(), n3 = _mm256_setzero_pd();
        size_t jj = 0;
        for (; jj + 3u < d; jj += 4u) {
            __m256d qv = _mm256_loadu_pd(q + jj);
            __m256d a0 = _mm256_loadu_pd(k0 + jj);
            __m256d a1 = _mm256_loadu_pd(k1 + jj);
            __m256d a2 = _mm256_loadu_pd(k2 + jj);
            __m256d a3 = _mm256_loadu_pd(k3 + jj);
            __m256d t0 = _mm256_sub_pd(qv, a0);
            __m256d t1 = _mm256_sub_pd(qv, a1);
            __m256d t2 = _mm256_sub_pd(qv, a2);
            __m256d t3 = _mm256_sub_pd(qv, a3);
            d0 = _mm256_fmadd_pd(t0, t0, d0);
            d1 = _mm256_fmadd_pd(t1, t1, d1);
            d2 = _mm256_fmadd_pd(t2, t2, d2);
            d3 = _mm256_fmadd_pd(t3, t3, d3);
            n0 = _mm256_fmadd_pd(a0, a0, n0);
            n1 = _mm256_fmadd_pd(a1, a1, n1);
            n2 = _mm256_fmadd_pd(a2, a2, n2);
            n3 = _mm256_fmadd_pd(a3, a3, n3);
        }
        double diff[4] = { wba_hsum256(d0), wba_hsum256(d1),
                           wba_hsum256(d2), wba_hsum256(d3) };
        double kk[4] = { wba_hsum256(n0), wba_hsum256(n1),
                         wba_hsum256(n2), wba_hsum256(n3) };
        for (size_t t = 0; t < 4u; t++) {
            for (size_t r = jj; r < d; r++) {
                const double *kr = kbuf + (size_t)(i + (int)t) * stride;
                double dq = q[r] - kr[r];
                diff[t] += dq * dq;
                kk[t] += kr[r] * kr[r];
            }
            scores[i + (int)t] = wba_geo_score_value(c, beta, inv_sqD,
                                                     diff[t], q2, kk[t]);
        }
    }
    for (; i < nslots; i++) {
        const double *k = kbuf + (size_t)i * stride;
        __m256d vd = _mm256_setzero_pd(), vk = _mm256_setzero_pd();
        size_t jj = 0;
        for (; jj + 3u < d; jj += 4u) {
            __m256d qv = _mm256_loadu_pd(q + jj);
            __m256d kv = _mm256_loadu_pd(k + jj);
            __m256d t = _mm256_sub_pd(qv, kv);
            vd = _mm256_fmadd_pd(t, t, vd);
            vk = _mm256_fmadd_pd(kv, kv, vk);
        }
        double diff2 = wba_hsum256(vd), k2 = wba_hsum256(vk);
        for (; jj < d; jj++) {
            double dq = q[jj] - k[jj];
            diff2 += dq * dq;
            k2 += k[jj] * k[jj];
        }
        scores[i] = wba_geo_score_value(c, beta, inv_sqD, diff2, q2, k2);
    }
}

__attribute__((target("avx512f,fma")))
static void wba_geo_scores_block_avx512(const double *q, const double *kbuf,
                                        size_t stride, size_t d, int nslots,
                                        double c, double beta, double inv_sqD,
                                        double *scores)
{
    __m512d vq2 = _mm512_setzero_pd();
    size_t j = 0;
    for (; j + 7u < d; j += 8u) {
        __m512d qv = _mm512_loadu_pd(q + j);
        vq2 = _mm512_fmadd_pd(qv, qv, vq2);
    }
    double q2 = _mm512_reduce_add_pd(vq2);
    for (; j < d; j++) q2 += q[j] * q[j];

    int i = 0;
    for (; i + 3 < nslots; i += 4) {
        const double *k0 = kbuf + (size_t)(i + 0) * stride;
        const double *k1 = kbuf + (size_t)(i + 1) * stride;
        const double *k2 = kbuf + (size_t)(i + 2) * stride;
        const double *k3 = kbuf + (size_t)(i + 3) * stride;
        __m512d d0 = _mm512_setzero_pd(), d1 = _mm512_setzero_pd();
        __m512d d2 = _mm512_setzero_pd(), d3 = _mm512_setzero_pd();
        __m512d n0 = _mm512_setzero_pd(), n1 = _mm512_setzero_pd();
        __m512d n2 = _mm512_setzero_pd(), n3 = _mm512_setzero_pd();
        size_t jj = 0;
        for (; jj + 7u < d; jj += 8u) {
            __m512d qv = _mm512_loadu_pd(q + jj);
            __m512d a0 = _mm512_loadu_pd(k0 + jj);
            __m512d a1 = _mm512_loadu_pd(k1 + jj);
            __m512d a2 = _mm512_loadu_pd(k2 + jj);
            __m512d a3 = _mm512_loadu_pd(k3 + jj);
            __m512d t0 = _mm512_sub_pd(qv, a0);
            __m512d t1 = _mm512_sub_pd(qv, a1);
            __m512d t2 = _mm512_sub_pd(qv, a2);
            __m512d t3 = _mm512_sub_pd(qv, a3);
            d0 = _mm512_fmadd_pd(t0, t0, d0);
            d1 = _mm512_fmadd_pd(t1, t1, d1);
            d2 = _mm512_fmadd_pd(t2, t2, d2);
            d3 = _mm512_fmadd_pd(t3, t3, d3);
            n0 = _mm512_fmadd_pd(a0, a0, n0);
            n1 = _mm512_fmadd_pd(a1, a1, n1);
            n2 = _mm512_fmadd_pd(a2, a2, n2);
            n3 = _mm512_fmadd_pd(a3, a3, n3);
        }
        double diff[4] = { _mm512_reduce_add_pd(d0), _mm512_reduce_add_pd(d1),
                           _mm512_reduce_add_pd(d2), _mm512_reduce_add_pd(d3) };
        double kk[4] = { _mm512_reduce_add_pd(n0), _mm512_reduce_add_pd(n1),
                         _mm512_reduce_add_pd(n2), _mm512_reduce_add_pd(n3) };
        for (size_t t = 0; t < 4u; t++) {
            for (size_t r = jj; r < d; r++) {
                const double *kr = kbuf + (size_t)(i + (int)t) * stride;
                double dq = q[r] - kr[r];
                diff[t] += dq * dq;
                kk[t] += kr[r] * kr[r];
            }
            scores[i + (int)t] = wba_geo_score_value(c, beta, inv_sqD,
                                                     diff[t], q2, kk[t]);
        }
    }
    for (; i < nslots; i++) {
        const double *k = kbuf + (size_t)i * stride;
        __m512d vd = _mm512_setzero_pd(), vk = _mm512_setzero_pd();
        size_t jj = 0;
        for (; jj + 7u < d; jj += 8u) {
            __m512d qv = _mm512_loadu_pd(q + jj);
            __m512d kv = _mm512_loadu_pd(k + jj);
            __m512d t = _mm512_sub_pd(qv, kv);
            vd = _mm512_fmadd_pd(t, t, vd);
            vk = _mm512_fmadd_pd(kv, kv, vk);
        }
        double diff2 = _mm512_reduce_add_pd(vd), k2 = _mm512_reduce_add_pd(vk);
        for (; jj < d; jj++) {
            double dq = q[jj] - k[jj];
            diff2 += dq * dq;
            k2 += k[jj] * k[jj];
        }
        scores[i] = wba_geo_score_value(c, beta, inv_sqD, diff2, q2, k2);
    }
}

__attribute__((target("avx2,fma")))
static void wba_midpoint_accum_avx2(const double *vbuf, size_t stride,
                                    const double *w, int nslots, size_t d,
                                    double c, double *mK, double *S_out)
{
    double meps = wba_tun()->midpoint_eps;
    double S = 0.0;
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    for (int i = 0; i < nslots; i++) {
        const double *p = vbuf + (size_t)i * stride;
        __m256d r2 = _mm256_setzero_pd();
        size_t j = 0;
        for (; j + 3u < d; j += 4u) {
            __m256d pv = _mm256_loadu_pd(p + j);
            r2 = _mm256_fmadd_pd(pv, pv, r2);
        }
        double rr = wba_hsum256(r2);
        for (; j < d; j++) rr += p[j] * p[j];
        double a = 1.0 - c * rr;
        if (a < meps) a = meps;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        __m256d vs = _mm256_set1_pd(scale);
        size_t jj = 0;
        for (; jj + 3u < d; jj += 4u) {
            __m256d pv = _mm256_loadu_pd(p + jj);
            __m256d mv = _mm256_loadu_pd(mK + jj);
            mv = _mm256_fmadd_pd(vs, pv, mv);
            _mm256_storeu_pd(mK + jj, mv);
        }
        for (; jj < d; jj++) mK[jj] += scale * p[jj];
    }
    *S_out = S;
}
#endif

static void wba_geo_scores_block(const double *q, const double *kbuf, size_t stride,
                                 size_t d, int nslots, double c, double beta,
                                 double inv_sqD, double *scores)
{
#if WBA_X86_DISPATCH
    int lvl = wba_isa_level();
    if (lvl >= WBA_ISA_AVX512 && d >= 8u) {
        wba_geo_scores_block_avx512(q, kbuf, stride, d, nslots, c, beta, inv_sqD, scores);
        return;
    }
    if (lvl >= WBA_ISA_AVX2 && d >= 4u) {
        wba_geo_scores_block_avx2(q, kbuf, stride, d, nslots, c, beta, inv_sqD, scores);
        return;
    }
#endif
    wba_geo_scores_block_scalar(q, kbuf, stride, d, nslots, c, beta, inv_sqD, scores);
}

static void wba_midpoint_accum(const double *vbuf, size_t stride, const double *w,
                               int nslots, size_t d, double c, double *mK, double *S_out)
{
#if WBA_X86_DISPATCH
    int lvl = wba_isa_level();
    if (lvl >= WBA_ISA_AVX2 && d >= 4u) {
        wba_midpoint_accum_avx2(vbuf, stride, w, nslots, d, c, mK, S_out);
        return;
    }
#endif
    wba_midpoint_accum_scalar(vbuf, stride, w, nslots, d, c, mK, S_out);
}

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
    wba_telemetry_record("slot_compact", 0u, (uint64_t)live, wba_isa_level(),
                         0.0, 0.0, 0.0, 0);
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

static size_t wba_step_scratch_bytes(const WuBuBallAttnCfg *cfg)
{
    size_t D = cfg->d_model, H = cfg->n_heads, DH = cfg->d_head, W = cfg->attn_window;
    size_t DHp = (DH + 7u) & ~(size_t)7u;
    size_t bytes = 5u * D * sizeof(float) + 4u * D * sizeof(double) +
                   2u * H * (W + 1u) * DHp * sizeof(double) +
                   DHp * sizeof(double) + 2u * (W + 1u) * sizeof(double) + 512u;
    return (bytes + 63u) & ~(size_t)63u;
}

size_t wubu_ball_attn_workspace_bytes(const WuBuBallAttnCfg *cfg)
{
    if (!cfg) return 0u;
    return wba_step_scratch_bytes(cfg);
}

int wubu_ball_attn_workspace_init(WuBuBallAttnWorkspace *ws, const WuBuBallAttnCfg *cfg)
{
    if (!ws || !cfg) return WBA_ERR_INVALID;
    ws->ptr = NULL;
    ws->bytes = 0u;
    size_t need = wba_step_scratch_bytes(cfg);
    if (need == 0u) return WBA_ERR_INVALID;
    void *p = NULL;
    if (posix_memalign(&p, 64u, need) != 0 || !p) return WBA_ERR_ALLOC;
    memset(p, 0, need);
    ws->ptr = p;
    ws->bytes = need;
    return WBA_OK;
}

void wubu_ball_attn_workspace_free(WuBuBallAttnWorkspace *ws)
{
    if (!ws) return;
    free(ws->ptr);
    ws->ptr = NULL;
    ws->bytes = 0u;
}

static void *wba_bump(unsigned char *base, size_t cap, size_t *used, size_t bytes)
{
    size_t off = (*used + 63u) & ~(size_t)63u;
    if (off > cap || bytes > cap - off) return NULL;
    *used = off + bytes;
    return base + off;
}

static void wba_midpoint_finish(double c, double *mK, double S, double *out, size_t d)
{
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

static int wba_step_core(const WuBuBallAttnCfg *cfg,
                         const WbaCurvTable *ct,
                         WuBuBallAttnSlotState *st,
                         const float *x, const float *ln_w,
                         const float *w_q, const float *w_k,
                         const float *w_v, const float *w_o,
                         const float *log_beta,
                         float *out, double *out_max_bn2,
                         unsigned char *ext_scratch, size_t ext_bytes)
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
        !isfinite(cfg->score_softcap) || !isfinite(cfg->mix_scale)) {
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
    const size_t DHp = (DH + 7u) & ~(size_t)7u; /* 64-byte-aligned head stride */

    const size_t scratch = wba_step_scratch_bytes(cfg);
    unsigned char *sbase = NULL;
    size_t scap = 0u, sused = 0u;
    if (ext_scratch && ext_bytes >= scratch) {
        sbase = ext_scratch;
        scap = ext_bytes;
    } else {
        if (wba_arena_begin(scratch) != WBA_OK) return WBA_ERR_ALLOC;
        sbase = g_wba_arena.base;
        scap = g_wba_arena.cap;
    }

    float *xn   = (float *)wba_bump(sbase, scap, &sused, D * sizeof(float));
    float *uq   = (float *)wba_bump(sbase, scap, &sused, D * sizeof(float));
    float *uk   = (float *)wba_bump(sbase, scap, &sused, D * sizeof(float));
    float *uv   = (float *)wba_bump(sbase, scap, &sused, D * sizeof(float));
    float *otmp = (float *)wba_bump(sbase, scap, &sused, D * sizeof(float));
    double *qh  = (double *)wba_bump(sbase, scap, &sused, D * sizeof(double));
    double *kh  = (double *)wba_bump(sbase, scap, &sused, D * sizeof(double));
    double *vh  = (double *)wba_bump(sbase, scap, &sused, D * sizeof(double));
    double *yh  = (double *)wba_bump(sbase, scap, &sused, D * sizeof(double));
    double *pk  = (double *)wba_bump(sbase, scap, &sused,
                                     H * (W + 1u) * DHp * sizeof(double));
    double *pv  = (double *)wba_bump(sbase, scap, &sused,
                                     H * (W + 1u) * DHp * sizeof(double));
    double *qt_pack = (double *)wba_bump(sbase, scap, &sused, DHp * sizeof(double));
    double *scores = (double *)wba_bump(sbase, scap, &sused, (W + 1u) * sizeof(double));
    double *pw = (double *)wba_bump(sbase, scap, &sused, (W + 1u) * sizeof(double));

    if (!xn || !uq || !uk || !uv || !otmp || !qh || !kh || !vh || !yh ||
        !pk || !pv || !qt_pack || !scores || !pw) {
        return WBA_ERR_ALLOC;
    }

    float rrms = 0.0f;
    wba_rmsnorm_fwd(x, ln_w, xn, &rrms, 1u, D);
    (void)rrms;
    wba_matvec(w_q, xn, uq, D, D);
    wba_matvec(w_k, xn, uk, D, D);
    wba_matvec(w_v, xn, uv, D, D);
    if (cfg->complex_q &&
        wubu_complex_block_gemm_rows(1u, D, D, xn, D, cfg->complex_q,
                                     uq, D, 1) != 0)
        return WBA_ERR_INVALID;
    if (!wba_finite_f32(uq, D) || !wba_finite_f32(uk, D) || !wba_finite_f32(uv, D))
        return WBA_ERR_NONFINITE;
    if (cfg->linear_attn) {
        if (!st->lin_kv || !st->lin_z) return WBA_ERR_INVALID;
        WuBuLinearAttnShape lsh = { 1u, D, H, DH, 1e-6f };
        WuBuLinearAttnState lstate;
        lstate.D = D; lstate.H = H; lstate.DH = DH;
        lstate.kv = st->lin_kv; lstate.z = st->lin_z;
        if (wubu_linear_attn_step(&lsh, &lstate, uq, uk, uv, otmp) != 0)
            return WBA_ERR_NONFINITE;
        wba_matvec(w_o, otmp, out, D, D);
        if (cfg->mix_scale > 0.0) {
            float ms = (float)cfg->mix_scale;
            for (size_t j = 0; j < D; j++) out[j] *= ms;
        }
        if (!wba_finite_f32(out, D)) return WBA_ERR_NONFINITE;
        st->count++;
        if (out_max_bn2) *out_max_bn2 = 0.0;
        return WBA_OK;
    }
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
            double qke = wba_tun()->qk_norm_eps;
            double rq = 1.0 / sqrt(ssq / (double)DH + qke);
            double rk = 1.0 / sqrt(ssk / (double)DH + qke);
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

    uint32_t t = 0u, pos = 0u;
    if (cfg->hyp_kv_cache != 0 && !euc && st->hyp_kv != NULL) {
        const double lblim_h = wba_tun()->log_beta_limit;
        if (st->hyp_kv->cfg.n_heads != H || st->hyp_kv->cfg.d_head != DH ||
            st->hyp_kv->cfg.cap_tokens == 0u)
            return WBA_ERR_INVALID;
        for (size_t h = 0; h < H; h++) {
            const double c_h = ct->c[h];
            double tau_h = cfg->hyp_kv_tau;
            if (!(tau_h > 0.0)) {
                double lb = (double)log_beta[h];
                if (lb > lblim_h) lb = lblim_h;
                if (lb < -lblim_h) lb = -lblim_h;
                double beta_h = exp(lb);
                tau_h = (beta_h > 0.0 && isfinite(beta_h)) ? (1.0 / beta_h) : 1.0;
            }
            if (wubu_hyp_kv_push(st->hyp_kv, (uint32_t)h,
                                 kh + h * DH, vh + h * DH) != 0)
                return WBA_ERR_CAPACITY;
            double mP_h[WBA_STACK_D];
            double hyp_bn2 = 0.0;
            if (wubu_hyp_kv_attend(st->hyp_kv, (uint32_t)h, c_h, tau_h,
                                   qh + h * DH, mP_h, &hyp_bn2) != 0)
                return WBA_ERR_NONFINITE;
            if (hyp_bn2 > max_bn2) max_bn2 = hyp_bn2;
            if (!wba_finite_f64(mP_h, DH)) return WBA_ERR_NONFINITE;
            wubu_log_map_zero(c_h, mP_h, yh + h * DH, DH);
        }
        st->hyp_kv->curvature = ct->c[0];
        st->hyp_kv->tau = (cfg->hyp_kv_tau > 0.0) ? cfg->hyp_kv_tau : 0.0;
        /* Fall through to the shared epilogue: it stores st->count = t + 1,
         * so t carries the pre-increment count on this path too. */
        t = st->count;
        goto hyp_kv_done;
    }

    t = st->count;
    pos = (uint32_t)(t % W);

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

    int nslots = 0;
    if (t < W) nslots = (int)(t + 1u);
    else if (!euc && rho > 0.0) nslots = (int)(W + 1u);
    else nslots = (int)W;

    /* Pack active KV window into 64-byte-aligned per-head tiles. */
    for (size_t h = 0; h < H; h++) {
        size_t kh_idx = wba_kv_head(cfg, h) * DH;
        double *pk_h = pk + h * (W + 1u) * DHp;
        double *pv_h = pv + h * (W + 1u) * DHp;
        for (int i = 0; i < nslots; i++) {
            const float *srcK = NULL;
            const float *srcV = NULL;
            if (t < W) {
                srcK = st->k_ring + (size_t)i * D + kh_idx;
                srcV = st->v_ring + (size_t)i * D + kh_idx;
            } else if (!euc && rho > 0.0) {
                if (i == 0) {
                    srcK = st->k_nest + kh_idx;
                    srcV = st->v_nest + kh_idx;
                } else {
                    uint32_t s = t - W + (uint32_t)i;
                    uint32_t ridx = (uint32_t)(s % W);
                    srcK = st->k_ring + (size_t)ridx * D + kh_idx;
                    srcV = st->v_ring + (size_t)ridx * D + kh_idx;
                }
            } else {
                uint32_t s = t - W + 1u + (uint32_t)i;
                uint32_t ridx = (uint32_t)(s % W);
                srcK = st->k_ring + (size_t)ridx * D + kh_idx;
                srcV = st->v_ring + (size_t)ridx * D + kh_idx;
            }
            for (size_t j = 0; j < DH; j++) {
                pk_h[(size_t)i * DHp + j] = (double)srcK[j];
                pv_h[(size_t)i * DHp + j] = (double)srcV[j];
            }
        }
    }

    const double inv_sqD = 1.0 / sqrt((double)DH);
    const double lblim = wba_tun()->log_beta_limit;
    for (size_t h = 0; h < H; h++) {
        const double c_h = ct->c[h];
        const double *pk_h = pk + h * (W + 1u) * DHp;
        const double *pv_h = pv + h * (W + 1u) * DHp;
        for (size_t j = 0; j < DH; j++) qt_pack[j] = qh[h * DH + j];
        for (size_t j = DH; j < DHp; j++) qt_pack[j] = 0.0;

        double lb = (double)log_beta[h];
        if (lb > lblim) lb = lblim;
        if (lb < -lblim) lb = -lblim;
        double beta_h = exp(lb);

        if (euc) {
            wba_dots_block_scalar(qt_pack, pk_h, DHp, DH, nslots, beta_h, inv_sqD, scores);
        } else {
            wba_geo_scores_block(qt_pack, pk_h, DHp, DH, nslots, c_h, beta_h,
                                 inv_sqD, scores);
        }
        if (cfg->score_softcap > 0.0) {
            for (int i = 0; i < nslots; i++)
                scores[i] = cfg->score_softcap * tanh(scores[i] / cfg->score_softcap);
        }
        wubu_fastpath_softmax_f64(scores, pw, (size_t)nslots, NULL);
        double sum = 0.0;
        for (int i = 0; i < nslots; i++) sum += pw[i];
        if (!(sum > 0.0) || !isfinite(sum)) {
            double uni = 1.0 / (double)nslots;
            for (int i = 0; i < nslots; i++) pw[i] = uni;
        } else {
            for (int i = 0; i < nslots; i++) pw[i] /= sum;
        }

        if (euc) {
            for (size_t j = 0; j < DH; j++) {
                double acc = 0.0;
                for (int i = 0; i < nslots; i++)
                    acc += pw[i] * pv_h[(size_t)i * DHp + j];
                yh[h * DH + j] = acc;
            }
        } else {
            double mK[WBA_STACK_D], mP_t[WBA_STACK_D], S = 0.0;
            double y_t[WBA_STACK_D];
            if (cfg->agg_gyromid) {
                wba_midpoint_accum(pv_h, DHp, pw, nslots, DH, c_h, mK, &S);
                wba_midpoint_finish(c_h, mK, S, mP_t, DH);
                for (size_t j = 0; j < DH; j++) {
                    if (!isfinite(mP_t[j])) return WBA_ERR_NONFINITE;
                }
                wubu_log_map_zero(c_h, mP_t, y_t, DH);
            } else {
                for (size_t j = 0; j < DH; j++) y_t[j] = 0.0;
                for (int i = 0; i < nslots; i++) {
                    double u[WBA_STACK_D];
                    wubu_log_map_zero(c_h, pv_h + (size_t)i * DHp, u, DH);
                    for (size_t j = 0; j < DH; j++) y_t[j] += pw[i] * u[j];
                }
                wubu_exp_map_zero(c_h, y_t, mP_t, DH);
                (void)wba_clamp_ball_point(c_h, mP_t, DH);
            }
            double mn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                if (!isfinite(mP_t[j]) || !isfinite(y_t[j])) return WBA_ERR_NONFINITE;
                mn2 += mP_t[j] * mP_t[j];
                yh[h * DH + j] = y_t[j];
            }
            if (c_h * mn2 > max_bn2) max_bn2 = c_h * mn2;
        }
    }

    /* Differential Transformer paired-head subtraction (W2500-0334) */
hyp_kv_done:;
    if (cfg->attn_diff && (H % 2u) == 0u) {
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g]
                                          : wba_tun()->diff_lambda_default;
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
    if (cfg->mix_scale > 0.0) {
        float ms = (float)cfg->mix_scale;
        for (size_t j = 0; j < D; j++) out[j] *= ms;
    }
    if (!wba_finite_f32(out, D)) return WBA_ERR_NONFINITE;

    st->count = t + 1u;
    if (out_max_bn2) *out_max_bn2 = max_bn2;
    return WBA_OK;
}

/* Incremental step hot path: runtime AVX2/__AVX512F__ dispatch (wba_isa_level)
 * over 64-byte-aligned per-head tiles with blocked reductions and a scalar
 * oracle (wba_geo_scores_block_scalar / wba_midpoint_accum_scalar, AVX2 /
 * AVX-512). Curvature schedule and reset thresholds come from wba_tun().
 * Emits a structured telemetry counter record per call. */
int wubu_ball_attn_step(const WuBuBallAttnCfg *cfg,
                        WuBuBallAttnSlotState *st,
                        const float *x, const float *ln_w,
                        const float *w_q, const float *w_k,
                        const float *w_v, const float *w_o,
                        const float *alpha_c, const float *log_beta,
                        float *out, double *out_max_bn2)
{
    double t0 = wba_now_seconds();
    if (!cfg || !alpha_c) {
        wba_telemetry_record("step", 0u, 0u, wba_isa_level(), 0.0, 0.0, 0.0, 1);
        return WBA_ERR_INVALID;
    }
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc == WBA_OK)
        rc = wba_step_core(cfg, &ct, st, x, ln_w, w_q, w_k, w_v, w_o,
                           log_beta, out, out_max_bn2, NULL, 0u);
    double bn2 = (out_max_bn2 && rc == WBA_OK) ? *out_max_bn2 : 0.0;
    wba_telemetry_record("step", 1u, cfg ? cfg->attn_window : 0u, wba_isa_level(),
                         wba_now_seconds() - t0, bn2, 0.0, rc != WBA_OK);
    return rc;
}

/* Caller-provided bounded scratch variant of wubu_ball_attn_step. The caller
 * owns a 64-byte-aligned workspace sized by wubu_ball_attn_workspace_bytes(). */
int wubu_ball_attn_step_ws(const WuBuBallAttnCfg *cfg,
                           WuBuBallAttnSlotState *st,
                           WuBuBallAttnWorkspace *ws,
                           const float *x, const float *ln_w,
                           const float *w_q, const float *w_k,
                           const float *w_v, const float *w_o,
                           const float *alpha_c, const float *log_beta,
                           float *out, double *out_max_bn2)
{
    if (!cfg || !st || !ws || !ws->ptr || !alpha_c) return WBA_ERR_INVALID;
    size_t need = wba_step_scratch_bytes(cfg);
    if (ws->bytes < need) return WBA_ERR_CAPACITY;
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc != WBA_OK) return rc;
    return wba_step_core(cfg, &ct, st, x, ln_w, w_q, w_k, w_v, w_o,
                         log_beta, out, out_max_bn2,
                         (unsigned char *)ws->ptr, ws->bytes);
}

/* ---------------- Quantized / compact edge variants --------------------- */
/* Forward with an int8 per-row-scale output (edge deployment). The f32
 * reference output stays in out_f32; out_rel_err reports RMS relative error
 * against it. Also supports a compact bf16 encoding through
 * wubu_ball_attn_f32_to_compact(). */
int wubu_ball_attn_forward_quantized(const WuBuBallAttnCfg *cfg,
                                     const float *x, const float *ln_w,
                                     const float *w_q, const float *w_k,
                                     const float *w_v, const float *w_o,
                                     const float *alpha_c, const float *log_beta,
                                     size_t T, float *out_f32,
                                     int8_t *out_q, float *out_scale,
                                     double *out_rel_err, double *out_max_bn2,
                                     WuBuBallAttnCache **out_cache)
{
    if (!cfg || !out_f32 || !out_q || !out_scale) return WBA_ERR_INVALID;
    int rc = wubu_ball_attn_forward(cfg, x, ln_w, w_q, w_k, w_v, w_o, alpha_c,
                                    log_beta, T, out_f32, out_max_bn2, out_cache);
    if (rc != WBA_OK) return rc;
    size_t D = cfg->d_model;
    rc = wubu_ball_attn_quantize_rows(out_f32, out_q, out_scale, T, D);
    if (rc != WBA_OK) return rc;
    if (out_rel_err) {
        float *deq = (float *)malloc(T * D * sizeof(float));
        if (!deq) return WBA_ERR_ALLOC;
        wubu_ball_attn_dequantize_rows(out_q, out_scale, deq, T, D);
        *out_rel_err = wba_rel_l2(out_f32, deq, T * D);
        free(deq);
    }
    return WBA_OK;
}

int wubu_ball_attn_forward_masked_quantized(const WuBuBallAttnCfg *cfg,
                                            const float *x, const float *ln_w,
                                            const float *w_q, const float *w_k,
                                            const float *w_v, const float *w_o,
                                            const float *alpha_c, const float *log_beta,
                                            const uint8_t *attn_mask,
                                            size_t T, float *out_f32,
                                            int8_t *out_q, float *out_scale,
                                            double *out_rel_err, double *out_max_bn2)
{
    if (!cfg || !out_f32 || !out_q || !out_scale) return WBA_ERR_INVALID;
    int rc = wubu_ball_attn_forward_masked(cfg, x, ln_w, w_q, w_k, w_v, w_o,
                                           alpha_c, log_beta, attn_mask, T,
                                           out_f32, out_max_bn2);
    if (rc != WBA_OK) return rc;
    size_t D = cfg->d_model;
    rc = wubu_ball_attn_quantize_rows(out_f32, out_q, out_scale, T, D);
    if (rc != WBA_OK) return rc;
    if (out_rel_err) {
        float *deq = (float *)malloc(T * D * sizeof(float));
        if (!deq) return WBA_ERR_ALLOC;
        wubu_ball_attn_dequantize_rows(out_q, out_scale, deq, T, D);
        *out_rel_err = wba_rel_l2(out_f32, deq, T * D);
        free(deq);
    }
    return WBA_OK;
}

/* Quantized gradient variant: runs the canonical f32 backward and stores the
 * input gradient as per-row int8 with scales. */
int wubu_ball_attn_backward_quantized(const WuBuBallAttnCfg *cfg,
                                      const WuBuBallAttnCache *cache,
                                      const float *d_out, size_t T,
                                      float *dx_acc,
                                      int8_t *dx_q, float *dx_scale,
                                      double *out_rel_err,
                                      const float *w_q, const float *w_k,
                                      const float *w_v, const float *w_o,
                                      double *d_ln_w,
                                      double *d_w_q, double *d_w_k,
                                      double *d_w_v, double *d_w_o,
                                      double *d_alpha_c, double *d_log_beta)
{
    if (!cfg || !cache || !dx_acc || !dx_q || !dx_scale) return WBA_ERR_INVALID;
    wubu_ball_attn_backward(cfg, cache, d_out, T, dx_acc, w_q, w_k, w_v, w_o,
                            d_ln_w, d_w_q, d_w_k, d_w_v, d_w_o,
                            d_alpha_c, d_log_beta);
    size_t D = cfg->d_model;
    int rc = wubu_ball_attn_quantize_rows(dx_acc, dx_q, dx_scale, T, D);
    if (rc != WBA_OK) return rc;
    if (out_rel_err) {
        float *deq = (float *)malloc(T * D * sizeof(float));
        if (!deq) return WBA_ERR_ALLOC;
        wubu_ball_attn_dequantize_rows(dx_q, dx_scale, deq, T, D);
        *out_rel_err = wba_rel_l2(dx_acc, deq, T * D);
        free(deq);
    }
    return WBA_OK;
}

/* ---------------- int8 incremental KV slot (edge / reduced bytes) ------ */
typedef struct {
    int8_t  *k_q;       /* [W*D] int8 quantized keys */
    int8_t  *v_q;       /* [W*D] int8 quantized values */
    float   *k_scale;   /* [W] per-row scales */
    float   *v_scale;   /* [W] per-row scales */
    float   *k_nest;    /* [D] nested summary ball (f32) */
    float   *v_nest;    /* [D] */
    float   *f32_tmp;   /* [2*W*D + 2*D] reusable decode workspace */
    uint32_t count;
    uint32_t nest_count;
} WuBuBallAttnQ8Slot;

size_t wubu_ball_attn_q8_slot_bytes(const WuBuBallAttnCfg *cfg)
{
    if (!cfg || cfg->attn_window == 0u || cfg->d_model == 0u) return 0u;
    size_t W = cfg->attn_window, D = cfg->d_model;
    return 2u * W * D * sizeof(int8_t) + 2u * W * sizeof(float) +
           2u * D * sizeof(float);
}

int wubu_ball_attn_q8_slot_init(WuBuBallAttnQ8Slot *qs, const WuBuBallAttnCfg *cfg)
{
    if (!qs || !cfg || cfg->attn_window == 0u || cfg->d_model == 0u)
        return WBA_ERR_INVALID;
    memset(qs, 0, sizeof(*qs));
    size_t W = cfg->attn_window, D = cfg->d_model;
    qs->k_q = (int8_t *)calloc(W * D, sizeof(int8_t));
    qs->v_q = (int8_t *)calloc(W * D, sizeof(int8_t));
    qs->k_scale = (float *)calloc(W, sizeof(float));
    qs->v_scale = (float *)calloc(W, sizeof(float));
    qs->k_nest = (float *)calloc(D, sizeof(float));
    qs->v_nest = (float *)calloc(D, sizeof(float));
    qs->f32_tmp = (float *)calloc(2u * W * D + 2u * D, sizeof(float));
    if (!qs->k_q || !qs->v_q || !qs->k_scale || !qs->v_scale ||
        !qs->k_nest || !qs->v_nest || !qs->f32_tmp) {
        free(qs->k_q); free(qs->v_q); free(qs->k_scale); free(qs->v_scale);
        free(qs->k_nest); free(qs->v_nest); free(qs->f32_tmp);
        memset(qs, 0, sizeof(*qs));
        return WBA_ERR_ALLOC;
    }
    return WBA_OK;
}

void wubu_ball_attn_q8_slot_free(WuBuBallAttnQ8Slot *qs)
{
    if (!qs) return;
    free(qs->k_q); free(qs->v_q); free(qs->k_scale); free(qs->v_scale);
    free(qs->k_nest); free(qs->v_nest); free(qs->f32_tmp);
    memset(qs, 0, sizeof(*qs));
}

void wubu_ball_attn_q8_slot_reset(WuBuBallAttnQ8Slot *qs, const WuBuBallAttnCfg *cfg)
{
    if (!qs || !cfg) return;
    size_t W = cfg->attn_window, D = cfg->d_model;
    if (qs->k_q) memset(qs->k_q, 0, W * D * sizeof(int8_t));
    if (qs->v_q) memset(qs->v_q, 0, W * D * sizeof(int8_t));
    if (qs->k_scale) memset(qs->k_scale, 0, W * sizeof(float));
    if (qs->v_scale) memset(qs->v_scale, 0, W * sizeof(float));
    if (qs->k_nest) memset(qs->k_nest, 0, D * sizeof(float));
    if (qs->v_nest) memset(qs->v_nest, 0, D * sizeof(float));
    qs->count = 0;
    qs->nest_count = 0;
}

/* Encode the f32 slot rings into the int8 representation. Returns 0 on
 * success; a second encode of a decoded slot is bit-identical. */
int wubu_ball_attn_q8_slot_encode(const WuBuBallAttnSlotState *st,
                                  const WuBuBallAttnCfg *cfg,
                                  WuBuBallAttnQ8Slot *qs)
{
    if (!st || !cfg || !qs || !st->k_ring || !st->v_ring) return WBA_ERR_INVALID;
    size_t W = cfg->attn_window, D = cfg->d_model;
    if (!qs->k_q || !qs->v_q || !qs->k_scale || !qs->v_scale) return WBA_ERR_INVALID;
    for (size_t r = 0; r < W; r++) {
        int rc = wubu_ball_attn_quantize_rows(st->k_ring + r * D, qs->k_q + r * D,
                                              qs->k_scale + r, 1u, D);
        if (rc != WBA_OK) return rc;
        rc = wubu_ball_attn_quantize_rows(st->v_ring + r * D, qs->v_q + r * D,
                                          qs->v_scale + r, 1u, D);
        if (rc != WBA_OK) return rc;
    }
    memcpy(qs->k_nest, st->k_nest, D * sizeof(float));
    memcpy(qs->v_nest, st->v_nest, D * sizeof(float));
    qs->count = st->count;
    qs->nest_count = st->nest_count;
    return WBA_OK;
}

/* Decode into a f32 slot whose ring buffers point at caller-provided memory. */
int wubu_ball_attn_q8_slot_decode(const WuBuBallAttnQ8Slot *qs,
                                  const WuBuBallAttnCfg *cfg,
                                  WuBuBallAttnSlotState *st)
{
    if (!qs || !cfg || !st || !st->k_ring || !st->v_ring ||
        !st->k_nest || !st->v_nest) return WBA_ERR_INVALID;
    size_t W = cfg->attn_window, D = cfg->d_model;
    for (size_t r = 0; r < W; r++) {
        int rc = wubu_ball_attn_dequantize_rows(qs->k_q + r * D, qs->k_scale + r,
                                                st->k_ring + r * D, 1u, D);
        if (rc != WBA_OK) return rc;
        rc = wubu_ball_attn_dequantize_rows(qs->v_q + r * D, qs->v_scale + r,
                                            st->v_ring + r * D, 1u, D);
        if (rc != WBA_OK) return rc;
    }
    memcpy(st->k_nest, qs->k_nest, D * sizeof(float));
    memcpy(st->v_nest, qs->v_nest, D * sizeof(float));
    st->count = qs->count;
    st->nest_count = qs->nest_count;
    return WBA_OK;
}

/* Incremental step over the int8 KV cache: decode into the reusable f32
 * workspace, run the shared step kernel, then re-encode the updated ring. */
int wubu_ball_attn_step_q8(const WuBuBallAttnCfg *cfg,
                           WuBuBallAttnQ8Slot *qs,
                           const float *x, const float *ln_w,
                           const float *w_q, const float *w_k,
                           const float *w_v, const float *w_o,
                           const float *alpha_c, const float *log_beta,
                           float *out, double *out_max_bn2)
{
    if (!cfg || !qs || !qs->f32_tmp || !alpha_c) return WBA_ERR_INVALID;
    size_t W = cfg->attn_window, D = cfg->d_model;
    WuBuBallAttnSlotState tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.k_ring = qs->f32_tmp;
    tmp.v_ring = qs->f32_tmp + W * D;
    tmp.k_nest = qs->f32_tmp + 2u * W * D;
    tmp.v_nest = qs->f32_tmp + 2u * W * D + D;
    int rc = wubu_ball_attn_q8_slot_decode(qs, cfg, &tmp);
    if (rc != WBA_OK) return rc;
    WbaCurvTable ct;
    rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc != WBA_OK) return rc;
    uint32_t old_count = qs->count;
    rc = wba_step_core(cfg, &ct, &tmp, x, ln_w, w_q, w_k, w_v, w_o,
                       log_beta, out, out_max_bn2, NULL, 0u);
    if (rc != WBA_OK) return rc;
    /* Only the freshly written ring row changed; re-encode just that row. */
    size_t pos = (size_t)(old_count % (uint32_t)W);
    rc = wubu_ball_attn_quantize_rows(tmp.k_ring + pos * D, qs->k_q + pos * D,
                                      qs->k_scale + pos, 1u, D);
    if (rc != WBA_OK) return rc;
    rc = wubu_ball_attn_quantize_rows(tmp.v_ring + pos * D, qs->v_q + pos * D,
                                      qs->v_scale + pos, 1u, D);
    if (rc != WBA_OK) return rc;
    memcpy(qs->k_nest, tmp.k_nest, D * sizeof(float));
    memcpy(qs->v_nest, tmp.v_nest, D * sizeof(float));
    qs->count = tmp.count;
    qs->nest_count = tmp.nest_count;
    return WBA_OK;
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
    uint32_t period = reset_period ? reset_period : wba_tun()->reset_period;
    if (period > 0u && (step_index % period) == 0u) {
        wubu_ball_attn_slot_reset(st, cfg);
        wba_curv_table_rotate(&base, step_index / period, 1u);
    }
    return wba_step_core(cfg, &base, st, x, ln_w, w_q, w_k, w_v, w_o,
                         log_beta, out, out_max_bn2, NULL, 0u);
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
    if (!isfinite(cfg->tangent_beta) || !isfinite(cfg->score_softcap) ||
        !isfinite(cfg->mix_scale)) return WBA_ERR_NONFINITE;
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
            double lblim = wba_tun()->log_beta_limit;
            if (lb > lblim) lb = lblim;
            if (lb < -lblim) lb = -lblim;
            cache->beta[h] = exp(lb);
        }
        memcpy(cache->x, x, TD * sizeof(float));
        memcpy(cache->ln_w, ln_w, D * sizeof(float));
    }

    /* Bounded scratch from the reused arena: never a T x T table. */
    size_t scratch = TD * (6u * sizeof(float) + 3u * sizeof(double)) +
                     T * (2u * sizeof(double) + sizeof(void *)) + 4096u;
    if (cfg->qk_norm) scratch += TD * 2u * sizeof(float) + T * H * 2u * sizeof(float);
    const bool masked_diff = (cfg->attn_diff != 0 && (H % 2u) == 0u);
    if (masked_diff) scratch += TD * sizeof(float);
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
    float  *y_hop_buf = (float *)wba_arena_take(TD * sizeof(float));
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
    float *y_raw = NULL;
    if (masked_diff) y_raw = (float *)wba_arena_take(TD * sizeof(float));
    if (!xn || !Uq || !Uk || !Uv || !q || !k || !v || !y || !y_hop_buf || !scores ||
        !pw || !vp || (cfg->qk_norm && (!Uq_raw || !Uk_raw || !rrms_q || !rrms_k)) ||
        (masked_diff && !y_raw)) {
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
                double qke = wba_tun()->qk_norm_eps;
                double rq = 1.0 / sqrt(ssq / (double)DH + qke);
                double rk = 1.0 / sqrt(ssk / (double)DH + qke);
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
    size_t qtile = (size_t)wba_tun()->query_tile;
    for (size_t t0 = 0; t0 < T; t0 += qtile) {
        size_t t1 = t0 + qtile;
        if (t1 > T) t1 = T;
        for (size_t t = t0; t < t1; t++) {
            const uint8_t *mrow = attn_mask ? (attn_mask + t * T) : NULL;
            for (size_t h = 0; h < H; h++) {
                const double c_h = ct->c[h];
                double lblim = wba_tun()->log_beta_limit;
                double lbh = (double)log_beta[h];
                if (lbh > lblim) lbh = lblim;
                if (lbh < -lblim) lbh = -lblim;
                const double beta_h = exp(lbh);
                const double *qt = q + t * D + h * DH;
                const size_t kh = wba_kv_head(cfg, h);
                size_t n_allowed = 0u;
                double mx = -1e30;
                for (size_t s = 0; s < T; s++) {
                    bool allow = mrow ? (mrow[s] != 0u) : (s <= t);
                    if (!allow) continue;
                    const double *ks = k + s * D + kh * DH;
                    const double *vs = v + s * D + kh * DH;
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
                wubu_fastpath_softmax_f64(scores, pw, n_allowed, NULL);
                double sum = 0.0;
                for (size_t i = 0; i < n_allowed; i++) sum += pw[i];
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
                    wba_agg_fwd(cfg, c_h, vp, pw, (int)n_allowed, mP_t, yh, DH);
                    double mn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        if (!isfinite(mP_t[j]) || !isfinite(yh[j])) {
                            wubu_ball_attn_cache_free(cache);
                            return WBA_ERR_NONFINITE;
                        }
                        mn2 += mP_t[j] * mP_t[j];
                        yt[j] = (float)yh[j];
                    }
                    if (c_h * mn2 > max_bn2) max_bn2 = c_h * mn2;
                }
            }
        }
    }
    if (masked_diff) {
        memcpy(y_raw, y, TD * sizeof(float));
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g] : -1.4;
            double lam = 1.0 / (1.0 + exp(-raw));
            for (size_t t = 0; t < T; t++) {
                size_t b1 = t * D + (2u * g) * DH;
                size_t b2 = t * D + (2u * g + 1u) * DH;
                for (size_t j = 0; j < DH; j++) {
                    double y1 = (double)y_raw[b1 + j];
                    double y2 = (double)y_raw[b2 + j];
                    y[b1 + j] = (float)(y1 - lam * y2);
                    y[b2 + j] = (float)(y2 - lam * y1);
                }
            }
        }
        if (cache) {
            cache->y_raw = (float *)malloc(TD * sizeof(float));
            if (!cache->y_raw) {
                wubu_ball_attn_cache_free(cache);
                return WBA_ERR_ALLOC;
            }
            memcpy(cache->y_raw, y_raw, TD * sizeof(float));
        }
    }
    if (cache) memcpy(cache->y, y, TD * sizeof(float));
    const float *y_out = y;
    if (cfg->hop_hops > 0u && T > 1u) {
        WuBuMultihopCfg hc = wba_hop_cfg(cfg);
        WuBuMultihopCache *hcache = NULL;
        float *dst = cache ? NULL : y_hop_buf;
        if (cache) {
            cache->y_hop = (float *)malloc(TD * sizeof(float));
            if (!cache->y_hop) {
                wubu_ball_attn_cache_free(cache);
                return WBA_ERR_ALLOC;
            }
            dst = cache->y_hop;
        }
        int hrc = wubu_multihop_forward(&hc, y, T, D, dst,
                                        cache ? &hcache : NULL, NULL, NULL);
        if (hrc != 0) {
            wubu_ball_attn_cache_free(cache);
            return WBA_ERR_NONFINITE;
        }
        if (cache) cache->hop = hcache;
        y_out = dst;
    }

    if (wba_gemm(T, D, D, y_out, false, w_o, true, out, false, &tcfg, NULL) != 0) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_INVALID;
    }
    if (cfg->mix_scale > 0.0) {
        float ms = (float)cfg->mix_scale;
        for (size_t i = 0; i < TD; i++) out[i] *= ms;
    }
    if (!wba_finite_f32(out, TD)) {
        wubu_ball_attn_cache_free(cache);
        return WBA_ERR_NONFINITE;
    }

    if (out_max_bn2) *out_max_bn2 = max_bn2;
    if (out_cache && keep_cache) *out_cache = cache;
    return WBA_OK;
}

/* Masked forward shares the tiled streaming path and the single backward
 * core. Thresholds come from wba_tun() (CLI --ball-attn-*), an int8 per-row
 * quantized variant is available, and per-call counters feed the JSONL
 * telemetry stream. */
int wubu_ball_attn_forward_masked(const WuBuBallAttnCfg *cfg,
                                  const float *x, const float *ln_w,
                                  const float *w_q, const float *w_k,
                                  const float *w_v, const float *w_o,
                                  const float *alpha_c, const float *log_beta,
                                  const uint8_t *attn_mask,
                                  size_t T, float *out, double *out_max_bn2)
{
    double t0 = wba_now_seconds();
    if (!cfg || !alpha_c) {
        wba_telemetry_record("masked_fwd", 0u, 0u, wba_isa_level(), 0.0, 0.0, 0.0, 1);
        return WBA_ERR_INVALID;
    }
    WbaCurvTable ct;
    int rc = wba_curv_table_fill(cfg, alpha_c, NULL, cfg->n_heads, &ct);
    if (rc == WBA_OK)
        rc = wba_masked_forward_core(cfg, &ct, x, ln_w, w_q, w_k, w_v, w_o,
                                     log_beta, (double)*alpha_c, attn_mask, T,
                                     out, out_max_bn2, NULL, 0);
    double bn2 = (out_max_bn2 && rc == WBA_OK) ? *out_max_bn2 : 0.0;
    wba_telemetry_record("masked_fwd", (uint64_t)T, cfg ? cfg->attn_window : 0u,
                         wba_isa_level(), wba_now_seconds() - t0, bn2, 0.0,
                         rc != WBA_OK);
    return rc;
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

/* ---------------- CRC-protected self-describing checkpoints ------------ */
typedef struct {
    uint32_t n_heads;
    uint32_t step_index;
    uint32_t reset_period;
    double   c[WUBU_BALL_ATTN_MAX_HEADS];
} WuBuBallAttnCurvState;

static void wba_hdr_init(WbaSerialHeader *h, uint32_t kind, uint64_t payload_bytes,
                         const uint64_t *dims, size_t ndims)
{
    memset(h, 0, sizeof(*h));
    h->magic = WBA_SERIAL_MAGIC;
    h->version = WBA_SERIAL_VERSION;
    h->kind = kind;
    h->header_bytes = (uint32_t)sizeof(*h);
    h->payload_bytes = payload_bytes;
    h->cfg_fingerprint = wubu_ball_attn_tunables_fingerprint(wba_tun());
    for (size_t i = 0; i < ndims && i < 8u; i++) h->dims[i] = dims[i];
    h->crc32 = 0u;
}

static uint32_t wba_hdr_crc(const WbaSerialHeader *h, const void *payload)
{
    WbaSerialHeader hc = *h;
    hc.crc32 = 0u;
    uint32_t crc = wba_crc32(&hc, sizeof(hc));
    if (h->payload_bytes > 0u)
        crc = wba_crc32_update(crc, payload, (size_t)h->payload_bytes);
    return crc;
}

static int wba_hdr_check(const WbaSerialHeader *h, const void *buf, size_t len,
                         uint32_t kind)
{
    if (!h || !buf) return WBA_ERR_INVALID;
    if (h->magic != WBA_SERIAL_MAGIC || h->version != WBA_SERIAL_VERSION ||
        h->kind != kind || h->header_bytes != (uint32_t)sizeof(WbaSerialHeader))
        return WBA_ERR_INVALID;
    if (h->payload_bytes > (uint64_t)(SIZE_MAX - sizeof(WbaSerialHeader)))
        return WBA_ERR_CORRUPT;
    if (len != sizeof(WbaSerialHeader) + (size_t)h->payload_bytes)
        return WBA_ERR_CORRUPT;
    const unsigned char *payload = (const unsigned char *)buf + sizeof(WbaSerialHeader);
    if (wba_hdr_crc(h, payload) != h->crc32) return WBA_ERR_CORRUPT;
    return WBA_OK;
}

size_t wubu_ball_attn_slot_state_bytes(const WuBuBallAttnCfg *cfg)
{
    if (!cfg || cfg->attn_window == 0u || cfg->d_model == 0u) return 0u;
    size_t W = cfg->attn_window, D = cfg->d_model;
    size_t payload = 2u * sizeof(uint32_t) + (2u * W * D + 2u * D) * sizeof(float);
    return sizeof(WbaSerialHeader) + payload;
}

/* Serialize a recurrent slot state into a CRC-protected self-describing
 * checkpoint section. */
int wubu_ball_attn_slot_serialize(const WuBuBallAttnSlotState *st,
                                  const WuBuBallAttnCfg *cfg,
                                  void *buf, size_t cap, size_t *out_len)
{
    if (!st || !cfg || !buf || !out_len) return WBA_ERR_INVALID;
    if (!st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest) return WBA_ERR_INVALID;
    size_t W = cfg->attn_window, D = cfg->d_model;
    if (W == 0u || D == 0u || W > SIZE_MAX / D) return WBA_ERR_INVALID;
    size_t payload = 2u * sizeof(uint32_t) + (2u * W * D + 2u * D) * sizeof(float);
    size_t total = sizeof(WbaSerialHeader) + payload;
    if (cap < total) return WBA_ERR_CAPACITY;
    uint64_t dims[8] = { D, W, cfg->n_heads, 0, 0, 0, 0, 0 };
    WbaSerialHeader h;
    wba_hdr_init(&h, WBA_SERIAL_KIND_SLOT, payload, dims, 3u);
    unsigned char *p = (unsigned char *)buf;
    memcpy(p, &h, sizeof(h));
    p += sizeof(h);
    uint32_t cnt = st->count, ncnt = st->nest_count;
    memcpy(p, &cnt, sizeof(cnt)); p += sizeof(cnt);
    memcpy(p, &ncnt, sizeof(ncnt)); p += sizeof(ncnt);
    memcpy(p, st->k_ring, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(p, st->v_ring, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(p, st->k_nest, D * sizeof(float)); p += D * sizeof(float);
    memcpy(p, st->v_nest, D * sizeof(float)); p += D * sizeof(float);
    h.crc32 = wba_hdr_crc(&h, (const unsigned char *)buf + sizeof(h));
    memcpy(buf, &h, sizeof(h));
    *out_len = total;
    return WBA_OK;
}

int wubu_ball_attn_slot_deserialize(WuBuBallAttnSlotState *st,
                                    const WuBuBallAttnCfg *cfg,
                                    const void *buf, size_t len)
{
    if (!st || !cfg || !buf) return WBA_ERR_INVALID;
    if (len < sizeof(WbaSerialHeader)) return WBA_ERR_CORRUPT;
    WbaSerialHeader h;
    memcpy(&h, buf, sizeof(h));
    int rc = wba_hdr_check(&h, buf, len, WBA_SERIAL_KIND_SLOT);
    if (rc != WBA_OK) return rc;
    size_t W = cfg->attn_window, D = cfg->d_model;
    if (h.dims[0] != (uint64_t)D || h.dims[1] != (uint64_t)W ||
        h.dims[2] != (uint64_t)cfg->n_heads)
        return WBA_ERR_INVALID;
    if (!st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest) {
        if (wubu_ball_attn_slot_init(st, cfg) != 0) return WBA_ERR_ALLOC;
    }
    const unsigned char *p = (const unsigned char *)buf + sizeof(h);
    uint32_t cnt = 0, ncnt = 0;
    memcpy(&cnt, p, sizeof(cnt)); p += sizeof(cnt);
    memcpy(&ncnt, p, sizeof(ncnt)); p += sizeof(ncnt);
    memcpy(st->k_ring, p, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(st->v_ring, p, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(st->k_nest, p, D * sizeof(float)); p += D * sizeof(float);
    memcpy(st->v_nest, p, D * sizeof(float)); p += D * sizeof(float);
    st->count = cnt;
    st->nest_count = ncnt;
    return WBA_OK;
}

int wubu_ball_attn_curv_state_capture(const WuBuBallAttnCfg *cfg,
                                      const float *alpha_c,
                                      const float *alpha_c_heads,
                                      uint32_t step_index, uint32_t reset_period,
                                      WuBuBallAttnCurvState *cs)
{
    if (!cfg || !cs || cfg->n_heads == 0u || cfg->n_heads > WUBU_BALL_ATTN_MAX_HEADS)
        return WBA_ERR_INVALID;
    memset(cs, 0, sizeof(*cs));
    cs->n_heads = cfg->n_heads;
    cs->step_index = step_index;
    cs->reset_period = reset_period;
    return wubu_ball_attn_curvature_schedule(cfg, alpha_c, alpha_c_heads,
                                             cfg->n_heads, step_index,
                                             reset_period, cs->c);
}

/* Combined recurrent checkpoint: KV slot state + curvature schedule state. */
int wubu_ball_attn_recurrent_serialize(const WuBuBallAttnSlotState *st,
                                       const WuBuBallAttnCfg *cfg,
                                       const WuBuBallAttnCurvState *cs,
                                       void *buf, size_t cap, size_t *out_len)
{
    if (!st || !cfg || !cs || !buf || !out_len) return WBA_ERR_INVALID;
    size_t W = cfg->attn_window, D = cfg->d_model, H = cfg->n_heads;
    if (W == 0u || D == 0u || H == 0u || H > WUBU_BALL_ATTN_MAX_HEADS || W > SIZE_MAX / D)
        return WBA_ERR_INVALID;
    size_t slot_bytes = wubu_ball_attn_slot_state_bytes(cfg);
    size_t curv_bytes = 3u * sizeof(uint32_t) + H * sizeof(double);
    size_t payload = (slot_bytes - sizeof(WbaSerialHeader)) + curv_bytes;
    size_t total = sizeof(WbaSerialHeader) + payload;
    if (cap < total) return WBA_ERR_CAPACITY;
    uint64_t dims[8] = { D, W, H, cs->step_index, cs->reset_period, 0, 0, 0 };
    WbaSerialHeader h;
    wba_hdr_init(&h, WBA_SERIAL_KIND_RECURRENT, payload, dims, 5u);
    unsigned char *p = (unsigned char *)buf;
    memcpy(p, &h, sizeof(h)); p += sizeof(h);
    uint32_t cnt = st->count, ncnt = st->nest_count;
    memcpy(p, &cnt, sizeof(cnt)); p += sizeof(cnt);
    memcpy(p, &ncnt, sizeof(ncnt)); p += sizeof(ncnt);
    memcpy(p, st->k_ring, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(p, st->v_ring, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(p, st->k_nest, D * sizeof(float)); p += D * sizeof(float);
    memcpy(p, st->v_nest, D * sizeof(float)); p += D * sizeof(float);
    uint32_t nheads = cs->n_heads, step = cs->step_index, period = cs->reset_period;
    memcpy(p, &nheads, sizeof(nheads)); p += sizeof(nheads);
    memcpy(p, &step, sizeof(step)); p += sizeof(step);
    memcpy(p, &period, sizeof(period)); p += sizeof(period);
    memcpy(p, cs->c, H * sizeof(double)); p += H * sizeof(double);
    h.crc32 = wba_hdr_crc(&h, (const unsigned char *)buf + sizeof(h));
    memcpy(buf, &h, sizeof(h));
    *out_len = total;
    return WBA_OK;
}

int wubu_ball_attn_recurrent_deserialize(WuBuBallAttnSlotState *st,
                                         const WuBuBallAttnCfg *cfg,
                                         WuBuBallAttnCurvState *cs,
                                         const void *buf, size_t len)
{
    if (!st || !cfg || !cs || !buf) return WBA_ERR_INVALID;
    if (len < sizeof(WbaSerialHeader)) return WBA_ERR_CORRUPT;
    WbaSerialHeader h;
    memcpy(&h, buf, sizeof(h));
    int rc = wba_hdr_check(&h, buf, len, WBA_SERIAL_KIND_RECURRENT);
    if (rc != WBA_OK) return rc;
    size_t W = cfg->attn_window, D = cfg->d_model, H = cfg->n_heads;
    if (h.dims[0] != (uint64_t)D || h.dims[1] != (uint64_t)W ||
        h.dims[2] != (uint64_t)H)
        return WBA_ERR_INVALID;
    if (!st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest) {
        if (wubu_ball_attn_slot_init(st, cfg) != 0) return WBA_ERR_ALLOC;
    }
    const unsigned char *p = (const unsigned char *)buf + sizeof(h);
    uint32_t cnt = 0, ncnt = 0, nheads = 0, step = 0, period = 0;
    memcpy(&cnt, p, sizeof(cnt)); p += sizeof(cnt);
    memcpy(&ncnt, p, sizeof(ncnt)); p += sizeof(ncnt);
    memcpy(st->k_ring, p, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(st->v_ring, p, W * D * sizeof(float)); p += W * D * sizeof(float);
    memcpy(st->k_nest, p, D * sizeof(float)); p += D * sizeof(float);
    memcpy(st->v_nest, p, D * sizeof(float)); p += D * sizeof(float);
    memcpy(&nheads, p, sizeof(nheads)); p += sizeof(nheads);
    memcpy(&step, p, sizeof(step)); p += sizeof(step);
    memcpy(&period, p, sizeof(period)); p += sizeof(period);
    if (nheads != (uint32_t)H) return WBA_ERR_CORRUPT;
    memcpy(cs->c, p, H * sizeof(double));
    st->count = cnt;
    st->nest_count = ncnt;
    cs->n_heads = nheads;
    cs->step_index = step;
    cs->reset_period = period;
    return WBA_OK;
}

/* Forward cache checkpoint (self-describing, CRC-protected). */
size_t wubu_ball_attn_cache_state_bytes(const WuBuBallAttnCache *c)
{
    if (!c) return 0u;
    size_t TD = c->T * c->D;
    size_t payload = 2u * sizeof(double) + c->H * 2u * sizeof(double);
    payload += TD * 5u * sizeof(float);          /* x, xn, Uq, Uk, Uv */
    payload += c->D * sizeof(float);             /* ln_w */
    payload += c->T * sizeof(float);             /* rrms */
    payload += TD * 3u * sizeof(double);         /* q, k, v */
    payload += TD * sizeof(float);               /* y */
    payload += c->nnest * c->D * 2u * sizeof(double);
    payload += c->T * c->H * c->max_slots * sizeof(float); /* p */
    uint32_t flags = 0u;
    if (c->Uq_raw) flags |= 1u;
    if (c->th_cap) flags |= 2u;
    if (c->y_raw) flags |= 4u;
    if (flags & 1u) payload += TD * 2u * sizeof(float) + c->T * c->H * 2u * sizeof(float);
    if (flags & 2u) payload += c->T * c->H * c->max_slots * sizeof(double);
    if (flags & 4u) payload += TD * sizeof(float);
    return sizeof(WbaSerialHeader) + payload;
}

int wubu_ball_attn_cache_serialize(const WuBuBallAttnCache *c,
                                   void *buf, size_t cap, size_t *out_len)
{
    if (!c || !buf || !out_len || c->mla) return WBA_ERR_INVALID;
    size_t total = wubu_ball_attn_cache_state_bytes(c);
    if (total == 0u) return WBA_ERR_INVALID;
    if (cap < total) return WBA_ERR_CAPACITY;
    size_t TD = c->T * c->D;
    uint32_t flags = 0u;
    if (c->Uq_raw) flags |= 1u;
    if (c->th_cap) flags |= 2u;
    if (c->y_raw) flags |= 4u;
    uint64_t dims[8] = { c->T, c->D, c->H, c->DH, c->W, c->max_slots, c->nnest, flags };
    WbaSerialHeader h;
    wba_hdr_init(&h, WBA_SERIAL_KIND_CACHE, total - sizeof(WbaSerialHeader), dims, 8u);
    unsigned char *p = (unsigned char *)buf;
    memcpy(p, &h, sizeof(h)); p += sizeof(h);
    memcpy(p, &c->c, sizeof(double)); p += sizeof(double);
    memcpy(p, &c->alpha_c, sizeof(double)); p += sizeof(double);
    memcpy(p, c->c_head, c->H * sizeof(double)); p += c->H * sizeof(double);
    memcpy(p, c->beta, c->H * sizeof(double)); p += c->H * sizeof(double);
    memcpy(p, c->x, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(p, c->ln_w, c->D * sizeof(float)); p += c->D * sizeof(float);
    memcpy(p, c->xn, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(p, c->rrms, c->T * sizeof(float)); p += c->T * sizeof(float);
    memcpy(p, c->Uq, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(p, c->Uk, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(p, c->Uv, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(p, c->q, TD * sizeof(double)); p += TD * sizeof(double);
    memcpy(p, c->k, TD * sizeof(double)); p += TD * sizeof(double);
    memcpy(p, c->v, TD * sizeof(double)); p += TD * sizeof(double);
    memcpy(p, c->y, TD * sizeof(float)); p += TD * sizeof(float);
    if (c->nnest) {
        memcpy(p, c->knest, c->nnest * c->D * sizeof(double)); p += c->nnest * c->D * sizeof(double);
        memcpy(p, c->vnest, c->nnest * c->D * sizeof(double)); p += c->nnest * c->D * sizeof(double);
    }
    memcpy(p, c->p, c->T * c->H * c->max_slots * sizeof(float)); p += c->T * c->H * c->max_slots * sizeof(float);
    if (flags & 1u) {
        memcpy(p, c->Uq_raw, TD * sizeof(float)); p += TD * sizeof(float);
        memcpy(p, c->Uk_raw, TD * sizeof(float)); p += TD * sizeof(float);
        memcpy(p, c->rrms_q, c->T * c->H * sizeof(float)); p += c->T * c->H * sizeof(float);
        memcpy(p, c->rrms_k, c->T * c->H * sizeof(float)); p += c->T * c->H * sizeof(float);
    }
    if (flags & 2u) {
        memcpy(p, c->th_cap, c->T * c->H * c->max_slots * sizeof(double));
        p += c->T * c->H * c->max_slots * sizeof(double);
    }
    if (flags & 4u) {
        memcpy(p, c->y_raw, TD * sizeof(float)); p += TD * sizeof(float);
    }
    h.crc32 = wba_hdr_crc(&h, (const unsigned char *)buf + sizeof(h));
    memcpy(buf, &h, sizeof(h));
    *out_len = total;
    return WBA_OK;
}

int wubu_ball_attn_cache_deserialize(WuBuBallAttnCache **out_cache,
                                     const WuBuBallAttnCfg *cfg,
                                     const void *buf, size_t len)
{
    if (!out_cache || !buf) return WBA_ERR_INVALID;
    *out_cache = NULL;
    if (len < sizeof(WbaSerialHeader)) return WBA_ERR_CORRUPT;
    WbaSerialHeader h;
    memcpy(&h, buf, sizeof(h));
    int rc = wba_hdr_check(&h, buf, len, WBA_SERIAL_KIND_CACHE);
    if (rc != WBA_OK) return rc;
    size_t T = (size_t)h.dims[0], D = (size_t)h.dims[1], H = (size_t)h.dims[2];
    size_t DH = (size_t)h.dims[3], W = (size_t)h.dims[4];
    size_t max_slots = (size_t)h.dims[5], nnest = (size_t)h.dims[6];
    uint32_t flags = (uint32_t)h.dims[7];
    if (cfg && (D != cfg->d_model || H != cfg->n_heads || DH != cfg->d_head ||
                W != cfg->attn_window))
        return WBA_ERR_INVALID;
    if (T == 0u || D == 0u || H == 0u || DH == 0u || max_slots == 0u ||
        T > SIZE_MAX / D || H > WUBU_BALL_ATTN_MAX_HEADS || DH > WBA_STACK_D)
        return WBA_ERR_CORRUPT;
    size_t TD = T * D;
    WuBuBallAttnCache *c = (WuBuBallAttnCache *)calloc(1, sizeof(*c));
    if (!c) return WBA_ERR_ALLOC;
    c->T = T; c->D = D; c->H = H; c->DH = DH; c->W = W;
    c->max_slots = max_slots; c->nnest = nnest;
    c->c_head = (double *)malloc(H * sizeof(double));
    c->beta = (double *)malloc(H * sizeof(double));
    c->x = (float *)malloc(TD * sizeof(float));
    c->ln_w = (float *)malloc(D * sizeof(float));
    c->xn = (float *)malloc(TD * sizeof(float));
    c->rrms = (float *)malloc(T * sizeof(float));
    c->Uq = (float *)malloc(TD * sizeof(float));
    c->Uk = (float *)malloc(TD * sizeof(float));
    c->Uv = (float *)malloc(TD * sizeof(float));
    c->q = (double *)malloc(TD * sizeof(double));
    c->k = (double *)malloc(TD * sizeof(double));
    c->v = (double *)malloc(TD * sizeof(double));
    c->y = (float *)malloc(TD * sizeof(float));
    c->p = (float *)malloc(T * H * max_slots * sizeof(float));
    c->knest = nnest ? (double *)malloc(nnest * D * sizeof(double)) : NULL;
    c->vnest = nnest ? (double *)malloc(nnest * D * sizeof(double)) : NULL;
    if (flags & 1u) {
        c->Uq_raw = (float *)malloc(TD * sizeof(float));
        c->Uk_raw = (float *)malloc(TD * sizeof(float));
        c->rrms_q = (float *)malloc(T * H * sizeof(float));
        c->rrms_k = (float *)malloc(T * H * sizeof(float));
    }
    if (flags & 2u)
        c->th_cap = (double *)malloc(T * H * max_slots * sizeof(double));
    if (flags & 4u)
        c->y_raw = (float *)malloc(TD * sizeof(float));
    if (!c->c_head || !c->beta || !c->x || !c->ln_w || !c->xn || !c->rrms ||
        !c->Uq || !c->Uk || !c->Uv || !c->q || !c->k || !c->v || !c->y ||
        !c->p || (nnest && (!c->knest || !c->vnest)) ||
        ((flags & 1u) && (!c->Uq_raw || !c->Uk_raw || !c->rrms_q || !c->rrms_k)) ||
        ((flags & 2u) && !c->th_cap) || ((flags & 4u) && !c->y_raw)) {
        wubu_ball_attn_cache_free(c);
        return WBA_ERR_ALLOC;
    }
    const unsigned char *p = (const unsigned char *)buf + sizeof(h);
    memcpy(&c->c, p, sizeof(double)); p += sizeof(double);
    memcpy(&c->alpha_c, p, sizeof(double)); p += sizeof(double);
    memcpy(c->c_head, p, H * sizeof(double)); p += H * sizeof(double);
    memcpy(c->beta, p, H * sizeof(double)); p += H * sizeof(double);
    memcpy(c->x, p, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(c->ln_w, p, D * sizeof(float)); p += D * sizeof(float);
    memcpy(c->xn, p, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(c->rrms, p, T * sizeof(float)); p += T * sizeof(float);
    memcpy(c->Uq, p, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(c->Uk, p, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(c->Uv, p, TD * sizeof(float)); p += TD * sizeof(float);
    memcpy(c->q, p, TD * sizeof(double)); p += TD * sizeof(double);
    memcpy(c->k, p, TD * sizeof(double)); p += TD * sizeof(double);
    memcpy(c->v, p, TD * sizeof(double)); p += TD * sizeof(double);
    memcpy(c->y, p, TD * sizeof(float)); p += TD * sizeof(float);
    if (nnest) {
        memcpy(c->knest, p, nnest * D * sizeof(double)); p += nnest * D * sizeof(double);
        memcpy(c->vnest, p, nnest * D * sizeof(double)); p += nnest * D * sizeof(double);
    }
    memcpy(c->p, p, T * H * max_slots * sizeof(float)); p += T * H * max_slots * sizeof(float);
    if (flags & 1u) {
        memcpy(c->Uq_raw, p, TD * sizeof(float)); p += TD * sizeof(float);
        memcpy(c->Uk_raw, p, TD * sizeof(float)); p += TD * sizeof(float);
        memcpy(c->rrms_q, p, T * H * sizeof(float)); p += T * H * sizeof(float);
        memcpy(c->rrms_k, p, T * H * sizeof(float)); p += T * H * sizeof(float);
    }
    if (flags & 2u) {
        memcpy(c->th_cap, p, T * H * max_slots * sizeof(double));
        p += T * H * max_slots * sizeof(double);
    }
    if (flags & 4u) {
        memcpy(c->y_raw, p, TD * sizeof(float)); p += TD * sizeof(float);
    }
    *out_cache = c;
    return WBA_OK;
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
    wubu_fastpath_softmax_f64(v, v, n, NULL);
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

/* ---------------- Tunables / CLI / fingerprint roundtrip ---------------- */
static int wba_st_tunables(void)
{
    int fails = 0;
    WuBuBallAttnTunables t;
    wubu_ball_attn_tunables_default(&t);
    WBA_ST_CHECK(wubu_ball_attn_tunables_validate(&t) == WBA_OK);
    uint64_t fp0 = wubu_ball_attn_tunables_fingerprint(&t);
    WBA_ST_CHECK(fp0 != 0u);

    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&t, "--ball-attn-q-bound=0.99") == 1);
    WBA_ST_CHECK(fabs(t.ball_q_bound - 0.99) < 1e-12);
    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&t, "--ball-attn-query-tile 32") == 1);
    WBA_ST_CHECK(t.query_tile == 32u);
    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&t, "--ball-attn-reset-period=7") == 1);
    WBA_ST_CHECK(t.reset_period == 7u);
    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&t, "--ball-attn-quant=1") == 1);
    WBA_ST_CHECK(t.quant_enabled == 1u);
    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&t, "--ball-attn-unrelated") == 0);
    WBA_ST_CHECK(wubu_ball_attn_tunables_fingerprint(&t) != fp0);

    uint64_t fp = wubu_ball_attn_tunables_fingerprint(&t);
    WBA_ST_CHECK(wubu_ball_attn_tunables_set(&t) == WBA_OK);
    WuBuBallAttnTunables got;
    WBA_ST_CHECK(wubu_ball_attn_tunables_get(&got) == WBA_OK);
    WBA_ST_CHECK(wubu_ball_attn_tunables_fingerprint(&got) == fp);

    /* Out-of-range values must be rejected without mutating the table. */
    WuBuBallAttnTunables bad = t;
    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&bad, "--ball-attn-q-bound=1.5") < 0);
    WBA_ST_CHECK(bad.ball_q_bound == t.ball_q_bound);
    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&bad, "--ball-attn-query-tile=0") < 0);
    WBA_ST_CHECK(wubu_ball_attn_tunables_parse_cli(&bad, "--ball-attn-quant-bits=7") < 0);
    WuBuBallAttnTunables zero;
    memset(&zero, 0, sizeof(zero));
    WBA_ST_CHECK(wubu_ball_attn_tunables_validate(&zero) == WBA_ERR_INVALID);
    wubu_ball_attn_tunables_clear();
    WBA_ST_CHECK(wubu_ball_attn_tunables_get(&got) == WBA_OK);
    WBA_ST_CHECK(wubu_ball_attn_tunables_fingerprint(&got) == fp0);
    return fails;
}

/* ---------------- Quantized / compact variants ---------------- */
static int wba_st_quant(void)
{
    int fails = 0;
    WbaRng rng = { 0x51a2b3c4d5e6f709ULL };
    /* Per-row int8 roundtrip + error bound. */
    size_t rows = 16u, cols = 32u;
    float *src = (float *)malloc(rows * cols * sizeof(float));
    float *deq = (float *)malloc(rows * cols * sizeof(float));
    int8_t *q1 = (int8_t *)malloc(rows * cols);
    int8_t *q2 = (int8_t *)malloc(rows * cols);
    float *s1 = (float *)malloc(rows * sizeof(float));
    float *s2 = (float *)malloc(rows * sizeof(float));
    if (!src || !deq || !q1 || !q2 || !s1 || !s2) {
        free(src); free(deq); free(q1); free(q2); free(s1); free(s2);
        return 1;
    }
    for (size_t i = 0; i < rows * cols; i++) src[i] = 3.0f * (float)wba_rng_sym(&rng);
    WBA_ST_CHECK(wubu_ball_attn_quantize_rows(src, q1, s1, rows, cols) == WBA_OK);
    WBA_ST_CHECK(wubu_ball_attn_dequantize_rows(q1, s1, deq, rows, cols) == WBA_OK);
    WBA_ST_CHECK(wba_rel_l2(src, deq, rows * cols) <= 0.02);
    /* Re-quantizing the decoded rows reproduces the exact encoded bytes. */
    WBA_ST_CHECK(wubu_ball_attn_quantize_rows(deq, q2, s2, rows, cols) == WBA_OK);
    WBA_ST_CHECK(memcmp(q1, q2, rows * cols) == 0);
    WBA_ST_CHECK(memcmp(s1, s2, rows * sizeof(float)) == 0);

    /* Compact float16-style bit-exact roundtrip. */
    for (size_t i = 0; i < rows * cols; i++) {
        uint16_t b = wubu_ball_attn_f32_to_compact(src[i]);
        float f = wubu_ball_attn_compact_to_f32(b);
        WBA_ST_CHECK(wubu_ball_attn_f32_to_compact(f) == b);
    }

    /* Forward/masked/backward quantized variants with real attention. */
    size_t DH = 4u, H = 2u, D = 8u, T = 6u, W = 4u;
    WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, 0);
    float *x = (float *)malloc(T * D * sizeof(float));
    float *ln = (float *)malloc(D * sizeof(float));
    float *wq = (float *)malloc(D * D * sizeof(float));
    float *wk = (float *)malloc(D * D * sizeof(float));
    float *wv = (float *)malloc(D * D * sizeof(float));
    float *wo = (float *)malloc(D * D * sizeof(float));
    float *lb = (float *)malloc(H * sizeof(float));
    float *of = (float *)malloc(T * D * sizeof(float));
    float *of2 = (float *)malloc(T * D * sizeof(float));
    int8_t *oq = (int8_t *)malloc(T * D);
    float *os = (float *)malloc(T * sizeof(float));
    float *dout = (float *)malloc(T * D * sizeof(float));
    float *dx = (float *)malloc(T * D * sizeof(float));
    int8_t *dqx = (int8_t *)malloc(T * D);
    float *dsx = (float *)malloc(T * sizeof(float));
    double *dln = (double *)calloc(D, sizeof(double));
    double *dwq = (double *)calloc(D * D, sizeof(double));
    double *dwk = (double *)calloc(D * D, sizeof(double));
    double *dwv = (double *)calloc(D * D, sizeof(double));
    double *dwo = (double *)calloc(D * D, sizeof(double));
    double *dlb = (double *)calloc(H, sizeof(double));
    uint8_t mask[36];
    WuBuBallAttnCache *cache = NULL;
    if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !of || !of2 || !oq ||
        !os || !dout || !dx || !dqx || !dsx || !dln || !dwq || !dwk ||
        !dwv || !dwo || !dlb) {
        free(src); free(deq); free(q1); free(q2); free(s1); free(s2);
        free(x); free(ln); free(wq); free(wk); free(wv); free(wo); free(lb);
        free(of); free(of2); free(oq); free(os); free(dout); free(dx);
        free(dqx); free(dsx); free(dln); free(dwq); free(dwk); free(dwv);
        free(dwo); free(dlb);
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
    for (size_t h = 0; h < H; h++) lb[h] = 0.1f;
    for (size_t i = 0; i < T * D; i++) dout[i] = 0.2f * (float)wba_rng_sym(&rng);
    for (size_t t = 0; t < T; t++)
        for (size_t s = 0; s < T; s++) mask[t * T + s] = (uint8_t)(s <= t);
    float alpha = 0.2f;
    double rel = 1.0, relm = 1.0, relb = 1.0;
    int rc = wubu_ball_attn_forward_quantized(&cfg, x, ln, wq, wk, wv, wo,
                                              &alpha, lb, T, of, oq, os, &rel,
                                              NULL, &cache);
    WBA_ST_CHECK(rc == WBA_OK);
    WBA_ST_CHECK(rel <= 0.02);
    WBA_ST_CHECK(cache != NULL);
    rc = wubu_ball_attn_forward_masked_quantized(&cfg, x, ln, wq, wk, wv, wo,
                                                 &alpha, lb, mask, T, of2, oq,
                                                 os, &relm, NULL);
    WBA_ST_CHECK(rc == WBA_OK);
    WBA_ST_CHECK(relm <= 0.02);
    rc = wubu_ball_attn_backward_quantized(&cfg, cache, dout, T, dx, dqx, dsx,
                                           &relb, wq, wk, wv, wo, dln, dwq,
                                           dwk, dwv, dwo, &(double){0}, dlb);
    WBA_ST_CHECK(rc == WBA_OK);
    WBA_ST_CHECK(relb <= 0.02);
    wubu_ball_attn_cache_free(cache);
    cache = NULL;

    /* int8 incremental KV slot: reduced bytes + <=2% error + bit-exact roundtrip. */
    WuBuBallAttnSlotState st;
    WuBuBallAttnQ8Slot qs;
    WBA_ST_CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0);
    WBA_ST_CHECK(wubu_ball_attn_q8_slot_init(&qs, &cfg) == 0);
    float *of_step = (float *)malloc(T * D * sizeof(float));
    float *q8_step = (float *)malloc(T * D * sizeof(float));
    if (!of_step || !q8_step) {
        fails++;
    } else {
        for (size_t t = 0; t < T; t++) {
            int r1 = wubu_ball_attn_step(&cfg, &st, x + t * D, ln, wq, wk, wv,
                                         wo, &alpha, lb, of_step + t * D, NULL);
            int r2 = wubu_ball_attn_step_q8(&cfg, &qs, x + t * D, ln, wq, wk,
                                            wv, wo, &alpha, lb, q8_step + t * D, NULL);
            WBA_ST_CHECK(r1 == 0 && r2 == 0);
        }
        WBA_ST_CHECK(wba_rel_l2(of_step, q8_step, T * D) <= 0.02);
        size_t f32_bytes = (size_t)(2u * W * D + 2u * D) * sizeof(float);
        size_t q8_bytes = wubu_ball_attn_q8_slot_bytes(&cfg);
        WBA_ST_CHECK(q8_bytes * 2u <= f32_bytes);
        /* Encoded bytes roundtrip bit-exactly through decode -> re-encode. */
        WuBuBallAttnQ8Slot qs2;
        WBA_ST_CHECK(wubu_ball_attn_q8_slot_init(&qs2, &cfg) == 0);
        WuBuBallAttnSlotState tmp;
        memset(&tmp, 0, sizeof(tmp));
        float *tk = (float *)calloc(W * D, sizeof(float));
        float *tv = (float *)calloc(W * D, sizeof(float));
        float *tkn = (float *)calloc(D, sizeof(float));
        float *tvn = (float *)calloc(D, sizeof(float));
        if (tk && tv && tkn && tvn) {
            tmp.k_ring = tk; tmp.v_ring = tv; tmp.k_nest = tkn; tmp.v_nest = tvn;
            WBA_ST_CHECK(wubu_ball_attn_q8_slot_decode(&qs, &cfg, &tmp) == 0);
            WBA_ST_CHECK(wubu_ball_attn_q8_slot_encode(&tmp, &cfg, &qs2) == 0);
            WBA_ST_CHECK(memcmp(qs.k_q, qs2.k_q, W * D) == 0);
            WBA_ST_CHECK(memcmp(qs.v_q, qs2.v_q, W * D) == 0);
            WBA_ST_CHECK(memcmp(qs.k_scale, qs2.k_scale, W * sizeof(float)) == 0);
            WBA_ST_CHECK(memcmp(qs.v_scale, qs2.v_scale, W * sizeof(float)) == 0);
        } else {
            fails++;
        }
        free(tk); free(tv); free(tkn); free(tvn);
        wubu_ball_attn_q8_slot_free(&qs2);
    }
    free(of_step); free(q8_step);
    wubu_ball_attn_q8_slot_free(&qs);
    wubu_ball_attn_slot_free(&st);

    free(src); free(deq); free(q1); free(q2); free(s1); free(s2);
    free(x); free(ln); free(wq); free(wk); free(wv); free(wo); free(lb);
    free(of); free(of2); free(oq); free(os); free(dout); free(dx);
    free(dqx); free(dsx); free(dln); free(dwq); free(dwk); free(dwv);
    free(dwo); free(dlb);
    return fails;
}

/* ---------------- Telemetry counters + JSONL emission ---------------- */
static int wba_st_telemetry(void)
{
    int fails = 0;
    wubu_ball_attn_stats_reset();
    WuBuBallAttnTunables saved;
    WBA_ST_CHECK(wubu_ball_attn_tunables_get(&saved) == WBA_OK);

    WuBuBallAttnCfg cfg = wba_test_cfg(8u, 2u, 4u, 4u, 0);
    float x[32], ln[8], wq[64], out[32], lb[2] = {0};
    for (int i = 0; i < 32; i++) x[i] = 0.05f * (float)((i % 7) - 3);
    for (int i = 0; i < 8; i++) ln[i] = 1.0f;
    for (int i = 0; i < 64; i++) wq[i] = 0.01f * (float)((i % 5) - 2);
    float alpha = 0.0f;
    WuBuBallAttnSlotState st;
    WBA_ST_CHECK(wubu_ball_attn_slot_init(&st, &cfg) == 0);
    double bn2 = 0.0;
    WBA_ST_CHECK(wubu_ball_attn_forward(&cfg, x, ln, wq, wq, wq, wq, &alpha,
                                        lb, 4u, out, &bn2, NULL) == 0);
    WBA_ST_CHECK(wubu_ball_attn_step(&cfg, &st, x, ln, wq, wq, wq, wq,
                                     &alpha, lb, out, &bn2) == 0);
    wubu_ball_attn_slot_reset(&st, &cfg);
    wubu_ball_attn_slot_free(&st);

    WuBuBallAttnStats stats;
    WBA_ST_CHECK(wubu_ball_attn_stats_get(&stats) == WBA_OK);
    WBA_ST_CHECK(stats.calls >= 3u);
    WBA_ST_CHECK(stats.tokens >= 4u);
    WBA_ST_CHECK(stats.n_records >= 3u);
    WBA_ST_CHECK(stats.n_records <= wba_tun()->telemetry_capacity);

    const char *path = "/tmp/wba_telemetry_selftest.jsonl";
    remove(path);
    WBA_ST_CHECK(wubu_ball_attn_stats_emit_jsonl(path) == WBA_OK);
    FILE *fp = fopen(path, "r");
    WBA_ST_CHECK(fp != NULL);
    if (fp) {
        char line[512];
        int lines = 0;
        while (fgets(line, sizeof(line), fp) && lines < 8) {
            WBA_ST_CHECK(strstr(line, "\"op\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"seq\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"isa\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"tokens\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"slots\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"errors\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"seconds\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"max_bn2\":") != NULL);
            WBA_ST_CHECK(strstr(line, "\"error\":") != NULL);
            lines++;
        }
        WBA_ST_CHECK(lines >= 1);
        fclose(fp);
    }
    remove(path);
    wubu_ball_attn_stats_reset();
    return fails;
}

/* ---------------- CRC checkpoints + replay verification ---------------- */
static int wba_st_serialize(void)
{
    int fails = 0;
    WbaRng rng = { 0x2468ace013579bdfULL };
    size_t DH = 4u, H = 2u, D = 8u, W = 4u, T = 6u;
    WuBuBallAttnCfg cfg = wba_test_cfg(D, H, DH, W, 0);
    float *x = (float *)malloc(T * D * sizeof(float));
    float *ln = (float *)malloc(D * sizeof(float));
    float *wq = (float *)malloc(D * D * sizeof(float));
    float *wk = (float *)malloc(D * D * sizeof(float));
    float *wv = (float *)malloc(D * D * sizeof(float));
    float *wo = (float *)malloc(D * D * sizeof(float));
    float *lb = (float *)malloc(H * sizeof(float));
    float *out = (float *)malloc(T * D * sizeof(float));
    float *dout = (float *)malloc(T * D * sizeof(float));
    float *dx1 = (float *)calloc(T * D, sizeof(float));
    float *dx2 = (float *)calloc(T * D, sizeof(float));
    double *dln1 = (double *)calloc(D, sizeof(double));
    double *dln2 = (double *)calloc(D, sizeof(double));
    double *dwq1 = (double *)calloc(D * D, sizeof(double));
    double *dwq2 = (double *)calloc(D * D, sizeof(double));
    double *dwk1 = (double *)calloc(D * D, sizeof(double));
    double *dwk2 = (double *)calloc(D * D, sizeof(double));
    double *dwv1 = (double *)calloc(D * D, sizeof(double));
    double *dwv2 = (double *)calloc(D * D, sizeof(double));
    double *dwo1 = (double *)calloc(D * D, sizeof(double));
    double *dwo2 = (double *)calloc(D * D, sizeof(double));
    double *dlb1 = (double *)calloc(H, sizeof(double));
    double *dlb2 = (double *)calloc(H, sizeof(double));
    double da1 = 0.0, da2 = 0.0;
    if (!x || !ln || !wq || !wk || !wv || !wo || !lb || !out || !dout ||
        !dx1 || !dx2 || !dln1 || !dln2 || !dwq1 || !dwq2 || !dwk1 || !dwk2 ||
        !dwv1 || !dwv2 || !dwo1 || !dwo2 || !dlb1 || !dlb2)
        fails++;
    else {
        for (size_t i = 0; i < T * D; i++) x[i] = 0.3f * (float)wba_rng_sym(&rng);
        for (size_t i = 0; i < D; i++) ln[i] = 1.0f;
        for (size_t i = 0; i < D * D; i++) {
            wq[i] = 0.15f * (float)wba_rng_sym(&rng);
            wk[i] = 0.15f * (float)wba_rng_sym(&rng);
            wv[i] = 0.15f * (float)wba_rng_sym(&rng);
            wo[i] = 0.15f * (float)wba_rng_sym(&rng);
        }
        for (size_t h = 0; h < H; h++) lb[h] = 0.1f;
        for (size_t i = 0; i < T * D; i++) dout[i] = 0.2f * (float)wba_rng_sym(&rng);
        float alpha = 0.2f;

        /* Forward-cache checkpoint + backward replay is bit-exact. */
        WuBuBallAttnCache *c1 = NULL, *c2 = NULL;
        WBA_ST_CHECK(wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo,
                                            &alpha, lb, T, out, NULL, &c1) == 0);
        if (c1) {
            size_t need = wubu_ball_attn_cache_state_bytes(c1);
            WBA_ST_CHECK(need > sizeof(WbaSerialHeader));
            unsigned char *buf = (unsigned char *)malloc(need);
            WBA_ST_CHECK(buf != NULL);
            if (buf) {
                size_t got = 0;
                WBA_ST_CHECK(wubu_ball_attn_cache_serialize(c1, buf, need, &got) == 0);
                WBA_ST_CHECK(got == need);
                WBA_ST_CHECK(wubu_ball_attn_cache_deserialize(&c2, &cfg, buf, got) == 0);
                WBA_ST_CHECK(c2 != NULL);
                if (c2) {
                    wubu_ball_attn_backward(&cfg, c1, dout, T, dx1, wq, wk, wv, wo,
                                            dln1, dwq1, dwk1, dwv1, dwo1, &da1, dlb1);
                    wubu_ball_attn_backward(&cfg, c2, dout, T, dx2, wq, wk, wv, wo,
                                            dln2, dwq2, dwk2, dwv2, dwo2, &da2, dlb2);
                    WBA_ST_CHECK(memcmp(dx1, dx2, T * D * sizeof(float)) == 0);
                    WBA_ST_CHECK(memcmp(dln1, dln2, D * sizeof(double)) == 0);
                    WBA_ST_CHECK(memcmp(dwq1, dwq2, D * D * sizeof(double)) == 0);
                    WBA_ST_CHECK(memcmp(dlb1, dlb2, H * sizeof(double)) == 0);
                    WBA_ST_CHECK(da1 == da2);
                    wubu_ball_attn_cache_free(c2);
                    c2 = NULL;
                }
                /* Corrupt payload byte -> CRC rejection. */
                buf[sizeof(WbaSerialHeader) + 5u] ^= 0xA5u;
                WBA_ST_CHECK(wubu_ball_attn_cache_deserialize(&c2, &cfg, buf, got) == WBA_ERR_CORRUPT);
                WBA_ST_CHECK(c2 == NULL);
                free(buf);
            }
            wubu_ball_attn_cache_free(c1);
        }

        /* Recurrent slot + curvature schedule checkpoint + replay. */
        WuBuBallAttnSlotState s1, s2;
        WBA_ST_CHECK(wubu_ball_attn_slot_init(&s1, &cfg) == 0);
        WBA_ST_CHECK(wubu_ball_attn_slot_init(&s2, &cfg) == 0);
        float ah[2] = { -1.2f, 1.1f };
        float o1[8], o2[8];
        for (size_t t = 0; t < 3u; t++)
            WBA_ST_CHECK(wubu_ball_attn_step_scheduled(&cfg, &s1, ah, (uint32_t)t, 0u,
                                                       x + t * D, ln, wq, wk, wv,
                                                       wo, lb, o1, NULL) == 0);
        WuBuBallAttnCurvState cs1, cs2;
        WBA_ST_CHECK(wubu_ball_attn_curv_state_capture(&cfg, NULL, ah, 3u, 2u, &cs1) == 0);
        size_t rneed = sizeof(WbaSerialHeader) + 2u * sizeof(uint32_t) +
                       (2u * W * D + 2u * D) * sizeof(float) +
                       3u * sizeof(uint32_t) + H * sizeof(double);
        unsigned char *rbuf = (unsigned char *)malloc(rneed);
        WBA_ST_CHECK(rbuf != NULL);
        if (rbuf) {
            size_t got = 0;
            WBA_ST_CHECK(wubu_ball_attn_recurrent_serialize(&s1, &cfg, &cs1, rbuf, rneed, &got) == 0);
            WBA_ST_CHECK(got == rneed);
            WBA_ST_CHECK(wubu_ball_attn_recurrent_deserialize(&s2, &cfg, &cs2, rbuf, got) == 0);
            WBA_ST_CHECK(memcmp(s1.k_ring, s2.k_ring, W * D * sizeof(float)) == 0);
            WBA_ST_CHECK(memcmp(s1.v_ring, s2.v_ring, W * D * sizeof(float)) == 0);
            WBA_ST_CHECK(s1.count == s2.count && s1.nest_count == s2.nest_count);
            WBA_ST_CHECK(memcmp(cs1.c, cs2.c, H * sizeof(double)) == 0);
            WBA_ST_CHECK(cs2.step_index == 3u && cs2.reset_period == 2u);
            /* Replay the next step on both states: identical output. */
            WBA_ST_CHECK(wubu_ball_attn_step(&cfg, &s1, x, ln, wq, wk, wv, wo,
                                             &(float){0.1f}, lb, o1, NULL) == 0);
            WBA_ST_CHECK(wubu_ball_attn_step(&cfg, &s2, x, ln, wq, wk, wv, wo,
                                             &(float){0.1f}, lb, o2, NULL) == 0);
            WBA_ST_CHECK(memcmp(o1, o2, D * sizeof(float)) == 0);
            rbuf[sizeof(WbaSerialHeader) + 2u] ^= 0x5Au;
            WBA_ST_CHECK(wubu_ball_attn_recurrent_deserialize(&s2, &cfg, &cs2, rbuf, got) == WBA_ERR_CORRUPT);
            free(rbuf);
        }
        wubu_ball_attn_slot_free(&s1);
        wubu_ball_attn_slot_free(&s2);
    }
    free(x); free(ln); free(wq); free(wk); free(wv); free(wo); free(lb);
    free(out); free(dout); free(dx1); free(dx2); free(dln1); free(dln2);
    free(dwq1); free(dwq2); free(dwk1); free(dwk2); free(dwv1); free(dwv2);
    free(dwo1); free(dwo2); free(dlb1); free(dlb2);
    return fails;
}

/* ---------------- Step SIMD blocked-reduction parity ---------------- */
static int wba_st_step_simd(void)
{
    int fails = 0;
    int saved = g_wba_force_isa;
    int hw = wba_isa_detect();
    if (hw == WBA_ISA_SCALAR) { g_wba_force_isa = saved; return 0; }
    WbaRng rng = { 0x13579bdf2468ace0ULL };
    for (size_t d = 1u; d <= 17u; d++) {
        const int nslots = 9;
        double q[24], kbuf[9 * 24], w[9];
        for (size_t j = 0; j < d; j++) q[j] = 0.4 * wba_rng_sym(&rng);
        for (int i = 0; i < nslots; i++) {
            w[i] = fabs(wba_rng_sym(&rng)) + 0.01;
            for (size_t j = 0; j < d; j++) kbuf[(size_t)i * 24u + j] = 0.4 * wba_rng_sym(&rng);
        }
        g_wba_force_isa = WBA_ISA_SCALAR;
        double sref[9], mref[24], Sref = 0.0;
        wba_geo_scores_block_scalar(q, kbuf, 24u, d, nslots, 0.7, 1.3, 0.5, sref);
        wba_midpoint_accum_scalar(kbuf, 24u, w, nslots, d, 0.7, mref, &Sref);
        for (int lvl = WBA_ISA_AVX2; lvl <= hw; lvl++) {
            if (lvl > WBA_ISA_AVX512) continue;
            g_wba_force_isa = lvl;
            double s[9], m[24], S = 0.0;
            wba_geo_scores_block(q, kbuf, 24u, d, nslots, 0.7, 1.3, 0.5, s);
            wba_midpoint_accum(kbuf, 24u, w, nslots, d, 0.7, m, &S);
            for (int i = 0; i < nslots; i++) WBA_ST_CHECK(fabs(sref[i] - s[i]) < 1e-9);
            for (size_t j = 0; j < d; j++) WBA_ST_CHECK(fabs(mref[j] - m[j]) < 1e-9);
            WBA_ST_CHECK(fabs(Sref - S) < 1e-9);
        }
    }
    g_wba_force_isa = saved;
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
    part = wba_st_step_simd();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] step simd: %d\n", part);
    total += part;
    part = wba_st_tunables();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] tunables: %d\n", part);
    total += part;
    part = wba_st_quant();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] quant: %d\n", part);
    total += part;
    part = wba_st_telemetry();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] telemetry: %d\n", part);
    total += part;
    part = wba_st_serialize();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] serialize: %d\n", part);
    total += part;
    part = wba_st_fuzz();
    if (part) fprintf(stderr, "[wubu_ball_attn_self_test] fuzz: %d\n", part);
    total += part;
    return total;
}
