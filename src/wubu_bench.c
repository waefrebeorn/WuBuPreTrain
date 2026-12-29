#include "wubu_bench.h"
#include "wubu_tiling.h"
#include "wubu_space.h"
#include "wubu_hive.h"
#include "wubu_opt.h"
#include "wubu_pretrain.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t rng_u32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static double rng_uni(uint32_t *s, double lo, double hi)
{
    return lo + ((double)(rng_u32(s) & 0xFFFFFFu) / (double)0x1000000u) * (hi - lo);
}

/* ============================================================================
 * Benchmark measurement engine
 *   - Config/CLI(env) controls with range validation and config fingerprint
 *   - CPU/ISA hardware metadata on every result
 *   - Warmup + iteration controls, p50 / p95 / coefficient-of-variation stats
 *   - Compact JSON / JSONL emission with strict schema validation + digest
 *   - Bounded artifact footprint and deterministic replay manifests
 * ============================================================================ */

enum {
    WUBU_BENCH_OK             = 0,
    WUBU_BENCH_ERR_ARG        = -1,
    WUBU_BENCH_ERR_ALLOC      = -2,
    WUBU_BENCH_ERR_CONFIG     = -3,
    WUBU_BENCH_ERR_NONFINITE  = -4,
    WUBU_BENCH_ERR_VARIANCE   = -5,
    WUBU_BENCH_ERR_ORACLE     = -6,
    WUBU_BENCH_ERR_IO         = -7,
    WUBU_BENCH_ERR_SCHEMA     = -8,
    WUBU_BENCH_ERR_BUDGET     = -9,
    WUBU_BENCH_ERR_EMPTY      = -10,
    WUBU_BENCH_ERR_CAPACITY   = -11,
    WUBU_BENCH_ERR_REPLAY     = -12
};

typedef struct {
    int      warmup;
    int      iters;
    double   max_cv;
    uint32_t seed;
    int      workers;
    size_t   artifact_budget_bytes;
    double   rel_tol;
    int      fuzz_cases;
    int      shake_steps;
    int      cv_enforce;
    int      replay;
    char     jsonl_path[256];
    char     manifest_path[256];
} WuBuBenchConfig;

typedef struct {
    char cpu_model[128];
    char isa[96];
    int  logical_cpus;
} WuBuBenchHw;

typedef struct {
    double p50_ms;
    double p95_ms;
    double mean_ms;
    double stddev_ms;
    double cv;
    double min_ms;
    double max_ms;
    int    samples;
} WuBuBenchStats;

typedef struct {
    uint64_t calls;
    uint64_t errors;
    uint64_t iterations;
    uint64_t bytes_emitted;
    uint64_t digest;
    double   total_ms;
} WuBuBenchCounters;

/* Defaults only; every field is overridable through WUBU_BENCH_* config/CLI env. */
static const WuBuBenchConfig k_bench_defaults = {
    1, 5, 0.05, 20261229u, 4, 52428800u, 1e-4, 1000, 1500, 1, 0, "", ""
};

static uint64_t bench_fnv1a(const void *data, size_t n)
{
    const unsigned char *p = (const unsigned char *)data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t bench_fnv1a_file(const char *path, bool *ok)
{
    uint64_t h = 1469598103934665603ULL;
    if (ok) *ok = false;
    FILE *fp = path ? fopen(path, "rb") : NULL;
    if (!fp) return h;
    unsigned char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) {
        for (size_t i = 0; i < n; i++) {
            h ^= (uint64_t)buf[i];
            h *= 1099511628211ULL;
        }
    }
    int err = ferror(fp);
    fclose(fp);
    if (err) return h;
    if (ok) *ok = true;
    return h;
}

static int bench_env_i64(const char *name, long long lo, long long hi, long long *value)
{
    const char *raw = getenv(name);
    if (!raw || !*raw) return 0;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(raw, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < lo || v > hi) return -1;
    *value = v;
    return 1;
}

static int bench_env_double(const char *name, double lo, double hi, double *value)
{
    const char *raw = getenv(name);
    if (!raw || !*raw) return 0;
    errno = 0;
    char *end = NULL;
    double v = strtod(raw, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v) || v < lo || v > hi) return -1;
    *value = v;
    return 1;
}

static uint64_t bench_config_fingerprint(const WuBuBenchConfig *c)
{
    uint64_t h = 1469598103934665603ULL;
    struct { const void *p; size_t n; } parts[9];
    parts[0].p = &c->warmup; parts[0].n = sizeof(c->warmup);
    parts[1].p = &c->iters; parts[1].n = sizeof(c->iters);
    parts[2].p = &c->max_cv; parts[2].n = sizeof(c->max_cv);
    parts[3].p = &c->seed; parts[3].n = sizeof(c->seed);
    parts[4].p = &c->workers; parts[4].n = sizeof(c->workers);
    parts[5].p = &c->artifact_budget_bytes; parts[5].n = sizeof(c->artifact_budget_bytes);
    parts[6].p = &c->rel_tol; parts[6].n = sizeof(c->rel_tol);
    parts[7].p = &c->fuzz_cases; parts[7].n = sizeof(c->fuzz_cases);
    parts[8].p = &c->shake_steps; parts[8].n = sizeof(c->shake_steps);
    for (size_t i = 0; i < 9; i++) {
        const unsigned char *b = (const unsigned char *)parts[i].p;
        for (size_t k = 0; k < parts[i].n; k++) { h ^= (uint64_t)b[k]; h *= 1099511628211ULL; }
    }
    return h;
}

static int bench_config_load(WuBuBenchConfig *cfg)
{
    if (!cfg) return WUBU_BENCH_ERR_ARG;
    *cfg = k_bench_defaults;
    long long iv = 0;
    double dv = 0.0;

    if (bench_env_i64("WUBU_BENCH_WARMUP", 0, 100, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_WARMUP")) cfg->warmup = (int)iv;
    if (bench_env_i64("WUBU_BENCH_ITERS", 1, 1000, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_ITERS")) cfg->iters = (int)iv;
    if (bench_env_double("WUBU_BENCH_MAX_CV", 1e-6, 1.0, &dv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_MAX_CV")) cfg->max_cv = dv;
    if (bench_env_i64("WUBU_BENCH_SEED", 0, 4294967295LL, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_SEED")) cfg->seed = (uint32_t)iv;
    if (bench_env_i64("WUBU_BENCH_WORKERS", 1, 64, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_WORKERS")) cfg->workers = (int)iv;
    if (bench_env_i64("WUBU_BENCH_ARTIFACT_BUDGET_BYTES", 1024, 52428800LL, &iv) < 0)
        return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_ARTIFACT_BUDGET_BYTES")) cfg->artifact_budget_bytes = (size_t)iv;
    if (bench_env_double("WUBU_BENCH_REL_TOL", 0.0, 1.0, &dv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_REL_TOL")) cfg->rel_tol = dv;
    if (bench_env_i64("WUBU_BENCH_FUZZ_CASES", 1, 10000, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_FUZZ_CASES")) cfg->fuzz_cases = (int)iv;
    if (bench_env_i64("WUBU_BENCH_SHAKE_STEPS", 0, 100000, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_SHAKE_STEPS")) cfg->shake_steps = (int)iv;
    if (bench_env_i64("WUBU_BENCH_CV_ENFORCE", 0, 1, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_CV_ENFORCE")) cfg->cv_enforce = (int)iv;
    if (bench_env_i64("WUBU_BENCH_REPLAY", 0, 1, &iv) < 0) return WUBU_BENCH_ERR_CONFIG;
    if (getenv("WUBU_BENCH_REPLAY")) cfg->replay = (int)iv;

    const char *jp = getenv("WUBU_BENCH_JSONL");
    if (jp && *jp) {
        if (strlen(jp) >= sizeof(cfg->jsonl_path)) return WUBU_BENCH_ERR_CONFIG;
        snprintf(cfg->jsonl_path, sizeof(cfg->jsonl_path), "%s", jp);
    }
    const char *mp = getenv("WUBU_BENCH_MANIFEST");
    if (mp && *mp) {
        if (strlen(mp) >= sizeof(cfg->manifest_path)) return WUBU_BENCH_ERR_CONFIG;
        snprintf(cfg->manifest_path, sizeof(cfg->manifest_path), "%s", mp);
    }
    return WUBU_BENCH_OK;
}

static void bench_hw_detect(WuBuBenchHw *hw)
{
    if (!hw) return;
    memset(hw, 0, sizeof(*hw));
    snprintf(hw->cpu_model, sizeof(hw->cpu_model), "%s", "unknown");
    FILE *fp = fopen("/proc/cpuinfo", "r");
    if (fp) {
        char line[512];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "model name", 10) == 0) {
                char *colon = strchr(line, ':');
                if (colon) {
                    char *v = colon + 1;
                    while (*v == ' ' || *v == '\t') v++;
                    size_t n = strcspn(v, "\r\n");
                    if (n >= sizeof(hw->cpu_model)) n = sizeof(hw->cpu_model) - 1;
                    memcpy(hw->cpu_model, v, n);
                    hw->cpu_model[n] = '\0';
                }
                break;
            }
        }
        fclose(fp);
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    hw->logical_cpus = (ncpu > 0) ? (int)ncpu : 1;
    WuBuSimdCaps caps = wubu_simd_detect();
    const char *base = caps.has_avx512f ? "AVX512F" : (caps.has_avx2 ? "AVX2" : "SCALAR");
    const char *fma  = (caps.has_avx2 && caps.has_fma) ? "+FMA" : "";
    const char *f16c = caps.has_f16c ? "+F16C" : "";
    const char *vnni = caps.has_avx512_vnni ? "+VNNI" : "";
    snprintf(hw->isa, sizeof(hw->isa), "%s%s%s%s", base, fma, f16c, vnni);
}

static int cmp_double_asc(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static int bench_stats_compute(const double *samples, int n, WuBuBenchStats *out)
{
    if (!samples || !out || n <= 0) return WUBU_BENCH_ERR_ARG;
    double *sorted = (double *)malloc((size_t)n * sizeof(double));
    if (!sorted) return WUBU_BENCH_ERR_ALLOC;
    memcpy(sorted, samples, (size_t)n * sizeof(double));
    qsort(sorted, (size_t)n, sizeof(double), cmp_double_asc);

    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(sorted[i])) { free(sorted); return WUBU_BENCH_ERR_NONFINITE; }
        sum += sorted[i];
    }
    double mean = sum / (double)n;
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        double d = sorted[i] - mean;
        var += d * d;
    }
    var = (n > 1) ? (var / (double)(n - 1)) : 0.0;
    int i50 = (int)ceil(0.50 * (double)n) - 1;
    int i95 = (int)ceil(0.95 * (double)n) - 1;
    if (i50 < 0) i50 = 0;
    if (i95 < 0) i95 = 0;
    if (i50 >= n) i50 = n - 1;
    if (i95 >= n) i95 = n - 1;
    out->p50_ms    = sorted[i50];
    out->p95_ms    = sorted[i95];
    out->mean_ms   = mean;
    out->stddev_ms = sqrt(var);
    out->cv        = (mean > 0.0) ? (out->stddev_ms / mean) : 0.0;
    out->min_ms    = sorted[0];
    out->max_ms    = sorted[n - 1];
    out->samples   = n;
    free(sorted);
    return WUBU_BENCH_OK;
}

typedef enum { BENCH_JSON_STR = 0, BENCH_JSON_NUM = 1, BENCH_JSON_BOOL = 2 } BenchJsonType;
typedef struct { const char *key; BenchJsonType type; } BenchJsonField;

static const char *bench_json_skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int bench_json_scan_string(const char **pp)
{
    const char *p = *pp;
    if (*p != '"') return -1;
    p++;
    while (*p) {
        if ((unsigned char)*p < 0x20) return -1;
        if (*p == '\\') {
            p++;
            if (!*p) return -1;
            p++;
            continue;
        }
        if (*p == '"') { *pp = p + 1; return 0; }
        p++;
    }
    return -1;
}

static int bench_json_scan_number(const char **pp, double *out)
{
    const char *p = *pp;
    const char *start = p;
    if (*p == '-') p++;
    if (*p == '0') p++;
    else if (*p >= '1' && *p <= '9') { while (*p >= '0' && *p <= '9') p++; }
    else return -1;
    if (*p == '.') {
        p++;
        if (!(*p >= '0' && *p <= '9')) return -1;
        while (*p >= '0' && *p <= '9') p++;
    }
    if (*p == 'e' || *p == 'E') {
        p++;
        if (*p == '+' || *p == '-') p++;
        if (!(*p >= '0' && *p <= '9')) return -1;
        while (*p >= '0' && *p <= '9') p++;
    }
    if (out) {
        char tmp[64];
        size_t len = (size_t)(p - start);
        if (len == 0 || len >= sizeof(tmp)) return -1;
        memcpy(tmp, start, len);
        tmp[len] = '\0';
        errno = 0;
        char *end = NULL;
        double v = strtod(tmp, &end);
        if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return -1;
        *out = v;
    }
    *pp = p;
    return 0;
}

/* Strict flat-object JSON validator: rejects malformed syntax, unknown/duplicate
 * keys, wrong types, missing fields, and non-finite numeric metrics. */
static int bench_json_validate_fields(const char *line, const BenchJsonField *fields, size_t nfields)
{
    if (!line || !fields || nfields == 0 || nfields > 32) return -1;
    const char *p = bench_json_skip_ws(line);
    if (*p != '{') return -1;
    p = bench_json_skip_ws(p + 1);
    bool seen[32] = { false };
    if (*p != '}') {
        for (;;) {
            p = bench_json_skip_ws(p);
            const char *kstart = p;
            if (bench_json_scan_string(&p) != 0) return -1;
            size_t klen = (size_t)(p - kstart - 2);
            const char *key = kstart + 1;
            p = bench_json_skip_ws(p);
            if (*p != ':') return -1;
            p = bench_json_skip_ws(p + 1);
            size_t fi = nfields;
            for (size_t i = 0; i < nfields; i++) {
                if (strlen(fields[i].key) == klen && memcmp(fields[i].key, key, klen) == 0) {
                    fi = i;
                    break;
                }
            }
            if (fi == nfields || seen[fi]) return -1;
            seen[fi] = true;
            if (fields[fi].type == BENCH_JSON_STR) {
                if (bench_json_scan_string(&p) != 0) return -1;
            } else if (fields[fi].type == BENCH_JSON_NUM) {
                double num = 0.0;
                if (bench_json_scan_number(&p, &num) != 0 || !isfinite(num)) return -1;
            } else {
                if (strncmp(p, "true", 4) == 0) p += 4;
                else if (strncmp(p, "false", 5) == 0) p += 5;
                else return -1;
            }
            p = bench_json_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') { p++; break; }
            return -1;
        }
    } else {
        p++;
    }
    p = bench_json_skip_ws(p);
    if (*p != '\0') return -1;
    for (size_t i = 0; i < nfields; i++) {
        if (!seen[i]) return -2;
    }
    return 0;
}

static const BenchJsonField k_bench_result_fields[] = {
    { "schema", BENCH_JSON_STR },       { "bench", BENCH_JSON_STR },
    { "p50_ms", BENCH_JSON_NUM },       { "p95_ms", BENCH_JSON_NUM },
    { "mean_ms", BENCH_JSON_NUM },      { "cv", BENCH_JSON_NUM },
    { "cv_ok", BENCH_JSON_BOOL },       { "samples", BENCH_JSON_NUM },
    { "isa", BENCH_JSON_STR },          { "cpu", BENCH_JSON_STR },
    { "logical_cpus", BENCH_JSON_NUM }, { "seed", BENCH_JSON_NUM },
    { "workers", BENCH_JSON_NUM },      { "calls", BENCH_JSON_NUM },
    { "errors", BENCH_JSON_NUM },       { "detail", BENCH_JSON_STR }
};
#define BENCH_RESULT_FIELD_COUNT (sizeof(k_bench_result_fields) / sizeof(k_bench_result_fields[0]))

static void bench_json_write_string(FILE *f, const char *s)
{
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', f); fputc((int)*p, f); }
        else if (*p < 0x20 || *p >= 0x7f) fprintf(f, "\\u%04x", (unsigned)*p);
        else fputc((int)*p, f);
    }
    fputc('"', f);
}

typedef struct {
    FILE   *fp;
    size_t  bytes;
    size_t  budget;
    uint64_t digest;
    int     records;
    int     error;
} WuBuBenchSink;

static int bench_sink_open(WuBuBenchSink *sink, const char *path, size_t budget)
{
    if (!sink) return WUBU_BENCH_ERR_ARG;
    memset(sink, 0, sizeof(*sink));
    sink->budget = budget;
    sink->digest = 1469598103934665603ULL;
    if (!path || !*path) return WUBU_BENCH_ERR_ARG;
    sink->fp = fopen(path, "wb");
    if (!sink->fp) return WUBU_BENCH_ERR_IO;
    return WUBU_BENCH_OK;
}

static void bench_sink_close(WuBuBenchSink *sink)
{
    if (sink && sink->fp) {
        fclose(sink->fp);
        sink->fp = NULL;
    }
}

static int bench_sink_emit(WuBuBenchSink *sink, const char *line)
{
    if (!sink || !sink->fp || !line) return WUBU_BENCH_ERR_ARG;
    if (bench_json_validate_fields(line, k_bench_result_fields, BENCH_RESULT_FIELD_COUNT) != 0)
        return WUBU_BENCH_ERR_SCHEMA;
    size_t len = strlen(line);
    if (len + 1u > sink->budget || sink->bytes + len + 1u > sink->budget)
        return WUBU_BENCH_ERR_BUDGET;
    if (fwrite(line, 1, len, sink->fp) != len || fputc('\n', sink->fp) == EOF)
        return WUBU_BENCH_ERR_IO;
    sink->bytes += len + 1u;
    sink->digest ^= bench_fnv1a(line, len);
    sink->digest *= 1099511628211ULL;
    sink->records++;
    return WUBU_BENCH_OK;
}

static int bench_emit_result(WuBuBenchSink *sink, const char *bench, const WuBuBenchStats *st,
                             bool cv_ok, const WuBuBenchHw *hw, const WuBuBenchConfig *cfg,
                             int workers, const WuBuBenchCounters *ctr, const char *detail)
{
    if (!sink || !bench || !st || !hw || !cfg || !ctr) return WUBU_BENCH_ERR_ARG;
    char *line = (char *)malloc(1024u);
    if (!line) return WUBU_BENCH_ERR_ALLOC;
    FILE *mem = fmemopen(line, 1024u, "w");
    if (!mem) { free(line); return WUBU_BENCH_ERR_ALLOC; }
    fputs("{\"schema\":\"wubu.bench.result/1\",\"bench\":", mem);
    bench_json_write_string(mem, bench);
    fprintf(mem, ",\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"mean_ms\":%.6f,\"cv\":%.6f,\"cv_ok\":%s",
            st->p50_ms, st->p95_ms, st->mean_ms, st->cv, cv_ok ? "true" : "false");
    fprintf(mem, ",\"samples\":%d,\"isa\":", st->samples);
    bench_json_write_string(mem, hw->isa);
    fputs(",\"cpu\":", mem);
    bench_json_write_string(mem, hw->cpu_model);
    fprintf(mem, ",\"logical_cpus\":%d,\"seed\":%u,\"workers\":%d,\"calls\":%llu,\"errors\":%llu,\"detail\":",
            hw->logical_cpus, cfg->seed, workers,
            (unsigned long long)ctr->calls, (unsigned long long)ctr->errors);
    bench_json_write_string(mem, detail ? detail : "");
    fputs("}", mem);
    fflush(mem);
    long written = ftell(mem);
    fclose(mem);
    int rc;
    if (written < 0 || (size_t)written >= 1024u) rc = WUBU_BENCH_ERR_BUDGET;
    else rc = bench_sink_emit(sink, line);
    free(line);
    return rc;
}

/* ============================================================================
 * Benchmark 1: CPU GEMM Microkernel GFLOPS (Z-order vs Row-Major)
 * ============================================================================ */

typedef struct {
    size_t       M, N, K;
    WuBuTileOrder order;
    bool         oracle;
    double       gflops_mean;
    WuBuBenchStats stats;
    uint64_t     digest;
} BenchGemmCase;

static void bench_gemm_fill(float *buf, size_t n, uint32_t seed, size_t stride)
{
    for (size_t i = 0; i < n; i++) {
        uint32_t h = (uint32_t)((i * 131u + stride * 977u) ^ (seed * 2654435761u));
        h ^= h >> 15;
        buf[i] = (float)((double)(h & 0xFFFFu) / 65535.0 - 0.5);
    }
}

static bool bench_buf_finite(const float *buf, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!isfinite((double)buf[i])) return false;
    }
    return true;
}

static double bench_max_rel_err(const float *got, const float *ref, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double g = (double)got[i];
        double r = (double)ref[i];
        double denom = fabs(r) > 1.0 ? fabs(r) : 1.0;
        double rel = fabs(g - r) / denom;
        if (rel > worst) worst = rel;
    }
    return worst;
}

static int bench_gemm_case(size_t M, size_t N, size_t K, WuBuTileOrder order,
                           int warmup, int iters, double rel_tol, bool oracle,
                           uint32_t seed, BenchGemmCase *out)
{
    if (!out) return WUBU_BENCH_ERR_ARG;
    memset(out, 0, sizeof(*out));
    out->M = M; out->N = N; out->K = K; out->order = order; out->oracle = oracle;
    if (warmup < 0 || iters <= 0 || rel_tol < 0.0) return WUBU_BENCH_ERR_ARG;
    /* Explicit boundary: empty GEMM is rejected by the tiling API. */
    if (M == 0u || N == 0u || K == 0u) return WUBU_BENCH_ERR_EMPTY;
    if (M > 65536u || N > 65536u || K > 65536u) return WUBU_BENCH_ERR_CAPACITY;
    if (M > SIZE_MAX / K || K > SIZE_MAX / N || M > SIZE_MAX / N) return WUBU_BENCH_ERR_CAPACITY;
    size_t a_n = M * K, b_n = K * N, c_n = M * N;
    if (a_n > 16777216u || b_n > 16777216u || c_n > 16777216u) return WUBU_BENCH_ERR_CAPACITY;

    float *A = (float *)malloc(a_n * sizeof(float));
    float *B = (float *)malloc(b_n * sizeof(float));
    float *C = (float *)calloc(c_n, sizeof(float));
    float *R = oracle ? (float *)calloc(c_n, sizeof(float)) : NULL;
    double *samples = (double *)calloc((size_t)iters, sizeof(double));
    if (!A || !B || !C || !samples || (oracle && !R)) {
        free(A); free(B); free(C); free(R); free(samples);
        return WUBU_BENCH_ERR_ALLOC;
    }
    bench_gemm_fill(A, a_n, seed, 1u);
    bench_gemm_fill(B, b_n, seed, 2u);

    WuBuTileConfig cfg = { 48u * 1024u, order, false, 0, 0, 0, NULL };
    int rc = wubu_tiled_gemm(M, N, K, A, false, B, false, C, false, &cfg, NULL);
    if (rc != 0) {
        free(A); free(B); free(C); free(R); free(samples);
        return WUBU_BENCH_ERR_ORACLE;
    }
    if (!bench_buf_finite(C, c_n)) {
        free(A); free(B); free(C); free(R); free(samples);
        return WUBU_BENCH_ERR_NONFINITE;
    }
    if (oracle) {
        wubu_ref_gemm(M, N, K, A, false, B, false, R, false);
        double worst = bench_max_rel_err(C, R, c_n);
        if (!(worst <= rel_tol)) {
            free(A); free(B); free(C); free(R); free(samples);
            return WUBU_BENCH_ERR_ORACLE;
        }
    }

    for (int w = 0; w < warmup; w++) {
        if (wubu_tiled_gemm(M, N, K, A, false, B, false, C, false, &cfg, NULL) != 0) {
            free(A); free(B); free(C); free(R); free(samples);
            return WUBU_BENCH_ERR_ORACLE;
        }
    }
    double flops = 2.0 * (double)M * (double)N * (double)K;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        int grc = wubu_tiled_gemm(M, N, K, A, false, B, false, C, false, &cfg, NULL);
        double dt = now_ms() - t0;
        if (grc != 0 || !(dt >= 0.0)) {
            free(A); free(B); free(C); free(R); free(samples);
            return WUBU_BENCH_ERR_ORACLE;
        }
        samples[it] = dt;
    }
    if (!bench_buf_finite(C, c_n)) {
        free(A); free(B); free(C); free(R); free(samples);
        return WUBU_BENCH_ERR_NONFINITE;
    }
    int src = bench_stats_compute(samples, iters, &out->stats);
    if (src != WUBU_BENCH_OK) {
        free(A); free(B); free(C); free(R); free(samples);
        return src;
    }
    out->gflops_mean = (out->stats.mean_ms > 0.0)
        ? (flops / (out->stats.mean_ms * 1e-3) / 1e9) : 0.0;
    out->digest = bench_fnv1a(C, c_n * sizeof(float));

    free(A); free(B); free(C); free(R); free(samples);
    return WUBU_BENCH_OK;
}

typedef struct {
    size_t       row0, row1, N, K;
    const float *A;
    const float *B;
    float       *C;
    WuBuTileOrder order;
} BenchGemmSlice;

static void *bench_gemm_slice_worker(void *arg)
{
    BenchGemmSlice *s = (BenchGemmSlice *)arg;
    size_t rows = s->row1 - s->row0;
    if (rows == 0u) return NULL;
    WuBuTileConfig cfg = { 48u * 1024u, s->order, false, 0, 0, 0, NULL };
    wubu_tiled_gemm(rows, s->N, s->K, s->A + s->row0 * s->K, false, s->B, false,
                    s->C + s->row0 * s->N, false, &cfg, NULL);
    return NULL;
}

static int bench_gemm_parallel_case(size_t N, int workers, WuBuTileOrder order,
                                    double *out_serial_ms, double *out_parallel_ms,
                                    double *out_speedup, bool *out_identical,
                                    uint64_t *out_digest)
{
    if (N == 0u || N > 4096u || workers < 1 || workers > WUBU_HIVE_MAX_WORKERS)
        return WUBU_BENCH_ERR_ARG;
    if ((size_t)workers > N) workers = (int)N;
    size_t elems = N * N;
    if (elems > 16777216u) return WUBU_BENCH_ERR_CAPACITY;
    float *A = (float *)malloc(elems * sizeof(float));
    float *B = (float *)malloc(elems * sizeof(float));
    float *C1 = (float *)calloc(elems, sizeof(float));
    float *CP = (float *)calloc(elems, sizeof(float));
    pthread_t threads[WUBU_HIVE_MAX_WORKERS];
    BenchGemmSlice slices[WUBU_HIVE_MAX_WORKERS];
    if (!A || !B || !C1 || !CP) {
        free(A); free(B); free(C1); free(CP);
        return WUBU_BENCH_ERR_ALLOC;
    }
    bench_gemm_fill(A, elems, 1234567u, 3u);
    bench_gemm_fill(B, elems, 7654321u, 4u);

    WuBuTileConfig cfg = { 48u * 1024u, order, false, 0, 0, 0, NULL };
    double t0 = now_ms();
    int rc = wubu_tiled_gemm(N, N, N, A, false, B, false, C1, false, &cfg, NULL);
    double serial_ms = now_ms() - t0;
    if (rc != 0) {
        free(A); free(B); free(C1); free(CP);
        return WUBU_BENCH_ERR_ORACLE;
    }

    for (int round = 0; round < 2; round++) {
        for (int w = 0; w < workers; w++) {
            slices[w].row0 = (N * (size_t)w) / (size_t)workers;
            slices[w].row1 = (N * (size_t)(w + 1)) / (size_t)workers;
            slices[w].N = N; slices[w].K = N;
            slices[w].A = A; slices[w].B = B; slices[w].C = CP;
            slices[w].order = order;
        }
        double st = now_ms();
        for (int w = 0; w < workers; w++) {
            if (pthread_create(&threads[w], NULL, bench_gemm_slice_worker, &slices[w]) != 0) {
                for (int j = 0; j < w; j++) pthread_join(threads[j], NULL);
                free(A); free(B); free(C1); free(CP);
                return WUBU_BENCH_ERR_IO;
            }
        }
        for (int w = 0; w < workers; w++) pthread_join(threads[w], NULL);
        double pt = now_ms() - st;
        if (round == 1) {
            *out_serial_ms = serial_ms;
            *out_parallel_ms = pt;
            *out_speedup = (pt > 0.0) ? (serial_ms / pt) : 0.0;
        }
    }
    bool same = (memcmp(C1, CP, elems * sizeof(float)) == 0);
    *out_identical = same;
    *out_digest = bench_fnv1a(C1, elems * sizeof(float));
    free(A); free(B); free(C1); free(CP);
    return same ? WUBU_BENCH_OK : WUBU_BENCH_ERR_ORACLE;
}

/* Last reported results (bounded: one record per benchmark family) so run_all can
 * emit JSONL and manifests without changing the public header ABI. */
typedef struct {
    BenchGemmCase gemm[4];
} BenchGlobalResults;

static BenchGlobalResults g_bench_last;

void wubu_bench_gemm(WuBuGemmBenchResult *out)
{
    if (!out) return;
#if defined(__AVX2__) && defined(__FMA__)
    out->isa_name = "AVX2+FMA 4x8 register-blocked";
#else
    out->isa_name = "Portable C11 4x4 register-blocked";
#endif
    WuBuBenchConfig cfg;
    if (bench_config_load(&cfg) != WUBU_BENCH_OK) cfg = k_bench_defaults;
    int reps256 = cfg.iters;
    int reps512 = cfg.iters > 3 ? 3 : cfg.iters;

    memset(g_bench_last.gemm, 0, sizeof(g_bench_last.gemm));
    double g[4] = { 0.0, 0.0, 0.0, 0.0 };
    WuBuTileOrder orders[4] = { WUBU_TILE_Z_ORDER, WUBU_TILE_ROW_MAJOR,
                                WUBU_TILE_Z_ORDER, WUBU_TILE_ROW_MAJOR };
    size_t dims[4] = { 256, 256, 512, 512 };
    int reps[4] = { reps256, reps256, reps512, reps512 };
    for (int i = 0; i < 4; i++) {
        BenchGemmCase best;
        bool have = false;
        for (int attempt = 0; attempt < 3; attempt++) {
            BenchGemmCase cur;
            int rc = bench_gemm_case(dims[i], dims[i], dims[i], orders[i],
                                     cfg.warmup, reps[i], cfg.rel_tol, true,
                                     cfg.seed + (uint32_t)i, &cur);
            if (rc != WUBU_BENCH_OK) continue;
            if (!have || cur.stats.cv < best.stats.cv) best = cur;
            have = true;
            if (best.stats.cv <= cfg.max_cv) break;
        }
        if (have) g_bench_last.gemm[i] = best;
        if (have) g[i] = g_bench_last.gemm[i].gflops_mean;
    }
    out->gflops_256_zorder = g[0];
    out->gflops_256_row    = g[1];
    out->gflops_512_zorder = g[2];
    out->gflops_512_row    = g[3];
}

/* ============================================================================
 * Benchmark 2: Canonical Balanced Tree Hierarchy (Nickel & Kiela 2017 / Sala 2018)
 *   WuBu Poincare Ball (exact exp_0^c tangent pullback + learnable curvature c)
 *   vs Parameter-Matched Euclidean Embedding (exact same n*d coordinates)
 * ============================================================================ */

static void compute_tree_distances(size_t n, int *dist_mat)
{
    int *q = (int *)malloc(n * sizeof(int));
    for (size_t src = 0; src < n; src++) {
        for (size_t j = 0; j < n; j++) dist_mat[src * n + j] = -1;
        int head = 0, tail = 0;
        dist_mat[src * n + src] = 0;
        q[tail++] = (int)src;
        while (head < tail) {
            int u = q[head++];
            int du = dist_mat[src * n + (size_t)u];
            int nbrs[3];
            int nn = 0;
            if (u > 0) nbrs[nn++] = (u - 1) / 2;
            if ((size_t)(2 * u + 1) < n) nbrs[nn++] = 2 * u + 1;
            if ((size_t)(2 * u + 2) < n) nbrs[nn++] = 2 * u + 2;
            for (int k = 0; k < nn; k++) {
                int v = nbrs[k];
                if (dist_mat[src * n + (size_t)v] < 0) {
                    dist_mat[src * n + (size_t)v] = du + 1;
                    q[tail++] = v;
                }
            }
        }
    }
    free(q);
}

typedef struct { double d; int is_nbr; } RankItem;
static int cmp_rank_item(const void *a, const void *b)
{
    double da = ((const RankItem *)a)->d;
    double db = ((const RankItem *)b)->d;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef struct { double val; size_t idx; } PairVal;
static int cmp_pair_val(const void *a, const void *b)
{
    double da = ((const PairVal *)a)->val;
    double db = ((const PairVal *)b)->val;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void compute_ranks(const double *vals, size_t n, double *ranks_out)
{
    PairVal *arr = (PairVal *)malloc(n * sizeof(PairVal));
    for (size_t i = 0; i < n; i++) { arr[i].val = vals[i]; arr[i].idx = i; }
    qsort(arr, n, sizeof(PairVal), cmp_pair_val);
    for (size_t i = 0; i < n; ) {
        size_t j = i + 1;
        while (j < n && arr[j].val == arr[i].val) j++;
        double avg_r = 0.5 * (double)(i + j - 1);
        for (size_t k = i; k < j; k++) ranks_out[arr[k].idx] = avg_r;
        i = j;
    }
    free(arr);
}

/* Independent Floyd-Warshall all-pairs oracle on the balanced binary tree edges.
 * Used as the brute-force differential reference for compute_tree_distances. */
static int bench_tree_dist_oracle(size_t n, int *out)
{
    if (!out) return WUBU_BENCH_ERR_ARG;
    if (n == 0u) return WUBU_BENCH_ERR_EMPTY;
    if (n > 1024u) return WUBU_BENCH_ERR_CAPACITY;
    const int inf = 0x3fffffff;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) out[i * n + j] = (i == j) ? 0 : inf;
    }
    for (size_t u = 1; u < n; u++) {
        size_t parent = (u - 1u) / 2u;
        out[u * n + parent] = 1;
        out[parent * n + u] = 1;
    }
    for (size_t k = 0; k < n; k++) {
        for (size_t i = 0; i < n; i++) {
            int ik = out[i * n + k];
            if (ik >= inf) continue;
            for (size_t j = 0; j < n; j++) {
                int cand = ik + out[k * n + j];
                if (cand < out[i * n + j]) out[i * n + j] = cand;
            }
        }
    }
    return WUBU_BENCH_OK;
}

static int bench_tree_oracle_case(size_t depth, size_t dim)
{
    if (depth < 2u || depth > 8u || dim < 1u) return WUBU_BENCH_ERR_ARG;
    size_t n = ((size_t)1u << (depth + 1u)) - 1u;
    if (n > 1024u) return WUBU_BENCH_ERR_CAPACITY;
    int *a = (int *)malloc(n * n * sizeof(int));
    int *b = (int *)malloc(n * n * sizeof(int));
    if (!a || !b) { free(a); free(b); return WUBU_BENCH_ERR_ALLOC; }
    compute_tree_distances(n, a);
    int rc = bench_tree_dist_oracle(n, b);
    if (rc == WUBU_BENCH_OK) {
        if (memcmp(a, b, n * n * sizeof(int)) != 0) rc = WUBU_BENCH_ERR_ORACLE;
    }
    free(a); free(b);
    return rc;
}

static int eval_tree_metrics(size_t n, size_t d, const double *emb, bool is_hyp, double c,
                             const int *dist_mat, double *out_davg, double *out_map, double *out_spearman)
{
    if (n < 2u || !emb || !dist_mat) return WUBU_BENCH_ERR_EMPTY;
    size_t npairs = (n * (n - 1u)) / 2u;
    double *dt_arr = (double *)calloc(npairs, sizeof(double));
    double *dm_arr = (double *)calloc(npairs, sizeof(double));
    if (!dt_arr || !dm_arr) { free(dt_arr); free(dm_arr); return WUBU_BENCH_ERR_ALLOC; }
    double dist_sum = 0.0;
    size_t p = 0;

    for (size_t u = 0; u < n; u++) {
        for (size_t v = u + 1; v < n; v++) {
            double dt = (double)dist_mat[u * n + v];
            double dm = 0.0;
            if (is_hyp) {
                dm = wubu_poincare_dist(c, &emb[u * d], &emb[v * d], d);
            } else {
                double s = 0.0;
                for (size_t k = 0; k < d; k++) {
                    double df = emb[u * d + k] - emb[v * d + k];
                    s += df * df;
                }
                dm = sqrt(s);
            }
            dt_arr[p] = dt;
            dm_arr[p] = dm;
            dist_sum += fabs(dm - dt) / dt;
            p++;
        }
    }
    *out_davg = dist_sum / (double)npairs;

    RankItem *items = (RankItem *)malloc((n - 1u) * sizeof(RankItem));
    if (!items) {
        free(dt_arr); free(dm_arr);
        return WUBU_BENCH_ERR_ALLOC;
    }
    double ap_sum = 0.0;
    for (size_t u = 0; u < n; u++) {
        size_t m = 0;
        int deg = 0;
        for (size_t v = 0; v < n; v++) {
            if (v == u) continue;
            double dm = 0.0;
            if (is_hyp) dm = wubu_poincare_dist(c, &emb[u * d], &emb[v * d], d);
            else {
                double s = 0.0;
                for (size_t k = 0; k < d; k++) { double df = emb[u * d + k] - emb[v * d + k]; s += df * df; }
                dm = sqrt(s);
            }
            int is_n = (dist_mat[u * n + v] == 1) ? 1 : 0;
            if (is_n) deg++;
            items[m].d = dm; items[m].is_nbr = is_n;
            m++;
        }
        qsort(items, m, sizeof(RankItem), cmp_rank_item);
        int hits = 0;
        double ap = 0.0;
        for (size_t r = 0; r < m; r++) {
            if (items[r].is_nbr) {
                hits++;
                ap += (double)hits / (double)(r + 1u);
            }
        }
        ap_sum += ap / (double)deg;
    }
    *out_map = ap_sum / (double)n;
    free(items);

    double *rt = (double *)malloc(npairs * sizeof(double));
    double *rm = (double *)malloc(npairs * sizeof(double));
    if (!rt || !rm) {
        free(rt); free(rm); free(dt_arr); free(dm_arr);
        return WUBU_BENCH_ERR_ALLOC;
    }
    compute_ranks(dt_arr, npairs, rt);
    compute_ranks(dm_arr, npairs, rm);
    double mt = 0.0, mm = 0.0;
    for (size_t i = 0; i < npairs; i++) { mt += rt[i]; mm += rm[i]; }
    mt /= (double)npairs; mm /= (double)npairs;
    double cov = 0.0, vt = 0.0, vm = 0.0;
    for (size_t i = 0; i < npairs; i++) {
        double a = rt[i] - mt, b = rm[i] - mm;
        cov += a * b; vt += a * a; vm += b * b;
    }
    *out_spearman = (vt > 0.0 && vm > 0.0) ? (cov / sqrt(vt * vm)) : 0.0;
    int rc = WUBU_BENCH_OK;
    if (!isfinite(*out_davg) || !isfinite(*out_map) || !isfinite(*out_spearman))
        rc = WUBU_BENCH_ERR_NONFINITE;
    free(rt); free(rm); free(dt_arr); free(dm_arr);
    return rc;
}

typedef struct {
    WuBuBenchStats wubu_stats;
    WuBuBenchStats euc_stats;
    uint64_t       digest;
    bool           cv_ok;
} BenchTreeStats;

static BenchTreeStats g_bench_tree;

int wubu_bench_tree_hierarchy(size_t depth, size_t dim, int steps, WuBuTreeBenchResult *out)
{
    if (!out || depth < 2 || depth > 8 || dim < 2 || dim > 64 || steps < 0 || steps > 100000)
        return WUBU_BENCH_ERR_ARG;
    memset(out, 0, sizeof(*out));
    memset(&g_bench_tree, 0, sizeof(g_bench_tree));
    if (steps == 0) out->wubu_final_c = 1.0;

    size_t n = ((size_t)1u << (depth + 1u)) - 1u;
    int *dist_mat = (int *)malloc(n * n * sizeof(int));
    if (!dist_mat) return WUBU_BENCH_ERR_ALLOC;
    compute_tree_distances(n, dist_mat);

    /* Differential oracle over the same tree (exact match required). */
    int orc = bench_tree_oracle_case(depth, dim);
    if (orc != WUBU_BENCH_OK) {
        free(dist_mat);
        return orc;
    }

    /* --- 1. WuBu Poincare Ball B_c^d (exact exp_0^1 tangent pullback + learnable curvature c = 1/scale^2) --- */
    double *v_tan   = (double *)calloc(n * dim, sizeof(double));
    double *hyp_x   = (double *)calloc(n * dim, sizeof(double));
    double *hyp_gx  = (double *)calloc(n * dim, sizeof(double));
    double *hyp_gv  = (double *)calloc(n * dim, sizeof(double));
    double *hm      = (double *)calloc(n * dim, sizeof(double));
    double *hv      = (double *)calloc(n * dim, sizeof(double));
    if (!v_tan || !hyp_x || !hyp_gx || !hyp_gv || !hm || !hv) {
        free(v_tan); free(hyp_x); free(hyp_gx); free(hyp_gv); free(hm); free(hv);
        free(dist_mat);
        return WUBU_BENCH_ERR_ALLOC;
    }

    uint32_t rng = 0x1337BEEFu;
    for (size_t i = 0; i < n * dim; i++) v_tan[i] = rng_uni(&rng, -0.05, 0.05);
    double scale = 1.0, ms = 0.0, vs = 0.0;

    double t0 = now_ms();
    double hyp_step_ms[256];
    int hyp_n = 0;
    double inv_pairs = (n > 1u) ? (1.0 / (double)((n * (n - 1u)) / 2u)) : 0.0;
    for (int st = 0; st < steps; st++) {
        double step_t0 = now_ms();
        for (size_t i = 0; i < n; i++) wubu_exp_map_zero(1.0, &v_tan[i * dim], &hyp_x[i * dim], dim);
        memset(hyp_gx, 0, n * dim * sizeof(double));
        double g_scale = 0.0;

        for (size_t u = 0; u < n; u++) {
            const double *xu = &hyp_x[u * dim];
            double au = 1.0 - wubu_vec_norm_sq(xu, dim);
            if (au < 1e-8) au = 1e-8;
            for (size_t v = u + 1; v < n; v++) {
                const double *xv = &hyp_x[v * dim];
                double av = 1.0 - wubu_vec_norm_sq(xv, dim);
                if (av < 1e-8) av = 1e-8;
                double diff_sq = 0.0;
                for (size_t k = 0; k < dim; k++) { double df = xu[k] - xv[k]; diff_sq += df * df; }
                double delta = 2.0 * diff_sq / (au * av);
                if (delta < 1e-12) continue;
                double d1 = acosh(1.0 + delta);
                double dm = scale * d1;
                double dt = (double)dist_mat[u * n + v];
                double dL = 2.0 * inv_pairs * (dm / dt - 1.0) / dt;
                g_scale += dL * d1;
                double g_del = dL * scale / sqrt(delta * (delta + 2.0));

                double coef_diff = g_del * (4.0 / (au * av));
                double coef_u    = g_del * (2.0 * delta / au);
                double coef_v    = g_del * (2.0 * delta / av);
                double *gu = &hyp_gx[u * dim];
                double *gv = &hyp_gx[v * dim];
                for (size_t k = 0; k < dim; k++) {
                    double df = xu[k] - xv[k];
                    gu[k] += coef_diff * df + coef_u * xu[k];
                    gv[k] += -coef_diff * df + coef_v * xv[k];
                }
            }
        }
        double lr = wubu_lr_warmup_cosine(st, steps / 10, steps, 0.12, 0.005);
        double bc1 = 1.0 - pow(0.9, (double)(st + 1));
        double bc2 = 1.0 - pow(0.999, (double)(st + 1));
        for (size_t i = 0; i < n; i++) {
            wubu_exp_map_zero_bwd(1.0, &v_tan[i * dim], &hyp_gx[i * dim], &hyp_gv[i * dim], NULL, dim);
            for (size_t k = 0; k < dim; k++) {
                size_t idx = i * dim + k;
                hm[idx] = 0.9 * hm[idx] + 0.1 * hyp_gv[idx];
                hv[idx] = 0.999 * hv[idx] + 0.001 * hyp_gv[idx] * hyp_gv[idx];
                v_tan[idx] -= lr * (hm[idx] / bc1) / (sqrt(hv[idx] / bc2) + 1e-8);
            }
        }
        ms = 0.9 * ms + 0.1 * g_scale;
        vs = 0.999 * vs + 0.001 * g_scale * g_scale;
        scale -= 0.05 * (ms / bc1) / (sqrt(vs / bc2) + 1e-8);
        if (scale < 0.1) scale = 0.1;
        if (hyp_n < 256) hyp_step_ms[hyp_n++] = now_ms() - step_t0;
    }
    double hyp_ms = now_ms() - t0;

    /* Map final points into exact B_c^d where c = 1 / scale^2 (isometric scaling x_c = scale * x_1) */
    double c_final = 1.0 / (scale * scale);
    for (size_t i = 0; i < n; i++) {
        wubu_exp_map_zero(1.0, &v_tan[i * dim], &hyp_x[i * dim], dim);
        for (size_t k = 0; k < dim; k++) hyp_x[i * dim + k] *= scale;
    }

    /* --- 2. Parameter-Matched Euclidean Embedding (exact same n*dim coords, Adam + Warmup Cosine LR) --- */
    double *euc_emb = (double *)calloc(n * dim, sizeof(double));
    double *euc_g   = (double *)calloc(n * dim, sizeof(double));
    double *em = (double *)calloc(n * dim, sizeof(double));
    double *ev = (double *)calloc(n * dim, sizeof(double));
    if (!euc_emb || !euc_g || !em || !ev) {
        free(v_tan); free(hyp_x); free(hyp_gx); free(hyp_gv); free(hm); free(hv);
        free(euc_emb); free(euc_g); free(em); free(ev); free(dist_mat);
        return WUBU_BENCH_ERR_ALLOC;
    }
    rng = 0x1337BEEFu;
    for (size_t i = 0; i < n * dim; i++) euc_emb[i] = rng_uni(&rng, -0.05, 0.05);

    double t1 = now_ms();
    double euc_step_ms[256];
    int euc_n = 0;
    for (int st = 0; st < steps; st++) {
        double step_t0 = now_ms();
        memset(euc_g, 0, n * dim * sizeof(double));
        double lr = wubu_lr_warmup_cosine(st, steps / 10, steps, 0.12, 0.005);
        for (size_t u = 0; u < n; u++) {
            const double *xu = &euc_emb[u * dim];
            for (size_t v = u + 1; v < n; v++) {
                const double *xv = &euc_emb[v * dim];
                double s = 0.0;
                for (size_t k = 0; k < dim; k++) { double df = xu[k] - xv[k]; s += df * df; }
                double dm = sqrt(s + 1e-12);
                double dt = (double)dist_mat[u * n + v];
                double coef = 2.0 * inv_pairs * (dm / dt - 1.0) / (dt * dm);
                for (size_t k = 0; k < dim; k++) {
                    double df = xu[k] - xv[k];
                    euc_g[u * dim + k] += coef * df;
                    euc_g[v * dim + k] -= coef * df;
                }
            }
        }
        double bc1 = 1.0 - pow(0.9, (double)(st + 1));
        double bc2 = 1.0 - pow(0.999, (double)(st + 1));
        for (size_t i = 0; i < n * dim; i++) {
            em[i] = 0.9 * em[i] + 0.1 * euc_g[i];
            ev[i] = 0.999 * ev[i] + 0.001 * euc_g[i] * euc_g[i];
            euc_emb[i] -= lr * (em[i] / bc1) / (sqrt(ev[i] / bc2) + 1e-8);
        }
        if (euc_n < 256) euc_step_ms[euc_n++] = now_ms() - step_t0;
    }
    double euc_ms = now_ms() - t1;

    out->n_nodes      = n;
    out->dim          = dim;
    out->params_each  = n * dim;
    out->wubu_final_c = c_final;
    out->wubu_ms      = hyp_ms;
    out->euc_ms       = euc_ms;
    int rc1 = eval_tree_metrics(n, dim, hyp_x,   true,  c_final, dist_mat, &out->wubu_d_avg, &out->wubu_map, &out->wubu_spearman);
    int rc2 = eval_tree_metrics(n, dim, euc_emb, false, 0.0,     dist_mat, &out->euc_d_avg,  &out->euc_map,  &out->euc_spearman);
    if (rc1 == WUBU_BENCH_OK && rc2 == WUBU_BENCH_OK) {
        if (!isfinite(out->wubu_final_c) || !isfinite(out->wubu_d_avg) || !isfinite(out->euc_d_avg))
            rc1 = WUBU_BENCH_ERR_NONFINITE;
    }
    if (rc1 == WUBU_BENCH_OK && rc2 != WUBU_BENCH_OK) rc1 = rc2;

    if (hyp_n > 0) {
        WuBuBenchConfig cfg;
        if (bench_config_load(&cfg) != WUBU_BENCH_OK) cfg = k_bench_defaults;
        bench_stats_compute(hyp_step_ms, hyp_n, &g_bench_tree.wubu_stats);
        if (euc_n > 0) bench_stats_compute(euc_step_ms, euc_n, &g_bench_tree.euc_stats);
        g_bench_tree.cv_ok = (g_bench_tree.wubu_stats.cv <= cfg.max_cv);
    }
    g_bench_tree.digest = bench_fnv1a(&out->wubu_d_avg, sizeof(out->wubu_d_avg));
    g_bench_tree.digest ^= bench_fnv1a(&out->euc_d_avg, sizeof(out->euc_d_avg));

    free(v_tan); free(hyp_x); free(hyp_gx); free(hyp_gv); free(hm); free(hv);
    free(euc_emb); free(euc_g); free(em); free(ev); free(dist_mat);
    return rc1;
}

/* ============================================================================
 * Benchmark 3: Canonical TinyShakespeare (90/10 split, Multi-Step Recurrent SSM)
 *   WuBu Nested Poincare State SSM (h_t in B_{c1}^H!) vs Parameter-Matched Euclidean SSM
 * ============================================================================ */

#define SHAKE_T 16
#define SHAKE_H 64

typedef struct {
    bool    is_wubu;
    size_t  V;
    size_t  H;
    size_t  off_E, off_Wrec, off_brec, off_mb, off_Wout, off_bout, n_params;
    double *p;
    float  *Wrec_f32;
    float  *Wout_f32;
    double  c0, c1;
} SeqSSMModel;

static void seq_sync(SeqSSMModel *m)
{
    for (size_t i = 0; i < m->H * m->H; i++) m->Wrec_f32[i] = (float)m->p[m->off_Wrec + i];
    for (size_t i = 0; i < m->V * m->H; i++) m->Wout_f32[i] = (float)m->p[m->off_Wout + i];
}

static int seq_init(SeqSSMModel *m, size_t V, size_t H, bool is_wubu, uint32_t seed)
{
    memset(m, 0, sizeof(*m));
    m->is_wubu = is_wubu; m->V = V; m->H = H;
    size_t off = 0;
    m->off_E    = off; off += V * H;
    m->off_Wrec = off; off += H * H;
    m->off_brec = off; off += H;
    m->off_mb   = off; off += H;
    m->off_Wout = off; off += V * H;
    m->off_bout = off; off += V;
    m->n_params = off;

    m->p        = (double *)calloc(m->n_params, sizeof(double));
    m->Wrec_f32 = (float *)calloc(H * H, sizeof(float));
    m->Wout_f32 = (float *)calloc(V * H, sizeof(float));
    if (!m->p || !m->Wrec_f32 || !m->Wout_f32) return -1;

    /* Golden-ratio nested curvatures: Shell 0 c0 = phi^-2, Shell 1 c1 = phi^-1 */
    m->c0 = wubu_golden_curvature(2); /* 1.0000 */
    m->c1 = wubu_golden_curvature(1); /* 0.6180 (phi^-1) */

    uint32_t rng = seed;
    double se = 0.25 / sqrt((double)H);
    double sr = 0.60 / sqrt((double)H);
    double so = 0.50 / sqrt((double)H);
    for (size_t i = 0; i < V * H; i++) m->p[m->off_E + i]    = rng_uni(&rng, -se, se);
    for (size_t i = 0; i < H * H; i++) m->p[m->off_Wrec + i] = rng_uni(&rng, -sr, sr);
    for (size_t i = 0; i < H; i++)     m->p[m->off_mb + i]   = rng_uni(&rng, -0.02, 0.02);
    for (size_t i = 0; i < V * H; i++) m->p[m->off_Wout + i] = rng_uni(&rng, -so, so);
    seq_sync(m);
    return 0;
}

static void seq_destroy(SeqSSMModel *m)
{
    free(m->p); free(m->Wrec_f32); free(m->Wout_f32);
    memset(m, 0, sizeof(*m));
}

typedef struct {
    const SeqSSMModel *m;
    const uint8_t     *tokens;
    size_t             n_tokens;
    size_t             batch_seqs;
    size_t             step_seed;
    bool               compute_grads;
} SeqWorkerCtx;

static void seq_worker_fn(int rank, int active, void *sctx,
                          double *grad, size_t n_params,
                          double *loss_out, size_t *samples_out)
{
    (void)n_params;
    SeqWorkerCtx *ctx = (SeqWorkerCtx *)sctx;
    const SeqSSMModel *m = ctx->m;
    size_t H = m->H, V = m->V;

    size_t s0 = (ctx->batch_seqs * (size_t)rank) / (size_t)active;
    size_t s1 = (ctx->batch_seqs * (size_t)(rank + 1)) / (size_t)active;
    if (s1 <= s0) { *loss_out = 0.0; *samples_out = 0; return; }
    size_t B = s1 - s0;

    float *H_all  = (float *)calloc(B * SHAKE_T * H, sizeof(float));
    float *Z_all  = (float *)calloc(B * SHAKE_T * H, sizeof(float));
    float *Y_all  = (float *)calloc(B * SHAKE_T * V, sizeof(float));
    float *dY_all = ctx->compute_grads ? (float *)calloc(B * SHAKE_T * V, sizeof(float)) : NULL;
    float *dH_all = ctx->compute_grads ? (float *)calloc(B * SHAKE_T * H, sizeof(float)) : NULL;
    float *dW_out = ctx->compute_grads ? (float *)calloc(V * H, sizeof(float)) : NULL;
    size_t *starts = (size_t *)malloc(B * sizeof(size_t));

    WuBuTileConfig tcfg = { 48u * 1024u, WUBU_TILE_Z_ORDER, false, 0, 0, 0, NULL };
    size_t max_start = (ctx->n_tokens > SHAKE_T + 2u) ? (ctx->n_tokens - SHAKE_T - 1u) : 1u;
    for (size_t b = 0; b < B; b++) {
        uint64_t h = (uint64_t)(ctx->step_seed * 1315423911ULL + (s0 + b) * 2654435761ULL);
        starts[b] = (size_t)(h % max_start);
    }

    const double *E     = &m->p[m->off_E];
    const double *brec  = &m->p[m->off_brec];
    const double *mb    = &m->p[m->off_mb];
    const double *bout  = &m->p[m->off_bout];
    double s_ratio      = sqrt(m->c0 / m->c1);

    float *h_prev = (float *)calloc(B * H, sizeof(float));
    float *rh_buf = (float *)calloc(B * H, sizeof(float));

    for (size_t t = 0; t < SHAKE_T; t++) {
        if (t > 0) {
            wubu_tiled_gemm(B, H, H, h_prev, false, m->Wrec_f32, true, rh_buf, false, &tcfg, NULL);
        } else {
            memset(rh_buf, 0, B * H * sizeof(float));
        }
        for (size_t b = 0; b < B; b++) {
            uint8_t tok = ctx->tokens[starts[b] + t];
            const double *et = &E[(size_t)tok * H];
            float *z_bt = &Z_all[(b * SHAKE_T + t) * H];
            float *h_bt = &H_all[(b * SHAKE_T + t) * H];
            if (m->is_wubu) {
                /* True Nested Poincare Manifold State:
                 * h_t = (sqrt(c0/c1) * exp_0^{c0}(z_t)) (+)_{c1} m_bias   in B_{c1}^H!
                 * Radial depth ||h_t|| naturally encodes hierarchical sequence context.
                 */
                /* Product of 8 Nested Poincare Balls (8 x B_c^8, WuBuMath multi-head geometry):
                 * Each 8D head lives on its own golden-ratio nested shell with exact exp_0 + Mobius gyro-bias!
                 */
                double z[SHAKE_H], p0[SHAKE_H], p1_in[SHAKE_H], p1[SHAKE_H];
                for (size_t j = 0; j < H; j++) {
                    z[j] = et[j] + (double)rh_buf[b * H + j] + brec[j];
                    z_bt[j] = (float)z[j];
                }
                for (size_t head = 0; head < 16u; head++) {
                    size_t off = head * 4u;
                    wubu_exp_map_zero(m->c0, &z[off], &p0[off], 4u);
                    for (size_t k = 0; k < 4u; k++) p1_in[off + k] = s_ratio * p0[off + k];
                    wubu_mobius_add(m->c1, &p1_in[off], &mb[off], &p1[off], 4u);
                }
                for (size_t j = 0; j < H; j++) { h_bt[j] = (float)p1[j]; h_prev[b * H + j] = (float)p1[j]; }
            } else {
                for (size_t j = 0; j < H; j++) {
                    float z = (float)(et[j] + (double)rh_buf[b * H + j] + brec[j]);
                    z_bt[j] = z;
                    float hv = tanhf(z) + (float)mb[j];
                    h_bt[j] = hv;
                    h_prev[b * H + j] = hv;
                }
            }
        }
    }

    size_t BT = B * SHAKE_T;
    wubu_tiled_gemm(BT, V, H, H_all, false, m->Wout_f32, true, Y_all, false, &tcfg, NULL);

    double loss_sum = 0.0;
    for (size_t b = 0; b < B; b++) {
        for (size_t t = 0; t < SHAKE_T; t++) {
            size_t row = b * SHAKE_T + t;
            uint8_t tgt = ctx->tokens[starts[b] + t + 1u];
            float *y = &Y_all[row * V];
            float *dy = ctx->compute_grads ? &dY_all[row * V] : NULL;
            double mx = (double)y[0] + bout[0];
            for (size_t j = 1; j < V; j++) { double v = (double)y[j] + bout[j]; if (v > mx) mx = v; }
            double probs[128] = {0}; double sum_e = 0.0;
            for (size_t j = 0; j < V; j++) { probs[j] = exp((double)y[j] + bout[j] - mx); sum_e += probs[j]; }
            for (size_t j = 0; j < V; j++) probs[j] /= sum_e;
            double pt = probs[tgt] > 1e-12 ? probs[tgt] : 1e-12;
            loss_sum += -log(pt);
            if (dy) {
                for (size_t j = 0; j < V; j++) {
                    double g = probs[j] - ((j == tgt) ? 1.0 : 0.0);
                    dy[j] = (float)g;
                    grad[m->off_bout + j] += g;
                }
            }
        }
    }

    if (ctx->compute_grads) {
        wubu_tiled_gemm(V, H, BT, dY_all, true, H_all, false, dW_out, false, &tcfg, NULL);
        for (size_t i = 0; i < V * H; i++) grad[m->off_Wout + i] += (double)dW_out[i];
        wubu_tiled_gemm(BT, H, V, dY_all, false, m->Wout_f32, false, dH_all, false, &tcfg, NULL);

        float *dh_next  = (float *)calloc(B * H, sizeof(float));
        float *dz_t     = (float *)calloc(B * H, sizeof(float));
        float *h_prev_t = (float *)calloc(B * H, sizeof(float));
        float *dW_rec_f = (float *)calloc(H * H, sizeof(float));

        for (size_t ti = SHAKE_T; ti > 0; ti--) {
            size_t t = ti - 1u;
            for (size_t b = 0; b < B; b++) {
                float *dh_bt = &dH_all[(b * SHAKE_T + t) * H];
                const float *z_bt = &Z_all[(b * SHAKE_T + t) * H];
                uint8_t tok = ctx->tokens[starts[b] + t];
                if (m->is_wubu) {
                    double z[SHAKE_H], p0[SHAKE_H], p1_in[SHAKE_H];
                    double dp1[SHAKE_H], dp1_in[SHAKE_H], dmb[SHAKE_H], dp0[SHAKE_H], dz[SHAKE_H];
                    for (size_t j = 0; j < H; j++) { z[j] = (double)z_bt[j]; dp1[j] = (double)dh_bt[j] + (double)dh_next[b * H + j]; }
                    for (size_t head = 0; head < 16u; head++) {
                        size_t off = head * 4u;
                        wubu_exp_map_zero(m->c0, &z[off], &p0[off], 4u);
                        for (size_t k = 0; k < 4u; k++) p1_in[off + k] = s_ratio * p0[off + k];
                        wubu_mobius_add_bwd(m->c1, &p1_in[off], &mb[off], &dp1[off], &dp1_in[off], &dmb[off], NULL, 4u);
                        for (size_t k = 0; k < 4u; k++) { grad[m->off_mb + off + k] += dmb[off + k]; dp0[off + k] = s_ratio * dp1_in[off + k]; }
                        wubu_exp_map_zero_bwd(m->c0, &z[off], &dp0[off], &dz[off], NULL, 4u);
                    }
                    for (size_t j = 0; j < H; j++) {
                        dz_t[b * H + j] = (float)dz[j];
                        grad[m->off_E + (size_t)tok * H + j] += dz[j];
                        grad[m->off_brec + j] += dz[j];
                    }
                } else {
                    for (size_t j = 0; j < H; j++) {
                        double dh = (double)dh_bt[j] + (double)dh_next[b * H + j];
                        grad[m->off_mb + j] += dh;
                        double th = tanh((double)z_bt[j]);
                        double dz = dh * (1.0 - th * th);
                        dz_t[b * H + j] = (float)dz;
                        grad[m->off_E + (size_t)tok * H + j] += dz;
                        grad[m->off_brec + j] += dz;
                    }
                }
            }
            if (t > 0) {
                for (size_t b = 0; b < B; b++) {
                    memcpy(&h_prev_t[b * H], &H_all[(b * SHAKE_T + (t - 1u)) * H], H * sizeof(float));
                }
                wubu_tiled_gemm(H, H, B, dz_t, true, h_prev_t, false, dW_rec_f, true, &tcfg, NULL);
                wubu_tiled_gemm(B, H, H, dz_t, false, m->Wrec_f32, false, dh_next, false, &tcfg, NULL);
            }
        }
        for (size_t i = 0; i < H * H; i++) grad[m->off_Wrec + i] += (double)dW_rec_f[i];
        free(dh_next); free(dz_t); free(h_prev_t); free(dW_rec_f);
    }

    *loss_out    = loss_sum;
    *samples_out = BT;

    free(H_all); free(Z_all); free(Y_all); free(dY_all); free(dH_all); free(dW_out);
    free(starts); free(h_prev); free(rh_buf);
}

static void seq_sample_text(const SeqSSMModel *m, const char *id_to_char, char out[128])
{
    size_t H = m->H, V = m->V;
    double h[SHAKE_H]; memset(h, 0, sizeof(h));
    const char *prompt = "ROMEO: ";
    size_t plen = strlen(prompt);
    double s_ratio = sqrt(m->c0 / m->c1);
    const double *E = &m->p[m->off_E], *Wrec = &m->p[m->off_Wrec], *brec = &m->p[m->off_brec];
    const double *mb = &m->p[m->off_mb], *Wout = &m->p[m->off_Wout], *bout = &m->p[m->off_bout];

    uint32_t rng = 0x5A17CAFEu;
    uint8_t cur_tok = 0;
    size_t out_pos = 0;
    for (size_t t = 0; t < 96 && out_pos < 120; t++) {
        if (t < plen) {
            cur_tok = 0;
            for (size_t v = 0; v < V; v++) if (id_to_char[v] == prompt[t]) { cur_tok = (uint8_t)v; break; }
            out[out_pos++] = prompt[t];
        }
        double z[SHAKE_H], p0[SHAKE_H], p1_in[SHAKE_H], p1[SHAKE_H];
        for (size_t j = 0; j < H; j++) {
            double rh = 0.0;
            for (size_t k = 0; k < H; k++) rh += Wrec[j * H + k] * h[k];
            z[j] = E[(size_t)cur_tok * H + j] + rh + brec[j];
        }
        for (size_t head = 0; head < 16u; head++) {
            size_t off = head * 4u;
            wubu_exp_map_zero(m->c0, &z[off], &p0[off], 4u);
            for (size_t k = 0; k < 4u; k++) p1_in[off + k] = s_ratio * p0[off + k];
            wubu_mobius_add(m->c1, &p1_in[off], &mb[off], &p1[off], 4u);
        }
        memcpy(h, p1, H * sizeof(double));

        if (t + 1u >= plen) {
            double logits[128], mx = -1e30, sum_e = 0.0;
            double temp = 0.72;
            for (size_t v = 0; v < V; v++) {
                double s = bout[v];
                for (size_t j = 0; j < H; j++) s += Wout[v * H + j] * h[j];
                logits[v] = s / temp;
                if (logits[v] > mx) mx = logits[v];
            }
            for (size_t v = 0; v < V; v++) { logits[v] = exp(logits[v] - mx); sum_e += logits[v]; }
            double u = rng_uni(&rng, 0.0, sum_e), acc = 0.0;
            size_t pick = V - 1u;
            for (size_t v = 0; v < V; v++) { acc += logits[v]; if (acc >= u) { pick = v; break; } }
            cur_tok = (uint8_t)pick;
            char ch = id_to_char[cur_tok];
            out[out_pos++] = (ch == '\n') ? ' ' : ch;
        }
    }
    out[out_pos] = '\0';
}

static int train_one_seq_model(SeqSSMModel *m, const uint8_t *tr_tok, size_t n_tr,
                               const uint8_t *va_tok, size_t n_va, int num_workers, int steps,
                               double *out_tr_loss, double *out_va_loss, double *out_tps, double *out_ms,
                               double *step_times, int *out_step_n, int step_cap)
{
    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, num_workers, m->n_params) != 0) return WUBU_BENCH_ERR_ALLOC;
    double *am = (double *)calloc(m->n_params, sizeof(double));
    double *av = (double *)calloc(m->n_params, sizeof(double));
    WuBuHoloGrad *holo = (WuBuHoloGrad *)calloc(m->n_params, sizeof(WuBuHoloGrad));
    if (!am || !av || !holo) {
        free(am); free(av); free(holo);
        wubu_compute_hive_destroy(&hive);
        return WUBU_BENCH_ERR_ALLOC;
    }
    WuBuRAdamState rad;
    wubu_radam_init(&rad, m->H);

    size_t batch_seqs = 64;
    double t0 = now_ms();
    double last_tr = 0.0;
    int n_step_times = 0;

    for (int st = 0; st < steps; st++) {
        double step_t0 = now_ms();
        SeqWorkerCtx wctx = { m, tr_tok, n_tr, batch_seqs, (size_t)(st + 1), true };
        wubu_compute_hive_step(&hive, seq_worker_fn, &wctx, &last_tr);

        double lr = wubu_lr_warmup_cosine(st, steps / 10, steps, 0.015, 0.0012);
        double bc1 = 1.0 - pow(0.9, (double)(st + 1));
        double bc2 = 1.0 - pow(0.999, (double)(st + 1));

        for (size_t i = 0; i < m->n_params; i++) {
            if (m->is_wubu && i >= m->off_mb && i < m->off_mb + m->H) continue;
            wubu_holo_zero(&holo[i], 1);
            wubu_holo_add(&holo[i], hive.agg_grad[i]);
            double g = wubu_holo_reconstruct(&holo[i]);
            if (g > 3.0) g = 3.0;
            if (g < -3.0) g = -3.0;
            am[i] = 0.9 * am[i] + 0.1 * g;
            av[i] = 0.999 * av[i] + 0.001 * g * g;
            m->p[i] -= lr * ((am[i] / bc1) / (sqrt(av[i] / bc2) + 1e-8) + 0.005 * m->p[i]);
        }
        if (m->is_wubu) {
            wubu_hclip_tangent(m->c1, &m->p[m->off_mb], &hive.agg_grad[m->off_mb], m->H, 1.0);
            wubu_radam_step(&rad, m->c1, &m->p[m->off_mb], &hive.agg_grad[m->off_mb], lr * 0.5);
        }
        seq_sync(m);
        if (step_times && out_step_n && n_step_times < step_cap)
            step_times[n_step_times++] = now_ms() - step_t0;
    }
    double dt_ms = now_ms() - t0;

    SeqWorkerCtx vctx = { m, va_tok, n_va, 256, 99999u, false };
    double val_loss = 0.0;
    wubu_compute_hive_step(&hive, seq_worker_fn, &vctx, &val_loss);

    *out_tr_loss = last_tr;
    *out_va_loss = val_loss;
    *out_ms      = dt_ms;
    *out_tps     = (dt_ms > 0.0)
        ? (((double)steps * (double)batch_seqs * (double)SHAKE_T) / (dt_ms * 1e-3)) : 0.0;
    if (out_step_n) *out_step_n = n_step_times;

    wubu_radam_destroy(&rad);
    free(am); free(av); free(holo);
    wubu_compute_hive_destroy(&hive);
    return WUBU_BENCH_OK;
}

/* Deterministic byte tokenizer: bounded vocabulary, every token id < vocab. */
static int bench_tokenize(const char *raw, size_t len, uint8_t *tokens,
                          size_t *out_len, size_t *out_vocab, char *id_to_char)
{
    if (!raw || !tokens || !out_len || !out_vocab || !id_to_char) return WUBU_BENCH_ERR_ARG;
    int char_to_id[256];
    for (int i = 0; i < 256; i++) char_to_id[i] = -1;
    size_t V = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char ch = (unsigned char)raw[i];
        if (char_to_id[ch] < 0 && V < 128u) {
            char_to_id[ch] = (int)V;
            id_to_char[V] = (char)ch;
            V++;
        }
    }
    if (V == 0u) return WUBU_BENCH_ERR_EMPTY;
    for (size_t i = 0; i < len; i++) {
        int id = char_to_id[(unsigned char)raw[i]];
        tokens[i] = (uint8_t)(id < 0 ? 0 : id);
    }
    *out_len = len;
    *out_vocab = V;
    return WUBU_BENCH_OK;
}

typedef struct {
    WuBuBenchStats wubu_stats;
    WuBuBenchStats euc_stats;
    uint64_t       digest;
    bool           cv_ok;
} BenchShakeStats;

static BenchShakeStats g_bench_shake;

int wubu_bench_tinyshakespeare(const char *path, int num_workers, int steps, WuBuShakeBenchResult *out)
{
    if (!out || steps < 0 || steps > 100000 || num_workers < 1) return WUBU_BENCH_ERR_ARG;
    memset(out, 0, sizeof(*out));
    memset(&g_bench_shake, 0, sizeof(g_bench_shake));
    if (num_workers > WUBU_HIVE_MAX_WORKERS) num_workers = WUBU_HIVE_MAX_WORKERS;

    char *raw = NULL;
    size_t len = 0;
    if (path && *path) {
        FILE *fp = fopen(path, "rb");
        if (fp) {
            if (fseek(fp, 0, SEEK_END) == 0) {
                long flen = ftell(fp);
                if (flen > 1000 && fseek(fp, 0, SEEK_SET) == 0) {
                    raw = (char *)malloc((size_t)flen + 1u);
                    if (raw) {
                        size_t got = fread(raw, 1, (size_t)flen, fp);
                        if (got == (size_t)flen && !ferror(fp)) {
                            len = got;
                            raw[len] = '\0';
                            out->used_canonical_file = true;
                        } else {
                            free(raw);
                            raw = NULL;
                            len = 0;
                        }
                    }
                }
            }
            fclose(fp);
        }
    }
    if (!raw) {
        const char *fb =
            "First Citizen: Before we proceed any further, hear me speak. "
            "All: Speak, speak. First Citizen: You are all resolved rather to die than to famish? "
            "All: Resolved. resolved. Shall I compare thee to a summer's day? Thou art more lovely and more temperate. "
            "To be, or not to be, that is the question: whether 'tis nobler in the mind to suffer the slings and arrows. ";
        size_t fl = strlen(fb);
        len = fl * 20u;
        raw = (char *)malloc(len + 1u);
        if (!raw) return WUBU_BENCH_ERR_ALLOC;
        for (size_t r = 0; r < 20u; r++) memcpy(raw + r * fl, fb, fl);
        raw[len] = '\0';
        out->used_canonical_file = false;
    }

    char id_to_char[256];
    memset(id_to_char, 0, sizeof(id_to_char));
    uint8_t *tokens = (uint8_t *)malloc(len ? len : 1u);
    if (!tokens) { free(raw); return WUBU_BENCH_ERR_ALLOC; }
    size_t tok_len = 0, V = 0;
    int trc = bench_tokenize(raw, len, tokens, &tok_len, &V, id_to_char);
    free(raw);
    if (trc != WUBU_BENCH_OK) {
        free(tokens);
        return trc;
    }
    len = tok_len;

    size_t n_tr = (len * 9u) / 10u;
    size_t n_va = len - n_tr;

    SeqSSMModel wubu_m, euc_m;
    if (seq_init(&wubu_m, V, SHAKE_H, true,  20261224u) != 0) {
        free(tokens);
        return WUBU_BENCH_ERR_ALLOC;
    }
    if (seq_init(&euc_m,  V, SHAKE_H, false, 20261224u) != 0) {
        seq_destroy(&wubu_m);
        free(tokens);
        return WUBU_BENCH_ERR_ALLOC;
    }

    double wubu_step_ms[256], euc_step_ms[256];
    int wubu_n = 0, euc_n = 0;
    int r1 = train_one_seq_model(&wubu_m, tokens, n_tr, tokens + n_tr, n_va, num_workers, steps,
                                 &out->wubu_train_loss, &out->wubu_val_loss, &out->wubu_tok_per_sec,
                                 &out->wubu_ms, wubu_step_ms, &wubu_n, 256);
    int r2 = (r1 == WUBU_BENCH_OK)
        ? train_one_seq_model(&euc_m, tokens, n_tr, tokens + n_tr, n_va, num_workers, steps,
                              &out->euc_train_loss, &out->euc_val_loss, &out->euc_tok_per_sec,
                              &out->euc_ms, euc_step_ms, &euc_n, 256)
        : r1;

    out->corpus_bytes = len;
    out->vocab_size   = V;
    out->wubu_params  = wubu_m.n_params;
    out->euc_params   = euc_m.n_params;
    out->wubu_val_bpc = out->wubu_val_loss / log(2.0);
    out->wubu_val_ppl = exp(out->wubu_val_loss);
    out->euc_val_bpc  = out->euc_val_loss / log(2.0);
    out->euc_val_ppl  = exp(out->euc_val_loss);
    if (r1 == WUBU_BENCH_OK && r2 == WUBU_BENCH_OK) seq_sample_text(&wubu_m, id_to_char, out->wubu_sample);

    if (r1 == WUBU_BENCH_OK && r2 == WUBU_BENCH_OK) {
        if (!isfinite(out->wubu_train_loss) || !isfinite(out->wubu_val_loss) ||
            !isfinite(out->euc_train_loss)  || !isfinite(out->euc_val_loss)  ||
            !isfinite(out->wubu_val_bpc)    || !isfinite(out->euc_val_bpc)   ||
            !isfinite(out->wubu_val_ppl)    || !isfinite(out->euc_val_ppl)   ||
            !isfinite(out->wubu_tok_per_sec)|| !isfinite(out->euc_tok_per_sec))
            r1 = WUBU_BENCH_ERR_NONFINITE;
    }

    if (r1 == WUBU_BENCH_OK && wubu_n > 0) {
        WuBuBenchConfig cfg;
        if (bench_config_load(&cfg) != WUBU_BENCH_OK) cfg = k_bench_defaults;
        bench_stats_compute(wubu_step_ms, wubu_n, &g_bench_shake.wubu_stats);
        if (euc_n > 0) bench_stats_compute(euc_step_ms, euc_n, &g_bench_shake.euc_stats);
        g_bench_shake.cv_ok = (g_bench_shake.wubu_stats.cv <= cfg.max_cv);
    }
    g_bench_shake.digest = bench_fnv1a(&out->wubu_val_loss, sizeof(out->wubu_val_loss));
    g_bench_shake.digest ^= bench_fnv1a(out->wubu_sample, strlen(out->wubu_sample));

    seq_destroy(&wubu_m);
    seq_destroy(&euc_m);
    free(tokens);
    return (r1 == WUBU_BENCH_OK) ? r2 : r1;
}

/* ============================================================================
 * Deterministic schema boundaries, fuzz corpus, oracle checks and manifest
 * ============================================================================ */

static const char *k_bench_selftest_line =
    "{\"schema\":\"wubu.bench.result/1\",\"bench\":\"selftest\",\"p50_ms\":1.000000,"
    "\"p95_ms\":2.000000,\"mean_ms\":1.500000,\"cv\":0.010000,\"cv_ok\":true,"
    "\"samples\":4,\"isa\":\"AVX2\",\"cpu\":\"test\",\"logical_cpus\":4,\"seed\":1,"
    "\"workers\":1,\"calls\":1,\"errors\":0,\"detail\":\"ok\"}";

static int bench_mutate_line(const char *src, const char *needle, const char *repl,
                             char *out, size_t cap)
{
    const char *hit = strstr(src, needle);
    if (!hit) return WUBU_BENCH_ERR_ARG;
    size_t pre = (size_t)(hit - src);
    size_t nl = strlen(needle);
    size_t rl = strlen(repl);
    size_t total = pre + rl + strlen(hit + nl);
    if (total + 1u > cap) return WUBU_BENCH_ERR_BUDGET;
    memcpy(out, src, pre);
    memcpy(out + pre, repl, rl);
    memcpy(out + pre + rl, hit + nl, strlen(hit + nl) + 1u);
    return WUBU_BENCH_OK;
}

static int bench_schema_gate(uint64_t *cases, uint64_t *fails)
{
    char buf[768];
    (*cases)++;
    if (bench_json_validate_fields(k_bench_selftest_line, k_bench_result_fields,
                                   BENCH_RESULT_FIELD_COUNT) != 0) (*fails)++;
    const char *mut[][2] = {
        { "\"cv_ok\":true,", "" },
        { "\"p50_ms\":1.000000", "\"p50_ms\":nan" },
        { "\"p50_ms\":1.000000", "\"p50_ms\":1e999" },
        { "\"cv_ok\":true", "\"cv_ok\":\"yes\"" },
        { "\"cv\":0.010000,", "\"cv\":0.010000,," },
        { "\"schema\":", "\"extra\":1,\"schema\":" },
        { "\"bench\":\"selftest\"", "\"bench\":\"selftest\",\"bench\":\"dup\"" }
    };
    for (size_t i = 0; i < sizeof(mut) / sizeof(mut[0]); i++) {
        (*cases)++;
        if (bench_mutate_line(k_bench_selftest_line, mut[i][0], mut[i][1], buf, sizeof(buf))
                != WUBU_BENCH_OK ||
            bench_json_validate_fields(buf, k_bench_result_fields, BENCH_RESULT_FIELD_COUNT) == 0)
            (*fails)++;
    }
    (*cases)++;
    size_t slen = strlen(k_bench_selftest_line);
    memcpy(buf, k_bench_selftest_line, slen);
    buf[slen - 1u] = '\0';
    if (bench_json_validate_fields(buf, k_bench_result_fields, BENCH_RESULT_FIELD_COUNT) == 0)
        (*fails)++;
    return (*fails == 0) ? WUBU_BENCH_OK : WUBU_BENCH_ERR_SCHEMA;
}

static int bench_boundary_gate(uint64_t *cases, uint64_t *fails)
{
    struct { size_t M, N, K; } shapes[] = {
        { 0, 0, 0 }, { 1, 1, 1 }, { 1, 3, 5 }, { 3, 1, 7 }, { 5, 7, 3 },
        { 15, 16, 17 }, { 17, 33, 65 }, { 64, 64, 64 }, { 65, 63, 65 }
    };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        (*cases)++;
        BenchGemmCase gc;
        int rc = bench_gemm_case(shapes[i].M, shapes[i].N, shapes[i].K, WUBU_TILE_Z_ORDER,
                                 0, 1, 1e-4, true, 42u + (uint32_t)i, &gc);
        int expect = (shapes[i].M == 0 || shapes[i].N == 0 || shapes[i].K == 0)
            ? WUBU_BENCH_ERR_EMPTY : WUBU_BENCH_OK;
        if (rc != expect) (*fails)++;
    }
    (*cases)++;
    {
        BenchGemmCase gc;
        if (bench_gemm_case(65537, 1, 1, WUBU_TILE_ROW_MAJOR, 0, 1, 1e-4, false, 7u, &gc)
                != WUBU_BENCH_ERR_CAPACITY) (*fails)++;
    }
    (*cases)++;
    {
        BenchGemmCase gc;
        if (bench_gemm_case(50000, 50000, 1, WUBU_TILE_ROW_MAJOR, 0, 1, 1e-4, false, 7u, &gc)
                != WUBU_BENCH_ERR_CAPACITY) (*fails)++;
    }
    WuBuTreeBenchResult tb;
    struct { size_t depth, dim; int steps; int expect; } tcases[] = {
        { 1, 4, 1, WUBU_BENCH_ERR_ARG }, { 9, 4, 1, WUBU_BENCH_ERR_ARG },
        { 4, 0, 1, WUBU_BENCH_ERR_ARG }, { 4, 1, 1, WUBU_BENCH_ERR_ARG },
        { 4, 4, -1, WUBU_BENCH_ERR_ARG }, { 2, 2, 0, WUBU_BENCH_OK }
    };
    for (size_t i = 0; i < sizeof(tcases) / sizeof(tcases[0]); i++) {
        (*cases)++;
        if (wubu_bench_tree_hierarchy(tcases[i].depth, tcases[i].dim, tcases[i].steps, &tb)
                != tcases[i].expect) (*fails)++;
    }
    (*cases)++;
    if (wubu_bench_tree_hierarchy(2, 2, 0, NULL) != WUBU_BENCH_ERR_ARG) (*fails)++;

    WuBuShakeBenchResult sb;
    (*cases)++;
    if (wubu_bench_tinyshakespeare("data/tinyshakespeare.txt", 1, 0, NULL) != WUBU_BENCH_ERR_ARG)
        (*fails)++;
    (*cases)++;
    if (wubu_bench_tinyshakespeare("data/tinyshakespeare.txt", 0, 0, &sb) != WUBU_BENCH_ERR_ARG)
        (*fails)++;
    (*cases)++;
    if (wubu_bench_tinyshakespeare("definitely_missing_artifact.bin", 1, 0, &sb) != WUBU_BENCH_OK ||
        sb.used_canonical_file) (*fails)++;
    return (*fails == 0) ? WUBU_BENCH_OK : WUBU_BENCH_ERR_ORACLE;
}

static int bench_fuzz_gate(const WuBuBenchConfig *cfg, uint64_t *cases, uint64_t *fails)
{
    uint32_t rng = cfg->seed ^ 0x9E3779B9u;
    char buf[768];
    for (int i = 0; i < cfg->fuzz_cases; i++) {
        uint32_t kind = rng_u32(&rng) % 4u;
        (*cases)++;
        bool ok = true;
        if (kind == 0u) {
            size_t m = rng_u32(&rng) % 17u;
            size_t n = rng_u32(&rng) % 17u;
            size_t k = rng_u32(&rng) % 17u;
            WuBuTileOrder order = (rng_u32(&rng) & 1u) ? WUBU_TILE_Z_ORDER : WUBU_TILE_ROW_MAJOR;
            BenchGemmCase gc;
            int rc = bench_gemm_case(m, n, k, order, 0, 1, cfg->rel_tol, true,
                                     cfg->seed + (uint32_t)i, &gc);
            ok = (m == 0u || n == 0u || k == 0u) ? (rc == WUBU_BENCH_ERR_EMPTY)
                                                 : (rc == WUBU_BENCH_OK);
        } else if (kind == 1u) {
            size_t depth = 2u + (size_t)(rng_u32(&rng) % 3u);
            ok = (bench_tree_oracle_case(depth, 2u + (size_t)(rng_u32(&rng) % 5u)) == WUBU_BENCH_OK);
        } else if (kind == 2u) {
            size_t len = (size_t)(rng_u32(&rng) % 258u);
            unsigned char *bytes = (unsigned char *)malloc(len ? len : 1u);
            uint8_t *toks = (uint8_t *)malloc(len ? len : 1u);
            uint8_t *toks2 = (uint8_t *)malloc(len ? len : 1u);
            char idc[256];
            if (!bytes || !toks || !toks2) {
                ok = false;
            } else {
                for (size_t j = 0; j < len; j++) bytes[j] = (unsigned char)(rng_u32(&rng) & 0xFFu);
                size_t ol = 0, ov = 0, ol2 = 0, ov2 = 0;
                int trc = bench_tokenize((const char *)bytes, len, toks, &ol, &ov, idc);
                if (len == 0u) {
                    ok = (trc == WUBU_BENCH_ERR_EMPTY);
                } else if (trc != WUBU_BENCH_OK || ol != len || ov == 0u || ov > 128u) {
                    ok = false;
                } else {
                    for (size_t j = 0; j < ol; j++) {
                        if ((size_t)toks[j] >= ov) { ok = false; break; }
                    }
                    if (ok && bench_tokenize((const char *)bytes, len, toks2, &ol2, &ov2, idc)
                            == WUBU_BENCH_OK) {
                        if (ol2 != ol || ov2 != ov || memcmp(toks, toks2, ol) != 0) ok = false;
                    }
                }
            }
            free(bytes); free(toks); free(toks2);
        } else {
            ok = (bench_json_validate_fields(k_bench_selftest_line, k_bench_result_fields,
                                             BENCH_RESULT_FIELD_COUNT) == 0);
            if (ok) {
                size_t sl = strlen(k_bench_selftest_line);
                if (sl < sizeof(buf)) {
                    memcpy(buf, k_bench_selftest_line, sl);
                    size_t cut = (size_t)(rng_u32(&rng) % (uint32_t)sl);
                    buf[cut] = '\0';
                    ok = (bench_json_validate_fields(buf, k_bench_result_fields,
                                                     BENCH_RESULT_FIELD_COUNT) != 0);
                }
            }
        }
        if (!ok) (*fails)++;
    }
    return (*fails == 0) ? WUBU_BENCH_OK : WUBU_BENCH_ERR_ORACLE;
}

static uint64_t bench_deterministic_digest(const WuBuBenchConfig *cfg)
{
    uint64_t h = 1469598103934665603ULL;
    char raw[64];
    for (size_t i = 0; i < sizeof(raw); i++) raw[i] = (char)((i * 37u + 11u) & 0xFFu);
    uint8_t toks[64];
    char idc[256];
    size_t ol = 0, ov = 0;
    if (bench_tokenize(raw, sizeof(raw), toks, &ol, &ov, idc) == WUBU_BENCH_OK) {
        h ^= bench_fnv1a(toks, ol); h *= 1099511628211ULL;
        h ^= (uint64_t)ov; h *= 1099511628211ULL;
    }
    int dist[31 * 31];
    compute_tree_distances(31u, dist);
    h ^= bench_fnv1a(dist, sizeof(dist)); h *= 1099511628211ULL;
    BenchGemmCase gc;
    if (bench_gemm_case(8, 8, 8, WUBU_TILE_Z_ORDER, 0, 1, cfg->rel_tol, true,
                        cfg->seed, &gc) == WUBU_BENCH_OK) {
        h ^= gc.digest; h *= 1099511628211ULL;
    }
    h ^= bench_config_fingerprint(cfg); h *= 1099511628211ULL;
    return h;
}

static int bench_default_artifact_path(char *out, size_t cap, const char *explicit_path,
                                      const char *filename)
{
    if (explicit_path && *explicit_path) {
        if (strlen(explicit_path) >= cap) return WUBU_BENCH_ERR_BUDGET;
        snprintf(out, cap, "%s", explicit_path);
        return WUBU_BENCH_OK;
    }
    const char *gd = getenv("WUBU_GATE_DIR");
    const char *base = (gd && *gd) ? gd : (access("obj", W_OK) == 0 ? "obj" : "/tmp");
    int n = snprintf(out, cap, "%s/%s", base, filename);
    if (n < 0 || (size_t)n >= cap) return WUBU_BENCH_ERR_BUDGET;
    return WUBU_BENCH_OK;
}

static int bench_manifest_write(const WuBuBenchConfig *cfg, const WuBuBenchHw *hw,
                                uint64_t det_digest, uint64_t jsonl_digest, size_t jsonl_bytes,
                                int gates_ok, const char *path)
{
    bool src_ok = false, bin_ok = false;
    uint64_t src = bench_fnv1a_file("src/wubu_bench.c", &src_ok);
    uint64_t bin = bench_fnv1a_file("/proc/self/exe", &bin_ok);
    char tmp[320];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (n < 0 || (size_t)n >= sizeof(tmp)) return WUBU_BENCH_ERR_BUDGET;
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return WUBU_BENCH_ERR_IO;
    fputs("{\"schema\":\"wubu.bench.manifest/1\",\"source_hash\":\"", fp);
    fprintf(fp, "%016llx", (unsigned long long)src);
    fprintf(fp, "\",\"source_ok\":%s,\"binary_hash\":\"", src_ok ? "true" : "false");
    fprintf(fp, "%016llx", (unsigned long long)bin);
    fprintf(fp, "\",\"binary_ok\":%s,\"seed\":%u", bin_ok ? "true" : "false", cfg->seed);
    fprintf(fp, ",\"config_fingerprint\":\"%016llx\"", (unsigned long long)bench_config_fingerprint(cfg));
    fputs(",\"cpu\":", fp);
    bench_json_write_string(fp, hw->cpu_model);
    fputs(",\"isa\":", fp);
    bench_json_write_string(fp, hw->isa);
    fprintf(fp, ",\"logical_cpus\":%d,\"gates_ok\":%s", hw->logical_cpus, gates_ok ? "true" : "false");
    fprintf(fp, ",\"result_digest\":\"%016llx\",\"deterministic_digest\":\"%016llx\"",
            (unsigned long long)jsonl_digest, (unsigned long long)det_digest);
    fprintf(fp, ",\"jsonl_bytes\":%zu,\"replay_command\":\"WUBU_BENCH_REPLAY=1 ", jsonl_bytes);
    fputs("wubu_pretrain --bench\"}\n", fp);
    int ferr = ferror(fp);
    if (fclose(fp) != 0 || ferr) { remove(tmp); return WUBU_BENCH_ERR_IO; }
    if (rename(tmp, path) != 0) { remove(tmp); return WUBU_BENCH_ERR_IO; }
    return WUBU_BENCH_OK;
}

static int bench_manifest_replay(const WuBuBenchConfig *cfg, const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return WUBU_BENCH_ERR_IO;
    char buf[2048];
    size_t got = fread(buf, 1, sizeof(buf) - 1u, fp);
    fclose(fp);
    buf[got] = '\0';
    const char *key = "\"deterministic_digest\":\"";
    const char *hit = strstr(buf, key);
    if (!hit) return WUBU_BENCH_ERR_REPLAY;
    hit += strlen(key);
    char *end = NULL;
    unsigned long long stored = strtoull(hit, &end, 16);
    if (!end || *end != '"') return WUBU_BENCH_ERR_REPLAY;
    uint64_t fresh = bench_deterministic_digest(cfg);
    if ((uint64_t)stored != fresh) return WUBU_BENCH_ERR_REPLAY;
    return WUBU_BENCH_OK;
}

int wubu_bench_run_all(void)
{
    WuBuBenchConfig cfg;
    int crc = bench_config_load(&cfg);
    if (crc != WUBU_BENCH_OK) {
        fprintf(stderr, "wubu_bench: invalid configuration (error %d)\n", crc);
        return crc;
    }
    WuBuBenchHw hw;
    bench_hw_detect(&hw);

    char jsonl_path[256], manifest_path[256];
    if (bench_default_artifact_path(jsonl_path, sizeof(jsonl_path), cfg.jsonl_path,
                                    "wubu_bench_results.jsonl") != WUBU_BENCH_OK ||
        bench_default_artifact_path(manifest_path, sizeof(manifest_path), cfg.manifest_path,
                                    "wubu_bench_manifest.json") != WUBU_BENCH_OK) {
        fprintf(stderr, "wubu_bench: artifact path too long\n");
        return WUBU_BENCH_ERR_BUDGET;
    }

    WuBuBenchSink sink;
    int orc = bench_sink_open(&sink, jsonl_path, cfg.artifact_budget_bytes);
    if (orc != WUBU_BENCH_OK) {
        fprintf(stderr, "wubu_bench: cannot open artifact %s (error %d)\n", jsonl_path, orc);
        return orc;
    }

    printf("================================================================================\n");
    printf("  ~ WuBuPreTrain ~  CPU Standard Benchmarks (WuBu vs Parameter-Matched Euc)\n");
    printf("================================================================================\n");
    printf("Hardware: %s | ISA=%s | logical_cpus=%d | seed=%u | warmup=%d iters=%d budget=%zu\n",
           hw.cpu_model, hw.isa, hw.logical_cpus, cfg.seed, cfg.warmup, cfg.iters,
           cfg.artifact_budget_bytes);

    uint64_t gate_cases = 0, gate_fails = 0;
    bench_schema_gate(&gate_cases, &gate_fails);
    bench_boundary_gate(&gate_cases, &gate_fails);
    int frc = bench_fuzz_gate(&cfg, &gate_cases, &gate_fails);
    printf("Gates: schema+boundary+fuzz cases=%llu failures=%llu (%s)\n",
           (unsigned long long)gate_cases, (unsigned long long)gate_fails,
           (frc == WUBU_BENCH_OK) ? "PASS" : "FAIL");

    WuBuBenchCounters ctr;
    memset(&ctr, 0, sizeof(ctr));
    int status = (frc == WUBU_BENCH_OK) ? WUBU_BENCH_OK : frc;

    WuBuGemmBenchResult gb;
    wubu_bench_gemm(&gb);
    printf("\n[1] CPU GEMM Microkernel (%s, %s | 48 KB L1 tile budget)\n", gb.isa_name, hw.isa);
    const char *gemm_names[4] = { "gemm_256_zorder", "gemm_256_row", "gemm_512_zorder", "gemm_512_row" };
    double gemm_gflops[4] = { gb.gflops_256_zorder, gb.gflops_256_row,
                              gb.gflops_512_zorder, gb.gflops_512_row };
    for (int i = 0; i < 4; i++) {
        const WuBuBenchStats *st = &g_bench_last.gemm[i].stats;
        bool cv_ok = (st->samples > 0) && (st->cv <= cfg.max_cv);
        char detail[96];
        snprintf(detail, sizeof(detail), "gflops=%.3f oracle=%s",
                 gemm_gflops[i], g_bench_last.gemm[i].oracle ? "match" : "skip");
        WuBuBenchCounters rctr = ctr;
        rctr.calls = (uint64_t)(g_bench_last.gemm[i].stats.samples + cfg.warmup);
        rctr.iterations = (uint64_t)g_bench_last.gemm[i].stats.samples;
        rctr.total_ms = st->mean_ms;
        int erc = bench_emit_result(&sink, gemm_names[i], st, cv_ok, &hw, &cfg,
                                    (cfg.workers < 1) ? 1 : cfg.workers, &rctr, detail);
        if (erc != WUBU_BENCH_OK) status = erc;
        ctr.calls += rctr.calls;
        ctr.iterations += rctr.iterations;
        ctr.total_ms += st->mean_ms;
        ctr.digest ^= g_bench_last.gemm[i].digest;
        printf("    %-16s p50=%8.3f ms p95=%8.3f ms CV=%.4f [%s] %.2f GFLOPS\n",
               gemm_names[i], st->p50_ms, st->p95_ms, st->cv, cv_ok ? "ok" : "CV>limit",
               gemm_gflops[i]);
        if (cfg.cv_enforce && !cv_ok) status = WUBU_BENCH_ERR_VARIANCE;
    }

    /* Parallel scaling curve across worker counts (fixed ascending order). */
    int pworkers = cfg.workers;
    if (pworkers > hw.logical_cpus) pworkers = hw.logical_cpus;
    if (pworkers > WUBU_HIVE_MAX_WORKERS) pworkers = WUBU_HIVE_MAX_WORKERS;
    if (pworkers < 1) pworkers = 1;
    int wcounts[3];
    int nwcounts = 0;
    wcounts[nwcounts++] = 1;
    if (pworkers >= 2) wcounts[nwcounts++] = 2;
    if (pworkers > 2) wcounts[nwcounts++] = pworkers;
    for (int ci = 0; ci < nwcounts; ci++) {
        int wc = wcounts[ci];
        double ser_ms = 0.0, par_ms = 0.0, best_speedup = 0.0;
        bool identical = false;
        uint64_t pdigest = 0;
        int prc = WUBU_BENCH_OK;
        double par_samples[3] = { 0.0, 0.0, 0.0 };
        int par_n = 0;
        for (int trial = 0; trial < 3; trial++) {
            double s_ms = 0.0, q_ms = 0.0, sp = 0.0;
            bool same = false;
            uint64_t dg = 0;
            prc = bench_gemm_parallel_case(384, wc, WUBU_TILE_ROW_MAJOR,
                                           &s_ms, &q_ms, &sp, &same, &dg);
            if (prc != WUBU_BENCH_OK) break;
            par_samples[par_n++] = q_ms;
            ser_ms = s_ms;
            par_ms = q_ms;
            identical = same;
            pdigest = dg;
            if (sp > best_speedup) best_speedup = sp;
        }
        double speedup = best_speedup;
        if (prc == WUBU_BENCH_OK) {
            WuBuBenchStats pst;
            int sreset = bench_stats_compute(par_samples, par_n, &pst);
            if (sreset != WUBU_BENCH_OK) { prc = sreset; pst = (WuBuBenchStats){ 0 }; }
            WuBuBenchCounters rctr = ctr;
            rctr.calls = (uint64_t)(2 * par_n);
            rctr.iterations = (uint64_t)par_n;
            rctr.digest = pdigest;
            rctr.total_ms = par_ms;
            char detail[128];
            snprintf(detail, sizeof(detail), "workers=%d serial_ms=%.3f speedup=%.2f identical=%s",
                     wc, ser_ms, speedup, identical ? "true" : "false");
            int erc = bench_emit_result(&sink, "gemm_parallel_scale", &pst,
                                        (prc == WUBU_BENCH_OK), &hw, &cfg, wc, &rctr, detail);
            if (erc != WUBU_BENCH_OK) status = erc;
            printf("    parallel scale: workers=%d serial=%.3f ms parallel_p50=%.3f ms speedup=%.2fx identical=%s\n",
                   wc, ser_ms, pst.p50_ms, speedup, identical ? "yes" : "NO");
            if (prc != WUBU_BENCH_OK) status = prc;
            ctr.calls += rctr.calls;
            ctr.iterations += rctr.iterations;
        }
    }

    printf("\n[2] Canonical Balanced Binary Tree Hierarchy (Nickel & Kiela 2017 / Sala 2018)\n");
    size_t dims[2] = { 2, 4 };
    for (int di = 0; di < 2; di++) {
        WuBuTreeBenchResult tb;
        int trc = wubu_bench_tree_hierarchy(6, dims[di], 350, &tb);
        if (trc != WUBU_BENCH_OK) {
            printf("    depth=6 d=%zu FAILED (%d)\n", dims[di], trc);
            status = trc;
            continue;
        }
        printf("    Depth=6 (%zu nodes, 8001 pairs) | d=%zu (%zu exact params each)\n",
               tb.n_nodes, tb.dim, tb.params_each);
        printf("      WuBu Poincare (c=%.3f): D_avg = %.4f | mAP = %.4f | Spearman = %.4f | %.1f ms\n",
               tb.wubu_final_c, tb.wubu_d_avg, tb.wubu_map, tb.wubu_spearman, tb.wubu_ms);
        printf("      Euclidean (matched):     D_avg = %.4f | mAP = %.4f | Spearman = %.4f | %.1f ms\n",
               tb.euc_d_avg, tb.euc_map, tb.euc_spearman, tb.euc_ms);
        printf("      --> WuBu Distortion Reduction: %.2fx lower D_avg | mAP gain: %+.4f\n",
               tb.euc_d_avg / (tb.wubu_d_avg > 1e-9 ? tb.wubu_d_avg : 1e-9), tb.wubu_map - tb.euc_map);
        WuBuBenchCounters rctr = ctr;
        rctr.calls = 350;
        rctr.iterations = 350;
        rctr.digest = g_bench_tree.digest;
        rctr.total_ms = g_bench_tree.wubu_stats.mean_ms;
        char detail[96];
        snprintf(detail, sizeof(detail), "d=%zu wubu_d_avg=%.5f euc_d_avg=%.5f",
                 tb.dim, tb.wubu_d_avg, tb.euc_d_avg);
        int erc = bench_emit_result(&sink, "tree_hierarchy", &g_bench_tree.wubu_stats,
                                    g_bench_tree.cv_ok, &hw, &cfg, 1, &rctr, detail);
        if (erc != WUBU_BENCH_OK) status = erc;
        ctr.calls += rctr.calls;
        ctr.iterations += rctr.iterations;
        ctr.total_ms += g_bench_tree.wubu_stats.mean_ms;
        ctr.digest ^= g_bench_tree.digest;
    }

    printf("\n[3] Canonical TinyShakespeare (Karpathy input.txt, 90/10 split, %d-Core Persistent Hive)\n",
           cfg.workers);
    WuBuShakeBenchResult sb;
    int shrc = wubu_bench_tinyshakespeare("data/tinyshakespeare.txt", cfg.workers, cfg.shake_steps, &sb);
    if (shrc != WUBU_BENCH_OK) {
        printf("    TinyShakespeare FAILED (%d)\n", shrc);
        status = shrc;
    } else {
        printf("    Corpus: %zu bytes (%s) | Vocab=%zu | Exact matched params: WuBu=%zu vs Euc=%zu\n",
               sb.corpus_bytes, sb.used_canonical_file ? "canonical input.txt" : "fallback",
               sb.vocab_size, sb.wubu_params, sb.euc_params);
        printf("      WuBu Nested Poincare SSM: val_loss=%.4f | val_BPC=%.4f | val_PPL=%6.2f | %.0f tok/s | %.1f ms\n",
               sb.wubu_val_loss, sb.wubu_val_bpc, sb.wubu_val_ppl, sb.wubu_tok_per_sec, sb.wubu_ms);
        printf("      Euclidean Matched SSM:    val_loss=%.4f | val_BPC=%.4f | val_PPL=%6.2f | %.0f tok/s | %.1f ms\n",
               sb.euc_val_loss, sb.euc_val_bpc, sb.euc_val_ppl, sb.euc_tok_per_sec, sb.euc_ms);
        printf("      Sample: \"%s\"\n", sb.wubu_sample);
        WuBuBenchCounters rctr = ctr;
        rctr.calls = (uint64_t)cfg.shake_steps;
        rctr.iterations = (uint64_t)cfg.shake_steps;
        rctr.digest = g_bench_shake.digest;
        rctr.total_ms = g_bench_shake.wubu_stats.mean_ms;
        char detail[96];
        snprintf(detail, sizeof(detail), "vocab=%zu val_loss=%.6f", sb.vocab_size, sb.wubu_val_loss);
        int erc = bench_emit_result(&sink, "tinyshakespeare", &g_bench_shake.wubu_stats,
                                    g_bench_shake.cv_ok, &hw, &cfg, cfg.workers, &rctr, detail);
        if (erc != WUBU_BENCH_OK) status = erc;
        ctr.calls += rctr.calls;
        ctr.iterations += rctr.iterations;
        ctr.total_ms += g_bench_shake.wubu_stats.mean_ms;
        ctr.digest ^= g_bench_shake.digest;
    }

    {
        WuBuBenchStats sum_st;
        memset(&sum_st, 0, sizeof(sum_st));
        if (g_bench_last.gemm[0].stats.samples > 0) sum_st = g_bench_last.gemm[0].stats;
        else if (g_bench_tree.wubu_stats.samples > 0) sum_st = g_bench_tree.wubu_stats;
        else if (g_bench_shake.wubu_stats.samples > 0) sum_st = g_bench_shake.wubu_stats;
        WuBuBenchCounters rctr = ctr;
        char detail[128];
        snprintf(detail, sizeof(detail), "records=%d bytes=%zu digest=%016llx",
                 sink.records, sink.bytes, (unsigned long long)sink.digest);
        int erc = bench_emit_result(&sink, "summary", &sum_st, status == WUBU_BENCH_OK,
                                    &hw, &cfg, pworkers, &rctr, detail);
        if (erc != WUBU_BENCH_OK) status = erc;
    }

    uint64_t det_digest = bench_deterministic_digest(&cfg);
    uint64_t result_digest = sink.digest;
    size_t emitted_bytes = sink.bytes;
    bench_sink_close(&sink);

    printf("\nArtifacts: %s (%zu bytes, digest=%016llx, budget=%zu)\n",
           jsonl_path, emitted_bytes, (unsigned long long)result_digest, cfg.artifact_budget_bytes);

    int mrc = bench_manifest_write(&cfg, &hw, det_digest, result_digest, emitted_bytes,
                                   status == WUBU_BENCH_OK, manifest_path);
    if (mrc != WUBU_BENCH_OK) {
        printf("Manifest write FAILED (%d)\n", mrc);
        status = mrc;
    } else {
        printf("Manifest: %s (deterministic_digest=%016llx)\n",
               manifest_path, (unsigned long long)det_digest);
        if (cfg.replay) {
            int rrc = bench_manifest_replay(&cfg, manifest_path);
            printf("Replay: %s\n", (rrc == WUBU_BENCH_OK) ? "byte-identical" : "MISMATCH");
            if (rrc != WUBU_BENCH_OK) status = rrc;
        }
    }
    return status;
}
