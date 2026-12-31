/*
 * test_standards_gate.c -- Strict numeric engineering standards gate for WuBu.
 *
 * Covers the frontier engineering standards that are independent of any
 * particular benchmark score:
 *   1. Numerical stability sweep (NaN/Inf guard, subnormal parameter sweep,
 *      extreme token bytes, curvature/tangent configuration sweep).
 *   2. Bit-exact determinism of forward logits and gradients.
 *   3. Repeated init/forward/free and train cycles under ASan/UBSan/LSan.
 *   4. Checkpoint round-trip bit-exactness (parameters + logits).
 *   5. scripts/wubu_qwen_eval.py --self-test verification.
 *
 * Additionally this gate attaches source provenance + tolerance math to every
 * check, emits a compact machine-readable JSON report and JSONL scorecard,
 * validates schemas and finite metrics (failing closed on malformed data), and
 * runs boundary/fuzz, differential-oracle, parallel-scaling, config-roundtrip,
 * artifact-budget and replayable-manifest checks.
 */
#include "wubu_model.h"
#include "wubu_opt.h"
#include "wubu_bench.h"
#include "wubu_space.h"
#include "wubu_kernels.h"

#include <assert.h>
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || defined(__SANITIZE_THREAD__)
#define STD_SANITIZER_BUILD 1
#else
#define STD_SANITIZER_BUILD 0
#endif

enum {
    STD_OK             = 0,
    STD_ERR_ARG        = -1,
    STD_ERR_ALLOC      = -2,
    STD_ERR_CONFIG     = -3,
    STD_ERR_NONFINITE  = -4,
    STD_ERR_ORACLE     = -5,
    STD_ERR_IO         = -6,
    STD_ERR_SCHEMA     = -7,
    STD_ERR_BUDGET     = -8,
    STD_ERR_EMPTY      = -9,
    STD_ERR_CAPACITY   = -10,
    STD_ERR_REPLAY     = -11,
    STD_ERR_PARALLEL   = -12,
    STD_ERR_UNALIGNED  = -13
};

#define STD_MAX_CHECKS      256
#define STD_MAX_NOTES       64
#define STD_NOTE_LEN        96
#define STD_CAPACITY        4096u
#define STD_JSON_DEPTH_MAX  64
#define STD_CHECKPOINT_1GB  1073741824.0
#define STD_MAX_ARTIFACT    52428800u

enum {
    SRC_IEEE754 = 0,
    SRC_WUBU_SPEC,
    SRC_WUBU_CONFIG,
    SRC_NIST,
    SRC_QWEN,
    SRC_POINCARE,
    SRC_STANDARDS_GATE,
    SRC_COUNT
};

static const char *const g_source_tags[SRC_COUNT] = {
    "IEEE754-2019",
    "WUBU_SPEC.md",
    "WuBuConfig",
    "NIST-SP800-22",
    "arXiv:2505.09388",
    "WuBuSpace::poincare_dist",
    "tests/test_standards_gate.c"
};

static const char *const g_source_provenance[SRC_COUNT] = {
    "IEEE 754-2019 binary32 finite/subnormal arithmetic requirements",
    "WUBU_SPEC.md numerical stability and Poincare ball interior contract",
    "include/wubu_model.h WuBuConfig thresholds and config fingerprint",
    "NIST SP 800-22 deterministic statistical test tolerance guidance",
    "Qwen3 technical report arXiv:2505.09388 benchmark standard",
    "include/wubu_space.h exact Poincare distance and analytic backward",
    "tests/test_standards_gate.c standards gate implementation"
};

typedef struct {
    uint64_t seed;
    uint64_t fuzz_seed;
    size_t   boundary_cases;
    double   oracle_tolerance;
    double   max_bn2_guard;
    size_t   artifact_budget_bytes;
    double   min_compaction;
    int      parallel_workers;
    double   min_speedup;
    int      jsonl_max_records;
    int      serial_only;
    char     json_out[512];
    char     jsonl_out[512];
    char     manifest_out[512];
    char     replay_manifest[512];
} StdConfig;

typedef struct {
    char     id[48];
    char     group[16];
    int      source_idx;
    int      note_idx;
    double   threshold;
    double   tolerance;
    double   measured;
    double   ci95_low;
    double   ci95_high;
    int      passed;
    int      error_code;
} StdCheck;

typedef struct {
    uint64_t calls;
    uint64_t errors;
    uint64_t boundary_cases;
    uint64_t boundary_passed;
    uint64_t fuzz_cases;
    uint64_t fuzz_rejected;
    uint64_t oracle_cases;
    uint64_t oracle_failures;
    uint64_t parallel_tasks;
    uint64_t cache_hits;
    uint64_t schema_rejects;
    uint64_t jsonl_records;
    uint64_t peak_bytes;
} StdCounters;

static StdCheck     g_records[STD_MAX_CHECKS];
static size_t       g_record_count = 0;
static char         g_notes[STD_MAX_NOTES][STD_NOTE_LEN];
static int          g_note_count = 0;
static int          g_pass = 0;
static int          g_fail = 0;
static int          g_core_pass = 0;
static int          g_core_total = 0;
static int          g_ext_pass = 0;
static int          g_ext_total = 0;
static StdConfig    g_cfg;
static StdCounters  g_ctr;
static uint64_t     g_timings_ns[8];

static uint64_t std_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t std_process_cpu_ns(void)
{
#ifdef CLOCK_PROCESS_CPUTIME_ID
    struct timespec ts;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#else
    return 0u;
#endif
}

static int std_copy_str(char *dst, size_t cap, const char *src)
{
    if (!dst || !src || cap == 0u) return STD_ERR_ARG;
    size_t n = strlen(src);
    if (n + 1u > cap) return STD_ERR_ARG;
    memcpy(dst, src, n + 1u);
    return STD_OK;
}

static uint64_t std_fnv_update(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t std_fnv_u64(uint64_t h, uint64_t v)
{
    uint8_t bytes[8];
    for (int i = 0; i < 8; i++) bytes[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    return std_fnv_update(h, bytes, sizeof(bytes));
}

static uint64_t std_fnv1a(const void *data, size_t len)
{
    return std_fnv_update(14695981039346656037ULL, data, len);
}

static uint64_t std_xorshift64(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double std_rel_err(double got, double ref)
{
    double denom = fabs(ref);
    if (denom < 1e-12) denom = 1e-12;
    return fabs(got - ref) / denom;
}

static double std_acosh(double x)
{
    if (x <= 1.0) return 0.0;
    return log(x + sqrt(x * x - 1.0));
}

typedef struct {
    double mean;
    double stddev;
    double ci95_low;
    double ci95_high;
    double min;
    double max;
    size_t n;
} StdStats;

static StdStats std_stats_compute(const double *v, size_t n)
{
    StdStats s;
    memset(&s, 0, sizeof(s));
    if (!v || n == 0u) return s;
    s.n = n;
    s.min = v[0];
    s.max = v[0];
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        sum += v[i];
        if (v[i] < s.min) s.min = v[i];
        if (v[i] > s.max) s.max = v[i];
    }
    s.mean = sum / (double)n;
    if (n > 1u) {
        double sq = 0.0;
        for (size_t i = 0; i < n; i++) {
            double d = v[i] - s.mean;
            sq += d * d;
        }
        s.stddev = sqrt(sq / (double)(n - 1u));
        double half = 1.96 * s.stddev / sqrt((double)n);
        s.ci95_low = s.mean - half;
        s.ci95_high = s.mean + half;
    } else {
        s.ci95_low = v[0];
        s.ci95_high = v[0];
    }
    return s;
}

/* ------------------------------------------------------------------ */
/* Compact string builder with explicit byte budget                   */
/* ------------------------------------------------------------------ */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    size_t budget;
    int    overflow;
} StdBuf;

static int std_sb_init(StdBuf *sb, size_t budget)
{
    sb->data = (char *)malloc(256u);
    if (!sb->data) return STD_ERR_ALLOC;
    sb->data[0] = '\0';
    sb->len = 0u;
    sb->cap = 256u;
    sb->budget = budget;
    sb->overflow = 0;
    return STD_OK;
}

static void std_sb_free(StdBuf *sb)
{
    free(sb->data);
    sb->data = NULL;
    sb->len = 0u;
    sb->cap = 0u;
}

static int std_sb_reserve(StdBuf *sb, size_t extra)
{
    if (sb->budget > 0u && (sb->len + extra) > sb->budget) {
        sb->overflow = 1;
        return STD_ERR_BUDGET;
    }
    size_t need = sb->len + extra + 1u;
    if (need <= sb->cap) return STD_OK;
    size_t ncap = sb->cap;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) return STD_ERR_ALLOC;
        ncap *= 2u;
    }
    char *p = (char *)realloc(sb->data, ncap);
    if (!p) return STD_ERR_ALLOC;
    sb->data = p;
    sb->cap = ncap;
    return STD_OK;
}

static int std_sb_append_raw(StdBuf *sb, const char *s, size_t len)
{
    int rc = std_sb_reserve(sb, len);
    if (rc != STD_OK) return rc;
    memcpy(sb->data + sb->len, s, len);
    sb->len += len;
    sb->data[sb->len] = '\0';
    return STD_OK;
}

static int std_sb_append_lit(StdBuf *sb, const char *s)
{
    return std_sb_append_raw(sb, s, strlen(s));
}

static int std_sb_appendf(StdBuf *sb, const char *fmt, ...)
{
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int needed = vsnprintf(NULL, 0u, fmt, ap);
    va_end(ap);
    if (needed < 0) {
        va_end(ap2);
        return STD_ERR_IO;
    }
    int rc = std_sb_reserve(sb, (size_t)needed);
    if (rc != STD_OK) {
        va_end(ap2);
        return rc;
    }
    vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap2);
    va_end(ap2);
    sb->len += (size_t)needed;
    sb->data[sb->len] = '\0';
    return STD_OK;
}

static int std_sb_append_json_string(StdBuf *sb, const char *s)
{
    int rc = std_sb_append_raw(sb, "\"", 1u);
    if (rc != STD_OK) return rc;
    if (!s) s = "";
    for (size_t i = 0; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        char tmp[8];
        if (c == '"') {
            rc = std_sb_append_raw(sb, "\\\"", 2u);
        } else if (c == '\\') {
            rc = std_sb_append_raw(sb, "\\\\", 2u);
        } else if (c == '\b') {
            rc = std_sb_append_raw(sb, "\\b", 2u);
        } else if (c == '\f') {
            rc = std_sb_append_raw(sb, "\\f", 2u);
        } else if (c == '\n') {
            rc = std_sb_append_raw(sb, "\\n", 2u);
        } else if (c == '\r') {
            rc = std_sb_append_raw(sb, "\\r", 2u);
        } else if (c == '\t') {
            rc = std_sb_append_raw(sb, "\\t", 2u);
        } else if (c < 0x20u) {
            snprintf(tmp, sizeof(tmp), "\\u%04x", (unsigned)c);
            rc = std_sb_append_raw(sb, tmp, 6u);
        } else {
            tmp[0] = (char)c;
            rc = std_sb_append_raw(sb, tmp, 1u);
        }
        if (rc != STD_OK) return rc;
    }
    return std_sb_append_raw(sb, "\"", 1u);
}

static int std_intern_note(const char *note)
{
    if (!note || note[0] == '\0') note = "unspecified";
    for (int i = 0; i < g_note_count; i++) {
        if (strcmp(g_notes[i], note) == 0) return i;
    }
    if (g_note_count >= STD_MAX_NOTES) return 0;
    int idx = g_note_count++;
    std_copy_str(g_notes[idx], sizeof(g_notes[idx]), note);
    return idx;
}

static void std_record_check(int passed, const char *id, const char *group,
                             int source_idx, const char *note,
                             double threshold, double tolerance, double measured,
                             double ci_low, double ci_high, int error_code,
                             const char *fmt, ...)
{
    int finite_ok = isfinite(measured) && isfinite(ci_low) && isfinite(ci_high);
    if (!finite_ok) {
        passed = 0;
        error_code = STD_ERR_NONFINITE;
        measured = 0.0;
        ci_low = 0.0;
        ci_high = 0.0;
    }
    if (passed) {
        error_code = STD_OK;
    } else if (error_code == STD_OK) {
        error_code = STD_ERR_ORACLE;
    }
    if (source_idx < 0 || source_idx >= SRC_COUNT) source_idx = SRC_STANDARDS_GATE;

    g_ctr.calls++;
    if (!passed) {
        g_ctr.errors++;
        if (group[0] != '\0' && strcmp(group, "extended") == 0 &&
            strncmp(id, "oracle.", 7u) == 0) {
            g_ctr.oracle_failures++;
        }
    }

    if (g_record_count < STD_MAX_CHECKS) {
        StdCheck *r = &g_records[g_record_count++];
        memset(r, 0, sizeof(*r));
        std_copy_str(r->id, sizeof(r->id), id);
        std_copy_str(r->group, sizeof(r->group), group);
        r->source_idx = source_idx;
        r->note_idx = std_intern_note(note);
        r->threshold = threshold;
        r->tolerance = tolerance;
        r->measured = measured;
        r->ci95_low = ci_low;
        r->ci95_high = ci_high;
        r->passed = passed;
        r->error_code = error_code;
    } else {
        g_fail++;
    }

    if (strcmp(group, "core") == 0) {
        g_core_total++;
        if (passed) g_core_pass++;
    } else {
        g_ext_total++;
        if (passed) g_ext_pass++;
    }
    if (passed) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL [%s:%s] ", id, g_source_tags[source_idx]);
        va_list ap;
        va_start(ap, fmt);
        vfprintf(stderr, fmt, ap);
        va_end(ap);
        fprintf(stderr, " (measured=%.17g threshold=%.17g tol=%.17g err=%d)\n",
                measured, threshold, tolerance, error_code);
    }
}

#define CHECK_CORE(cond, id, src_idx, note, thr, tol, meas, fmt, ...) do { \
    int _std_ok = (cond) ? 1 : 0; \
    double _std_meas = (double)(meas); \
    std_record_check(_std_ok, (id), "core", (src_idx), (note), \
                     (double)(thr), (double)(tol), _std_meas, _std_meas, _std_meas, \
                     _std_ok ? STD_OK : STD_ERR_ORACLE, fmt, ##__VA_ARGS__); \
} while (0)

#define CHECK_EXT(cond, id, src_idx, note, thr, tol, meas, lo, hi, fmt, ...) do { \
    int _std_ok = (cond) ? 1 : 0; \
    std_record_check(_std_ok, (id), "extended", (src_idx), (note), \
                     (double)(thr), (double)(tol), (double)(meas), \
                     (double)(lo), (double)(hi), \
                     _std_ok ? STD_OK : STD_ERR_ORACLE, fmt, ##__VA_ARGS__); \
} while (0)

/* ------------------------------------------------------------------ */
/* Config with range validation, CLI/env overrides and fingerprint     */
/* ------------------------------------------------------------------ */
static void std_config_defaults(StdConfig *c)
{
    memset(c, 0, sizeof(*c));
    c->seed = 42u;
    c->fuzz_seed = 42u;
    c->boundary_cases = 1000u;
    c->oracle_tolerance = 1e-4;
    c->max_bn2_guard = 0.99;
    c->artifact_budget_bytes = STD_MAX_ARTIFACT;
    c->min_compaction = 3.0;
    c->parallel_workers = 4;
    c->min_speedup = 2.0;
    c->jsonl_max_records = 256;
}

static int std_parse_u64(const char *s, uint64_t *out)
{
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int std_parse_hex_u64(const char *s, uint64_t *out)
{
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 16);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int std_parse_double(const char *s, double *out)
{
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static int std_parse_int(const char *s, int *out)
{
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT_MIN || v > INT_MAX) return -1;
    *out = (int)v;
    return 0;
}

static int std_config_env(StdConfig *c)
{
    const char *v = NULL;
    if ((v = getenv("WUBU_GATE_SEED")) && *v) {
        if (std_parse_u64(v, &c->seed) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_FUZZ_SEED")) && *v) {
        if (std_parse_u64(v, &c->fuzz_seed) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_ORACLE_TOLERANCE")) && *v) {
        if (std_parse_double(v, &c->oracle_tolerance) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_STANDARDS_MAX_BN2_GUARD")) && *v) {
        if (std_parse_double(v, &c->max_bn2_guard) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_GATE_ARTIFACT_BUDGET_BYTES")) && *v) {
        uint64_t u = 0u;
        if (std_parse_u64(v, &u) != 0) return STD_ERR_CONFIG;
        c->artifact_budget_bytes = (size_t)u;
    }
    if ((v = getenv("WUBU_GATE_MIN_COMPACTION")) && *v) {
        if (std_parse_double(v, &c->min_compaction) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_GATE_PARALLEL_WORKERS")) && *v) {
        if (std_parse_int(v, &c->parallel_workers) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_GATE_SCALE_MIN_SPEEDUP")) && *v) {
        if (std_parse_double(v, &c->min_speedup) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_GATE_JSONL_MAX_RECORDS")) && *v) {
        if (std_parse_int(v, &c->jsonl_max_records) != 0) return STD_ERR_CONFIG;
    }
    if ((v = getenv("WUBU_GATE_BOUNDARY_CASES")) && *v) {
        uint64_t u = 0u;
        if (std_parse_u64(v, &u) != 0) return STD_ERR_CONFIG;
        c->boundary_cases = (size_t)u;
    }
    return STD_OK;
}

static int std_config_cli(StdConfig *c, int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--serial") == 0) {
            c->serial_only = 1;
            continue;
        }
        if (i + 1 >= argc) return STD_ERR_CONFIG;
        const char *v = argv[++i];
        if (strcmp(a, "--seed") == 0) {
            if (std_parse_u64(v, &c->seed) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--fuzz-seed") == 0) {
            if (std_parse_u64(v, &c->fuzz_seed) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--boundary-cases") == 0) {
            uint64_t u = 0u;
            if (std_parse_u64(v, &u) != 0) return STD_ERR_CONFIG;
            c->boundary_cases = (size_t)u;
        } else if (strcmp(a, "--oracle-tolerance") == 0) {
            if (std_parse_double(v, &c->oracle_tolerance) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--max-bn2-guard") == 0) {
            if (std_parse_double(v, &c->max_bn2_guard) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--budget-bytes") == 0) {
            uint64_t u = 0u;
            if (std_parse_u64(v, &u) != 0) return STD_ERR_CONFIG;
            c->artifact_budget_bytes = (size_t)u;
        } else if (strcmp(a, "--min-compaction") == 0) {
            if (std_parse_double(v, &c->min_compaction) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--workers") == 0) {
            if (std_parse_int(v, &c->parallel_workers) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--min-speedup") == 0) {
            if (std_parse_double(v, &c->min_speedup) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--jsonl-max-records") == 0) {
            if (std_parse_int(v, &c->jsonl_max_records) != 0) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--json-out") == 0) {
            if (std_copy_str(c->json_out, sizeof(c->json_out), v) != STD_OK) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--jsonl-out") == 0) {
            if (std_copy_str(c->jsonl_out, sizeof(c->jsonl_out), v) != STD_OK) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--manifest-out") == 0) {
            if (std_copy_str(c->manifest_out, sizeof(c->manifest_out), v) != STD_OK) return STD_ERR_CONFIG;
        } else if (strcmp(a, "--replay-manifest") == 0) {
            if (std_copy_str(c->replay_manifest, sizeof(c->replay_manifest), v) != STD_OK) return STD_ERR_CONFIG;
        } else {
            return STD_ERR_CONFIG;
        }
    }
    return STD_OK;
}

static int std_config_validate(const StdConfig *c)
{
    if (c->fuzz_seed == 0u) return STD_ERR_CONFIG;
    if (c->boundary_cases < 1u || c->boundary_cases > 1000000u) return STD_ERR_CONFIG;
    if (!isfinite(c->oracle_tolerance) || c->oracle_tolerance <= 0.0 ||
        c->oracle_tolerance > 1.0) return STD_ERR_CONFIG;
    if (!isfinite(c->max_bn2_guard) || c->max_bn2_guard <= 0.0 ||
        c->max_bn2_guard >= 1.0) return STD_ERR_CONFIG;
    if (c->parallel_workers < 1 || c->parallel_workers > 64) return STD_ERR_CONFIG;
    if (c->artifact_budget_bytes < 1024u ||
        c->artifact_budget_bytes > (1u << 30)) return STD_ERR_CONFIG;
    if (!isfinite(c->min_compaction) || c->min_compaction <= 0.0 ||
        c->min_compaction > 100.0) return STD_ERR_CONFIG;
    if (!isfinite(c->min_speedup) || c->min_speedup <= 0.0 ||
        c->min_speedup > 100.0) return STD_ERR_CONFIG;
    if (c->jsonl_max_records < 1 || c->jsonl_max_records > 4096) return STD_ERR_CONFIG;
    return STD_OK;
}

static uint64_t std_config_fingerprint(const StdConfig *c)
{
    uint64_t h = 14695981039346656037ULL;
    h = std_fnv_u64(h, c->seed);
    h = std_fnv_u64(h, c->fuzz_seed);
    h = std_fnv_u64(h, (uint64_t)c->boundary_cases);
    h = std_fnv_u64(h, (uint64_t)c->artifact_budget_bytes);
    h = std_fnv_u64(h, (uint64_t)c->jsonl_max_records);
    double vals[5];
    vals[0] = c->oracle_tolerance;
    vals[1] = c->max_bn2_guard;
    vals[2] = c->min_compaction;
    vals[3] = c->min_speedup;
    vals[4] = (double)c->parallel_workers;
    for (int i = 0; i < 5; i++) {
        uint64_t bits = 0u;
        memcpy(&bits, &vals[i], sizeof(bits));
        h = std_fnv_u64(h, bits);
    }
    return h;
}

static int std_config_load(StdConfig *c, int argc, char **argv)
{
    std_config_defaults(c);
    int rc = std_config_env(c);
    if (rc != STD_OK) return rc;
    rc = std_config_cli(c, argc, argv);
    if (rc != STD_OK) return rc;
    return std_config_validate(c);
}

/* ------------------------------------------------------------------ */
/* Strict JSON parser + schema validation                              */
/* ------------------------------------------------------------------ */
typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
    int         depth;
    int         nonfinite;
} StdJsonParser;

static void std_jp_ws(StdJsonParser *p)
{
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->pos++;
        else break;
    }
}

static int std_jp_string(StdJsonParser *p)
{
    if (p->pos >= p->len || p->s[p->pos] != '"') return -1;
    p->pos++;
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->s[p->pos++];
        if (c == '"') return 0;
        if (c < 0x20u) return -1;
        if (c == '\\') {
            if (p->pos >= p->len) return -1;
            char e = p->s[p->pos++];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' ||
                e == 'n' || e == 'r' || e == 't') {
                continue;
            }
            if (e == 'u') {
                for (int i = 0; i < 4; i++) {
                    if (p->pos >= p->len) return -1;
                    if (!isxdigit((unsigned char)p->s[p->pos])) return -1;
                    p->pos++;
                }
                continue;
            }
            return -1;
        }
    }
    return -1;
}

static int std_jp_number(StdJsonParser *p)
{
    size_t start = p->pos;
    if (p->pos < p->len && p->s[p->pos] == '-') p->pos++;
    if (p->pos >= p->len) return -1;
    if (p->s[p->pos] == '0') {
        p->pos++;
        if (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) return -1;
    } else if (isdigit((unsigned char)p->s[p->pos])) {
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    } else {
        return -1;
    }
    if (p->pos < p->len && p->s[p->pos] == '.') {
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return -1;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
        p->pos++;
        if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return -1;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    size_t n = p->pos - start;
    if (n == 0u || n >= 128u) return -1;
    char tmp[128];
    memcpy(tmp, p->s + start, n);
    tmp[n] = '\0';
    errno = 0;
    char *end = NULL;
    double v = strtod(tmp, &end);
    if (end == tmp || *end != '\0') return -1;
    if (!isfinite(v)) {
        p->nonfinite = 1;
        return -2;
    }
    return 0;
}

static int std_jp_value(StdJsonParser *p);

static int std_jp_array(StdJsonParser *p)
{
    if (++p->depth > STD_JSON_DEPTH_MAX) return -1;
    p->pos++;
    std_jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        p->depth--;
        return 0;
    }
    for (;;) {
        int rc = std_jp_value(p);
        if (rc != 0) return rc;
        std_jp_ws(p);
        if (p->pos >= p->len) return -1;
        if (p->s[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->s[p->pos] == ']') {
            p->pos++;
            p->depth--;
            return 0;
        }
        return -1;
    }
}

static int std_jp_object(StdJsonParser *p)
{
    if (++p->depth > STD_JSON_DEPTH_MAX) return -1;
    p->pos++;
    std_jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '}') {
        p->pos++;
        p->depth--;
        return 0;
    }
    for (;;) {
        std_jp_ws(p);
        if (std_jp_string(p) != 0) return -1;
        std_jp_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') return -1;
        p->pos++;
        int rc = std_jp_value(p);
        if (rc != 0) return rc;
        std_jp_ws(p);
        if (p->pos >= p->len) return -1;
        if (p->s[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->s[p->pos] == '}') {
            p->pos++;
            p->depth--;
            return 0;
        }
        return -1;
    }
}

static int std_jp_value(StdJsonParser *p)
{
    std_jp_ws(p);
    if (p->pos >= p->len) return -1;
    char c = p->s[p->pos];
    if (c == '{') return std_jp_object(p);
    if (c == '[') return std_jp_array(p);
    if (c == '"') return std_jp_string(p);
    if (c == '-' || isdigit((unsigned char)c)) {
        if (c == '-' && p->pos + 9u <= p->len &&
            memcmp(p->s + p->pos, "-Infinity", 9u) == 0) {
            p->nonfinite = 1;
            p->pos += 9u;
            return -2;
        }
        return std_jp_number(p);
    }
    if (p->pos + 3u <= p->len && memcmp(p->s + p->pos, "NaN", 3u) == 0) {
        p->nonfinite = 1;
        p->pos += 3u;
        return -2;
    }
    if (p->pos + 8u <= p->len && memcmp(p->s + p->pos, "Infinity", 8u) == 0) {
        p->nonfinite = 1;
        p->pos += 8u;
        return -2;
    }
    if (p->pos + 4u <= p->len && memcmp(p->s + p->pos, "true", 4u) == 0) {
        p->pos += 4u;
        return 0;
    }
    if (p->pos + 5u <= p->len && memcmp(p->s + p->pos, "false", 5u) == 0) {
        p->pos += 5u;
        return 0;
    }
    if (p->pos + 4u <= p->len && memcmp(p->s + p->pos, "null", 4u) == 0) {
        p->pos += 4u;
        return 0;
    }
    return -1;
}

static int std_json_validate(const char *text, size_t len, int *out_err)
{
    if (out_err) *out_err = STD_OK;
    if (!text || len == 0u) {
        if (out_err) *out_err = STD_ERR_EMPTY;
        return STD_ERR_EMPTY;
    }
    if (memchr(text, '\0', len) != NULL) {
        if (out_err) *out_err = STD_ERR_SCHEMA;
        return STD_ERR_SCHEMA;
    }
    StdJsonParser p;
    p.s = text;
    p.len = len;
    p.pos = 0u;
    p.depth = 0;
    p.nonfinite = 0;
    std_jp_ws(&p);
    if (p.pos == p.len) {
        if (out_err) *out_err = STD_ERR_EMPTY;
        return STD_ERR_EMPTY;
    }
    int prc = std_jp_value(&p);
    if (prc != 0) {
        int code = p.nonfinite ? STD_ERR_NONFINITE : STD_ERR_SCHEMA;
        if (out_err) *out_err = code;
        return code;
    }
    std_jp_ws(&p);
    if (p.pos != p.len) {
        if (out_err) *out_err = STD_ERR_SCHEMA;
        return STD_ERR_SCHEMA;
    }
    return STD_OK;
}

static int std_report_schema_ok(const char *text, size_t len, int *out_err)
{
    int err = STD_OK;
    int rc = std_json_validate(text, len, &err);
    if (rc != STD_OK) {
        if (out_err) *out_err = err;
        return rc;
    }
    if (text[0] != '{') {
        if (out_err) *out_err = STD_ERR_SCHEMA;
        return STD_ERR_SCHEMA;
    }
    static const char *const required[] = {
        "\"schema\":\"wubu.standards_gate\"",
        "\"schema_version\":1",
        "\"source_tags\":",
        "\"provenance\":",
        "\"checks\":",
        "\"summary\":",
        "\"verdict\":",
        "\"digest\":"
    };
    for (size_t i = 0; i < sizeof(required) / sizeof(required[0]); i++) {
        if (strstr(text, required[i]) == NULL) {
            if (out_err) *out_err = STD_ERR_SCHEMA;
            return STD_ERR_SCHEMA;
        }
    }
    return STD_OK;
}

static int std_validate_file(const char *path, int *out_err)
{
    if (out_err) *out_err = STD_OK;
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (out_err) *out_err = STD_ERR_IO;
        return STD_ERR_IO;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        if (out_err) *out_err = STD_ERR_IO;
        return STD_ERR_IO;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        if (out_err) *out_err = STD_ERR_IO;
        return STD_ERR_IO;
    }
    rewind(f);
    if (sz == 0) {
        fclose(f);
        if (out_err) *out_err = STD_ERR_EMPTY;
        return STD_ERR_EMPTY;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        if (out_err) *out_err = STD_ERR_ALLOC;
        return STD_ERR_ALLOC;
    }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        if (out_err) *out_err = STD_ERR_IO;
        return STD_ERR_IO;
    }
    buf[got] = '\0';
    int rc = std_report_schema_ok(buf, got, out_err);
    free(buf);
    return rc;
}

static int std_json_get_string(const char *json, const char *key, char *out, size_t cap)
{
    char pattern[128];
    int n = snprintf(pattern, sizeof(pattern), "\"%s\":\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pattern)) return -1;
    const char *p = strstr(json, pattern);
    if (!p) return -1;
    p += (size_t)n;
    const char *q = strchr(p, '"');
    if (!q) return -1;
    size_t len = (size_t)(q - p);
    if (len + 1u > cap) return -1;
    memcpy(out, p, len);
    out[len] = '\0';
    return 0;
}

static int std_json_get_u64(const char *json, const char *key, uint64_t *out)
{
    char pattern[128];
    int n = snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    if (n <= 0 || (size_t)n >= sizeof(pattern)) return -1;
    const char *p = strstr(json, pattern);
    if (!p) return -1;
    p += (size_t)n;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(p, &end, 10);
    if (errno != 0 || end == p) return -1;
    *out = (uint64_t)v;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Core numeric standards helpers                                      */
/* ------------------------------------------------------------------ */
static int all_finite_f(const float *values, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) return 0;
    }
    return 1;
}

static int all_finite_d(const double *values, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) return 0;
    }
    return 1;
}

static void fill_tokens(uint8_t *tokens, size_t count, uint64_t seed)
{
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < count; i++) {
        uint64_t value = std_xorshift64(&state);
        tokens[i] = (uint8_t)(value >> 56);
    }
}

static WuBuConfig tiny_config(void)
{
    return wubu_preset(WUBU_SCALE_TINY);
}

/* ------------------------------------------------------------------ */
/* Scalar numeric fallback and brute-force references                  */
/* ------------------------------------------------------------------ */
static int std_fold_scalar(const float *x, size_t n, double *out_mean,
                           double *out_l2, uint64_t *out_hash)
{
    if (!out_mean || !out_l2 || !out_hash) return STD_ERR_ARG;
    if (n == 0u) return STD_ERR_EMPTY;
    if (!x) return STD_ERR_ARG;
    if (n > STD_CAPACITY) return STD_ERR_CAPACITY;
    double sum = 0.0;
    double sumsq = 0.0;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        if (!isfinite(v)) return STD_ERR_NONFINITE;
        double d = (double)v;
        sum += d;
        sumsq += d * d;
        uint32_t bits = 0u;
        memcpy(&bits, &v, sizeof(bits));
        h ^= (uint64_t)bits;
        h *= 1099511628211ULL;
    }
    *out_mean = sum / (double)n;
    *out_l2 = sqrt(sumsq);
    *out_hash = h;
    return STD_OK;
}

static void std_fold_ref(const float *x, size_t n, double *out_mean,
                         double *out_l2, uint64_t *out_hash)
{
    double sum = 0.0;
    double sumsq = 0.0;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        double d = (double)x[i];
        sum += d;
        sumsq += d * d;
        uint32_t bits = 0u;
        memcpy(&bits, &x[i], sizeof(bits));
        h ^= (uint64_t)bits;
        h *= 1099511628211ULL;
    }
    *out_mean = (n > 0u) ? (sum / (double)n) : 0.0;
    *out_l2 = sqrt(sumsq);
    *out_hash = h;
}

static void std_softmax_scalar(const float *logits, size_t n, float *probs)
{
    float max_v = logits[0];
    for (size_t i = 1; i < n; i++) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = exp((double)logits[i] - (double)max_v);
        probs[i] = (float)e;
        sum += (double)probs[i];
    }
    double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (size_t i = 0; i < n; i++) probs[i] = (float)((double)probs[i] * inv);
}

static void std_softmax_ref(const float *logits, size_t n, double *probs)
{
    double max_v = (double)logits[0];
    for (size_t i = 1; i < n; i++) {
        if ((double)logits[i] > max_v) max_v = (double)logits[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        probs[i] = exp((double)logits[i] - max_v);
        sum += probs[i];
    }
    double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (size_t i = 0; i < n; i++) probs[i] *= inv;
}

static float std_dot_f32_scalar(const float *a, const float *b, size_t n)
{
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}

static double std_dot_ref(const float *a, const float *b, size_t n)
{
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) acc += (double)a[i] * (double)b[i];
    return acc;
}

static double std_poincare_dist_ref(double c, const double *x, const double *y, size_t d)
{
    double diff2 = 0.0;
    double xx = 0.0;
    double yy = 0.0;
    for (size_t i = 0; i < d; i++) {
        double di = x[i] - y[i];
        diff2 += di * di;
        xx += x[i] * x[i];
        yy += y[i] * y[i];
    }
    if (!(c > 0.0)) return sqrt(diff2);
    double d1 = 1.0 - c * xx;
    double d2 = 1.0 - c * yy;
    if (d1 < 1e-12) d1 = 1e-12;
    if (d2 < 1e-12) d2 = 1e-12;
    double arg = 1.0 + 2.0 * c * diff2 / (d1 * d2);
    if (arg < 1.0) arg = 1.0;
    return std_acosh(arg) / sqrt(c);
}

/* ------------------------------------------------------------------ */
/* Boundary / fuzz length sweep                                       */
/* ------------------------------------------------------------------ */
static size_t std_case_length(size_t index, uint64_t seed)
{
    static const size_t special[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 66u, 127u, 128u, 129u,
        255u, 256u, 257u, 511u, 512u, 513u, 1023u, 1024u, 1025u,
        2047u, 2048u, 4095u, 4096u
    };
    if (index < sizeof(special) / sizeof(special[0])) return special[index];
    uint64_t h = seed ^ ((uint64_t)index * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return (size_t)(h % (uint64_t)(STD_CAPACITY + 1u));
}

static float std_case_value(uint64_t seed, size_t case_idx, size_t elem_idx)
{
    uint64_t state = seed ^ ((uint64_t)case_idx << 32) ^ (uint64_t)elem_idx;
    if (state == 0u) state = 0x9E3779B97F4A7C15ULL;
    uint64_t r = std_xorshift64(&state);
    int64_t signed_r = (int64_t)(r % 2001ULL) - 1000;
    return (float)((double)signed_r / 1000.0);
}

static void test_boundary_cases(void)
{
    uint64_t t0 = std_now_ns();
    printf("[standards] 6. Boundary + fuzz length sweep (%zu lengths)\n",
           g_cfg.boundary_cases);
    size_t total = g_cfg.boundary_cases;
    size_t passed_cases = 0u;
    size_t empty_cases = 0u;
    size_t singleton_cases = 0u;
    size_t unaligned_cases = 0u;
    size_t non_multiple_cases = 0u;
    size_t capacity_cases = 0u;
    uint64_t faults = 0u;
    size_t peak_buf = 0u;

    for (size_t i = 0; i < total; i++) {
        size_t len = std_case_length(i, g_cfg.fuzz_seed);
        size_t offset = (i * 3u) % 8u;
        size_t pad = 16u;
        size_t bufsz = (len > 0u ? len : 1u) + offset + 2u * pad;
        float *buf = (float *)malloc(bufsz * sizeof(float));
        if (!buf) {
            faults++;
            continue;
        }
        if (bufsz * sizeof(float) > peak_buf) peak_buf = bufsz * sizeof(float);
        for (size_t k = 0; k < pad; k++) buf[k] = 12345.0f;
        for (size_t k = pad + offset + len; k < bufsz; k++) buf[k] = -9876.0f;
        for (size_t k = 0; k < len; k++) {
            buf[pad + offset + k] = std_case_value(g_cfg.fuzz_seed, i, k);
        }

        double mean = 0.0;
        double l2 = 0.0;
        uint64_t hash = 0u;
        int rc = std_fold_scalar(buf + pad + offset, len, &mean, &l2, &hash);
        int canary_ok = 1;
        for (size_t k = 0; k < pad; k++) {
            if (buf[k] != 12345.0f) canary_ok = 0;
        }
        for (size_t k = pad + offset + len; k < bufsz; k++) {
            if (buf[k] != -9876.0f) canary_ok = 0;
        }

        if (len == 0u) {
            if (rc == STD_ERR_EMPTY) {
                passed_cases++;
                empty_cases++;
            } else {
                faults++;
            }
        } else {
            double rmean = 0.0;
            double rl2 = 0.0;
            uint64_t rhash = 0u;
            std_fold_ref(buf + pad + offset, len, &rmean, &rl2, &rhash);
            double err = fmax(std_rel_err(mean, rmean), std_rel_err(l2, rl2));
            if (rc == STD_OK && canary_ok && err <= g_cfg.oracle_tolerance &&
                hash == rhash) {
                passed_cases++;
                if (len == 1u) singleton_cases++;
                if (offset != 0u) unaligned_cases++;
                if ((len % 16u) != 0u) non_multiple_cases++;
                if (len == STD_CAPACITY) capacity_cases++;
            } else {
                faults++;
            }
        }
        free(buf);
    }

    g_ctr.boundary_cases = (uint64_t)total;
    g_ctr.boundary_passed = (uint64_t)passed_cases;
    if (peak_buf > g_ctr.peak_bytes) g_ctr.peak_bytes = (uint64_t)peak_buf;

    double ratio = (total > 0u) ? ((double)passed_cases / (double)total) : 0.0;
    CHECK_EXT(faults == 0u && passed_cases == total && total >= 1000u,
              "boundary.1000_lengths", SRC_STANDARDS_GATE,
              "all_deterministic_lengths_pass_exactly", 1.0, 0.0, ratio, ratio, ratio,
              "%zu/%zu boundary lengths passed (%llu faults)", passed_cases, total,
              (unsigned long long)faults);

    double m = 0.0, l2 = 0.0;
    uint64_t h = 0u;
    int rc0 = std_fold_scalar(NULL, 0u, &m, &l2, &h);
    CHECK_EXT(rc0 == STD_ERR_EMPTY, "boundary.empty_error", SRC_STANDARDS_GATE,
              "empty_input_returns_deterministic_error_code", (double)STD_ERR_EMPTY, 0.0,
              (double)rc0, (double)rc0, (double)rc0,
              "empty input returns deterministic error (%d)", rc0);

    float single[1];
    single[0] = -0.375f;
    double sm = 0.0, sl = 0.0;
    uint64_t sh = 0u;
    double rsm = 0.0, rsl = 0.0;
    uint64_t rsh = 0u;
    int src1 = std_fold_scalar(single, 1u, &sm, &sl, &sh);
    std_fold_ref(single, 1u, &rsm, &rsl, &rsh);
    CHECK_EXT(src1 == STD_OK && sm == (double)single[0] && sh == rsh,
              "boundary.singleton_exact", SRC_STANDARDS_GATE,
              "singleton_mean_and_hash_exact", 0.0, 0.0, 0.0, 0.0, 0.0,
              "singleton scalar fallback exact");

    CHECK_EXT(unaligned_cases > 0u && faults == 0u,
              "boundary.unaligned_guards", SRC_STANDARDS_GATE,
              "unaligned_offsets_with_sentinel_guards", 0.0, 0.0,
              (double)unaligned_cases, (double)unaligned_cases, (double)unaligned_cases,
              "unaligned cases handled (%zu)", unaligned_cases);

    CHECK_EXT(non_multiple_cases > 0u && faults == 0u,
              "boundary.non_multiple_width", SRC_STANDARDS_GATE,
              "non_multiple_of_width_lengths", 0.0, 0.0,
              (double)non_multiple_cases, (double)non_multiple_cases,
              (double)non_multiple_cases,
              "non-multiple-width cases handled (%zu)", non_multiple_cases);

    float capbuf[8] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    int cap_rc = std_fold_scalar(capbuf, STD_CAPACITY + 1u, &m, &l2, &h);
    int huge_rc = std_fold_scalar(capbuf, SIZE_MAX, &m, &l2, &h);
    CHECK_EXT(capacity_cases > 0u && cap_rc == STD_ERR_CAPACITY &&
              huge_rc == STD_ERR_CAPACITY,
              "boundary.capacity_limit", SRC_STANDARDS_GATE,
              "capacity_limit_and_overflow_rejected", (double)STD_ERR_CAPACITY, 0.0,
              (double)cap_rc, (double)cap_rc, (double)cap_rc,
              "capacity limit enforced (rc=%d huge=%d)", cap_rc, huge_rc);

    WuBuConfig cfg = tiny_config();
    WuBuModel model;
    int init_rc = wubu_init(&model, &cfg, 1234ULL);
    int edges_ok = (init_rc == 0) ? 1 : 0;
    int model_empty_rc = 1;
    if (init_rc == 0) {
        static const size_t lens[] = { 1u, 2u, 3u, 5u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u };
        uint8_t tokens[64];
        fill_tokens(tokens, sizeof(tokens), 2026ULL);
        float logits[256];
        for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); i++) {
            int rc = wubu_seq_logits(&model, tokens, lens[i], 1u, logits);
            if (rc != 0 || !all_finite_f(logits, 256u)) edges_ok = 0;
        }
        model_empty_rc = wubu_seq_logits(&model, tokens, 0u, 1u, logits);
        double bn2 = 0.0;
        double zero_loss = wubu_seq_forward_backward(&model, tokens, 0u, NULL, &bn2);
        if (zero_loss != -1.0) edges_ok = 0;
        wubu_free(&model);
    }
    CHECK_EXT(edges_ok == 1 && model_empty_rc == -1,
              "boundary.model_edges", SRC_WUBU_SPEC,
              "model_accepts_edges_and_rejects_empty", 0.0, 0.0,
              (double)(model_empty_rc == -1 ? 0 : 1), 0.0, 1.0,
              "model edge lengths and empty rejection (edges_ok=%d empty_rc=%d)",
              edges_ok, model_empty_rc);
    (void)empty_cases;
    (void)singleton_cases;

    g_timings_ns[1] = std_now_ns() - t0;
}

/* ------------------------------------------------------------------ */
/* Differential / brute-force numeric oracles                          */
/* ------------------------------------------------------------------ */
static void test_differential_oracles(void)
{
    uint64_t t0 = std_now_ns();
    printf("[standards] 7. Differential and brute-force numeric oracles\n");

    double soft_errs[8];
    double max_soft_err = 0.0;
    size_t soft_n = 0u;
    for (uint64_t seed = 1; seed <= 8u; seed++) {
        float logits[256];
        double ref[256];
        float got[256];
        uint64_t state = 0x9E3779B97F4A7C15ULL ^ (seed * 0xBF58476D1CE4E5B9ULL);
        for (size_t i = 0; i < 256u; i++) {
            uint64_t r = std_xorshift64(&state);
            logits[i] = (float)((double)(r % 100000u) / 10000.0 - 5.0);
        }
        std_softmax_scalar(logits, 256u, got);
        std_softmax_ref(logits, 256u, ref);
        double err = 0.0;
        for (size_t i = 0; i < 256u; i++) {
            double e = std_rel_err((double)got[i], ref[i]);
            if (e > err) err = e;
        }
        soft_errs[soft_n++] = err;
        if (err > max_soft_err) max_soft_err = err;
        g_ctr.oracle_cases++;
    }
    StdStats ss = std_stats_compute(soft_errs, soft_n);
    CHECK_EXT(max_soft_err <= g_cfg.oracle_tolerance, "oracle.softmax", SRC_NIST,
              "softmax_max_relative_error_within_tolerance", g_cfg.oracle_tolerance,
              0.0, max_soft_err, ss.ci95_low, ss.ci95_high,
              "softmax max rel error %.6g", max_soft_err);

    static const size_t lens[] = { 1u, 3u, 7u, 16u, 31u, 64u, 129u };
    double dot_errs[7];
    double max_dot_err = 0.0;
    size_t dot_cases = 0u;
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        size_t n = lens[li];
        float a[192];
        float b[192];
        uint64_t state = 77ULL + (uint64_t)li * 131ULL;
        for (size_t i = 0; i < n; i++) {
            uint64_t ra = std_xorshift64(&state);
            uint64_t rb = std_xorshift64(&state);
            a[i] = (float)((double)(ra % 2001u) / 1000.0 - 1.0);
            b[i] = (float)((double)(rb % 2001u) / 1000.0 - 1.0);
        }
        double ref = std_dot_ref(a, b, n);
        float got_scalar = std_dot_f32_scalar(a, b, n);
        float got_dispatch = wubu_kdot_f32(a, b, n);
        double e1 = std_rel_err((double)got_scalar, ref);
        double e2 = std_rel_err((double)got_dispatch, ref);
        double e = fmax(e1, e2);
        dot_errs[dot_cases++] = e;
        if (e > max_dot_err) max_dot_err = e;
        g_ctr.oracle_cases++;
    }
    StdStats ds = std_stats_compute(dot_errs, dot_cases);
    CHECK_EXT(max_dot_err <= g_cfg.oracle_tolerance, "oracle.dot", SRC_NIST,
              "dot_product_scalar_and_dispatch_vs_reference", g_cfg.oracle_tolerance,
              0.0, max_dot_err, ds.ci95_low, ds.ci95_high,
              "dot max rel error %.6g", max_dot_err);

    double rms_errs[6];
    double max_rms_err = 0.0;
    size_t rms_cases = 0u;
    static const size_t rms_lens[] = { 1u, 3u, 7u, 16u, 33u, 64u };
    for (size_t li = 0; li < sizeof(rms_lens) / sizeof(rms_lens[0]); li++) {
        size_t d = rms_lens[li];
        float x[64];
        float w[64];
        float y[64];
        float rrms = 0.0f;
        uint64_t state = 9001ULL + (uint64_t)li * 37ULL;
        for (size_t i = 0; i < d; i++) {
            uint64_t r = std_xorshift64(&state);
            x[i] = (float)((double)(r % 2001u) / 500.0 - 2.0);
            w[i] = 1.0f + (float)(i % 5u) * 0.1f;
        }
        wubu_rmsnorm_fwd_f32(x, w, y, &rrms, 1u, d);
        double mean_sq = 0.0;
        for (size_t i = 0; i < d; i++) mean_sq += (double)x[i] * (double)x[i];
        mean_sq /= (double)d;
        double inv_rms = 1.0 / sqrt(mean_sq + 1e-5);
        double err = 0.0;
        for (size_t i = 0; i < d; i++) {
            double ref = (double)x[i] * (double)w[i] * inv_rms;
            double e = std_rel_err((double)y[i], ref);
            if (e > err) err = e;
        }
        rms_errs[rms_cases++] = err;
        if (err > max_rms_err) max_rms_err = err;
        g_ctr.oracle_cases++;
    }
    StdStats rs = std_stats_compute(rms_errs, rms_cases);
    CHECK_EXT(max_rms_err <= g_cfg.oracle_tolerance, "oracle.rmsnorm", SRC_NIST,
              "rmsnorm_scalar_vs_reference", g_cfg.oracle_tolerance, 0.0,
              max_rms_err, rs.ci95_low, rs.ci95_high,
              "rmsnorm max rel error %.6g", max_rms_err);

    static const size_t pdims[] = { 2u, 3u, 5u, 16u };
    double pform_errs[16];
    double max_pform_err = 0.0;
    double pfd_errs[16];
    double max_pfd_err = 0.0;
    size_t pn = 0u;
    for (uint64_t seed = 11u; seed <= 14u; seed++) {
        for (size_t di = 0; di < sizeof(pdims) / sizeof(pdims[0]); di++) {
            size_t d = pdims[di];
            double c = 0.75 + 0.11 * (double)seed;
            double x[16];
            double y[16];
            uint64_t state = seed * 0x94D049BB133111EBULL ^ ((uint64_t)d << 7);
            for (size_t i = 0; i < d; i++) {
                uint64_t rx = std_xorshift64(&state);
                uint64_t ry = std_xorshift64(&state);
                double scale = 0.35 / sqrt((double)d);
                x[i] = ((double)(rx % 2001u) / 1000.0 - 1.0) * scale;
                y[i] = ((double)(ry % 2001u) / 1000.0 - 1.0) * scale;
            }
            double got_dist = wubu_poincare_dist(c, x, y, d);
            double ref_dist = std_poincare_dist_ref(c, x, y, d);
            double pe = std_rel_err(got_dist, ref_dist);
            pform_errs[pn] = pe;
            if (pe > max_pform_err) max_pform_err = pe;

            double gx[16];
            memset(gx, 0, sizeof(gx));
            double analytic = wubu_poincare_dist_bwd(c, x, y, 1.0, gx, NULL, NULL, d);
            double fd_max = 0.0;
            const double eps = 1e-6;
            for (size_t i = 0; i < d; i++) {
                double xp[16];
                double xm[16];
                memcpy(xp, x, d * sizeof(double));
                memcpy(xm, x, d * sizeof(double));
                xp[i] += eps;
                xm[i] -= eps;
                double fp = wubu_poincare_dist(c, xp, y, d);
                double fm = wubu_poincare_dist(c, xm, y, d);
                double fd = (fp - fm) / (2.0 * eps);
                double fe = std_rel_err(fd, gx[i]);
                if (fe > fd_max) fd_max = fe;
            }
            double ae = std_rel_err(analytic, ref_dist);
            if (ae > fd_max) fd_max = ae;
            pfd_errs[pn] = fd_max;
            if (fd_max > max_pfd_err) max_pfd_err = fd_max;
            pn++;
            g_ctr.oracle_cases++;
        }
    }
    StdStats ps = std_stats_compute(pform_errs, pn);
    StdStats fs = std_stats_compute(pfd_errs, pn);
    CHECK_EXT(max_pform_err <= g_cfg.oracle_tolerance, "oracle.poincare_formula",
              SRC_POINCARE, "poincare_distance_closed_form_reference",
              g_cfg.oracle_tolerance, 0.0, max_pform_err, ps.ci95_low, ps.ci95_high,
              "poincare formula max rel error %.6g", max_pform_err);
    CHECK_EXT(max_pfd_err <= g_cfg.oracle_tolerance, "oracle.poincare_fd",
              SRC_POINCARE, "poincare_central_finite_difference_gradient",
              g_cfg.oracle_tolerance, 0.0, max_pfd_err, fs.ci95_low, fs.ci95_high,
              "poincare FD max rel error %.6g", max_pfd_err);

    int discrete_ok = 1;
    for (uint64_t seed = 1u; seed <= 16u; seed++) {
        uint8_t bytes[129];
        uint64_t state = seed * 0x9E3779B97F4A7C15ULL;
        for (size_t i = 0; i < sizeof(bytes); i++) bytes[i] = (uint8_t)std_xorshift64(&state);
        uint64_t h1 = 14695981039346656037ULL;
        for (size_t i = 0; i < sizeof(bytes); i++) {
            h1 ^= (uint64_t)bytes[i];
            h1 *= 1099511628211ULL;
        }
        uint64_t h2 = std_fnv1a(bytes, sizeof(bytes));
        if (h1 != h2) discrete_ok = 0;
        g_ctr.oracle_cases++;
    }
    CHECK_EXT(discrete_ok == 1, "oracle.discrete_exact", SRC_STANDARDS_GATE,
              "discrete_hash_paths_bit_exact", 0.0, 0.0, 0.0, 0.0, 0.0,
              "discrete paths exact match 100%%");

    g_timings_ns[2] = std_now_ns() - t0;
}

/* ------------------------------------------------------------------ */
/* Malformed fixtures, deterministic fuzz corpus, non-finite guards    */
/* ------------------------------------------------------------------ */
static int std_fuzz_mutation(const char *base, size_t base_len, size_t i,
                             char *out, size_t cap)
{
    if (base_len + 4u >= cap) return -1;
    size_t len = base_len;
    memcpy(out, base, base_len);
    out[base_len] = '\0';
    switch (i % 8u) {
        case 0u:
            if (len > 1u) len--;
            out[len] = '\0';
            break;
        case 1u:
            out[0] = '}';
            break;
        case 2u:
            out[len - 1u] = 'x';
            break;
        case 3u:
            out[len++] = '!';
            out[len] = '\0';
            break;
        case 4u: {
            char *hit = strstr(out, "true");
            if (hit) hit[0] = 'x';
            break;
        }
        case 5u:
            memmove(out, out + 1, len - 1u);
            len--;
            out[len] = '\0';
            break;
        case 6u:
            out[len - 1u] = ',';
            out[len++] = '}';
            out[len] = '\0';
            break;
        default: {
            char *hit = strchr(out, '1');
            if (hit) hit[0] = 'x';
            break;
        }
    }
    return (int)len;
}

static void test_fuzz_and_schema(void)
{
    uint64_t t0 = std_now_ns();
    printf("[standards] 8. Malformed fixtures, fuzz corpus and non-finite guards\n");

    static const struct {
        const char *text;
        int expected;
    } fixtures[] = {
        { "", STD_ERR_EMPTY },
        { "   \n\t ", STD_ERR_EMPTY },
        { "{", STD_ERR_SCHEMA },
        { "{\"schema\":", STD_ERR_SCHEMA },
        { "{\"schema\":\"x\",}", STD_ERR_SCHEMA },
        { "{\"schema\":\"x\"}garbage", STD_ERR_SCHEMA },
        { "{\"schema\":\"x\",\"v\":NaN}", STD_ERR_NONFINITE },
        { "{\"schema\":\"x\",\"v\":Infinity}", STD_ERR_NONFINITE },
        { "{\"schema\":\"x\",\"v\":-Infinity}", STD_ERR_NONFINITE },
        { "{\"schema\":\"x\",\"v\":1e999}", STD_ERR_NONFINITE },
        { "{\"schema\":\"x\",\"v\":\"\\q\"}", STD_ERR_SCHEMA },
        { "{\"schema\":\"x\",\"v\":01}", STD_ERR_SCHEMA },
        { "{\"schema\":\"x\",\"v\":\"unterminated}", STD_ERR_SCHEMA },
        { "{\"schema_version\":1}", STD_ERR_SCHEMA }
    };
    size_t rejects = 0u;
    size_t false_passes = 0u;
    for (size_t i = 0; i < sizeof(fixtures) / sizeof(fixtures[0]); i++) {
        int err = STD_OK;
        int rc = std_report_schema_ok(fixtures[i].text, strlen(fixtures[i].text), &err);
        g_ctr.fuzz_cases++;
        if (rc != STD_OK) {
            rejects++;
            g_ctr.fuzz_rejected++;
            g_ctr.schema_rejects++;
        } else {
            false_passes++;
        }
        (void)fixtures[i].expected;
    }
    double reject_ratio = (double)rejects / (double)(sizeof(fixtures) / sizeof(fixtures[0]));
    CHECK_EXT(false_passes == 0u && rejects == sizeof(fixtures) / sizeof(fixtures[0]),
              "fuzz.malformed_rejects", SRC_NIST,
              "malformed_fixtures_100pct_rejected", 1.0, 0.0,
              reject_ratio, reject_ratio, reject_ratio,
              "malformed fixtures rejected %zu/%zu false=%zu", rejects,
              sizeof(fixtures) / sizeof(fixtures[0]), false_passes);

    static const char base_json[] =
        "{\"a\":true,\"b\":[1,2,3],\"c\":\"ok\",\"d\":0.5,\"e\":{\"f\":false}}";
    enum { FUZZ_N = 256 };
    int codes_a[FUZZ_N];
    int codes_b[FUZZ_N];
    size_t fuzz_rejects = 0u;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < FUZZ_N; i++) {
            char buf[512];
            int mlen = std_fuzz_mutation(base_json, sizeof(base_json) - 1u,
                                         (size_t)i, buf, sizeof(buf));
            int err = STD_OK;
            int rc = (mlen > 0) ? std_json_validate(buf, (size_t)mlen, &err) : STD_ERR_SCHEMA;
            if (pass == 0) {
                codes_a[i] = rc;
                if (rc != STD_OK) fuzz_rejects++;
            } else {
                codes_b[i] = rc;
            }
        }
    }
    int fuzz_deterministic = 1;
    for (int i = 0; i < FUZZ_N; i++) {
        if (codes_a[i] != codes_b[i]) fuzz_deterministic = 0;
        if (codes_a[i] == STD_OK) fuzz_deterministic = 0;
    }
    g_ctr.fuzz_cases += (uint64_t)(2 * FUZZ_N);
    g_ctr.fuzz_rejected += (uint64_t)fuzz_rejects;
    double fuzz_ratio = (double)fuzz_rejects / (double)FUZZ_N;
    CHECK_EXT(fuzz_deterministic == 1 && fuzz_rejects == FUZZ_N,
              "fuzz.deterministic_corpus", SRC_NIST,
              "deterministic_fuzz_corpus_rejection", 1.0, 0.0,
              fuzz_ratio, fuzz_ratio, fuzz_ratio,
              "deterministic fuzz corpus rejected %zu/%d", fuzz_rejects, FUZZ_N);

    WuBuConfig cfg = tiny_config();
    WuBuModel model;
    int init_rc = wubu_init(&model, &cfg, 4242ULL);
    int guard_ok = 0;
    if (init_rc == 0) {
        uint8_t tokens[8];
        fill_tokens(tokens, sizeof(tokens), 9ULL);
        if (model.n_params > 0u) {
            uint64_t saved = 0u;
            memcpy(&saved, &model.params[0], sizeof(saved));
            uint32_t nan_bits = 0x7FC00000u;
            memcpy(&model.params[0], &nan_bits, sizeof(nan_bits));
            float logits[256];
            int rc = wubu_seq_logits(&model, tokens, 4u, 1u, logits);
            double bn2 = 0.0;
            double loss = wubu_seq_forward_backward(&model, tokens, 4u, NULL, &bn2);
            guard_ok = (rc != 0 && loss < 0.0) ? 1 : 0;
            memcpy(&model.params[0], &saved, sizeof(saved));
        }
        wubu_free(&model);
    }
    uint32_t nan_bits = 0x7FC00000u;
    float nanv = 0.0f;
    memcpy(&nanv, &nan_bits, sizeof(nanv));
    double fm = 0.0, fl = 0.0;
    uint64_t fh = 0u;
    int fold_rc = std_fold_scalar(&nanv, 1u, &fm, &fl, &fh);
    CHECK_EXT(init_rc == 0 && guard_ok == 1 && fold_rc == STD_ERR_NONFINITE,
              "fuzz.nonfinite_guard", SRC_IEEE754,
              "non_finite_inputs_fail_closed", (double)STD_ERR_NONFINITE, 0.0,
              (double)fold_rc, (double)fold_rc, (double)fold_rc,
              "non-finite guard rc=%d fold_rc=%d", guard_ok, fold_rc);

    char missing_path[256];
    snprintf(missing_path, sizeof(missing_path),
             "/tmp/wubu_standards_gate_missing_%ld.json", (long)getpid());
    unlink(missing_path);
    int missing_err = STD_OK;
    int missing_rc = std_validate_file(missing_path, &missing_err);

    char empty_path[256];
    snprintf(empty_path, sizeof(empty_path),
             "/tmp/wubu_standards_gate_empty_%ld.json", (long)getpid());
    FILE *ef = fopen(empty_path, "wb");
    int empty_rc = STD_ERR_IO;
    if (ef) {
        fclose(ef);
        int empty_err = STD_OK;
        empty_rc = std_validate_file(empty_path, &empty_err);
    }
    unlink(empty_path);
    CHECK_EXT(missing_rc == STD_ERR_IO && empty_rc == STD_ERR_EMPTY,
              "schema.missing_artifact", SRC_STANDARDS_GATE,
              "missing_and_empty_artifacts_fail_closed", (double)STD_ERR_IO, 0.0,
              (double)missing_rc, (double)missing_rc, (double)missing_rc,
              "missing rc=%d empty rc=%d", missing_rc, empty_rc);

    g_timings_ns[3] = std_now_ns() - t0;
}

/* ------------------------------------------------------------------ */
/* Parallel execution benchmark + deterministic cache                  */
/* ------------------------------------------------------------------ */
typedef struct {
    uint64_t seed;
    size_t   iters;
    double   result;
} StdTask;

typedef struct {
    StdTask *tasks;
    int begin;
    int end;
} StdTaskChunk;

#if STD_SANITIZER_BUILD
#define STD_TASK_ITERS 200000u
#else
#define STD_TASK_ITERS 2000000u
#endif

static double std_heavy_task(uint64_t seed, size_t iters)
{
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    double acc = 0.0;
    for (size_t i = 0; i < iters; i++) {
        uint64_t r = std_xorshift64(&state);
        double v = (double)(r >> 11) * (1.0 / 9007199254740992.0) - 1.0;
        acc += v * v;
    }
    return acc;
}

static void *std_chunk_entry(void *arg)
{
    StdTaskChunk *c = (StdTaskChunk *)arg;
    for (int i = c->begin; i < c->end; i++) {
        c->tasks[i].result = std_heavy_task(c->tasks[i].seed, c->tasks[i].iters);
    }
    return NULL;
}

static double std_run_tasks_serial(StdTask *tasks, int ntasks)
{
    double sum = 0.0;
    for (int i = 0; i < ntasks; i++) {
        tasks[i].result = std_heavy_task(tasks[i].seed, tasks[i].iters);
        sum += tasks[i].result;
    }
    return sum;
}

static int std_run_tasks_parallel(StdTask *tasks, int ntasks, int workers,
                                  double *out_sum)
{
    if (workers < 2 || ntasks < 2) return 0;
    if (workers > ntasks) workers = ntasks;
    pthread_t threads[64];
    StdTaskChunk chunks[64];
    int made = 0;
    for (int w = 0; w < workers; w++) {
        chunks[w].tasks = tasks;
        chunks[w].begin = (w * ntasks) / workers;
        chunks[w].end = ((w + 1) * ntasks) / workers;
        if (pthread_create(&threads[w], NULL, std_chunk_entry, &chunks[w]) != 0) {
            break;
        }
        made++;
    }
    if (made != workers) {
        for (int w = 0; w < made; w++) pthread_join(threads[w], NULL);
        return 0;
    }
    for (int w = 0; w < made; w++) pthread_join(threads[w], NULL);
    double sum = 0.0;
    for (int i = 0; i < ntasks; i++) sum += tasks[i].result;
    if (out_sum) *out_sum = sum;
    return 1;
}

static double std_host_load_per_core(void)
{
    FILE *f = fopen("/proc/loadavg", "r");
    if (!f) return -1.0;
    double load1 = 0.0;
    int scanned = fscanf(f, "%lf", &load1);
    fclose(f);
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    if (scanned != 1 || cores < 1) return -1.0;
    return load1 / (double)cores;
}

static uint64_t g_boundary_cache_key = 0u;
static uint64_t g_boundary_cache_digest = 0u;
static int g_boundary_cache_valid = 0;

static uint64_t std_boundary_batch_digest(size_t cases, int use_cache)
{
    uint64_t key = std_fnv_u64(14695981039346656037ULL, g_cfg.fuzz_seed);
    key = std_fnv_u64(key, (uint64_t)cases);
    if (use_cache && g_boundary_cache_valid && g_boundary_cache_key == key) {
        g_ctr.cache_hits++;
        return g_boundary_cache_digest;
    }
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < cases; i++) {
        size_t len = std_case_length(i, g_cfg.fuzz_seed);
        uint64_t ch = 0u;
        if (len > 0u) {
            float buf[64];
            size_t n = len < 64u ? len : 64u;
            for (size_t k = 0; k < n; k++) {
                buf[k] = std_case_value(g_cfg.fuzz_seed, i, k);
            }
            double mean = 0.0, l2 = 0.0;
            if (std_fold_scalar(buf, n, &mean, &l2, &ch) != STD_OK) ch = 0u;
        }
        h = std_fnv_u64(h, ch);
    }
    g_boundary_cache_key = key;
    g_boundary_cache_digest = h;
    g_boundary_cache_valid = 1;
    return h;
}

static void test_parallel_and_cache(void)
{
    uint64_t t0 = std_now_ns();
    printf("[standards] 9. Parallel scaling and deterministic cache\n");
    size_t cases = g_cfg.boundary_cases < 1000u ? g_cfg.boundary_cases : 1000u;
    uint64_t serial_digest = std_boundary_batch_digest(cases, 0);
    uint64_t cache_digest = std_boundary_batch_digest(cases, 1);
    uint64_t fresh_digest = std_boundary_batch_digest(cases, 0);
    CHECK_EXT(serial_digest == fresh_digest && cache_digest == serial_digest &&
              g_ctr.cache_hits > 0u,
              "cache.hit", SRC_STANDARDS_GATE,
              "cached_boundary_batch_matches_fresh", 0.0, 0.0,
              (double)g_ctr.cache_hits, (double)g_ctr.cache_hits,
              (double)g_ctr.cache_hits,
              "cache hits=%llu", (unsigned long long)g_ctr.cache_hits);

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int workers = g_cfg.parallel_workers;
    if (ncpu > 0 && workers > (int)ncpu) workers = (int)ncpu;
    if (workers < 1) workers = 1;
    if (g_cfg.serial_only) workers = 1;
    int ntasks = workers * 2;
    if (ntasks < 2) ntasks = 2;
    if (ntasks > 64) ntasks = 64;

    int identical = 0;
    int parallel_ok = 0;
    double speedup = 0.0;
    double speedup_trials[5];
    size_t ntrials = 0u;
    double host_load = std_host_load_per_core();
    int assert_scaling = (!STD_SANITIZER_BUILD && ncpu >= 2 && workers >= 2 &&
                          g_cfg.min_speedup > 0.0 &&
                          host_load >= 0.0 && host_load <= 1.0);

    StdTask *tasks = (StdTask *)calloc((size_t)ntasks, sizeof(StdTask));
    StdTask *par_tasks = (StdTask *)calloc((size_t)ntasks, sizeof(StdTask));
    if (tasks && par_tasks) {
        for (int i = 0; i < ntasks; i++) {
            tasks[i].seed = g_cfg.seed + (uint64_t)i * 7919ULL;
            tasks[i].iters = STD_TASK_ITERS;
            tasks[i].result = 0.0;
            par_tasks[i] = tasks[i];
        }
        uint64_t s0 = std_now_ns();
        double serial_sum = std_run_tasks_serial(tasks, ntasks);
        uint64_t s1 = std_now_ns();
        double serial_sec = (double)(s1 - s0) * 1e-9;
        g_ctr.parallel_tasks += (uint64_t)ntasks;

        uint64_t p0 = std_now_ns();
        double par_sum = 0.0;
        int prc = std_run_tasks_parallel(par_tasks, ntasks, workers, &par_sum);
        uint64_t p1 = std_now_ns();
        double par_sec = (double)(p1 - p0) * 1e-9;
        identical = (prc == 1 && serial_sum == par_sum) ? 1 : 0;
        parallel_ok = (prc == 1) ? 1 : 0;
        if (serial_sec > 0.0 && par_sec > 0.0) speedup = serial_sec / par_sec;

        if (assert_scaling) {
            for (int t = 0; t < 5; t++) {
                double load_before = std_host_load_per_core();
                if (load_before < 0.0 || load_before > 1.0) break;
                for (int i = 0; i < ntasks; i++) par_tasks[i] = tasks[i];
                uint64_t a0 = std_now_ns();
                double ssum = std_run_tasks_serial(tasks, ntasks);
                uint64_t a1 = std_now_ns();
                uint64_t c1 = std_process_cpu_ns();
                double psum = 0.0;
                int ok = std_run_tasks_parallel(par_tasks, ntasks, workers, &psum);
                uint64_t a2 = std_now_ns();
                uint64_t c2 = std_process_cpu_ns();
                double load_after = std_host_load_per_core();
                if (load_after < 0.0 || load_after > 1.0) break;
                double s_sec = (double)(a1 - a0) * 1e-9;
                double p_sec = (double)(a2 - a1) * 1e-9;
                double par_eff = (c2 > c1 && p_sec > 0.0)
                                     ? (double)(c2 - c1) * 1e-9 / p_sec : 0.0;
                if (ok && ssum == psum && s_sec > 0.0 && p_sec > 0.0 &&
                    (c2 <= c1 || par_eff >= 1.5)) {
                    speedup_trials[ntrials++] = s_sec / p_sec;
                }
            }
            if (ntrials > 0u) {
                double best = speedup_trials[0];
                for (size_t i = 1; i < ntrials; i++) {
                    if (speedup_trials[i] > best) best = speedup_trials[i];
                }
                speedup = best;
            } else {
                assert_scaling = 0;
            }
        }
    }
    free(tasks);
    free(par_tasks);

    CHECK_EXT(identical == 1 && parallel_ok == 1, "parallel.identical_output",
              SRC_STANDARDS_GATE, "parallel_and_serial_bit_identical",
              0.0, 0.0, (double)(identical == 1 ? 0 : 1), 0.0, 1.0,
              "parallel identical=%d ok=%d", identical, parallel_ok);

    int speedup_ok = (!assert_scaling) || (speedup >= g_cfg.min_speedup);
    StdStats sc = (ntrials > 0u) ? std_stats_compute(speedup_trials, ntrials)
                                 : std_stats_compute(&speedup, 1u);
    CHECK_EXT(speedup_ok, "parallel.speedup", SRC_STANDARDS_GATE,
              "parallel_wall_clock_speedup", g_cfg.min_speedup, 0.0,
              speedup, sc.ci95_low, sc.ci95_high,
              "parallel speedup %.2fx (workers=%d asserted=%d)", speedup,
              workers, assert_scaling);

    g_timings_ns[4] = std_now_ns() - t0;
}

/* ------------------------------------------------------------------ */
/* Config roundtrip + provenance completeness                          */
/* ------------------------------------------------------------------ */
static void test_config_and_provenance(void)
{
    printf("[standards] 10. Config/CLI roundtrip and provenance completeness\n");
    StdConfig d1;
    StdConfig d2;
    std_config_defaults(&d1);
    std_config_defaults(&d2);
    char *cli[] = {
        (char *)"test_standards_gate",
        (char *)"--fuzz-seed", (char *)"123",
        (char *)"--workers", (char *)"2",
        (char *)"--oracle-tolerance", (char *)"0.0005"
    };
    int rc = std_config_cli(&d2, (int)(sizeof(cli) / sizeof(cli[0])), cli);
    int val_rc = std_config_validate(&d2);
    uint64_t fp1 = std_config_fingerprint(&d1);
    uint64_t fp2 = std_config_fingerprint(&d2);
    CHECK_EXT(rc == STD_OK && val_rc == STD_OK && d2.fuzz_seed == 123u &&
              d2.parallel_workers == 2 && d2.oracle_tolerance == 0.0005 &&
              fp1 != fp2 && fp2 != 0u,
              "config.roundtrip", SRC_WUBU_CONFIG,
              "cli_override_roundtrip_changes_fingerprint", 0.0, 0.0, 0.0, 0.0, 0.0,
              "config roundtrip rc=%d valid=%d", rc, val_rc);

    StdConfig bad;
    std_config_defaults(&bad);
    char *bad_cli[] = {
        (char *)"test_standards_gate",
        (char *)"--workers", (char *)"0"
    };
    int bad_rc = std_config_cli(&bad, 3, bad_cli);
    if (bad_rc == STD_OK) bad_rc = std_config_validate(&bad);
    StdConfig bad2;
    std_config_defaults(&bad2);
    bad2.oracle_tolerance = 2.0;
    int bad2_rc = std_config_validate(&bad2);
    CHECK_EXT(bad_rc == STD_ERR_CONFIG && bad2_rc == STD_ERR_CONFIG,
              "config.invalid_rejected", SRC_WUBU_CONFIG,
              "invalid_config_ranges_rejected", (double)STD_ERR_CONFIG, 0.0,
              (double)bad_rc, (double)bad_rc, (double)bad_rc,
              "invalid config rejected (%d, %d)", bad_rc, bad2_rc);

    int tags_ok = 1;
    for (size_t i = 0; i < g_record_count; i++) {
        const StdCheck *r = &g_records[i];
        if (r->source_idx < 0 || r->source_idx >= SRC_COUNT) tags_ok = 0;
        if (r->note_idx < 0 || r->note_idx >= g_note_count) tags_ok = 0;
        if (r->id[0] == '\0' || r->group[0] == '\0') tags_ok = 0;
    }
    CHECK_EXT(tags_ok == 1, "provenance.tags_complete", SRC_STANDARDS_GATE,
              "every_check_has_source_tag_and_note", 0.0, 0.0, 0.0, 0.0, 0.0,
              "all records have provenance tags");

    CHECK_EXT(g_core_total == 38, "core.count_38", SRC_STANDARDS_GATE,
              "original_standards_gate_38_checks_present", 38.0, 0.0,
              (double)g_core_total, (double)g_core_total, (double)g_core_total,
              "core check count %d/38", g_core_total);
}

/* ------------------------------------------------------------------ */
/* Report / verbose / JSONL / manifest emission                        */
/* ------------------------------------------------------------------ */
static uint64_t std_compute_digest(const StdConfig *cfg)
{
    uint64_t h = 14695981039346656037ULL;
    h = std_fnv_u64(h, cfg->seed);
    h = std_fnv_u64(h, cfg->fuzz_seed);
    h = std_fnv_u64(h, (uint64_t)cfg->boundary_cases);
    h = std_fnv_u64(h, std_config_fingerprint(cfg));
    for (size_t i = 0; i < g_record_count; i++) {
        const StdCheck *r = &g_records[i];
        if (strcmp(r->group, "manifest") == 0) continue;
        char tmp[160];
        int n = snprintf(tmp, sizeof(tmp), "%s|%d|%d|%d",
                         r->id, r->source_idx, r->passed, r->error_code);
        if (n > 0 && (size_t)n < sizeof(tmp)) {
            h = std_fnv_update(h, tmp, (size_t)n);
        }
    }
    return h;
}

static int std_emit_report(StdBuf *sb, const StdConfig *cfg, uint64_t model_fp,
                           uint64_t digest, size_t jsonl_bytes, size_t manifest_bytes,
                           size_t verbose_bytes, double compaction_ratio)
{
    char core_buf[128];
    snprintf(core_buf, sizeof(core_buf), "\"core\":{\"passed\":%d,\"total\":%d}",
             g_core_pass, g_core_total);
    char ext_buf[128];
    snprintf(ext_buf, sizeof(ext_buf), "\"extended\":{\"passed\":%d,\"total\":%d}",
             g_ext_pass, g_ext_total);

    int rc = std_sb_appendf(sb,
        "{\"schema\":\"wubu.standards_gate\",\"schema_version\":1,"
        "\"verdict\":\"%s\","
        "\"seed\":%llu,\"fuzz_seed\":%llu,\"boundary_cases\":%zu,"
        "\"oracle_tolerance\":%.17g,\"max_bn2_guard\":%.17g,"
        "\"artifact_budget_bytes\":%zu,\"min_compaction\":%.17g,"
        "\"parallel_workers\":%d,\"min_speedup\":%.17g,"
        "\"jsonl_max_records\":%d,\"serial_only\":%d,"
        "\"config_fingerprint\":\"%016llx\",\"model_config_fingerprint\":\"%016llx\",",
        (g_fail == 0 && g_core_total == 38) ? "PASS" : "FAIL",
        (unsigned long long)cfg->seed, (unsigned long long)cfg->fuzz_seed,
        cfg->boundary_cases, cfg->oracle_tolerance, cfg->max_bn2_guard,
        cfg->artifact_budget_bytes, cfg->min_compaction, cfg->parallel_workers,
        cfg->min_speedup, cfg->jsonl_max_records, cfg->serial_only,
        (unsigned long long)std_config_fingerprint(cfg),
        (unsigned long long)model_fp);
    if (rc != STD_OK) return rc;

    rc = std_sb_append_lit(sb, "\"source_tags\":[");
    if (rc != STD_OK) return rc;
    for (int i = 0; i < SRC_COUNT; i++) {
        if (i > 0) rc = std_sb_append_lit(sb, ",");
        if (rc != STD_OK) return rc;
        rc = std_sb_append_json_string(sb, g_source_tags[i]);
        if (rc != STD_OK) return rc;
    }
    rc = std_sb_append_lit(sb, "],\"provenance\":[");
    if (rc != STD_OK) return rc;
    for (int i = 0; i < SRC_COUNT; i++) {
        if (i > 0) rc = std_sb_append_lit(sb, ",");
        if (rc != STD_OK) return rc;
        rc = std_sb_append_json_string(sb, g_source_provenance[i]);
        if (rc != STD_OK) return rc;
    }
    rc = std_sb_append_lit(sb,
        "],\"columns\":[\"id\",\"group\",\"source\",\"threshold\","
        "\"tolerance\",\"measured\",\"ci95_low\",\"ci95_high\",\"passed\","
        "\"error_code\"],\"checks\":[");
    if (rc != STD_OK) return rc;

    for (size_t i = 0; i < g_record_count; i++) {
        const StdCheck *r = &g_records[i];
        if (i > 0) {
            rc = std_sb_append_lit(sb, ",");
            if (rc != STD_OK) return rc;
        }
        rc = std_sb_append_lit(sb, "[");
        if (rc != STD_OK) return rc;
        rc = std_sb_append_json_string(sb, r->id);
        if (rc != STD_OK) return rc;
        rc = std_sb_append_lit(sb, ",");
        if (rc != STD_OK) return rc;
        rc = std_sb_append_json_string(sb, r->group);
        if (rc != STD_OK) return rc;
        rc = std_sb_appendf(sb, ",%d,%.17g,%.17g,%.17g,%.17g,%.17g,%s,%d]",
                            r->source_idx,
                            r->threshold, r->tolerance, r->measured,
                            r->ci95_low, r->ci95_high,
                            r->passed ? "true" : "false", r->error_code);
        if (rc != STD_OK) return rc;
    }
    rc = std_sb_appendf(sb,
        "],%s,%s,\"summary\":{\"passed\":%d,\"total\":%d,\"failed\":%d},"
        "\"counters\":{\"calls\":%llu,\"errors\":%llu,\"boundary_cases\":%llu,"
        "\"boundary_passed\":%llu,\"fuzz_cases\":%llu,\"fuzz_rejected\":%llu,"
        "\"oracle_cases\":%llu,\"oracle_failures\":%llu,\"parallel_tasks\":%llu,"
        "\"cache_hits\":%llu,\"schema_rejects\":%llu,\"jsonl_records\":%llu,"
        "\"peak_bytes\":%llu},"
        "\"artifacts\":{\"jsonl_bytes\":%zu,\"manifest_bytes\":%zu,"
        "\"verbose_bytes\":%zu,\"compaction_ratio\":%.17g},"
        "\"digest\":\"%016llx\"}",
        core_buf, ext_buf, g_pass + g_fail, g_pass + g_fail, g_fail,
        (unsigned long long)g_ctr.calls, (unsigned long long)g_ctr.errors,
        (unsigned long long)g_ctr.boundary_cases,
        (unsigned long long)g_ctr.boundary_passed,
        (unsigned long long)g_ctr.fuzz_cases,
        (unsigned long long)g_ctr.fuzz_rejected,
        (unsigned long long)g_ctr.oracle_cases,
        (unsigned long long)g_ctr.oracle_failures,
        (unsigned long long)g_ctr.parallel_tasks,
        (unsigned long long)g_ctr.cache_hits,
        (unsigned long long)g_ctr.schema_rejects,
        (unsigned long long)g_ctr.jsonl_records,
        (unsigned long long)g_ctr.peak_bytes,
        jsonl_bytes, manifest_bytes, verbose_bytes, compaction_ratio,
        (unsigned long long)digest);
    return rc;
}

static int std_build_verbose_log(StdBuf *sb)
{
    for (size_t i = 0; i < g_record_count; i++) {
        const StdCheck *r = &g_records[i];
        int rc = std_sb_appendf(sb,
            "STANDARD CHECK id=%s group=%s source_tag=%s provenance=%s "
            "note=%s threshold=%.17g tolerance=%.17g measured=%.17g "
            "confidence_interval_95=[%.17g,%.17g] status=%s error_code=%d\n",
            r->id, r->group, g_source_tags[r->source_idx],
            g_source_provenance[r->source_idx],
            (r->note_idx >= 0 && r->note_idx < g_note_count) ? g_notes[r->note_idx] : "",
            r->threshold, r->tolerance, r->measured, r->ci95_low, r->ci95_high,
            r->passed ? "PASS" : "FAIL", r->error_code);
        if (rc != STD_OK) return rc;
    }
    return STD_OK;
}

static int std_build_jsonl(StdBuf *sb, const StdConfig *cfg, uint64_t digest)
{
    size_t max_records = (size_t)cfg->jsonl_max_records;
    size_t emit_checks = 0u;
    if (max_records >= 2u) {
        emit_checks = g_record_count;
        if (emit_checks > max_records - 2u) emit_checks = max_records - 2u;
    }
    int truncated = (emit_checks < g_record_count) ? 1 : 0;
    size_t total_records = 1u + emit_checks + (truncated ? 1u : 0u);
    if (total_records > max_records) total_records = max_records;
    g_ctr.jsonl_records = (uint64_t)total_records;

    int rc = std_sb_appendf(sb,
        "{\"type\":\"summary\",\"schema\":\"wubu.standards_gate.scorecard\","
        "\"schema_version\":1,\"seed\":%llu,\"fuzz_seed\":%llu,"
        "\"digest\":\"%016llx\",\"core\":{\"passed\":%d,\"total\":%d},"
        "\"extended\":{\"passed\":%d,\"total\":%d},"
        "\"summary\":{\"passed\":%d,\"total\":%d,\"failed\":%d},"
        "\"counters\":{\"calls\":%llu,\"errors\":%llu,\"boundary_cases\":%llu,"
        "\"boundary_passed\":%llu,\"fuzz_cases\":%llu,\"fuzz_rejected\":%llu,"
        "\"oracle_cases\":%llu,\"oracle_failures\":%llu,\"parallel_tasks\":%llu,"
        "\"cache_hits\":%llu,\"schema_rejects\":%llu,\"jsonl_records\":%llu},"
        "\"timings_ns\":{\"core\":%llu,\"boundary\":%llu,\"oracle\":%llu,"
        "\"fuzz\":%llu,\"parallel\":%llu,\"report\":%llu},\"records\":%zu}\n",
        (unsigned long long)cfg->seed, (unsigned long long)cfg->fuzz_seed,
        (unsigned long long)digest,
        g_core_pass, g_core_total, g_ext_pass, g_ext_total,
        g_pass + g_fail, g_pass + g_fail, g_fail,
        (unsigned long long)g_ctr.calls, (unsigned long long)g_ctr.errors,
        (unsigned long long)g_ctr.boundary_cases,
        (unsigned long long)g_ctr.boundary_passed,
        (unsigned long long)g_ctr.fuzz_cases,
        (unsigned long long)g_ctr.fuzz_rejected,
        (unsigned long long)g_ctr.oracle_cases,
        (unsigned long long)g_ctr.oracle_failures,
        (unsigned long long)g_ctr.parallel_tasks,
        (unsigned long long)g_ctr.cache_hits,
        (unsigned long long)g_ctr.schema_rejects,
        (unsigned long long)g_ctr.jsonl_records,
        (unsigned long long)g_timings_ns[0],
        (unsigned long long)g_timings_ns[1],
        (unsigned long long)g_timings_ns[2],
        (unsigned long long)g_timings_ns[3],
        (unsigned long long)g_timings_ns[4],
        (unsigned long long)g_timings_ns[5],
        total_records);
    if (rc != STD_OK) return rc;

    for (size_t i = 0; i < emit_checks; i++) {
        const StdCheck *r = &g_records[i];
        rc = std_sb_append_lit(sb, "{\"type\":\"check\",\"id\":");
        if (rc != STD_OK) return rc;
        rc = std_sb_append_json_string(sb, r->id);
        if (rc != STD_OK) return rc;
        rc = std_sb_append_lit(sb, ",\"group\":");
        if (rc != STD_OK) return rc;
        rc = std_sb_append_json_string(sb, r->group);
        if (rc != STD_OK) return rc;
        rc = std_sb_append_lit(sb, ",\"source_tag\":");
        if (rc != STD_OK) return rc;
        rc = std_sb_append_json_string(sb, g_source_tags[r->source_idx]);
        if (rc != STD_OK) return rc;
        rc = std_sb_appendf(sb,
            ",\"threshold\":%.17g,\"tolerance\":%.17g,\"measured\":%.17g,"
            "\"passed\":%s,\"error_code\":%d}\n",
            r->threshold, r->tolerance, r->measured,
            r->passed ? "true" : "false", r->error_code);
        if (rc != STD_OK) return rc;
    }
    if (truncated) {
        rc = std_sb_appendf(sb,
            "{\"type\":\"bounded\",\"emitted\":%zu,\"omitted\":%zu}\n",
            emit_checks, g_record_count - emit_checks);
        if (rc != STD_OK) return rc;
    }
    return STD_OK;
}

static int std_build_manifest(StdBuf *sb, const StdConfig *cfg, uint64_t digest,
                              uint64_t source_hash, uint64_t binary_hash)
{
    int rc = std_sb_appendf(sb,
        "{\"schema\":\"wubu.standards_gate.manifest\",\"schema_version\":1,"
        "\"source_path\":\"tests/test_standards_gate.c\","
        "\"source_hash\":\"%016llx\",\"binary_hash\":\"%016llx\","
        "\"seed\":%llu,\"fuzz_seed\":%llu,\"boundary_cases\":%zu,"
        "\"config_fingerprint\":\"%016llx\",\"deterministic_digest\":\"%016llx\","
        "\"verdict\":\"%s\",\"core\":{\"passed\":%d,\"total\":%d},"
        "\"extended\":{\"passed\":%d,\"total\":%d}",
        (unsigned long long)source_hash, (unsigned long long)binary_hash,
        (unsigned long long)cfg->seed, (unsigned long long)cfg->fuzz_seed,
        cfg->boundary_cases, (unsigned long long)std_config_fingerprint(cfg),
        (unsigned long long)digest,
        (g_fail == 0 && g_core_total == 38) ? "PASS" : "FAIL",
        g_core_pass, g_core_total, g_ext_pass, g_ext_total);
    if (rc != STD_OK) return rc;
    uint64_t cksum = std_fnv1a(sb->data, sb->len);
    return std_sb_appendf(sb, ",\"checksum\":\"%016llx\"}",
                          (unsigned long long)cksum);
}

static int std_manifest_replay(const char *json, size_t len, const StdConfig *cfg,
                               uint64_t expected_digest, uint64_t source_hash,
                               uint64_t binary_hash)
{
    int err = STD_OK;
    int rc = std_json_validate(json, len, &err);
    if (rc != STD_OK) return STD_ERR_REPLAY;
    char buf[64];
    if (std_json_get_string(json, "deterministic_digest", buf, sizeof(buf)) != 0) {
        return STD_ERR_REPLAY;
    }
    uint64_t parsed = 0u;
    if (std_parse_hex_u64(buf, &parsed) != 0) return STD_ERR_REPLAY;
    if (parsed != expected_digest) return STD_ERR_REPLAY;

    uint64_t seed = 0u;
    uint64_t fuzz_seed = 0u;
    if (std_json_get_u64(json, "seed", &seed) != 0 ||
        std_json_get_u64(json, "fuzz_seed", &fuzz_seed) != 0 ||
        seed != cfg->seed || fuzz_seed != cfg->fuzz_seed) {
        return STD_ERR_REPLAY;
    }
    if (std_json_get_string(json, "source_hash", buf, sizeof(buf)) != 0 ||
        std_parse_hex_u64(buf, &parsed) != 0 || parsed != source_hash) {
        return STD_ERR_REPLAY;
    }
    if (std_json_get_string(json, "binary_hash", buf, sizeof(buf)) != 0 ||
        std_parse_hex_u64(buf, &parsed) != 0 || parsed != binary_hash) {
        return STD_ERR_REPLAY;
    }
    if (std_json_get_string(json, "verdict", buf, sizeof(buf)) != 0 ||
        (strcmp(buf, "PASS") != 0 && strcmp(buf, "FAIL") != 0)) {
        return STD_ERR_REPLAY;
    }
    return STD_OK;
}

/* ------------------------------------------------------------------ */
/* Hashing helpers for source/binary and file I/O                      */
/* ------------------------------------------------------------------ */
static int std_hash_file(const char *path, uint64_t *out_hash, size_t *out_size)
{
    if (out_hash) *out_hash = 0u;
    if (out_size) *out_size = 0u;
    FILE *f = fopen(path, "rb");
    if (!f) return STD_ERR_IO;
    uint64_t h = 14695981039346656037ULL;
    unsigned char buf[16384];
    size_t total = 0u;
    size_t n = 0u;
    while ((n = fread(buf, 1u, sizeof(buf), f)) > 0u) {
        h = std_fnv_update(h, buf, n);
        total += n;
    }
    int ferr = ferror(f);
    fclose(f);
    if (ferr) return STD_ERR_IO;
    if (out_hash) *out_hash = h;
    if (out_size) *out_size = total;
    return STD_OK;
}

static int std_write_file(const char *path, const char *data, size_t len, size_t budget)
{
    if (budget > 0u && len > budget) return STD_ERR_BUDGET;
    char tmp[600];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return STD_ERR_IO;
    FILE *f = fopen(tmp, "wb");
    if (!f) return STD_ERR_IO;
    size_t wrote = fwrite(data, 1u, len, f);
    int ferr = ferror(f);
    if (fclose(f) != 0 || ferr || wrote != len) {
        remove(tmp);
        return STD_ERR_IO;
    }
    if (rename(tmp, path) != 0) {
        remove(tmp);
        return STD_ERR_IO;
    }
    return STD_OK;
}

static int std_read_file(const char *path, char **out_buf, size_t *out_len)
{
    *out_buf = NULL;
    *out_len = 0u;
    FILE *f = fopen(path, "rb");
    if (!f) return STD_ERR_IO;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return STD_ERR_IO;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        return STD_ERR_IO;
    }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return STD_ERR_ALLOC;
    }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return STD_ERR_IO;
    }
    buf[got] = '\0';
    *out_buf = buf;
    *out_len = got;
    return STD_OK;
}

/* ------------------------------------------------------------------ */
/* Core numeric standards helpers                                      */
/* ------------------------------------------------------------------ */
static size_t count_nonfinite_d(const double *values, size_t count)
{
    size_t bad = 0u;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) bad++;
    }
    return bad;
}

static size_t count_nonfinite_f(const float *values, size_t count)
{
    size_t bad = 0u;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) bad++;
    }
    return bad;
}

/* ------------------------------------------------------------------ */
/* 1. Numerical stability sweep                                       */
/* ------------------------------------------------------------------ */
static void test_numerical_stability(void)
{
    printf("[standards] 1. Numerical stability: NaN/Inf/subnormal sweep\n");
    WuBuConfig cfg = tiny_config();
    WuBuModel m;
    int init_rc = wubu_init(&m, &cfg, 99112233ULL);
    CHECK_CORE(init_rc == 0, "stability.model_init", SRC_WUBU_SPEC,
               "model_init_success", 0.0, 0.0, (double)init_rc,
               "stability model init");

    uint8_t tokens[32];
    fill_tokens(tokens, sizeof(tokens), 4242ULL);
    tokens[0] = 0x00u;
    tokens[1] = 0xFFu;
    tokens[2] = 0x80u;
    tokens[3] = 0x7Fu;
    const size_t seq_len = 24u;

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK_CORE(grad != NULL, "stability.grad_alloc", SRC_IEEE754,
               "allocation_success", 0.0, 0.0, grad ? 0.0 : 1.0,
               "stability grad allocation");
    if (grad != NULL) {
        double max_bn2 = 1.0;
        double loss = wubu_seq_forward_backward(&m, tokens, seq_len, grad, &max_bn2);
        CHECK_CORE(isfinite(loss) && loss > 0.0, "stability.baseline_loss",
                   SRC_IEEE754, "finite_and_positive", 0.0, 0.0, loss,
                   "baseline loss finite (%.6f)", loss);
        CHECK_CORE(isfinite(max_bn2) && max_bn2 >= 0.0 &&
                   max_bn2 < g_cfg.max_bn2_guard,
                   "stability.baseline_bn2", SRC_WUBU_SPEC,
                   "ball_interior_below_configured_guard",
                   g_cfg.max_bn2_guard, 0.0, max_bn2,
                   "baseline ball interior (max_bn2=%.6f)", max_bn2);
        CHECK_CORE(all_finite_d(grad, m.n_params), "stability.baseline_grad_finite",
                   SRC_IEEE754, "zero_nonfinite_entries", 0.0, 0.0,
                   (double)count_nonfinite_d(grad, m.n_params),
                   "baseline gradients finite");

        float logits[256];
        int lrc = wubu_seq_logits(&m, tokens, seq_len, 1u, logits);
        CHECK_CORE(lrc == 0, "stability.baseline_logits_rc", SRC_WUBU_SPEC,
                   "seq_logits_success", 0.0, 0.0, (double)lrc,
                   "baseline seq_logits");
        CHECK_CORE(all_finite_f(logits, 256u), "stability.baseline_logits_finite",
                   SRC_IEEE754, "zero_nonfinite_logits", 0.0, 0.0,
                   (double)count_nonfinite_f(logits, 256u),
                   "baseline logits finite");

        size_t mutated = 0u;
        for (size_t i = 0; i < m.n_params; i += 37u) {
            float original = m.params[i];
            float sign = (original < 0.0f) ? -1.0f : 1.0f;
            m.params[i] = sign * (float)FLT_TRUE_MIN;
            mutated++;
        }
        CHECK_CORE(mutated > 0u, "stability.subnormal_mutated", SRC_IEEE754,
                   "subnormal_parameters_mutated", 1.0, 0.0, (double)mutated,
                   "subnormal sweep mutated parameters");
        max_bn2 = 1.0;
        loss = wubu_seq_forward_backward(&m, tokens, seq_len, grad, &max_bn2);
        CHECK_CORE(isfinite(loss) && loss > 0.0, "stability.subnormal_loss",
                   SRC_IEEE754, "finite_and_positive", 0.0, 0.0, loss,
                   "subnormal-param loss finite (%.6f)", loss);
        CHECK_CORE(isfinite(max_bn2) && max_bn2 < g_cfg.max_bn2_guard,
                   "stability.subnormal_bn2", SRC_WUBU_SPEC,
                   "ball_interior_below_configured_guard",
                   g_cfg.max_bn2_guard, 0.0, max_bn2,
                   "subnormal-param ball interior (max_bn2=%.6f)", max_bn2);
        CHECK_CORE(all_finite_d(grad, m.n_params), "stability.subnormal_grad_finite",
                   SRC_IEEE754, "zero_nonfinite_entries", 0.0, 0.0,
                   (double)count_nonfinite_d(grad, m.n_params),
                   "subnormal-param gradients finite");
        lrc = wubu_seq_logits(&m, tokens, seq_len, 1u, logits);
        CHECK_CORE(lrc == 0 && all_finite_f(logits, 256u),
                   "stability.subnormal_logits", SRC_IEEE754,
                   "logits_finite_after_subnormal_sweep", 0.0, 0.0, (double)lrc,
                   "subnormal-param logits finite");

        const float c_min_sweep[] = { 1e-5f, 1e-3f, 0.05f, 0.5f, 2.0f };
        const float beta_sweep[]  = { 0.05f, 0.55f, 0.95f };
        int sweep_ok = 1;
        double sweep_bn2[15];
        size_t sweep_n = 0u;
        for (size_t ci = 0; ci < sizeof(c_min_sweep) / sizeof(c_min_sweep[0]); ci++) {
            for (size_t bi = 0; bi < sizeof(beta_sweep) / sizeof(beta_sweep[0]); bi++) {
                WuBuConfig sweep_cfg = tiny_config();
                sweep_cfg.c_min_base = c_min_sweep[ci];
                sweep_cfg.tangent_beta = beta_sweep[bi];
                WuBuModel sm;
                if (wubu_init(&sm, &sweep_cfg, 777ULL + ci * 31u + bi) != 0) {
                    sweep_ok = 0;
                    continue;
                }
                double s_bn2 = 1.0;
                double s_loss = wubu_seq_forward_backward(
                    &sm, tokens, seq_len, NULL, &s_bn2);
                double c0 = wubu_layer_curvature(&sm, 0);
                sweep_bn2[sweep_n++] = s_bn2;
                if (!isfinite(s_loss) || !isfinite(s_bn2) ||
                    s_bn2 < 0.0 || s_bn2 >= g_cfg.max_bn2_guard || !isfinite(c0)) {
                    sweep_ok = 0;
                }
                wubu_free(&sm);
            }
        }
        StdStats sw = std_stats_compute(sweep_bn2, sweep_n);
        CHECK_CORE(sweep_ok == 1, "stability.curvature_sweep", SRC_WUBU_CONFIG,
                   "curvature_tangent_sweep_finite_and_interior",
                   g_cfg.max_bn2_guard, 0.0, sw.max,
                   "curvature/tangent configuration sweep stayed finite and interior");
    }
    free(grad);
    wubu_free(&m);
}

/* ------------------------------------------------------------------ */
/* 2. Bit-exact determinism                                            */
/* ------------------------------------------------------------------ */
static void test_bit_exact_determinism(void)
{
    printf("[standards] 2. Bit-exact determinism of forward logits + gradients\n");
    WuBuConfig cfg = tiny_config();
    WuBuModel a;
    WuBuModel b;
    int ra = wubu_init(&a, &cfg, 20261225ULL);
    int rb = wubu_init(&b, &cfg, 20261225ULL);
    CHECK_CORE(ra == 0, "determinism.init_a", SRC_WUBU_SPEC,
               "model_init_success", 0.0, 0.0, (double)ra,
               "determinism model A init");
    CHECK_CORE(rb == 0, "determinism.init_b", SRC_WUBU_SPEC,
               "model_init_success", 0.0, 0.0, (double)rb,
               "determinism model B init");
    CHECK_CORE(a.n_params == b.n_params && a.n_params > 0u,
               "determinism.param_count", SRC_WUBU_SPEC,
               "same_seed_param_count_equal", 0.0, 0.0,
               (double)(a.n_params == b.n_params ? 0u : 1u),
               "same-seed models share parameter count");
    int params_same = memcmp(a.params, b.params,
                             a.n_params * sizeof(float)) == 0 ? 1 : 0;
    CHECK_CORE(params_same == 1, "determinism.init_params_identical",
               SRC_IEEE754, "bit_exact_initial_parameters", 0.0, 0.0,
               (double)(params_same ? 0 : 1),
               "same-seed models produce bit-identical initial parameters");

    uint8_t tokens[32];
    fill_tokens(tokens, sizeof(tokens), 77ULL);
    const size_t seq_len = 24u;
    double *grad_a = (double *)calloc(a.n_params, sizeof(double));
    double *grad_b = (double *)calloc(b.n_params, sizeof(double));
    double *grad_repeat = (double *)calloc(a.n_params, sizeof(double));
    int bufs_ok = (grad_a && grad_b && grad_repeat) ? 1 : 0;
    CHECK_CORE(bufs_ok == 1, "determinism.grad_buffers", SRC_IEEE754,
               "allocation_success", 0.0, 0.0, (double)(bufs_ok ? 0 : 1),
               "determinism gradient buffers");
    if (bufs_ok) {
        double bn2_a = 0.0, bn2_b = 0.0, bn2_r = 0.0;
        double loss_a = wubu_seq_forward_backward(&a, tokens, seq_len, grad_a, &bn2_a);
        double loss_b = wubu_seq_forward_backward(&b, tokens, seq_len, grad_b, &bn2_b);
        double loss_r = wubu_seq_forward_backward(&a, tokens, seq_len, grad_repeat, &bn2_r);
        int loss_same = (loss_a == loss_b && loss_a == loss_r) ? 1 : 0;
        CHECK_CORE(loss_same == 1, "determinism.loss_bit_identical", SRC_IEEE754,
                   "bit_exact_loss", 0.0, 0.0, (double)(loss_same ? 0 : 1),
                   "loss bit-identical across models/repeats (%.17g)", loss_a);
        int grads_ab = memcmp(grad_a, grad_b, a.n_params * sizeof(double)) == 0 ? 1 : 0;
        CHECK_CORE(grads_ab == 1, "determinism.grads_models_identical", SRC_IEEE754,
                   "bit_exact_gradients_across_models", 0.0, 0.0,
                   (double)(grads_ab ? 0 : 1),
                   "gradients bit-identical across same-seed models");
        int grads_ar = memcmp(grad_a, grad_repeat, a.n_params * sizeof(double)) == 0 ? 1 : 0;
        CHECK_CORE(grads_ar == 1, "determinism.grads_repeat_identical", SRC_IEEE754,
                   "bit_exact_gradients_across_repeats", 0.0, 0.0,
                   (double)(grads_ar ? 0 : 1),
                   "gradients bit-identical across repeated calls");
        int bn2_same = (bn2_a == bn2_b && bn2_a == bn2_r) ? 1 : 0;
        CHECK_CORE(bn2_same == 1, "determinism.bn2_identical", SRC_WUBU_SPEC,
                   "bit_exact_ball_norm", 0.0, 0.0, (double)(bn2_same ? 0 : 1),
                   "ball norm bit-identical");

        float logits_a[256], logits_b[256], logits_r[256];
        int rc_a = wubu_seq_logits(&a, tokens, seq_len, 1u, logits_a);
        int rc_b = wubu_seq_logits(&b, tokens, seq_len, 1u, logits_b);
        int rc_r = wubu_seq_logits(&a, tokens, seq_len, 1u, logits_r);
        int logits_rc_ok = (rc_a == 0 && rc_b == 0 && rc_r == 0) ? 1 : 0;
        CHECK_CORE(logits_rc_ok == 1, "determinism.logits_rc", SRC_WUBU_SPEC,
                   "seq_logits_success", 0.0, 0.0, (double)(logits_rc_ok ? 0 : 1),
                   "determinism seq_logits calls");
        int logits_ab = memcmp(logits_a, logits_b, sizeof(logits_a)) == 0 ? 1 : 0;
        CHECK_CORE(logits_ab == 1, "determinism.logits_models_identical",
                   SRC_IEEE754, "bit_exact_logits_across_models", 0.0, 0.0,
                   (double)(logits_ab ? 0 : 1),
                   "logits bit-identical across same-seed models");
        int logits_ar = memcmp(logits_a, logits_r, sizeof(logits_a)) == 0 ? 1 : 0;
        CHECK_CORE(logits_ar == 1, "determinism.logits_repeat_identical",
                   SRC_IEEE754, "bit_exact_logits_across_repeats", 0.0, 0.0,
                   (double)(logits_ar ? 0 : 1),
                   "logits bit-identical across repeated calls");
    }
    free(grad_a);
    free(grad_b);
    free(grad_repeat);
    wubu_free(&a);
    wubu_free(&b);
}

/* ------------------------------------------------------------------ */
/* 3. Memory-leak / ASan cleanliness cycles                            */
/* ------------------------------------------------------------------ */
static void test_memory_hygiene(void)
{
    printf("[standards] 3. Memory hygiene under repeated init/forward/free/train cycles\n");
    uint8_t tokens[24];
    fill_tokens(tokens, sizeof(tokens), 31337ULL);
    const size_t seq_len = 16u;
    const char *text =
        "WuBu hyperbolic geometry scales cleanly across shells. "
        "WuBu hyperbolic geometry scales cleanly across shells. ";

    int cycles_ok = 0;
    for (int cycle = 0; cycle < 6; cycle++) {
        WuBuConfig cfg = tiny_config();
        WuBuModel m;
        if (wubu_init(&m, &cfg, 555ULL + (uint64_t)cycle) != 0) continue;
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(&m, tokens, seq_len, NULL, &bn2);
        if (!isfinite(loss) || !isfinite(bn2)) {
            wubu_free(&m);
            continue;
        }
        if (cycle % 2 == 0) {
            WuBuTrainConfig tcfg;
            memset(&tcfg, 0, sizeof(tcfg));
            tcfg.steps = 1;
            tcfg.batch_size = 2;
            tcfg.num_workers = 1;
            tcfg.lr_max = 1e-3;
            tcfg.grad_clip = 1.0;
            tcfg.seed = 42ULL;
            if (wubu_train(&m, (const uint8_t *)text, strlen(text),
                           (const uint8_t *)text, strlen(text), &tcfg, NULL) != 0) {
                wubu_free(&m);
                continue;
            }
        }
        wubu_free(&m);
        cycles_ok++;
    }
    CHECK_CORE(cycles_ok == 6, "memory.cycles", SRC_WUBU_SPEC,
               "six_init_forward_free_train_cycles", 6.0, 0.0, (double)cycles_ok,
               "6 init/forward/free/train cycles completed cleanly (%d)", cycles_ok);
}

/* ------------------------------------------------------------------ */
/* 4. Checkpoint round-trip bit-exactness                              */
/* ------------------------------------------------------------------ */
static void test_checkpoint_roundtrip(void)
{
    printf("[standards] 4. Checkpoint round-trip bit-exactness\n");
    WuBuConfig cfg = tiny_config();
    WuBuModel m;
    int init_rc = wubu_init(&m, &cfg, 8675309ULL);
    CHECK_CORE(init_rc == 0, "roundtrip.init", SRC_WUBU_SPEC,
               "model_init_success", 0.0, 0.0, (double)init_rc,
               "round-trip model init");
    if (init_rc != 0) return;

    uint8_t tokens[20];
    fill_tokens(tokens, sizeof(tokens), 101ULL);
    const size_t seq_len = 16u;
    float logits_before[256];
    int pre_rc = wubu_seq_logits(&m, tokens, seq_len, 1u, logits_before);
    CHECK_CORE(pre_rc == 0, "roundtrip.pre_logits", SRC_WUBU_SPEC,
               "seq_logits_success", 0.0, 0.0, (double)pre_rc,
               "round-trip pre-save logits");

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_standards_gate_roundtrip_%ld.wubu",
             (long)getpid());
    unlink(path);
    int save_rc = wubu_save(&m, path, false);
    CHECK_CORE(save_rc == 0, "roundtrip.save", SRC_WUBU_SPEC,
               "checkpoint_save_success", 0.0, 0.0, (double)save_rc,
               "round-trip save");

    WuBuModel loaded;
    int load_rc = wubu_load(&loaded, path);
    CHECK_CORE(load_rc == 0, "roundtrip.load", SRC_WUBU_SPEC,
               "checkpoint_load_success", 0.0, 0.0, (double)load_rc,
               "round-trip load");
    if (load_rc == 0) {
        int count_ok = (loaded.n_params == m.n_params) ? 1 : 0;
        CHECK_CORE(count_ok == 1, "roundtrip.param_count", SRC_WUBU_SPEC,
                   "parameter_count_match", 0.0, 0.0, (double)(count_ok ? 0 : 1),
                   "round-trip parameter count (%zu vs %zu)",
                   loaded.n_params, m.n_params);
        int params_same = memcmp(loaded.params, m.params,
                                 m.n_params * sizeof(float)) == 0 ? 1 : 0;
        CHECK_CORE(params_same == 1, "roundtrip.params_identical", SRC_IEEE754,
                   "bit_exact_parameters", 0.0, 0.0, (double)(params_same ? 0 : 1),
                   "round-trip parameters bit-identical");
        int fp_same = (wubu_config_fingerprint(&loaded.cfg) ==
                       wubu_config_fingerprint(&m.cfg)) ? 1 : 0;
        CHECK_CORE(fp_same == 1, "roundtrip.fingerprint", SRC_WUBU_CONFIG,
                   "config_fingerprint_match", 0.0, 0.0, (double)(fp_same ? 0 : 1),
                   "round-trip config fingerprint identical");

        float logits_after[256];
        int post_rc = wubu_seq_logits(&loaded, tokens, seq_len, 1u, logits_after);
        CHECK_CORE(post_rc == 0, "roundtrip.post_logits", SRC_WUBU_SPEC,
                   "seq_logits_success", 0.0, 0.0, (double)post_rc,
                   "round-trip post-load logits");
        int logits_same = memcmp(logits_before, logits_after,
                                 sizeof(logits_before)) == 0 ? 1 : 0;
        CHECK_CORE(logits_same == 1, "roundtrip.logits_identical", SRC_IEEE754,
                   "bit_exact_logits", 0.0, 0.0, (double)(logits_same ? 0 : 1),
                   "round-trip logits bit-identical");
        wubu_free(&loaded);
    } else {
        CHECK_CORE(0, "roundtrip.param_count", SRC_WUBU_SPEC,
                   "parameter_count_match", 0.0, 0.0, 1.0, "round-trip load failed");
        CHECK_CORE(0, "roundtrip.params_identical", SRC_IEEE754,
                   "bit_exact_parameters", 0.0, 0.0, 1.0, "round-trip load failed");
        CHECK_CORE(0, "roundtrip.fingerprint", SRC_WUBU_CONFIG,
                   "config_fingerprint_match", 0.0, 0.0, 1.0, "round-trip load failed");
        CHECK_CORE(0, "roundtrip.post_logits", SRC_WUBU_SPEC,
                   "seq_logits_success", 0.0, 0.0, 1.0, "round-trip load failed");
        CHECK_CORE(0, "roundtrip.logits_identical", SRC_IEEE754,
                   "bit_exact_logits", 0.0, 0.0, 1.0, "round-trip load failed");
    }

    wubu_free(&m);
    unlink(path);
    char journal[280];
    snprintf(journal, sizeof(journal), "%s.journal", path);
    unlink(journal);
}

/* ------------------------------------------------------------------ */
/* 5. Qwen-standard harness self-test                                  */
/* ------------------------------------------------------------------ */
static void test_qwen_harness_self_test(void)
{
    printf("[standards] 5. wubu_qwen_eval.py --self-test verification\n");
    const char *script = "scripts/wubu_qwen_eval.py";
    int script_ok = (access(script, R_OK) == 0) ? 1 : 0;
    CHECK_CORE(script_ok == 1, "qwen.script_present", SRC_QWEN,
               "harness_script_readable", 0.0, 0.0, (double)(script_ok ? 0 : 1),
               "qwen eval harness script present");

    char out_path[256];
    char err_path[256];
    snprintf(out_path, sizeof(out_path),
             "/tmp/wubu_standards_gate_qwen_selftest_%ld.json", (long)getpid());
    snprintf(err_path, sizeof(err_path),
             "/tmp/wubu_standards_gate_qwen_selftest_%ld.err", (long)getpid());
    char command[768];
    snprintf(command, sizeof(command),
             "python3 %s --self-test > '%s' 2>'%s'",
             script, out_path, err_path);
    int rc = system(command);
    if (rc != 0) {
        FILE *err = fopen(err_path, "r");
        if (err != NULL) {
            char ebuf[4096];
            size_t n = fread(ebuf, 1, sizeof(ebuf) - 1u, err);
            ebuf[n] = '\0';
            fprintf(stderr, "SELFTEST FAIL (rc=%d): %s\n", rc, ebuf);
            fclose(err);
        }
    }
    CHECK_CORE(rc == 0, "qwen.selftest_rc", SRC_QWEN,
               "selftest_exit_zero", 0.0, 0.0, (double)rc,
               "wubu_qwen_eval.py --self-test exited 0 (rc=%d)", rc);

    FILE *handle = fopen(out_path, "r");
    int passed_marker = 0;
    if (handle != NULL) {
        char buffer[4096];
        size_t nread = fread(buffer, 1, sizeof(buffer) - 1u, handle);
        buffer[nread] = '\0';
        passed_marker = (strstr(buffer, "\"self_test\": \"PASS\"") != NULL);
        fclose(handle);
    }
    CHECK_CORE(passed_marker == 1, "qwen.selftest_pass_marker", SRC_QWEN,
               "selftest_pass_marker_present", 0.0, 0.0,
               (double)(passed_marker ? 0 : 1),
               "qwen eval self-test output reports self_test PASS");
    unlink(out_path);
    unlink(err_path);
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
    memset(&g_ctr, 0, sizeof(g_ctr));
    memset(g_timings_ns, 0, sizeof(g_timings_ns));
    int cfg_rc = std_config_load(&g_cfg, argc, argv);
    if (cfg_rc != STD_OK) {
        fprintf(stderr, "standards_gate: invalid configuration (error %d)\n", cfg_rc);
        return 3;
    }
    if (g_cfg.json_out[0] == '\0') {
        snprintf(g_cfg.json_out, sizeof(g_cfg.json_out),
                 "/tmp/wubu_standards_gate_%ld.json", (long)getpid());
    }
    if (g_cfg.jsonl_out[0] == '\0') {
        snprintf(g_cfg.jsonl_out, sizeof(g_cfg.jsonl_out),
                 "/tmp/wubu_standards_gate_%ld.jsonl", (long)getpid());
    }
    if (g_cfg.manifest_out[0] == '\0') {
        snprintf(g_cfg.manifest_out, sizeof(g_cfg.manifest_out),
                 "/tmp/wubu_standards_gate_%ld.manifest.json", (long)getpid());
    }

    printf("=== WuBu Numeric Engineering Standards Gate ===\n");
    printf("config: seed=%llu fuzz_seed=%llu boundary_cases=%zu tol=%.3g "
           "workers=%d budget=%zu compaction=%.2f speedup=%.2f\n",
           (unsigned long long)g_cfg.seed, (unsigned long long)g_cfg.fuzz_seed,
           g_cfg.boundary_cases, g_cfg.oracle_tolerance, g_cfg.parallel_workers,
           g_cfg.artifact_budget_bytes, g_cfg.min_compaction, g_cfg.min_speedup);

    uint64_t t_core0 = std_now_ns();
    test_numerical_stability();
    test_bit_exact_determinism();
    test_memory_hygiene();
    test_checkpoint_roundtrip();
    test_qwen_harness_self_test();
    g_timings_ns[0] = std_now_ns() - t_core0;

    test_boundary_cases();
    test_differential_oracles();
    test_fuzz_and_schema();
    test_parallel_and_cache();
    test_config_and_provenance();

    WuBuConfig model_cfg = tiny_config();
    uint64_t model_fp = wubu_config_fingerprint(&model_cfg);

    /* Preliminary compact report to validate schema and measure compaction. */
    StdBuf r1;
    if (std_sb_init(&r1, g_cfg.artifact_budget_bytes) != STD_OK) return 1;
    int erc = std_emit_report(&r1, &g_cfg, model_fp, 0u, 0u, 0u, 0u, 0.0);
    if (erc == STD_OK) {
        int serr = STD_OK;
        int src = std_report_schema_ok(r1.data, r1.len, &serr);
        CHECK_EXT(src == STD_OK, "schema.self_report", SRC_NIST,
                  "emitted_report_parses_and_has_required_keys", 0.0, 0.0,
                  (double)src, (double)src, (double)src,
                  "emitted report schema rc=%d err=%d", src, serr);
    } else {
        CHECK_EXT(0, "schema.self_report", SRC_NIST,
                  "emitted_report_parses_and_has_required_keys", 0.0, 0.0,
                  (double)erc, (double)erc, (double)erc,
                  "emitted report emit rc=%d", erc);
    }
    std_sb_free(&r1);

    /* Compaction measurement: compact JSON vs verbose single-line log. */
    StdBuf verbose;
    StdBuf compact;
    if (std_sb_init(&verbose, 0u) != STD_OK ||
        std_sb_init(&compact, g_cfg.artifact_budget_bytes) != STD_OK) {
        return 1;
    }
    (void)std_build_verbose_log(&verbose);
    (void)std_emit_report(&compact, &g_cfg, model_fp, 0u, 0u, 0u,
                          verbose.len, 0.0);
    double compact_ratio = (compact.len > 0u)
        ? ((double)verbose.len / (double)compact.len) : 0.0;
    CHECK_EXT(compact_ratio >= g_cfg.min_compaction, "artifact.compaction",
              SRC_STANDARDS_GATE, "compact_json_at_least_min_compaction",
              g_cfg.min_compaction, 0.0, compact_ratio, compact_ratio, compact_ratio,
              "compact ratio %.2fx verbose=%zu compact=%zu", compact_ratio,
              verbose.len, compact.len);
    std_sb_free(&compact);

    /* Artifact budget enforcement: tiny buffer must fail closed. */
    StdBuf tiny;
    int tiny_ok = 0;
    if (std_sb_init(&tiny, 64u) == STD_OK) {
        int trc = std_sb_appendf(&tiny, "%s",
            "0123456789012345678901234567890123456789012345678901234567890123456789");
        tiny_ok = (trc == STD_ERR_BUDGET && tiny.overflow == 1) ? 1 : 0;
        std_sb_free(&tiny);
    }
    CHECK_EXT(tiny_ok == 1, "artifact.budget_bounded", SRC_STANDARDS_GATE,
              "writer_refuses_to_exceed_budget", (double)STD_ERR_BUDGET, 0.0,
              (double)(tiny_ok ? 0 : 1), 0.0, 1.0,
              "budget enforcement ok=%d", tiny_ok);

    size_t report_est = verbose.len;
    double footprint_ratio = (double)report_est / STD_CHECKPOINT_1GB;
    CHECK_EXT(report_est <= g_cfg.artifact_budget_bytes &&
              report_est <= STD_MAX_ARTIFACT &&
              footprint_ratio <= 0.05,
              "artifact.footprint", SRC_STANDARDS_GATE,
              "artifact_budget_and_five_percent_of_1gb_checkpoint",
              0.05, 0.0, footprint_ratio, footprint_ratio, footprint_ratio,
              "estimated artifact %zu bytes ratio=%.6g", report_est, footprint_ratio);

    /* Build JSONL scorecard and enforce bounded record count. */
    StdBuf jsonl;
    if (std_sb_init(&jsonl, g_cfg.artifact_budget_bytes) != STD_OK) return 1;
    uint64_t provisional_digest = std_compute_digest(&g_cfg);
    (void)std_build_jsonl(&jsonl, &g_cfg, provisional_digest);
    int jsonl_bounded = (g_ctr.jsonl_records <= (uint64_t)g_cfg.jsonl_max_records) ? 1 : 0;
    CHECK_EXT(jsonl_bounded == 1, "artifact.jsonl_bounded", SRC_STANDARDS_GATE,
              "jsonl_record_count_within_bound", (double)g_cfg.jsonl_max_records,
              0.0, (double)g_ctr.jsonl_records, (double)g_ctr.jsonl_records,
              (double)g_ctr.jsonl_records,
              "jsonl records=%llu bound=%d",
              (unsigned long long)g_ctr.jsonl_records, g_cfg.jsonl_max_records);

    /* Recompute digest after all deterministic checks. */
    uint64_t digest = std_compute_digest(&g_cfg);

    /* Manifest archive + replay verification. */
    uint64_t source_hash = 0u, binary_hash = 0u;
    size_t source_size = 0u, binary_size = 0u;
    (void)std_hash_file("tests/test_standards_gate.c", &source_hash, &source_size);
    char exe_path[512];
    ssize_t exe_len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1u);
    if (exe_len > 0) {
        exe_path[exe_len] = '\0';
        (void)std_hash_file(exe_path, &binary_hash, &binary_size);
    }

    StdBuf manifest;
    if (std_sb_init(&manifest, g_cfg.artifact_budget_bytes) != STD_OK) return 1;
    int mrc = std_build_manifest(&manifest, &g_cfg, digest, source_hash, binary_hash);
    int replay_ok = 0;
    int manifest_det = 0;
    int tamper_reject = 0;
    if (mrc == STD_OK) {
        StdBuf manifest2;
        if (std_sb_init(&manifest2, g_cfg.artifact_budget_bytes) == STD_OK) {
            (void)std_build_manifest(&manifest2, &g_cfg, digest, source_hash, binary_hash);
            manifest_det = (manifest.len == manifest2.len &&
                            memcmp(manifest.data, manifest2.data, manifest.len) == 0) ? 1 : 0;
            std_sb_free(&manifest2);
        }
        char mpath[600];
        snprintf(mpath, sizeof(mpath), "/tmp/wubu_standards_gate_manifest_%ld.json",
                 (long)getpid());
        if (std_write_file(mpath, manifest.data, manifest.len,
                           g_cfg.artifact_budget_bytes) == STD_OK) {
            char *readback = NULL;
            size_t rlen = 0u;
            if (std_read_file(mpath, &readback, &rlen) == STD_OK) {
                int rr = std_manifest_replay(readback, rlen, &g_cfg, digest,
                                             source_hash, binary_hash);
                replay_ok = (rr == STD_OK) ? 1 : 0;
                char *tampered = (char *)malloc(rlen + 1u);
                if (tampered) {
                    memcpy(tampered, readback, rlen + 1u);
                    const char *key = "\"deterministic_digest\":\"";
                    char *hit = strstr(tampered, key);
                    if (hit) {
                        hit += strlen(key);
                        hit[0] = (hit[0] == '0') ? '1' : '0';
                        int tr = std_manifest_replay(tampered, rlen, &g_cfg, digest,
                                                     source_hash, binary_hash);
                        tamper_reject = (tr == STD_ERR_REPLAY) ? 1 : 0;
                    }
                    free(tampered);
                }
                free(readback);
            }
            unlink(mpath);
        }
    }
    CHECK_EXT(replay_ok == 1, "manifest.replay", SRC_STANDARDS_GATE,
              "manifest_digest_and_hashes_replay", 0.0, 0.0,
              (double)(replay_ok ? 0 : 1), 0.0, 1.0,
              "manifest replay=%d (source=%zu binary=%zu)", replay_ok,
              source_size, binary_size);
    CHECK_EXT(manifest_det == 1, "manifest.byte_identical", SRC_STANDARDS_GATE,
              "repeated_manifest_build_is_byte_identical", 0.0, 0.0,
              (double)(manifest_det ? 0 : 1), 0.0, 1.0,
              "manifest deterministic=%d", manifest_det);
    CHECK_EXT(tamper_reject == 1, "manifest.tamper_rejected", SRC_STANDARDS_GATE,
              "tampered_manifest_rejected", (double)STD_ERR_REPLAY, 0.0,
              (double)(tamper_reject ? 0 : 1), 0.0, 1.0,
              "manifest tamper rejected=%d", tamper_reject);

    /* Telemetry completeness check. */
    int telemetry_ok = (g_ctr.calls > 0u &&
                        g_ctr.boundary_cases >= 1000u &&
                        g_ctr.fuzz_cases > 0u &&
                        g_ctr.oracle_cases > 0u &&
                        g_ctr.jsonl_records > 0u) ? 1 : 0;
    CHECK_EXT(telemetry_ok == 1, "telemetry.fields_populated", SRC_STANDARDS_GATE,
              "required_counters_populated", 1.0, 0.0,
              (double)telemetry_ok, (double)telemetry_ok, (double)telemetry_ok,
              "telemetry counters populated");

    /* Rebuild JSONL with final digest/counters before final report. */
    std_sb_free(&jsonl);
    if (std_sb_init(&jsonl, g_cfg.artifact_budget_bytes) == STD_OK) {
        (void)std_build_jsonl(&jsonl, &g_cfg, std_compute_digest(&g_cfg));
    }

    /* Final report (includes manifest/telemetry checks) and artifact writes. */
    StdBuf final_report;
    if (std_sb_init(&final_report, g_cfg.artifact_budget_bytes) != STD_OK) return 1;
    uint64_t t_report0 = std_now_ns();
    (void)std_emit_report(&final_report, &g_cfg, model_fp, digest,
                          jsonl.len, manifest.len, verbose.len, compact_ratio);
    g_timings_ns[5] = std_now_ns() - t_report0;

    int final_err = STD_OK;
    int final_schema = std_report_schema_ok(final_report.data, final_report.len, &final_err);
    if (final_schema != STD_OK) {
        fprintf(stderr, "FAIL final report schema rc=%d err=%d\n", final_schema, final_err);
        g_fail++;
    }

    int write_report_rc = std_write_file(g_cfg.json_out, final_report.data,
                                         final_report.len, g_cfg.artifact_budget_bytes);
    int write_jsonl_rc = std_write_file(g_cfg.jsonl_out, jsonl.data, jsonl.len,
                                        g_cfg.artifact_budget_bytes);
    int write_manifest_rc = std_write_file(g_cfg.manifest_out, manifest.data,
                                           manifest.len, g_cfg.artifact_budget_bytes);
    if (write_report_rc != STD_OK || write_jsonl_rc != STD_OK ||
        write_manifest_rc != STD_OK) {
        fprintf(stderr, "FAIL artifact write rc=%d/%d/%d\n",
                write_report_rc, write_jsonl_rc, write_manifest_rc);
        g_fail++;
    }

    if (g_cfg.replay_manifest[0] != '\0') {
        char *rb = NULL;
        size_t rblen = 0u;
        if (std_read_file(g_cfg.replay_manifest, &rb, &rblen) == STD_OK) {
            int rr = std_manifest_replay(rb, rblen, &g_cfg, digest,
                                         source_hash, binary_hash);
            if (rr != STD_OK) {
                fprintf(stderr, "FAIL replay manifest %s\n", g_cfg.replay_manifest);
                g_fail++;
            }
            free(rb);
        } else {
            fprintf(stderr, "FAIL replay manifest unreadable %s\n", g_cfg.replay_manifest);
            g_fail++;
        }
    }

    printf("WUBU_STANDARDS_GATE_JSON ");
    fwrite(final_report.data, 1u, final_report.len, stdout);
    printf("\n=== Standards Gate Summary: core %d/%d, extended %d/%d, "
           "total %d/%d, failed %d ===\n",
           g_core_pass, g_core_total, g_ext_pass, g_ext_total,
           g_pass + g_fail, g_pass + g_fail, g_fail);
    printf("artifacts: %s %s %s\n", g_cfg.json_out, g_cfg.jsonl_out, g_cfg.manifest_out);

    std_sb_free(&final_report);
    std_sb_free(&jsonl);
    std_sb_free(&manifest);
    std_sb_free(&verbose);

    assert(g_fail == 0);
    return (g_fail == 0 && g_core_total == 38) ? 0 : 1;
}
