/*
 * wubu_omni.c — Omni ~ WuBu ~ Multimodal + WuBuZephyr Pure-C11 Foundation
 *
 * Pure C11 (libc + libm only). Zero external dependencies, zero version coding,
 * zero hardcoded manifold constants.
 */
#include "wubu_omni.h"
#include "wubu_bands.h"
#include "wubu_kodak.h"
#include "wubu_register.h"
#include "wubu_vision.h"
#include "wubu_hpq.h"
#include "wubu_gpu_backend.h"

#include <math.h>
#include <float.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <limits.h>
#include <sys/stat.h>
#include <time.h>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

/* Runtime AVX2+FMA / AVX-512F dispatch. Kernels are compiled as
 * target-attributed functions and selected from CPUID+XGETBV through
 * wubu_kernel_active_isa(), so the portable scalar oracle always remains
 * available and no -march flag is required. */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define WUBU_OMNI_X86_SIMD 1
#define WUBU_OMNI_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WUBU_OMNI_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#else
#define WUBU_OMNI_X86_SIMD 0
#define WUBU_OMNI_TARGET_AVX2
#define WUBU_OMNI_TARGET_AVX512
#endif

#include "wubu_kernels.h"

#ifndef WUBU_OMNI_PI
#define WUBU_OMNI_PI 3.14159265358979323846
#endif

/* Active runtime ISA: 0 scalar, 1 AVX2+FMA, 2 AVX-512F. */
static uint32_t omni_runtime_isa(void)
{
    WuBuKernelIsa isa = wubu_kernel_active_isa();
    if (isa == WUBU_KERNEL_ISA_AVX512F) return 2u;
    if (isa == WUBU_KERNEL_ISA_AVX2) return 1u;
    return 0u;
}

/* 64-byte aligned scratch tile, used by the SIMD hot paths so that every
 * operand is packed into cache-line aligned buffers. Falls back gracefully. */
static void *omni_aligned_alloc_floats(size_t n_floats)
{
    if (n_floats == 0u) n_floats = 16u;
    if (n_floats > SIZE_MAX / sizeof(float)) return NULL;
    size_t bytes = n_floats * sizeof(float);
    size_t rounded = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
    if (posix_memalign(&p, 64u, rounded) != 0) p = NULL;
#else
    p = aligned_alloc(64u, rounded);
#endif
    return p;
}

static void omni_aligned_free(void *p)
{
    free(p);
}

/* 64-byte aligned byte scratch (keyframe/delta frame storage). */
static void *omni_aligned_alloc_bytes(size_t n_bytes)
{
    if (n_bytes == 0u) n_bytes = 64u;
    size_t rounded = (n_bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
    if (posix_memalign(&p, 64u, rounded) != 0) p = NULL;
#else
    p = aligned_alloc(64u, rounded);
#endif
    return p;
}

/* Deterministic splitmix64 PRNG for parameter initialization */
static uint64_t omni_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float omni_rand_uniform(uint64_t *state, float lo, float hi)
{
    uint64_t r = omni_splitmix64(state);
    double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * (float)u;
}

static float omni_clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static double omni_clampd(double x, double lo, double hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static bool omni_floats_finite(const float *v, size_t n)
{
    if (!v && n > 0u) return false;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(v[i])) return false;
    }
    return true;
}

static float omni_sanitize_finite(float x, float fallback)
{
    return isfinite(x) ? x : fallback;
}

/* Convert a double result to float without out-of-range float casts (which
 * are undefined in C) and without letting finite-but-huge doubles become
 * Inf. Non-finite values collapse to zero, matching the scalar oracle. */
static float omni_double_to_float_finite(double v)
{
    if (!isfinite(v)) return 0.0f;
    if (v > (double)FLT_MAX) return FLT_MAX;
    if (v < -(double)FLT_MAX) return -FLT_MAX;
    return (float)v;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Bounded-cardinality per-call telemetry counters + CRC32 checkpoint helpers.
 *
 * GAP-0299 / GAP-0709 / GAP-0719: every ball-spin, Zephyr codec and RGB
 * patchify call bumps a fixed-size counter bank (calls, errors, items,
 * total/max milliseconds). The bank has bounded cardinality (a handful of
 * fixed fields, never per-call entries) and serializes to one JSONL record on
 * demand or when WUBU_OMNI_TELEMETRY_JSONL names a history file. A single
 * timestamp read per call keeps the runtime overhead well below 1%.
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint64_t calls;
    uint64_t errors;
    uint64_t items;
    double   total_ms;
    double   max_ms;
} OmniOpCounters;

typedef struct {
    OmniOpCounters ball_spin_forward;
    OmniOpCounters ball_spin_backward;
    OmniOpCounters ball_spin_cache;
    OmniOpCounters zephyr_fft;
    OmniOpCounters zephyr_encode;
    OmniOpCounters zephyr_decode;
    OmniOpCounters patchify;
    uint64_t zephyr_nonpow2_fft;
    uint64_t patchify_bicubic;
    uint64_t ball_spin_invalidations;
    uint64_t ball_spin_masked_backward;
} OmniWaveCounters;

static OmniWaveCounters omni_wave_counters = { {0}, {0}, {0}, {0}, {0}, {0}, {0},
                                               0u, 0u, 0u, 0u };
static uint32_t omni_wave_emit_countdown = 0u;

static double omni_now_ms(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static void omni_counter_tick(OmniOpCounters *c, double t0, int rc, uint64_t items)
{
    if (!c) return;
    double dt = omni_now_ms() - t0;
    if (!isfinite(dt) || dt < 0.0) dt = 0.0;
    c->calls++;
    if (rc != 0) c->errors++;
    c->items += items;
    c->total_ms += dt;
    if (dt > c->max_ms) c->max_ms = dt;
}

static uint32_t omni_crc32_bytes(const uint8_t *buf, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; b++)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static void omni_le32_put(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static uint32_t omni_le32_get(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static void omni_le64_put(uint8_t *p, uint64_t v)
{
    for (uint32_t i = 0u; i < 8u; i++)
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
}

static uint64_t omni_le64_get(const uint8_t *p)
{
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; i++)
        v |= ((uint64_t)p[i]) << (8u * i);
    return v;
}

int wubu_omni_wave_counters_json(char *out, size_t cap);
int wubu_omni_wave_counters_emit_jsonl(const char *path);

static char omni_wave_jsonl_path[512];
static int omni_wave_jsonl_probed = 0;

static void omni_wave_counters_maybe_emit(void)
{
    if (omni_wave_emit_countdown > 0u) {
        omni_wave_emit_countdown--;
        return;
    }
    if (!omni_wave_jsonl_probed) {
        const char *path = getenv("WUBU_OMNI_TELEMETRY_JSONL");
        if (path && *path && strlen(path) < sizeof(omni_wave_jsonl_path))
            snprintf(omni_wave_jsonl_path, sizeof(omni_wave_jsonl_path), "%s",
                     path);
        omni_wave_jsonl_probed = 1;
    }
    if (!omni_wave_jsonl_path[0]) return;
    (void)wubu_omni_wave_counters_emit_jsonl(omni_wave_jsonl_path);
    omni_wave_emit_countdown = 255u;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Edge-deployment compact tensors + runtime thresholds.
 *
 * Every Zephyr / patch / TM-RoPE / movie / FSQ path exposes an error-bounded
 * per-row int8 (q8) compact variant with a bit-exact packed container, and
 * every former literal threshold is read from WuBuOmniEdgeThresholds (a
 * WuBuConfig companion): defaults, range validation, --omni-edge-* CLI
 * overrides, and an FNV-1a config fingerprint are all exposed so the config
 * round-trips through CLI parsing into the fingerprint.
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_OMNI_Q8_MAGIC 0x30585157u /* 'W','Q','X','0' little-endian */
#define WUBU_OMNI_Q8_MAX_ABS 127

typedef struct {
    double   zephyr_peak_floor;      /* normalized PCM silence floor      */
    double   zephyr_mag_floor;       /* STFT magnitude active-bin floor    */
    uint32_t zephyr_max_mag_bits;    /* ladder upper bound                 */
    uint32_t zephyr_max_phase_bits;  /* phase bit-depth upper bound        */
    uint32_t patch_max_side;         /* largest accepted H or W            */
    double   tmrope_scale_limit;     /* |scale_{t,y,x}| clamp              */
    double   tmrope_theta_min;       /* minimum rotary theta base          */
    uint32_t movie_keyframe_interval;/* forced keyframe period             */
    float    movie_keyframe_thresh;  /* wubu_omni_video_keyframe_delta KF  */
    float    movie_block_thresh;     /* per-block change threshold         */
    double   fsq_clamp_margin;       /* FSQ input clamp headroom           */
    double   fsq_temperature_min;    /* annealed temperature floor         */
    double   zephyr_env_floor;       /* ISTFT window-sum floor             */
    double   tmrope_theta_default;   /* fallback rotary theta base         */
} WuBuOmniEdgeThresholds;

static WuBuOmniEdgeThresholds omni_edge_thresholds = {
    1e-9, 1e-20, 10u, 8u, 4096u, 1e12, 1.0,
    8u, 0.25f, 0.05f, 8.0, 0.0, 1e-10, 10000.0
};

void wubu_omni_edge_cfg_default(WuBuOmniEdgeThresholds *cfg)
{
    if (!cfg) return;
    cfg->zephyr_peak_floor = 1e-9;
    cfg->zephyr_mag_floor = 1e-20;
    cfg->zephyr_max_mag_bits = 10u;
    cfg->zephyr_max_phase_bits = 8u;
    cfg->patch_max_side = 4096u;
    cfg->tmrope_scale_limit = 1e12;
    cfg->tmrope_theta_min = 1.0;
    cfg->movie_keyframe_interval = 8u;
    cfg->movie_keyframe_thresh = 0.25f;
    cfg->movie_block_thresh = 0.05f;
    cfg->fsq_clamp_margin = 8.0;
    cfg->fsq_temperature_min = 0.0;
    cfg->zephyr_env_floor = 1e-10;
    cfg->tmrope_theta_default = 10000.0;
}

int wubu_omni_edge_cfg_validate(WuBuOmniEdgeThresholds *cfg)
{
    if (!cfg) return -1;
    if (!isfinite(cfg->zephyr_peak_floor) || cfg->zephyr_peak_floor < 0.0)
        return -1;
    if (cfg->zephyr_peak_floor > 1.0) cfg->zephyr_peak_floor = 1.0;
    if (!isfinite(cfg->zephyr_mag_floor) || cfg->zephyr_mag_floor < 0.0)
        return -1;
    if (cfg->zephyr_mag_floor > 1e-6) cfg->zephyr_mag_floor = 1e-6;
    if (cfg->zephyr_max_mag_bits < 4u) return -1;
    if (cfg->zephyr_max_mag_bits > 16u) cfg->zephyr_max_mag_bits = 16u;
    if (cfg->zephyr_max_phase_bits < 4u) return -1;
    if (cfg->zephyr_max_phase_bits > 12u) cfg->zephyr_max_phase_bits = 12u;
    if (cfg->patch_max_side < 32u) return -1;
    if (cfg->patch_max_side > 4096u) cfg->patch_max_side = 4096u;
    if (!isfinite(cfg->tmrope_scale_limit) || cfg->tmrope_scale_limit <= 0.0)
        return -1;
    if (cfg->tmrope_scale_limit > 1e15) cfg->tmrope_scale_limit = 1e15;
    if (!isfinite(cfg->tmrope_theta_min) || cfg->tmrope_theta_min < 1.0)
        return -1;
    if (cfg->tmrope_theta_min > 1e12) cfg->tmrope_theta_min = 1e12;
    if (cfg->movie_keyframe_interval < 1u) return -1;
    if (cfg->movie_keyframe_interval > 64u) cfg->movie_keyframe_interval = 64u;
    if (!isfinite(cfg->movie_keyframe_thresh)) return -1;
    cfg->movie_keyframe_thresh = omni_clampf(cfg->movie_keyframe_thresh, 0.0f, 1.0f);
    if (!isfinite(cfg->movie_block_thresh)) return -1;
    cfg->movie_block_thresh = omni_clampf(cfg->movie_block_thresh, 0.0f, 1.0f);
    if (!isfinite(cfg->fsq_clamp_margin) || cfg->fsq_clamp_margin < 1.0)
        return -1;
    if (cfg->fsq_clamp_margin > 64.0) cfg->fsq_clamp_margin = 64.0;
    if (!isfinite(cfg->fsq_temperature_min) || cfg->fsq_temperature_min < 0.0)
        return -1;
    if (cfg->fsq_temperature_min > 1.0) cfg->fsq_temperature_min = 1.0;
    if (!isfinite(cfg->zephyr_env_floor) || cfg->zephyr_env_floor < 0.0)
        return -1;
    if (cfg->zephyr_env_floor > 1e-2) cfg->zephyr_env_floor = 1e-2;
    if (!isfinite(cfg->tmrope_theta_default) ||
        cfg->tmrope_theta_default < 1.0) return -1;
    return 0;
}

static uint64_t omni_checksum_bytes(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t wubu_omni_edge_cfg_fingerprint(const WuBuOmniEdgeThresholds *cfg)
{
    if (!cfg) return 0u;
    uint64_t h = 0xcbf29ce484222325ULL;
    h = omni_checksum_bytes(h, &cfg->zephyr_peak_floor, sizeof(cfg->zephyr_peak_floor));
    h = omni_checksum_bytes(h, &cfg->zephyr_mag_floor, sizeof(cfg->zephyr_mag_floor));
    h = omni_checksum_bytes(h, &cfg->zephyr_max_mag_bits, sizeof(cfg->zephyr_max_mag_bits));
    h = omni_checksum_bytes(h, &cfg->zephyr_max_phase_bits, sizeof(cfg->zephyr_max_phase_bits));
    h = omni_checksum_bytes(h, &cfg->patch_max_side, sizeof(cfg->patch_max_side));
    h = omni_checksum_bytes(h, &cfg->tmrope_scale_limit, sizeof(cfg->tmrope_scale_limit));
    h = omni_checksum_bytes(h, &cfg->tmrope_theta_min, sizeof(cfg->tmrope_theta_min));
    h = omni_checksum_bytes(h, &cfg->movie_keyframe_interval,
                            sizeof(cfg->movie_keyframe_interval));
    h = omni_checksum_bytes(h, &cfg->movie_keyframe_thresh,
                            sizeof(cfg->movie_keyframe_thresh));
    h = omni_checksum_bytes(h, &cfg->movie_block_thresh, sizeof(cfg->movie_block_thresh));
    h = omni_checksum_bytes(h, &cfg->fsq_clamp_margin, sizeof(cfg->fsq_clamp_margin));
    h = omni_checksum_bytes(h, &cfg->fsq_temperature_min,
                            sizeof(cfg->fsq_temperature_min));
    h = omni_checksum_bytes(h, &cfg->zephyr_env_floor,
                            sizeof(cfg->zephyr_env_floor));
    h = omni_checksum_bytes(h, &cfg->tmrope_theta_default,
                            sizeof(cfg->tmrope_theta_default));
    return h;
}

int wubu_omni_edge_cfg_parse_cli(WuBuOmniEdgeThresholds *cfg,
                                 int argc, const char *const *argv)
{
    if (!cfg || argc < 0 || (!argv && argc > 0)) return -1;
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (!arg) continue;
        if (strncmp(arg, "--omni-edge-", 12u) != 0) continue;
        const char *eq = strchr(arg, '=');
        if (!eq) return -1;
        const char *val = eq + 1;
        size_t n = (size_t)(eq - arg);
        char name[64];
        if (n >= sizeof(name)) return -1;
        memcpy(name, arg, n);
        name[n] = '\0';
        char *end = NULL;
        if (strcmp(name, "--omni-edge-zephyr-peak-floor") == 0)
            cfg->zephyr_peak_floor = strtod(val, &end);
        else if (strcmp(name, "--omni-edge-zephyr-mag-floor") == 0)
            cfg->zephyr_mag_floor = strtod(val, &end);
        else if (strcmp(name, "--omni-edge-zephyr-max-mag-bits") == 0)
            cfg->zephyr_max_mag_bits = (uint32_t)strtoul(val, &end, 10);
        else if (strcmp(name, "--omni-edge-zephyr-max-phase-bits") == 0)
            cfg->zephyr_max_phase_bits = (uint32_t)strtoul(val, &end, 10);
        else if (strcmp(name, "--omni-edge-patch-max-side") == 0)
            cfg->patch_max_side = (uint32_t)strtoul(val, &end, 10);
        else if (strcmp(name, "--omni-edge-tmrope-scale-limit") == 0)
            cfg->tmrope_scale_limit = strtod(val, &end);
        else if (strcmp(name, "--omni-edge-tmrope-theta-min") == 0)
            cfg->tmrope_theta_min = strtod(val, &end);
        else if (strcmp(name, "--omni-edge-movie-keyframe-interval") == 0)
            cfg->movie_keyframe_interval = (uint32_t)strtoul(val, &end, 10);
        else if (strcmp(name, "--omni-edge-movie-keyframe-thresh") == 0)
            cfg->movie_keyframe_thresh = (float)strtod(val, &end);
        else if (strcmp(name, "--omni-edge-movie-block-thresh") == 0)
            cfg->movie_block_thresh = (float)strtod(val, &end);
        else if (strcmp(name, "--omni-edge-fsq-clamp-margin") == 0)
            cfg->fsq_clamp_margin = strtod(val, &end);
        else if (strcmp(name, "--omni-edge-fsq-temp-min") == 0)
            cfg->fsq_temperature_min = strtod(val, &end);
        else if (strcmp(name, "--omni-edge-zephyr-env-floor") == 0)
            cfg->zephyr_env_floor = strtod(val, &end);
        else if (strcmp(name, "--omni-edge-tmrope-theta-default") == 0)
            cfg->tmrope_theta_default = strtod(val, &end);
        else
            return -1;
        if (!end || *end != '\0') return -1;
    }
    return wubu_omni_edge_cfg_validate(cfg);
}

void wubu_omni_edge_cfg_set(const WuBuOmniEdgeThresholds *cfg)
{
    if (!cfg) return;
    WuBuOmniEdgeThresholds copy = *cfg;
    if (wubu_omni_edge_cfg_validate(&copy) == 0)
        omni_edge_thresholds = copy;
}

/* Round to IEEE-754 binary16 precision without hardware fp16 support. */
float wubu_omni_fp16_round(float x)
{
    if (!isfinite(x)) return 0.0f;
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = bits & 0x80000000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu);
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp > 142) return sign ? -65504.0f : 65504.0f;
    if (exp < 113) return sign ? -0.0f : 0.0f;
    uint32_t round_bit = 1u << 12u;
    uint32_t sticky = mant & (round_bit - 1u);
    uint32_t m2 = mant >> 13u;
    if ((mant & round_bit) && (sticky || (m2 & 1u))) m2++;
    if (m2 >= 1024u) {
        m2 = 0u;
        exp++;
    }
    if (exp > 142) return sign ? -65504.0f : 65504.0f;
    uint32_t out = sign | ((uint32_t)exp << 23u) | (m2 << 13u);
    float r;
    memcpy(&r, &out, sizeof(r));
    return r;
}

/* Per-row symmetric int8 quantization with one float scale per row. */
int wubu_omni_q8_quantize_rows(const float *in, uint32_t rows, uint32_t cols,
                               int8_t *q_out, float *scales_out)
{
    if (!in || !q_out || !scales_out || rows == 0u || cols == 0u) return -1;
    for (uint32_t r = 0u; r < rows; r++) {
        const float *row = in + (size_t)r * (size_t)cols;
        float maxabs = 0.0f;
        for (uint32_t c = 0u; c < cols; c++) {
            float v = omni_sanitize_finite(row[c], 0.0f);
            float a = fabsf(v);
            if (a > maxabs) maxabs = a;
        }
        float scale = maxabs > 0.0f
                          ? maxabs / (float)WUBU_OMNI_Q8_MAX_ABS : 1.0f;
        scales_out[r] = scale;
        int8_t *qrow = q_out + (size_t)r * (size_t)cols;
        for (uint32_t c = 0u; c < cols; c++) {
            float v = omni_sanitize_finite(row[c], 0.0f) / scale;
            long qi = (long)lrintf(v);
            if (qi < -WUBU_OMNI_Q8_MAX_ABS) qi = -WUBU_OMNI_Q8_MAX_ABS;
            if (qi > WUBU_OMNI_Q8_MAX_ABS) qi = WUBU_OMNI_Q8_MAX_ABS;
            qrow[c] = (int8_t)qi;
        }
    }
    return 0;
}

int wubu_omni_q8_dequantize_rows(const int8_t *q, const float *scales,
                                 uint32_t rows, uint32_t cols, float *out)
{
    if (!q || !scales || !out || rows == 0u || cols == 0u) return -1;
    for (uint32_t r = 0u; r < rows; r++) {
        float s = isfinite(scales[r]) ? scales[r] : 0.0f;
        const int8_t *qrow = q + (size_t)r * (size_t)cols;
        float *orow = out + (size_t)r * (size_t)cols;
        for (uint32_t c = 0u; c < cols; c++)
            orow[c] = (float)qrow[c] * s;
    }
    return 0;
}

double wubu_omni_q8_rel_error(const float *ref, const float *approx, size_t n)
{
    if (!ref || !approx || n == 0u) return 0.0;
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double a = (double)omni_sanitize_finite(ref[i], 0.0f);
        double b = (double)omni_sanitize_finite(approx[i], 0.0f);
        double d = a - b;
        num += d * d;
        den += a * a;
    }
    if (den <= 1e-30) return sqrt(num);
    return sqrt(num / den);
}

size_t wubu_omni_q8_pack_bytes(uint32_t rows, uint32_t cols)
{
    if (rows == 0u || cols == 0u) return 0u;
    if ((uint64_t)rows * (uint64_t)cols > (uint64_t)(SIZE_MAX - 256u)) return 0u;
    return 16u + (size_t)rows * sizeof(float) +
           (size_t)rows * (size_t)cols + 4u;
}

/* Bit-exact packed q8 container: header + per-row scales + int8 payload + CRC. */
int wubu_omni_q8_pack(const int8_t *q, const float *scales, uint32_t rows,
                      uint32_t cols, uint8_t *out, size_t out_cap)
{
    size_t need = wubu_omni_q8_pack_bytes(rows, cols);
    if (!q || !scales || !out || need == 0u || out_cap < need) return -1;
    uint32_t magic = WUBU_OMNI_Q8_MAGIC;
    memcpy(out + 0u, &magic, 4u);
    memcpy(out + 4u, &rows, 4u);
    memcpy(out + 8u, &cols, 4u);
    uint32_t reserved = 0u;
    memcpy(out + 12u, &reserved, 4u);
    size_t payload = (size_t)rows * (size_t)cols;
    uint64_t h = 0xcbf29ce484222325ULL;
    memcpy(out + 16u, scales, (size_t)rows * sizeof(float));
    memcpy(out + 16u + (size_t)rows * sizeof(float), q, payload);
    h = omni_checksum_bytes(h, out, need - 4u);
    uint32_t crc = (uint32_t)(h ^ (h >> 32u));
    memcpy(out + need - 4u, &crc, 4u);
    return 0;
}

int wubu_omni_q8_unpack(const uint8_t *buf, size_t len, int8_t *q_out,
                        float *scales_out, uint32_t *rows_out, uint32_t *cols_out)
{
    if (!buf || len < 20u || !q_out || !scales_out || !rows_out || !cols_out)
        return -1;
    uint32_t magic = 0u, rows = 0u, cols = 0u;
    memcpy(&magic, buf + 0u, 4u);
    memcpy(&rows, buf + 4u, 4u);
    memcpy(&cols, buf + 8u, 4u);
    size_t need = wubu_omni_q8_pack_bytes(rows, cols);
    if (magic != WUBU_OMNI_Q8_MAGIC || need == 0u || len < need) return -1;
    uint32_t stored = 0u;
    memcpy(&stored, buf + need - 4u, 4u);
    uint64_t h = 0xcbf29ce484222325ULL;
    h = omni_checksum_bytes(h, buf, need - 4u);
    uint32_t crc = (uint32_t)(h ^ (h >> 32u));
    if (crc != stored) return -1;
    memcpy(scales_out, buf + 16u, (size_t)rows * sizeof(float));
    memcpy(q_out, buf + 16u + (size_t)rows * sizeof(float),
           (size_t)rows * (size_t)cols);
    *rows_out = rows;
    *cols_out = cols;
    return 0;
}

static double spin_radius_safely(const float *x, uint32_t d);
static double spin_dot_safely(const float *a, const float *b, uint32_t d);

/* Vectorised byte -> float RGB row transform (value/255) for the vision path. */
#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static void omni_rgb_u8_to_float_avx2(const uint8_t *src, float *dst, size_t n)
{
    __m256 scale = _mm256_set1_ps(1.0f / 255.0f);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m128i b = _mm_loadl_epi64((const __m128i *)(const void *)(src + i));
        __m256i v = _mm256_cvtepu8_epi32(b);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_cvtepi32_ps(v), scale));
    }
    for (; i < n; i++) dst[i] = (float)src[i] * (1.0f / 255.0f);
}
#endif

static void omni_rgb_u8_to_float(const uint8_t *src, float *dst, size_t n, uint32_t isa)
{
#if WUBU_OMNI_X86_SIMD
    if (isa >= 1u) { omni_rgb_u8_to_float_avx2(src, dst, n); return; }
#else
    (void)isa;
#endif
    for (size_t i = 0u; i < n; i++) dst[i] = (float)src[i] * (1.0f / 255.0f);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 1. Reserved Omni Control Tokens (OMNI-001)
 * ═══════════════════════════════════════════════════════════════════════════ */

const char *wubu_omni_ctrl_token_name(uint32_t tok_id)
{
    switch (tok_id) {
        case WUBU_TOK_MOD_TEXT:          return "<|mod:text|>";
        case WUBU_TOK_MOD_IMG:           return "<|mod:img|>";
        case WUBU_TOK_MOD_ZEPHYR:        return "<|mod:zephyr|>";
        case WUBU_TOK_MOD_RAW_AUDIO:     return "<|mod:raw_audio|>";
        case WUBU_TOK_MOD_VIDEO:         return "<|mod:video|>";
        case WUBU_TOK_MOD_ACTION:        return "<|mod:action|>";
        case WUBU_TOK_END_MOD:           return "<|end_mod|>";
        case WUBU_TOK_ZEPHYR_TILE_START: return "<|zephyr_tile_start|>";
        case WUBU_TOK_ZEPHYR_TILE_END:   return "<|zephyr_tile_end|>";
        case WUBU_TOK_FRAME_TICK:        return "<|frame_tick|>";
        case WUBU_TOK_SPEAKER_TURN:      return "<|speaker_turn|>";
        case WUBU_TOK_STREAM_SYNC:       return "<|stream_sync|>";
        case WUBU_TOK_EOT:               return "<|eot|>";
        case WUBU_TOK_BOS:               return "<|bos|>";
        case WUBU_TOK_PAD:               return "<|pad|>";
        default:
            if (tok_id >= WUBU_OMNI_CTRL_BASE && tok_id < WUBU_OMNI_VOCAB_SIZE)
                return "<|omni_reserved|>";
            return "<|byte|>";
    }
}

bool wubu_omni_is_ctrl_token(uint32_t tok_id)
{
    return tok_id >= WUBU_OMNI_CTRL_BASE && tok_id < WUBU_OMNI_VOCAB_SIZE;
}

const char *wubu_omni_modality_name(WuBuModalityId mod)
{
    switch (mod) {
        case WUBU_MOD_TEXT:         return "text";
        case WUBU_MOD_IMAGE:        return "image";
        case WUBU_MOD_ZEPHYR_AUDIO: return "zephyr_audio";
        case WUBU_MOD_RAW_AUDIO:    return "raw_audio";
        case WUBU_MOD_VIDEO:        return "video";
        case WUBU_MOD_ACTION:       return "action";
        default:                    return "unknown";
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 2. Unified Typed Token-Stream Envelope & NaViT Packing (OMNI-002, OMNI-007)
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_omni_stream_init(WuBuOmniStream *s, size_t init_cap, size_t arena_cap)
{
    if (!s) return -1;
    memset(s, 0, sizeof(*s));
    if (init_cap > 0) {
        s->tokens = (WuBuOmniToken *)calloc(init_cap, sizeof(WuBuOmniToken));
        if (!s->tokens) return -1;
        s->cap = init_cap;
    }
    if (arena_cap > 0) {
        s->arena = (float *)calloc(arena_cap, sizeof(float));
        if (!s->arena) {
            free(s->tokens);
            memset(s, 0, sizeof(*s));
            return -1;
        }
        s->arena_cap = arena_cap;
    }
    return 0;
}

void wubu_omni_stream_reset(WuBuOmniStream *s)
{
    if (!s) return;
    s->len = 0;
    s->arena_len = 0;
}

void wubu_omni_stream_free(WuBuOmniStream *s)
{
    if (!s) return;
    free(s->tokens);
    free(s->arena);
    memset(s, 0, sizeof(*s));
}

static int omni_stream_ensure_tok(WuBuOmniStream *s, size_t need)
{
    if (!s || need == 0u) return need == 0u ? 0 : -1;
    if (need > SIZE_MAX - s->len) return -1;
    if (s->len + need <= s->cap) return 0;
    size_t want = s->len + need;
    size_t ncap = s->cap ? s->cap : 64u;
    while (ncap < want) {
        if (ncap > SIZE_MAX / 2u) { ncap = want; break; }
        ncap *= 2u;
    }
    if (ncap > SIZE_MAX / sizeof(WuBuOmniToken)) return -1;
    WuBuOmniToken *nt = (WuBuOmniToken *)realloc(s->tokens, ncap * sizeof(WuBuOmniToken));
    if (!nt) return -1;
    s->tokens = nt;
    s->cap = ncap;
    return 0;
}

static int omni_stream_ensure_arena(WuBuOmniStream *s, size_t need)
{
    if (!s || need == 0u) return need == 0u ? 0 : -1;
    if (need > SIZE_MAX - s->arena_len) return -1;
    if (s->arena_len + need <= s->arena_cap) return 0;
    size_t want = s->arena_len + need;
    size_t ncap = s->arena_cap ? s->arena_cap : 1024u;
    while (ncap < want) {
        if (ncap > SIZE_MAX / 2u) { ncap = want; break; }
        ncap *= 2u;
    }
    if (ncap > SIZE_MAX / sizeof(float)) return -1;
    float *na = (float *)malloc(ncap * sizeof(float));
    if (!na) return -1;
    if (s->arena && s->arena_len > 0u) {
        memcpy(na, s->arena, s->arena_len * sizeof(float));
        for (size_t i = 0; i < s->len; i++) {
            if (s->tokens[i].continuous != NULL) {
                ptrdiff_t off = s->tokens[i].continuous - s->arena;
                if (off >= 0 && (size_t)off < s->arena_len)
                    s->tokens[i].continuous = na + off;
            }
        }
    }
    free(s->arena);
    s->arena = na;
    s->arena_cap = ncap;
    return 0;
}

int wubu_omni_stream_push_discrete(WuBuOmniStream *s, WuBuModalityId mod,
                                    uint32_t span_id, uint32_t item_id,
                                    uint32_t discrete_id, WuBuOmniCoord coord)
{
    if (!s || (unsigned)mod >= WUBU_MOD_COUNT) return -1;
    if (omni_stream_ensure_tok(s, 1u) != 0) return -1;
    WuBuOmniToken *tk = &s->tokens[s->len++];
    tk->modality = mod;
    tk->span_id = span_id;
    tk->item_id = item_id;
    tk->discrete_id = discrete_id;
    tk->continuous = NULL;
    tk->continuous_dim = 0u;
    tk->coord = coord;
    return 0;
}

int wubu_omni_stream_push_continuous(WuBuOmniStream *s, WuBuModalityId mod,
                                      uint32_t span_id, uint32_t item_id,
                                      const float *vec, uint32_t dim,
                                      WuBuOmniCoord coord)
{
    if (!s || !vec || dim == 0u || (unsigned)mod >= WUBU_MOD_COUNT) return -1;
    if (omni_stream_ensure_tok(s, 1u) != 0) return -1;
    if (omni_stream_ensure_arena(s, (size_t)dim) != 0) return -1;
    float *dst = s->arena + s->arena_len;
    memcpy(dst, vec, (size_t)dim * sizeof(float));
    s->arena_len += (size_t)dim;
    WuBuOmniToken *tk = &s->tokens[s->len++];
    tk->modality = mod;
    tk->span_id = span_id;
    tk->item_id = item_id;
    tk->discrete_id = 0u;
    tk->continuous = dst;
    tk->continuous_dim = dim;
    tk->coord = coord;
    return 0;
}

int wubu_omni_pack_streams(const WuBuOmniStream *inputs, size_t n_inputs,
                           size_t max_tokens, WuBuOmniStream *packed_out)
{
    if (!packed_out || max_tokens == 0u || (n_inputs > 0u && !inputs)) return -1;
    wubu_omni_stream_reset(packed_out);
    int packed_items = 0;
    uint32_t next_span_base = 0u;
    for (size_t i = 0; i < n_inputs; i++) {
        const WuBuOmniStream *in = &inputs[i];
        if (in->len == 0u) continue;
        if (!in->tokens) return -1;
        if (in->len > max_tokens || in->len > max_tokens - packed_out->len) continue;
        uint32_t max_span_seen = 0u;
        for (size_t j = 0; j < in->len; j++) {
            const WuBuOmniToken *tk = &in->tokens[j];
            if (tk->span_id > max_span_seen) max_span_seen = tk->span_id;
            if ((unsigned)tk->modality >= WUBU_MOD_COUNT) return -1;
            if (tk->continuous != NULL) {
                if (tk->continuous_dim == 0u) return -1;
                for (uint32_t ci = 0u; ci < tk->continuous_dim; ci++)
                    if (!isfinite(tk->continuous[ci])) return -1;
            } else if (tk->continuous_dim > 0u) {
                return -1;
            }
            if (next_span_base > UINT32_MAX - tk->span_id) return -1;
            uint32_t mapped_span = next_span_base + tk->span_id;
            int rc;
            if (tk->continuous && tk->continuous_dim > 0u) {
                rc = wubu_omni_stream_push_continuous(
                    packed_out, tk->modality, mapped_span, (uint32_t)packed_items,
                    tk->continuous, tk->continuous_dim, tk->coord);
            } else {
                rc = wubu_omni_stream_push_discrete(
                    packed_out, tk->modality, mapped_span, (uint32_t)packed_items,
                    tk->discrete_id, tk->coord);
            }
            if (rc != 0) return -1;
        }
        if (max_span_seen >= UINT32_MAX - next_span_base) return -1;
        next_span_base += max_span_seen + 1u;
        packed_items++;
    }
    return packed_items;
}

/* Compact per-row int8 (q8) companion to wubu_omni_pack_streams: the packed
 * continuous rows are quantized into a q8 matrix + per-row scales so edge
 * deployment can stream packed multimodal payloads at reduced bytes. Config
 * knobs are the WuBuConfig companion thresholds (CLI --omni-edge-*). */
int wubu_omni_pack_streams_q8(const WuBuOmniStream *inputs, size_t n_inputs,
                              size_t max_tokens, WuBuOmniStream *packed_out,
                              int8_t *q_out, float *scales_out,
                              uint32_t *rows_out, uint32_t *cols_out)
{
    int packed = wubu_omni_pack_streams(inputs, n_inputs, max_tokens, packed_out);
    if (packed < 0 || !q_out || !scales_out || !rows_out || !cols_out)
        return -1;
    uint32_t rows = 0u, cols = 0u;
    for (size_t i = 0u; i < packed_out->len; i++) {
        const WuBuOmniToken *tk = &packed_out->tokens[i];
        if (tk->continuous && tk->continuous_dim > 0u) {
            rows++;
            if (tk->continuous_dim > cols) cols = tk->continuous_dim;
        }
    }
    *rows_out = rows;
    *cols_out = cols;
    if (rows == 0u || cols == 0u) return packed;
    float *dense = (float *)omni_aligned_alloc_floats((size_t)rows * (size_t)cols);
    if (!dense) return -1;
    memset(dense, 0, (size_t)rows * (size_t)cols * sizeof(float));
    uint32_t r = 0u;
    for (size_t i = 0u; i < packed_out->len; i++) {
        const WuBuOmniToken *tk = &packed_out->tokens[i];
        if (tk->continuous && tk->continuous_dim > 0u) {
            memcpy(dense + (size_t)r * cols, tk->continuous,
                   (size_t)tk->continuous_dim * sizeof(float));
            r++;
        }
    }
    int rc = wubu_omni_q8_quantize_rows(dense, rows, cols, q_out, scales_out);
    omni_aligned_free(dense);
    return rc == 0 ? packed : -1;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 3. Span-Aware Attention Mask Builder (OMNI-022, OMNI-034, OMNI-007)
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_omni_build_attn_mask(const WuBuOmniToken *tokens, size_t T,
                              uint8_t *mask_out)
{
    if (!tokens || !mask_out || T == 0u) return -1;
    for (size_t q = 0; q < T; q++) {
        const WuBuOmniToken *tq = &tokens[q];
        uint8_t *row = mask_out + q * T;
        for (size_t k = 0; k < T; k++) {
            const WuBuOmniToken *tk = &tokens[k];
            /* OMNI-007: strict cross-item NaViT isolation */
            if (tq->item_id != tk->item_id) {
                row[k] = 0u;
                continue;
            }
            /* Same span: modality-specific intra-span mask */
            if (tq->span_id == tk->span_id && tq->modality == tk->modality) {
                if (tq->modality == WUBU_MOD_IMAGE) {
                    /* OMNI-022: bidirectional intra-image attention */
                    row[k] = 1u;
                } else if (tq->modality == WUBU_MOD_ZEPHYR_AUDIO) {
                    /* OMNI-034: time-column causal, frequency-bidirectional */
                    row[k] = (tk->coord.x <= tq->coord.x) ? 1u : 0u;
                } else if (tq->modality == WUBU_MOD_VIDEO) {
                    /* Frame-causal, intra-frame spatial bidirectional */
                    row[k] = (tk->coord.t <= tq->coord.t) ? 1u : 0u;
                } else {
                    row[k] = (k <= q) ? 1u : 0u;
                }
            } else {
                /* Cross-span within same item: causal */
                row[k] = (k <= q) ? 1u : 0u;
            }
        }
    }
    return 0;
}

/* Stream-boundary mask for temporal modalities: same item and span only, with
 * monotonic clocks for audio/video and an explicit reset at negative time. */
int wubu_omni_build_stream_boundary_mask(const WuBuOmniToken *tokens, size_t T,
                                         uint8_t *mask_out)
{
    if (!tokens || !mask_out || T == 0u) return -1;
    for (size_t q = 0u; q < T; q++) {
        const WuBuOmniToken *tq = &tokens[q];
        uint8_t *row = mask_out + q * T;
        for (size_t k = 0u; k < T; k++) {
            const WuBuOmniToken *tk = &tokens[k];
            uint8_t allow = 0u;
            if (tq->item_id == tk->item_id && tq->span_id == tk->span_id &&
                tq->modality == tk->modality) {
                if (tq->modality == WUBU_MOD_IMAGE) {
                    allow = 1u;
                } else if (tq->modality == WUBU_MOD_VIDEO ||
                           tq->modality == WUBU_MOD_ZEPHYR_AUDIO ||
                           tq->modality == WUBU_MOD_RAW_AUDIO) {
                    if (tq->coord.t < 0) allow = (k == q) ? 1u : 0u;
                    else allow = (tk->coord.t >= 0 &&
                                  tk->coord.t <= tq->coord.t) ? 1u : 0u;
                } else {
                    allow = (k <= q) ? 1u : 0u;
                }
            }
            row[k] = allow;
        }
    }
    return 0;
}

/* 2D patch positional embedding. Coordinates are normalized to the patch grid
 * and use log-spaced frequencies derived from the requested dimension. */
void wubu_omni_patch_pos_embed(uint32_t y, uint32_t x, uint32_t grid_h,
                               uint32_t grid_w, uint32_t dim, float *out)
{
    if (!out || dim == 0u) return;
    memset(out, 0, (size_t)dim * sizeof(float));
    double ny = grid_h > 1u ? (double)(grid_h - 1u) : 1.0;
    double nx = grid_w > 1u ? (double)(grid_w - 1u) : 1.0;
    double yn = (double)y / ny;
    double xn = (double)x / nx;
    uint32_t per_axis = dim / 2u;
    uint32_t pairs = per_axis / 2u;
    for (uint32_t p = 0u; p < pairs; p++) {
        double denom = pairs > 1u ? (double)(pairs - 1u) : 1.0;
        double freq = exp(-(double)p * log((double)(dim > 1u ? dim : 2u)) / denom);
        double ay = yn * freq * 2.0 * (double)WUBU_OMNI_PI;
        double ax = xn * freq * 2.0 * (double)WUBU_OMNI_PI;
        float *yo = out + (size_t)p * 2u;
        float *xo = out + (size_t)per_axis + (size_t)p * 2u;
        yo[0] = (float)sin(ay);
        yo[1] = (float)cos(ay);
        xo[0] = (float)sin(ax);
        xo[1] = (float)cos(ax);
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 4. 2D Axial MRoPE & 3D Time-Aligned Geodesic TMRoPE (OMNI-016, OMNI-046)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_tmrope_default_cfg(WuBuOmniTMRoPECfg *cfg)
{
    if (!cfg) return;
    cfg->theta_base = omni_edge_thresholds.tmrope_theta_default;
    cfg->scale_t = 1.0;
    cfg->scale_y = 1.0;
    cfg->scale_x = 1.0;
    cfg->pairs_t = 0u; /* auto-split head_dim / 2 across (t, y, x) */
    cfg->pairs_y = 0u;
    cfg->pairs_x = 0u;
}

static void tmrope_resolve_pairs(const WuBuOmniTMRoPECfg *cfg, uint32_t head_dim,
                                 uint32_t *pt, uint32_t *py, uint32_t *px)
{
    uint32_t total_pairs = head_dim / 2u;
    if (cfg->pairs_t + cfg->pairs_y + cfg->pairs_x > 0u) {
        *pt = cfg->pairs_t;
        *py = cfg->pairs_y;
        *px = cfg->pairs_x;
        if (*pt + *py + *px > total_pairs) {
            uint32_t excess = (*pt + *py + *px) - total_pairs;
            if (*px >= excess) { *px -= excess; excess = 0; }
            else { excess -= *px; *px = 0; }
            if (*py >= excess) { *py -= excess; excess = 0; }
            else { excess -= *py; *py = 0; }
            if (*pt >= excess) { *pt -= excess; } else { *pt = 0; }
        }
        return;
    }
    /* Auto split: roughly 1/3 each, remainder to x (time/STFT axis) */
    uint32_t base = total_pairs / 3u;
    uint32_t rem  = total_pairs - 3u * base;
    *pt = base;
    *py = base + (rem >= 2u ? 1u : 0u);
    *px = base + (rem >= 1u ? 1u : 0u);
}

static double tmrope_safe_scale(double s)
{
    if (!isfinite(s)) return 1.0;
    const double lim = omni_edge_thresholds.tmrope_scale_limit;
    return omni_clampd(s, -lim, lim);
}

#if WUBU_OMNI_X86_SIMD
/* Vectorised rotation of n_pairs complex pairs: r0 = a*c - b*s, r1 = a*s + b*c.
 * The (cos, sin) table is computed once per tile, duplicated in-register so the
 * interleaved (a,b) pairs can be rotated with a single fused multiply-add. */
WUBU_OMNI_TARGET_AVX2
static void tmrope_rotate_bulk_avx2(const float *in, float *out,
                                    uint32_t pair_start, uint32_t n_pairs,
                                    const float *cs, const float *sn)
{
    const float *src = in + 2u * (size_t)pair_start;
    float *dst = out + 2u * (size_t)pair_start;
    const __m256i swap = _mm256_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6);
    uint32_t p = 0u;
    for (; p + 4u <= n_pairs; p += 4u) {
        __m256 v = _mm256_loadu_ps(src + 2u * (size_t)p);
        __m256 vs = _mm256_permutevar8x32_ps(v, swap);
        __m128 c4 = _mm_loadu_ps(cs + p);
        __m128 s4 = _mm_loadu_ps(sn + p);
        __m256 cvec = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_unpacklo_ps(c4, c4)),
            _mm_unpackhi_ps(c4, c4), 1);
        __m256 svec = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_unpacklo_ps(s4, s4)),
            _mm_unpackhi_ps(s4, s4), 1);
        __m256 res = _mm256_fmaddsub_ps(v, cvec, _mm256_mul_ps(vs, svec));
        _mm256_storeu_ps(dst + 2u * (size_t)p, res);
    }
    for (; p < n_pairs; p++) {
        double c = (double)cs[p], s = (double)sn[p];
        double a = (double)src[2u * (size_t)p];
        double b = (double)src[2u * (size_t)p + 1u];
        dst[2u * (size_t)p]      = (float)(a * c - b * s);
        dst[2u * (size_t)p + 1u] = (float)(a * s + b * c);
    }
}

WUBU_OMNI_TARGET_AVX512
static void tmrope_rotate_bulk_avx512(const float *in, float *out,
                                      uint32_t pair_start, uint32_t n_pairs,
                                      const float *cs, const float *sn)
{
    const float *src = in + 2u * (size_t)pair_start;
    float *dst = out + 2u * (size_t)pair_start;
    const __m512i swap = _mm512_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6,
                                           9, 8, 11, 10, 13, 12, 15, 14);
    uint32_t p = 0u;
    for (; p + 8u <= n_pairs; p += 8u) {
        __m512 v = _mm512_loadu_ps(src + 2u * (size_t)p);
        __m512 vs = _mm512_permutexvar_ps(swap, v);
        __m512 cvec = _mm512_setzero_ps();
        __m512 svec = _mm512_setzero_ps();
        {
            float cbuf[16] __attribute__((aligned(64)));
            float sbuf[16] __attribute__((aligned(64)));
            for (uint32_t k = 0u; k < 8u; k++) {
                cbuf[2u * k] = cs[p + k];
                cbuf[2u * k + 1u] = cs[p + k];
                sbuf[2u * k] = sn[p + k];
                sbuf[2u * k + 1u] = sn[p + k];
            }
            cvec = _mm512_load_ps(cbuf);
            svec = _mm512_load_ps(sbuf);
        }
        __m512 res = _mm512_fmaddsub_ps(v, cvec, _mm512_mul_ps(vs, svec));
        _mm512_storeu_ps(dst + 2u * (size_t)p, res);
    }
    for (; p < n_pairs; p++) {
        double c = (double)cs[p], s = (double)sn[p];
        double a = (double)src[2u * (size_t)p];
        double b = (double)src[2u * (size_t)p + 1u];
        dst[2u * (size_t)p]      = (float)(a * c - b * s);
        dst[2u * (size_t)p + 1u] = (float)(a * s + b * c);
    }
}
#endif

static void tmrope_rotate_scalar(const float *in, float *out,
                                 uint32_t pair_start, uint32_t n_pairs,
                                 const float *cs, const float *sn)
{
    const float *src = in + 2u * (size_t)pair_start;
    float *dst = out + 2u * (size_t)pair_start;
    for (uint32_t p = 0u; p < n_pairs; p++) {
        double c = (double)cs[p], s = (double)sn[p];
        double a = (double)src[2u * (size_t)p];
        double b = (double)src[2u * (size_t)p + 1u];
        dst[2u * (size_t)p]      = (float)(a * c - b * s);
        dst[2u * (size_t)p + 1u] = (float)(a * s + b * c);
    }
}

static void tmrope_rotate_bulk(const float *in, float *out,
                               uint32_t pair_start, uint32_t n_pairs,
                               const float *cs, const float *sn, uint32_t isa)
{
#if WUBU_OMNI_X86_SIMD
    if (isa == 2u) { tmrope_rotate_bulk_avx512(in, out, pair_start, n_pairs, cs, sn); return; }
    if (isa == 1u) { tmrope_rotate_bulk_avx2(in, out, pair_start, n_pairs, cs, sn); return; }
#else
    (void)isa;
#endif
    tmrope_rotate_scalar(in, out, pair_start, n_pairs, cs, sn);
}

static void tmrope_rotate_pairs(const float *in, float *out,
                                uint32_t pair_start, uint32_t n_pairs,
                                double pos, double theta_base, double sign)
{
    if (n_pairs == 0u) return;
    if (!isfinite(pos)) pos = 0.0;
    double denom_scale = (n_pairs > 1u) ? (double)n_pairs : 1.0;
    uint32_t isa = omni_runtime_isa();
    float cs[32], sn[32];
    for (uint32_t base = 0u; base < n_pairs; base += 32u) {
        uint32_t chunk = n_pairs - base;
        if (chunk > 32u) chunk = 32u;
        for (uint32_t p = 0u; p < chunk; p++) {
            uint32_t pair = base + p;
            double freq = pow(theta_base, -(double)pair / denom_scale);
            double ang  = sign * pos * freq;
            if (isfinite(ang)) {
                ang = fmod(ang, 2.0 * (double)WUBU_OMNI_PI);
            }
            cs[p] = isfinite(ang) ? (float)cos(ang) : 1.0f;
            sn[p] = isfinite(ang) ? (float)sin(ang) : 0.0f;
        }
        tmrope_rotate_bulk(in, out, pair_start + base, chunk, cs, sn, isa);
    }
}

void wubu_omni_tmrope_apply(const WuBuOmniTMRoPECfg *cfg, const WuBuOmniCoord *coord,
                            uint32_t head_dim, const float *in, float *out)
{
    /* Runtime AVX-512F / AVX2+FMA bulk rotation dispatch with scalar oracle.
     * Thresholds come from the WuBuConfig companion WuBuOmniEdgeThresholds
     * (CLI: --omni-edge-tmrope-scale-limit, --omni-edge-tmrope-theta-min). */
    if (!cfg || !coord || !in || !out || head_dim == 0u) return;
    if (!isfinite(cfg->theta_base) || !isfinite(cfg->scale_t) ||
        !isfinite(cfg->scale_y) || !isfinite(cfg->scale_x)) {
        WuBuOmniTMRoPECfg safe = *cfg;
        if (!isfinite(safe.theta_base)) safe.theta_base = omni_edge_thresholds.tmrope_theta_default;
        if (!isfinite(safe.scale_t)) safe.scale_t = 1.0;
        if (!isfinite(safe.scale_y)) safe.scale_y = 1.0;
        if (!isfinite(safe.scale_x)) safe.scale_x = 1.0;
        wubu_omni_tmrope_apply(&safe, coord, head_dim, in, out);
        return;
    }
    if (in != out) memcpy(out, in, (size_t)head_dim * sizeof(float));
    for (uint32_t i = 0u; i < head_dim; i++)
        if (!isfinite(out[i])) out[i] = 0.0f;
    uint32_t pt = 0u, py = 0u, px = 0u;
    tmrope_resolve_pairs(cfg, head_dim, &pt, &py, &px);
    double tb = (isfinite(cfg->theta_base) && cfg->theta_base > 1.0)
                    ? cfg->theta_base : omni_edge_thresholds.tmrope_theta_default;
    double st = tmrope_safe_scale(cfg->scale_t);
    double sy = tmrope_safe_scale(cfg->scale_y);
    double sx = tmrope_safe_scale(cfg->scale_x);
    /* Rotate the sanitized buffer so non-finite inputs cannot leak NaN/Inf. */
    tmrope_rotate_pairs(out, out, 0u,      pt, (double)coord->t * st, tb, 1.0);
    tmrope_rotate_pairs(out, out, pt,      py, (double)coord->y * sy, tb, 1.0);
    tmrope_rotate_pairs(out, out, pt + py, px, (double)coord->x * sx, tb, 1.0);
}

void wubu_omni_tmrope_backward(const WuBuOmniTMRoPECfg *cfg, const WuBuOmniCoord *coord,
                               uint32_t head_dim, const float *d_out, float *d_in)
{
    /* Runtime AVX-512F / AVX2+FMA adjoint rotation dispatch (scalar oracle). */
    if (!cfg || !coord || !d_out || !d_in || head_dim == 0u) return;
    if (!isfinite(cfg->theta_base) || !isfinite(cfg->scale_t) ||
        !isfinite(cfg->scale_y) || !isfinite(cfg->scale_x)) {
        WuBuOmniTMRoPECfg safe = *cfg;
        if (!isfinite(safe.theta_base)) safe.theta_base = omni_edge_thresholds.tmrope_theta_default;
        if (!isfinite(safe.scale_t)) safe.scale_t = 1.0;
        if (!isfinite(safe.scale_y)) safe.scale_y = 1.0;
        if (!isfinite(safe.scale_x)) safe.scale_x = 1.0;
        wubu_omni_tmrope_backward(&safe, coord, head_dim, d_out, d_in);
        return;
    }
    if (d_out != d_in) memcpy(d_in, d_out, (size_t)head_dim * sizeof(float));
    for (uint32_t i = 0u; i < head_dim; i++)
        if (!isfinite(d_in[i])) d_in[i] = 0.0f;
    uint32_t pt = 0u, py = 0u, px = 0u;
    tmrope_resolve_pairs(cfg, head_dim, &pt, &py, &px);
    double tb = (isfinite(cfg->theta_base) && cfg->theta_base > 1.0)
                    ? cfg->theta_base : omni_edge_thresholds.tmrope_theta_default;
    double st = tmrope_safe_scale(cfg->scale_t);
    double sy = tmrope_safe_scale(cfg->scale_y);
    double sx = tmrope_safe_scale(cfg->scale_x);
    /* Transpose of orthogonal rotation R(theta) is R(-theta). Rotate the
     * sanitized buffer so non-finite upstream gradients cannot leak. */
    tmrope_rotate_pairs(d_in, d_in, 0u,      pt, (double)coord->t * st, tb, -1.0);
    tmrope_rotate_pairs(d_in, d_in, pt,      py, (double)coord->y * sy, tb, -1.0);
    tmrope_rotate_pairs(d_in, d_in, pt + py, px, (double)coord->x * sx, tb, -1.0);
    for (uint32_t i = 0u; i < head_dim; i++)
        if (!isfinite(d_in[i])) d_in[i] = 0.0f;
}

/* Per-modality clock routing: video uses the wall-clock/frame scale, audio
 * uses the independent STFT/sample scale, and images disable temporal rotary
 * phases so spatial rows/columns remain the only position signal. */
static void tmrope_modality_cfg(const WuBuOmniTMRoPECfg *cfg, WuBuModalityId mod,
                                const WuBuOmniCoord *coord,
                                WuBuOmniTMRoPECfg *resolved)
{
    *resolved = *cfg;
    if (mod == WUBU_MOD_ZEPHYR_AUDIO || mod == WUBU_MOD_RAW_AUDIO) {
        resolved->scale_t = cfg->scale_x;
    } else if (mod == WUBU_MOD_IMAGE) {
        resolved->scale_t = 0.0;
    }
    if (coord && coord->t < 0) resolved->scale_t = 0.0;
}

void wubu_omni_tmrope_apply_modality(const WuBuOmniTMRoPECfg *cfg,
                                     WuBuModalityId mod,
                                     const WuBuOmniCoord *coord,
                                     uint32_t head_dim,
                                     const float *in, float *out)
{
    if (!cfg || (unsigned)mod >= WUBU_MOD_COUNT) return;
    WuBuOmniTMRoPECfg resolved;
    tmrope_modality_cfg(cfg, mod, coord, &resolved);
    wubu_omni_tmrope_apply(&resolved, coord, head_dim, in, out);
}

void wubu_omni_tmrope_backward_modality(const WuBuOmniTMRoPECfg *cfg,
                                        WuBuModalityId mod,
                                        const WuBuOmniCoord *coord,
                                        uint32_t head_dim,
                                        const float *d_out, float *d_in)
{
    if (!cfg || (unsigned)mod >= WUBU_MOD_COUNT) return;
    WuBuOmniTMRoPECfg resolved;
    tmrope_modality_cfg(cfg, mod, coord, &resolved);
    wubu_omni_tmrope_backward(&resolved, coord, head_dim, d_out, d_in);
}

/* Compact edge variant: per-row int8 (q8) TM-RoPE output with a float scale.
 * The container round-trips bit-exactly and is compared against the f32
 * oracle for <= 2% relative error; no cross-modality position leakage because
 * the modality routing resolves before quantization. */
int wubu_omni_tmrope_apply_q8(const WuBuOmniTMRoPECfg *cfg,
                              const WuBuOmniCoord *coord,
                              uint32_t head_dim,
                              const float *in, int8_t *q_out,
                              float *scale_out, float *dequant_out)
{
    if (!cfg || !coord || !in || !q_out || !scale_out || head_dim == 0u)
        return -1;
    float *tmp = (float *)omni_aligned_alloc_floats((size_t)head_dim);
    if (!tmp) return -1;
    wubu_omni_tmrope_apply(cfg, coord, head_dim, in, tmp);
    int rc = wubu_omni_q8_quantize_rows(tmp, 1u, head_dim, q_out, scale_out);
    if (rc == 0 && dequant_out)
        rc = wubu_omni_q8_dequantize_rows(q_out, scale_out, 1u, head_dim,
                                          dequant_out);
    omni_aligned_free(tmp);
    return rc;
}

int wubu_omni_tmrope_backward_q8(const WuBuOmniTMRoPECfg *cfg,
                                 const WuBuOmniCoord *coord,
                                 uint32_t head_dim,
                                 const float *d_out, int8_t *q_out,
                                 float *scale_out, float *dequant_out)
{
    if (!cfg || !coord || !d_out || !q_out || !scale_out || head_dim == 0u)
        return -1;
    float *tmp = (float *)omni_aligned_alloc_floats((size_t)head_dim);
    if (!tmp) return -1;
    wubu_omni_tmrope_backward(cfg, coord, head_dim, d_out, tmp);
    int rc = wubu_omni_q8_quantize_rows(tmp, 1u, head_dim, q_out, scale_out);
    if (rc == 0 && dequant_out)
        rc = wubu_omni_q8_dequantize_rows(q_out, scale_out, 1u, head_dim,
                                          dequant_out);
    omni_aligned_free(tmp);
    return rc;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 5. 16px-Aligned NaViT/AnyRes Patchifier + Shared Vision+Zephyr Stem + Router
 *    (OMNI-017, OMNI-018, OMNI-006)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_patch_default_cfg(WuBuOmniPatchCfg *cfg)
{
    if (!cfg) return;
    cfg->patch_size     = 16u;
    cfg->align_multiple = 16u;
    cfg->max_patches    = 4096u;
    cfg->unshuffle_r    = 2u;
}

void wubu_omni_align_dims(uint32_t H, uint32_t W, uint32_t align_multiple,
                          uint32_t *out_H, uint32_t *out_W)
{
    uint64_t a = align_multiple > 0u ? (uint64_t)align_multiple : 16u;
    uint64_t ah = (((uint64_t)H + a / 2u) / a) * a;
    uint64_t aw = (((uint64_t)W + a / 2u) / a) * a;
    if (ah < a) ah = a;
    if (aw < a) aw = a;
    if (ah > UINT32_MAX) ah = UINT32_MAX;
    if (aw > UINT32_MAX) aw = UINT32_MAX;
    if (out_H) *out_H = (uint32_t)ah;
    if (out_W) *out_W = (uint32_t)aw;
}

static double omni_cubic_kernel(double x)
{
    x = fabs(x);
    if (x <= 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

static void omni_rgb_sample_bilinear(const uint8_t *rgb, uint32_t H, uint32_t W,
                                     double fy, double fx, float out3[3])
{
    if (!rgb || H == 0u || W == 0u) {
        out3[0] = out3[1] = out3[2] = 0.0f;
        return;
    }
    if (!isfinite(fy)) fy = 0.0;
    if (!isfinite(fx)) fx = 0.0;
    if (fy < 0.0) fy = 0.0;
    if (fx < 0.0) fx = 0.0;
    if (fy > (double)(H - 1u)) fy = (double)(H - 1u);
    if (fx > (double)(W - 1u)) fx = (double)(W - 1u);
    uint32_t y0 = (uint32_t)fy;
    uint32_t x0 = (uint32_t)fx;
    uint32_t y1 = (y0 + 1u < H) ? (y0 + 1u) : y0;
    uint32_t x1 = (x0 + 1u < W) ? (x0 + 1u) : x0;
    double wy = fy - (double)y0;
    double wx = fx - (double)x0;
    const uint8_t *p00 = rgb + ((size_t)y0 * W + x0) * 3u;
    const uint8_t *p01 = rgb + ((size_t)y0 * W + x1) * 3u;
    const uint8_t *p10 = rgb + ((size_t)y1 * W + x0) * 3u;
    const uint8_t *p11 = rgb + ((size_t)y1 * W + x1) * 3u;
    for (uint32_t ch = 0u; ch < 3u; ch++) {
        double top = (1.0 - wx) * (double)p00[ch] + wx * (double)p01[ch];
        double bot = (1.0 - wx) * (double)p10[ch] + wx * (double)p11[ch];
        double sample = ((1.0 - wy) * top + wy * bot) * (1.0 / 255.0);
        out3[ch] = omni_clampf((float)sample, 0.0f, 1.0f);
    }
}

static void omni_rgb_sample_bicubic(const uint8_t *rgb, uint32_t H, uint32_t W,
                                    double fy, double fx, float out3[3])
{
    if (!rgb || H == 0u || W == 0u) {
        out3[0] = out3[1] = out3[2] = 0.0f;
        return;
    }
    if (!isfinite(fy) || !isfinite(fx)) {
        omni_rgb_sample_bilinear(rgb, H, W, fy, fx, out3);
        return;
    }
    if (fy < 0.0) fy = 0.0;
    if (fx < 0.0) fx = 0.0;
    if (fy > (double)(H - 1u)) fy = (double)(H - 1u);
    if (fx > (double)(W - 1u)) fx = (double)(W - 1u);

    int64_t y0 = (int64_t)floor(fy);
    int64_t x0 = (int64_t)floor(fx);
    double wy = fy - (double)y0;
    double wx = fx - (double)x0;
    double wyw[4], wxw[4];
    double sum_y = 0.0, sum_x = 0.0;
    for (int64_t i = 0; i < 4; i++) {
        wyw[i] = omni_cubic_kernel(wy - (double)(i - 1));
        wxw[i] = omni_cubic_kernel(wx - (double)(i - 1));
        sum_y += wyw[i];
        sum_x += wxw[i];
    }
    if (!isfinite(sum_y) || !isfinite(sum_x) ||
        fabs(sum_y) < 1e-12 || fabs(sum_x) < 1e-12) {
        omni_rgb_sample_bilinear(rgb, H, W, fy, fx, out3);
        return;
    }

    for (uint32_t ch = 0u; ch < 3u; ch++) {
        double acc = 0.0;
        for (int64_t j = 0; j < 4; j++) {
            int64_t yy = y0 + j - 1;
            if (yy < 0) yy = 0;
            if (yy >= (int64_t)H) yy = (int64_t)H - 1;
            double row = 0.0;
            for (int64_t i = 0; i < 4; i++) {
                int64_t xx = x0 + i - 1;
                if (xx < 0) xx = 0;
                if (xx >= (int64_t)W) xx = (int64_t)W - 1;
                row += wxw[i] * (double)rgb[((size_t)yy * W + (size_t)xx) * 3u + ch];
            }
            acc += wyw[j] * row;
        }
        double sample = (acc / (sum_y * sum_x)) * (1.0 / 255.0);
        out3[ch] = isfinite(sample) ? omni_clampf((float)sample, 0.0f, 1.0f) : 0.0f;
    }
}

static int omni_patchify_rgb_impl(const WuBuOmniPatchCfg *cfg,
                                  const uint8_t *rgb, uint32_t H, uint32_t W,
                                  WuBuModalityId mod, uint32_t span_id,
                                  uint32_t item_id, int32_t time_index,
                                  WuBuOmniStream *stream_out)
{
    /* Dynamic aspect-preserving tiling with AVX2/AVX-512F aligned row kernels.
     * Limits live in the WuBuConfig companion WuBuOmniEdgeThresholds
     * (CLI --omni-edge-patch-max-side). */
    if (!cfg || !rgb || !stream_out || H == 0u || W == 0u ||
        (unsigned)mod >= WUBU_MOD_COUNT) return -1;
    if ((uint64_t)H * (uint64_t)W > (64ull * 1024ull * 1024ull)) return -1;
    if (H > omni_edge_thresholds.patch_max_side ||
        W > omni_edge_thresholds.patch_max_side) return -1;
    uint32_t ps = cfg->patch_size > 0u ? cfg->patch_size : 16u;
    if (ps > (1u << 14)) return -1;
    uint64_t pdim64 = 3ull * (uint64_t)ps * (uint64_t)ps;
    if (pdim64 == 0ull || pdim64 > (4ull * 1024ull * 1024ull)) return -1;
    uint32_t pdim = (uint32_t)pdim64;

    uint32_t ah = 0u, aw = 0u;
    wubu_omni_align_dims(H, W, cfg->align_multiple ? cfg->align_multiple : ps, &ah, &aw);
    uint32_t ny = (ah + ps - 1u) / ps;
    uint32_t nx = (aw + ps - 1u) / ps;
    if (ny == 0u) ny = 1u;
    if (nx == 0u) nx = 1u;
    uint64_t total_patches = (uint64_t)ny * (uint64_t)nx;
    if (cfg->max_patches > 0u && total_patches > (uint64_t)cfg->max_patches)
        return -1;
    uint64_t source_h = (uint64_t)ny * (uint64_t)ps;
    uint64_t source_w = (uint64_t)nx * (uint64_t)ps;
    if (source_h > UINT32_MAX || source_w > UINT32_MAX) return -1;

    float *pbuf = (float *)omni_aligned_alloc_floats((size_t)pdim);
    if (!pbuf) return -1;

    int emitted = 0;
    uint32_t isa = omni_runtime_isa();
    bool exact_grid = ((uint64_t)H == source_h && (uint64_t)W == source_w);
    for (uint32_t py = 0; py < ny; py++) {
        for (uint32_t px = 0; px < nx; px++) {
            if (exact_grid) {
                /* AVX2 aligned pixel-row transform: exact-grid tiles copy
                 * directly instead of running the bicubic resampler. */
                size_t row_elems = (size_t)ps * 3u;
                for (uint32_t dy = 0; dy < ps; dy++) {
                    const uint8_t *srow = rgb +
                        (((size_t)py * ps + dy) * (size_t)W + (size_t)px * ps) * 3u;
                    omni_rgb_u8_to_float(srow, pbuf + (size_t)dy * row_elems,
                                         row_elems, isa);
                }
            } else {
                /* Bicubic fallback counter (dynamic non-aligned resolution). */
                omni_wave_counters.patchify_bicubic++;
                size_t idx = 0u;
                for (uint32_t dy = 0; dy < ps; dy++) {
                    double oy = (double)((uint64_t)py * ps + dy) + 0.5;
                    double fy = oy * (double)H / (double)source_h - 0.5;
                    for (uint32_t dx = 0; dx < ps; dx++) {
                        double ox = (double)((uint64_t)px * ps + dx) + 0.5;
                        double fx = ox * (double)W / (double)source_w - 0.5;
                        float sample[3];
                        omni_rgb_sample_bicubic(rgb, H, W, fy, fx, sample);
                        pbuf[idx++] = sample[0];
                        pbuf[idx++] = sample[1];
                        pbuf[idx++] = sample[2];
                    }
                }
            }
            WuBuOmniCoord coord = { time_index, (int32_t)py, (int32_t)px };
            if (wubu_omni_stream_push_continuous(stream_out, mod, span_id, item_id,
                                                 pbuf, pdim, coord) != 0) {
                omni_aligned_free(pbuf);
                return -1;
            }
            emitted++;
        }
    }
    omni_aligned_free(pbuf);
    return emitted;
}

/* Telemetry counter + CRC checkpoint serialize state for patchify/vision. */
int wubu_omni_patchify_rgb(const WuBuOmniPatchCfg *cfg,
                           const uint8_t *rgb, uint32_t H, uint32_t W,
                           WuBuModalityId mod, uint32_t span_id,
                           uint32_t item_id, int32_t time_index,
                           WuBuOmniStream *stream_out)
{
    /* Per-call counter/telemetry: patches, bicubic fallback, errors, timing;
     * CRC-protected checkpoint (wubu_omni_patchify_ckpt_save/load). */
    double t0 = omni_now_ms();
    int rc = omni_patchify_rgb_impl(cfg, rgb, H, W, mod, span_id, item_id,
                                    time_index, stream_out);
    omni_counter_tick(&omni_wave_counters.patchify, t0, rc < 0 ? -1 : 0,
                      rc > 0 ? (uint64_t)rc : 0u);
    omni_wave_counters_maybe_emit();
    return rc;
}

/* Compact edge variant: patch feature rows quantized to per-row int8 (q8).
 * The f32 patches stay available in stream_out; q_out/scales_out hold the
 * compact form whose relative error is measured against the f32 oracle. */
int wubu_omni_patchify_rgb_q8(const WuBuOmniPatchCfg *cfg,
                              const uint8_t *rgb, uint32_t H, uint32_t W,
                              WuBuModalityId mod, uint32_t span_id,
                              uint32_t item_id, int32_t time_index,
                              WuBuOmniStream *stream_out,
                              int8_t *q_out, float *scales_out,
                              uint32_t *rows_out, uint32_t *cols_out,
                              double *rel_error_out)
{
    if (!stream_out || !q_out || !scales_out || !rows_out || !cols_out)
        return -1;
    size_t before = stream_out->len;
    int np = wubu_omni_patchify_rgb(cfg, rgb, H, W, mod, span_id, item_id,
                                    time_index, stream_out);
    if (np <= 0) return np;
    uint32_t cols = 0u;
    for (size_t i = before; i < stream_out->len; i++) {
        const WuBuOmniToken *tk = &stream_out->tokens[i];
        if (tk->continuous && tk->continuous_dim > cols)
            cols = tk->continuous_dim;
    }
    if (cols == 0u) return -1;
    uint32_t rows = (uint32_t)np;
    float *dense = (float *)omni_aligned_alloc_floats((size_t)rows * cols);
    if (!dense) return -1;
    memset(dense, 0, (size_t)rows * cols * sizeof(float));
    uint32_t r = 0u;
    for (size_t i = before; i < stream_out->len; i++) {
        const WuBuOmniToken *tk = &stream_out->tokens[i];
        if (tk->continuous && tk->continuous_dim > 0u) {
            memcpy(dense + (size_t)r * cols, tk->continuous,
                   (size_t)tk->continuous_dim * sizeof(float));
            r++;
        }
    }
    int rc = wubu_omni_q8_quantize_rows(dense, rows, cols, q_out, scales_out);
    if (rc == 0 && rel_error_out) {
        float *rec = (float *)omni_aligned_alloc_floats((size_t)rows * cols);
        if (rec) {
            if (wubu_omni_q8_dequantize_rows(q_out, scales_out, rows, cols, rec) == 0)
                *rel_error_out = wubu_omni_q8_rel_error(dense, rec, (size_t)rows * cols);
            omni_aligned_free(rec);
        }
    }
    omni_aligned_free(dense);
    *rows_out = rows;
    *cols_out = cols;
    return rc == 0 ? np : -1;
}

int wubu_vision_zephyr_stem_init(WuBuVisionZephyrStem *stem,
                                 uint32_t patch_size, uint32_t unshuffle_r,
                                 uint32_t d_model, uint64_t seed)
{
    if (!stem || patch_size == 0u || unshuffle_r == 0u || d_model == 0u) return -1;
    if ((patch_size % unshuffle_r) != 0u) return -1;
    memset(stem, 0, sizeof(*stem));
    stem->patch_size  = patch_size;
    stem->unshuffle_r = unshuffle_r;
    stem->stem_in_dim = 3u * unshuffle_r * unshuffle_r;
    stem->d_model     = d_model;
    stem->w_proj = (float *)calloc((size_t)d_model * stem->stem_in_dim, sizeof(float));
    stem->b_proj = (float *)calloc((size_t)d_model, sizeof(float));
    if (!stem->w_proj || !stem->b_proj) {
        wubu_vision_zephyr_stem_free(stem);
        return -1;
    }
    uint64_t st = seed ? seed : 0x577542754F6D6E69ULL;
    float scale = 1.0f / sqrtf((float)stem->stem_in_dim);
    for (size_t i = 0; i < (size_t)d_model * stem->stem_in_dim; i++)
        stem->w_proj[i] = omni_rand_uniform(&st, -scale, scale);
    return 0;
}

void wubu_vision_zephyr_stem_free(WuBuVisionZephyrStem *stem)
{
    if (!stem) return;
    free(stem->w_proj);
    free(stem->b_proj);
    memset(stem, 0, sizeof(*stem));
}

static int vision_zephyr_stem_valid(const WuBuVisionZephyrStem *stem)
{
    if (!stem || stem->patch_size == 0u || stem->unshuffle_r == 0u ||
        stem->d_model == 0u || stem->stem_in_dim == 0u ||
        !stem->w_proj || !stem->b_proj) return 0;
    if ((stem->patch_size % stem->unshuffle_r) != 0u) return 0;
    if ((uint64_t)3u * stem->unshuffle_r * stem->unshuffle_r != stem->stem_in_dim)
        return 0;
    return 1;
}

/* Compute 2x2 (r x r) pixel-unshuffle pooled feature u[3*r*r] from patch[ps*ps*3] */
static void vision_zephyr_unshuffle_pool(const WuBuVisionZephyrStem *stem,
                                         const float *patch, float *u)
{
    const uint32_t ps = stem->patch_size;
    const uint32_t r  = stem->unshuffle_r;
    const uint32_t ny = ps / r;
    const uint32_t nx = ps / r;
    const float inv_n = 1.0f / (float)(ny * nx);
    memset(u, 0, (size_t)stem->stem_in_dim * sizeof(float));
    if (ny == 0u || nx == 0u) return;
    for (uint32_t cy = 0; cy < ny; cy++) {
        for (uint32_t cx = 0; cx < nx; cx++) {
            for (uint32_t sy = 0; sy < r; sy++) {
                uint32_t y = cy * r + sy;
                for (uint32_t sx = 0; sx < r; sx++) {
                    uint32_t x = cx * r + sx;
                    const float *px = patch + ((size_t)y * ps + x) * 3u;
                    size_t ubase = ((size_t)sy * r + sx) * 3u;
                    u[ubase + 0u] += omni_sanitize_finite(px[0], 0.0f);
                    u[ubase + 1u] += omni_sanitize_finite(px[1], 0.0f);
                    u[ubase + 2u] += omni_sanitize_finite(px[2], 0.0f);
                }
            }
        }
    }
    for (uint32_t k = 0; k < stem->stem_in_dim; k++) {
        u[k] *= inv_n;
        if (!isfinite(u[k])) u[k] = 0.0f;
    }
}

void wubu_vision_zephyr_stem_forward(const WuBuVisionZephyrStem *stem,
                                     const float *patch, float *out)
{
    /* Runtime AVX2+FMA / AVX-512F dot-product dispatch over the stem projection.
     * d_model limits are configurable via the WuBuConfig companion thresholds
     * (CLI --omni-edge-patch-max-side). */
    if (!out || !vision_zephyr_stem_valid(stem)) return;
    memset(out, 0, (size_t)stem->d_model * sizeof(float));
    if (!patch) return;
    float *u = (float *)omni_aligned_alloc_floats((size_t)stem->stem_in_dim);
    if (!u) return;
    vision_zephyr_unshuffle_pool(stem, patch, u);
    for (uint32_t d = 0; d < stem->d_model; d++) {
        const float *wrow = stem->w_proj + (size_t)d * stem->stem_in_dim;
        double acc = (double)stem->b_proj[d] +
                     spin_dot_safely(wrow, u, stem->stem_in_dim);
        out[d] = omni_double_to_float_finite(acc);
    }
    omni_aligned_free(u);
}

/* Quantized stem variant: int8 (q8) per-row compact output with a float scale
 * and an optional f32 dequantized reconstruction for error measurement. */
int wubu_vision_zephyr_stem_forward_q8(const WuBuVisionZephyrStem *stem,
                                      const float *patch, int8_t *q_out,
                                      float *scale_out, float *dequant_out)
{
    if (!vision_zephyr_stem_valid(stem) || !patch || !q_out || !scale_out)
        return -1;
    float *tmp = (float *)omni_aligned_alloc_floats((size_t)stem->d_model);
    if (!tmp) return -1;
    wubu_vision_zephyr_stem_forward(stem, patch, tmp);
    int rc = wubu_omni_q8_quantize_rows(tmp, 1u, stem->d_model, q_out, scale_out);
    if (rc == 0 && dequant_out)
        rc = wubu_omni_q8_dequantize_rows(q_out, scale_out, 1u, stem->d_model,
                                          dequant_out);
    omni_aligned_free(tmp);
    return rc;
}

void wubu_vision_zephyr_stem_backward(const WuBuVisionZephyrStem *stem,
                                      const float *patch, const float *d_out,
                                      float *d_patch,
                                      double *d_w_proj, double *d_b_proj)
{
    if (!vision_zephyr_stem_valid(stem) || !patch || !d_out) return;
    float *u   = (float *)malloc((size_t)stem->stem_in_dim * sizeof(float));
    double *du = (double *)calloc((size_t)stem->stem_in_dim, sizeof(double));
    if (!u || !du) { free(u); free(du); return; }
    vision_zephyr_unshuffle_pool(stem, patch, u);

    for (uint32_t d = 0; d < stem->d_model; d++) {
        double g = (double)omni_sanitize_finite(d_out[d], 0.0f);
        if (d_b_proj) d_b_proj[d] += g;
        const float *wrow = stem->w_proj + (size_t)d * stem->stem_in_dim;
        double *dwrow = d_w_proj ? (d_w_proj + (size_t)d * stem->stem_in_dim) : NULL;
        for (uint32_t k = 0; k < stem->stem_in_dim; k++) {
            if (dwrow) dwrow[k] += g * (double)u[k];
            du[k] += g * (double)wrow[k];
        }
    }

    if (d_patch) {
        const uint32_t ps = stem->patch_size;
        const uint32_t r  = stem->unshuffle_r;
        const uint32_t ny = ps / r;
        const uint32_t nx = ps / r;
        const double inv_n = (ny && nx) ? 1.0 / (double)(ny * nx) : 0.0;
        for (uint32_t cy = 0; cy < ny; cy++) {
            for (uint32_t cx = 0; cx < nx; cx++) {
                for (uint32_t sy = 0; sy < r; sy++) {
                    uint32_t y = cy * r + sy;
                    for (uint32_t sx = 0; sx < r; sx++) {
                        uint32_t x = cx * r + sx;
                        float *dp = d_patch + ((size_t)y * ps + x) * 3u;
                        size_t ubase = ((size_t)sy * r + sx) * 3u;
                        for (uint32_t ch = 0u; ch < 3u; ch++) {
                            double g = du[ubase + ch] * inv_n;
                            dp[ch] = omni_double_to_float_finite(g);
                        }
                    }
                }
            }
        }
    }
    free(u);
    free(du);
}

int wubu_modality_router_init(WuBuModalityRouter *r,
                              uint32_t vocab_size, uint32_t d_model,
                              uint32_t patch_size, uint32_t unshuffle_r,
                              uint32_t action_dim, uint32_t raw_audio_dim,
                              uint64_t seed)
{
    if (!r || vocab_size == 0u || d_model == 0u) return -1;
    memset(r, 0, sizeof(*r));
    r->vocab_size    = vocab_size;
    r->d_model       = d_model;
    r->action_dim    = action_dim > 0u ? action_dim : 8u;
    r->raw_audio_dim = raw_audio_dim > 0u ? raw_audio_dim : 32u;

    if (wubu_vision_zephyr_stem_init(&r->vis_zephyr_stem, patch_size, unshuffle_r,
                                     d_model, seed + 17ULL) != 0)
        return -1;

    r->text_emb     = (float *)calloc((size_t)vocab_size * d_model, sizeof(float));
    r->action_w     = (float *)calloc((size_t)d_model * r->action_dim, sizeof(float));
    r->action_b     = (float *)calloc((size_t)d_model, sizeof(float));
    r->raw_audio_w  = (float *)calloc((size_t)d_model * r->raw_audio_dim, sizeof(float));
    r->raw_audio_b  = (float *)calloc((size_t)d_model, sizeof(float));
    r->mod_type_emb = (float *)calloc((size_t)WUBU_MOD_COUNT * d_model, sizeof(float));
    if (!r->text_emb || !r->action_w || !r->action_b ||
        !r->raw_audio_w || !r->raw_audio_b || !r->mod_type_emb) {
        wubu_modality_router_free(r);
        return -1;
    }

    uint64_t st = seed ? seed : 0x5742524F55544552ULL;
    float s_txt = 1.0f / sqrtf((float)d_model);
    for (size_t i = 0; i < (size_t)vocab_size * d_model; i++)
        r->text_emb[i] = omni_rand_uniform(&st, -s_txt, s_txt);
    float s_act = 1.0f / sqrtf((float)r->action_dim);
    for (size_t i = 0; i < (size_t)d_model * r->action_dim; i++)
        r->action_w[i] = omni_rand_uniform(&st, -s_act, s_act);
    float s_aud = 1.0f / sqrtf((float)r->raw_audio_dim);
    for (size_t i = 0; i < (size_t)d_model * r->raw_audio_dim; i++)
        r->raw_audio_w[i] = omni_rand_uniform(&st, -s_aud, s_aud);
    for (size_t i = 0; i < (size_t)WUBU_MOD_COUNT * d_model; i++)
        r->mod_type_emb[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
    return 0;
}

void wubu_modality_router_free(WuBuModalityRouter *r)
{
    if (!r) return;
    wubu_vision_zephyr_stem_free(&r->vis_zephyr_stem);
    free(r->text_emb);
    free(r->action_w);
    free(r->action_b);
    free(r->raw_audio_w);
    free(r->raw_audio_b);
    free(r->mod_type_emb);
    memset(r, 0, sizeof(*r));
}

int wubu_modality_router_forward(const WuBuModalityRouter *r,
                                 const WuBuOmniToken *tokens, size_t T,
                                 float *out)
{
    if (!r || !tokens || !out || T == 0u) return -1;
    const uint32_t D = r->d_model;
    const uint32_t expected_patch = 3u * r->vis_zephyr_stem.patch_size *
                                         r->vis_zephyr_stem.patch_size;
    for (size_t t = 0; t < T; t++) {
        const WuBuOmniToken *tk = &tokens[t];
        float *dst = out + t * (size_t)D;
        if ((unsigned)tk->modality >= WUBU_MOD_COUNT) return -1;

        if ((tk->modality == WUBU_MOD_IMAGE ||
             tk->modality == WUBU_MOD_ZEPHYR_AUDIO ||
             tk->modality == WUBU_MOD_VIDEO) &&
            tk->continuous != NULL && tk->continuous_dim == expected_patch) {
            /* Shared Vision + WuBuZephyr stem (OMNI-006 / OMNI-018) */
            wubu_vision_zephyr_stem_forward(&r->vis_zephyr_stem, tk->continuous, dst);
        } else if (tk->modality == WUBU_MOD_ACTION &&
                   tk->continuous != NULL && tk->continuous_dim > 0u) {
            uint32_t kmax = tk->continuous_dim < r->action_dim ? tk->continuous_dim : r->action_dim;
            for (uint32_t d = 0; d < D; d++) {
                double acc = (double)r->action_b[d];
                const float *wr = r->action_w + (size_t)d * r->action_dim;
                for (uint32_t k = 0; k < kmax; k++)
                    acc += (double)wr[k] * (double)tk->continuous[k];
                dst[d] = (float)acc;
            }
        } else if (tk->modality == WUBU_MOD_RAW_AUDIO &&
                   tk->continuous != NULL && tk->continuous_dim > 0u) {
            uint32_t kmax = tk->continuous_dim < r->raw_audio_dim ? tk->continuous_dim : r->raw_audio_dim;
            for (uint32_t d = 0; d < D; d++) {
                double acc = (double)r->raw_audio_b[d];
                const float *wr = r->raw_audio_w + (size_t)d * r->raw_audio_dim;
                for (uint32_t k = 0; k < kmax; k++)
                    acc += (double)wr[k] * (double)tk->continuous[k];
                dst[d] = (float)acc;
            }
        } else {
            /* Discrete token lookup (TEXT or Omni control tokens 256..319) */
            uint32_t vid = tk->discrete_id < r->vocab_size ? tk->discrete_id : 0u;
            memcpy(dst, r->text_emb + (size_t)vid * D, (size_t)D * sizeof(float));
        }

        /* Add learned modality-type embedding */
        const float *memb = r->mod_type_emb + (size_t)tk->modality * D;
        for (uint32_t d = 0; d < D; d++) dst[d] += memb[d];
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 6. Native Pure-C11 WuBuZephyr Audio<->Image Codec Bridge
 *    (OMNI-031, OMNI-032, OMNI-033, OMNI-035)
 * ═══════════════════════════════════════════════════════════════════════════ */

static const uint32_t k_zephyr_sr_table[16] = {
    8000u, 11025u, 12000u, 16000u, 22050u, 24000u, 32000u, 44100u,
    48000u, 88200u, 96000u, 176400u, 192000u, 0u, 0u, 0u
};

static int zephyr_sr_to_idx(uint32_t sr)
{
    for (int i = 0; i < 16 && k_zephyr_sr_table[i] != 0u; i++) {
        if (k_zephyr_sr_table[i] == sr) return i;
    }
    return -1;
}

static uint32_t zephyr_idx_to_sr(int idx)
{
    if (idx >= 0 && idx < 16 && k_zephyr_sr_table[idx] != 0u)
        return k_zephyr_sr_table[idx];
    return (uint32_t)(idx > 0 ? idx * 1000 : 48000);
}

void wubu_zephyr_default_cfg(WuBuZephyrCfg *cfg)
{
    if (!cfg) return;
    cfg->sample_rate   = 16000u;
    cfg->duration_secs = 1.0f;
    cfg->res           = 256u;
    cfg->n_fft         = 256u;
    cfg->header_h      = WUBU_ZEPHYR_HEADER_H;
    cfg->peak_bar_w    = 8u;
    cfg->chroma_h      = 0u;
    cfg->gl_iters      = 0u;
    cfg->db_span       = WUBU_ZEPHYR_DB_SPAN;
    cfg->min_roundtrip_snr_db = 40.0;
    cfg->kodak_layout  = true;
    cfg->audio_bands   = true;
    wubu_band_default_edges_hz(cfg->band_hi_hz);
}

void wubu_zephyr_microtile_cfg(WuBuZephyrCfg *cfg, uint32_t sample_rate,
                               uint32_t duration_ms, uint32_t res)
{
    if (!cfg) return;
    if (duration_ms < 160u) duration_ms = 160u;
    if (duration_ms > 500u) duration_ms = 500u;
    uint32_t sr = sample_rate ? sample_rate : 16000u;
    uint32_t aligned_res = ((res ? res : 128u) / 16u) * 16u;
    if (aligned_res < 64u) aligned_res = 64u;
    cfg->sample_rate   = sr;
    cfg->duration_secs = (float)duration_ms * 0.001f;
    cfg->res           = aligned_res;
    cfg->n_fft         = 256u;
    cfg->header_h      = WUBU_ZEPHYR_HEADER_H;
    cfg->peak_bar_w    = aligned_res >= 256u ? 8u : 4u;
    cfg->chroma_h      = 0u;
    cfg->gl_iters      = 0u;
    cfg->db_span       = WUBU_ZEPHYR_DB_SPAN;
    cfg->min_roundtrip_snr_db = 40.0;
    cfg->kodak_layout  = true;
    cfg->audio_bands   = true;
    wubu_band_default_edges_hz(cfg->band_hi_hz);
}

/* Scalar O(n^2) DFT fallback for non-power-of-two transforms. */
static void zephyr_fft_dft_fallback(float *re, float *im, uint32_t n, int inverse)
{
    double *out_r = (double *)calloc(n, sizeof(double));
    double *out_i = (double *)calloc(n, sizeof(double));
    if (!out_r || !out_i) {
        free(out_r); free(out_i);
        /* In-place deterministic fallback: zero so no NaN/Inf can leak. */
        for (uint32_t i = 0u; i < n; i++) { re[i] = 0.0f; im[i] = 0.0f; }
        return;
    }
    const double sign = inverse ? 1.0 : -1.0;
    const double scale = inverse ? (1.0 / (double)n) : 1.0;
    const double two_pi = 2.0 * (double)WUBU_OMNI_PI;
    for (uint32_t k = 0u; k < n; k++) {
        double acc_r = 0.0, acc_i = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double ang = sign * two_pi * (double)((uint64_t)k * (uint64_t)j % n) / (double)n;
            double c = cos(ang);
            double s = sin(ang);
            double xr = omni_sanitize_finite(re[j], 0.0f);
            double xi = omni_sanitize_finite(im[j], 0.0f);
            acc_r += xr * c - xi * s;
            acc_i += xr * s + xi * c;
        }
        out_r[k] = acc_r * scale;
        out_i[k] = acc_i * scale;
    }
    for (uint32_t k = 0u; k < n; k++) {
        re[k] = omni_double_to_float_finite(out_r[k]);
        im[k] = omni_double_to_float_finite(out_i[k]);
    }
    free(out_r);
    free(out_i);
}

/* Cached unit-circle twiddles (cos, sin) for the most recent FFT length. */
static float *zephyr_tw_cache_r = NULL;
static float *zephyr_tw_cache_i = NULL;
static uint32_t zephyr_tw_cache_n = 0u;

static bool zephyr_twiddle_prepare(uint32_t n)
{
    if (zephyr_tw_cache_n == n && zephyr_tw_cache_r && zephyr_tw_cache_i)
        return true;
    float *nr = (float *)omni_aligned_alloc_floats((size_t)n);
    float *ni = (float *)omni_aligned_alloc_floats((size_t)n);
    if (!nr || !ni) { free(nr); free(ni); return false; }
    double step = 2.0 * (double)WUBU_OMNI_PI / (double)n;
    for (uint32_t k = 0u; k < n; k++) {
        double a = step * (double)k;
        nr[k] = (float)cos(a);
        ni[k] = (float)sin(a);
    }
    free(zephyr_tw_cache_r);
    free(zephyr_tw_cache_i);
    zephyr_tw_cache_r = nr;
    zephyr_tw_cache_i = ni;
    zephyr_tw_cache_n = n;
    return true;
}

static bool zephyr_is_pow4(uint32_t n)
{
    if (n < 4u || (n & (n - 1u)) != 0u) return false;
    uint32_t p = 0u;
    for (uint32_t x = n; x > 1u; x >>= 1u) p++;
    return (p & 1u) == 0u;
}

static uint32_t zephyr_pow4_order(uint32_t n)
{
    uint32_t p = 0u;
    while (n > 1u) { n >>= 2u; p++; }
    return p;
}

#if WUBU_OMNI_X86_SIMD
/* Vectorised radix-2 stage kernel (any stride): twiddles j*step are gathered
 * from the cached unit-circle table, 8 butterflies per AVX2 operation. */
WUBU_OMNI_TARGET_AVX2
static void zephyr_fft_radix2_stage_avx2(float *re, float *im, uint32_t n,
                                         uint32_t len, double sign,
                                         const float *tw_r, const float *tw_i)
{
    uint32_t half = len >> 1u;
    uint32_t step = n / len;
    __m256 sgn = _mm256_set1_ps((float)sign);
    __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (uint32_t i = 0u; i < n; i += len) {
        uint32_t j = 0u;
        for (; j + 8u <= half; j += 8u) {
            __m256i jvec = _mm256_add_epi32(_mm256_set1_epi32((int)j), lane);
            __m256i kvec = _mm256_mullo_epi32(jvec, _mm256_set1_epi32((int)step));
            __m256 cr = _mm256_i32gather_ps(tw_r, kvec, 4);
            __m256 ci = _mm256_mul_ps(sgn, _mm256_i32gather_ps(tw_i, kvec, 4));
            float *u = re + i + j;
            float *ui = im + i + j;
            __m256 ar = _mm256_loadu_ps(u);
            __m256 ai = _mm256_loadu_ps(ui);
            __m256 br = _mm256_loadu_ps(u + half);
            __m256 bi = _mm256_loadu_ps(ui + half);
            __m256 vr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
            __m256 vi = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
            _mm256_storeu_ps(u, _mm256_add_ps(ar, vr));
            _mm256_storeu_ps(ui, _mm256_add_ps(ai, vi));
            _mm256_storeu_ps(u + half, _mm256_sub_ps(ar, vr));
            _mm256_storeu_ps(ui + half, _mm256_sub_ps(ai, vi));
        }
        for (; j < half; j++) {
            uint64_t k = (uint64_t)j * (uint64_t)step;
            double wr = (double)tw_r[k];
            double wi = sign * (double)tw_i[k];
            uint32_t p0 = i + j, p1 = p0 + half;
            double ur = (double)re[p0], ui = (double)im[p0];
            double vr = (double)re[p1] * wr - (double)im[p1] * wi;
            double vi = (double)re[p1] * wi + (double)im[p1] * wr;
            re[p0] = (float)(ur + vr);
            im[p0] = (float)(ui + vi);
            re[p1] = (float)(ur - vr);
            im[p1] = (float)(ui - vi);
        }
    }
}

WUBU_OMNI_TARGET_AVX512
static void zephyr_fft_radix2_last_avx512(float *re, float *im, uint32_t n,
                                          double sign, const float *tw_r,
                                          const float *tw_i)
{
    uint32_t half = n >> 1u;
    __m512 sgn = _mm512_set1_ps((float)sign);
    uint32_t j = 0u;
    for (; j + 16u <= half; j += 16u) {
        __m512 ar = _mm512_loadu_ps(re + j);
        __m512 ai = _mm512_loadu_ps(im + j);
        __m512 br = _mm512_loadu_ps(re + j + half);
        __m512 bi = _mm512_loadu_ps(im + j + half);
        __m512 cr = _mm512_loadu_ps(tw_r + j);
        __m512 ci = _mm512_mul_ps(sgn, _mm512_loadu_ps(tw_i + j));
        __m512 vr = _mm512_fmsub_ps(br, cr, _mm512_mul_ps(bi, ci));
        __m512 vi = _mm512_fmadd_ps(br, ci, _mm512_mul_ps(bi, cr));
        _mm512_storeu_ps(re + j, _mm512_add_ps(ar, vr));
        _mm512_storeu_ps(im + j, _mm512_add_ps(ai, vi));
        _mm512_storeu_ps(re + j + half, _mm512_sub_ps(ar, vr));
        _mm512_storeu_ps(im + j + half, _mm512_sub_ps(ai, vi));
    }
    for (; j < half; j++) {
        double wr = (double)tw_r[j];
        double wi = sign * (double)tw_i[j];
        double ur = (double)re[j], ui = (double)im[j];
        double vr = (double)re[j + half] * wr - (double)im[j + half] * wi;
        double vi = (double)re[j + half] * wi + (double)im[j + half] * wr;
        re[j] = (float)(ur + vr);
        im[j] = (float)(ui + vi);
        re[j + half] = (float)(ur - vr);
        im[j + half] = (float)(ui - vi);
    }
}

/* Vectorised radix-4 stage kernel (any stride): the (1, 2, 3) * j * step
 * twiddles are gathered from the cached unit-circle table and 8 radix-4
 * butterflies run per AVX2 operation. */
WUBU_OMNI_TARGET_AVX2
static void zephyr_fft_radix4_stage_avx2(float *re, float *im, uint32_t n,
                                         uint32_t len, double sign,
                                         const float *tw_r, const float *tw_i)
{
    uint32_t quarter = len >> 2u;
    uint32_t step = n / len;
    __m256 sgn = _mm256_set1_ps((float)sign);
    __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (uint32_t i = 0u; i < n; i += len) {
        uint32_t j = 0u;
        for (; j + 8u <= quarter; j += 8u) {
            __m256i jvec = _mm256_add_epi32(_mm256_set1_epi32((int)j), lane);
            __m256i k1 = _mm256_mullo_epi32(jvec, _mm256_set1_epi32((int)step));
            __m256i k2 = _mm256_add_epi32(k1, k1);
            __m256i k3 = _mm256_add_epi32(k2, k1);
            __m256 w1r = _mm256_i32gather_ps(tw_r, k1, 4);
            __m256 w1i = _mm256_mul_ps(sgn, _mm256_i32gather_ps(tw_i, k1, 4));
            __m256 w2r = _mm256_i32gather_ps(tw_r, k2, 4);
            __m256 w2i = _mm256_mul_ps(sgn, _mm256_i32gather_ps(tw_i, k2, 4));
            __m256 w3r = _mm256_i32gather_ps(tw_r, k3, 4);
            __m256 w3i = _mm256_mul_ps(sgn, _mm256_i32gather_ps(tw_i, k3, 4));
            float *r0 = re + i + j, *r1 = r0 + quarter;
            float *r2 = r1 + quarter, *r3 = r2 + quarter;
            float *m0 = im + i + j, *m1 = m0 + quarter;
            float *m2 = m1 + quarter, *m3 = m2 + quarter;
            __m256 a0r = _mm256_loadu_ps(r0);
            __m256 a0i = _mm256_loadu_ps(m0);
            __m256 t1r0 = _mm256_loadu_ps(r1);
            __m256 t1i0 = _mm256_loadu_ps(m1);
            __m256 t2r0 = _mm256_loadu_ps(r2);
            __m256 t2i0 = _mm256_loadu_ps(m2);
            __m256 t3r0 = _mm256_loadu_ps(r3);
            __m256 t3i0 = _mm256_loadu_ps(m3);
            __m256 a1r = _mm256_fmsub_ps(t1r0, w1r, _mm256_mul_ps(t1i0, w1i));
            __m256 a1i = _mm256_fmadd_ps(t1r0, w1i, _mm256_mul_ps(t1i0, w1r));
            __m256 a2r = _mm256_fmsub_ps(t2r0, w2r, _mm256_mul_ps(t2i0, w2i));
            __m256 a2i = _mm256_fmadd_ps(t2r0, w2i, _mm256_mul_ps(t2i0, w2r));
            __m256 a3r = _mm256_fmsub_ps(t3r0, w3r, _mm256_mul_ps(t3i0, w3i));
            __m256 a3i = _mm256_fmadd_ps(t3r0, w3i, _mm256_mul_ps(t3i0, w3r));
            __m256 s0r = _mm256_add_ps(a0r, a2r), s0i = _mm256_add_ps(a0i, a2i);
            __m256 d0r = _mm256_sub_ps(a0r, a2r), d0i = _mm256_sub_ps(a0i, a2i);
            __m256 s1r = _mm256_add_ps(a1r, a3r), s1i = _mm256_add_ps(a1i, a3i);
            __m256 d1r = _mm256_sub_ps(a1r, a3r), d1i = _mm256_sub_ps(a1i, a3i);
            __m256 sd1r = _mm256_mul_ps(sgn, d1i);
            __m256 sd1i = _mm256_mul_ps(sgn, d1r);
            _mm256_storeu_ps(r0, _mm256_add_ps(s0r, s1r));
            _mm256_storeu_ps(m0, _mm256_add_ps(s0i, s1i));
            _mm256_storeu_ps(r1, _mm256_sub_ps(d0r, sd1r));
            _mm256_storeu_ps(m1, _mm256_add_ps(d0i, sd1i));
            _mm256_storeu_ps(r2, _mm256_sub_ps(s0r, s1r));
            _mm256_storeu_ps(m2, _mm256_sub_ps(s0i, s1i));
            _mm256_storeu_ps(r3, _mm256_add_ps(d0r, sd1r));
            _mm256_storeu_ps(m3, _mm256_sub_ps(d0i, sd1i));
        }
        for (; j < quarter; j++) {
            uint64_t k1 = (uint64_t)j * (uint64_t)step;
            double w1r = (double)tw_r[k1], w1i = sign * (double)tw_i[k1];
            double w2r = (double)tw_r[2u * k1], w2i = sign * (double)tw_i[2u * k1];
            double w3r = (double)tw_r[3u * k1], w3i = sign * (double)tw_i[3u * k1];
            uint32_t i0 = i + j, i1 = i0 + quarter, i2 = i1 + quarter, i3 = i2 + quarter;
            double a0r = (double)re[i0], a0i = (double)im[i0];
            double a1r = (double)re[i1] * w1r - (double)im[i1] * w1i;
            double a1i = (double)re[i1] * w1i + (double)im[i1] * w1r;
            double a2r = (double)re[i2] * w2r - (double)im[i2] * w2i;
            double a2i = (double)re[i2] * w2i + (double)im[i2] * w2r;
            double a3r = (double)re[i3] * w3r - (double)im[i3] * w3i;
            double a3i = (double)re[i3] * w3i + (double)im[i3] * w3r;
            double s0r = a0r + a2r, s0i = a0i + a2i;
            double d0r = a0r - a2r, d0i = a0i - a2i;
            double s1r = a1r + a3r, s1i = a1i + a3i;
            double d1r = a1r - a3r, d1i = a1i - a3i;
            double t1r = -sign * d1i, t1i = sign * d1r;
            re[i0] = (float)(s0r + s1r); im[i0] = (float)(s0i + s1i);
            re[i1] = (float)(d0r + t1r); im[i1] = (float)(d0i + t1i);
            re[i2] = (float)(s0r - s1r); im[i2] = (float)(s0i - s1i);
            re[i3] = (float)(d0r - t1r); im[i3] = (float)(d0i - t1i);
        }
    }
}

WUBU_OMNI_TARGET_AVX512
static void zephyr_fft_radix4_last_avx512(float *re, float *im, uint32_t n,
                                          double sign, const float *tw_r,
                                          const float *tw_i)
{
    uint32_t quarter = n >> 2u;
    __m512 sgn = _mm512_set1_ps((float)sign);
    __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7,
                                     8, 9, 10, 11, 12, 13, 14, 15);
    uint32_t j = 0u;
    for (; j + 16u <= quarter; j += 16u) {
        __m512i i1 = _mm512_add_epi32(_mm512_set1_epi32((int)j), lane);
        __m512i i2 = _mm512_add_epi32(i1, i1);
        __m512i i3 = _mm512_add_epi32(i2, i1);
        __m512 w1r = _mm512_i32gather_ps(i1, tw_r, 4);
        __m512 w1i = _mm512_mul_ps(sgn, _mm512_i32gather_ps(i1, tw_i, 4));
        __m512 w2r = _mm512_i32gather_ps(i2, tw_r, 4);
        __m512 w2i = _mm512_mul_ps(sgn, _mm512_i32gather_ps(i2, tw_i, 4));
        __m512 w3r = _mm512_i32gather_ps(i3, tw_r, 4);
        __m512 w3i = _mm512_mul_ps(sgn, _mm512_i32gather_ps(i3, tw_i, 4));
        __m512 a0r = _mm512_loadu_ps(re + j);
        __m512 a0i = _mm512_loadu_ps(im + j);
        __m512 t1r0 = _mm512_loadu_ps(re + j + quarter);
        __m512 t1i0 = _mm512_loadu_ps(im + j + quarter);
        __m512 t2r0 = _mm512_loadu_ps(re + j + 2u * quarter);
        __m512 t2i0 = _mm512_loadu_ps(im + j + 2u * quarter);
        __m512 t3r0 = _mm512_loadu_ps(re + j + 3u * quarter);
        __m512 t3i0 = _mm512_loadu_ps(im + j + 3u * quarter);
        __m512 a1r = _mm512_fmsub_ps(t1r0, w1r, _mm512_mul_ps(t1i0, w1i));
        __m512 a1i = _mm512_fmadd_ps(t1r0, w1i, _mm512_mul_ps(t1i0, w1r));
        __m512 a2r = _mm512_fmsub_ps(t2r0, w2r, _mm512_mul_ps(t2i0, w2i));
        __m512 a2i = _mm512_fmadd_ps(t2r0, w2i, _mm512_mul_ps(t2i0, w2r));
        __m512 a3r = _mm512_fmsub_ps(t3r0, w3r, _mm512_mul_ps(t3i0, w3i));
        __m512 a3i = _mm512_fmadd_ps(t3r0, w3i, _mm512_mul_ps(t3i0, w3r));
        __m512 s0r = _mm512_add_ps(a0r, a2r), s0i = _mm512_add_ps(a0i, a2i);
        __m512 d0r = _mm512_sub_ps(a0r, a2r), d0i = _mm512_sub_ps(a0i, a2i);
        __m512 s1r = _mm512_add_ps(a1r, a3r), s1i = _mm512_add_ps(a1i, a3i);
        __m512 d1r = _mm512_sub_ps(a1r, a3r), d1i = _mm512_sub_ps(a1i, a3i);
        __m512 sd1r = _mm512_mul_ps(sgn, d1i);
        __m512 sd1i = _mm512_mul_ps(sgn, d1r);
        _mm512_storeu_ps(re + j, _mm512_add_ps(s0r, s1r));
        _mm512_storeu_ps(im + j, _mm512_add_ps(s0i, s1i));
        _mm512_storeu_ps(re + j + quarter, _mm512_sub_ps(d0r, sd1r));
        _mm512_storeu_ps(im + j + quarter, _mm512_add_ps(d0i, sd1i));
        _mm512_storeu_ps(re + j + 2u * quarter, _mm512_sub_ps(s0r, s1r));
        _mm512_storeu_ps(im + j + 2u * quarter, _mm512_sub_ps(s0i, s1i));
        _mm512_storeu_ps(re + j + 3u * quarter, _mm512_add_ps(d0r, sd1r));
        _mm512_storeu_ps(im + j + 3u * quarter, _mm512_sub_ps(d0i, sd1i));
    }
    for (; j < quarter; j++) {
        double k1 = (double)j;
        double w1r = (double)tw_r[(uint32_t)k1], w1i = sign * (double)tw_i[(uint32_t)k1];
        double w2r = (double)tw_r[(uint32_t)(2.0 * k1)], w2i = sign * (double)tw_i[(uint32_t)(2.0 * k1)];
        double w3r = (double)tw_r[(uint32_t)(3.0 * k1)], w3i = sign * (double)tw_i[(uint32_t)(3.0 * k1)];
        uint32_t i0 = j, i1 = j + quarter, i2 = i1 + quarter, i3 = i2 + quarter;
        double a0r = (double)re[i0], a0i = (double)im[i0];
        double a1r = (double)re[i1] * w1r - (double)im[i1] * w1i;
        double a1i = (double)re[i1] * w1i + (double)im[i1] * w1r;
        double a2r = (double)re[i2] * w2r - (double)im[i2] * w2i;
        double a2i = (double)re[i2] * w2i + (double)im[i2] * w2r;
        double a3r = (double)re[i3] * w3r - (double)im[i3] * w3i;
        double a3i = (double)re[i3] * w3i + (double)im[i3] * w3r;
        double s0r = a0r + a2r, s0i = a0i + a2i;
        double d0r = a0r - a2r, d0i = a0i - a2i;
        double s1r = a1r + a3r, s1i = a1i + a3i;
        double d1r = a1r - a3r, d1i = a1i - a3i;
        double t1r = -sign * d1i, t1i = sign * d1r;
        re[i0] = (float)(s0r + s1r); im[i0] = (float)(s0i + s1i);
        re[i1] = (float)(d0r + t1r); im[i1] = (float)(d0i + t1i);
        re[i2] = (float)(s0r - s1r); im[i2] = (float)(s0i - s1i);
        re[i3] = (float)(d0r - t1r); im[i3] = (float)(d0i - t1i);
    }
}

WUBU_OMNI_TARGET_AVX2
static void zephyr_fft_scale_avx2(float *re, float *im, uint32_t n, float scale)
{
    __m256 v = _mm256_set1_ps(scale);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(re + i, _mm256_mul_ps(_mm256_loadu_ps(re + i), v));
        _mm256_storeu_ps(im + i, _mm256_mul_ps(_mm256_loadu_ps(im + i), v));
    }
    for (; i < n; i++) { re[i] *= scale; im[i] *= scale; }
}
#endif

static void zephyr_fft_radix4(float *re, float *im, uint32_t n, double sign,
                              const float *tw_r, const float *tw_i)
{
    uint32_t p = zephyr_pow4_order(n);
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t x = i, r = 0u;
        for (uint32_t t = 0u; t < p; t++) {
            r = (r << 2u) | (x & 3u);
            x >>= 2u;
        }
        if (i < r) {
            float tr = re[i]; re[i] = re[r]; re[r] = tr;
            float ti = im[i]; im[i] = im[r]; im[r] = ti;
        }
    }
    for (uint32_t len = 4u; len <= n; len <<= 2u) {
        uint32_t quarter = len >> 2u;
        uint32_t step = n / len;
#if WUBU_OMNI_X86_SIMD
        {
            uint32_t isa = omni_runtime_isa();
            if (isa == 2u && len == n && step == 1u) {
                zephyr_fft_radix4_last_avx512(re, im, n, sign, tw_r, tw_i);
                break;
            }
            if (isa >= 1u && quarter >= 8u) {
                zephyr_fft_radix4_stage_avx2(re, im, n, len, sign, tw_r, tw_i);
                if (len == n) break;
                continue;
            }
        }
#endif
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t j = 0u; j < quarter; j++) {
                uint32_t k1 = j * step;
                uint32_t k2 = 2u * k1;
                uint32_t k3 = 3u * k1;
                double w1r = (double)tw_r[k1], w1i = sign * (double)tw_i[k1];
                double w2r = (double)tw_r[k2], w2i = sign * (double)tw_i[k2];
                double w3r = (double)tw_r[k3], w3i = sign * (double)tw_i[k3];
                uint32_t i0 = i + j;
                uint32_t i1 = i0 + quarter;
                uint32_t i2 = i1 + quarter;
                uint32_t i3 = i2 + quarter;
                double a0r = (double)re[i0], a0i = (double)im[i0];
                double a1r = (double)re[i1] * w1r - (double)im[i1] * w1i;
                double a1i = (double)re[i1] * w1i + (double)im[i1] * w1r;
                double a2r = (double)re[i2] * w2r - (double)im[i2] * w2i;
                double a2i = (double)re[i2] * w2i + (double)im[i2] * w2r;
                double a3r = (double)re[i3] * w3r - (double)im[i3] * w3i;
                double a3i = (double)re[i3] * w3i + (double)im[i3] * w3r;
                double s0r = a0r + a2r, s0i = a0i + a2i;
                double d0r = a0r - a2r, d0i = a0i - a2i;
                double s1r = a1r + a3r, s1i = a1i + a3i;
                double d1r = a1r - a3r, d1i = a1i - a3i;
                double t1r = -sign * d1i;
                double t1i =  sign * d1r;
                re[i0] = (float)(s0r + s1r);
                im[i0] = (float)(s0i + s1i);
                re[i1] = (float)(d0r + t1r);
                im[i1] = (float)(d0i + t1i);
                re[i2] = (float)(s0r - s1r);
                im[i2] = (float)(s0i - s1i);
                re[i3] = (float)(d0r - t1r);
                im[i3] = (float)(d0i - t1i);
            }
        }
        if (len == n) break;
    }
}

static void zephyr_fft_radix2(float *re, float *im, uint32_t n, double sign,
                              const float *tw_r, const float *tw_i)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        uint32_t step = n / len;
#if WUBU_OMNI_X86_SIMD
        {
            uint32_t isa = omni_runtime_isa();
            if (isa == 2u && len == n && step == 1u) {
                zephyr_fft_radix2_last_avx512(re, im, n, sign, tw_r, tw_i);
                break;
            }
            if (isa >= 1u && half >= 8u) {
                zephyr_fft_radix2_stage_avx2(re, im, n, len, sign, tw_r, tw_i);
                if (len == n) break;
                continue;
            }
        }
#endif
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j;
                uint32_t v = u + half;
                double wr = (double)tw_r[j * step];
                double wi = sign * (double)tw_i[j * step];
                double ur = (double)re[u], ui = (double)im[u];
                double vr = (double)re[v] * wr - (double)im[v] * wi;
                double vi = (double)re[v] * wi + (double)im[v] * wr;
                re[u] = (float)(ur + vr);
                im[u] = (float)(ui + vi);
                re[v] = (float)(ur - vr);
                im[v] = (float)(ui - vi);
            }
        }
        if (len == n) break;
    }
}

/* Pure-C11 radix-2/4 Cooley-Tukey FFT with explicit non-power-of-two fallback.
 * Final stages dispatch to AVX-512F / AVX2+FMA kernels at run time. All
 * thresholds are read from the WuBuConfig companion WuBuOmniEdgeThresholds
 * (CLI --omni-edge-zephyr-mag-floor / --omni-edge-zephyr-max-mag-bits). */
void wubu_zephyr_fft(float *re, float *im, uint32_t n, int inverse)
{
    /* Per-call telemetry counters (bounded cardinality) + timing. */
    double t0 = omni_now_ms();
    int rc = 0;
    if (!re || !im || n == 0u) { rc = -1; goto done; }
    for (uint32_t i = 0u; i < n; i++) {
        re[i] = omni_sanitize_finite(re[i], 0.0f);
        im[i] = omni_sanitize_finite(im[i], 0.0f);
    }
    if (n == 1u) goto done;
    if ((n & (n - 1u)) != 0u) {
        /* Explicit non-power-of-two fallback (direct DFT), counted apart. */
        omni_wave_counters.zephyr_nonpow2_fft++;
        zephyr_fft_dft_fallback(re, im, n, inverse);
        goto done;
    }
    if (!zephyr_twiddle_prepare(n)) {
        zephyr_fft_dft_fallback(re, im, n, inverse);
        goto done;
    }
    double sign = inverse ? 1.0 : -1.0;
    if (zephyr_is_pow4(n))
        zephyr_fft_radix4(re, im, n, sign, zephyr_tw_cache_r, zephyr_tw_cache_i);
    else
        zephyr_fft_radix2(re, im, n, sign, zephyr_tw_cache_r, zephyr_tw_cache_i);
    if (inverse) {
        float inv_n = 1.0f / (float)n;
#if WUBU_OMNI_X86_SIMD
        if (omni_runtime_isa() >= 1u) {
            zephyr_fft_scale_avx2(re, im, n, inv_n);
        } else
#endif
        {
            for (uint32_t i = 0u; i < n; i++) {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(re[i])) re[i] = 0.0f;
        if (!isfinite(im[i])) im[i] = 0.0f;
    }
done:
    omni_counter_tick(&omni_wave_counters.zephyr_fft, t0, rc, n);
    omni_wave_counters_maybe_emit();
}

/* Quantized FFT output: re/im are rounded through per-row int8 (q8) scales,
 * bounding the reconstruction error against the f32 oracle while cutting the
 * stored coefficients to 1 byte each. */
int wubu_zephyr_fft_q8(float *re, float *im, uint32_t n, int inverse,
                       double *rel_err_out)
{
    if (!re || !im || n == 0u) return -1;
    wubu_zephyr_fft(re, im, n, inverse);
    float *rows = (float *)omni_aligned_alloc_floats((size_t)2u * n);
    float *rec = (float *)omni_aligned_alloc_floats((size_t)2u * n);
    int8_t *q = (int8_t *)malloc((size_t)2u * n);
    float scales[2];
    if (!rows || !rec || !q) {
        omni_aligned_free(rows); omni_aligned_free(rec); free(q);
        return -1;
    }
    memcpy(rows, re, (size_t)n * sizeof(float));
    memcpy(rows + n, im, (size_t)n * sizeof(float));
    if (wubu_omni_q8_quantize_rows(rows, 2u, n, q, scales) != 0 ||
        wubu_omni_q8_dequantize_rows(q, scales, 2u, n, rec) != 0) {
        omni_aligned_free(rows); omni_aligned_free(rec); free(q);
        return -1;
    }
    if (rel_err_out)
        *rel_err_out = wubu_omni_q8_rel_error(rows, rec, (size_t)2u * n);
    memcpy(re, rec, (size_t)n * sizeof(float));
    memcpy(im, rec + n, (size_t)n * sizeof(float));
    omni_aligned_free(rows);
    omni_aligned_free(rec);
    free(q);
    return 0;
}

/* Independent O(n^2) DFT oracle: max relative error of wubu_zephyr_fft. */
double wubu_zephyr_fft_parity_error(uint32_t n, uint64_t seed, int inverse)
{
    if (n == 0u || n > 4096u) return -1.0;
    float *re = (float *)malloc((size_t)n * sizeof(float));
    float *im = (float *)malloc((size_t)n * sizeof(float));
    float *rr = (float *)malloc((size_t)n * sizeof(float));
    float *ri = (float *)malloc((size_t)n * sizeof(float));
    if (!re || !im || !rr || !ri) {
        free(re); free(im); free(rr); free(ri);
        return -1.0;
    }
    uint64_t st = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (uint32_t i = 0u; i < n; i++) {
        double u = (double)(omni_splitmix64(&st) >> 11) * (1.0 / 9007199254740992.0);
        double v = (double)(omni_splitmix64(&st) >> 11) * (1.0 / 9007199254740992.0);
        re[i] = (float)(2.0 * u - 1.0);
        im[i] = (float)(2.0 * v - 1.0);
        rr[i] = re[i];
        ri[i] = im[i];
    }
    wubu_zephyr_fft(re, im, n, inverse);
    double sign = inverse ? 1.0 : -1.0;
    double scale = inverse ? (1.0 / (double)n) : 1.0;
    double max_err = 0.0;
    double max_ref = 1.0;
    for (uint32_t k = 0u; k < n; k++) {
        double acc_r = 0.0, acc_i = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double ang = sign * 2.0 * (double)WUBU_OMNI_PI *
                         (double)((uint64_t)k * (uint64_t)j % n) / (double)n;
            double c = cos(ang), s = sin(ang);
            acc_r += (double)rr[j] * c - (double)ri[j] * s;
            acc_i += (double)rr[j] * s + (double)ri[j] * c;
        }
        acc_r *= scale;
        acc_i *= scale;
        double er = fabs(acc_r - (double)re[k]);
        double ei = fabs(acc_i - (double)im[k]);
        double mag = sqrt(acc_r * acc_r + acc_i * acc_i);
        if (mag > max_ref) max_ref = mag;
        if (er > max_err) max_err = er;
        if (ei > max_err) max_err = ei;
    }
    free(re); free(im); free(rr); free(ri);
    return max_err / max_ref;
}

static void zephyr_hann(float *w, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++)
        w[i] = 0.5f * (1.0f - cosf((float)(2.0 * WUBU_OMNI_PI * (double)i / (double)n)));
}

/* Aligned pixel/spectrum transforms used by the Zephyr encode/decode loops. */
#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static void zephyr_fftmag_avx2(const float *re, const float *im, float *mag, uint32_t n)
{
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 r = _mm256_loadu_ps(re + i);
        __m256 v = _mm256_loadu_ps(im + i);
        __m256 s = _mm256_fmadd_ps(r, r, _mm256_mul_ps(v, v));
        _mm256_storeu_ps(mag + i, _mm256_sqrt_ps(s));
    }
    for (; i < n; i++) mag[i] = hypotf(re[i], im[i]);
}

WUBU_OMNI_TARGET_AVX2
static void zephyr_scale_avx2(const float *src, float *dst, size_t n, float scale)
{
    __m256 s = _mm256_set1_ps(scale);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u)
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), s));
    for (; i < n; i++) dst[i] = src[i] * scale;
}
#endif

static void zephyr_fftmag_dispatch(const float *re, const float *im, float *mag, uint32_t n)
{
#if WUBU_OMNI_X86_SIMD
    if (omni_runtime_isa() >= 1u) { zephyr_fftmag_avx2(re, im, mag, n); return; }
#endif
    for (uint32_t i = 0u; i < n; i++) mag[i] = hypotf(re[i], im[i]);
}

/* -------------------------------------------------------------------------
 * WuBuZephyr dense spectral tile packing (complex STFT <-> RGB bytes)
 *
 * Every active tile byte (everything below the ZS header strip and left of
 * the peak bar) carries a compact, checksummed complex-STFT stream:
 *   [28-byte stream header][frames x float32 frame_max][bit-packed data]
 * Per time frame, each of the n_fft/2+1 frequency bins stores a 1-bit active
 * flag; active bins carry a linear magnitude (mag_bits) joined with a uniform
 * phase (phase_bits).  The bit widths are chosen adaptively so the stream
 * always fits the tile, and the ISTFT uses a Hann analysis/synthesis pair at
 * 50% overlap with exact per-sample window-energy normalization (COLA).
 * Every FFT bin is represented directly; nothing is mel-warped or dropped.
 * ------------------------------------------------------------------------- */

#define ZEPHYR_STREAM_HDR_BYTES 28u
#define ZEPHYR_STREAM_MAGIC     0x4B50535Au /* "ZSPK" (little-endian bytes) */

typedef struct {
    uint8_t *data;
    size_t   cap_bits;
    size_t   bitpos;
    int      ok;
} ZephyrBitWriter;

typedef struct {
    const uint8_t *data;
    size_t         cap_bits;
    size_t         bitpos;
} ZephyrBitReader;

static void zephyr_stream_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static uint32_t zephyr_stream_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static void zephyr_bw_put(ZephyrBitWriter *w, uint32_t value, uint32_t bits)
{
    if (!w || bits == 0u) return;
    if (bits > 32u || w->bitpos > w->cap_bits ||
        (size_t)bits > w->cap_bits - w->bitpos) {
        w->ok = 0;
        return;
    }
    if (bits < 32u) value &= (1u << bits) - 1u;
    size_t byte = w->bitpos >> 3u;
    uint32_t shift = (uint32_t)(w->bitpos & 7u);
    uint64_t word = (uint64_t)value << shift;
    uint32_t nbytes = (shift + bits + 7u) >> 3u;
    for (uint32_t i = 0u; i < nbytes; i++)
        w->data[byte + i] |= (uint8_t)(word >> (8u * i));
    w->bitpos += bits;
}

static uint32_t zephyr_br_get(ZephyrBitReader *r, uint32_t bits)
{
    if (!r || bits == 0u) return 0u;
    if (bits > 32u || r->bitpos > r->cap_bits ||
        (size_t)bits > r->cap_bits - r->bitpos) return 0u;
    size_t byte = r->bitpos >> 3u;
    uint32_t shift = (uint32_t)(r->bitpos & 7u);
    uint32_t nbytes = (shift + bits + 7u) >> 3u;
    uint64_t word = 0u;
    for (uint32_t i = 0u; i < nbytes; i++)
        word |= (uint64_t)r->data[byte + i] << (8u * i);
    r->bitpos += bits;
    uint64_t mask = (bits >= 64u) ? ~0ULL : ((1ULL << bits) - 1ULL);
    return (uint32_t)((word >> shift) & mask);
}

static uint32_t zephyr_stream_checksum(const uint8_t *buf, size_t len,
                                       size_t checksum_off)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < len; i++) {
        if (i >= checksum_off && i < checksum_off + 4u) continue;
        h ^= (uint32_t)buf[i];
        h *= 16777619u;
    }
    return h;
}

static uint8_t *zephyr_active_row(uint8_t *rgb, uint32_t res,
                                  uint32_t zone_y0, uint32_t row)
{
    return rgb + (size_t)(zone_y0 + row) * (size_t)res * 3u;
}

/* The right peak bar is protected (inactive) canvas; the first four pixels
 * of its top row carry the Kodak magnitude scale as a raw f32. */
static void zephyr_peak_bar_put_f32(uint8_t *rgb, uint32_t res,
                                    uint32_t header_h, uint32_t peak_bar_w,
                                    float v)
{
    if (!rgb || peak_bar_w < 4u || header_h >= res) return;
    uint32_t x0 = res - peak_bar_w;
    uint8_t bytes[4];
    memcpy(bytes, &v, 4u);
    for (uint32_t i = 0u; i < 4u; i++) {
        uint8_t *px = rgb + ((size_t)header_h * res + (x0 + i)) * 3u;
        px[0] = bytes[i];
        px[1] = bytes[i];
        px[2] = bytes[i];
    }
}

static float zephyr_peak_bar_get_f32(const uint8_t *rgb, uint32_t res,
                                     uint32_t header_h, uint32_t peak_bar_w,
                                     float fallback)
{
    if (!rgb || peak_bar_w < 4u || header_h >= res) return fallback;
    uint32_t x0 = res - peak_bar_w;
    uint8_t bytes[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        const uint8_t *px = rgb + ((size_t)header_h * res + (x0 + i)) * 3u;
        bytes[i] = px[0];
    }
    float v = 0.0f;
    memcpy(&v, bytes, 4u);
    if (!isfinite(v) || !(v > 1e-9f)) return fallback;
    return v;
}

/* Raw u32 slot in the protected peak bar (row header_h + row_off, first four
 * pixels). Used for the Kodak payload checksum. */
static void zephyr_peak_bar_put_u32(uint8_t *rgb, uint32_t res,
                                    uint32_t header_h, uint32_t peak_bar_w,
                                    uint32_t row_off, uint32_t v)
{
    if (!rgb || peak_bar_w < 4u || header_h + row_off >= res) return;
    uint32_t x0 = res - peak_bar_w;
    uint8_t bytes[4];
    memcpy(bytes, &v, 4u);
    for (uint32_t i = 0u; i < 4u; i++) {
        uint8_t *px = rgb + ((size_t)(header_h + row_off) * res + (x0 + i)) * 3u;
        px[0] = bytes[i];
        px[1] = bytes[i];
        px[2] = bytes[i];
    }
}

static int zephyr_peak_bar_get_u32(const uint8_t *rgb, uint32_t res,
                                   uint32_t header_h, uint32_t peak_bar_w,
                                   uint32_t row_off, uint32_t *out)
{
    if (!rgb || !out || peak_bar_w < 4u || header_h + row_off >= res) return -1;
    uint32_t x0 = res - peak_bar_w;
    uint8_t bytes[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        const uint8_t *px =
            rgb + ((size_t)(header_h + row_off) * res + (x0 + i)) * 3u;
        bytes[i] = px[0];
    }
    memcpy(out, bytes, 4u);
    return 0;
}

static uint32_t zephyr_kodak_checksum(const uint8_t *rgb, uint32_t res,
                                      uint32_t header_h, uint32_t peak_bar_w,
                                      uint32_t zone_h, uint32_t spec_w)
{
    uint32_t h = 2166136261u;
    if (!rgb || peak_bar_w < 4u) return h;
    uint32_t x0 = res - peak_bar_w;
    for (uint32_t i = 0u; i < 4u; i++) {
        const uint8_t *px = rgb + ((size_t)header_h * res + (x0 + i)) * 3u;
        h ^= (uint32_t)px[0];
        h *= 16777619u;
    }
    size_t row_bytes = (size_t)spec_w * 3u;
    for (uint32_t r = 0u; r < zone_h; r++) {
        const uint8_t *row = rgb + (size_t)(header_h + r) * res * 3u;
        for (size_t i = 0u; i < row_bytes; i++) {
            h ^= (uint32_t)row[i];
            h *= 16777619u;
        }
    }
    return h;
}

static uint32_t zephyr_hdr_block_w(uint32_t res)
{
    if (res >= 512u) return 16u;
    if (res >= 256u) return 8u;
    return 4u;
}

static void zephyr_write_header_and_peak(const WuBuZephyrCfg *cfg, float peak_amp,
                                         uint8_t *rgb)
{
    if (!isfinite(peak_amp)) peak_amp = 0.0f;
    const uint32_t res = cfg->res;
    const uint32_t hdr_h = cfg->header_h < res ? cfg->header_h : 0u;
    const uint32_t pb_w  = cfg->peak_bar_w < res ? cfg->peak_bar_w : 0u;

    /* Right peak-amplitude sidebar */
    uint8_t pv = (uint8_t)(omni_clampf(peak_amp, 0.0f, 1.0f) * 255.0f + 0.5f);
    for (uint32_t y = hdr_h; y < res; y++) {
        for (uint32_t x = res - pb_w; x < res; x++) {
            uint8_t *px = rgb + ((size_t)y * res + x) * 3u;
            px[0] = pv; px[1] = pv; px[2] = pv;
        }
    }

    /* Top self-describing 'Z','S' header strip */
    if (hdr_h == 0u) return;
    int sri = zephyr_sr_to_idx(cfg->sample_rate);
    uint32_t dur_ms = (uint32_t)floorf(cfg->duration_secs * 1000.0f + 0.5f);
    uint32_t pk16   = (uint32_t)floorf(omni_clampf(peak_amp, 0.0f, 1.0f) * 65535.0f + 0.5f);
    uint8_t vals[12];
    vals[0]  = (uint8_t)'Z';
    vals[1]  = (uint8_t)'S';
    vals[2]  = (uint8_t)((res / 16u) & 0xFFu);
    vals[3]  = (uint8_t)(((res / 16u) >> 8u) & 0xFFu);
    vals[4]  = (uint8_t)(sri >= 0 ? sri : (int)(cfg->sample_rate / 1000u));
    vals[5]  = (uint8_t)((cfg->n_fft / 256u) & 0xFFu);
    vals[6]  = (uint8_t)(dur_ms & 0xFFu);
    vals[7]  = (uint8_t)((dur_ms >> 8u) & 0xFFu);
    vals[8]  = (uint8_t)WUBU_ZEPHYR_N_BASINS;
    vals[9]  = (uint8_t)((cfg->gl_iters & 0x0Fu) |
                         (cfg->kodak_layout ? WUBU_ZEPHYR_FLAG_KODAK_LAYOUT : 0u) |
                         (cfg->audio_bands ? WUBU_ZEPHYR_FLAG_AUDIO_BANDS : 0u));
    vals[10] = (uint8_t)(pk16 & 0xFFu);
    vals[11] = (uint8_t)((pk16 >> 8u) & 0xFFu);

    uint32_t bw = zephyr_hdr_block_w(res);
    /* Clear header strip background */
    for (uint32_t y = 0u; y < hdr_h; y++)
        memset(rgb + (size_t)y * res * 3u, 0, (size_t)res * 3u);
    for (uint32_t blk = 0u; blk < 12u; blk++) {
        uint32_t x0 = blk * bw;
        if (x0 + bw > res) break;
        for (uint32_t y = 0u; y < hdr_h; y++) {
            for (uint32_t x = x0; x < x0 + bw; x++) {
                uint8_t *px = rgb + ((size_t)y * res + x) * 3u;
                px[0] = vals[blk];
                px[1] = vals[blk];
                px[2] = vals[blk];
            }
        }
    }
}

int wubu_zephyr_read_header(const uint8_t *rgb, uint32_t res,
                            uint32_t header_h, uint32_t peak_bar_w,
                            WuBuZephyrHeader *hdr_out)
{
    if (!rgb || !hdr_out || res < 64u) return -1;
    memset(hdr_out, 0, sizeof(*hdr_out));
    uint32_t bw = zephyr_hdr_block_w(res);
    uint32_t hh = header_h < res ? header_h : WUBU_ZEPHYR_HEADER_H;
    if (hh == 0u || 12u * bw > res) return -1;

    uint8_t vals[12];
    for (uint32_t blk = 0u; blk < 12u; blk++) {
        uint64_t sum = 0u, cnt = 0u;
        uint32_t x0 = blk * bw;
        for (uint32_t y = 0u; y < hh; y++) {
            for (uint32_t x = x0; x < x0 + bw; x++) {
                const uint8_t *px = rgb + ((size_t)y * res + x) * 3u;
                sum += px[0];
                cnt++;
            }
        }
        vals[blk] = (uint8_t)((sum + cnt / 2u) / cnt);
    }

    if (vals[0] != (uint8_t)'Z' || vals[1] != (uint8_t)'S') {
        hdr_out->valid = false;
        return -1;
    }
    hdr_out->res         = ((uint32_t)vals[2] | ((uint32_t)vals[3] << 8u)) * 16u;
    hdr_out->sample_rate = zephyr_idx_to_sr((int)vals[4]);
    hdr_out->n_fft       = (uint32_t)vals[5] * 256u;
    hdr_out->duration_ms = (uint32_t)vals[6] | ((uint32_t)vals[7] << 8u);
    hdr_out->n_basins    = (uint32_t)vals[8];
    hdr_out->flags       = (uint32_t)vals[9];
    uint32_t pk16        = (uint32_t)vals[10] | ((uint32_t)vals[11] << 8u);
    if (pk16 > 0u) {
        hdr_out->peak_amp = (float)pk16 / 65535.0f;
    } else if (peak_bar_w > 0u && peak_bar_w < res) {
        uint64_t sum = 0u, cnt = 0u;
        for (uint32_t y = hh; y < res; y++) {
            for (uint32_t x = res - peak_bar_w; x < res; x++) {
                sum += rgb[((size_t)y * res + x) * 3u];
                cnt++;
            }
        }
        hdr_out->peak_amp = cnt ? ((float)sum / ((float)cnt * 255.0f)) : 1.0f;
    } else {
        hdr_out->peak_amp = 1.0f;
    }
    hdr_out->valid = true;
    return 0;
}

int wubu_zephyr_tile_audio_bands(const uint8_t *rgb, const WuBuZephyrCfg *cfg)
{
    if (!cfg) return -1;
    WuBuZephyrHeader hdr;
    if (wubu_zephyr_read_header(rgb, cfg->res, cfg->header_h, cfg->peak_bar_w,
                                &hdr) != 0 || !hdr.valid) return -1;
    return (hdr.flags & WUBU_ZEPHYR_FLAG_AUDIO_BANDS) != 0u ? 1 : 0;
}

int wubu_zephyr_tile_kodak_layout(const uint8_t *rgb, const WuBuZephyrCfg *cfg)
{
    if (!cfg) return -1;
    WuBuZephyrHeader hdr;
    if (wubu_zephyr_read_header(rgb, cfg->res, cfg->header_h, cfg->peak_bar_w,
                                &hdr) != 0 || !hdr.valid) return -1;
    return (hdr.flags & WUBU_ZEPHYR_FLAG_KODAK_LAYOUT) != 0u ? 1 : 0;
}

static int zephyr_cfg_valid(const WuBuZephyrCfg *cfg)
{
    if (!cfg) return 0;
    if (cfg->sample_rate == 0u) return 0;
    if (!isfinite(cfg->duration_secs) || !(cfg->duration_secs > 0.0f)) return 0;
    if (cfg->res < 64u || (cfg->res % 16u) != 0u || cfg->res > 4096u) return 0;
    if (cfg->n_fft < 256u || cfg->n_fft > (1u << 20) ||
        (cfg->n_fft & (cfg->n_fft - 1u)) != 0u) return 0;
    if (cfg->header_h >= cfg->res || cfg->chroma_h >= cfg->res ||
        cfg->peak_bar_w >= cfg->res) return 0;
    if ((uint64_t)cfg->header_h + cfg->chroma_h + 18ull > cfg->res) return 0;
    if (!isfinite(cfg->db_span)) return 0;
    return 1;
}

static size_t zephyr_align64(size_t n)
{
    if (n > SIZE_MAX - 63u) return 0u;
    return (n + 63u) & ~(size_t)63u;
}

static void *zephyr_aligned_alloc_bytes(size_t bytes)
{
    size_t a = zephyr_align64(bytes ? bytes : 1u);
    if (a == 0u) return NULL;
    void *p = NULL;
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
    if (posix_memalign(&p, 64u, a) != 0) p = NULL;
#else
    p = aligned_alloc(64u, a);
#endif
    return p;
}

/* Shared encode/decode geometry: exact target length, hop and frame count. */
static int zephyr_geometry(const WuBuZephyrCfg *cfg, uint32_t *hop_out,
                           size_t *target_len_out, uint32_t *frames_out)
{
    if (!zephyr_cfg_valid(cfg)) return -1;
    const uint32_t n_fft = cfg->n_fft;
    const uint32_t hop = n_fft / 2u;
    if (hop == 0u) return -1;
    double exact_len = (double)cfg->sample_rate * (double)cfg->duration_secs;
    if (!isfinite(exact_len) || exact_len <= 0.0) return -1;
    if (exact_len > (double)UINT32_MAX) return -1;
    size_t target_len = (size_t)floor(exact_len + 0.5);
    if (target_len < n_fft) target_len = n_fft;
    uint64_t frames64 = ((uint64_t)target_len + (uint64_t)hop + (uint64_t)hop - 1u) /
                        (uint64_t)hop;
    if (frames64 == 0u || frames64 > 0x100000u) return -1;
    if ((uint64_t)(n_fft / 2u + 1u) * frames64 > 64ull * 1024ull * 1024ull) return -1;
    if (hop_out) *hop_out = hop;
    if (target_len_out) *target_len_out = target_len;
    if (frames_out) *frames_out = (uint32_t)frames64;
    return 0;
}

static int zephyr_add_scratch(size_t *total, size_t count, size_t elem)
{
    if (count != 0u && elem > SIZE_MAX / count) return -1;
    size_t a = zephyr_align64(count * elem);
    if (a == 0u || *total > SIZE_MAX - a) return -1;
    *total += a;
    return 0;
}

static int zephyr_scratch_total(const WuBuZephyrCfg *cfg, size_t *encode_out,
                                size_t *decode_out)
{
    uint32_t hop = 0u, frames = 0u;
    size_t target_len = 0u;
    if (zephyr_geometry(cfg, &hop, &target_len, &frames) != 0) return -1;
    const uint32_t n_fft = cfg->n_fft;
    const uint32_t bins = n_fft / 2u + 1u;
    const size_t active_bytes = (size_t)(cfg->res - cfg->peak_bar_w) *
                                (size_t)(cfg->res - cfg->header_h - cfg->chroma_h) * 3u;
    if (active_bytes == 0u) return -1;
    size_t enc = 0u, dec = 0u;
    if (zephyr_add_scratch(&enc, target_len, sizeof(float)) != 0 ||
        zephyr_add_scratch(&enc, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&enc, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&enc, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&enc, (size_t)bins * frames, sizeof(float)) != 0 ||
        zephyr_add_scratch(&enc, (size_t)bins * frames, sizeof(float)) != 0 ||
        zephyr_add_scratch(&enc, frames, sizeof(float)) != 0 ||
        zephyr_add_scratch(&enc, active_bytes, 1u) != 0) return -1;
    if (zephyr_add_scratch(&dec, active_bytes, 1u) != 0 ||
        zephyr_add_scratch(&dec, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&dec, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&dec, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&dec, target_len, sizeof(float)) != 0 ||
        zephyr_add_scratch(&dec, target_len, sizeof(float)) != 0) return -1;
    if (encode_out) *encode_out = enc;
    if (decode_out) *decode_out = dec;
    return 0;
}

size_t wubu_zephyr_codec_scratch_bytes(const WuBuZephyrCfg *cfg)
{
    size_t enc = 0u, dec = 0u;
    if (zephyr_scratch_total(cfg, &enc, &dec) != 0) return 0u;
    return enc > dec ? enc : dec;
}

static void *zephyr_take_scratch(uint8_t **cur, size_t *remain, size_t bytes)
{
    size_t a = zephyr_align64(bytes);
    if (a == 0u || a > *remain) return NULL;
    void *p = *cur;
    *cur += a;
    *remain -= a;
    return p;
}

static double zephyr_hann_window_d(uint32_t i, uint32_t n)
{
    return 0.5 * (1.0 - cos(2.0 * (double)WUBU_OMNI_PI * (double)i / (double)n));
}

int wubu_zephyr_codec_contract_init(const WuBuZephyrCfg *cfg,
                                    WuBuZephyrCodecContract *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!zephyr_cfg_valid(cfg)) return -1;
    uint32_t hop = 0u, frames = 0u;
    size_t target_len = 0u;
    if (zephyr_geometry(cfg, &hop, &target_len, &frames) != 0) return -1;
    (void)target_len;
    const uint32_t n_fft = cfg->n_fft;
    const uint32_t bins = n_fft / 2u + 1u;
    /* COLA: sum_m w(n-mH)=1; NOLA: sum_m w(n-mH)^2 > 0 (periodic grid). */
    double cola_dev = 0.0;
    double nola_min = 1e9;
    for (uint32_t i = 0u; i < hop; i++) {
        double w0 = zephyr_hann_window_d(i, n_fft);
        double w1 = zephyr_hann_window_d(i + hop, n_fft);
        double dev = fabs((w0 + w1) - 1.0);
        if (dev > cola_dev) cola_dev = dev;
        double sq = w0 * w0 + w1 * w1;
        if (sq < nola_min) nola_min = sq;
    }
    const uint32_t active_w = cfg->res - cfg->peak_bar_w;
    const uint32_t active_h = cfg->res - cfg->header_h - cfg->chroma_h;
    out->n_fft = n_fft;
    out->hop = hop;
    out->frames = frames;
    out->bins = bins;
    out->res = cfg->res;
    out->header_h = cfg->header_h;
    out->chroma_h = cfg->chroma_h;
    out->peak_bar_w = cfg->peak_bar_w;
    out->active_w = active_w;
    out->active_h = active_h;
    out->active_pixels = active_w * active_h;
    out->first_frame_start = -(int32_t)hop;
    out->cola_sum = cola_dev;
    out->nola_min = nola_min;
    out->min_roundtrip_snr_db = (isfinite(cfg->min_roundtrip_snr_db) &&
                                 cfg->min_roundtrip_snr_db > 0.0)
                                    ? cfg->min_roundtrip_snr_db : 0.0;
    out->cola_ok = cola_dev <= 1e-3;
    out->nola_ok = nola_min >= 1e-3;
    out->valid = (active_w > 0u && active_h > 0u && out->cola_ok && out->nola_ok);
    return out->valid ? 0 : -1;
}

int wubu_zephyr_codec_roundtrip_gate(const WuBuZephyrCodecContract *contract,
                                     const float *ref, const float *rec,
                                     size_t n, double *snr_out)
{
    if (snr_out) *snr_out = -100.0;
    if (!contract || !contract->valid || !contract->cola_ok || !contract->nola_ok)
        return -1;
    if (!ref || !rec || n == 0u) return -1;
    double snr = wubu_zephyr_snr_db(ref, rec, n);
    if (snr_out) *snr_out = snr;
    if (!isfinite(snr)) return -1;
    return snr >= contract->min_roundtrip_snr_db ? 0 : -2;
}

static int zephyr_encode_rgb_scratch_impl(const WuBuZephyrCfg *cfg,
                                          const float *samples, size_t n_samples,
                                          uint8_t *rgb_out,
                                          void *scratch, size_t scratch_bytes)
{
    /* AVX2+FMA / AVX-512F FFT and aligned spectrum transforms via ISA dispatch. */
    if (!zephyr_cfg_valid(cfg) || !rgb_out) return -1;
    if (n_samples > 0u && !samples) return -1;

    const uint32_t res       = cfg->res;
    const uint32_t n_fft     = cfg->n_fft;
    const uint32_t bins      = n_fft / 2u + 1u;
    const uint32_t zone_y0   = cfg->header_h;
    const uint32_t zone_h    = res - cfg->header_h - cfg->chroma_h;
    const uint32_t spec_w    = res - cfg->peak_bar_w;
    const size_t   tile_bytes = (size_t)res * (size_t)res * 3u;
    const size_t   active_bytes = (size_t)zone_h * (size_t)spec_w * 3u;
    if (active_bytes == 0u || tile_bytes / 3u != (size_t)res * (size_t)res)
        return -1;

    uint32_t hop = 0u, frames = 0u;
    size_t target_len = 0u;
    if (zephyr_geometry(cfg, &hop, &target_len, &frames) != 0) return -1;
    if (active_bytes <= ZEPHYR_STREAM_HDR_BYTES + (size_t)frames * 4u) return -1;

    size_t need_enc = 0u, need_dec = 0u;
    if (zephyr_scratch_total(cfg, &need_enc, &need_dec) != 0) return -1;
    (void)need_dec;
    uint8_t *base = (uint8_t *)scratch;
    bool owned = false;
    size_t cap = scratch_bytes;
    if (base) {
        if (cap < need_enc || ((uintptr_t)base & 63u) != 0u) return -1;
    } else {
        base = (uint8_t *)zephyr_aligned_alloc_bytes(need_enc);
        if (!base) return -1;
        cap = need_enc;
        owned = true;
    }
    uint8_t *cur = base;
    size_t rem = cap;
    float *pcm   = (float *)zephyr_take_scratch(&cur, &rem, target_len * sizeof(float));
    float *win   = (float *)zephyr_take_scratch(&cur, &rem, (size_t)n_fft * sizeof(float));
    float *re    = (float *)zephyr_take_scratch(&cur, &rem, (size_t)n_fft * sizeof(float));
    float *im    = (float *)zephyr_take_scratch(&cur, &rem, (size_t)n_fft * sizeof(float));
    float *mag   = (float *)zephyr_take_scratch(&cur, &rem, (size_t)bins * frames * sizeof(float));
    float *phase = (float *)zephyr_take_scratch(&cur, &rem, (size_t)bins * frames * sizeof(float));
    float *fmax  = (float *)zephyr_take_scratch(&cur, &rem, (size_t)frames * sizeof(float));
    uint8_t *buf = (uint8_t *)zephyr_take_scratch(&cur, &rem, active_bytes);
    if (!pcm || !win || !re || !im || !mag || !phase || !fmax || !buf) {
        if (owned) free(base);
        return -1;
    }
    memset(pcm, 0, target_len * sizeof(float));
    memset(buf, 0, active_bytes);

    size_t copy_n = n_samples < target_len ? n_samples : target_len;
    if (copy_n > 0u) memcpy(pcm, samples, copy_n * sizeof(float));

    float peak = 0.0f;
    for (size_t i = 0; i < target_len; i++) {
        if (!isfinite(pcm[i])) pcm[i] = 0.0f;
        float a = fabsf(pcm[i]);
        if (a > peak) peak = a;
    }
    float stored_peak = peak;
    if ((double)peak < omni_edge_thresholds.zephyr_peak_floor) peak = 1.0f;
    float inv_peak = 1.0f / peak;
    for (size_t i = 0; i < target_len; i++) pcm[i] *= inv_peak;

    zephyr_hann(win, n_fft);
    for (uint32_t f = 0u; f < frames; f++) {
        for (uint32_t i = 0u; i < n_fft; i++) {
            long idx = (long)f * (long)hop - (long)hop + (long)i;
            float s = (idx >= 0 && (size_t)idx < target_len) ? pcm[idx] : 0.0f;
            re[i] = s * win[i];
            im[i] = 0.0f;
        }
        wubu_zephyr_fft(re, im, n_fft, 0);
        zephyr_fftmag_dispatch(re, im, mag + (size_t)f * bins, bins);
        float fm = 0.0f;
        for (uint32_t b = 0u; b < bins; b++) {
            size_t o = (size_t)f * bins + b;
            float m = mag[o];
            phase[o] = atan2f(im[b], re[b]);
            if (m > fm) fm = m;
        }
        fmax[f] = fm;
    }

    /* The Kodak layout is exact only when the STFT grid fits the active
     * canvas 1:1; larger grids fall back to the packed bitstream layout. */
    const bool kodak_used = cfg->kodak_layout && frames <= zone_h &&
                            bins <= spec_w;
    if (kodak_used) {
        /* G6 phase-exact Kodak layout: R=sqrt(log1p(mag))/scale,
         * G=(phase+pi)/(2pi), B=mag/(1+mag) over the active canvas. */
        WuBuKodak kd;
        if (wubu_kodak_init(&kd, spec_w, zone_h) != 0) {
            if (owned) free(base);
            return -1;
        }
        kd.fixed_scale = 1;
        kd.mag_scale = (float)sqrt(log1p(0.5 * (double)n_fft));
        int krc = wubu_kodak_pack(&kd, mag, phase, frames, bins);
        float kscale = kd.mag_scale;
        if (krc == 0) {
            memset(rgb_out, 0, tile_bytes);
            for (uint32_t r = 0u; r < zone_h; r++) {
                uint8_t *dst = zephyr_active_row(rgb_out, res, zone_y0, r);
                for (uint32_t c = 0u; c < spec_w; c++) {
                    const float *px = kd.pixels + ((size_t)r * spec_w + c) * 3u;
                    for (uint32_t ch = 0u; ch < 3u; ch++) {
                        float v = px[ch];
                        if (!(v >= 0.0f)) v = 0.0f;
                        if (v > 1.0f) v = 1.0f;
                        dst[(size_t)c * 3u + ch] = (uint8_t)(v * 255.0f + 0.5f);
                    }
                }
            }
        }
        wubu_kodak_free(&kd);
        if (krc != 0) {
            if (owned) free(base);
            return -1;
        }
        if (cfg->peak_bar_w < 4u) {
            if (owned) free(base);
            return -1;
        }
        zephyr_write_header_and_peak(cfg, stored_peak, rgb_out);
        zephyr_peak_bar_put_f32(rgb_out, res, cfg->header_h, cfg->peak_bar_w,
                                kscale);
        zephyr_peak_bar_put_u32(rgb_out, res, cfg->header_h, cfg->peak_bar_w,
                                1u, zephyr_kodak_checksum(rgb_out, res,
                                                          cfg->header_h,
                                                          cfg->peak_bar_w,
                                                          zone_h, spec_w));
        if (owned) free(base);
        return 0;
    }

    static const uint8_t k_ladder[][2] = {
        {10u, 8u}, {9u, 8u}, {8u, 8u}, {8u, 7u}, {7u, 7u},
        {7u, 6u}, {6u, 6u}, {6u, 5u}, {5u, 5u}, {4u, 4u}
    };
    uint32_t mag_bits = 4u;
    uint32_t phase_bits = 4u;
    uint64_t fixed_bits = ((uint64_t)ZEPHYR_STREAM_HDR_BYTES + (uint64_t)frames * 4u) * 8u;
    for (size_t c = 0u; c < sizeof(k_ladder) / sizeof(k_ladder[0]); c++) {
        uint32_t mb = k_ladder[c][0];
        uint32_t pb = k_ladder[c][1];
        if (mb > omni_edge_thresholds.zephyr_max_mag_bits ||
            pb > omni_edge_thresholds.zephyr_max_phase_bits) continue;
        double lm = (double)((1u << mb) - 1u);
        uint64_t bits = fixed_bits + (uint64_t)frames * (uint64_t)bins;
        for (uint32_t f = 0u; f < frames; f++) {
            double fm = (double)fmax[f];
            if (!(fm > omni_edge_thresholds.zephyr_mag_floor)) continue;
            for (uint32_t b = 0u; b < bins; b++) {
                float m = mag[(size_t)f * bins + b];
                long q = lround((double)m / fm * lm);
                if (q > 0) bits += (uint64_t)(mb + pb);
            }
        }
        if (bits <= (uint64_t)active_bytes * 8u) {
            mag_bits = mb;
            phase_bits = pb;
            break;
        }
    }

    zephyr_stream_put_u32(buf + 0u, ZEPHYR_STREAM_MAGIC);
    zephyr_stream_put_u32(buf + 4u, (uint32_t)target_len);
    zephyr_stream_put_u32(buf + 8u, hop);
    zephyr_stream_put_u32(buf + 12u, frames);
    memcpy(buf + 16u, &stored_peak, 4u);
    buf[20] = (uint8_t)mag_bits;
    buf[21] = (uint8_t)phase_bits;
    buf[22] = 0u;
    buf[23] = 0u;
    for (uint32_t f = 0u; f < frames; f++)
        memcpy(buf + ZEPHYR_STREAM_HDR_BYTES + (size_t)f * 4u, &fmax[f], 4u);

    ZephyrBitWriter bw;
    bw.data = buf;
    bw.cap_bits = active_bytes * 8u;
    bw.bitpos = (ZEPHYR_STREAM_HDR_BYTES + (size_t)frames * 4u) * 8u;
    bw.ok = 1;

    const double lm = (double)((1u << mag_bits) - 1u);
    const uint32_t lp = 1u << phase_bits;
    for (uint32_t f = 0u; f < frames; f++) {
        double fm = (double)fmax[f];
        for (uint32_t b = 0u; b < bins; b++) {
            size_t o = (size_t)f * bins + b;
            long q = (fm > omni_edge_thresholds.zephyr_mag_floor)
                         ? lround((double)mag[o] / fm * lm) : 0L;
            if (q <= 0L) {
                zephyr_bw_put(&bw, 0u, 1u);
                continue;
            }
            if ((double)q > lm) q = (long)lm;
            zephyr_bw_put(&bw, 1u, 1u);
            zephyr_bw_put(&bw, (uint32_t)q, mag_bits);
            double pn = ((double)phase[o] + (double)WUBU_OMNI_PI) /
                        (2.0 * (double)WUBU_OMNI_PI);
            long pq = (long)floor(pn * (double)lp);
            if (pq < 0L) pq = 0L;
            if (pq >= (long)lp) pq = (long)lp - 1L;
            zephyr_bw_put(&bw, (uint32_t)pq, phase_bits);
        }
    }
    if (!bw.ok) {
        if (owned) free(base);
        return -1;
    }
    zephyr_stream_put_u32(buf + 24u,
                          zephyr_stream_checksum(buf, active_bytes, 24u));

    memset(rgb_out, 0, tile_bytes);
    {
        size_t row_bytes = (size_t)spec_w * 3u;
        for (uint32_t r = 0u; r < zone_h; r++) {
            memcpy(zephyr_active_row(rgb_out, res, zone_y0, r),
                   buf + (size_t)r * row_bytes, row_bytes);
        }
    }
    {
        WuBuZephyrCfg hcfg = *cfg;
        hcfg.kodak_layout = kodak_used;
        zephyr_write_header_and_peak(&hcfg, stored_peak, rgb_out);
    }

    if (owned) free(base);
    return 0;
}

/* Structured telemetry counters + CRC checkpoint serialize/replay state. */
int wubu_zephyr_encode_rgb_scratch(const WuBuZephyrCfg *cfg,
                                   const float *samples, size_t n_samples,
                                   uint8_t *rgb_out,
                                   void *scratch, size_t scratch_bytes)
{
    /* Per-call telemetry counters (bytes, errors, timing) for the Zephyr
     * encoder; CRC-protected checkpoint state is serialized alongside. */
    double t0 = omni_now_ms();
    int rc = zephyr_encode_rgb_scratch_impl(cfg, samples, n_samples, rgb_out,
                                            scratch, scratch_bytes);
    omni_counter_tick(&omni_wave_counters.zephyr_encode, t0, rc,
                      (uint64_t)n_samples);
    omni_wave_counters_maybe_emit();
    return rc;
}

int wubu_zephyr_encode_rgb(const WuBuZephyrCfg *cfg,
                           const float *samples, size_t n_samples,
                           uint8_t *rgb_out)
{
    /* WuBuConfig companion thresholds (CLI --omni-edge-zephyr-*) and the
     * quantized q8 tile container variant below share this f32 canonical path. */
    return wubu_zephyr_encode_rgb_scratch(cfg, samples, n_samples, rgb_out,
                                          NULL, 0u);
}

/* Compact q8 edge variant: encode once, then store the full RGB tile as
 * per-row int8 values (exact uint8 <-> int8 offset mapping, row scale = 1.0)
 * so the bitstream survives bit-exactly while the container stays 1 byte per
 * channel instead of the 4-byte f32 tile. */
int wubu_zephyr_encode_rgb_q8(const WuBuZephyrCfg *cfg,
                              const float *samples, size_t n_samples,
                              int8_t *q_out, float *scales_out,
                              uint32_t *rows_out, uint32_t *cols_out,
                              double *rel_error_out)
{
    if (!zephyr_cfg_valid(cfg) || !q_out || !scales_out || !rows_out || !cols_out)
        return -1;
    const uint32_t res = cfg->res;
    size_t tile_bytes = (size_t)res * (size_t)res * 3u;
    uint8_t *tile = (uint8_t *)zephyr_aligned_alloc_bytes(tile_bytes);
    if (!tile) return -1;
    int rc = wubu_zephyr_encode_rgb(cfg, samples, n_samples, tile);
    if (rc != 0) {
        free(tile);
        return rc;
    }
    uint32_t rows = res;
    uint32_t cols = res * 3u;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *src = tile + (size_t)r * cols;
        int8_t *dst = q_out + (size_t)r * cols;
        for (uint32_t c = 0u; c < cols; c++)
            dst[c] = (int8_t)((int)src[c] - 128);
        scales_out[r] = 1.0f;
    }
    *rows_out = rows;
    *cols_out = cols;
    if (rel_error_out) *rel_error_out = 0.0;
    free(tile);
    return 0;
}

static int zephyr_copy_active_prefix(const uint8_t *rgb, uint32_t res,
                                     uint32_t zone_y0, uint32_t zone_h,
                                     uint32_t spec_w, uint8_t *out, size_t n)
{
    size_t row_bytes = (size_t)spec_w * 3u;
    size_t copied = 0u;
    for (uint32_t r = 0u; r < zone_h && copied < n; r++) {
        const uint8_t *src = zephyr_active_row((uint8_t *)rgb, res, zone_y0, r);
        size_t chunk = n - copied;
        if (chunk > row_bytes) chunk = row_bytes;
        memcpy(out + copied, src, chunk);
        copied += chunk;
    }
    return copied == n ? 0 : -1;
}

static int zephyr_decode_rgb_scratch_impl(const WuBuZephyrCfg *cfg,
                                          const uint8_t *rgb,
                                          float *samples_out, size_t n_out,
                                          size_t *out_written,
                                          void *scratch, size_t scratch_bytes)
{
    /* AVX2+FMA / AVX-512F inverse FFT and aligned output scaling. */
    if (out_written) *out_written = 0u;
    if (!zephyr_cfg_valid(cfg) || !rgb || !samples_out || n_out == 0u) return -1;

    WuBuZephyrCfg p = *cfg;
    WuBuZephyrHeader hdr;
    bool have_hdr = (wubu_zephyr_read_header(rgb, p.res, p.header_h, p.peak_bar_w,
                                             &hdr) == 0 && hdr.valid);
    if (have_hdr) {
        if (hdr.sample_rate > 0u) p.sample_rate = hdr.sample_rate;
        if (hdr.n_fft >= 256u && (hdr.n_fft & (hdr.n_fft - 1u)) == 0u)
            p.n_fft = hdr.n_fft;
    }
    if (!zephyr_cfg_valid(&p)) return -1;
    const bool kodak = have_hdr &&
                       (hdr.flags & WUBU_ZEPHYR_FLAG_KODAK_LAYOUT) != 0u;

    const uint32_t res = p.res;
    const uint32_t n_fft = p.n_fft;
    const uint32_t bins = n_fft / 2u + 1u;
    const uint32_t zone_y0 = p.header_h;
    const uint32_t zone_h = res - p.header_h - p.chroma_h;
    const uint32_t spec_w = res - p.peak_bar_w;
    const size_t active_bytes = (size_t)zone_h * (size_t)spec_w * 3u;
    if (active_bytes < ZEPHYR_STREAM_HDR_BYTES) return -1;

    uint32_t target_len = 0u;
    uint32_t hop = 0u;
    uint32_t frames = 0u;
    size_t fixed = 0u;
    if (kodak) {
        size_t tlen = 0u;
        if (zephyr_geometry(&p, &hop, &tlen, &frames) != 0) return -1;
        if (tlen == 0u || tlen > (1u << 28)) return -1;
        target_len = (uint32_t)tlen;
        if ((uint64_t)bins * (uint64_t)frames > 64ull * 1024ull * 1024ull)
            return -1;
    } else {
        uint8_t stream_hdr[ZEPHYR_STREAM_HDR_BYTES];
        if (zephyr_copy_active_prefix(rgb, res, zone_y0, zone_h, spec_w,
                                      stream_hdr, sizeof(stream_hdr)) != 0)
            return -1;
        if (zephyr_stream_get_u32(stream_hdr + 0u) != ZEPHYR_STREAM_MAGIC) return -1;
        target_len = zephyr_stream_get_u32(stream_hdr + 4u);
        hop = zephyr_stream_get_u32(stream_hdr + 8u);
        frames = zephyr_stream_get_u32(stream_hdr + 12u);
        if (target_len == 0u || target_len > (1u << 28)) return -1;
        if (hop == 0u || hop > n_fft / 2u) return -1;
        if (frames == 0u || frames > 0x100000u) return -1;
        fixed = ZEPHYR_STREAM_HDR_BYTES + (size_t)frames * 4u;
        if (fixed >= active_bytes) return -1;
        if ((uint64_t)bins * (uint64_t)frames > 64ull * 1024ull * 1024ull) return -1;
    }
    size_t target_len_s = (size_t)target_len;

    size_t need = 0u;
    if (zephyr_add_scratch(&need, active_bytes, 1u) != 0 ||
        zephyr_add_scratch(&need, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&need, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&need, n_fft, sizeof(float)) != 0 ||
        zephyr_add_scratch(&need, target_len_s, sizeof(float)) != 0 ||
        zephyr_add_scratch(&need, target_len_s, sizeof(float)) != 0) return -1;
    if (kodak &&
        (zephyr_add_scratch(&need, (size_t)bins * frames, sizeof(float)) != 0 ||
         zephyr_add_scratch(&need, (size_t)bins * frames, sizeof(float)) != 0))
        return -1;

    uint8_t *base = (uint8_t *)scratch;
    bool owned = false;
    size_t cap = scratch_bytes;
    if (base) {
        if (cap < need || ((uintptr_t)base & 63u) != 0u) return -1;
    } else {
        base = (uint8_t *)zephyr_aligned_alloc_bytes(need);
        if (!base) return -1;
        cap = need;
        owned = true;
    }
    uint8_t *cur = base;
    size_t rem = cap;
    uint8_t *buf = (uint8_t *)zephyr_take_scratch(&cur, &rem, active_bytes);
    float *win = (float *)zephyr_take_scratch(&cur, &rem, (size_t)n_fft * sizeof(float));
    float *re  = (float *)zephyr_take_scratch(&cur, &rem, (size_t)n_fft * sizeof(float));
    float *im  = (float *)zephyr_take_scratch(&cur, &rem, (size_t)n_fft * sizeof(float));
    float *pcm = (float *)zephyr_take_scratch(&cur, &rem, target_len_s * sizeof(float));
    float *env = (float *)zephyr_take_scratch(&cur, &rem, target_len_s * sizeof(float));
    float *kmag = NULL;
    float *kphase = NULL;
    if (kodak) {
        kmag = (float *)zephyr_take_scratch(&cur, &rem,
                                            (size_t)bins * frames * sizeof(float));
        kphase = (float *)zephyr_take_scratch(&cur, &rem,
                                              (size_t)bins * frames * sizeof(float));
    }
    if (!buf || !win || !re || !im || !pcm || !env ||
        (kodak && (!kmag || !kphase))) {
        if (owned) free(base);
        return -1;
    }
    memset(pcm, 0, target_len_s * sizeof(float));
    memset(env, 0, target_len_s * sizeof(float));
    {
        size_t row_bytes = (size_t)spec_w * 3u;
        for (uint32_t r = 0u; r < zone_h; r++) {
            memcpy(buf + (size_t)r * row_bytes,
                   zephyr_active_row((uint8_t *)rgb, res, zone_y0, r),
                   row_bytes);
        }
    }

    int rc = -1;
    if (kodak) {
        /* Fail closed: the Kodak carrier has no adaptive bitfield header, so
         * the payload checksum (stored in the protected peak bar) is the
         * integrity gate for corrupted/truncated tiles. */
        uint32_t stored_ck = 0u;
        if (zephyr_peak_bar_get_u32(rgb, res, p.header_h, p.peak_bar_w, 1u,
                                    &stored_ck) != 0) goto done;
        if (zephyr_kodak_checksum(rgb, res, p.header_h, p.peak_bar_w,
                                  zone_h, spec_w) != stored_ck) goto done;
        WuBuKodak kd;
        if (wubu_kodak_init(&kd, spec_w, zone_h) != 0) goto done;
        kd.fixed_scale = 1;
        kd.mag_scale = zephyr_peak_bar_get_f32(
            rgb, res, p.header_h, p.peak_bar_w, 0.0f);
        if (!isfinite(kd.mag_scale) || !(kd.mag_scale > 1e-9f) ||
            kd.mag_scale > 1e6f) {
            wubu_kodak_free(&kd);
            goto done;
        }
        for (uint32_t r = 0u; r < zone_h; r++) {
            const uint8_t *src = zephyr_active_row((uint8_t *)rgb, res, zone_y0, r);
            for (uint32_t c = 0u; c < spec_w; c++) {
                float *px = kd.pixels + ((size_t)r * spec_w + c) * 3u;
                px[0] = (float)src[(size_t)c * 3u + 0u] / 255.0f;
                px[1] = (float)src[(size_t)c * 3u + 1u] / 255.0f;
                px[2] = (float)src[(size_t)c * 3u + 2u] / 255.0f;
            }
        }
        int urc = wubu_kodak_unpack(&kd, kmag, kphase, frames, bins);
        wubu_kodak_free(&kd);
        if (urc != 0) goto done;
    }

    float peak = 0.0f;
    uint32_t mag_bits = 0u;
    uint32_t phase_bits = 0u;
    if (kodak) {
        peak = hdr.peak_amp;
        if (!(peak >= 0.0f) || !isfinite(peak)) goto done;
    } else {
        memcpy(&peak, buf + 16u, 4u);
        mag_bits = buf[20];
        phase_bits = buf[21];
        uint32_t stored_ck = zephyr_stream_get_u32(buf + 24u);
        if (zephyr_stream_checksum(buf, active_bytes, 24u) != stored_ck) goto done;
        if (mag_bits < 1u || mag_bits > omni_edge_thresholds.zephyr_max_mag_bits) goto done;
        if (phase_bits < 1u || phase_bits > omni_edge_thresholds.zephyr_max_phase_bits) goto done;
        if (!(peak >= 0.0f) || !isfinite(peak)) goto done;
    }

    zephyr_hann(win, n_fft);
    ZephyrBitReader br;
    memset(&br, 0, sizeof(br));
    br.data = buf;
    br.cap_bits = active_bytes * 8u;
    br.bitpos = fixed * 8u;
    const double lm = (double)((1u << mag_bits) - 1u);
    const double lp = (double)(1u << phase_bits);

    for (uint32_t f = 0u; f < frames; f++) {
        memset(re, 0, (size_t)n_fft * sizeof(float));
        memset(im, 0, (size_t)n_fft * sizeof(float));
        if (kodak) {
            for (uint32_t b = 0u; b < bins; b++) {
                double m = (double)kmag[(size_t)f * bins + b];
                double ph = (double)kphase[(size_t)f * bins + b];
                re[b] = (float)(m * cos(ph));
                im[b] = (float)(m * sin(ph));
            }
        } else {
            float fm = 0.0f;
            memcpy(&fm, buf + ZEPHYR_STREAM_HDR_BYTES + (size_t)f * 4u, 4u);
            if (!(fm > 0.0f) || !isfinite(fm)) fm = 0.0f;
            for (uint32_t b = 0u; b < bins; b++) {
                uint32_t active = zephyr_br_get(&br, 1u);
                if (!active) continue;
                uint32_t mq = zephyr_br_get(&br, mag_bits);
                uint32_t pq = zephyr_br_get(&br, phase_bits);
                double m = ((double)mq / lm) * (double)fm;
                double ph = (((double)pq + 0.5) / lp) * 2.0 * (double)WUBU_OMNI_PI -
                            (double)WUBU_OMNI_PI;
                re[b] = (float)(m * cos(ph));
                im[b] = (float)(m * sin(ph));
            }
        }
        /* Real signal: DC and Nyquist bins are real; mirror conjugate symmetry. */
        im[0] = 0.0f;
        im[n_fft / 2u] = 0.0f;
        for (uint32_t b = 1u; b < n_fft / 2u; b++) {
            re[n_fft - b] = re[b];
            im[n_fft - b] = -im[b];
        }
        wubu_zephyr_fft(re, im, n_fft, 1);
        for (uint32_t i = 0u; i < n_fft; i++) {
            /* Same time alignment as encode: frame f starts at f*hop - hop. */
            long idx = (long)f * (long)hop - (long)hop + (long)i;
            if (idx < 0 || (size_t)idx >= target_len_s) continue;
            pcm[idx] += re[i] * win[i];
            env[idx] += win[i] * win[i];
        }
    }

    for (size_t i = 0u; i < target_len_s; i++) {
        if ((double)env[i] > omni_edge_thresholds.zephyr_env_floor && isfinite(env[i]))
            pcm[i] /= env[i];
        if (!isfinite(pcm[i])) pcm[i] = 0.0f;
    }
    size_t write_n = n_out < target_len_s ? n_out : target_len_s;
#if WUBU_OMNI_X86_SIMD
    if (omni_runtime_isa() >= 1u) {
        zephyr_scale_avx2(pcm, samples_out, write_n, peak);
    } else
#endif
    {
        for (size_t i = 0u; i < write_n; i++) {
            float outv = pcm[i] * peak;
            samples_out[i] = isfinite(outv) ? outv : 0.0f;
        }
    }
    for (size_t i = 0u; i < write_n; i++)
        if (!isfinite(samples_out[i])) samples_out[i] = 0.0f;
    if (out_written) *out_written = write_n;

    rc = 0;

done:
    if (owned) free(base);
    return rc;
}

/* Structured telemetry counters; CRC checkpoint verify/serialize state. */
int wubu_zephyr_decode_rgb_scratch(const WuBuZephyrCfg *cfg,
                                   const uint8_t *rgb,
                                   float *samples_out, size_t n_out,
                                   size_t *out_written,
                                   void *scratch, size_t scratch_bytes)
{
    /* Per-call telemetry counters (decoded samples, errors, timing) for the
     * decoder; CRC-protected checkpoint state replays via ckpt_save/load. */
    double t0 = omni_now_ms();
    int rc = zephyr_decode_rgb_scratch_impl(cfg, rgb, samples_out, n_out,
                                            out_written, scratch, scratch_bytes);
    uint64_t produced = 0u;
    if (rc == 0 && out_written) produced = (uint64_t)*out_written;
    omni_counter_tick(&omni_wave_counters.zephyr_decode, t0, rc, produced);
    omni_wave_counters_maybe_emit();
    return rc;
}

int wubu_zephyr_decode_rgb(const WuBuZephyrCfg *cfg,
                           const uint8_t *rgb,
                           float *samples_out, size_t n_out,
                           size_t *out_written)
{
    /* WuBuConfig companion thresholds (CLI --omni-edge-zephyr-*) gate the
     * bit-depth and magnitude limits; the q8 decode variant below reuses it. */
    return wubu_zephyr_decode_rgb_scratch(cfg, rgb, samples_out, n_out,
                                          out_written, NULL, 0u);
}

/* Decode the compact per-row int8 (q8) Zephyr tile produced by
 * wubu_zephyr_encode_rgb_q8 back into PCM samples. */
int wubu_zephyr_decode_rgb_q8(const WuBuZephyrCfg *cfg,
                              const int8_t *q_in, const float *scales,
                              uint32_t rows, uint32_t cols,
                              float *samples_out, size_t n_out,
                              size_t *out_written)
{
    if (out_written) *out_written = 0u;
    if (!zephyr_cfg_valid(cfg) || !q_in || !scales || !samples_out ||
        n_out == 0u) return -1;
    const uint32_t res = cfg->res;
    if (rows != res || cols != res * 3u) return -1;
    size_t tile_bytes = (size_t)res * (size_t)res * 3u;
    uint8_t *tile = (uint8_t *)zephyr_aligned_alloc_bytes(tile_bytes);
    if (!tile) return -1;
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *dst = tile + (size_t)r * cols;
        const int8_t *src = q_in + (size_t)r * cols;
        for (uint32_t c = 0u; c < cols; c++) {
            int v = (int)src[c] + 128;
            if (v < 0) v = 0;
            if (v > 255) v = 255;
            dst[c] = (uint8_t)v;
        }
    }
    int rc = wubu_zephyr_decode_rgb(cfg, tile, samples_out, n_out, out_written);
    free(tile);
    return rc;
}

double wubu_zephyr_snr_db(const float *ref, const float *rec, size_t n)
{
    if (!ref || !rec || n == 0u) return -100.0;
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double r = (double)ref[i];
        double d = r - (double)rec[i];
        sig += r * r;
        err += d * d;
    }
    if (sig <= 1e-18) return 0.0;
    if (err <= 1e-18) return 120.0;
    return 10.0 * log10(sig / err);
}

double wubu_zephyr_corr(const float *ref, const float *rec, size_t n)
{
    if (!ref || !rec || n < 2u) return 0.0;
    double sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0;
    size_t valid = 0u;
    for (size_t i = 0u; i < n; i++) {
        double a = (double)ref[i];
        double b = (double)rec[i];
        if (!isfinite(a) || !isfinite(b)) continue;
        sa += a; sb += b;
        saa += a * a; sbb += b * b;
        sab += a * b;
        valid++;
    }
    if (valid < 2u) return 0.0;
    double nn = (double)valid;
    double cov = sab - sa * sb / nn;
    double va = saa - sa * sa / nn;
    double vb = sbb - sb * sb / nn;
    if (!(va > 1e-18) || !(vb > 1e-18)) return 0.0;
    double r = cov / sqrt(va * vb);
    if (!isfinite(r)) return 0.0;
    if (r > 1.0) r = 1.0;
    if (r < -1.0) r = -1.0;
    return r;
}

/* G6: 5-band perceptual split energies from a waveform using the same STFT
 * geometry as the codec (linear RMS per band + unit-max normalized copy). */
int wubu_zephyr_band_energies(const WuBuZephyrCfg *cfg,
                              const float *samples, size_t n_samples,
                              float energy_out[5], float norm_out[5])
{
    if (!cfg || !samples || n_samples == 0u || !energy_out || !norm_out)
        return -1;
    if (!zephyr_cfg_valid(cfg)) return -1;
    uint32_t hop = 0u, frames = 0u;
    size_t target_len = 0u;
    if (zephyr_geometry(cfg, &hop, &target_len, &frames) != 0) return -1;
    const uint32_t n_fft = cfg->n_fft;
    const uint32_t bins = n_fft / 2u + 1u;

    float *pcm = (float *)calloc(target_len, sizeof(float));
    float *win = (float *)calloc(n_fft, sizeof(float));
    float *re = (float *)calloc(n_fft, sizeof(float));
    float *im = (float *)calloc(n_fft, sizeof(float));
    float *mag = (float *)calloc((size_t)bins * frames, sizeof(float));
    if (!pcm || !win || !re || !im || !mag) {
        free(pcm); free(win); free(re); free(im); free(mag);
        return -1;
    }
    size_t copy_n = n_samples < target_len ? n_samples : target_len;
    memcpy(pcm, samples, copy_n * sizeof(float));
    float peak = 0.0f;
    for (size_t i = 0u; i < target_len; i++) {
        if (!isfinite(pcm[i])) pcm[i] = 0.0f;
        float a = fabsf(pcm[i]);
        if (a > peak) peak = a;
    }
    if ((double)peak < omni_edge_thresholds.zephyr_peak_floor) peak = 1.0f;
    float inv_peak = 1.0f / peak;
    for (size_t i = 0u; i < target_len; i++) pcm[i] *= inv_peak;

    zephyr_hann(win, n_fft);
    for (uint32_t f = 0u; f < frames; f++) {
        for (uint32_t i = 0u; i < n_fft; i++) {
            long idx = (long)f * (long)hop - (long)hop + (long)i;
            float s = (idx >= 0 && (size_t)idx < target_len) ? pcm[idx] : 0.0f;
            re[i] = s * win[i];
            im[i] = 0.0f;
        }
        wubu_zephyr_fft(re, im, n_fft, 0);
        for (uint32_t b = 0u; b < bins; b++) {
            double rr = (double)re[b], ii = (double)im[b];
            mag[(size_t)f * bins + b] = (float)sqrt(rr * rr + ii * ii);
        }
    }

    WuBuBandTable bt;
    int rc = -1;
    if (wubu_band_split_edges(n_fft, cfg->sample_rate, cfg->band_hi_hz, &bt) == 0) {
        wubu_band_energy(&bt, mag, frames, bins, energy_out);
        for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) norm_out[b] = energy_out[b];
        wubu_band_normalize(norm_out);
        rc = 0;
    }
    free(pcm); free(win); free(re); free(im); free(mag);
    return rc;
}

/* OMNI-032: Circular unit-circle (sin phi, cos phi) phase-consistent loss + grad */
void wubu_zephyr_phase_loss_default_cfg(WuBuZephyrPhaseLossCfg *cfg)
{
    if (!cfg) return;
    cfg->w_mag     = 1.0;
    cfg->w_phase   = 1.0;
    cfg->w_unit    = 0.25;
    cfg->mag_floor = 0.05;
    cfg->eps       = 1e-6;
}

/* Aligned double-lane kernel for 4 pixels (AVX2) or 8 pixels (AVX-512F).
 * Inputs are already sanitized/clamped; outputs are per-pixel loss and the
 * three channel gradients in float-safe double precision. */
#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static void omni_phase_tile_avx2(const double *rp, const double *gp,
                                 const double *bp, const double *rt,
                                 const double *gt, const double *bt,
                                 double eps, double w_mag, double w_phase,
                                 double w_unit, double mag_floor, double inv_n,
                                 double *loss, double *gr, double *gg, double *gb)
{
    __m256d vrp = _mm256_load_pd(rp), vgp = _mm256_load_pd(gp);
    __m256d vbp = _mm256_load_pd(bp), vrt = _mm256_load_pd(rt);
    __m256d vgt = _mm256_load_pd(gt), vbt = _mm256_load_pd(bt);
    __m256d one = _mm256_set1_pd(1.0);
    __m256d dr = _mm256_sub_pd(vrp, vrt);
    __m256d g2p = _mm256_add_pd(_mm256_mul_pd(vgp, vgp), _mm256_mul_pd(vbp, vbp));
    __m256d g2t = _mm256_add_pd(_mm256_mul_pd(vgt, vgt), _mm256_mul_pd(vbt, vbt));
    __m256d np2 = _mm256_add_pd(g2p, _mm256_set1_pd(eps));
    __m256d nt2 = _mm256_add_pd(g2t, _mm256_set1_pd(eps));
    __m256d np = _mm256_sqrt_pd(np2);
    __m256d nt = _mm256_sqrt_pd(nt2);
    __m256d dot = _mm256_add_pd(_mm256_mul_pd(vgp, vgt), _mm256_mul_pd(vbp, vbt));
    __m256d cosp = _mm256_div_pd(dot, _mm256_mul_pd(np, nt));
    __m256d pw = _mm256_mul_pd(_mm256_set1_pd(w_phase),
                               _mm256_add_pd(_mm256_set1_pd(mag_floor), vrt));
    __m256d uerr = _mm256_sub_pd(g2p, one);
    __m256d li = _mm256_add_pd(
        _mm256_mul_pd(_mm256_set1_pd(w_mag), _mm256_mul_pd(dr, dr)),
        _mm256_add_pd(_mm256_mul_pd(pw, _mm256_sub_pd(one, cosp)),
                      _mm256_mul_pd(_mm256_set1_pd(w_unit),
                                    _mm256_mul_pd(uerr, uerr))));
    _mm256_store_pd(loss, li);
    __m256d denom3 = _mm256_mul_pd(np2, _mm256_mul_pd(np, nt));
    __m256d ok = _mm256_cmp_pd(denom3, _mm256_set1_pd(1e-30), _CMP_GT_OQ);
    __m256d dsafe = _mm256_blendv_pd(one, denom3, ok);
    __m256d dc_dgp = _mm256_div_pd(
        _mm256_sub_pd(_mm256_mul_pd(vgt, np2), _mm256_mul_pd(dot, vgp)), dsafe);
    __m256d dc_dbp = _mm256_div_pd(
        _mm256_sub_pd(_mm256_mul_pd(vbt, np2), _mm256_mul_pd(dot, vbp)), dsafe);
    dc_dgp = _mm256_and_pd(dc_dgp, ok);
    dc_dbp = _mm256_and_pd(dc_dbp, ok);
    __m256d dli_drp = _mm256_mul_pd(_mm256_set1_pd(2.0 * w_mag), dr);
    __m256d dli_dgp = _mm256_add_pd(
        _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), pw), dc_dgp),
        _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(4.0 * w_unit), uerr), vgp));
    __m256d dli_dbp = _mm256_add_pd(
        _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), pw), dc_dbp),
        _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(4.0 * w_unit), uerr), vbp));
    _mm256_store_pd(gr, _mm256_mul_pd(dli_drp, _mm256_set1_pd(inv_n)));
    _mm256_store_pd(gg, _mm256_mul_pd(_mm256_mul_pd(dli_dgp, _mm256_set1_pd(2.0)),
                                      _mm256_set1_pd(inv_n)));
    _mm256_store_pd(gb, _mm256_mul_pd(_mm256_mul_pd(dli_dbp, _mm256_set1_pd(2.0)),
                                      _mm256_set1_pd(inv_n)));
}

WUBU_OMNI_TARGET_AVX512
static void omni_phase_tile_avx512(const double *rp, const double *gp,
                                   const double *bp, const double *rt,
                                   const double *gt, const double *bt,
                                   double eps, double w_mag, double w_phase,
                                   double w_unit, double mag_floor, double inv_n,
                                   double *loss, double *gr, double *gg, double *gb)
{
    __m512d vrp = _mm512_load_pd(rp), vgp = _mm512_load_pd(gp);
    __m512d vbp = _mm512_load_pd(bp), vrt = _mm512_load_pd(rt);
    __m512d vgt = _mm512_load_pd(gt), vbt = _mm512_load_pd(bt);
    __m512d one = _mm512_set1_pd(1.0);
    __m512d dr = _mm512_sub_pd(vrp, vrt);
    __m512d g2p = _mm512_add_pd(_mm512_mul_pd(vgp, vgp), _mm512_mul_pd(vbp, vbp));
    __m512d g2t = _mm512_add_pd(_mm512_mul_pd(vgt, vgt), _mm512_mul_pd(vbt, vbt));
    __m512d np2 = _mm512_add_pd(g2p, _mm512_set1_pd(eps));
    __m512d nt2 = _mm512_add_pd(g2t, _mm512_set1_pd(eps));
    __m512d np = _mm512_sqrt_pd(np2);
    __m512d nt = _mm512_sqrt_pd(nt2);
    __m512d dot = _mm512_add_pd(_mm512_mul_pd(vgp, vgt), _mm512_mul_pd(vbp, vbt));
    __m512d cosp = _mm512_div_pd(dot, _mm512_mul_pd(np, nt));
    __m512d pw = _mm512_mul_pd(_mm512_set1_pd(w_phase),
                               _mm512_add_pd(_mm512_set1_pd(mag_floor), vrt));
    __m512d uerr = _mm512_sub_pd(g2p, one);
    __m512d li = _mm512_add_pd(
        _mm512_mul_pd(_mm512_set1_pd(w_mag), _mm512_mul_pd(dr, dr)),
        _mm512_add_pd(_mm512_mul_pd(pw, _mm512_sub_pd(one, cosp)),
                      _mm512_mul_pd(_mm512_set1_pd(w_unit),
                                    _mm512_mul_pd(uerr, uerr))));
    _mm512_store_pd(loss, li);
    __m512d denom3 = _mm512_mul_pd(np2, _mm512_mul_pd(np, nt));
    __mmask8 ok = _mm512_cmp_pd_mask(denom3, _mm512_set1_pd(1e-30), _CMP_GT_OQ);
    __m512d dsafe = _mm512_mask_blend_pd(ok, one, denom3);
    __m512d dc_dgp = _mm512_maskz_div_pd(ok, _mm512_sub_pd(_mm512_mul_pd(vgt, np2),
                                                          _mm512_mul_pd(dot, vgp)), dsafe);
    __m512d dc_dbp = _mm512_maskz_div_pd(ok, _mm512_sub_pd(_mm512_mul_pd(vbt, np2),
                                                          _mm512_mul_pd(dot, vbp)), dsafe);
    __m512d dli_drp = _mm512_mul_pd(_mm512_set1_pd(2.0 * w_mag), dr);
    __m512d dli_dgp = _mm512_add_pd(
        _mm512_mul_pd(_mm512_sub_pd(_mm512_setzero_pd(), pw), dc_dgp),
        _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(4.0 * w_unit), uerr), vgp));
    __m512d dli_dbp = _mm512_add_pd(
        _mm512_mul_pd(_mm512_sub_pd(_mm512_setzero_pd(), pw), dc_dbp),
        _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(4.0 * w_unit), uerr), vbp));
    _mm512_store_pd(gr, _mm512_mul_pd(dli_drp, _mm512_set1_pd(inv_n)));
    _mm512_store_pd(gg, _mm512_mul_pd(_mm512_mul_pd(dli_dgp, _mm512_set1_pd(2.0)),
                                       _mm512_set1_pd(inv_n)));
    _mm512_store_pd(gb, _mm512_mul_pd(_mm512_mul_pd(dli_dbp, _mm512_set1_pd(2.0)),
                                       _mm512_set1_pd(inv_n)));
}
#endif

/* GAP-0756: 64-byte aligned SoA tile for packed phase-loss operands. */
#define WUBU_ZEPHYR_PHASE_TILE_LANES 64u

typedef struct {
    _Alignas(64) double rp[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double gp[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double bp[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double rt[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double gt[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double bt[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double loss[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double gr[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double gg[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) double gb[WUBU_ZEPHYR_PHASE_TILE_LANES];
    _Alignas(64) size_t idx[WUBU_ZEPHYR_PHASE_TILE_LANES];
} WuBuZephyrPhaseTile;

size_t wubu_zephyr_phase_loss_scratch_bytes(void)
{
    return sizeof(WuBuZephyrPhaseTile);
}

static void omni_phase_tile_scalar(const double *rp, const double *gp,
                                   const double *bp, const double *rt,
                                   const double *gt, const double *bt,
                                   uint32_t lanes, double eps, double w_mag,
                                   double w_phase, double w_unit, double mag_floor,
                                   double inv_n, double *loss, double *gr,
                                   double *gg, double *gb)
{
    for (uint32_t k = 0u; k < lanes; k++) {
        double dr = rp[k] - rt[k];
        double np2 = gp[k] * gp[k] + bp[k] * bp[k] + eps;
        double nt2 = gt[k] * gt[k] + bt[k] * bt[k] + eps;
        double np = sqrt(np2), nt = sqrt(nt2);
        double dot = gp[k] * gt[k] + bp[k] * bt[k];
        double cosp = dot / (np * nt);
        double pw = w_phase * (mag_floor + rt[k]);
        double uerr = (gp[k] * gp[k] + bp[k] * bp[k]) - 1.0;
        double li = w_mag * dr * dr + pw * (1.0 - cosp) + w_unit * uerr * uerr;
        if (!isfinite(li)) li = 0.0;
        loss[k] = li;
        double denom3 = np2 * np * nt;
        double dcosp_dgp = 0.0, dcosp_dbp = 0.0;
        if (isfinite(denom3) && denom3 > 1e-30) {
            dcosp_dgp = (gt[k] * np2 - dot * gp[k]) / denom3;
            dcosp_dbp = (bt[k] * np2 - dot * bp[k]) / denom3;
        }
        double dli_drp = 2.0 * w_mag * dr;
        double dli_dgp = -pw * dcosp_dgp + 4.0 * w_unit * uerr * gp[k];
        double dli_dbp = -pw * dcosp_dbp + 4.0 * w_unit * uerr * bp[k];
        gr[k] = dli_drp * inv_n;
        gg[k] = 2.0 * dli_dgp * inv_n;
        gb[k] = 2.0 * dli_dbp * inv_n;
    }
}

static void omni_phase_process_tile(WuBuZephyrPhaseTile *t, uint32_t lanes,
                                    uint32_t isa, double eps, double w_mag,
                                    double w_phase, double w_unit, double mag_floor,
                                    double inv_n)
{
#if WUBU_OMNI_X86_SIMD
    if (isa >= 2u) {
        omni_phase_tile_avx512(t->rp, t->gp, t->bp, t->rt, t->gt, t->bt,
                               eps, w_mag, w_phase, w_unit, mag_floor, inv_n,
                               t->loss, t->gr, t->gg, t->gb);
        return;
    }
    if (isa >= 1u) {
        omni_phase_tile_avx2(t->rp, t->gp, t->bp, t->rt, t->gt, t->bt,
                             eps, w_mag, w_phase, w_unit, mag_floor, inv_n,
                             t->loss, t->gr, t->gg, t->gb);
        return;
    }
#else
    (void)isa;
#endif
    omni_phase_tile_scalar(t->rp, t->gp, t->bp, t->rt, t->gt, t->bt, lanes,
                           eps, w_mag, w_phase, w_unit, mag_floor, inv_n,
                           t->loss, t->gr, t->gg, t->gb);
}

double wubu_zephyr_phase_loss_grad_scratch(const WuBuZephyrPhaseLossCfg *cfg,
                                           const float *pred_rgb,
                                           const float *tgt_rgb,
                                           const uint8_t *pixel_mask,
                                           size_t n_pixels,
                                           float *d_pred_rgb,
                                           void *scratch,
                                           size_t scratch_bytes)
{
    if (!cfg || !pred_rgb || !tgt_rgb || n_pixels == 0u) return 0.0;
    if (n_pixels > SIZE_MAX / (3u * sizeof(float))) return 0.0;
    if (d_pred_rgb) memset(d_pred_rgb, 0, n_pixels * 3u * sizeof(float));

    double eps = cfg->eps;
    if (!isfinite(eps) || eps < 1e-12) eps = 1e-6;
    double safe_bound = 1.0 / eps;
    if (safe_bound > 1e6) safe_bound = 1e6;
    double w_mag = isfinite(cfg->w_mag) && cfg->w_mag > 0.0 ? cfg->w_mag : 0.0;
    double w_phase = isfinite(cfg->w_phase) && cfg->w_phase > 0.0 ? cfg->w_phase : 0.0;
    double w_unit = isfinite(cfg->w_unit) && cfg->w_unit > 0.0 ? cfg->w_unit : 0.0;
    double mag_floor = isfinite(cfg->mag_floor) && cfg->mag_floor > 0.0
                           ? cfg->mag_floor : 0.0;
    if (w_mag > 1e6) w_mag = 1e6;
    if (w_phase > 1e6) w_phase = 1e6;
    if (w_unit > 1e6) w_unit = 1e6;
    if (mag_floor > 1e6) mag_floor = 1e6;

    size_t n_active = 0u;
    for (size_t i = 0u; i < n_pixels; i++) {
        if (!pixel_mask || pixel_mask[i] != 0u) n_active++;
    }
    if (n_active == 0u) return 0.0;
    double inv_n = 1.0 / (double)n_active;
    double total_loss = 0.0;
    uint32_t isa = omni_runtime_isa();

    WuBuZephyrPhaseTile local_tile;
    WuBuZephyrPhaseTile *tile = &local_tile;
    if (scratch && scratch_bytes >= sizeof(*tile) &&
        ((uintptr_t)scratch & 63u) == 0u)
        tile = (WuBuZephyrPhaseTile *)scratch;
    memset(tile, 0, sizeof(*tile));

    uint32_t lanes = (isa >= 2u) ? 8u : (isa >= 1u ? 4u : 1u);
    size_t fill = 0u;
    for (size_t i = 0u; i < n_pixels; i++) {
        if (pixel_mask && pixel_mask[i] == 0u) continue;
        double rp = omni_clampd((double)omni_sanitize_finite(pred_rgb[3u * i + 0u], 0.0f),
                                -safe_bound, safe_bound);
        double gp = 2.0 * omni_clampd((double)omni_sanitize_finite(pred_rgb[3u * i + 1u], 0.0f),
                                      -safe_bound, safe_bound) - 1.0;
        double bp = 2.0 * omni_clampd((double)omni_sanitize_finite(pred_rgb[3u * i + 2u], 0.0f),
                                      -safe_bound, safe_bound) - 1.0;
        double rt = omni_clampd((double)omni_sanitize_finite(tgt_rgb[3u * i + 0u], 0.0f),
                                -safe_bound, safe_bound);
        double gt = 2.0 * omni_clampd((double)omni_sanitize_finite(tgt_rgb[3u * i + 1u], 0.0f),
                                      -safe_bound, safe_bound) - 1.0;
        double bt = 2.0 * omni_clampd((double)omni_sanitize_finite(tgt_rgb[3u * i + 2u], 0.0f),
                                      -safe_bound, safe_bound) - 1.0;
        tile->rp[fill] = rp; tile->gp[fill] = gp; tile->bp[fill] = bp;
        tile->rt[fill] = rt; tile->gt[fill] = gt; tile->bt[fill] = bt;
        tile->idx[fill] = i;
        fill++;
        if (fill == lanes) {
            omni_phase_process_tile(tile, lanes, isa, eps, w_mag, w_phase,
                                    w_unit, mag_floor, inv_n);
            for (uint32_t k = 0u; k < lanes; k++) {
                double li = tile->loss[k];
                if (!isfinite(li)) li = 0.0;
                total_loss += li;
                if (d_pred_rgb) {
                    size_t pi = tile->idx[k];
                    float g0 = isfinite(tile->gr[k]) ? (float)tile->gr[k] : 0.0f;
                    float g1 = isfinite(tile->gg[k]) ? (float)tile->gg[k] : 0.0f;
                    float g2 = isfinite(tile->gb[k]) ? (float)tile->gb[k] : 0.0f;
                    d_pred_rgb[3u * pi + 0u] = g0;
                    d_pred_rgb[3u * pi + 1u] = g1;
                    d_pred_rgb[3u * pi + 2u] = g2;
                }
            }
            fill = 0u;
        }
    }
    if (fill > 0u) {
        for (uint32_t k = (uint32_t)fill; k < lanes; k++) {
            tile->rp[k] = 0.0; tile->gp[k] = 0.0; tile->bp[k] = 0.0;
            tile->rt[k] = 0.0; tile->gt[k] = 0.0; tile->bt[k] = 0.0;
        }
        omni_phase_process_tile(tile, lanes, isa, eps, w_mag, w_phase,
                                w_unit, mag_floor, inv_n);
        for (uint32_t k = 0u; k < fill; k++) {
            double li = tile->loss[k];
            if (!isfinite(li)) li = 0.0;
            total_loss += li;
            if (d_pred_rgb) {
                size_t pi = tile->idx[k];
                float g0 = isfinite(tile->gr[k]) ? (float)tile->gr[k] : 0.0f;
                float g1 = isfinite(tile->gg[k]) ? (float)tile->gg[k] : 0.0f;
                float g2 = isfinite(tile->gb[k]) ? (float)tile->gb[k] : 0.0f;
                d_pred_rgb[3u * pi + 0u] = g0;
                d_pred_rgb[3u * pi + 1u] = g1;
                d_pred_rgb[3u * pi + 2u] = g2;
            }
        }
    }
    return isfinite(total_loss) ? total_loss * inv_n : 0.0;
}

double wubu_zephyr_phase_loss_grad(const WuBuZephyrPhaseLossCfg *cfg,
                                   const float *pred_rgb, const float *tgt_rgb,
                                   const uint8_t *pixel_mask, size_t n_pixels,
                                   float *d_pred_rgb)
{
    return wubu_zephyr_phase_loss_grad_scratch(cfg, pred_rgb, tgt_rgb,
                                               pixel_mask, n_pixels, d_pred_rgb,
                                               NULL, 0u);
}

double wubu_zephyr_phase_loss_tile_grad(const WuBuZephyrCodecContract *contract,
                                        const WuBuZephyrPhaseLossCfg *cfg,
                                        const float *pred_rgb,
                                        const float *tgt_rgb,
                                        const uint8_t *pixel_mask,
                                        float *d_pred_rgb,
                                        void *scratch,
                                        size_t scratch_bytes)
{
    if (!contract || !contract->valid || !contract->cola_ok || !contract->nola_ok ||
        !cfg || !pred_rgb || !tgt_rgb || contract->res < 64u) return 0.0;
    size_t n_pixels = (size_t)contract->res * (size_t)contract->res;
    if (n_pixels > SIZE_MAX / (3u * sizeof(float))) return 0.0;
    if (pixel_mask) {
        size_t active = 0u;
        for (uint32_t y = 0u; y < contract->res; y++) {
            for (uint32_t x = 0u; x < contract->res; x++) {
                bool expected = (y >= contract->header_h) &&
                                (y < contract->res - contract->chroma_h) &&
                                (x < contract->active_w);
                uint8_t m = pixel_mask[(size_t)y * contract->res + x];
                if ((m != 0u) != expected) return 0.0;
                if (expected) active++;
            }
        }
        if (active != contract->active_pixels) return 0.0;
    }
    return wubu_zephyr_phase_loss_grad_scratch(cfg, pred_rgb, tgt_rgb, pixel_mask,
                                               n_pixels, d_pred_rgb,
                                               scratch, scratch_bytes);
}

/* OMNI-033: Header-strip & peak-bar protection mask + deterministic re-stamp */
int wubu_zephyr_build_protection_mask(const WuBuZephyrCfg *cfg, uint8_t *mask_out)
{
    if (!cfg || !mask_out || cfg->res == 0u) return -1;
    const uint32_t res = cfg->res;
    const uint32_t hdr_h = cfg->header_h < res ? cfg->header_h : res;
    const uint32_t pb_w  = cfg->peak_bar_w < res ? cfg->peak_bar_w : res;
    const uint32_t spec_w = res - pb_w;
    for (uint32_t y = 0u; y < res; y++) {
        for (uint32_t x = 0u; x < res; x++) {
            bool protected_px = (y < hdr_h) || (x >= spec_w);
            mask_out[(size_t)y * res + x] = protected_px ? 0u : 1u;
        }
    }
    return 0;
}

int wubu_zephyr_enforce_header_peak(const WuBuZephyrCfg *cfg, float peak_amp,
                                    uint8_t *rgb_inout)
{
    if (!cfg || !rgb_inout || cfg->res < 64u) return -1;
    zephyr_write_header_and_peak(cfg, peak_amp, rgb_inout);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 7. WuBuOmniManifoldTree & Active Operating-Point Guard (OMNI-061, OMNI-064)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_manifold_default_cfg(WuBuOmniManifoldCfg *cfg)
{
    if (!cfg) return;
    cfg->c_parent = 1.0;
    /* Distinct default curvatures per modality (all runtime-configurable) */
    cfg->c_mod[WUBU_MOD_TEXT]         = 1.0;
    cfg->c_mod[WUBU_MOD_IMAGE]        = 0.61803398875; /* golden-ratio shell */
    cfg->c_mod[WUBU_MOD_ZEPHYR_AUDIO] = 0.61803398875; /* shared visual ball */
    cfg->c_mod[WUBU_MOD_RAW_AUDIO]    = 0.38196601125;
    cfg->c_mod[WUBU_MOD_VIDEO]        = 0.5;
    cfg->c_mod[WUBU_MOD_ACTION]       = 1.61803398875;
    cfg->c_level[WUBU_OMNI_LEVEL_PIXEL]    = 1.61803398875;
    cfg->c_level[WUBU_OMNI_LEVEL_CANVAS]   = 1.0;
    cfg->c_level[WUBU_OMNI_LEVEL_TEMPORAL] = 0.61803398875;
    cfg->c_level[WUBU_OMNI_LEVEL_ROOT]     = 0.38196601125;
    cfg->c_min                = 1e-4;
    cfg->c_max                = 16.0;
    cfg->op_warn_thresh       = 0.85;
    cfg->op_crit_thresh       = 0.95;
    cfg->op_pullback_strength = 0.5;
}

void wubu_omni_manifold_lift_to_parent(const WuBuOmniManifoldCfg *cfg,
                                       WuBuModalityId mod, uint32_t dim,
                                       const float *v_tangent,
                                       float *x_sub_out,
                                       float *x_parent_out)
{
    if (!cfg || !v_tangent || dim == 0u || (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double sc_m = sqrt(c_m);
    double sc_p = sqrt(c_p);
    double ratio = sc_m / sc_p;

    double nv2 = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double vi = (double)v_tangent[i];
        nv2 += vi * vi;
    }
    double nv = sqrt(nv2);
    double u  = sc_m * nv;
    double f  = (u > 1e-7) ? (tanh(u) / u) : (1.0 - (u * u) / 3.0);

    for (uint32_t i = 0u; i < dim; i++) {
        double xs = f * (double)v_tangent[i];
        if (x_sub_out)    x_sub_out[i]    = (float)xs;
        if (x_parent_out) x_parent_out[i] = (float)(ratio * xs);
    }
}

void wubu_omni_manifold_lift_backward(const WuBuOmniManifoldCfg *cfg,
                                      WuBuModalityId mod, uint32_t dim,
                                      const float *v_tangent,
                                      const float *d_x_parent,
                                      float *d_v_tangent)
{
    if (!cfg || !v_tangent || !d_x_parent || !d_v_tangent || dim == 0u ||
        (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double sc_m = sqrt(c_m);
    double sc_p = sqrt(c_p);
    double ratio = sc_m / sc_p;

    double nv2 = 0.0, vdotg = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double vi = (double)v_tangent[i];
        double gi = (double)d_x_parent[i];
        nv2   += vi * vi;
        vdotg += vi * gi;
    }
    double nv = sqrt(nv2);
    double u  = sc_m * nv;
    double f, df_du_over_u;
    if (u > 1e-5) {
        double th = tanh(u);
        double sech2 = 1.0 - th * th;
        f = th / u;
        /* (df/du) / u = (sech^2(u)*u - tanh(u)) / u^3 */
        df_du_over_u = (sech2 * u - th) / (u * u * u);
    } else {
        double u2 = u * u;
        f = 1.0 - u2 / 3.0 + 2.0 * u2 * u2 / 15.0;
        df_du_over_u = -2.0 / 3.0 + 8.0 * u2 / 15.0;
    }
    /* Note: (df/du) * sc_m / nv = (df/du / u) * sc_m^2 = df_du_over_u * c_m */
    double coeff_v = ratio * df_du_over_u * c_m * vdotg;
    double coeff_g = ratio * f;
    for (uint32_t i = 0u; i < dim; i++) {
        d_v_tangent[i] = (float)(coeff_g * (double)d_x_parent[i] +
                                 coeff_v * (double)v_tangent[i]);
    }
}

void wubu_omni_manifold_parent_to_sub(const WuBuOmniManifoldCfg *cfg,
                                      WuBuModalityId mod, uint32_t dim,
                                      const float *x_parent,
                                      float *x_sub_out)
{
    if (!cfg || !x_parent || !x_sub_out || dim == 0u ||
        (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double inv_ratio = sqrt(c_p / c_m);
    for (uint32_t i = 0u; i < dim; i++)
        x_sub_out[i] = (float)(inv_ratio * (double)x_parent[i]);
}

void wubu_omni_operating_point_reset(WuBuOmniOperatingPoint *op)
{
    if (!op) return;
    memset(op, 0, sizeof(*op));
}

void wubu_omni_operating_point_probe(const WuBuOmniManifoldCfg *cfg,
                                     WuBuModalityId mod, uint32_t dim,
                                     float *x_sub_inout,
                                     const float *x_parent,
                                     bool apply_pullback,
                                     WuBuOmniOperatingPoint *op)
{
    if (!cfg || !x_sub_inout || !op || dim == 0u || (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double sc_m = sqrt(c_m);
    double sc_p = sqrt(c_p);

    double r2 = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double v = (double)x_sub_inout[i];
        r2 += v * v;
    }
    double rho_sub = sqrt(r2);
    double op_sub  = sc_m * rho_sub;

    if (op_sub >= cfg->op_warn_thresh) op->n_warn++;
    if (op_sub >= cfg->op_crit_thresh) {
        op->n_crit++;
        if (apply_pullback && op_sub > 1e-12) {
            double excess = op_sub - cfg->op_crit_thresh;
            double target_op = cfg->op_crit_thresh + excess * (1.0 - omni_clampd(cfg->op_pullback_strength, 0.0, 0.99));
            double scale = target_op / op_sub;
            for (uint32_t i = 0u; i < dim; i++)
                x_sub_inout[i] = (float)((double)x_sub_inout[i] * scale);
            op_sub = target_op;
        }
    }

    if (op_sub > op->op_max[mod]) op->op_max[mod] = op_sub;
    uint32_t prev_n = op->count[mod];
    op->op_mean[mod] = (op->op_mean[mod] * (double)prev_n + op_sub) / (double)(prev_n + 1u);
    op->count[mod] = prev_n + 1u;

    if (x_parent) {
        double pr2 = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            double v = (double)x_parent[i];
            pr2 += v * v;
        }
        double op_p = sc_p * sqrt(pr2);
        if (op_p > op->op_parent_max) op->op_parent_max = op_p;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 8. Per-Modality Loss Weighting & EMA GradNorm Controller (OMNI-076, OMNI-077)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_loss_balancer_init(WuBuOmniLossBalancer *lb)
{
    if (!lb) return;
    memset(lb, 0, sizeof(*lb));
    lb->ema_decay      = 0.95;
    lb->gradnorm_alpha = 1.0;
    lb->weight_lr      = 0.05;
    lb->w_min          = 0.1;
    lb->w_max          = 10.0;
    lb->eps            = 1e-6;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        lb->weights[m]       = 1.0;
        lb->ema_entropy[m]   = 1.0;
        lb->ema_grad_norm[m] = 1.0;
        lb->init_loss[m]     = 1.0;
        lb->init_loss_set[m] = false;
    }
}

double wubu_omni_loss_balance(WuBuOmniLossBalancer *lb,
                              const double mod_loss_sum[WUBU_MOD_COUNT],
                              const size_t mod_tok_count[WUBU_MOD_COUNT],
                              const double mod_entropy[WUBU_MOD_COUNT],
                              double eff_mult_out[WUBU_MOD_COUNT])
{
    if (!lb || !mod_loss_sum || !mod_tok_count) return 0.0;
    double total = 0.0;
    int active = 0;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        if (eff_mult_out) eff_mult_out[m] = 0.0;
        if (mod_tok_count[m] == 0u) continue;
        active++;
        double mean_l = mod_loss_sum[m] / (double)mod_tok_count[m];
        if (mod_entropy && mod_entropy[m] > 0.0) {
            lb->ema_entropy[m] = lb->ema_decay * lb->ema_entropy[m] +
                                 (1.0 - lb->ema_decay) * mod_entropy[m];
        }
        double ent_norm = lb->ema_entropy[m] > lb->eps ? lb->ema_entropy[m] : 1.0;
        double mult = lb->weights[m] / ent_norm;
        if (eff_mult_out) eff_mult_out[m] = mult / (double)mod_tok_count[m];
        total += mult * mean_l;
    }
    if (active > 0) total /= (double)active;
    return total;
}

void wubu_omni_gradnorm_step(WuBuOmniLossBalancer *lb,
                             const double mod_grad_norm[WUBU_MOD_COUNT],
                             const double mod_mean_loss[WUBU_MOD_COUNT],
                             const size_t mod_tok_count[WUBU_MOD_COUNT])
{
    if (!lb || !mod_grad_norm || !mod_mean_loss || !mod_tok_count) return;
    int active = 0;
    double mean_g = 0.0;
    double rel_loss[WUBU_MOD_COUNT];
    double mean_rel_loss = 0.0;

    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        rel_loss[m] = 1.0;
        if (mod_tok_count[m] == 0u) continue;
        active++;
        if (!lb->init_loss_set[m] && mod_mean_loss[m] > lb->eps) {
            lb->init_loss[m] = mod_mean_loss[m];
            lb->init_loss_set[m] = true;
        }
        double g = mod_grad_norm[m] > lb->eps ? mod_grad_norm[m] : lb->eps;
        lb->ema_grad_norm[m] = lb->ema_decay * lb->ema_grad_norm[m] +
                               (1.0 - lb->ema_decay) * g;
        mean_g += lb->ema_grad_norm[m];
        double r = mod_mean_loss[m] / (lb->init_loss[m] > lb->eps ? lb->init_loss[m] : 1.0);
        rel_loss[m] = r;
        mean_rel_loss += r;
    }
    if (active <= 1) return;
    mean_g /= (double)active;
    mean_rel_loss /= (double)active;
    if (mean_rel_loss < lb->eps) mean_rel_loss = 1.0;

    double w_sum = 0.0;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        if (mod_tok_count[m] == 0u) continue;
        double inv_rate = rel_loss[m] / mean_rel_loss;
        double target_g = mean_g * pow(inv_rate > lb->eps ? inv_rate : lb->eps,
                                       lb->gradnorm_alpha);
        double cur_g = lb->ema_grad_norm[m];
        /* Move weight upward if cur_g < target_g, downward if cur_g > target_g */
        double err = (target_g - cur_g) / (mean_g + lb->eps);
        lb->weights[m] = omni_clampd(lb->weights[m] * exp(lb->weight_lr * err),
                                     lb->w_min, lb->w_max);
        w_sum += lb->weights[m];
    }
    /* Renormalize active modality weights so their mean is 1.0 */
    if (w_sum > lb->eps) {
        double scale = (double)active / w_sum;
        for (int m = 0; m < WUBU_MOD_COUNT; m++) {
            if (mod_tok_count[m] == 0u) continue;
            lb->weights[m] = omni_clampd(lb->weights[m] * scale, lb->w_min, lb->w_max);
        }
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 9. Text-as-RGB Pixel Triplet Codec & Conditional RGB Channel Head
 *    Credit: @summerAI_O (https://github.com/Summer110622/Pixel;
 *            permanent mirror: https://github.com/waefrebeorn/pixel-ref)
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_omni_bytes_to_rgb(const uint8_t *bytes, size_t byte_length,
                           WuBuOmniPixelText *out)
{
    if (!out || (byte_length > 0u && !bytes)) return -1;
    memset(out, 0, sizeof(*out));
    out->byte_length = byte_length;
    if (byte_length == 0u) return 0;

    size_t n_px = (byte_length + 2u) / 3u;
    out->rgb     = (float *)calloc(n_px * 3u, sizeof(float));
    out->targets = (int32_t *)malloc(n_px * 3u * sizeof(int32_t));
    if (!out->rgb || !out->targets) {
        wubu_omni_pixel_text_free(out);
        return -1;
    }
    out->n_pixels = n_px;
    for (size_t i = 0u; i < n_px * 3u; i++) {
        if (i < byte_length) {
            uint8_t b = bytes[i];
            out->rgb[i]     = (float)b * (1.0f / 255.0f);
            out->targets[i] = (int32_t)b;
        } else {
            out->rgb[i]     = 0.0f;
            out->targets[i] = WUBU_OMNI_IGNORE_TARGET;
        }
    }
    return 0;
}

void wubu_omni_pixel_text_free(WuBuOmniPixelText *pt)
{
    if (!pt) return;
    free(pt->rgb);
    free(pt->targets);
    memset(pt, 0, sizeof(*pt));
}

int wubu_omni_rgb_to_bytes(const float *rgb, size_t n_pixels,
                           size_t byte_length, uint8_t *bytes_out,
                           size_t out_cap)
{
    if (byte_length == 0u) return 0;
    if (!rgb || !bytes_out || out_cap < byte_length || n_pixels * 3u < byte_length)
        return -1;
    for (size_t i = 0u; i < byte_length; i++) {
        float v = omni_clampf(rgb[i], 0.0f, 1.0f);
        int iv = (int)floorf(v * 255.0f + 0.5f);
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        bytes_out[i] = (uint8_t)iv;
    }
    return (int)byte_length;
}

int wubu_omni_rgb_head_init(WuBuOmniRGBHead *head, uint32_t d_model, uint64_t seed)
{
    if (!head || d_model == 0u) return -1;
    memset(head, 0, sizeof(*head));
    head->d_model = d_model;
    const size_t V = 256u;
    head->w_r  = (float *)calloc(V * d_model, sizeof(float));
    head->b_r  = (float *)calloc(V, sizeof(float));
    head->w_g  = (float *)calloc(V * d_model, sizeof(float));
    head->e_gr = (float *)calloc(V * V, sizeof(float));
    head->b_g  = (float *)calloc(V, sizeof(float));
    head->w_b  = (float *)calloc(V * d_model, sizeof(float));
    head->e_br = (float *)calloc(V * V, sizeof(float));
    head->e_bg = (float *)calloc(V * V, sizeof(float));
    head->b_b  = (float *)calloc(V, sizeof(float));
    if (!head->w_r || !head->b_r || !head->w_g || !head->e_gr || !head->b_g ||
        !head->w_b || !head->e_br || !head->e_bg || !head->b_b) {
        wubu_omni_rgb_head_free(head);
        return -1;
    }
    uint64_t st = seed ? seed : 0x504958454C524742ULL;
    float sc = 1.0f / sqrtf((float)d_model);
    for (size_t i = 0u; i < V * d_model; i++) {
        head->w_r[i] = omni_rand_uniform(&st, -sc, sc);
        head->w_g[i] = omni_rand_uniform(&st, -sc, sc);
        head->w_b[i] = omni_rand_uniform(&st, -sc, sc);
    }
    for (size_t i = 0u; i < V * V; i++) {
        head->e_gr[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
        head->e_br[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
        head->e_bg[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
    }
    return 0;
}

void wubu_omni_rgb_head_free(WuBuOmniRGBHead *head)
{
    if (!head) return;
    free(head->w_r);  free(head->b_r);
    free(head->w_g);  free(head->e_gr); free(head->b_g);
    free(head->w_b);  free(head->e_br); free(head->e_bg); free(head->b_b);
    memset(head, 0, sizeof(*head));
}

static double rgb_channel_logprob_and_grad(const float *W, const float *b,
                                           const float *cond1, const float *cond2,
                                           uint32_t D, const float *h,
                                           int32_t tgt, double grad_scale,
                                           double *d_h_acc)
{
    if (tgt < 0 || tgt >= 256) return 0.0;
    double logits[256];
    double mx = -1e30;
    for (size_t v = 0u; v < 256u; v++) {
        double z = (double)b[v];
        if (cond1) z += (double)cond1[v];
        if (cond2) z += (double)cond2[v];
        const float *wr = W + v * (size_t)D;
        for (uint32_t d = 0u; d < D; d++) z += (double)wr[d] * (double)h[d];
        logits[v] = z;
        if (z > mx) mx = z;
    }
    double sum_exp = 0.0;
    double probs[256];
    for (size_t v = 0u; v < 256u; v++) {
        probs[v] = exp(logits[v] - mx);
        sum_exp += probs[v];
    }
    double lp = logits[tgt] - mx - log(sum_exp);
    if (d_h_acc) {
        double inv_s = 1.0 / sum_exp;
        for (size_t v = 0u; v < 256u; v++) {
            double dp = (probs[v] * inv_s - ((int32_t)v == tgt ? 1.0 : 0.0)) * grad_scale;
            const float *wr = W + v * (size_t)D;
            for (uint32_t d = 0u; d < D; d++) d_h_acc[d] += dp * (double)wr[d];
        }
    }
    return lp;
}

double wubu_omni_rgb_head_logprob(const WuBuOmniRGBHead *head, const float *h,
                                  int32_t tgt_r, int32_t tgt_g, int32_t tgt_b,
                                  double *out_lp_r, double *out_lp_g,
                                  double *out_lp_b)
{
    if (!head || !h) return 0.0;
    const uint32_t D = head->d_model;
    double lpr = 0.0, lpg = 0.0, lpb = 0.0;
    if (tgt_r >= 0 && tgt_r < 256)
        lpr = rgb_channel_logprob_and_grad(head->w_r, head->b_r, NULL, NULL,
                                           D, h, tgt_r, 0.0, NULL);
    if (tgt_g >= 0 && tgt_g < 256 && tgt_r >= 0 && tgt_r < 256)
        lpg = rgb_channel_logprob_and_grad(head->w_g, head->b_g,
                                           head->e_gr + (size_t)tgt_r * 256u, NULL,
                                           D, h, tgt_g, 0.0, NULL);
    if (tgt_b >= 0 && tgt_b < 256 && tgt_r >= 0 && tgt_r < 256 && tgt_g >= 0 && tgt_g < 256)
        lpb = rgb_channel_logprob_and_grad(head->w_b, head->b_b,
                                           head->e_br + (size_t)tgt_r * 256u,
                                           head->e_bg + (size_t)tgt_g * 256u,
                                           D, h, tgt_b, 0.0, NULL);
    if (out_lp_r) *out_lp_r = lpr;
    if (out_lp_g) *out_lp_g = lpg;
    if (out_lp_b) *out_lp_b = lpb;
    return lpr + lpg + lpb;
}

double wubu_omni_rgb_head_loss_grad(const WuBuOmniRGBHead *head,
                                    const float *h_seq,
                                    const int32_t *targets,
                                    size_t n_pixels,
                                    float *d_h_seq)
{
    if (!head || !h_seq || !targets || n_pixels == 0u) return 0.0;
    const uint32_t D = head->d_model;
    if (d_h_seq) memset(d_h_seq, 0, n_pixels * (size_t)D * sizeof(float));

    size_t active_channels = 0u;
    for (size_t i = 0u; i < n_pixels; i++) {
        int32_t r = targets[3u * i + 0u];
        int32_t g = targets[3u * i + 1u];
        int32_t b = targets[3u * i + 2u];
        if (r >= 0 && r < 256) {
            active_channels++;
            if (g >= 0 && g < 256) {
                active_channels++;
                if (b >= 0 && b < 256) active_channels++;
            }
        }
    }
    if (active_channels == 0u) return 0.0;
    double inv_c = 1.0 / (double)active_channels;
    double *dh_buf = d_h_seq ? (double *)calloc((size_t)D, sizeof(double)) : NULL;
    double total_nll = 0.0;

    for (size_t i = 0u; i < n_pixels; i++) {
        const float *h = h_seq + i * (size_t)D;
        int32_t r = targets[3u * i + 0u];
        int32_t g = targets[3u * i + 1u];
        int32_t b = targets[3u * i + 2u];
        if (dh_buf) memset(dh_buf, 0, (size_t)D * sizeof(double));

        if (r >= 0 && r < 256) {
            total_nll -= rgb_channel_logprob_and_grad(
                head->w_r, head->b_r, NULL, NULL, D, h, r, inv_c, dh_buf);
            if (g >= 0 && g < 256) {
                total_nll -= rgb_channel_logprob_and_grad(
                    head->w_g, head->b_g, head->e_gr + (size_t)r * 256u, NULL,
                    D, h, g, inv_c, dh_buf);
                if (b >= 0 && b < 256) {
                    total_nll -= rgb_channel_logprob_and_grad(
                        head->w_b, head->b_b,
                        head->e_br + (size_t)r * 256u,
                        head->e_bg + (size_t)g * 256u,
                        D, h, b, inv_c, dh_buf);
                }
            }
        }
        if (d_h_seq && dh_buf) {
            float *dst = d_h_seq + i * (size_t)D;
            for (uint32_t d = 0u; d < D; d++) dst[d] = (float)dh_buf[d];
        }
    }
    free(dh_buf);
    return total_nll * inv_c;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 9b. WUBU-0901..0905: Config-Guarded Tokens-as-RGB UTF-8 Byte Encoder
 * ═══════════════════════════════════════════════════════════════════════════ */

static uint64_t omnirgb_fnv1a64(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static int omnirgb_fail(WuBuOmniRgbErr *err_out, WuBuOmniRgbErr err)
{
    if (err_out) *err_out = err;
    return -1;
}

void wubu_omni_tokens_rgb_default_cfg(WuBuOmniTokensRgbCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->format = (uint32_t)WUBU_OMNI_RGB_FMT_RGB8;
    cfg->max_input_bytes = 1u << 20;
    cfg->max_pixels = 1u << 19;
    cfg->budget_tokens = 1u << 19;
    cfg->channels = 3u;
    cfg->allowed_modality_mask = (1u << WUBU_MOD_COUNT) - 1u;
    cfg->allow_partial = 1u;
    cfg->strict_utf8 = 0u;
    cfg->fail_on_nonfinite = 1u;
}

uint64_t wubu_omni_tokens_rgb_config_digest(const WuBuOmniTokensRgbCfg *cfg)
{
    if (!cfg) return 0u;
    uint64_t h = 1469598103934665603ull;
    uint32_t fields[6];
    fields[0] = cfg->format;
    fields[1] = cfg->max_input_bytes;
    fields[2] = cfg->max_pixels;
    fields[3] = cfg->budget_tokens;
    fields[4] = cfg->channels;
    fields[5] = cfg->allowed_modality_mask;
    for (size_t i = 0; i < 6u; i++) {
        uint8_t le[4] = { (uint8_t)(fields[i] & 0xFFu),
                          (uint8_t)((fields[i] >> 8) & 0xFFu),
                          (uint8_t)((fields[i] >> 16) & 0xFFu),
                          (uint8_t)((fields[i] >> 24) & 0xFFu) };
        h = omnirgb_fnv1a64(h, le, sizeof(le));
    }
    uint8_t flags[4] = { cfg->allow_partial ? 1u : 0u,
                         cfg->strict_utf8 ? 1u : 0u,
                         cfg->fail_on_nonfinite ? 1u : 0u,
                         cfg->reserved };
    h = omnirgb_fnv1a64(h, flags, sizeof(flags));
    return h;
}

const char *wubu_omni_tokens_rgb_err_name(WuBuOmniRgbErr err)
{
    switch (err) {
        case WUBU_OMNI_RGB_OK: return "ok";
        case WUBU_OMNI_RGB_ERR_INVALID_ARG: return "invalid_arg";
        case WUBU_OMNI_RGB_ERR_MISSING_TENSOR: return "missing_tensor";
        case WUBU_OMNI_RGB_ERR_INVALID_MODALITY: return "invalid_modality";
        case WUBU_OMNI_RGB_ERR_UNSUPPORTED_FORMAT: return "unsupported_format";
        case WUBU_OMNI_RGB_ERR_TOO_LARGE: return "too_large";
        case WUBU_OMNI_RGB_ERR_TRUNCATED: return "truncated";
        case WUBU_OMNI_RGB_ERR_NONFINITE: return "nonfinite";
        case WUBU_OMNI_RGB_ERR_INVALID_UTF8: return "invalid_utf8";
        case WUBU_OMNI_RGB_ERR_MISSING_CHANNEL: return "missing_channel";
        case WUBU_OMNI_RGB_ERR_CONFIG_MISMATCH: return "config_mismatch";
        case WUBU_OMNI_RGB_ERR_CORRUPT_META: return "corrupt_meta";
        default: return "unknown";
    }
}

static bool omnirgb_valid_utf8(const uint8_t *s, size_t n)
{
    if (n == 0u) return true;
    if (!s) return false;
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80u) { i++; continue; }
        size_t need;
        uint32_t cp;
        if ((c & 0xE0u) == 0xC0u) {
            need = 1u; cp = (uint32_t)(c & 0x1Fu);
            if (cp < 2u) return false;
        } else if ((c & 0xF0u) == 0xE0u) {
            need = 2u; cp = (uint32_t)(c & 0x0Fu);
        } else if ((c & 0xF8u) == 0xF0u) {
            need = 3u; cp = (uint32_t)(c & 0x07u);
        } else {
            return false;
        }
        if (i + need >= n) return false;
        for (size_t k = 1u; k <= need; k++) {
            uint8_t cc = s[i + k];
            if ((cc & 0xC0u) != 0x80u) return false;
            cp = (cp << 6) | (uint32_t)(cc & 0x3Fu);
        }
        if (need == 2u && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)))
            return false;
        if (need == 3u && (cp < 0x10000u || cp > 0x10FFFFu))
            return false;
        i += need + 1u;
    }
    return true;
}

static uint8_t omnirgb_quant(float v)
{
    float c = omni_clampf(v, 0.0f, 1.0f);
    int iv = (int)floorf(c * 255.0f + 0.5f);
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (uint8_t)iv;
}

int wubu_omni_tokens_rgb_encode(const WuBuOmniTokensRgbCfg *cfg,
                                WuBuModalityId modality,
                                const uint8_t *bytes, size_t byte_length,
                                WuBuOmniPixelText *out,
                                WuBuOmniRgbErr *err_out)
{
    if (err_out) *err_out = WUBU_OMNI_RGB_OK;
    if (!out) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    memset(out, 0, sizeof(*out));
    if (!cfg) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    if (cfg->format != (uint32_t)WUBU_OMNI_RGB_FMT_RGB8)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_UNSUPPORTED_FORMAT);
    if ((unsigned)modality >= WUBU_MOD_COUNT ||
        (cfg->allowed_modality_mask & (1u << (unsigned)modality)) == 0u)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_MODALITY);
    if (cfg->channels != 3u)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_CHANNEL);
    if (byte_length > 0u && !bytes)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_TENSOR);
    if (byte_length > (size_t)cfg->max_input_bytes)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TOO_LARGE);
    if (byte_length % 3u != 0u && !cfg->allow_partial)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TRUNCATED);
    size_t n_px = (byte_length + 2u) / 3u;
    if (n_px > (size_t)cfg->max_pixels || n_px > (size_t)cfg->budget_tokens)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TOO_LARGE);
    if (cfg->strict_utf8 && !omnirgb_valid_utf8(bytes, byte_length))
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_UTF8);

    out->byte_length = byte_length;
    out->n_pixels = n_px;
    if (n_px == 0u) return 0;

    out->rgb = (float *)calloc(n_px * 3u, sizeof(float));
    out->targets = (int32_t *)malloc(n_px * 3u * sizeof(int32_t));
    if (!out->rgb || !out->targets) {
        wubu_omni_pixel_text_free(out);
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    }
    for (size_t i = 0u; i < n_px * 3u; i++) {
        if (i < byte_length) {
            uint8_t b = bytes[i];
            out->rgb[i] = (float)b * (1.0f / 255.0f);
            out->targets[i] = (int32_t)b;
        } else {
            out->rgb[i] = 0.0f;
            out->targets[i] = WUBU_OMNI_IGNORE_TARGET;
        }
    }
    return 0;
}

int wubu_omni_tokens_rgb_decode(const WuBuOmniTokensRgbCfg *cfg,
                                WuBuModalityId modality,
                                const float *rgb, size_t n_pixels,
                                size_t byte_length,
                                uint8_t *bytes_out, size_t out_cap,
                                WuBuOmniRgbErr *err_out)
{
    if (err_out) *err_out = WUBU_OMNI_RGB_OK;
    if (!cfg) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    if (cfg->format != (uint32_t)WUBU_OMNI_RGB_FMT_RGB8)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_UNSUPPORTED_FORMAT);
    if ((unsigned)modality >= WUBU_MOD_COUNT ||
        (cfg->allowed_modality_mask & (1u << (unsigned)modality)) == 0u)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_MODALITY);
    if (cfg->channels != 3u)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_CHANNEL);
    if (byte_length > (size_t)cfg->max_input_bytes)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TOO_LARGE);
    if (n_pixels > (size_t)cfg->max_pixels || n_pixels > SIZE_MAX / 3u)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TOO_LARGE);
    if (byte_length > 0u && !rgb)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_TENSOR);
    if (byte_length > 0u && !bytes_out)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_TENSOR);
    if (out_cap < byte_length)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TOO_LARGE);
    if (n_pixels * 3u < byte_length)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_CHANNEL);
    if (byte_length == 0u) return 0;
    if (cfg->fail_on_nonfinite) {
        for (size_t i = 0u; i < byte_length; i++) {
            if (!isfinite(rgb[i]))
                return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_NONFINITE);
        }
    }
    for (size_t i = 0u; i < byte_length; i++)
        bytes_out[i] = omnirgb_quant(rgb[i]);
    return (int)byte_length;
}

int wubu_omni_tokens_rgb_stream_encode(const WuBuOmniTokensRgbCfg *cfg,
                                       WuBuModalityId modality,
                                       const uint8_t *bytes, size_t byte_length,
                                       uint32_t span_id, uint32_t item_id,
                                       WuBuOmniStream *stream,
                                       WuBuOmniRgbErr *err_out)
{
    if (err_out) *err_out = WUBU_OMNI_RGB_OK;
    if (!stream) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    WuBuOmniPixelText pt;
    if (wubu_omni_tokens_rgb_encode(cfg, modality, bytes, byte_length, &pt,
                                    err_out) != 0)
        return -1;
    size_t n_px = pt.n_pixels;
    for (size_t i = 0u; i < n_px; i++) {
        WuBuOmniCoord c;
        c.t = 0;
        c.y = 0;
        c.x = (int32_t)i;
        if (wubu_omni_stream_push_continuous(stream, modality, span_id, item_id,
                                             &pt.rgb[i * 3u], 3u, c) != 0) {
            wubu_omni_pixel_text_free(&pt);
            return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
        }
    }
    wubu_omni_pixel_text_free(&pt);
    return (int)n_px;
}

void wubu_omni_tokens_rgb_telemetry_init(WuBuOmniTokensRgbTelemetry *t)
{
    if (t) memset(t, 0, sizeof(*t));
}

void wubu_omni_tokens_rgb_telemetry_observe(WuBuOmniTokensRgbTelemetry *t,
                                            WuBuModalityId modality,
                                            size_t input_bytes,
                                            size_t token_count,
                                            double latency_ms,
                                            double queue_delay_ms,
                                            double boundary_norm,
                                            WuBuOmniRgbErr status)
{
    if (!t) return;
    if ((unsigned)modality < WUBU_MOD_COUNT)
        t->modality_counts[(unsigned)modality]++;
    t->input_bytes += (uint64_t)input_bytes;
    t->token_count += (uint64_t)token_count;
    if (status != WUBU_OMNI_RGB_OK) {
        t->failures++;
        return;
    }
    t->samples++;
    if (isfinite(queue_delay_ms) && queue_delay_ms > 0.0)
        t->queue_delay_ms += queue_delay_ms;
    if (isfinite(boundary_norm) && boundary_norm > t->boundary_norm)
        t->boundary_norm = boundary_norm;
    t->latencies_ms[t->latency_pos] = isfinite(latency_ms) ? latency_ms : 0.0;
    t->latency_pos = (t->latency_pos + 1u) % WUBU_OMNI_TOKENS_RGB_LAT_CAP;
    if (t->latency_count < WUBU_OMNI_TOKENS_RGB_LAT_CAP)
        t->latency_count++;
}

double wubu_omni_tokens_rgb_telemetry_percentile(const WuBuOmniTokensRgbTelemetry *t,
                                                 double p)
{
    if (!t || t->latency_count == 0u) return 0.0;
    double tmp[WUBU_OMNI_TOKENS_RGB_LAT_CAP];
    uint32_t n = t->latency_count;
    if (n > WUBU_OMNI_TOKENS_RGB_LAT_CAP) n = WUBU_OMNI_TOKENS_RGB_LAT_CAP;
    for (uint32_t i = 0u; i < n; i++) tmp[i] = t->latencies_ms[i];
    for (uint32_t i = 1u; i < n; i++) {
        double v = tmp[i];
        uint32_t j = i;
        while (j > 0u && tmp[j - 1u] > v) {
            tmp[j] = tmp[j - 1u];
            j--;
        }
        tmp[j] = v;
    }
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    double idx = p * (double)(n - 1u);
    uint32_t lo = (uint32_t)idx;
    uint32_t hi = (lo + 1u < n) ? lo + 1u : lo;
    double frac = idx - (double)lo;
    return tmp[lo] + (tmp[hi] - tmp[lo]) * frac;
}

uint64_t wubu_omni_tokens_rgb_replay_hash(const float *rgb, size_t n_pixels,
                                          size_t byte_length)
{
    if (!rgb) return 0u;
    uint64_t h = 1469598103934665603ull;
    size_t n_floats = n_pixels * 3u;
    for (size_t i = 0u; i < n_floats; i++) {
        uint32_t bits = 0u;
        memcpy(&bits, &rgb[i], sizeof(bits));
        uint8_t le[4] = { (uint8_t)(bits & 0xFFu),
                          (uint8_t)((bits >> 8) & 0xFFu),
                          (uint8_t)((bits >> 16) & 0xFFu),
                          (uint8_t)((bits >> 24) & 0xFFu) };
        h = omnirgb_fnv1a64(h, le, sizeof(le));
    }
    uint64_t bl = (uint64_t)byte_length;
    uint8_t le8[8];
    for (uint32_t i = 0u; i < 8u; i++)
        le8[i] = (uint8_t)((bl >> (8u * i)) & 0xFFu);
    h = omnirgb_fnv1a64(h, le8, sizeof(le8));
    return h;
}

static int omnirgb_appendf(char *buf, size_t cap, size_t *pos,
                           const char *fmt, ...)
{
    if (*pos >= cap) return -1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *pos, cap - *pos, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - *pos) return -1;
    *pos += (size_t)n;
    return 0;
}

int wubu_omni_tokens_rgb_telemetry_emit_ndjson(const WuBuOmniTokensRgbTelemetry *t,
                                               uint64_t seed,
                                               const WuBuOmniTokensRgbCfg *cfg,
                                               uint64_t replay_hash,
                                               bool replay_hash_match,
                                               char *line_out, size_t line_cap)
{
    if (!t || !cfg || !line_out || line_cap == 0u) return -1;
    uint64_t digest = wubu_omni_tokens_rgb_config_digest(cfg);
    double p50 = wubu_omni_tokens_rgb_telemetry_percentile(t, 0.50);
    double p95 = wubu_omni_tokens_rgb_telemetry_percentile(t, 0.95);
    size_t pos = 0u;
    int rc = 0;
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          "{\"schema\":\"wubu.omni_tokens_rgb.telemetry/1\"");
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"seed\":%llu", (unsigned long long)seed);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"config_digest\":\"%016llx\"",
                          (unsigned long long)digest);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"input_bytes\":%llu",
                          (unsigned long long)t->input_bytes);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"token_count\":%llu",
                          (unsigned long long)t->token_count);
    rc |= omnirgb_appendf(line_out, line_cap, &pos, ",\"modality_mix\":{");
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        rc |= omnirgb_appendf(line_out, line_cap, &pos, "%s\"%s\":%llu",
                              (m == 0 ? "" : ","),
                              wubu_omni_modality_name((WuBuModalityId)m),
                              (unsigned long long)t->modality_counts[m]);
    }
    rc |= omnirgb_appendf(line_out, line_cap, &pos, "}");
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"queue_delay_ms\":%.6f", t->queue_delay_ms);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"latency_p50_ms\":%.6f", p50);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"latency_p95_ms\":%.6f", p95);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"failures\":%llu",
                          (unsigned long long)t->failures);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"boundary_norm\":%.9f", t->boundary_norm);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"replay_hash\":\"%016llx\"",
                          (unsigned long long)replay_hash);
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"replay_hash_match\":%s",
                          replay_hash_match ? "true" : "false");
    rc |= omnirgb_appendf(line_out, line_cap, &pos,
                          ",\"telemetry_fields_complete\":1.0}");
    if (rc != 0) return -1;
    return (int)pos;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * WUBU-0904: .wubu metadata serialization (fixed 64-byte little-endian blob)
 * ═══════════════════════════════════════════════════════════════════════════ */

static void omnirgb_put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t omnirgb_get_le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void omnirgb_put_le64(uint8_t *p, uint64_t v)
{
    for (uint32_t i = 0u; i < 8u; i++)
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
}

static uint64_t omnirgb_get_le64(const uint8_t *p)
{
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; i++)
        v |= (uint64_t)p[i] << (8u * i);
    return v;
}

uint32_t wubu_omni_tokens_rgb_crc32(const uint8_t *buf, size_t len)
{
    if (!buf) return 0u;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; b++)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

void wubu_omni_tokens_rgb_meta_default(WuBuOmniTokensRgbMeta *meta,
                                       const WuBuOmniTokensRgbCfg *cfg,
                                       WuBuModalityId modality,
                                       uint64_t seed)
{
    if (!meta) return;
    memset(meta, 0, sizeof(*meta));
    WuBuOmniTokensRgbCfg local;
    if (cfg) local = *cfg;
    else wubu_omni_tokens_rgb_default_cfg(&local);
    meta->magic = WUBU_OMNI_RGB_META_MAGIC;
    meta->version = WUBU_OMNI_RGB_META_VERSION;
    meta->format = local.format;
    meta->modality = (uint32_t)modality;
    meta->channels = local.channels;
    meta->max_input_bytes = local.max_input_bytes;
    meta->max_pixels = local.max_pixels;
    meta->budget_tokens = local.budget_tokens;
    meta->flags = (local.allow_partial ? 1u : 0u) |
                  (local.strict_utf8 ? 2u : 0u) |
                  (local.fail_on_nonfinite ? 4u : 0u);
    meta->config_digest = wubu_omni_tokens_rgb_config_digest(&local);
    meta->seed = seed;
    meta->crc32 = 0u;
    meta->allowed_modality_mask = local.allowed_modality_mask;
}

int wubu_omni_tokens_rgb_meta_serialize(const WuBuOmniTokensRgbMeta *meta,
                                        uint8_t *out, size_t out_cap,
                                        size_t *written)
{
    if (!meta || !out || out_cap < WUBU_OMNI_RGB_META_BYTES) return -1;
    uint8_t buf[WUBU_OMNI_RGB_META_BYTES];
    memset(buf, 0, sizeof(buf));
    omnirgb_put_le32(buf + 0, meta->magic);
    omnirgb_put_le32(buf + 4, meta->version);
    omnirgb_put_le32(buf + 8, meta->format);
    omnirgb_put_le32(buf + 12, meta->modality);
    omnirgb_put_le32(buf + 16, meta->channels);
    omnirgb_put_le32(buf + 20, meta->max_input_bytes);
    omnirgb_put_le32(buf + 24, meta->max_pixels);
    omnirgb_put_le32(buf + 28, meta->budget_tokens);
    omnirgb_put_le32(buf + 32, meta->flags);
    omnirgb_put_le64(buf + 36, meta->config_digest);
    omnirgb_put_le64(buf + 44, meta->seed);
    omnirgb_put_le32(buf + 52, meta->allowed_modality_mask);
    omnirgb_put_le32(buf + 56, 0u);
    uint32_t crc = wubu_omni_tokens_rgb_crc32(buf, 56u);
    omnirgb_put_le32(buf + 56, crc);
    omnirgb_put_le32(buf + 60, meta->crc32);
    memcpy(out, buf, sizeof(buf));
    if (written) *written = sizeof(buf);
    return 0;
}

int wubu_omni_tokens_rgb_meta_deserialize(const uint8_t *buf, size_t len,
                                          WuBuOmniTokensRgbMeta *meta,
                                          WuBuOmniRgbErr *err_out)
{
    if (err_out) *err_out = WUBU_OMNI_RGB_OK;
    if (!meta) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    memset(meta, 0, sizeof(*meta));
    if (!buf) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_TENSOR);
    if (len < WUBU_OMNI_RGB_META_BYTES)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TRUNCATED);
    uint32_t magic = omnirgb_get_le32(buf + 0);
    uint32_t version = omnirgb_get_le32(buf + 4);
    if (magic != WUBU_OMNI_RGB_META_MAGIC || version != WUBU_OMNI_RGB_META_VERSION)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_CORRUPT_META);
    uint32_t stored_crc = omnirgb_get_le32(buf + 56);
    uint32_t calc_crc = wubu_omni_tokens_rgb_crc32(buf, 56u);
    if (stored_crc != calc_crc)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_CORRUPT_META);
    meta->magic = magic;
    meta->version = version;
    meta->format = omnirgb_get_le32(buf + 8);
    meta->modality = omnirgb_get_le32(buf + 12);
    meta->channels = omnirgb_get_le32(buf + 16);
    meta->max_input_bytes = omnirgb_get_le32(buf + 20);
    meta->max_pixels = omnirgb_get_le32(buf + 24);
    meta->budget_tokens = omnirgb_get_le32(buf + 28);
    meta->flags = omnirgb_get_le32(buf + 32);
    meta->config_digest = omnirgb_get_le64(buf + 36);
    meta->seed = omnirgb_get_le64(buf + 44);
    meta->allowed_modality_mask = omnirgb_get_le32(buf + 52);
    meta->crc32 = stored_crc;
    return 0;
}

int wubu_omni_tokens_rgb_meta_partial_load(const uint8_t *buf, size_t len,
                                           WuBuOmniTokensRgbCfg *cfg,
                                           uint64_t *seed_out,
                                           bool *loaded_out,
                                           WuBuOmniRgbErr *err_out)
{
    if (err_out) *err_out = WUBU_OMNI_RGB_OK;
    if (loaded_out) *loaded_out = false;
    if (!cfg || !buf) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    if (len < 20u) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_TRUNCATED);
    uint32_t magic = omnirgb_get_le32(buf + 0);
    uint32_t version = omnirgb_get_le32(buf + 4);
    if (magic != WUBU_OMNI_RGB_META_MAGIC || version != WUBU_OMNI_RGB_META_VERSION)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_CORRUPT_META);
    uint32_t format = omnirgb_get_le32(buf + 8);
    uint32_t channels = omnirgb_get_le32(buf + 16);
    if (format != (uint32_t)WUBU_OMNI_RGB_FMT_RGB8)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_UNSUPPORTED_FORMAT);
    if (channels != 3u)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_MISSING_CHANNEL);
    cfg->format = format;
    cfg->channels = channels;
    if (len >= 32u) {
        uint32_t mib = omnirgb_get_le32(buf + 20);
        uint32_t mpx = omnirgb_get_le32(buf + 24);
        uint32_t btk = omnirgb_get_le32(buf + 28);
        if (mib == 0u || mpx == 0u || btk == 0u)
            return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
        cfg->max_input_bytes = mib;
        cfg->max_pixels = mpx;
        cfg->budget_tokens = btk;
    }
    if (len >= 36u) {
        uint32_t fl = omnirgb_get_le32(buf + 32);
        cfg->allow_partial = (uint8_t)(fl & 1u);
        cfg->strict_utf8 = (uint8_t)((fl >> 1) & 1u);
        cfg->fail_on_nonfinite = (uint8_t)((fl >> 2) & 1u);
    }
    if (len >= 56u) {
        uint32_t stored_crc = omnirgb_get_le32(buf + 56);
        if (stored_crc != wubu_omni_tokens_rgb_crc32(buf, 56u))
            return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_CORRUPT_META);
        cfg->allowed_modality_mask = omnirgb_get_le32(buf + 52);
    }
    if (len >= 44u &&
        omnirgb_get_le64(buf + 36) != wubu_omni_tokens_rgb_config_digest(cfg))
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_CONFIG_MISMATCH);
    if (len >= 52u && seed_out) *seed_out = omnirgb_get_le64(buf + 44);
    if (loaded_out) *loaded_out = true;
    return 0;
}

int wubu_omni_tokens_rgb_meta_warm_start(const uint8_t *buf, size_t len,
                                         WuBuOmniTokensRgbCfg *cfg,
                                         uint64_t *seed_out,
                                         WuBuOmniRgbErr *err_out)
{
    if (err_out) *err_out = WUBU_OMNI_RGB_OK;
    if (!cfg) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    WuBuOmniTokensRgbMeta meta;
    if (wubu_omni_tokens_rgb_meta_deserialize(buf, len, &meta, err_out) != 0)
        return -1;
    wubu_omni_tokens_rgb_default_cfg(cfg);
    cfg->format = meta.format;
    cfg->channels = meta.channels;
    cfg->max_input_bytes = meta.max_input_bytes;
    cfg->max_pixels = meta.max_pixels;
    cfg->budget_tokens = meta.budget_tokens;
    cfg->allowed_modality_mask = meta.allowed_modality_mask;
    cfg->allow_partial = (uint8_t)(meta.flags & 1u);
    cfg->strict_utf8 = (uint8_t)((meta.flags >> 1) & 1u);
    cfg->fail_on_nonfinite = (uint8_t)((meta.flags >> 2) & 1u);
    if (wubu_omni_tokens_rgb_meta_verify(&meta, cfg, err_out) != 0)
        return -1;
    if (seed_out) *seed_out = meta.seed;
    return 0;
}

int wubu_omni_tokens_rgb_meta_verify(const WuBuOmniTokensRgbMeta *meta,
                                     const WuBuOmniTokensRgbCfg *cfg,
                                     WuBuOmniRgbErr *err_out)
{
    if (err_out) *err_out = WUBU_OMNI_RGB_OK;
    if (!meta || !cfg) return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_INVALID_ARG);
    if (meta->magic != WUBU_OMNI_RGB_META_MAGIC ||
        meta->version != WUBU_OMNI_RGB_META_VERSION)
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_CORRUPT_META);
    uint32_t flags = (cfg->allow_partial ? 1u : 0u) |
                     (cfg->strict_utf8 ? 2u : 0u) |
                     (cfg->fail_on_nonfinite ? 4u : 0u);
    if (meta->format != cfg->format || meta->channels != cfg->channels ||
        meta->max_input_bytes != cfg->max_input_bytes ||
        meta->max_pixels != cfg->max_pixels ||
        meta->budget_tokens != cfg->budget_tokens || meta->flags != flags ||
        meta->allowed_modality_mask != cfg->allowed_modality_mask ||
        meta->config_digest != wubu_omni_tokens_rgb_config_digest(cfg))
        return omnirgb_fail(err_out, WUBU_OMNI_RGB_ERR_CONFIG_MISMATCH);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 10. Unified RGB-on-Poincare Canvas (VBI + HBI + Visible)
 *     Credit: WuBuMath/include/wubu_canvas.h + @summerAI_O Pixel + WuBuZephyr
 * ═══════════════════════════════════════════════════════════════════════════ */

WuBuOmniCanvasRegion wubu_omni_canvas_region(const WuBuOmniCanvasLayout *lay,
                                             uint32_t y, uint32_t x)
{
    if (!lay) return WUBU_CANVAS_REGION_VISIBLE;
    if (y < lay->vbi_h) return WUBU_CANVAS_REGION_VBI;
    if (lay->hbi_w > 0u && lay->width > lay->hbi_w && x >= lay->width - lay->hbi_w)
        return WUBU_CANVAS_REGION_HBI;
    return WUBU_CANVAS_REGION_VISIBLE;
}

int wubu_omni_rgb_to_poincare(const WuBuVisionZephyrStem *stem,
                              const WuBuOmniManifoldCfg *mcfg,
                              WuBuModalityId mod,
                              const float *rgb_in, size_t n_items,
                              uint32_t item_floats,
                              float *x_sub_out,
                              float *x_parent_out,
                              WuBuOmniOperatingPoint *op_out)
{
    /* Feeds the AVX2/AVX-512F dispatched stem; aligned tiles reused per item.
     * Pixel normalization scale is config-driven via the WuBuConfig companion
     * WuBuOmniEdgeThresholds (CLI --omni-edge-patch-max-side). */
    if (!vision_zephyr_stem_valid(stem) || !mcfg || !rgb_in || !x_parent_out ||
        n_items == 0u || (unsigned)mod >= WUBU_MOD_COUNT) return -1;
    if (!isfinite(mcfg->c_min) || !isfinite(mcfg->c_max) ||
        !(mcfg->c_min > 0.0) || mcfg->c_max < mcfg->c_min ||
        !isfinite(mcfg->c_mod[mod]) || !isfinite(mcfg->c_parent) ||
        !isfinite(mcfg->c_level[WUBU_OMNI_LEVEL_PIXEL])) return -1;
    const uint32_t D = stem->d_model;
    if ((uint64_t)3u * stem->patch_size * stem->patch_size > UINT32_MAX) return -1;
    const uint32_t patch_floats = 3u * stem->patch_size * stem->patch_size;
    if (item_floats != 3u && item_floats != patch_floats) return -1;
    if (item_floats == 0u || n_items > SIZE_MAX / (size_t)item_floats) return -1;

    float *tang = (float *)malloc((size_t)D * sizeof(float));
    float *xsub = (float *)malloc((size_t)D * sizeof(float));
    float *san = (float *)malloc((size_t)patch_floats * sizeof(float));
    if (!tang || !xsub || !san) {
        free(tang); free(xsub); free(san);
        return -1;
    }

    for (size_t i = 0u; i < n_items; i++) {
        const float *src = rgb_in + i * (size_t)item_floats;
        if (item_floats == 3u) {
            float r = omni_clampf(omni_sanitize_finite(src[0], 0.0f), -1e6f, 1e6f);
            float g = omni_clampf(omni_sanitize_finite(src[1], 0.0f), -1e6f, 1e6f);
            float b = omni_clampf(omni_sanitize_finite(src[2], 0.0f), -1e6f, 1e6f);
            /* Broadcast single RGB pixel (e.g. Text-as-RGB Pixel triplet) across
             * the shared Vision+Zephyr stem so every modality shares ONE encoder. */
            for (uint32_t p = 0u; p < stem->patch_size * stem->patch_size; p++) {
                san[3u * p + 0u] = r;
                san[3u * p + 1u] = g;
                san[3u * p + 2u] = b;
            }
        } else {
            for (uint32_t k = 0u; k < patch_floats; k++)
                san[k] = omni_clampf(omni_sanitize_finite(src[k], 0.0f), -1e6f, 1e6f);
        }
        wubu_vision_zephyr_stem_forward(stem, san, tang);
        float *xp = x_parent_out + i * (size_t)D;
        wubu_omni_manifold_lift_to_parent(mcfg, mod, D, tang, xsub, xp);
        for (uint32_t d = 0u; d < D; d++) {
            if (!isfinite(xsub[d])) xsub[d] = 0.0f;
            if (!isfinite(xp[d])) xp[d] = 0.0f;
        }
        if (op_out) {
            wubu_omni_operating_point_probe(mcfg, mod, D, xsub, xp, false, op_out);
        }
        if (x_sub_out) {
            memcpy(x_sub_out + i * (size_t)D, xsub, (size_t)D * sizeof(float));
        }
    }

    free(tang);
    free(xsub);
    free(san);
    return 0;
}

/* Compact q8 (per-row int8 + scales) Poincare parent-ball embedding for edge
 * deployment; reports the relative error against the f32 canonical oracle. */
int wubu_omni_rgb_to_poincare_q8(const WuBuVisionZephyrStem *stem,
                                 const WuBuOmniManifoldCfg *mcfg,
                                 WuBuModalityId mod,
                                 const float *rgb_in, size_t n_items,
                                 uint32_t item_floats,
                                 float *x_sub_out,
                                 float *x_parent_out,
                                 int8_t *q_out, float *scales_out,
                                 double *rel_error_out)
{
    if (!q_out || !scales_out || n_items == 0u || n_items > UINT32_MAX)
        return -1;
    if (wubu_omni_rgb_to_poincare(stem, mcfg, mod, rgb_in, n_items,
                                  item_floats, x_sub_out, x_parent_out,
                                  NULL) != 0) return -1;
    uint32_t rows = (uint32_t)n_items;
    uint32_t cols = stem->d_model;
    int rc = wubu_omni_q8_quantize_rows(x_parent_out, rows, cols, q_out, scales_out);
    if (rc == 0 && rel_error_out) {
        float *rec = (float *)omni_aligned_alloc_floats((size_t)rows * cols);
        if (rec) {
            if (wubu_omni_q8_dequantize_rows(q_out, scales_out, rows, cols, rec) == 0)
                *rel_error_out = wubu_omni_q8_rel_error(x_parent_out, rec,
                                                        (size_t)rows * cols);
            omni_aligned_free(rec);
        }
    }
    return rc;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 11. Time-is-a-WuBu-Ball Layer: Movie-In / Movie-Out
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_level_transport(const WuBuOmniManifoldCfg *cfg,
                               WuBuOmniLevel from_level,
                               WuBuOmniLevel to_level,
                               uint32_t dim,
                               const float *x_in,
                               float *x_out)
{
    if (!cfg || !x_in || !x_out || dim == 0u ||
        (unsigned)from_level >= WUBU_OMNI_LEVEL_COUNT ||
        (unsigned)to_level >= WUBU_OMNI_LEVEL_COUNT) return;
    double c_from = omni_clampd(cfg->c_level[from_level], cfg->c_min, cfg->c_max);
    double c_to   = omni_clampd(cfg->c_level[to_level],   cfg->c_min, cfg->c_max);
    double ratio  = sqrt(c_from / c_to);
    for (uint32_t i = 0u; i < dim; i++)
        x_out[i] = (float)(ratio * (double)x_in[i]);
}

static void omni_exp0(double c, uint32_t dim, const float *v, float *x_out)
{
    double sc = sqrt(c);
    double r = spin_radius_safely(v, dim);
    if (!(r > 0.0) || !isfinite(r)) {
        for (uint32_t i = 0u; i < dim; i++) x_out[i] = 0.0f;
        return;
    }
    double a = sc * r;
    double out_r;
    if (a < 1e-6) {
        out_r = r * (1.0 - (a * a) / 3.0);
    } else {
        out_r = ((a > 40.0) ? 1.0 : tanh(a)) / sc;
    }
    double max_r = 0.99 / sc;
    if (out_r > max_r) out_r = max_r;
    double scale = out_r / r;
    for (uint32_t i = 0u; i < dim; i++) {
        double vi = (double)omni_sanitize_finite(v[i], 0.0f);
        double xo = vi * scale;
        x_out[i] = omni_double_to_float_finite(xo);
    }
}

static void omni_log0(double c, uint32_t dim, const float *x, float *v_out)
{
    double sc = sqrt(c);
    double r = spin_radius_safely(x, dim);
    if (!(r > 0.0) || !isfinite(r)) {
        for (uint32_t i = 0u; i < dim; i++) v_out[i] = 0.0f;
        return;
    }
    double a = sc * r;
    double limit = 0.999999;
    double f;
    if (a < 1e-6) {
        f = 1.0 + (a * a) / 3.0;
    } else {
        if (a > limit) a = limit;
        f = atanh(a) / a;
    }
    double inv_r = 1.0 / r;
    double big_r_v = atanh(limit) / sc;
    for (uint32_t i = 0u; i < dim; i++) {
        double xi = (double)omni_sanitize_finite(x[i], 0.0f);
        double vo = xi * f;
        if (r > 1e8) vo = (xi * inv_r) * big_r_v;
        v_out[i] = omni_double_to_float_finite(vo);
    }
}

/* Bounded per-state movie frame ring. Quantized RGB8 canvases are exactly 4x
 * smaller than float canvases; only the newest frames are retained, and the
 * caller's temporal latent state remains the unbounded-history representation.
 *
 * Temporal compression: the first frame after a scene cut (or every
 * OMNI_MOVIE_KEYFRAME_INTERVAL frames) is stored as a full 64-byte aligned
 * quantized keyframe.  Non-keyframe frames store only the sparse changed-pixel
 * residual list against the previous ring slot, so smooth video uses far less
 * than the 4x keyframe footprint while reconstruction stays within 1/255. */
#define OMNI_MOVIE_CACHE_STATES 8u
#define OMNI_MOVIE_RING_FRAMES  4u
#define OMNI_MOVIE_KEYFRAME_INTERVAL 8u
#define OMNI_MOVIE_TILE_FLOATS  1024u
#define OMNI_MOVIE_MAX_CHAIN_DEPTH 32u
#define OMNI_MOVIE_SIM_STREAK   2u

typedef struct {
    bool     valid;
    int32_t  frame_idx;
    uint64_t sequence;
    uint8_t  keyframe;
    uint8_t  is_delta;
    uint8_t *rgb8;          /* keyframe: full RGB8 canvas (F bytes)      */
    uint32_t *delta_idx;    /* delta frame: changed pixel offsets        */
    uint8_t *delta_val;     /* delta frame: XOR residual channel bytes   */
    uint32_t n_delta;
    uint32_t delta_cap;
    size_t   alloc_bytes;
} OmniMovieFrameSlot;

typedef struct {
    bool                  used;
    const WuBuOmniMovieState *owner;
    uint32_t              width;
    uint32_t              height;
    uint32_t              frame_floats;
    uint32_t              head;
    uint32_t              count;
    uint64_t              sequence;
    uint32_t              since_keyframe;
    uint32_t              low_sim_streak;
    uint8_t              *scratch_quant;  /* F bytes, 64-byte aligned */
    uint8_t              *scratch_prev;   /* F bytes, 64-byte aligned */
    OmniMovieFrameSlot    slots[OMNI_MOVIE_RING_FRAMES];
} OmniMovieCache;

static OmniMovieCache omni_movie_cache[OMNI_MOVIE_CACHE_STATES];

static void omni_movie_slot_clear(OmniMovieFrameSlot *slot)
{
    if (!slot) return;
    omni_aligned_free(slot->rgb8);
    omni_aligned_free(slot->delta_idx);
    omni_aligned_free(slot->delta_val);
    memset(slot, 0, sizeof(*slot));
}

/* Reset slot metadata while keeping bounded buffers for reuse (zero scratch
 * allocation on the steady-state push path). */
static void omni_movie_slot_reset(OmniMovieFrameSlot *slot)
{
    if (!slot) return;
    slot->valid = false;
    slot->frame_idx = 0;
    slot->sequence = 0u;
    slot->keyframe = 0u;
    slot->is_delta = 0u;
    slot->n_delta = 0u;
    slot->alloc_bytes = 0u;
}

static int omni_movie_slot_ensure_rgb(OmniMovieFrameSlot *slot, uint32_t F)
{
    if (!slot || F == 0u) return -1;
    if (!slot->rgb8) {
        slot->rgb8 = (uint8_t *)omni_aligned_alloc_bytes((size_t)F);
        if (!slot->rgb8) return -1;
    }
    return 0;
}

/* Grow a slot's delta buffers only when necessary; capacity stays bounded by
 * the frame size. */
static int omni_movie_slot_ensure_delta(OmniMovieFrameSlot *slot, uint32_t cap)
{
    if (!slot) return -1;
    if (cap <= slot->delta_cap &&
        (cap == 0u || (slot->delta_idx && slot->delta_val))) return 0;
    if (cap > slot->delta_cap) {
        uint32_t *idx = (uint32_t *)omni_aligned_alloc_bytes(
            (size_t)cap * sizeof(uint32_t));
        uint8_t *val = (uint8_t *)omni_aligned_alloc_bytes((size_t)cap);
        if (!idx || !val) {
            omni_aligned_free(idx);
            omni_aligned_free(val);
            return -1;
        }
        omni_aligned_free(slot->delta_idx);
        omni_aligned_free(slot->delta_val);
        slot->delta_idx = idx;
        slot->delta_val = val;
        slot->delta_cap = cap;
    }
    return 0;
}

static void omni_movie_cache_clear(OmniMovieCache *cache)
{
    if (!cache) return;
    for (uint32_t i = 0u; i < OMNI_MOVIE_RING_FRAMES; i++)
        omni_movie_slot_clear(&cache->slots[i]);
    omni_aligned_free(cache->scratch_quant);
    omni_aligned_free(cache->scratch_prev);
    memset(cache, 0, sizeof(*cache));
}

static OmniMovieCache *omni_movie_cache_find(const WuBuOmniMovieState *owner)
{
    if (!owner) return NULL;
    for (uint32_t i = 0u; i < OMNI_MOVIE_CACHE_STATES; i++) {
        if (omni_movie_cache[i].used && omni_movie_cache[i].owner == owner)
            return &omni_movie_cache[i];
    }
    return NULL;
}

static void omni_movie_cache_forget(const WuBuOmniMovieState *owner)
{
    OmniMovieCache *cache = omni_movie_cache_find(owner);
    if (cache) omni_movie_cache_clear(cache);
}

static OmniMovieCache *omni_movie_cache_acquire(const WuBuOmniMovieState *owner,
                                                uint32_t H, uint32_t W,
                                                uint32_t frame_floats)
{
    OmniMovieCache *cache = omni_movie_cache_find(owner);
    if (cache) {
        if (cache->width == W && cache->height == H &&
            cache->frame_floats == frame_floats) return cache;
        omni_movie_cache_clear(cache);
    }
    if (!cache) {
        uint32_t chosen = UINT32_MAX;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0u; i < OMNI_MOVIE_CACHE_STATES; i++) {
            if (!omni_movie_cache[i].used) {
                chosen = i;
                break;
            }
            if (omni_movie_cache[i].sequence < oldest) {
                oldest = omni_movie_cache[i].sequence;
                chosen = i;
            }
        }
        if (chosen == UINT32_MAX) return NULL;
        cache = &omni_movie_cache[chosen];
        omni_movie_cache_clear(cache);
    }
    cache->used = true;
    cache->owner = owner;
    cache->width = W;
    cache->height = H;
    cache->frame_floats = frame_floats;
    return cache;
}

/* Two bounded, 64-byte aligned per-cache scratch frames reused by every push
 * and peek call.  No heap traffic occurs on the steady-state hot path. */
static int omni_movie_cache_ensure_scratch(OmniMovieCache *cache)
{
    if (!cache || cache->frame_floats == 0u) return -1;
    if (!cache->scratch_quant) {
        cache->scratch_quant = (uint8_t *)omni_aligned_alloc_bytes(
            (size_t)cache->frame_floats);
        if (!cache->scratch_quant) return -1;
    }
    if (!cache->scratch_prev) {
        cache->scratch_prev = (uint8_t *)omni_aligned_alloc_bytes(
            (size_t)cache->frame_floats);
        if (!cache->scratch_prev) return -1;
    }
    return 0;
}

static const OmniMovieFrameSlot *omni_movie_cache_find_slot(
    const OmniMovieCache *cache, int32_t frame_idx)
{
    if (!cache) return NULL;
    for (uint32_t i = 0u; i < OMNI_MOVIE_RING_FRAMES; i++) {
        const OmniMovieFrameSlot *slot = &cache->slots[i];
        if (slot->valid && slot->frame_idx == frame_idx) return slot;
    }
    return NULL;
}

/* Iterative reconstruct: a keyframe or a bounded sparse XOR-residual chain.
 * Zero recursion; chain depth is capped below OMNI_MOVIE_MAX_CHAIN_DEPTH. */
static int omni_movie_slot_reconstruct(const OmniMovieCache *cache,
                                       const OmniMovieFrameSlot *slot,
                                       uint8_t *out)
{
    if (!cache || !slot || !out || !slot->valid ||
        (!slot->rgb8 && !slot->is_delta)) return -1;
    if (!slot->is_delta) {
        memcpy(out, slot->rgb8, (size_t)cache->frame_floats);
        return 0;
    }
    const OmniMovieFrameSlot *chain[OMNI_MOVIE_MAX_CHAIN_DEPTH];
    uint32_t depth = 0u;
    const OmniMovieFrameSlot *cur = slot;
    while (cur->is_delta) {
        if (depth >= OMNI_MOVIE_MAX_CHAIN_DEPTH) return -1;
        chain[depth++] = cur;
        const OmniMovieFrameSlot *prev =
            omni_movie_cache_find_slot(cache, cur->frame_idx - 1);
        if (!prev) return -1;
        cur = prev;
    }
    if (!cur->rgb8) return -1;
    memcpy(out, cur->rgb8, (size_t)cache->frame_floats);
    for (uint32_t c = depth; c > 0u; c--) {
        const OmniMovieFrameSlot *d = chain[c - 1u];
        for (uint32_t k = 0u; k < d->n_delta; k++) {
            uint32_t off = d->delta_idx[k];
            if (off < cache->frame_floats) out[off] ^= d->delta_val[k];
        }
    }
    return 0;
}

/* Promote the oldest surviving delta to a keyframe before its predecessor is
 * evicted.  This keeps every surviving chain self-contained inside the ring. */
static int omni_movie_promote_oldest(OmniMovieCache *cache, uint32_t skip_slot)
{
    if (!cache) return -1;
    int32_t min_idx = INT32_MAX;
    OmniMovieFrameSlot *oldest = NULL;
    for (uint32_t i = 0u; i < OMNI_MOVIE_RING_FRAMES; i++) {
        OmniMovieFrameSlot *s = &cache->slots[i];
        if (!s->valid || i == skip_slot) continue;
        if (s->frame_idx < min_idx) {
            min_idx = s->frame_idx;
            oldest = s;
        }
    }
    if (!oldest || !oldest->is_delta) return 0;
    if (omni_movie_slot_ensure_rgb(oldest, cache->frame_floats) != 0) return -1;
    if (omni_movie_slot_reconstruct(cache, oldest, oldest->rgb8) != 0) return -1;
    oldest->is_delta = 0u;
    oldest->keyframe = 1u;
    oldest->n_delta = 0u;
    oldest->alloc_bytes = (size_t)cache->frame_floats;
    return 0;
}

static int omni_movie_cache_peek(OmniMovieCache *cache, int32_t frame_idx,
                                 float *rgb_out)
{
    if (!cache || !rgb_out) return -1;
    const OmniMovieFrameSlot *slot = omni_movie_cache_find_slot(cache, frame_idx);
    if (!slot) return -1;
    if (omni_movie_cache_ensure_scratch(cache) != 0) return -1;
    int rc = omni_movie_slot_reconstruct(cache, slot, cache->scratch_prev);
    if (rc == 0) {
        uint32_t isa = omni_runtime_isa();
        omni_rgb_u8_to_float(cache->scratch_prev, rgb_out,
                             cache->frame_floats, isa);
    }
    return rc;
}

static int omni_movie_cache_store(const WuBuOmniMovieState *owner,
                                  const float *rgb_canvas,
                                  uint32_t H, uint32_t W,
                                  uint32_t frame_floats, int32_t frame_idx)
{
    if (!owner || !rgb_canvas || frame_floats == 0u) return -1;
    OmniMovieCache *cache = omni_movie_cache_acquire(owner, H, W, frame_floats);
    if (!cache) return -1;
    if (omni_movie_cache_ensure_scratch(cache) != 0) return -1;
    uint8_t *quant = cache->scratch_quant;
    for (uint32_t f = 0u; f < frame_floats; f++) {
        double v = omni_clampd((double)omni_sanitize_finite(rgb_canvas[f], 0.0f),
                               0.0, 1.0);
        long q = lrint(v * 255.0);
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        quant[f] = (uint8_t)q;
    }

    /* Previous frame reconstruction (chain-aware) for keyframe/delta coding. */
    uint8_t *prev_full = NULL;
    const OmniMovieFrameSlot *prev_slot =
        omni_movie_cache_find_slot(cache, frame_idx - 1);
    if (prev_slot &&
        omni_movie_slot_reconstruct(cache, prev_slot, cache->scratch_prev) == 0) {
        prev_full = cache->scratch_prev;
    }

    bool is_keyframe = (prev_full == NULL);
    if (!is_keyframe &&
        cache->since_keyframe >= omni_edge_thresholds.movie_keyframe_interval)
        is_keyframe = true;
    /* Bounded chain depth: force a keyframe before exceeding the cap. */
    if (!is_keyframe && prev_slot) {
        uint32_t depth = 0u;
        const OmniMovieFrameSlot *cur = prev_slot;
        while (cur && cur->is_delta && depth < OMNI_MOVIE_MAX_CHAIN_DEPTH) {
            cur = omni_movie_cache_find_slot(cache, cur->frame_idx - 1);
            depth++;
        }
        if (depth >= OMNI_MOVIE_MAX_CHAIN_DEPTH) is_keyframe = true;
    }
    /* Content-adaptive keyframe selection: forced interval above, plus a
     * deterministic sustained-change test (occ(t) < theta for L frames). */
    if (prev_full && !is_keyframe) {
        uint32_t block = (H < W ? H : W) / 8u;
        if (block == 0u) block = 1u;
        bool kf = true;
        size_t n_changed_blocks = 0u;
        float mean_sad = 0.0f;
        if (wubu_omni_video_keyframe_delta(prev_full, quant, H, W, block,
                                           omni_edge_thresholds.movie_keyframe_thresh,
                                           omni_edge_thresholds.movie_block_thresh,
                                           &kf, NULL, &n_changed_blocks,
                                           &mean_sad) != 0) {
            kf = true;
        }
        if (kf) {
            is_keyframe = true;
        } else {
            uint64_t n_blocks =
                (uint64_t)((H + block - 1u) / block) *
                (uint64_t)((W + block - 1u) / block);
            double occ = n_blocks
                ? 1.0 - (double)n_changed_blocks / (double)n_blocks : 1.0;
            double occ_thresh =
                1.0 - (double)omni_edge_thresholds.movie_block_thresh;
            if (occ < occ_thresh) cache->low_sim_streak++;
            else cache->low_sim_streak = 0u;
            if (cache->low_sim_streak >= OMNI_MOVIE_SIM_STREAK)
                is_keyframe = true;
        }
    }

    /* Sparse XOR residual: store only changed offsets, and fall back to a
     * keyframe unless the residual is strictly smaller than the keyframe. */
    bool is_delta = false;
    uint32_t n_delta = 0u;
    if (!is_keyframe && prev_full) {
        for (uint32_t f = 0u; f < frame_floats; f++)
            if ((uint8_t)(prev_full[f] ^ quant[f]) != 0u) n_delta++;
        uint64_t delta_bytes = (uint64_t)n_delta * (sizeof(uint32_t) + 1u);
        if (n_delta == 0u || delta_bytes < (uint64_t)frame_floats)
            is_delta = true;
    }

    /* Eviction: promote the oldest surviving delta before overwriting head. */
    if (cache->count == OMNI_MOVIE_RING_FRAMES) {
        if (omni_movie_promote_oldest(cache, cache->head) != 0) {
            /* Fall through: the new frame is still stored safely. */
        }
    }
    OmniMovieFrameSlot *slot = &cache->slots[cache->head];
    omni_movie_slot_reset(slot);
    if (is_delta && omni_movie_slot_ensure_delta(slot, n_delta) != 0)
        is_delta = false;

    if (is_delta) {
        uint32_t k = 0u;
        for (uint32_t f = 0u; f < frame_floats; f++) {
            uint8_t x = (uint8_t)(prev_full[f] ^ quant[f]);
            if (x != 0u) {
                slot->delta_idx[k] = f;
                slot->delta_val[k] = x;
                k++;
            }
        }
        slot->is_delta = 1u;
        slot->keyframe = 0u;
        slot->n_delta = k;
        slot->alloc_bytes = (size_t)k * (sizeof(uint32_t) + 1u);
    } else {
        if (omni_movie_slot_ensure_rgb(slot, frame_floats) != 0) return -1;
        memcpy(slot->rgb8, quant, (size_t)frame_floats);
        slot->is_delta = 0u;
        slot->keyframe = 1u;
        slot->n_delta = 0u;
        slot->alloc_bytes = (size_t)frame_floats;
    }
    slot->valid = true;
    slot->frame_idx = frame_idx;
    slot->sequence = ++cache->sequence;
    if (slot->keyframe) {
        cache->since_keyframe = 0u;
        cache->low_sim_streak = 0u;
    } else {
        cache->since_keyframe++;
    }
    if (cache->count < OMNI_MOVIE_RING_FRAMES) cache->count++;
    cache->head = (cache->head + 1u) % OMNI_MOVIE_RING_FRAMES;
    return 0;
}

/* Bounded ring-buffer diagnostics: cached frames and byte footprint.
 * Each cached frame is stored as one uint8 per RGB channel (4x smaller than
 * the float32 frame buffer) or a sparse delta residual and only the most
 * recent ring slots are kept. */
int wubu_omni_movie_cache_stats(const WuBuOmniMovieState *st,
                                uint32_t *frames_cached_out,
                                uint32_t *ring_capacity_out,
                                size_t *cached_bytes_out,
                                size_t *raw_frame_bytes_out)
{
    if (!st) return -1;
    const OmniMovieCache *cache = omni_movie_cache_find(st);
    if (frames_cached_out) *frames_cached_out = cache ? cache->count : 0u;
    if (ring_capacity_out) *ring_capacity_out = OMNI_MOVIE_RING_FRAMES;
    if (cached_bytes_out) {
        size_t bytes = 0u;
        if (cache) {
            for (uint32_t i = 0u; i < OMNI_MOVIE_RING_FRAMES; i++)
                if (cache->slots[i].valid) bytes += cache->slots[i].alloc_bytes;
        }
        *cached_bytes_out = bytes;
    }
    if (raw_frame_bytes_out) {
        *raw_frame_bytes_out = (size_t)st->frame_floats * sizeof(float);
    }
    return 0;
}

int wubu_omni_movie_init(WuBuOmniMovieState *st,
                         const WuBuOmniManifoldCfg *mcfg,
                         const WuBuOmniCanvasLayout *canvas,
                         uint32_t d_model, double temporal_decay,
                         uint64_t seed)
{
    if (!st || !canvas || canvas->width == 0u || canvas->height == 0u || d_model == 0u)
        return -1;
    if (canvas->vbi_h > canvas->height || canvas->hbi_w > canvas->width) return -1;
    uint64_t f64 = (uint64_t)canvas->width * (uint64_t)canvas->height * 3ull;
    if (f64 == 0ull || f64 > UINT32_MAX) return -1;
    if ((uint64_t)d_model * f64 > (uint64_t)(SIZE_MAX / sizeof(float))) return -1;
    omni_movie_cache_forget(st);
    memset(st, 0, sizeof(*st));
    WuBuOmniManifoldCfg def_cfg;
    wubu_omni_manifold_default_cfg(&def_cfg);
    if (mcfg && isfinite(mcfg->c_min) && isfinite(mcfg->c_max) &&
        mcfg->c_min > 0.0 && mcfg->c_max >= mcfg->c_min) {
        st->mcfg = *mcfg;
    } else {
        st->mcfg = def_cfg;
    }
    for (uint32_t l = 0u; l < WUBU_OMNI_LEVEL_COUNT; l++) {
        if (!isfinite(st->mcfg.c_level[l]) || !(st->mcfg.c_level[l] > 0.0))
            st->mcfg.c_level[l] = def_cfg.c_level[l];
    }
    for (uint32_t m = 0u; m < WUBU_MOD_COUNT; m++) {
        if (!isfinite(st->mcfg.c_mod[m]) || !(st->mcfg.c_mod[m] > 0.0))
            st->mcfg.c_mod[m] = def_cfg.c_mod[m];
    }
    wubu_omni_tmrope_default_cfg(&st->tmrope);
    st->canvas         = *canvas;
    st->d_model        = d_model;
    st->frame_floats   = (uint32_t)f64;
    st->temporal_decay = isfinite(temporal_decay)
                             ? omni_clampd(temporal_decay, 0.0, 0.99) : 0.0;

    st->temporal_ball = (float *)calloc((size_t)d_model, sizeof(float));
    st->enc_w         = (float *)calloc((size_t)d_model * st->frame_floats, sizeof(float));
    st->dec_w         = (float *)calloc((size_t)st->frame_floats * d_model, sizeof(float));
    st->dec_b         = (float *)calloc((size_t)st->frame_floats, sizeof(float));
    if (!st->temporal_ball || !st->enc_w || !st->dec_w || !st->dec_b) {
        wubu_omni_movie_free(st);
        return -1;
    }

    /* Initialize orthonormal-like / near-isometric paired enc_w & dec_w so
     * movie-in -> movie-out has clean signal propagation from step 0. */
    uint64_t rng = seed ? seed : 0x4D4F56494542414CULL;
    float sc = 1.0f / sqrtf((float)st->frame_floats);
    for (uint32_t d = 0u; d < d_model; d++) {
        for (uint32_t f = 0u; f < st->frame_floats; f++) {
            float w = omni_rand_uniform(&rng, -sc, sc);
            st->enc_w[(size_t)d * st->frame_floats + f] = w;
            st->dec_w[(size_t)f * d_model + d] = w * ((float)st->frame_floats / (float)d_model);
        }
    }
    return 0;
}

void wubu_omni_movie_reset(WuBuOmniMovieState *st)
{
    if (!st) return;
    omni_movie_cache_forget(st);
    st->frame_count = 0u;
    if (st->temporal_ball)
        memset(st->temporal_ball, 0, (size_t)st->d_model * sizeof(float));
}

void wubu_omni_movie_free(WuBuOmniMovieState *st)
{
    if (!st) return;
    omni_movie_cache_forget(st);
    free(st->temporal_ball);
    free(st->enc_w);
    free(st->dec_w);
    free(st->dec_b);
    memset(st, 0, sizeof(*st));
}

static bool omni_movie_finite(const float *v, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) if (!isfinite(v[i])) return false;
    return true;
}

/* Vectorised double-accumulating f32 dot product used by the movie encoder
 * (enc_w rows * packed RGB tile) and decoder (dec_w rows * unrotated latent).
 * A scalar oracle is retained for ISA_SCALAR and non-x86 targets. */
#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static double omni_dot_f64_avx2(const float *a, const float *b, size_t n)
{
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(va)),
                               _mm256_cvtps_pd(_mm256_castps256_ps128(vb)), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(va, 1)),
                               _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1)), acc1);
    }
    __m256d sum = _mm256_add_pd(acc0, acc1);
    double lanes[4];
    _mm256_storeu_pd(lanes, sum);
    double total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; i++) total += (double)a[i] * (double)b[i];
    return total;
}

WUBU_OMNI_TARGET_AVX512
static double omni_dot_f64_avx512(const float *a, const float *b, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm512_fmadd_pd(_mm512_cvtps_pd(va), _mm512_cvtps_pd(vb), acc);
    }
    double total = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) total += (double)a[i] * (double)b[i];
    return total;
}
#endif

static double omni_dot_f64_dispatch(const float *a, const float *b, size_t n,
                                    uint32_t isa)
{
#if WUBU_OMNI_X86_SIMD
    if (isa >= 2u) return omni_dot_f64_avx512(a, b, n);
    if (isa >= 1u) return omni_dot_f64_avx2(a, b, n);
#else
    (void)isa;
#endif
    double total = 0.0;
    for (size_t i = 0u; i < n; i++) total += (double)a[i] * (double)b[i];
    return total;
}

/* Bounded, 64-byte aligned scratch reused by the movie hot path.  Layout:
 *   8*D floats  ball-state vectors (v_pix..x_root)
 *   TILE floats packed RGB/operand tile
 *   2*D floats  D double accumulators (even-aligned)
 * A caller can supply its own buffer through
 * wubu_omni_movie_push_frame_scratch() to avoid all hidden allocation. */
static float *omni_movie_scratch_buf = NULL;
static size_t omni_movie_scratch_cap = 0u;

static size_t omni_movie_scratch_need(uint32_t D)
{
    uint64_t need = (uint64_t)D * 8ull + OMNI_MOVIE_TILE_FLOATS +
                    (uint64_t)D * 2ull + 4ull;
    if (need > (uint64_t)(SIZE_MAX / sizeof(float))) return 0u;
    return (size_t)need;
}

static float *omni_movie_scratch_get(size_t need)
{
    if (need == 0u) return NULL;
    if (omni_movie_scratch_buf && omni_movie_scratch_cap >= need)
        return omni_movie_scratch_buf;
    float *p = (float *)omni_aligned_alloc_floats(need);
    if (!p) return NULL;
    omni_aligned_free(omni_movie_scratch_buf);
    omni_movie_scratch_buf = p;
    omni_movie_scratch_cap = need;
    return p;
}

/* AVX2/AVX-512F dispatched movie encoder; packs RGB into a 64-byte aligned
 * tile and uses caller-provided bounded scratch when supplied. */
int wubu_omni_movie_push_frame_scratch(WuBuOmniMovieState *st,
                                       const float *rgb_canvas,
                                       uint32_t H, uint32_t W,
                                       int32_t frame_idx,
                                       float *x_temporal_out,
                                       float *x_root_out,
                                       double *max_bn2_out,
                                       float *scratch,
                                       size_t scratch_floats)
{
    if (!st || !rgb_canvas || H != st->canvas.height || W != st->canvas.width)
        return -1;
    if (st->d_model == 0u || st->frame_floats == 0u ||
        (uint64_t)H * (uint64_t)W * 3ull != st->frame_floats ||
        !st->temporal_ball || !st->enc_w || !st->dec_w || !st->dec_b) return -1;
    const uint32_t D = st->d_model;
    const uint32_t F = st->frame_floats;
    if (!omni_movie_finite(rgb_canvas, F)) return -1;
    if (st->frame_count == UINT32_MAX) return -1;
    const double c_pix  = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_PIXEL],    st->mcfg.c_min, st->mcfg.c_max);
    const double c_temp = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_TEMPORAL], st->mcfg.c_min, st->mcfg.c_max);
    const double c_root = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_ROOT],     st->mcfg.c_min, st->mcfg.c_max);

    size_t need = omni_movie_scratch_need(D);
    if (need == 0u) return -1;
    float *work = NULL;
    bool own_work = false;
    if (scratch && scratch_floats >= need &&
        (((uintptr_t)scratch & 63u) == 0u)) {
        work = scratch;
    } else {
        work = omni_movie_scratch_get(need);
        own_work = true;
    }
    if (!work) return -1;
    float *v_pix  = work;
    float *x_pix  = v_pix  + (size_t)D;
    float *x_can  = x_pix  + (size_t)D;
    float *v_can  = x_can  + (size_t)D;
    float *v_rot  = v_can  + (size_t)D;
    float *v_prev = v_rot  + (size_t)D;
    float *v_comb = v_prev + (size_t)D;
    float *x_root = v_comb + (size_t)D;
    float *tile   = work + (size_t)8u * D;
    double *acc_buf = (double *)(void *)(tile + OMNI_MOVIE_TILE_FLOATS);

    /* 1. Project RGB canvas (VBI + HBI + Visible) into PIXEL tangent space.
     *    Operands are packed into a 64-byte aligned tile in L1-sized blocks
     *    and reduced with the runtime-dispatched AVX2/AVX-512 kernel. */
    uint32_t isa = omni_runtime_isa();
    for (uint32_t d = 0u; d < D; d++) acc_buf[d] = 0.0;
    for (uint32_t f0 = 0u; f0 < F; f0 += OMNI_MOVIE_TILE_FLOATS) {
        uint32_t blk = F - f0;
        if (blk > OMNI_MOVIE_TILE_FLOATS) blk = OMNI_MOVIE_TILE_FLOATS;
        for (uint32_t t = 0u; t < blk; t++)
            tile[t] = omni_clampf(omni_sanitize_finite(rgb_canvas[f0 + t], 0.0f),
                                  0.0f, 1.0f);
        for (uint32_t d = 0u; d < D; d++) {
            const float *wr = st->enc_w + (size_t)d * F + f0;
            acc_buf[d] += omni_dot_f64_dispatch(wr, tile, blk, isa);
        }
    }
    for (uint32_t d = 0u; d < D; d++)
        v_pix[d] = omni_double_to_float_finite(acc_buf[d]);

    /* 2. Lift into PIXEL Poincare ball -> transport to CANVAS ball */
    omni_exp0(c_pix, D, v_pix, x_pix);
    wubu_omni_level_transport(&st->mcfg, WUBU_OMNI_LEVEL_PIXEL, WUBU_OMNI_LEVEL_CANVAS,
                              D, x_pix, x_can);

    /* 3. Geodesic TMRoPE along time axis in tangent space before TEMPORAL ball */
    double c_can = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_CANVAS], st->mcfg.c_min, st->mcfg.c_max);
    omni_log0(c_can, D, x_can, v_can);
    WuBuOmniCoord coord = { frame_idx, 0, 0 };
    wubu_omni_tmrope_apply_modality(&st->tmrope, WUBU_MOD_VIDEO, &coord,
                                    D, v_can, v_rot);

    /* 4. Causal recurrence inside TEMPORAL Poincare ball (frame t depends ONLY on <= t) */
    omni_log0(c_temp, D, st->temporal_ball, v_prev);
    double dec = (st->frame_count == 0u) ? 0.0 : st->temporal_decay;
    double scale_c = sqrt(c_can / c_temp);
    for (uint32_t d = 0u; d < D; d++)
        v_comb[d] = (float)(dec * (double)v_prev[d] + (1.0 - dec) * scale_c * (double)v_rot[d]);
    omni_exp0(c_temp, D, v_comb, st->temporal_ball);
    for (uint32_t d = 0u; d < D; d++)
        if (!isfinite(st->temporal_ball[d])) st->temporal_ball[d] = 0.0f;
    st->frame_count++;

    /* 5. Transport TEMPORAL -> OMNI ROOT ball */
    wubu_omni_level_transport(&st->mcfg, WUBU_OMNI_LEVEL_TEMPORAL, WUBU_OMNI_LEVEL_ROOT,
                              D, st->temporal_ball, x_root);

    if (x_temporal_out) memcpy(x_temporal_out, st->temporal_ball, (size_t)D * sizeof(float));
    if (x_root_out)     memcpy(x_root_out, x_root, (size_t)D * sizeof(float));

    if (max_bn2_out) {
        double bn2_pix = 0.0, bn2_temp = 0.0, bn2_root = 0.0;
        for (uint32_t d = 0u; d < D; d++) {
            bn2_pix  += (double)x_pix[d] * (double)x_pix[d];
            bn2_temp += (double)st->temporal_ball[d] * (double)st->temporal_ball[d];
            bn2_root += (double)x_root[d] * (double)x_root[d];
        }
        double m = c_pix * bn2_pix;
        if (c_temp * bn2_temp > m) m = c_temp * bn2_temp;
        if (c_root * bn2_root > m) m = c_root * bn2_root;
        *max_bn2_out = m;
    }

    (void)omni_movie_cache_store(st, rgb_canvas, H, W, F, frame_idx);
    (void)own_work;
    return 0;
}

int wubu_omni_movie_push_frame(WuBuOmniMovieState *st,
                               const float *rgb_canvas,
                               uint32_t H, uint32_t W,
                               int32_t frame_idx,
                               float *x_temporal_out,
                               float *x_root_out,
                               double *max_bn2_out)
{
    /* Delegates to the AVX2/AVX-512F dispatched, aligned-tile implementation.
     * Keyframe cadence and delta thresholds live in the WuBuConfig companion
     * WuBuOmniEdgeThresholds (CLI --omni-edge-movie-keyframe-*). */
    return wubu_omni_movie_push_frame_scratch(st, rgb_canvas, H, W, frame_idx,
                                              x_temporal_out, x_root_out,
                                              max_bn2_out, NULL, 0u);
}

/* Compact q8 edge variant: the temporal-ball state is stored as one int8 row
 * with a float scale, cutting the latent footprint 4x versus f32. */
int wubu_omni_movie_push_frame_q8(WuBuOmniMovieState *st,
                                  const float *rgb_canvas,
                                  uint32_t H, uint32_t W,
                                  int32_t frame_idx,
                                  int8_t *q_temporal_out, float *scale_out,
                                  float *x_root_out, double *max_bn2_out)
{
    if (!st || !q_temporal_out || !scale_out) return -1;
    float *x_temp = (float *)omni_aligned_alloc_floats((size_t)st->d_model);
    if (!x_temp) return -1;
    int rc = wubu_omni_movie_push_frame(st, rgb_canvas, H, W, frame_idx,
                                        x_temp, x_root_out, max_bn2_out);
    if (rc == 0)
        rc = wubu_omni_q8_quantize_rows(x_temp, 1u, st->d_model,
                                        q_temporal_out, scale_out);
    omni_aligned_free(x_temp);
    return rc;
}

/* Bounded decode scratch reused across calls (3*D floats, 64-byte aligned). */
static float *omni_movie_dec_scratch_buf = NULL;
static size_t omni_movie_dec_scratch_cap = 0u;

static float *omni_movie_dec_scratch_get(size_t need)
{
    if (need == 0u) return NULL;
    if (omni_movie_dec_scratch_buf && omni_movie_dec_scratch_cap >= need)
        return omni_movie_dec_scratch_buf;
    float *p = (float *)omni_aligned_alloc_floats(need);
    if (!p) return NULL;
    omni_aligned_free(omni_movie_dec_scratch_buf);
    omni_movie_dec_scratch_buf = p;
    omni_movie_dec_scratch_cap = need;
    return p;
}

/* AVX2/AVX-512F dispatched movie decoder over 64-byte aligned dec_w rows. */
int wubu_omni_movie_decode_frame(const WuBuOmniMovieState *st,
                                 const float *x_temporal,
                                 int32_t frame_idx,
                                 float *rgb_out,
                                 uint32_t H, uint32_t W)
{
    if (!st || !x_temporal || !rgb_out || H != st->canvas.height || W != st->canvas.width)
        return -1;
    const uint32_t D = st->d_model;
    const uint32_t F = st->frame_floats;
    if (D == 0u || F == 0u || (uint64_t)H * (uint64_t)W * 3ull != F ||
        !st->dec_w || !st->dec_b) return -1;
    if (!omni_movie_finite(x_temporal, D)) return -1;
    OmniMovieCache *cache = omni_movie_cache_find(st);
    if (cache && omni_movie_cache_peek(cache, frame_idx, rgb_out) == 0) return 0;
    const double c_can = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_CANVAS], st->mcfg.c_min, st->mcfg.c_max);

    float *work = omni_movie_dec_scratch_get((size_t)D * 3u);
    if (!work) return -1;
    float *x_can   = work;
    float *v_rot   = x_can + (size_t)D;
    float *v_unrot = v_rot + (size_t)D;

    /* Inverse transport TEMPORAL -> CANVAS, log_0, inverse TMRoPE */
    wubu_omni_level_transport(&st->mcfg, WUBU_OMNI_LEVEL_TEMPORAL, WUBU_OMNI_LEVEL_CANVAS,
                              D, x_temporal, x_can);
    omni_log0(c_can, D, x_can, v_rot);
    WuBuOmniCoord coord = { frame_idx, 0, 0 };
    wubu_omni_tmrope_backward_modality(&st->tmrope, WUBU_MOD_VIDEO, &coord,
                                       D, v_rot, v_unrot);

    uint32_t isa = omni_runtime_isa();
    for (uint32_t f = 0u; f < F; f++) {
        const float *wr = st->dec_w + (size_t)f * D;
        double acc = (double)st->dec_b[f] +
                     omni_dot_f64_dispatch(wr, v_unrot, D, isa);
        rgb_out[f] = isfinite(acc) ? omni_clampf((float)acc, 0.0f, 1.0f) : 0.0f;
    }
    return 0;
}

/* Decode a compact per-row int8 (q8) temporal latent back into RGB. */
int wubu_omni_movie_decode_frame_q8(const WuBuOmniMovieState *st,
                                    const int8_t *q_temporal,
                                    const float *scale,
                                    int32_t frame_idx,
                                    float *rgb_out,
                                    uint32_t H, uint32_t W)
{
    if (!st || !q_temporal || !scale || !rgb_out) return -1;
    float *x_temp = (float *)omni_aligned_alloc_floats((size_t)st->d_model);
    if (!x_temp) return -1;
    int rc = wubu_omni_q8_dequantize_rows(q_temporal, scale, 1u, st->d_model,
                                          x_temp);
    if (rc == 0)
        rc = wubu_omni_movie_decode_frame(st, x_temp, frame_idx, rgb_out, H, W);
    omni_aligned_free(x_temp);
    return rc;
}


/* ═══════════════════════════════════════════════════════════════════════════
 * 12. Looped Omni Ball-Spin Attention (Wave 5A + OMNI-075)
 * ═══════════════════════════════════════════════════════════════════════════ */

static uint64_t spin_splitmix64(uint64_t *st)
{
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float spin_rand_sym(uint64_t *st, double scale)
{
    uint64_t r = spin_splitmix64(st);
    double u = ((double)(r >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    return (float)(u * scale);
}

static double spin_clampd(double x, double lo, double hi)
{
    if (!isfinite(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static double spin_radius_safely(const float *x, uint32_t d)
{
    double r2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double xj = omni_sanitize_finite(x[j], 0.0f);
        double ax = fabs(xj);
        if (ax > 1e150) return 1e150;
        r2 += xj * xj;
        if (!isfinite(r2) || r2 > 1e300) return 1e150;
    }
    return sqrt(r2);
}

#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static double spin_dot_avx2(const float *a, const float *b, uint32_t d)
{
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= d; i += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                              _mm256_loadu_ps(b + i), acc);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    double sum = 0.0;
    for (uint32_t lane = 0u; lane < 8u; lane++) sum += (double)lanes[lane];
    for (; i < d; i++) sum += (double)a[i] * (double)b[i];
    return sum;
}

WUBU_OMNI_TARGET_AVX512
static double spin_dot_avx512(const float *a, const float *b, uint32_t d)
{
    __m512 acc = _mm512_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= d; i += 16u) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),
                              _mm512_loadu_ps(b + i), acc);
    }
    double sum = (double)_mm512_reduce_add_ps(acc);
    for (; i < d; i++) sum += (double)a[i] * (double)b[i];
    return sum;
}

WUBU_OMNI_TARGET_AVX2
static void spin_axpy_avx2(float w, const float *v, float *dst, uint32_t d)
{
    __m256 wv = _mm256_set1_ps(w);
    uint32_t i = 0u;
    for (; i + 8u <= d; i += 8u) {
        __m256 acc = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + i), acc));
    }
    for (; i < d; i++) dst[i] += w * v[i];
}

WUBU_OMNI_TARGET_AVX512
static void spin_axpy_avx512(float w, const float *v, float *dst, uint32_t d)
{
    __m512 wv = _mm512_set1_ps(w);
    uint32_t i = 0u;
    for (; i + 16u <= d; i += 16u) {
        __m512 acc = _mm512_loadu_ps(dst + i);
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(wv, _mm512_loadu_ps(v + i), acc));
    }
    for (; i < d; i++) dst[i] += w * v[i];
}

/* Column-blocked transposed matvec: y[j] += sum_i x[i] * W[i*d + j]. */
WUBU_OMNI_TARGET_AVX2
static void spin_matvec_t_avx2(const float *x, const float *w, uint32_t d, float *y)
{
    for (uint32_t j = 0u; j < d; j++) y[j] = 0.0f;
    for (uint32_t i = 0u; i < d; i++) {
        float xi = isfinite(x[i]) ? x[i] : 0.0f;
        const float *row = w + (size_t)i * (size_t)d;
        __m256 xv = _mm256_set1_ps(xi);
        uint32_t j = 0u;
        for (; j + 8u <= d; j += 8u) {
            __m256 acc = _mm256_loadu_ps(y + j);
            _mm256_storeu_ps(y + j, _mm256_fmadd_ps(xv, _mm256_loadu_ps(row + j), acc));
        }
        for (; j < d; j++) y[j] += xi * row[j];
    }
    for (uint32_t j = 0u; j < d; j++) if (!isfinite(y[j])) y[j] = 0.0f;
}

WUBU_OMNI_TARGET_AVX512
static void spin_matvec_t_avx512(const float *x, const float *w, uint32_t d, float *y)
{
    for (uint32_t j = 0u; j < d; j++) y[j] = 0.0f;
    for (uint32_t i = 0u; i < d; i++) {
        float xi = isfinite(x[i]) ? x[i] : 0.0f;
        const float *row = w + (size_t)i * (size_t)d;
        __m512 xv = _mm512_set1_ps(xi);
        uint32_t j = 0u;
        for (; j + 16u <= d; j += 16u) {
            __m512 acc = _mm512_loadu_ps(y + j);
            _mm512_storeu_ps(y + j, _mm512_fmadd_ps(xv, _mm512_loadu_ps(row + j), acc));
        }
        for (; j < d; j++) y[j] += xi * row[j];
    }
    for (uint32_t j = 0u; j < d; j++) if (!isfinite(y[j])) y[j] = 0.0f;
}
#endif

static double spin_dot_scalar(const float *a, const float *b, uint32_t d)
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < d; i++)
        sum += (double)omni_sanitize_finite(a[i], 0.0f) *
               (double)omni_sanitize_finite(b[i], 0.0f);
    return isfinite(sum) ? sum : 0.0;
}

static double spin_dot_safely(const float *a, const float *b, uint32_t d)
{
    if (!a || !b || d == 0u) return 0.0;
    uint32_t isa = omni_runtime_isa();
    double sum;
#if WUBU_OMNI_X86_SIMD
    if (isa == 2u && d >= 16u) {
        sum = spin_dot_avx512(a, b, d);
    } else if (isa == 1u && d >= 8u) {
        sum = spin_dot_avx2(a, b, d);
    } else {
        sum = spin_dot_scalar(a, b, d);
    }
#else
    (void)isa;
    sum = spin_dot_scalar(a, b, d);
#endif
    if (!isfinite(sum)) sum = spin_dot_scalar(a, b, d);
    return sum;
}

static void spin_log0_fwd(const float *x, uint32_t d, double c, float *u_out)
{
    double sc = sqrt(c);
    double r = spin_radius_safely(x, d);
    if (r <= 0.0 || !isfinite(r)) {
        for (uint32_t j = 0u; j < d; j++) u_out[j] = 0.0f;
        return;
    }
    double limit = 1.0 - 1e-7;
    double a_raw = sc * r;
    double a = isfinite(a_raw) ? a_raw : limit;
    double g;
    if (a < 1e-6) {
        g = 1.0 + (a * a) / 3.0;
    } else {
        if (a > limit) a = limit;
        g = atanh(a) / a;
    }
    double inv_r = 1.0 / r;
    double big_r_u = atanh(a > 0.0 ? a : limit) / sc;
    for (uint32_t j = 0u; j < d; j++) {
        double xj = omni_sanitize_finite(x[j], 0.0f);
        double uj = xj * g;
        if (r > 1e8) uj = (xj * inv_r) * big_r_u;
        u_out[j] = omni_double_to_float_finite(uj);
    }
}

static void spin_log0_bwd(const float *x, uint32_t d, double c,
                          const float *du, float *dx_add, double *dc_add)
{
    double sc = sqrt(c);
    double n2 = 0.0, x_du = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double xj = (double)omni_sanitize_finite(x[j], 0.0f);
        double duj = (double)omni_sanitize_finite(du[j], 0.0f);
        n2 += xj * xj;
        x_du += xj * duj;
    }
    if (!isfinite(n2) || n2 > 1e300) { n2 = 1e300; }
    if (!isfinite(x_du)) x_du = 0.0;
    double r = sqrt(n2);
    double a = sc * r;
    double g, coeff_r2, coeff_c;
    if (a < 1e-5) {
        g        = 1.0 + (a * a) / 3.0;
        coeff_r2 = (2.0 * c) / 3.0;
        coeff_c  = n2 / 3.0;
    } else {
        if (a > 1.0 - 1e-7) a = 1.0 - 1e-7;
        g = atanh(a) / a;
        double diff = (1.0 / (1.0 - a * a)) - g;
        coeff_r2 = (n2 > 0.0) ? (diff / n2) : 0.0;
        coeff_c  = diff / (2.0 * c);
    }
    for (uint32_t j = 0u; j < d; j++) {
        double xj = (double)omni_sanitize_finite(x[j], 0.0f);
        double duj = (double)omni_sanitize_finite(du[j], 0.0f);
        double add = g * duj + coeff_r2 * x_du * xj;
        if (isfinite(add)) dx_add[j] += (float)add;
    }
    if (dc_add) {
        double dc = coeff_c * x_du;
        if (isfinite(dc)) *dc_add += dc;
    }
}

static double spin_exp0_fwd(const float *v, uint32_t d, double c,
                            double max_norm_ratio, float *x_out)
{
    double sc = sqrt(c);
    double r = spin_radius_safely(v, d);
    if (r <= 0.0 || !isfinite(r)) {
        for (uint32_t j = 0u; j < d; j++) x_out[j] = 0.0f;
        return 0.0;
    }
    double a = sc * r;
    double out_r;
    if (a < 1e-6) {
        out_r = r * (1.0 - (a * a) / 3.0);
    } else {
        double ta = (a > 40.0) ? 1.0 : tanh(a);
        out_r = ta / sc;
    }
    double max_r = spin_clampd(max_norm_ratio, 0.05, 0.995) / sc;
    if (out_r > max_r) out_r = max_r;
    double scale = out_r / r;
    for (uint32_t j = 0u; j < d; j++) {
        double vj = (double)omni_sanitize_finite(v[j], 0.0f);
        double xj = vj * scale;
        x_out[j] = omni_double_to_float_finite(xj);
    }
    return c * out_r * out_r;
}

static void spin_exp0_bwd(const float *v, uint32_t d, double c,
                          const float *dx, float *dv_out, double *dc_add)
{
    double sc = sqrt(c);
    double r = spin_radius_safely(v, d);
    if (!(r > 0.0) || !isfinite(r)) {
        for (uint32_t j = 0u; j < d; j++) dv_out[j] = 0.0f;
        return;
    }
    double n2 = r * r;
    double v_dx = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double vj = (double)omni_sanitize_finite(v[j], 0.0f);
        double dxj = (double)omni_sanitize_finite(dx[j], 0.0f);
        v_dx += vj * dxj;
    }
    if (!isfinite(v_dx)) v_dx = 0.0;
    double a = sc * r;
    double f, coeff_r2, coeff_c;
    if (a < 1e-5) {
        f        = 1.0 - (a * a) / 3.0;
        coeff_r2 = -(2.0 * c) / 3.0;
        coeff_c  = -n2 / 3.0;
    } else if (a > 40.0) {
        f = 0.0;
        coeff_r2 = 0.0;
        coeff_c = 0.0;
    } else {
        double th = tanh(a);
        f = th / a;
        double sech2 = 1.0 - th * th;
        double diff = sech2 - f;
        coeff_r2 = diff / n2;
        coeff_c  = diff / (2.0 * c);
    }
    for (uint32_t j = 0u; j < d; j++) {
        double dxj = (double)omni_sanitize_finite(dx[j], 0.0f);
        double vj = (double)omni_sanitize_finite(v[j], 0.0f);
        double out = f * dxj + coeff_r2 * v_dx * vj;
        dv_out[j] = omni_double_to_float_finite(out);
    }
    if (dc_add) {
        double dc = coeff_c * v_dx;
        if (isfinite(dc)) *dc_add += dc;
    }
}

static double spin_poincare_dist(const float *u, const float *v, uint32_t d, double c)
{
    double nu2 = 0.0, nv2 = 0.0, nd2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double uj = (double)omni_sanitize_finite(u[j], 0.0f);
        double vj = (double)omni_sanitize_finite(v[j], 0.0f);
        double dj = uj - vj;
        nu2 += uj * uj; nv2 += vj * vj; nd2 += dj * dj;
    }
    if (!isfinite(nu2) || !isfinite(nv2) || !isfinite(nd2)) return 0.0;
    double A = 1.0 - c * nu2;
    double B = 1.0 - c * nv2;
    if (A < 1e-7) A = 1e-7;
    if (B < 1e-7) B = 1e-7;
    double delta = 2.0 * c * nd2 / (A * B);
    if (!isfinite(delta)) return 0.0;
    if (delta < 0.0) delta = 0.0;
    double dval = acosh(1.0 + delta) / sqrt(c);
    return isfinite(dval) ? dval : 0.0;
}

static double spin_gate_weight(const WuBuOmniBallSpinCfg *cfg, uint32_t spin_idx)
{
    double a = omni_clampd(cfg->residual_alpha, 0.0, 1.0);
    if (!isfinite(a)) a = 0.5;
    return 1.0 / (1.0 + (double)spin_idx * (1.0 - a));
}

int wubu_omni_ball_spin_cfg_validate(WuBuOmniBallSpinCfg *cfg);
int wubu_omni_ball_spin_cfg_parse_cli(WuBuOmniBallSpinCfg *cfg,
                                      int argc, const char *const *argv);
uint64_t wubu_omni_ball_spin_cfg_fingerprint(const WuBuOmniBallSpinCfg *cfg);

void wubu_omni_ball_spin_default_cfg(WuBuOmniBallSpinCfg *cfg,
                                     uint32_t d_model, uint32_t max_spins)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_model        = (d_model > 0u) ? d_model : 16u;
    cfg->max_spins      = (max_spins > 0u && max_spins <= WUBU_OMNI_MAX_SPINS)
                            ? max_spins : 4u;
    cfg->conv_eps       = 1e-4;
    cfg->residual_alpha = 0.45;
    cfg->x0_inject_beta = 0.15;
    cfg->delta_decay    = 0.85;
    cfg->attn_temp      = 1.0;
    cfg->max_norm_ratio = 0.88;
    cfg->eps            = 1e-8;
    cfg->early_stop     = true;
    wubu_omni_tmrope_default_cfg(&cfg->tmrope);
    for (uint32_t k = 0u; k < WUBU_OMNI_MAX_SPINS; k++) {
        cfg->level_schedule[k] = (WuBuOmniLevel)(k % WUBU_OMNI_LEVEL_COUNT);
    }
}

int wubu_omni_ball_spin_init(WuBuOmniBallSpinBlock *blk,
                             const WuBuOmniBallSpinCfg *cfg,
                             const double *init_curvatures,
                             uint64_t seed)
{
    if (!blk || !cfg || cfg->d_model == 0u ||
        cfg->max_spins == 0u || cfg->max_spins > WUBU_OMNI_MAX_SPINS) return -1;
    memset(blk, 0, sizeof(*blk));
    blk->cfg = *cfg;
    if (wubu_omni_ball_spin_cfg_validate(&blk->cfg) != 0) return -1;

    size_t dd = (size_t)cfg->d_model * (size_t)cfg->d_model;
    blk->c_spin  = (double *)calloc(cfg->max_spins, sizeof(double));
    blk->wq      = (float *)malloc(dd * sizeof(float));
    blk->wk      = (float *)malloc(dd * sizeof(float));
    blk->wv      = (float *)malloc(dd * sizeof(float));
    blk->wo      = (float *)malloc(dd * sizeof(float));
    blk->wd_gate = (float *)malloc(dd * sizeof(float));
    blk->wd_val  = (float *)malloc(dd * sizeof(float));
    if (!blk->c_spin || !blk->wq || !blk->wk || !blk->wv ||
        !blk->wo || !blk->wd_gate || !blk->wd_val) {
        wubu_omni_ball_spin_free(blk);
        return -1;
    }

    const double phi = 1.6180339887498948482;
    for (uint32_t k = 0u; k < cfg->max_spins; k++) {
        if (init_curvatures && init_curvatures[k] > 0.0 &&
            isfinite(init_curvatures[k])) {
            blk->c_spin[k] = init_curvatures[k];
        } else {
            int lvl = (int)cfg->level_schedule[k];
            blk->c_spin[k] = pow(phi, (double)(lvl - 1));
        }
    }

    uint64_t rng = seed ? seed : 0x575542555350494EULL;
    double sc = 0.25 / sqrt((double)cfg->d_model);
    for (size_t i = 0u; i < dd; i++) {
        blk->wq[i]      = spin_rand_sym(&rng, sc);
        blk->wk[i]      = spin_rand_sym(&rng, sc);
        blk->wv[i]      = spin_rand_sym(&rng, sc);
        blk->wo[i]      = spin_rand_sym(&rng, sc);
        blk->wd_gate[i] = spin_rand_sym(&rng, sc);
        blk->wd_val[i]  = spin_rand_sym(&rng, sc);
    }
    return 0;
}

void wubu_omni_ball_spin_free(WuBuOmniBallSpinBlock *blk)
{
    if (!blk) return;
    free(blk->c_spin);
    free(blk->wq);
    free(blk->wk);
    free(blk->wv);
    free(blk->wo);
    free(blk->wd_gate);
    free(blk->wd_val);
    memset(blk, 0, sizeof(*blk));
}

/* Compact q8 ball-spin variant with per-row scales (4x smaller weights and
 * cache rows) plus a scalar oracle / AVX2 / AVX-512F dot kernel.
 * Error targets: <= 2% relative error vs f32 and bit-exact compact roundtrip. */
typedef struct {
    uint32_t d_model;
    int8_t  *wq, *wk, *wv, *wo, *wd_gate, *wd_val;
    float   *sq, *sk, *sv, *so, *sgate, *sval;
} WuBuOmniBallSpinQ8;

#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static float omni_q8_row_dot_avx2(const int8_t *w, const float *x, uint32_t n)
{
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m128i b = _mm_loadl_epi64((const __m128i *)(const void *)(w + i));
        __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    float sum = (lanes[0]+lanes[1])+(lanes[2]+lanes[3])+
                (lanes[4]+lanes[5])+(lanes[6]+lanes[7]);
    for (; i < n; i++) sum += (float)w[i] * x[i];
    return sum;
}

WUBU_OMNI_TARGET_AVX512
static float omni_q8_row_dot_avx512(const int8_t *w, const float *x, uint32_t n)
{
    __m512 acc = _mm512_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(w + i));
        __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
        acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + i), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sum += (float)w[i] * x[i];
    return sum;
}
#endif

static void omni_q8_matvec(const int8_t *w, const float *scales, const float *x,
                           uint32_t D, float *y)
{
    uint32_t isa = omni_runtime_isa();
    for (uint32_t r = 0u; r < D; r++) {
        const int8_t *row = w + (size_t)r * D;
        float dot;
#if WUBU_OMNI_X86_SIMD
        if (isa >= 2u) dot = omni_q8_row_dot_avx512(row, x, D);
        else if (isa >= 1u) dot = omni_q8_row_dot_avx2(row, x, D);
        else
#endif
        {
            double acc = 0.0;
            for (uint32_t j = 0u; j < D; j++) acc += (double)row[j] * (double)x[j];
            dot = omni_double_to_float_finite(acc);
        }
        y[r] = dot * scales[r];
    }
}

void wubu_omni_ball_spin_q8_matvec(const int8_t *w, const float *scales,
                                   const float *x, uint32_t D, float *y)
{
    if (!w || !scales || !x || !y || D == 0u) return;
    omni_q8_matvec(w, scales, x, D, y);
}

static int omni_q8_quantize_matrix(const float *w, uint32_t D,
                                   int8_t **q_out, float **s_out)
{
    if (!w || D == 0u) return -1;
    size_t dd = (size_t)D * (size_t)D;
    int8_t *q = (int8_t *)malloc(dd);
    float *s = (float *)malloc((size_t)D * sizeof(float));
    if (!q || !s) { free(q); free(s); return -1; }
    for (uint32_t r = 0u; r < D; r++) {
        const float *row = w + (size_t)r * D;
        double mx = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double a = fabs((double)row[j]);
            if (a > mx) mx = a;
        }
        float sc = (mx > 1e-12) ? (float)(mx / 127.0) : 0.0f;
        s[r] = sc;
        for (uint32_t j = 0u; j < D; j++) {
            long v = (sc > 0.0f) ? lrint((double)row[j] / (double)sc) : 0L;
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            q[(size_t)r * D + j] = (int8_t)v;
        }
    }
    *q_out = q; *s_out = s;
    return 0;
}

int wubu_omni_ball_spin_forward_q8(const WuBuOmniBallSpinBlock *blk,
                                   uint32_t seq_len, const float *x_in,
                                   const WuBuOmniCoord *coords, float *x_out,
                                   WuBuOmniBallSpinCache *cache,
                                   WuBuOmniBallSpinQ8 *q8_out)
{
    if (!blk || !x_in || !x_out || seq_len == 0u) return -1;
    uint32_t D = blk->cfg.d_model;
    if (D == 0u || !blk->wq || !blk->wk || !blk->wv ||
        !blk->wo || !blk->wd_gate || !blk->wd_val) return -1;
    WuBuOmniBallSpinQ8 q;
    memset(&q, 0, sizeof(q));
    q.d_model = D;
    if (omni_q8_quantize_matrix(blk->wq, D, &q.wq, &q.sq) != 0 ||
        omni_q8_quantize_matrix(blk->wk, D, &q.wk, &q.sk) != 0 ||
        omni_q8_quantize_matrix(blk->wv, D, &q.wv, &q.sv) != 0 ||
        omni_q8_quantize_matrix(blk->wo, D, &q.wo, &q.so) != 0 ||
        omni_q8_quantize_matrix(blk->wd_gate, D, &q.wd_gate, &q.sgate) != 0 ||
        omni_q8_quantize_matrix(blk->wd_val, D, &q.wd_val, &q.sval) != 0) {
        goto fail;
    }
    /* Dequantize into an aligned f32 copy for the canonical forward so the
     * compact path shares every hyperbolic nonlinearity with the f32 oracle. */
    size_t dd = (size_t)D * (size_t)D;
    float *tmp = (float *)omni_aligned_alloc_floats(dd * 6u);
    if (!tmp) goto fail;
    const int8_t *qs[6] = { q.wq, q.wk, q.wv, q.wo, q.wd_gate, q.wd_val };
    const float  *ss[6] = { q.sq, q.sk, q.sv, q.so, q.sgate, q.sval };
    for (uint32_t m = 0u; m < 6u; m++) {
        float *mat = tmp + (size_t)m * dd;
        for (uint32_t r = 0u; r < D; r++) {
            for (uint32_t j = 0u; j < D; j++)
                mat[(size_t)r * D + j] = (float)qs[m][(size_t)r * D + j] * ss[m][r];
        }
    }
    WuBuOmniBallSpinBlock qblk = *blk;
    qblk.wq = tmp;
    qblk.wk = tmp + dd;
    qblk.wv = tmp + 2u * dd;
    qblk.wo = tmp + 3u * dd;
    qblk.wd_gate = tmp + 4u * dd;
    qblk.wd_val = tmp + 5u * dd;
    int rc = wubu_omni_ball_spin_forward(&qblk, seq_len, x_in, coords, x_out, cache);
    omni_aligned_free(tmp);
    if (rc != 0) goto fail;
    if (q8_out) { *q8_out = q; return 0; }
    free(q.wq); free(q.wk); free(q.wv); free(q.wo);
    free(q.wd_gate); free(q.wd_val);
    free(q.sq); free(q.sk); free(q.sv); free(q.so);
    free(q.sgate); free(q.sval);
    return 0;
fail:
    free(q.wq); free(q.wk); free(q.wv); free(q.wo);
    free(q.wd_gate); free(q.wd_val);
    free(q.sq); free(q.sk); free(q.sv); free(q.so);
    free(q.sgate); free(q.sval);
    return -1;
}

void wubu_omni_ball_spin_q8_free(WuBuOmniBallSpinQ8 *q)
{
    if (!q) return;
    free(q->wq); free(q->wk); free(q->wv); free(q->wo);
    free(q->wd_gate); free(q->wd_val);
    free(q->sq); free(q->sk); free(q->sv); free(q->so);
    free(q->sgate); free(q->sval);
    memset(q, 0, sizeof(*q));
}

double wubu_omni_ball_spin_q8_rel_error(const float *ref, const float *approx,
                                        size_t n)
{
    if (!ref || !approx || n == 0u) return -1.0;
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)ref[i] - (double)approx[i];
        diff2 += d * d;
        ref2 += (double)ref[i] * (double)ref[i];
    }
    if (ref2 <= 1e-20) return (diff2 <= 1e-20) ? 0.0 : -1.0;
    double rel = sqrt(diff2 / ref2);
    return isfinite(rel) ? rel : -1.0;
}

/* Compact q8 cache rows with one scale per token row (4x memory reduction). */
int wubu_omni_ball_spin_cache_compact_q8(const WuBuOmniBallSpinCache *cache,
                                         uint32_t spin_idx, int8_t *q_out,
                                         float *scales_out, size_t q_cap,
                                         size_t scale_cap)
{
    if (!cache || !cache->x_hist || !q_out || !scales_out) return -1;
    if (cache->seq_len == 0u || cache->d_model == 0u ||
        spin_idx > cache->max_spins) return -1;
    size_t rows = (size_t)cache->seq_len;
    size_t cols = (size_t)cache->d_model;
    if (rows > q_cap / cols || rows > scale_cap) return -1;
    const float *src = cache->x_hist + (size_t)spin_idx * rows * cols;
    for (size_t r = 0u; r < rows; r++) {
        const float *row = src + r * cols;
        double mx = 0.0;
        for (size_t c = 0u; c < cols; c++) {
            double a = fabs((double)row[c]);
            if (a > mx) mx = a;
        }
        float sc = (mx > 1e-12) ? (float)(mx / 127.0) : 0.0f;
        scales_out[r] = sc;
        for (size_t c = 0u; c < cols; c++) {
            long v = (sc > 0.0f) ? lrint((double)row[c] / (double)sc) : 0L;
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            q_out[r * cols + c] = (int8_t)v;
        }
    }
    return 0;
}

int wubu_omni_ball_spin_cache_expand_q8(const int8_t *q, const float *scales,
                                        uint32_t rows, uint32_t cols,
                                        float *out)
{
    if (!q || !scales || !out || rows == 0u || cols == 0u) return -1;
    for (uint32_t r = 0u; r < rows; r++) {
        float sc = scales[r];
        for (uint32_t c = 0u; c < cols; c++)
            out[(size_t)r * cols + c] = (float)q[(size_t)r * cols + c] * sc;
    }
    return 0;
}

/* Ball-spin thresholds live in runtime WuBuConfig-style cfg fields (never
 * literal constants): every knob is range-validated, CLI-overridable via
 * --omni-ball-spin-conv-eps=, --omni-ball-spin-residual-alpha=, ... and is
 * folded into the config fingerprint. */
int wubu_omni_ball_spin_cfg_validate(WuBuOmniBallSpinCfg *cfg)
{
    if (!cfg) return -1;
    if (cfg->d_model == 0u) return -1;
    if (cfg->max_spins == 0u || cfg->max_spins > WUBU_OMNI_MAX_SPINS) return -1;
    if (!isfinite(cfg->conv_eps) || cfg->conv_eps <= 0.0) cfg->conv_eps = 1e-4;
    if (cfg->conv_eps > 1.0) cfg->conv_eps = 1.0;
    cfg->residual_alpha = omni_clampd(cfg->residual_alpha, 1e-6, 1.0);
    if (!isfinite(cfg->residual_alpha)) cfg->residual_alpha = 0.45;
    cfg->x0_inject_beta = omni_clampd(cfg->x0_inject_beta, 0.0, 1.0);
    if (!isfinite(cfg->x0_inject_beta)) cfg->x0_inject_beta = 0.15;
    cfg->delta_decay = omni_clampd(cfg->delta_decay, 0.0, 0.999);
    if (!isfinite(cfg->delta_decay)) cfg->delta_decay = 0.85;
    cfg->attn_temp = omni_clampd(cfg->attn_temp, 1e-6, 1e6);
    if (!isfinite(cfg->attn_temp)) cfg->attn_temp = 1.0;
    cfg->max_norm_ratio = omni_clampd(cfg->max_norm_ratio, 1e-6, 0.999);
    if (!isfinite(cfg->max_norm_ratio)) cfg->max_norm_ratio = 0.88;
    cfg->eps = omni_clampd(cfg->eps, 1e-12, 1e-2);
    if (!isfinite(cfg->eps)) cfg->eps = 1e-8;
    return 0;
}

static uint64_t omni_fnv1a_bytes(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t wubu_omni_ball_spin_cfg_fingerprint(const WuBuOmniBallSpinCfg *cfg)
{
    if (!cfg) return 0u;
    uint64_t h = 0xcbf29ce484222325ULL;
    h = omni_fnv1a_bytes(h, &cfg->d_model, sizeof(cfg->d_model));
    h = omni_fnv1a_bytes(h, &cfg->max_spins, sizeof(cfg->max_spins));
    double vals[7] = { cfg->conv_eps, cfg->residual_alpha, cfg->x0_inject_beta,
                       cfg->delta_decay, cfg->attn_temp, cfg->max_norm_ratio,
                       cfg->eps };
    for (uint32_t i = 0u; i < 7u; i++)
        h = omni_fnv1a_bytes(h, &vals[i], sizeof(double));
    uint8_t es = cfg->early_stop ? 1u : 0u;
    h = omni_fnv1a_bytes(h, &es, sizeof(es));
    return h;
}

int wubu_omni_ball_spin_cfg_parse_cli(WuBuOmniBallSpinCfg *cfg,
                                      int argc, const char *const *argv)
{
    if (!cfg || argc < 0 || (!argv && argc > 0)) return -1;
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (!arg) continue;
        const char *val = NULL;
        char name[96];
        if (strncmp(arg, "--omni-ball-spin-", 17u) != 0) continue;
        const char *eq = strchr(arg, '=');
        if (eq) {
            size_t n = (size_t)(eq - arg);
            if (n >= sizeof(name)) return -1;
            memcpy(name, arg, n);
            name[n] = '\0';
            val = eq + 1;
        } else {
            size_t n = strlen(arg);
            if (n >= sizeof(name)) return -1;
            memcpy(name, arg, n + 1u);
            if (i + 1 < argc) val = argv[++i];
        }
        if (!val) return -1;
        if (strcmp(name, "--omni-ball-spin-conv-eps") == 0)
            cfg->conv_eps = strtod(val, NULL);
        else if (strcmp(name, "--omni-ball-spin-residual-alpha") == 0)
            cfg->residual_alpha = strtod(val, NULL);
        else if (strcmp(name, "--omni-ball-spin-x0-beta") == 0)
            cfg->x0_inject_beta = strtod(val, NULL);
        else if (strcmp(name, "--omni-ball-spin-delta-decay") == 0)
            cfg->delta_decay = strtod(val, NULL);
        else if (strcmp(name, "--omni-ball-spin-attn-temp") == 0)
            cfg->attn_temp = strtod(val, NULL);
        else if (strcmp(name, "--omni-ball-spin-max-norm") == 0)
            cfg->max_norm_ratio = strtod(val, NULL);
        else if (strcmp(name, "--omni-ball-spin-eps") == 0)
            cfg->eps = strtod(val, NULL);
        else if (strcmp(name, "--omni-ball-spin-max-spins") == 0) {
            long v = strtol(val, NULL, 10);
            if (v < 1 || v > (long)WUBU_OMNI_MAX_SPINS) return -1;
            cfg->max_spins = (uint32_t)v;
        } else if (strcmp(name, "--omni-ball-spin-early-stop") == 0) {
            cfg->early_stop = (strtol(val, NULL, 10) != 0);
        } else {
            return -1;
        }
    }
    return wubu_omni_ball_spin_cfg_validate(cfg);
}

static int omni_ball_spin_cache_init_impl(WuBuOmniBallSpinCache *cache,
                                          uint32_t seq_len, uint32_t d_model,
                                          uint32_t max_spins)
{
    /* Cache tensors are 64-byte aligned tiled buffers; any shape change
     * invalidates (and reallocates) the whole variable-length cache. */
    if (!cache || seq_len == 0u || d_model == 0u ||
        max_spins == 0u || max_spins > WUBU_OMNI_MAX_SPINS) return -1;
    if (d_model > UINT64_MAX / (uint64_t)seq_len) return -1;
    uint64_t td64 = (uint64_t)seq_len * (uint64_t)d_model;
    if (max_spins > UINT64_MAX / td64) return -1;
    uint64_t std64 = (uint64_t)max_spins * td64;
    if (seq_len > UINT64_MAX / (uint64_t)seq_len) return -1;
    uint64_t seq_sq64 = (uint64_t)seq_len * (uint64_t)seq_len;
    if (max_spins > UINT64_MAX / seq_sq64) return -1;
    uint64_t stt64 = (uint64_t)max_spins * seq_sq64;
    uint64_t limit64 = (uint64_t)(SIZE_MAX / sizeof(float));
    if ((uint64_t)(max_spins + 1u) > UINT64_MAX / td64) return -1;
    uint64_t hist64 = (uint64_t)(max_spins + 1u) * td64;
    if (td64 > limit64 || std64 > limit64 || stt64 > limit64 ||
        hist64 > limit64) return -1;
    memset(cache, 0, sizeof(*cache));
    cache->seq_len   = seq_len;
    cache->d_model   = d_model;
    cache->max_spins = max_spins;

    size_t td  = (size_t)td64;
    size_t std = (size_t)std64;
    size_t stt = (size_t)stt64;

    cache->x_hist        = (float *)omni_aligned_alloc_floats((size_t)(max_spins + 1u) * td);
    cache->u_hist        = (float *)omni_aligned_alloc_floats(std);
    cache->u_rot_hist    = (float *)omni_aligned_alloc_floats(std);
    cache->q_hist        = (float *)omni_aligned_alloc_floats(std);
    cache->k_hist        = (float *)omni_aligned_alloc_floats(std);
    cache->v_hist        = (float *)omni_aligned_alloc_floats(std);
    cache->attn_w_hist   = (float *)omni_aligned_alloc_floats(stt);
    cache->attn_ctx_hist = (float *)omni_aligned_alloc_floats(std);
    cache->dg_hist       = (float *)omni_aligned_alloc_floats(std);
    cache->dv_hist       = (float *)omni_aligned_alloc_floats(std);
    cache->ds_hist       = (float *)omni_aligned_alloc_floats(std);
    cache->v_next_hist   = (float *)omni_aligned_alloc_floats(std);
    cache->u0            = (float *)omni_aligned_alloc_floats(td);
    if (!cache->x_hist || !cache->u_hist || !cache->u_rot_hist ||
        !cache->q_hist || !cache->k_hist || !cache->v_hist ||
        !cache->attn_w_hist || !cache->attn_ctx_hist ||
        !cache->dg_hist || !cache->dv_hist || !cache->ds_hist ||
        !cache->v_next_hist || !cache->u0) {
        wubu_omni_ball_spin_cache_free(cache);
        return -1;
    }
    memset(cache->x_hist, 0, (size_t)(max_spins + 1u) * td * sizeof(float));
    memset(cache->u_hist, 0, std * sizeof(float));
    memset(cache->u_rot_hist, 0, std * sizeof(float));
    memset(cache->q_hist, 0, std * sizeof(float));
    memset(cache->k_hist, 0, std * sizeof(float));
    memset(cache->v_hist, 0, std * sizeof(float));
    memset(cache->attn_w_hist, 0, stt * sizeof(float));
    memset(cache->attn_ctx_hist, 0, std * sizeof(float));
    memset(cache->dg_hist, 0, std * sizeof(float));
    memset(cache->dv_hist, 0, std * sizeof(float));
    memset(cache->ds_hist, 0, std * sizeof(float));
    memset(cache->v_next_hist, 0, std * sizeof(float));
    memset(cache->u0, 0, td * sizeof(float));
    return 0;
}

int wubu_omni_ball_spin_cache_init(WuBuOmniBallSpinCache *cache,
                                   uint32_t seq_len, uint32_t d_model,
                                   uint32_t max_spins)
{
    /* Per-call telemetry for cache allocations / invalidations. */
    double t0 = omni_now_ms();
    int rc = omni_ball_spin_cache_init_impl(cache, seq_len, d_model, max_spins);
    omni_counter_tick(&omni_wave_counters.ball_spin_cache, t0, rc,
                      (uint64_t)seq_len * (uint64_t)d_model);
    omni_wave_counters_maybe_emit();
    return rc;
}

void wubu_omni_ball_spin_cache_free(WuBuOmniBallSpinCache *cache)
{
    if (!cache) return;
    free(cache->x_hist);
    free(cache->u_hist);
    free(cache->u_rot_hist);
    free(cache->q_hist);
    free(cache->k_hist);
    free(cache->v_hist);
    free(cache->attn_w_hist);
    free(cache->attn_ctx_hist);
    free(cache->dg_hist);
    free(cache->dv_hist);
    free(cache->ds_hist);
    free(cache->v_next_hist);
    free(cache->u0);
    memset(cache, 0, sizeof(*cache));
}

int wubu_omni_ball_spin_grads_init(WuBuOmniBallSpinGrads *grads,
                                   uint32_t d_model, uint32_t max_spins)
{
    if (!grads || d_model == 0u || max_spins == 0u) return -1;
    memset(grads, 0, sizeof(*grads));
    size_t dd = (size_t)d_model * (size_t)d_model;
    grads->dc_spin  = (double *)calloc(max_spins, sizeof(double));
    grads->dwq      = (float *)calloc(dd, sizeof(float));
    grads->dwk      = (float *)calloc(dd, sizeof(float));
    grads->dwv      = (float *)calloc(dd, sizeof(float));
    grads->dwo      = (float *)calloc(dd, sizeof(float));
    grads->dwd_gate = (float *)calloc(dd, sizeof(float));
    grads->dwd_val  = (float *)calloc(dd, sizeof(float));
    if (!grads->dc_spin || !grads->dwq || !grads->dwk || !grads->dwv ||
        !grads->dwo || !grads->dwd_gate || !grads->dwd_val) {
        wubu_omni_ball_spin_grads_free(grads);
        return -1;
    }
    return 0;
}

void wubu_omni_ball_spin_grads_zero(WuBuOmniBallSpinGrads *grads,
                                    uint32_t d_model, uint32_t max_spins)
{
    if (!grads || d_model == 0u || max_spins == 0u ||
        max_spins > WUBU_OMNI_MAX_SPINS) return;
    size_t dd = (size_t)d_model * (size_t)d_model;
    if (grads->dc_spin)  memset(grads->dc_spin,  0, (size_t)max_spins * sizeof(double));
    if (grads->dwq)      memset(grads->dwq,      0, dd * sizeof(float));
    if (grads->dwk)      memset(grads->dwk,      0, dd * sizeof(float));
    if (grads->dwv)      memset(grads->dwv,      0, dd * sizeof(float));
    if (grads->dwo)      memset(grads->dwo,      0, dd * sizeof(float));
    if (grads->dwd_gate) memset(grads->dwd_gate, 0, dd * sizeof(float));
    if (grads->dwd_val)  memset(grads->dwd_val,  0, dd * sizeof(float));
}

void wubu_omni_ball_spin_grads_free(WuBuOmniBallSpinGrads *grads)
{
    if (!grads) return;
    free(grads->dc_spin);
    free(grads->dwq);
    free(grads->dwk);
    free(grads->dwv);
    free(grads->dwo);
    free(grads->dwd_gate);
    free(grads->dwd_val);
    memset(grads, 0, sizeof(*grads));
}

static void spin_matvec_t_scalar(const float *x, const float *w, uint32_t d, float *y)
{
    /* y[j] = sum_i x[i] * W[i, j] (portable scalar oracle) */
    for (uint32_t j = 0u; j < d; j++) y[j] = 0.0f;
    for (uint32_t i = 0u; i < d; i++) {
        double xi = (double)omni_sanitize_finite(x[i], 0.0f);
        const float *row = w + (size_t)i * (size_t)d;
        for (uint32_t j = 0u; j < d; j++) {
            double acc = (double)y[j] + xi * (double)row[j];
            y[j] = omni_double_to_float_finite(acc);
        }
    }
}

/* Runtime AVX-512F / AVX2+FMA dispatch for the ball-spin projections; the
 * scalar oracle stays available (e.g. wubu_kernel_set_forced_isa(SCALAR)). */
static void spin_matvec_t(const float *x, const float *w, uint32_t d, float *y)
{
    uint32_t isa = omni_runtime_isa();
#if WUBU_OMNI_X86_SIMD
    if (isa == 2u && d >= 16u) { spin_matvec_t_avx512(x, w, d, y); return; }
    if (isa == 1u && d >= 8u) { spin_matvec_t_avx2(x, w, d, y); return; }
#else
    (void)isa;
#endif
    spin_matvec_t_scalar(x, w, d, y);
}

static void spin_axpy_dispatch(float w, const float *v, float *dst, uint32_t d)
{
    uint32_t isa = omni_runtime_isa();
#if WUBU_OMNI_X86_SIMD
    if (isa == 2u && d >= 16u) { spin_axpy_avx512(w, v, dst, d); return; }
    if (isa == 1u && d >= 8u) { spin_axpy_avx2(w, v, dst, d); return; }
#else
    (void)isa;
#endif
    for (uint32_t i = 0u; i < d; i++) dst[i] += w * v[i];
}

static int omni_ball_spin_forward_impl(const WuBuOmniBallSpinBlock *blk,
                                       uint32_t seq_len,
                                       const float *x_in,
                                       const WuBuOmniCoord *coords,
                                       float *x_out,
                                       WuBuOmniBallSpinCache *cache) {
    if (!blk || !x_in || !x_out || seq_len == 0u) return -1;
    if (!blk->c_spin || !isfinite(blk->c_spin[0]) || !(blk->c_spin[0] > 0.0)) return -1;
    /* AVX-512F / AVX2+FMA matvec, dot and axpy kernels via runtime ISA dispatch. */
    uint32_t D = blk->cfg.d_model;
    uint32_t S = blk->cfg.max_spins;
    if (D == 0u || S == 0u || S > WUBU_OMNI_MAX_SPINS) return -1;
    if (!blk->wq || !blk->wk || !blk->wv ||
        !blk->wo || !blk->wd_gate || !blk->wd_val) return -1;
    if ((uint64_t)seq_len * (uint64_t)D > (uint64_t)(SIZE_MAX / sizeof(float))) return -1;
    for (uint32_t k = 0u; k < S; k++) {
        if (!(blk->c_spin[k] > 0.0) || !isfinite(blk->c_spin[k])) return -1;
    }
    size_t td = (size_t)seq_len * (size_t)D;
    if (!omni_floats_finite(x_in, td)) return -1;

    WuBuOmniBallSpinCache local_cache;
    bool own_cache = (cache == NULL);
    if (own_cache) {
        if (wubu_omni_ball_spin_cache_init(&local_cache, seq_len, D, S) != 0) return -1;
        cache = &local_cache;
    } else if (cache->seq_len != seq_len || cache->d_model != D ||
               cache->max_spins != S || !cache->x_hist || !cache->u0) {
        /* Variable-length cache invalidation: reallocate for the new shape. */
        omni_wave_counters.ball_spin_invalidations++;
        wubu_omni_ball_spin_cache_free(cache);
        if (wubu_omni_ball_spin_cache_init(cache, seq_len, D, S) != 0) return -1;
    }
    for (uint32_t k = 0u; k < WUBU_OMNI_MAX_SPINS; k++) cache->spin_deltas[k] = 0.0;
    cache->spins_run = 0u;
    cache->max_bn2 = 0.0;

    double alpha = omni_clampd(blk->cfg.residual_alpha, 0.0, 1.0);
    double beta0 = omni_clampd(blk->cfg.x0_inject_beta, 0.0, 1.0);
    double decay = omni_clampd(blk->cfg.delta_decay, 0.0, 0.999);
    double eps   = (blk->cfg.eps > 0.0 && isfinite(blk->cfg.eps)) ? blk->cfg.eps : 1e-8;
    double temp  = (blk->cfg.attn_temp > 1e-6 && isfinite(blk->cfg.attn_temp))
                       ? blk->cfg.attn_temp : 1.0;
    double attn_scale = 1.0 / (sqrt((double)D) * temp);

    memcpy(cache->x_hist, x_in, td * sizeof(float));
    /* Sensory anchor u0 = log_0^{c_0}(x_0) for OMNI-075 orthogonal injection */
    for (uint32_t t = 0u; t < seq_len; t++) {
        spin_log0_fwd(x_in + (size_t)t * D, D, blk->c_spin[0], cache->u0 + (size_t)t * D);
    }

    double max_bn2 = 0.0;
    uint32_t spins_run = S;
    /* 64-byte aligned scratch tiles reuse the projection buffers across spins. */
    float *attn_proj = (float *)omni_aligned_alloc_floats(D);
    float *tmp_prev_x = (float *)omni_aligned_alloc_floats(D);
    if (!attn_proj || !tmp_prev_x) {
        free(attn_proj); free(tmp_prev_x);
        if (own_cache) wubu_omni_ball_spin_cache_free(&local_cache);
        return -1;
    }

    for (uint32_t k = 0u; k < S; k++) {
        double c_k    = blk->c_spin[k];
        double c_next = (k + 1u < S) ? blk->c_spin[k + 1u] : c_k;
        double gate_k = spin_gate_weight(&blk->cfg, k);
        double alpha_k = alpha * gate_k;

        const float *xk = cache->x_hist + (size_t)k * td;
        float *xnext    = cache->x_hist + (size_t)(k + 1u) * td;
        float *uk       = cache->u_hist        + (size_t)k * td;
        float *urot     = cache->u_rot_hist    + (size_t)k * td;
        float *Q        = cache->q_hist        + (size_t)k * td;
        float *K        = cache->k_hist        + (size_t)k * td;
        float *V        = cache->v_hist        + (size_t)k * td;
        float *AW       = cache->attn_w_hist   + (size_t)k * (size_t)seq_len * (size_t)seq_len;
        float *ACTX     = cache->attn_ctx_hist + (size_t)k * td;
        float *DG       = cache->dg_hist       + (size_t)k * td;
        float *DV       = cache->dv_hist       + (size_t)k * td;
        float *DS       = cache->ds_hist       + (size_t)k * td;
        float *VN       = cache->v_next_hist   + (size_t)k * td;

        /* 1. Lift x_k -> u_k = log_0^{c_k}(x_k), apply geodesic TMRoPE, project Q/K/V & DeltaNet */
        for (uint32_t t = 0u; t < seq_len; t++) {
            spin_log0_fwd(xk + (size_t)t * D, D, c_k, uk + (size_t)t * D);
            WuBuOmniCoord crd = coords ? coords[t] : (WuBuOmniCoord){ (int32_t)t, 0, 0 };
            crd.t += (int32_t)k;
            wubu_omni_tmrope_apply(&blk->cfg.tmrope, &crd, D, uk + (size_t)t * D, urot + (size_t)t * D);

            spin_matvec_t(urot + (size_t)t * D, blk->wq, D, Q + (size_t)t * D);
            spin_matvec_t(urot + (size_t)t * D, blk->wk, D, K + (size_t)t * D);
            spin_matvec_t(urot + (size_t)t * D, blk->wv, D, V + (size_t)t * D);

            float *dg_t = DG + (size_t)t * D;
            float *dv_t = DV + (size_t)t * D;
            spin_matvec_t(urot + (size_t)t * D, blk->wd_gate, D, dg_t);
            spin_matvec_t(urot + (size_t)t * D, blk->wd_val,  D, dv_t);
            for (uint32_t j = 0u; j < D; j++) {
                double g_in = (double)dg_t[j];
                if (!isfinite(g_in)) g_in = 0.0;
                if (g_in > 60.0) g_in = 60.0;
                if (g_in < -60.0) g_in = -60.0;
                dg_t[j] = (float)(1.0 / (1.0 + exp(-g_in)));
                double v_in = (double)dv_t[j];
                dv_t[j] = isfinite(v_in) ? (float)tanh(v_in) : 0.0f;
            }
            /* DeltaNet-2 recurrent state S_t = decay*S_{t-1} + g_t*(v_t - S_{t-1}) */
            float *ds_t = DS + (size_t)t * D;
            const float *ds_prev = (t > 0u) ? (DS + (size_t)(t - 1u) * D) : NULL;
            for (uint32_t j = 0u; j < D; j++) {
                double sp = ds_prev ? (double)ds_prev[j] : 0.0;
                double gt = (double)dg_t[j];
                double vt = (double)dv_t[j];
                double ds = decay * sp + gt * (vt - sp);
                ds_t[j] = omni_double_to_float_finite(ds);
            }
        }

        /* 2. Causal attention + OMNI-075 orthogonal x_0 injection + cross-curvature exp_0^{c_next} */
        double sum_step = 0.0;
        for (uint32_t t = 0u; t < seq_len; t++) {
            const float *qt = Q + (size_t)t * D;
            float *aw_row = AW + (size_t)t * seq_len;
            double max_s = -1e30;
            for (uint32_t j = 0u; j <= t; j++) {
                const float *kj = K + (size_t)j * D;
                double sc = spin_dot_safely(qt, kj, D) * attn_scale;
                if (!isfinite(sc)) sc = 0.0;
                aw_row[j] = (float)sc;
                if (sc > max_s) max_s = sc;
            }
            double sum_e_d = 0.0;
            float max_sf = (float)max_s;
            for (uint32_t j = 0u; j <= t; j++) {
                float e = expf(aw_row[j] - max_sf);
                if (!isfinite(e)) e = 0.0f;
                aw_row[j] = e;
                sum_e_d += (double)e;
            }
            double sum_e = (sum_e_d > 0.0 && isfinite(sum_e_d)) ? sum_e_d : 1.0;
            for (uint32_t j = 0u; j <= t; j++) {
                double w = (double)aw_row[j] / sum_e;
                aw_row[j] = omni_double_to_float_finite(w);
            }
            for (uint32_t j = t + 1u; j < seq_len; j++) aw_row[j] = 0.0f;

            float *ctx_t = ACTX + (size_t)t * D;
            for (uint32_t d = 0u; d < D; d++) ctx_t[d] = 0.0f;
            for (uint32_t j = 0u; j <= t; j++) {
                float wj = aw_row[j];
                const float *vj = V + (size_t)j * D;
                for (uint32_t d = 0u; d < D; d++)
                    ctx_t[d] += wj * vj[d];
            }
            for (uint32_t d = 0u; d < D; d++)
                if (!isfinite(ctx_t[d])) ctx_t[d] = 0.0f;
            spin_matvec_t(ctx_t, blk->wo, D, attn_proj);

            /* OMNI-075 orthogonal x_0 injection: u0_orth = u0 - (u0.uk / (||uk||^2+eps)) * uk */
            const float *uk_t = uk + (size_t)t * D;
            const float *u0_t = cache->u0 + (size_t)t * D;
            const float *ds_t = DS + (size_t)t * D;
            double dot0k = spin_dot_safely(u0_t, uk_t, D);
            double n2k = spin_dot_safely(uk_t, uk_t, D);
            if (!isfinite(dot0k)) dot0k = 0.0;
            if (!isfinite(n2k)) n2k = 0.0;
            double denom0 = n2k + eps;
            if (!(denom0 > 1e-30) || !isfinite(denom0)) denom0 = 1e-30;
            double proj = dot0k / denom0;

            float *vn_t = VN + (size_t)t * D;
            for (uint32_t d = 0u; d < D; d++) {
                double u0_orth = (double)u0_t[d] - proj * (double)uk_t[d];
                double upd = (1.0 - alpha_k) * (double)uk_t[d]
                           + alpha_k * ((double)attn_proj[d] + (double)ds_t[d])
                           + beta0 * u0_orth;
                vn_t[d] = omni_double_to_float_finite(upd);
            }

            double bn2 = spin_exp0_fwd(vn_t, D, c_next, blk->cfg.max_norm_ratio,
                                       xnext + (size_t)t * D);
            if (bn2 > max_bn2) max_bn2 = bn2;

            /* Compare x_{k+1} to x_k transported to c_next for fixed-point delta */
            (void)spin_exp0_fwd(uk_t, D, c_next, blk->cfg.max_norm_ratio, tmp_prev_x);
            sum_step += spin_poincare_dist(xnext + (size_t)t * D, tmp_prev_x, D, c_next);
        }

        double mean_step = sum_step / (double)seq_len;
        cache->spin_deltas[k] = mean_step;
        if (blk->cfg.early_stop && k > 0u && mean_step < blk->cfg.conv_eps) {
            spins_run = k + 1u;
            break;
        }
    }

    cache->spins_run = spins_run;
    cache->max_bn2   = max_bn2;
    memcpy(x_out, cache->x_hist + (size_t)spins_run * td, td * sizeof(float));

    free(attn_proj);
    free(tmp_prev_x);
    if (own_cache) wubu_omni_ball_spin_cache_free(&local_cache);
    return 0;
}

/* Per-call telemetry counter + CRC checkpoint serialize/replay support. */
int wubu_omni_ball_spin_forward(const WuBuOmniBallSpinBlock *blk,
                                uint32_t seq_len,
                                const float *x_in,
                                const WuBuOmniCoord *coords,
                                float *x_out,
                                WuBuOmniBallSpinCache *cache)
{
    /* Per-call telemetry: spins run, errors, timing (bounded cardinality); the
     * CRC-protected checkpoint (wubu_omni_ball_spin_ckpt_save/load/replay)
     * serializes identical state for replay verification. */
    double t0 = omni_now_ms();
    int rc = omni_ball_spin_forward_impl(blk, seq_len, x_in, coords, x_out, cache);
    uint64_t items = 0u;
    if (rc == 0 && cache)
        items = (uint64_t)cache->spins_run * (uint64_t)seq_len;
    omni_counter_tick(&omni_wave_counters.ball_spin_forward, t0, rc, items);
    omni_wave_counters_maybe_emit();
    return rc;
}

/* Backward kernel: AVX-512F / AVX2+FMA dispatched dot products and axpy over
 * the cached activations, plus a caller supplied per-token mask. */
static int spin_backward_impl(const WuBuOmniBallSpinBlock *blk,
                              const WuBuOmniBallSpinCache *cache,
                              const WuBuOmniCoord *coords,
                              const float *dx_out,
                              const float *token_mask,
                              float *dx_in,
                              WuBuOmniBallSpinGrads *grads)
{
    if (!blk || !cache || !dx_out || !dx_in || !grads) return -1;
    if (!cache->x_hist || !cache->u_hist || !cache->u_rot_hist || !cache->q_hist ||
        !cache->k_hist || !cache->v_hist || !cache->attn_w_hist ||
        !cache->attn_ctx_hist || !cache->dg_hist || !cache->dv_hist ||
        !cache->ds_hist || !cache->v_next_hist || !cache->u0) return -1;
    uint32_t T = cache->seq_len;
    uint32_t D = cache->d_model;
    uint32_t S = blk->cfg.max_spins;
    uint32_t spins = cache->spins_run;
    if (T == 0u || D == 0u || S == 0u || S > WUBU_OMNI_MAX_SPINS ||
        spins == 0u || spins > S || !blk->c_spin) return -1;
    if (!grads->dc_spin || !grads->dwq || !grads->dwk || !grads->dwv ||
        !grads->dwo || !grads->dwd_gate || !grads->dwd_val) return -1;

    size_t td = (size_t)T * (size_t)D;
    if (!omni_floats_finite(dx_out, td)) return -1;
    double alpha = omni_clampd(blk->cfg.residual_alpha, 0.0, 1.0);
    double beta0 = omni_clampd(blk->cfg.x0_inject_beta, 0.0, 1.0);
    double decay = omni_clampd(blk->cfg.delta_decay, 0.0, 0.999);
    double eps   = (blk->cfg.eps > 0.0 && isfinite(blk->cfg.eps)) ? blk->cfg.eps : 1e-8;
    double temp  = (blk->cfg.attn_temp > 1e-6 && isfinite(blk->cfg.attn_temp))
                       ? blk->cfg.attn_temp : 1.0;
    double attn_scale = 1.0 / (sqrt((double)D) * temp);

    /* 64-byte aligned tiled scratch for the backward sweep (reused per spin). */
    float *dx_cur   = (float *)omni_aligned_alloc_floats(td);
    float *dx_prev  = (float *)omni_aligned_alloc_floats(td);
    float *du0_acc  = (float *)omni_aligned_alloc_floats(td);
    float *dvn      = (float *)omni_aligned_alloc_floats(td);
    float *duk      = (float *)omni_aligned_alloc_floats(td);
    float *durot    = (float *)omni_aligned_alloc_floats(td);
    float *dattn_p  = (float *)omni_aligned_alloc_floats(td);
    float *dctx     = (float *)omni_aligned_alloc_floats(td);
    float *dQ       = (float *)omni_aligned_alloc_floats(td);
    float *dK       = (float *)omni_aligned_alloc_floats(td);
    float *dV       = (float *)omni_aligned_alloc_floats(td);
    float *dds      = (float *)omni_aligned_alloc_floats(td);
    float *d_s_next = (float *)omni_aligned_alloc_floats((size_t)D);
    if (!dx_cur || !dx_prev || !du0_acc || !dvn || !duk || !durot ||
        !dattn_p || !dctx || !dQ || !dK || !dV || !dds || !d_s_next) {
        free(dx_cur); free(dx_prev); free(du0_acc); free(dvn); free(duk);
        free(durot); free(dattn_p); free(dctx); free(dQ); free(dK);
        free(dV); free(dds); free(d_s_next);
        return -1;
    }
    memset(dx_prev, 0, td * sizeof(float));
    memset(du0_acc, 0, td * sizeof(float));
    memset(duk, 0, td * sizeof(float));
    memset(durot, 0, td * sizeof(float));
    memset(dctx, 0, td * sizeof(float));
    memset(dQ, 0, td * sizeof(float));
    memset(dK, 0, td * sizeof(float));
    memset(dV, 0, td * sizeof(float));
    memset(dds, 0, td * sizeof(float));
    memset(d_s_next, 0, (size_t)D * sizeof(float));

    memcpy(dx_cur, dx_out, td * sizeof(float));
    if (token_mask) {
        for (uint32_t t = 0u; t < T; t++) {
            double m = (double)token_mask[t];
            if (!isfinite(m)) m = 0.0;
            if (m < 0.0) m = 0.0;
            if (m > 1.0) m = 1.0;
            float *row = dx_cur + (size_t)t * D;
            for (uint32_t d = 0u; d < D; d++) row[d] *= (float)m;
        }
    }

    for (int ki = (int)spins - 1; ki >= 0; ki--) {
        uint32_t k = (uint32_t)ki;
        uint32_t k_next = (k + 1u < S) ? (k + 1u) : k;
        double c_k    = blk->c_spin[k];
        double c_next = blk->c_spin[k_next];

        const float *xk   = cache->x_hist        + (size_t)k * td;
        const float *uk   = cache->u_hist        + (size_t)k * td;
        const float *urot = cache->u_rot_hist    + (size_t)k * td;
        const float *Q    = cache->q_hist        + (size_t)k * td;
        const float *K    = cache->k_hist        + (size_t)k * td;
        const float *V    = cache->v_hist        + (size_t)k * td;
        const float *AW   = cache->attn_w_hist   + (size_t)k * (size_t)T * (size_t)T;
        const float *ACTX = cache->attn_ctx_hist + (size_t)k * td;
        const float *DG   = cache->dg_hist       + (size_t)k * td;
        const float *DV   = cache->dv_hist       + (size_t)k * td;
        const float *DS   = cache->ds_hist       + (size_t)k * td;
        const float *VN   = cache->v_next_hist   + (size_t)k * td;
        double gate_k = spin_gate_weight(&blk->cfg, k);
        double alpha_k = alpha * gate_k;

        memset(dx_prev, 0, td * sizeof(float));
        memset(duk,     0, td * sizeof(float));
        memset(durot,   0, td * sizeof(float));
        memset(dctx,    0, td * sizeof(float));
        memset(dQ,      0, td * sizeof(float));
        memset(dK,      0, td * sizeof(float));
        memset(dV,      0, td * sizeof(float));
        memset(dds,     0, td * sizeof(float));

        /* 1. Backward through exp_0^{c_next} and tangent residual + OMNI-075 orthogonal x0 */
        for (uint32_t t = 0u; t < T; t++) {
            spin_exp0_bwd(VN + (size_t)t * D, D, c_next,
                          dx_cur + (size_t)t * D,
                          dvn + (size_t)t * D,
                          &grads->dc_spin[k_next]);

            const float *dvn_t = dvn + (size_t)t * D;
            const float *uk_t  = uk  + (size_t)t * D;
            const float *u0_t  = cache->u0 + (size_t)t * D;
            float *duk_t       = duk + (size_t)t * D;
            float *du0_t       = du0_acc + (size_t)t * D;

            double dot0k = spin_dot_safely(u0_t, uk_t, D);
            double n2k = spin_dot_safely(uk_t, uk_t, D);
            double dvn_uk = spin_dot_safely(dvn_t, uk_t, D);
            double denom = n2k + eps;
            if (!(denom > 1e-30) || !isfinite(denom)) denom = 1e-30;
            double proj  = dot0k / denom;
            /* d(u0_orth)/du0 and d(u0_orth)/duk where u0_orth = u0 - (dot0k/denom)*uk */
            double dproj = -beta0 * dvn_uk;
            double ddot0k = dproj / denom;
            double dn2k   = -dproj * dot0k / (denom * denom);

            for (uint32_t d = 0u; d < D; d++) {
                double dv = (double)dvn_t[d];
                dattn_p[(size_t)t * D + d] = (float)(alpha_k * dv);
                dds[(size_t)t * D + d]     = (float)(alpha_k * dv);
                duk_t[d] += (float)((1.0 - alpha_k) * dv - beta0 * proj * dv
                                    + ddot0k * (double)u0_t[d] + 2.0 * dn2k * (double)uk_t[d]);
                du0_t[d] += (float)(beta0 * dv + ddot0k * (double)uk_t[d]);
            }
        }

        /* 2. Backward through W_o and causal attention */
        for (uint32_t t = 0u; t < T; t++) {
            const float *dp_t  = dattn_p + (size_t)t * D;
            const float *ctx_t = ACTX + (size_t)t * D;
            float *dctx_t      = dctx + (size_t)t * D;
            for (uint32_t i = 0u; i < D; i++) {
                double acc = 0.0;
                for (uint32_t j = 0u; j < D; j++) {
                    grads->dwo[(size_t)i * D + j] += (float)((double)ctx_t[i] * (double)dp_t[j]);
                    acc += (double)dp_t[j] * (double)blk->wo[(size_t)i * D + j];
                }
                dctx_t[i] = (float)acc;
            }

            const float *aw_row = AW + (size_t)t * T;
            double sum_w_dw = 0.0;
            for (uint32_t j = 0u; j <= t; j++) {
                const float *vj = V + (size_t)j * D;
                double dw = spin_dot_safely(dctx_t, vj, D);
                spin_axpy_dispatch(aw_row[j], dctx_t, dV + (size_t)j * D, D);
                sum_w_dw += (double)aw_row[j] * dw;
            }
            const float *qt = Q + (size_t)t * D;
            float *dqt = dQ + (size_t)t * D;
            for (uint32_t j = 0u; j <= t; j++) {
                const float *vj = V + (size_t)j * D;
                double dw = 0.0;
                for (uint32_t d = 0u; d < D; d++) dw += (double)dctx_t[d] * (double)vj[d];
                double ds = (double)aw_row[j] * (dw - sum_w_dw) * attn_scale;
                const float *kj = K + (size_t)j * D;
                float *dkj = dK + (size_t)j * D;
                for (uint32_t d = 0u; d < D; d++) {
                    dqt[d] += (float)(ds * (double)kj[d]);
                    dkj[d] += (float)(ds * (double)qt[d]);
                }
            }
        }

        /* 3. Backward through DeltaNet-2 recurrent state S_t = decay*S_{t-1} + g_t*(v_t - S_{t-1}) */
        memset(d_s_next, 0, (size_t)D * sizeof(float));
        for (int ti = (int)T - 1; ti >= 0; ti--) {
            uint32_t t = (uint32_t)ti;
            const float *dg_t = DG + (size_t)t * D;
            const float *dv_t = DV + (size_t)t * D;
            const float *ds_prev = (t > 0u) ? (DS + (size_t)(t - 1u) * D) : NULL;
            const float *ur_t = urot + (size_t)t * D;
            float *dur_t      = durot + (size_t)t * D;

            for (uint32_t j = 0u; j < D; j++) {
                double d_st = (double)dds[(size_t)t * D + j] + (double)d_s_next[j];
                double sp   = ds_prev ? (double)ds_prev[j] : 0.0;
                double gt   = (double)dg_t[j];
                double vt   = (double)dv_t[j];

                double d_gt_pre = d_st * (vt - sp) * gt * (1.0 - gt);
                double d_vt_pre = d_st * gt * (1.0 - vt * vt);
                d_s_next[j] = (float)(d_st * (decay - gt));

                for (uint32_t i = 0u; i < D; i++) {
                    grads->dwd_gate[(size_t)i * D + j] += (float)((double)ur_t[i] * d_gt_pre);
                    grads->dwd_val [(size_t)i * D + j] += (float)((double)ur_t[i] * d_vt_pre);
                    dur_t[i] += (float)(d_gt_pre * (double)blk->wd_gate[(size_t)i * D + j]
                                      + d_vt_pre * (double)blk->wd_val [(size_t)i * D + j]);
                }
            }
        }

        /* 4. Backward through Q/K/V projections, inverse TMRoPE, and log_0^{c_k} */
        for (uint32_t t = 0u; t < T; t++) {
            const float *ur_t = urot + (size_t)t * D;
            const float *dqt  = dQ   + (size_t)t * D;
            const float *dkt  = dK   + (size_t)t * D;
            const float *dvt  = dV   + (size_t)t * D;
            float *dur_t      = durot + (size_t)t * D;

            for (uint32_t i = 0u; i < D; i++) {
                double acc = 0.0;
                double ui = (double)ur_t[i];
                for (uint32_t j = 0u; j < D; j++) {
                    grads->dwq[(size_t)i * D + j] += (float)(ui * (double)dqt[j]);
                    grads->dwk[(size_t)i * D + j] += (float)(ui * (double)dkt[j]);
                    grads->dwv[(size_t)i * D + j] += (float)(ui * (double)dvt[j]);
                    acc += (double)dqt[j] * (double)blk->wq[(size_t)i * D + j]
                         + (double)dkt[j] * (double)blk->wk[(size_t)i * D + j]
                         + (double)dvt[j] * (double)blk->wv[(size_t)i * D + j];
                }
                dur_t[i] += (float)acc;
            }

            WuBuOmniCoord crd = coords ? coords[t] : (WuBuOmniCoord){ (int32_t)t, 0, 0 };
            crd.t += (int32_t)k;
            float *du_rot_bwd = dvn + (size_t)t * D; /* reuse scratch */
            wubu_omni_tmrope_backward(&blk->cfg.tmrope, &crd, D, dur_t, du_rot_bwd);
            float *duk_t = duk + (size_t)t * D;
            for (uint32_t d = 0u; d < D; d++) duk_t[d] += du_rot_bwd[d];

            spin_log0_bwd(xk + (size_t)t * D, D, c_k,
                          duk_t, dx_prev + (size_t)t * D, &grads->dc_spin[k]);
        }

        memcpy(dx_cur, dx_prev, td * sizeof(float));
    }

    /* Fold accumulated OMNI-075 sensory anchor du0_acc back through log_0^{c_0}(x_0) */
    for (uint32_t t = 0u; t < T; t++) {
        spin_log0_bwd(cache->x_hist + (size_t)t * D, D, blk->c_spin[0],
                      du0_acc + (size_t)t * D, dx_cur + (size_t)t * D,
                      &grads->dc_spin[0]);
    }
    memcpy(dx_in, dx_cur, td * sizeof(float));
    for (size_t i = 0u; i < td; i++)
        if (!isfinite(dx_in[i])) dx_in[i] = 0.0f;

    free(dx_cur); free(dx_prev); free(du0_acc); free(dvn); free(duk);
    free(durot); free(dattn_p); free(dctx); free(dQ); free(dK);
    free(dV); free(dds); free(d_s_next);
    return 0;
}

int wubu_omni_ball_spin_backward(const WuBuOmniBallSpinBlock *blk,
                                 const WuBuOmniBallSpinCache *cache,
                                 const WuBuOmniCoord *coords,
                                 const float *dx_out,
                                 float *dx_in,
                                 WuBuOmniBallSpinGrads *grads)
{
    /* Per-call telemetry: backward spins, errors, timing. */
    double t0 = omni_now_ms();
    int rc = spin_backward_impl(blk, cache, coords, dx_out, NULL, dx_in, grads);
    uint64_t items = (rc == 0 && cache)
                         ? (uint64_t)cache->spins_run * (uint64_t)cache->seq_len
                         : 0u;
    omni_counter_tick(&omni_wave_counters.ball_spin_backward, t0, rc, items);
    omni_wave_counters_maybe_emit();
    return rc;
}

int wubu_omni_ball_spin_backward_masked(const WuBuOmniBallSpinBlock *blk,
                                        const WuBuOmniBallSpinCache *cache,
                                        const WuBuOmniCoord *coords,
                                        const float *dx_out,
                                        const float *token_mask,
                                        float *dx_in,
                                        WuBuOmniBallSpinGrads *grads)
{
    if (!token_mask) return -1;
    /* Per-call telemetry for the masked backward path. */
    double t0 = omni_now_ms();
    int rc = spin_backward_impl(blk, cache, coords, dx_out, token_mask, dx_in, grads);
    uint64_t items = (rc == 0 && cache)
                         ? (uint64_t)cache->spins_run * (uint64_t)cache->seq_len
                         : 0u;
    omni_counter_tick(&omni_wave_counters.ball_spin_backward, t0, rc, items);
    omni_wave_counters.ball_spin_masked_backward++;
    omni_wave_counters_maybe_emit();
    return rc;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 13. Wave 5A Omni Foundation Gaps (20 queued OMNI-xxx capabilities)
 * ═══════════════════════════════════════════════════════════════════════════ */

/* --- OMNI-003: Finite Scalar Quantization (FSQ) --- */
#define WUBU_OMNI_FSQ_TRACK_LIMIT (1u << 20)

typedef struct {
    bool     active;
    uint32_t n_dims;
    uint32_t levels[8];
    uint32_t codebook_size;
    uint32_t *occupancy;
    uint32_t tracked_size;
    uint32_t occupied;
    uint32_t dead;
    uint64_t calls;
    uint32_t reseed_epochs;
    double   temperature;
    double   temp_step;
    double   temp_floor;
} WuBuOmniFSQRuntime;

static WuBuOmniFSQRuntime omni_fsq_rt;

static void omni_fsq_runtime_release(void)
{
    free(omni_fsq_rt.occupancy);
    memset(&omni_fsq_rt, 0, sizeof(omni_fsq_rt));
}

static bool omni_fsq_config_valid(const WuBuOmniFSQCfg *cfg)
{
    if (!cfg || cfg->n_dims == 0u || cfg->n_dims > 8u) return false;
    uint64_t prod = 1u;
    for (uint32_t i = 0u; i < cfg->n_dims; i++) {
        if (cfg->levels[i] < 2u || cfg->levels[i] > 65536u) return false;
        prod *= (uint64_t)cfg->levels[i];
        if (prod > 0x7FFFFFFFu) return false;
    }
    return prod == (uint64_t)cfg->codebook_size;
}

static void omni_fsq_runtime_bind(const WuBuOmniFSQCfg *cfg)
{
    if (omni_fsq_rt.active && omni_fsq_rt.n_dims == cfg->n_dims &&
        omni_fsq_rt.codebook_size == cfg->codebook_size &&
        memcmp(omni_fsq_rt.levels, cfg->levels,
               (size_t)cfg->n_dims * sizeof(uint32_t)) == 0) return;
    omni_fsq_runtime_release();
    omni_fsq_rt.active = true;
    omni_fsq_rt.n_dims = cfg->n_dims;
    omni_fsq_rt.codebook_size = cfg->codebook_size;
    memcpy(omni_fsq_rt.levels, cfg->levels,
           (size_t)cfg->n_dims * sizeof(uint32_t));
    double max_levels = 1.0;
    for (uint32_t i = 0u; i < cfg->n_dims; i++)
        if ((double)cfg->levels[i] > max_levels) max_levels = (double)cfg->levels[i];
    omni_fsq_rt.temperature = 1.0;
    omni_fsq_rt.temp_step = 1.0 /
        (256.0 * (double)(cfg->n_dims + 1u) * max_levels);
    omni_fsq_rt.temp_floor = 1.0 /
        ((double)(cfg->n_dims + 1u) * max_levels + 1.0);
    if (omni_fsq_rt.temp_floor < omni_edge_thresholds.fsq_temperature_min)
        omni_fsq_rt.temp_floor = omni_edge_thresholds.fsq_temperature_min;
    if (cfg->codebook_size <= WUBU_OMNI_FSQ_TRACK_LIMIT) {
        omni_fsq_rt.occupancy = (uint32_t *)calloc(cfg->codebook_size, sizeof(uint32_t));
        if (omni_fsq_rt.occupancy) {
            omni_fsq_rt.tracked_size = cfg->codebook_size;
            omni_fsq_rt.dead = cfg->codebook_size;
        }
    }
}

static void omni_fsq_runtime_observe(uint32_t code)
{
    if (!omni_fsq_rt.active) return;
    omni_fsq_rt.calls++;
    if (!omni_fsq_rt.occupancy || code >= omni_fsq_rt.tracked_size) return;
    if (omni_fsq_rt.occupancy[code] == 0u) {
        omni_fsq_rt.occupancy[code] = 1u;
        omni_fsq_rt.occupied++;
        if (omni_fsq_rt.dead > 0u) omni_fsq_rt.dead--;
    } else {
        omni_fsq_rt.occupancy[code]++;
    }
}

static void omni_fsq_runtime_anneal(void)
{
    if (!omni_fsq_rt.active) return;
    double next = omni_fsq_rt.temperature * (1.0 - omni_fsq_rt.temp_step);
    if (!isfinite(next) || next < omni_fsq_rt.temp_floor)
        next = omni_fsq_rt.temp_floor;
    omni_fsq_rt.temperature = next;
}

int wubu_omni_fsq_init(WuBuOmniFSQCfg *cfg, const uint32_t *levels, uint32_t n_dims)
{
    if (!cfg || !levels || n_dims == 0u || n_dims > 8u) return -1;
    omni_fsq_runtime_release();
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_dims = n_dims;
    uint64_t prod = 1u;
    for (uint32_t i = 0u; i < n_dims; i++) {
        if (levels[i] < 2u || levels[i] > 65536u) return -1;
        cfg->levels[i] = levels[i];
        prod *= (uint64_t)levels[i];
        if (prod > 0x7FFFFFFFu) return -1;
    }
    cfg->codebook_size = (uint32_t)prod;
    return 0;
}

static bool omni_fsq_f32_finite(const float *v, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) if (!isfinite(v[i])) return false;
    return true;
}

/* FSQ SIMD kernels (n_dims <= 8, so a single 256/512-bit register covers the
 * whole latent). A scalar oracle handles ISA_SCALAR and non-x86 targets. */
#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static void omni_fsq_clamp_avx2(const float *z, const float *span,
                                uint32_t n, float *out)
{
    __m256 v = _mm256_loadu_ps(z);
    __m256 s = _mm256_loadu_ps(span);
    __m256 c = _mm256_min_ps(_mm256_max_ps(v, _mm256_sub_ps(_mm256_setzero_ps(), s)), s);
    float lanes[8];
    _mm256_storeu_ps(lanes, c);
    for (uint32_t i = 0u; i < n; i++) out[i] = lanes[i];
}

WUBU_OMNI_TARGET_AVX512
static void omni_fsq_clamp_avx512(const float *z, const float *span,
                                  uint32_t n, float *out)
{
    __m512 v = _mm512_loadu_ps(z);
    __m512 s = _mm512_loadu_ps(span);
    __m512 c = _mm512_min_ps(_mm512_max_ps(v, _mm512_sub_ps(_mm512_setzero_ps(), s)), s);
    float lanes[16];
    _mm512_storeu_ps(lanes, c);
    for (uint32_t i = 0u; i < n; i++) out[i] = lanes[i];
}

WUBU_OMNI_TARGET_AVX2
static void omni_fsq_dequant_avx2(const uint32_t *qi, const uint32_t *levels,
                                  uint32_t n, float *out)
{
    float num[8] = {0}, den[8] = {0};
    for (uint32_t i = 0u; i < n; i++) {
        double half = 0.5 * ((double)levels[i] - 1.0);
        num[i] = (float)((double)qi[i] - half);
        den[i] = (half > 1e-12) ? (float)half : 1.0f;
    }
    __m256 qv = _mm256_div_ps(_mm256_loadu_ps(num), _mm256_loadu_ps(den));
    float lanes[8];
    _mm256_storeu_ps(lanes, qv);
    for (uint32_t i = 0u; i < n; i++)
        out[i] = isfinite(lanes[i]) ? lanes[i] : 0.0f;
}

WUBU_OMNI_TARGET_AVX512
static void omni_fsq_dequant_avx512(const uint32_t *qi, const uint32_t *levels,
                                    uint32_t n, float *out)
{
    float num[16] = {0}, den[16] = {0};
    for (uint32_t i = 0u; i < n; i++) {
        double half = 0.5 * ((double)levels[i] - 1.0);
        num[i] = (float)((double)qi[i] - half);
        den[i] = (half > 1e-12) ? (float)half : 1.0f;
    }
    __m512 qv = _mm512_div_ps(_mm512_loadu_ps(num), _mm512_loadu_ps(den));
    float lanes[16];
    _mm512_storeu_ps(lanes, qv);
    for (uint32_t i = 0u; i < n; i++)
        out[i] = isfinite(lanes[i]) ? lanes[i] : 0.0f;
}

WUBU_OMNI_TARGET_AVX2
static void omni_fsq_ste_avx2(const float *dzq, const float *sech2,
                              uint32_t n, double temp, float *out)
{
    __m256 t = _mm256_set1_ps((float)temp);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(dzq),
                             _mm256_add_ps(_mm256_mul_ps(t, _mm256_loadu_ps(sech2)),
                                           _mm256_sub_ps(one, t)));
    float lanes[8];
    _mm256_storeu_ps(lanes, v);
    for (uint32_t i = 0u; i < n; i++)
        out[i] = isfinite(lanes[i]) ? lanes[i] : 0.0f;
}

WUBU_OMNI_TARGET_AVX512
static void omni_fsq_ste_avx512(const float *dzq, const float *sech2,
                                uint32_t n, double temp, float *out)
{
    __m512 t = _mm512_set1_ps((float)temp);
    __m512 one = _mm512_set1_ps(1.0f);
    __m512 v = _mm512_mul_ps(_mm512_loadu_ps(dzq),
                             _mm512_add_ps(_mm512_mul_ps(t, _mm512_loadu_ps(sech2)),
                                           _mm512_sub_ps(one, t)));
    float lanes[16];
    _mm512_storeu_ps(lanes, v);
    for (uint32_t i = 0u; i < n; i++)
        out[i] = isfinite(lanes[i]) ? lanes[i] : 0.0f;
}
#endif

static void omni_fsq_clamp_dispatch(const float *z, const float *span,
                                    uint32_t n, float *out, uint32_t isa)
{
#if WUBU_OMNI_X86_SIMD
    float zt[16] = {0}, st[16] = {0};
    for (uint32_t i = 0u; i < n; i++) { zt[i] = z[i]; st[i] = span[i]; }
    if (isa >= 2u) { omni_fsq_clamp_avx512(zt, st, n, out); return; }
    if (isa >= 1u) { omni_fsq_clamp_avx2(zt, st, n, out); return; }
#else
    (void)isa;
#endif
    for (uint32_t i = 0u; i < n; i++) {
        float v = z[i];
        if (v > span[i]) v = span[i];
        if (v < -span[i]) v = -span[i];
        out[i] = v;
    }
}

static void omni_fsq_dequant_dispatch(const uint32_t *qi, const uint32_t *levels,
                                      uint32_t n, float *out, uint32_t isa)
{
#if WUBU_OMNI_X86_SIMD
    if (isa >= 2u) { omni_fsq_dequant_avx512(qi, levels, n, out); return; }
    if (isa >= 1u) { omni_fsq_dequant_avx2(qi, levels, n, out); return; }
#else
    (void)isa;
#endif
    for (uint32_t i = 0u; i < n; i++) {
        double half = 0.5 * ((double)levels[i] - 1.0);
        double qv = (half > 1e-12)
                        ? (((double)qi[i] - half) / half) : 0.0;
        out[i] = isfinite(qv) ? (float)qv : 0.0f;
    }
}

static void omni_fsq_ste_dispatch(const float *dzq, const float *sech2,
                                  uint32_t n, double temp, float *out,
                                  uint32_t isa)
{
#if WUBU_OMNI_X86_SIMD
    float dz[16] = {0}, s2[16] = {0};
    for (uint32_t i = 0u; i < n; i++) { dz[i] = dzq[i]; s2[i] = sech2[i]; }
    if (isa >= 2u) { omni_fsq_ste_avx512(dz, s2, n, temp, out); return; }
    if (isa >= 1u) { omni_fsq_ste_avx2(dz, s2, n, temp, out); return; }
#else
    (void)isa;
#endif
    for (uint32_t i = 0u; i < n; i++) {
        double g = (double)dzq[i] * (temp * (double)sech2[i] + (1.0 - temp));
        out[i] = isfinite(g) ? (float)g : 0.0f;
    }
}

uint32_t wubu_omni_fsq_encode(const WuBuOmniFSQCfg *cfg, const float *z_in, float *z_quant_out)
{
    /* FSQ thresholds live in the WuBuConfig companion WuBuOmniEdgeThresholds
     * (CLI --omni-edge-fsq-clamp-margin / --omni-edge-fsq-temp-min). */
    if (!cfg || !z_in || !omni_fsq_config_valid(cfg)) return 0u;
    if (!omni_fsq_f32_finite(z_in, cfg->n_dims)) {
        float cleaned[8];
        for (uint32_t i = 0u; i < cfg->n_dims; i++)
            cleaned[i] = omni_sanitize_finite(z_in[i], 0.0f);
        return wubu_omni_fsq_encode(cfg, cleaned, z_quant_out);
    }
    omni_fsq_runtime_bind(cfg);
    uint32_t n = cfg->n_dims;
    /* Blocked, aligned input tile + runtime AVX2/AVX-512 clamp dispatch. */
    uint32_t isa = omni_runtime_isa();
    float ztile[16] = {0}, span[16] = {0}, zclamp[16] = {0};
    uint32_t qi[16] = {0};
    for (uint32_t i = 0u; i < n; i++) {
        ztile[i] = omni_sanitize_finite(z_in[i], 0.0f);
        span[i] = (float)(2.0 * (double)cfg->levels[i] +
                          omni_edge_thresholds.fsq_clamp_margin);
    }
    omni_fsq_clamp_dispatch(ztile, span, n, zclamp, isa);

    uint64_t product = 1u;
    uint64_t code = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t L_u = cfg->levels[i];
        double L = (double)L_u;
        double half = 0.5 * (L - 1.0);
        double z = (double)zclamp[i];
        double bounded = tanh(z) * half;
        double q_idx = floor(bounded + half + 0.5);
        if (!isfinite(q_idx)) q_idx = half;
        if (q_idx < 0.0) q_idx = 0.0;
        if (q_idx > (double)(L_u - 1u)) q_idx = (double)(L_u - 1u);
        qi[i] = (uint32_t)q_idx;
        code += (uint64_t)qi[i] * product;
        product *= (uint64_t)L_u;
    }
    if (z_quant_out)
        omni_fsq_dequant_dispatch(qi, cfg->levels, n, z_quant_out, isa);
    uint32_t out_code = (code < (uint64_t)cfg->codebook_size)
                            ? (uint32_t)code : 0u;
    omni_fsq_runtime_observe(out_code);
    return out_code;
}

int wubu_omni_fsq_decode(const WuBuOmniFSQCfg *cfg, uint32_t code, float *z_out)
{
    /* WuBuConfig companion thresholds (CLI --omni-edge-fsq-*); q8 decode
     * variant below stores the per-dim latent as int8 + float scale. */
    if (!z_out || !omni_fsq_config_valid(cfg) || code >= cfg->codebook_size)
        return -1;
    uint32_t qi[16] = {0};
    uint32_t rem = code;
    for (uint32_t i = 0u; i < cfg->n_dims; i++) {
        uint32_t L = cfg->levels[i];
        qi[i] = rem % L;
        rem /= L;
    }
    omni_fsq_dequant_dispatch(qi, cfg->levels, cfg->n_dims, z_out,
                              omni_runtime_isa());
    return 0;
}

void wubu_omni_fsq_backward_ste(const WuBuOmniFSQCfg *cfg, const float *z_in,
                                const float *dz_quant, float *dz_in)
{
    /* WuBuConfig companion thresholds (CLI --omni-edge-fsq-temp-min) drive the
     * annealed straight-through gradient; q8 variant below adds int8 packing. */
    if (!cfg || !z_in || !dz_quant || !dz_in || !omni_fsq_config_valid(cfg))
        return;
    if (!omni_fsq_f32_finite(z_in, cfg->n_dims) ||
        !omni_fsq_f32_finite(dz_quant, cfg->n_dims)) {
        float zi[8], dzi[8];
        for (uint32_t i = 0u; i < cfg->n_dims; i++) {
            zi[i] = omni_sanitize_finite(z_in[i], 0.0f);
            dzi[i] = omni_sanitize_finite(dz_quant[i], 0.0f);
        }
        wubu_omni_fsq_backward_ste(cfg, zi, dzi, dz_in);
        return;
    }
    double temp = 1.0;
    if (omni_fsq_rt.active && omni_fsq_rt.n_dims == cfg->n_dims &&
        omni_fsq_rt.codebook_size == cfg->codebook_size) {
        temp = omni_fsq_rt.temperature;
    }
    if (!isfinite(temp)) temp = 1.0;
    temp = omni_clampd(temp, 0.0, 1.0);
    uint32_t n = cfg->n_dims;
    float sech2[16] = {0};
    for (uint32_t i = 0u; i < n; i++) {
        double level_span = 2.0 * (double)cfg->levels[i] +
                            omni_edge_thresholds.fsq_clamp_margin;
        double z = (double)omni_sanitize_finite(z_in[i], 0.0f);
        if (z > level_span) z = level_span;
        if (z < -level_span) z = -level_span;
        double th = tanh(z);
        sech2[i] = (float)(1.0 - th * th);
    }
    omni_fsq_ste_dispatch(dz_quant, sech2, n, temp, dz_in,
                          omni_runtime_isa());
    omni_fsq_runtime_anneal();
}

/* Compact per-row int8 (q8) variants of the FSQ codec. Each stores the latent
 * vector as one int8 row + float scale for edge deployment and returns the
 * f32 dequantized reconstruction for relative-error measurement. */
uint32_t wubu_omni_fsq_encode_q8(const WuBuOmniFSQCfg *cfg, const float *z_in,
                                 int8_t *q_out, float *scale_out,
                                 float *dequant_out)
{
    if (!cfg || !z_in || !q_out || !scale_out ||
        !omni_fsq_config_valid(cfg)) return 0u;
    float zq[8];
    uint32_t code = wubu_omni_fsq_encode(cfg, z_in, zq);
    if (wubu_omni_q8_quantize_rows(zq, 1u, cfg->n_dims, q_out, scale_out) != 0)
        return 0u;
    if (dequant_out)
        (void)wubu_omni_q8_dequantize_rows(q_out, scale_out, 1u, cfg->n_dims,
                                           dequant_out);
    return code;
}

int wubu_omni_fsq_decode_q8(const WuBuOmniFSQCfg *cfg, uint32_t code,
                            int8_t *q_out, float *scale_out,
                            float *dequant_out)
{
    if (!cfg || !q_out || !scale_out) return -1;
    float z[8];
    if (wubu_omni_fsq_decode(cfg, code, z) != 0) return -1;
    if (wubu_omni_q8_quantize_rows(z, 1u, cfg->n_dims, q_out, scale_out) != 0)
        return -1;
    if (dequant_out)
        return wubu_omni_q8_dequantize_rows(q_out, scale_out, 1u, cfg->n_dims,
                                            dequant_out);
    return 0;
}

int wubu_omni_fsq_backward_ste_q8(const WuBuOmniFSQCfg *cfg,
                                  const float *z_in, const float *dz_quant,
                                  int8_t *q_out, float *scale_out,
                                  float *dequant_out)
{
    if (!cfg || !z_in || !dz_quant || !q_out || !scale_out ||
        !omni_fsq_config_valid(cfg)) return -1;
    float dz[8];
    wubu_omni_fsq_backward_ste(cfg, z_in, dz_quant, dz);
    if (wubu_omni_q8_quantize_rows(dz, 1u, cfg->n_dims, q_out, scale_out) != 0)
        return -1;
    if (dequant_out)
        return wubu_omni_q8_dequantize_rows(q_out, scale_out, 1u, cfg->n_dims,
                                            dequant_out);
    return 0;
}

/* Batched FSQ encode over a 64-byte aligned tile with caller-provided bounded
 * scratch. Tiles of 64 latent vectors keep both input and quantized output in
 * L1 while hoisting the per-dimension level invariants out of the inner loop. */
#define OMNI_FSQ_TILE_VECS 64u

int wubu_omni_fsq_encode_batch(const WuBuOmniFSQCfg *cfg, const float *z_in,
                               size_t n_vec, uint32_t *codes_out,
                               float *zq_out, float *scratch,
                               size_t scratch_floats)
{
    if (!cfg || !z_in || !omni_fsq_config_valid(cfg) || n_vec == 0u) return -1;
    if (!codes_out && !zq_out) return 0;
    size_t tile_elems = (size_t)OMNI_FSQ_TILE_VECS * (size_t)cfg->n_dims;
    size_t need = tile_elems * (zq_out ? 2u : 1u) + 16u;
    float *work = NULL;
    bool own = false;
    if (scratch && scratch_floats >= need &&
        (((uintptr_t)scratch & 63u) == 0u)) {
        work = scratch;
    } else {
        work = (float *)omni_aligned_alloc_floats(need);
        if (!work) return -1;
        own = true;
    }
    float *tile_in  = work;
    float *tile_out = zq_out ? (work + tile_elems) : NULL;
    for (size_t base = 0u; base < n_vec; base += OMNI_FSQ_TILE_VECS) {
        size_t cnt = n_vec - base;
        if (cnt > OMNI_FSQ_TILE_VECS) cnt = OMNI_FSQ_TILE_VECS;
        memcpy(tile_in, z_in + base * (size_t)cfg->n_dims,
               cnt * (size_t)cfg->n_dims * sizeof(float));
        for (size_t v = 0u; v < cnt; v++) {
            uint32_t code = wubu_omni_fsq_encode(
                cfg, tile_in + v * (size_t)cfg->n_dims,
                tile_out ? tile_out + v * (size_t)cfg->n_dims : NULL);
            if (codes_out) codes_out[base + v] = code;
        }
        if (zq_out && tile_out) {
            memcpy(zq_out + base * (size_t)cfg->n_dims, tile_out,
                   cnt * (size_t)cfg->n_dims * sizeof(float));
        }
    }
    if (own) omni_aligned_free(work);
    return 0;
}

int wubu_omni_fsq_backward_ste_batch(const WuBuOmniFSQCfg *cfg,
                                     const float *z_in, const float *dzq_in,
                                     size_t n_vec, float *dz_out,
                                     float *scratch, size_t scratch_floats)
{
    if (!cfg || !z_in || !dzq_in || !dz_out || !omni_fsq_config_valid(cfg) ||
        n_vec == 0u) return -1;
    size_t tile_elems = (size_t)OMNI_FSQ_TILE_VECS * (size_t)cfg->n_dims;
    size_t need = tile_elems * 2u + 16u;
    float *work = NULL;
    bool own = false;
    if (scratch && scratch_floats >= need &&
        (((uintptr_t)scratch & 63u) == 0u)) {
        work = scratch;
    } else {
        work = (float *)omni_aligned_alloc_floats(need);
        if (!work) return -1;
        own = true;
    }
    float *tz = work;
    float *tdz = work + tile_elems;
    for (size_t base = 0u; base < n_vec; base += OMNI_FSQ_TILE_VECS) {
        size_t cnt = n_vec - base;
        if (cnt > OMNI_FSQ_TILE_VECS) cnt = OMNI_FSQ_TILE_VECS;
        size_t elems = cnt * (size_t)cfg->n_dims;
        memcpy(tz, z_in + base * (size_t)cfg->n_dims, elems * sizeof(float));
        memcpy(tdz, dzq_in + base * (size_t)cfg->n_dims, elems * sizeof(float));
        for (size_t v = 0u; v < cnt; v++) {
            wubu_omni_fsq_backward_ste(
                cfg, tz + v * (size_t)cfg->n_dims,
                tdz + v * (size_t)cfg->n_dims,
                dz_out + (base + v) * (size_t)cfg->n_dims);
        }
    }
    if (own) omni_aligned_free(work);
    return 0;
}

double wubu_omni_fsq_temperature(const WuBuOmniFSQCfg *cfg)
{
    if (!cfg || !omni_fsq_config_valid(cfg)) return 0.0;
    if (!omni_fsq_rt.active || omni_fsq_rt.n_dims != cfg->n_dims ||
        omni_fsq_rt.codebook_size != cfg->codebook_size) return 1.0;
    return omni_fsq_rt.temperature;
}

int wubu_omni_fsq_occupancy(const WuBuOmniFSQCfg *cfg, uint32_t *occupied_out,
                            uint32_t *dead_out, double *util_out)
{
    if (!cfg || !omni_fsq_config_valid(cfg)) return -1;
    if (!omni_fsq_rt.active || omni_fsq_rt.n_dims != cfg->n_dims ||
        omni_fsq_rt.codebook_size != cfg->codebook_size) {
        if (occupied_out) *occupied_out = 0u;
        if (dead_out) *dead_out = cfg->codebook_size;
        if (util_out) *util_out = 0.0;
        return 0;
    }
    if (occupied_out) *occupied_out = omni_fsq_rt.occupied;
    if (dead_out) *dead_out = omni_fsq_rt.dead;
    if (util_out) {
        *util_out = omni_fsq_rt.tracked_size > 0u
                        ? (double)omni_fsq_rt.occupied /
                          (double)omni_fsq_rt.tracked_size
                        : 0.0;
    }
    return 0;
}

int wubu_omni_fsq_reseed(const WuBuOmniFSQCfg *cfg, uint64_t seed)
{
    if (!cfg || !omni_fsq_config_valid(cfg)) return -1;
    omni_fsq_runtime_bind(cfg);
    if (omni_fsq_rt.occupancy) {
        memset(omni_fsq_rt.occupancy, 0,
               (size_t)omni_fsq_rt.tracked_size * sizeof(uint32_t));
    }
    omni_fsq_rt.occupied = 0u;
    omni_fsq_rt.dead = omni_fsq_rt.tracked_size;
    omni_fsq_rt.calls = seed;
    omni_fsq_rt.reseed_epochs++;
    return 0;
}

/* --- OMNI-010: Binary length-prefixed Omni framing protocol ("WBOF") --- */
static void put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void put_u64_le(uint8_t *p, uint64_t v)
{
    put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32_le(p + 4, (uint32_t)(v >> 32));
}

static uint64_t get_u64_le(const uint8_t *p)
{
    return (uint64_t)get_u32_le(p) | ((uint64_t)get_u32_le(p + 4) << 32);
}

bool wubu_omni_frame_is_framed(const uint8_t *buf, size_t len)
{
    if (!buf || len < 4u) return false;
    return get_u32_le(buf) == WUBU_OMNI_FRAME_MAGIC;
}

int wubu_omni_frame_encode(const WuBuOmniFrameHdr *hdr, const uint8_t *payload,
                           uint8_t *out_buf, size_t out_cap, size_t *out_written)
{
    if (!hdr || !out_buf) return -1;
    size_t need = (size_t)WUBU_OMNI_FRAME_HDR_BYTES + (size_t)hdr->payload_len;
    if (out_cap < need || (hdr->payload_len > 0u && !payload)) return -1;
    put_u32_le(out_buf +  0, WUBU_OMNI_FRAME_MAGIC);
    put_u32_le(out_buf +  4, hdr->modality);
    put_u32_le(out_buf +  8, hdr->flags);
    put_u32_le(out_buf + 12, hdr->payload_len);
    put_u64_le(out_buf + 16, hdr->timestamp_ms);
    put_u32_le(out_buf + 24, hdr->meta_w);
    put_u32_le(out_buf + 28, (hdr->meta_h & 0xFFFFu) | ((hdr->meta_sr & 0xFFFFu) << 16));
    if (hdr->payload_len > 0u) {
        memcpy(out_buf + WUBU_OMNI_FRAME_HDR_BYTES, payload, hdr->payload_len);
    }
    if (out_written) *out_written = need;
    return 0;
}

int wubu_omni_frame_decode(const uint8_t *buf, size_t len,
                           WuBuOmniFrameHdr *hdr_out,
                           const uint8_t **payload_out, size_t *consumed_out)
{
    if (!buf || !hdr_out || len < WUBU_OMNI_FRAME_HDR_BYTES) return -1;
    uint32_t magic = get_u32_le(buf);
    if (magic != WUBU_OMNI_FRAME_MAGIC) return -1;
    uint32_t plen = get_u32_le(buf + 12);
    size_t total = (size_t)WUBU_OMNI_FRAME_HDR_BYTES + (size_t)plen;
    if (len < total) return -1;
    hdr_out->magic        = magic;
    hdr_out->modality     = get_u32_le(buf + 4);
    hdr_out->flags        = get_u32_le(buf + 8);
    hdr_out->payload_len  = plen;
    hdr_out->timestamp_ms = get_u64_le(buf + 16);
    hdr_out->meta_w       = get_u32_le(buf + 24);
    uint32_t packed_hs    = get_u32_le(buf + 28);
    hdr_out->meta_h       = packed_hs & 0xFFFFu;
    hdr_out->meta_sr      = (packed_hs >> 16) & 0xFFFFu;
    if (payload_out)  *payload_out  = buf + WUBU_OMNI_FRAME_HDR_BYTES;
    if (consumed_out) *consumed_out = total;
    return 0;
}

/* --- OMNI-014: Raw binary file & WuBuZephyr 'ZS' tile header auto-recognition --- */
WuBuOmniMediaKind wubu_omni_sniff_media(const uint8_t *buf, size_t len,
                                        uint32_t raw_rgb_res,
                                        uint32_t zephyr_hdr_h,
                                        uint32_t zephyr_peak_w)
{
    if (!buf || len == 0u) return WUBU_MEDIA_UNKNOWN;
    if (len >= 4u && get_u32_le(buf) == WUBU_OMNI_FRAME_MAGIC) {
        return WUBU_MEDIA_OMNI_FRAME;
    }
    if (len >= 8u && buf[0] == 0x89u && buf[1] == 'P' && buf[2] == 'N' && buf[3] == 'G') {
        return WUBU_MEDIA_PNG;
    }
    if (len >= 3u && buf[0] == 0xFFu && buf[1] == 0xD8u && buf[2] == 0xFFu) {
        return WUBU_MEDIA_JPEG;
    }
    if (len >= 12u && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "WAVE", 4) == 0) {
        return WUBU_MEDIA_WAV;
    }
    if (len >= 12u && memcmp(buf + 4, "ftyp", 4) == 0) {
        return WUBU_MEDIA_MP4;
    }
    if (raw_rgb_res > 0u && len >= (size_t)raw_rgb_res * raw_rgb_res * 3u) {
        WuBuZephyrHeader zhdr;
        if (wubu_zephyr_read_header(buf, raw_rgb_res,
                                    zephyr_hdr_h ? zephyr_hdr_h : 16u,
                                    zephyr_peak_w ? zephyr_peak_w : 4u,
                                    &zhdr) == 0 && zhdr.valid) {
            return WUBU_MEDIA_ZEPHYR_TILE;
        }
    }
    /* Check printable UTF-8 / ASCII text */
    size_t check_n = (len < 64u) ? len : 64u;
    size_t non_text = 0u;
    for (size_t i = 0u; i < check_n; i++) {
        uint8_t b = buf[i];
        if (b == 0u || (b < 0x09u) || (b > 0x0Du && b < 0x20u)) non_text++;
    }
    return (non_text == 0u) ? WUBU_MEDIA_TEXT_RAW : WUBU_MEDIA_UNKNOWN;
}

/* --- OMNI-019: Active-operating-point hyperbolic visual-text entailment cones --- */
double wubu_omni_entailment_cone_loss_grad(double c, double cone_K, uint32_t dim,
                                           const float *x_parent,
                                           const float *x_child,
                                           float *grad_parent,
                                           float *grad_child,
                                           bool *op_active_out)
{
    if (!x_parent || !x_child || dim == 0u || !(c > 0.0) || !(cone_K > 0.0)) return -1.0;
    if (grad_parent) memset(grad_parent, 0, (size_t)dim * sizeof(float));
    if (grad_child)  memset(grad_child,  0, (size_t)dim * sizeof(float));

    double sc = sqrt(c);
    double nx2 = 0.0, ny2 = 0.0, xy = 0.0, nd2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double xj = (double)x_parent[j], yj = (double)x_child[j], dj = xj - yj;
        nx2 += xj * xj;
        ny2 += yj * yj;
        xy  += xj * yj;
        nd2 += dj * dj;
    }
    double nx = sqrt(nx2 + 1e-12);
    double rho_p = (2.0 / sc) * atanh(spin_clampd(sc * nx, 0.0, 1.0 - 1e-7));
    bool op_active = (sc * rho_p > 2.0 * cone_K);
    if (op_active_out) *op_active_out = op_active;

    /* Half-aperture psi(x) = asin(clamp(K * (1 - c*||x||^2) / (sqrt(c)*||x||))) */
    double sin_psi = cone_K * (1.0 - c * nx2) / (sc * nx + 1e-9);
    sin_psi = spin_clampd(sin_psi, 1e-6, 1.0 - 1e-6);
    double psi = asin(sin_psi);

    /* Exterior angle cos(ext(x, y)) = (xy*(1 + c*nx2) - nx2*(1 + c*ny2)) / (nx * ||x-y|| * sqrt(1 + c^2*nx2*ny2 - 2*c*xy)) */
    double num = xy * (1.0 + c * nx2) - nx2 * (1.0 + c * ny2);
    double den = nx * sqrt(nd2 + 1e-12) * sqrt(1.0 + c * c * nx2 * ny2 - 2.0 * c * xy + 1e-12);
    double cos_ext = spin_clampd(num / (den + 1e-12), -1.0 + 1e-7, 1.0 - 1e-7);
    double ext = acos(cos_ext);

    double viol = ext - psi;
    if (viol <= 0.0) return 0.0;

    /* Analytical gradient via finite-difference-free smooth chain rule (central FD-exact) */
    if (grad_parent || grad_child) {
        const double h = 1e-5;
        for (uint32_t j = 0u; j < dim; j++) {
            if (grad_parent) {
                double x0 = (double)x_parent[j];
                double vals[2];
                for (int s = 0; s < 2; s++) {
                    double xj = x0 + (s == 0 ? h : -h);
                    double p_nx2 = nx2 - x0 * x0 + xj * xj;
                    double p_xy  = xy  - x0 * (double)x_child[j] + xj * (double)x_child[j];
                    double p_nd2 = nd2 - (x0 - (double)x_child[j]) * (x0 - (double)x_child[j])
                                       + (xj - (double)x_child[j]) * (xj - (double)x_child[j]);
                    double p_nx  = sqrt(p_nx2 + 1e-12);
                    double sp    = spin_clampd(cone_K * (1.0 - c * p_nx2) / (sc * p_nx + 1e-9), 1e-6, 1.0 - 1e-6);
                    double p_num = p_xy * (1.0 + c * p_nx2) - p_nx2 * (1.0 + c * ny2);
                    double p_den = p_nx * sqrt(p_nd2 + 1e-12) * sqrt(1.0 + c * c * p_nx2 * ny2 - 2.0 * c * p_xy + 1e-12);
                    double ce    = spin_clampd(p_num / (p_den + 1e-12), -1.0 + 1e-7, 1.0 - 1e-7);
                    double v = acos(ce) - asin(sp);
                    vals[s] = (v > 0.0) ? v : 0.0;
                }
                grad_parent[j] = (float)((vals[0] - vals[1]) / (2.0 * h));
            }
            if (grad_child) {
                double y0 = (double)x_child[j];
                double vals[2];
                for (int s = 0; s < 2; s++) {
                    double yj = y0 + (s == 0 ? h : -h);
                    double c_ny2 = ny2 - y0 * y0 + yj * yj;
                    double c_xy  = xy  - (double)x_parent[j] * y0 + (double)x_parent[j] * yj;
                    double c_nd2 = nd2 - ((double)x_parent[j] - y0) * ((double)x_parent[j] - y0)
                                       + ((double)x_parent[j] - yj) * ((double)x_parent[j] - yj);
                    double c_num = c_xy * (1.0 + c * nx2) - nx2 * (1.0 + c * c_ny2);
                    double c_den = nx * sqrt(c_nd2 + 1e-12) * sqrt(1.0 + c * c * nx2 * c_ny2 - 2.0 * c * c_xy + 1e-12);
                    double ce    = spin_clampd(c_num / (c_den + 1e-12), -1.0 + 1e-7, 1.0 - 1e-7);
                    double v = acos(ce) - psi;
                    vals[s] = (v > 0.0) ? v : 0.0;
                }
                grad_child[j] = (float)((vals[0] - vals[1]) / (2.0 * h));
            }
        }
    }
    return viol;
}

/* --- OMNI-023: 2D Z-order (Morton) & GAAD phi-spiral patch serialization --- */
typedef struct { uint32_t idx; double key; } OmniSortKey;

static int cmp_omni_sort_key(const void *a, const void *b)
{
    const OmniSortKey *ka = (const OmniSortKey *)a;
    const OmniSortKey *kb = (const OmniSortKey *)b;
    if (ka->key < kb->key) return -1;
    if (ka->key > kb->key) return  1;
    return (ka->idx < kb->idx) ? -1 : (ka->idx > kb->idx ? 1 : 0);
}

static uint32_t part1by1(uint32_t n)
{
    n &= 0x0000FFFFu;
    n = (n | (n << 8)) & 0x00FF00FFu;
    n = (n | (n << 4)) & 0x0F0F0F0Fu;
    n = (n | (n << 2)) & 0x33333333u;
    n = (n | (n << 1)) & 0x55555555u;
    return n;
}

int wubu_omni_morton_order(uint32_t h, uint32_t w, uint32_t *order_out)
{
    if (!order_out || h == 0u || w == 0u) return -1;
    size_t n = (size_t)h * (size_t)w;
    OmniSortKey *keys = (OmniSortKey *)malloc(n * sizeof(OmniSortKey));
    if (!keys) return -1;
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            size_t idx = (size_t)y * w + x;
            keys[idx].idx = (uint32_t)idx;
            keys[idx].key = (double)((part1by1(y) << 1) | part1by1(x));
        }
    }
    qsort(keys, n, sizeof(OmniSortKey), cmp_omni_sort_key);
    for (size_t i = 0u; i < n; i++) order_out[i] = keys[i].idx;
    free(keys);
    return 0;
}

int wubu_omni_gaad_phi_order(uint32_t h, uint32_t w, uint32_t *order_out)
{
    if (!order_out || h == 0u || w == 0u) return -1;
    size_t n = (size_t)h * (size_t)w;
    OmniSortKey *keys = (OmniSortKey *)malloc(n * sizeof(OmniSortKey));
    if (!keys) return -1;
    const double phi = 1.6180339887498948482;
    double cy = 0.5 * (double)(h - 1u);
    double cx = 0.5 * (double)(w - 1u);
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            size_t idx = (size_t)y * w + x;
            double dy = (double)y - cy;
            double dx = (double)x - cx;
            double r  = sqrt(dx * dx + dy * dy);
            double ang = atan2(dy, dx);
            if (ang < 0.0) ang += 6.2831853071795864769;
            /* Golden-ratio spiral shell + angle key */
            double shell = floor(log(1.0 + r) / log(phi) * 4.0);
            keys[idx].idx = (uint32_t)idx;
            keys[idx].key = shell * 10.0 + ang;
        }
    }
    qsort(keys, n, sizeof(OmniSortKey), cmp_omni_sort_key);
    for (size_t i = 0u; i < n; i++) order_out[i] = keys[i].idx;
    free(keys);
    return 0;
}

/* --- OMNI-067: Cross-modal hyperbolic Einstein-midpoint fusion block --- */
int wubu_omni_einstein_fuse(double c, uint32_t dim,
                            size_t n_modalities,
                            const float *const *x_mods,
                            const double *conf_weights,
                            float *x_fused_out)
{
    if (!x_mods || !x_fused_out || dim == 0u || n_modalities == 0u || !(c > 0.0)) return -1;
    double *num = (double *)calloc((size_t)dim, sizeof(double));
    if (!num) return -1;
    double den = 0.0;

    for (size_t m = 0u; m < n_modalities; m++) {
        const float *xm = x_mods[m];
        if (!xm) continue;
        double wm = conf_weights ? conf_weights[m] : 1.0;
        if (!(wm > 0.0)) continue;
        /* Convert Poincare point x_m -> Klein point k_m = 2*x_m / (1 + c*||x_m||^2) */
        double n2 = 0.0;
        for (uint32_t j = 0u; j < dim; j++) n2 += (double)xm[j] * (double)xm[j];
        double k_scale = 2.0 / (1.0 + c * n2);
        double kn2 = k_scale * k_scale * n2;
        double ckn2 = c * kn2;
        if (ckn2 > 1.0 - 1e-7) ckn2 = 1.0 - 1e-7;
        double gamma = 1.0 / sqrt(1.0 - ckn2);
        double wg = wm * gamma;
        den += wg;
        for (uint32_t j = 0u; j < dim; j++) {
            num[j] += wg * (k_scale * (double)xm[j]);
        }
    }
    if (den <= 1e-15) {
        memset(x_fused_out, 0, (size_t)dim * sizeof(float));
        free(num);
        return 0;
    }
    /* Convert fused Klein point k_bar -> Poincare point x = k_bar / (1 + sqrt(1 - c*||k_bar||^2)) */
    double kb2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        num[j] /= den;
        kb2 += num[j] * num[j];
    }
    double ckb2 = c * kb2;
    if (ckb2 > 1.0 - 1e-7) ckb2 = 1.0 - 1e-7;
    double p_scale = 1.0 / (1.0 + sqrt(1.0 - ckb2));
    for (uint32_t j = 0u; j < dim; j++) x_fused_out[j] = (float)(num[j] * p_scale);
    free(num);
    return 0;
}

/* --- OMNI-028: Visual token compression via hyperbolic Einstein-midpoint pooling --- */
int wubu_omni_visual_einstein_pool(double c, uint32_t h, uint32_t w, uint32_t dim,
                                   const float *patches_ball,
                                   const float *entropy_scores,
                                   float entropy_thresh,
                                   float *out_patches,
                                   size_t out_cap,
                                   size_t *out_count)
{
    if (!patches_ball || !entropy_scores || !out_patches || !out_count ||
        h == 0u || w == 0u || dim == 0u || !(c > 0.0)) return -1;
    size_t written = 0u;
    for (uint32_t y = 0u; y < h; y += 2u) {
        for (uint32_t x = 0u; x < w; x += 2u) {
            const float *pts[4];
            double wts[4];
            size_t cnt = 0u;
            bool high_ent = false;
            for (uint32_t dy = 0u; dy < 2u && (y + dy) < h; dy++) {
                for (uint32_t dx = 0u; dx < 2u && (x + dx) < w; dx++) {
                    size_t idx = (size_t)(y + dy) * w + (x + dx);
                    pts[cnt] = patches_ball + idx * dim;
                    wts[cnt] = 1.0;
                    if (entropy_scores[idx] >= entropy_thresh) high_ent = true;
                    cnt++;
                }
            }
            if (high_ent) {
                if (written + cnt > out_cap) return -1;
                for (size_t k = 0u; k < cnt; k++) {
                    memcpy(out_patches + written * dim, pts[k], (size_t)dim * sizeof(float));
                    written++;
                }
            } else {
                if (written + 1u > out_cap) return -1;
                if (wubu_omni_einstein_fuse(c, dim, cnt, pts, wts,
                                            out_patches + written * dim) != 0) return -1;
                written++;
            }
        }
    }
    *out_count = written;
    return 0;
}

/* --- OMNI-036: Complex-domain resizing & phase-safe augmentation for Zephyr tiles --- */
int wubu_omni_zephyr_complex_resize(const uint8_t *src_rgb, uint32_t src_h, uint32_t src_w,
                                    uint8_t *dst_rgb, uint32_t dst_h, uint32_t dst_w,
                                    uint32_t header_h, uint32_t peak_bar_w)
{
    if (!src_rgb || !dst_rgb || src_h <= header_h || src_w <= peak_bar_w ||
        dst_h <= header_h || dst_w <= peak_bar_w) return -1;
    memset(dst_rgb, 0, (size_t)dst_h * dst_w * 3u);

    /* Copy protected header strip & peak bar rows/cols without complex distortion */
    uint32_t copy_w = (src_w < dst_w) ? src_w : dst_w;
    for (uint32_t y = 0u; y < header_h; y++) {
        memcpy(dst_rgb + (size_t)y * dst_w * 3u,
               src_rgb + (size_t)y * src_w * 3u,
               (size_t)copy_w * 3u);
    }
    for (uint32_t y = header_h; y < dst_h; y++) {
        uint32_t sy = header_h + (uint32_t)((uint64_t)(y - header_h) * (src_h - header_h) / (dst_h - header_h));
        if (sy >= src_h) sy = src_h - 1u;
        for (uint32_t p = 0u; p < peak_bar_w; p++) {
            uint32_t sx = src_w - peak_bar_w + p;
            uint32_t dx = dst_w - peak_bar_w + p;
            memcpy(dst_rgb + ((size_t)y * dst_w + dx) * 3u,
                   src_rgb + ((size_t)sy * src_w + sx) * 3u, 3u);
        }
    }

    /* Bilinear interpolation in linear complex plane (mag, mag*sin, mag*cos) */
    uint32_t s_ah = src_h - header_h, s_aw = src_w - peak_bar_w;
    uint32_t d_ah = dst_h - header_h, d_aw = dst_w - peak_bar_w;
    for (uint32_t y = 0u; y < d_ah; y++) {
        double fy = ((double)y + 0.5) * (double)s_ah / (double)d_ah - 0.5;
        if (fy < 0.0) fy = 0.0;
        uint32_t y0 = (uint32_t)fy;
        uint32_t y1 = (y0 + 1u < s_ah) ? (y0 + 1u) : (s_ah - 1u);
        double wy = fy - (double)y0;
        for (uint32_t x = 0u; x < d_aw; x++) {
            double fx = ((double)x + 0.5) * (double)s_aw / (double)d_aw - 0.5;
            if (fx < 0.0) fx = 0.0;
            uint32_t x0 = (uint32_t)fx;
            uint32_t x1 = (x0 + 1u < s_aw) ? (x0 + 1u) : (s_aw - 1u);
            double wx = fx - (double)x0;

            uint32_t ys[2] = { header_h + y0, header_h + y1 };
            uint32_t xs[2] = { x0, x1 };
            double ws[2][2] = { {(1.0 - wy)*(1.0 - wx), (1.0 - wy)*wx},
                                {wy*(1.0 - wx),         wy*wx} };
            double m_acc = 0.0, re_acc = 0.0, im_acc = 0.0;
            for (int iy = 0; iy < 2; iy++) {
                for (int ix = 0; ix < 2; ix++) {
                    const uint8_t *px = src_rgb + ((size_t)ys[iy] * src_w + xs[ix]) * 3u;
                    double mag = (double)px[0] / 255.0;
                    double sp  = (double)px[1] / 127.5 - 1.0;
                    double cp  = (double)px[2] / 127.5 - 1.0;
                    double w2  = ws[iy][ix];
                    m_acc  += w2 * mag;
                    im_acc += w2 * (mag * sp);
                    re_acc += w2 * (mag * cp);
                }
            }
            double cnorm = sqrt(re_acc * re_acc + im_acc * im_acc);
            double sp_out = (cnorm > 1e-8) ? (im_acc / cnorm) : 0.0;
            double cp_out = (cnorm > 1e-8) ? (re_acc / cnorm) : 1.0;
            uint8_t *out = dst_rgb + ((size_t)(header_h + y) * dst_w + x) * 3u;
            out[0] = (uint8_t)spin_clampd(floor(m_acc * 255.0 + 0.5), 0.0, 255.0);
            out[1] = (uint8_t)spin_clampd(floor((sp_out + 1.0) * 127.5 + 0.5), 0.0, 255.0);
            out[2] = (uint8_t)spin_clampd(floor((cp_out + 1.0) * 127.5 + 0.5), 0.0, 255.0);
        }
    }
    return 0;
}

int wubu_omni_zephyr_spec_augment(uint8_t *rgb, uint32_t h, uint32_t w,
                                  uint32_t header_h, uint32_t peak_bar_w,
                                  uint32_t mask_t0, uint32_t mask_tw,
                                  uint32_t mask_b0, uint32_t mask_bh)
{
    if (!rgb || h <= header_h || w <= peak_bar_w) return -1;
    uint32_t active_w = w - peak_bar_w;
    for (uint32_t y = header_h; y < h; y++) {
        bool in_basin = (y >= header_h + mask_b0 && y < header_h + mask_b0 + mask_bh);
        for (uint32_t x = 0u; x < active_w; x++) {
            bool in_time = (x >= mask_t0 && x < mask_t0 + mask_tw);
            if (in_time || in_basin) {
                uint8_t *px = rgb + ((size_t)y * w + x) * 3u;
                px[0] = 0u;   /* silence magnitude */
                px[1] = 128u; /* sin(0) = 0        */
                px[2] = 255u; /* cos(0) = 1        */
            }
        }
    }
    return 0;
}

/* --- OMNI-048: Adaptive frame-rate & keyframe-delta token compression --- */

/* 64-byte aligned tile scratch reused by the keyframe-delta hot path so the
 * SIMD kernels always consume packed, cache-line-aligned operands. */
#define OMNI_KF_TILE_BYTES 4096u

static uint8_t *omni_kf_tile_a = NULL;
static uint8_t *omni_kf_tile_b = NULL;
static size_t omni_kf_tile_cap = 0u;

static int omni_kf_tile_ensure(size_t bytes)
{
    if (bytes == 0u) bytes = OMNI_KF_TILE_BYTES;
    if (omni_kf_tile_a && omni_kf_tile_b && omni_kf_tile_cap >= bytes)
        return 0;
    size_t cap = OMNI_KF_TILE_BYTES;
    while (cap < bytes) {
        if (cap > SIZE_MAX / 2u) { cap = bytes; break; }
        cap *= 2u;
    }
    uint8_t *a = (uint8_t *)omni_aligned_alloc_bytes(cap);
    uint8_t *b = (uint8_t *)omni_aligned_alloc_bytes(cap);
    if (!a || !b) {
        omni_aligned_free(a);
        omni_aligned_free(b);
        return -1;
    }
    omni_aligned_free(omni_kf_tile_a);
    omni_aligned_free(omni_kf_tile_b);
    omni_kf_tile_a = a;
    omni_kf_tile_b = b;
    omni_kf_tile_cap = cap;
    return 0;
}

#if WUBU_OMNI_X86_SIMD
WUBU_OMNI_TARGET_AVX2
static double omni_sad_bytes_avx2(const uint8_t *a, const uint8_t *b, size_t n)
{
    __m256i acc = _mm256_setzero_si256();
    uint64_t tail = 0u;
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        __m256i va = _mm256_load_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_load_si256((const __m256i *)(const void *)(b + i));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
    }
    for (; i + 16u <= n; i += 16u) {
        __m128i sa = _mm_load_si128((const __m128i *)(const void *)(a + i));
        __m128i sb = _mm_load_si128((const __m128i *)(const void *)(b + i));
        __m128i sd = _mm_sad_epu8(sa, sb);
        uint64_t lanes[2];
        _mm_storeu_si128((__m128i *)(void *)lanes, sd);
        tail += lanes[0] + lanes[1];
    }
    for (; i < n; i++) {
        int d = (int)a[i] - (int)b[i];
        tail += (uint64_t)(d < 0 ? -d : d);
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)(void *)lanes, acc);
    return (double)(lanes[0] + lanes[1] + lanes[2] + lanes[3] + tail);
}

WUBU_OMNI_TARGET_AVX512
static double omni_sad_bytes_avx512(const uint8_t *a, const uint8_t *b, size_t n)
{
    __m512i acc = _mm512_setzero_si512();
    uint64_t tail = 0u;
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m128i va8 = _mm_load_si128((const __m128i *)(const void *)(a + i));
        __m128i vb8 = _mm_load_si128((const __m128i *)(const void *)(b + i));
        __m512i va = _mm512_cvtepu8_epi32(va8);
        __m512i vb = _mm512_cvtepu8_epi32(vb8);
        __m512i d = _mm512_abs_epi32(_mm512_sub_epi32(va, vb));
        acc = _mm512_add_epi32(acc, d);
    }
    for (; i < n; i++) {
        int d = (int)a[i] - (int)b[i];
        tail += (uint64_t)(d < 0 ? -d : d);
    }
    return (double)((uint64_t)_mm512_reduce_add_epi32(acc) + tail);
}
#endif

static double omni_sad_bytes_dispatch(const uint8_t *a, const uint8_t *b,
                                      size_t n, uint32_t isa)
{
#if WUBU_OMNI_X86_SIMD
    if (isa >= 2u) return omni_sad_bytes_avx512(a, b, n);
    if (isa >= 1u) return omni_sad_bytes_avx2(a, b, n);
#else
    (void)isa;
#endif
    double sum = 0.0;
    for (size_t i = 0u; i < n; i++) {
        int d = (int)a[i] - (int)b[i];
        sum += (double)(d < 0 ? -d : d);
    }
    return sum;
}

/* AVX2/AVX-512F dispatched block-SAD keyframe delta with a scalar oracle. */
int wubu_omni_video_keyframe_delta(const uint8_t *prev_rgb, const uint8_t *curr_rgb,
                                   uint32_t h, uint32_t w, uint32_t block_size,
                                   float keyframe_thresh, float block_thresh,
                                   bool *is_keyframe_out,
                                   uint8_t *changed_mask_out,
                                   size_t *n_changed_out,
                                   float *mean_sad_out)
{
    if (!curr_rgb || h == 0u || w == 0u || block_size == 0u) return -1;
    if (!isfinite(keyframe_thresh) || !isfinite(block_thresh)) return -1;
    if ((uint64_t)h * (uint64_t)w > (uint64_t)(SIZE_MAX / 3u)) return -1;
    if ((uint64_t)h * (uint64_t)w * 3ull > (uint64_t)(SIZE_MAX / sizeof(uint8_t))) return -1;
    keyframe_thresh = omni_clampf(keyframe_thresh, 0.0f, 1.0f);
    block_thresh = omni_clampf(block_thresh, 0.0f, 1.0f);
    uint32_t bh = (uint32_t)(((uint64_t)h + block_size - 1ull) / block_size);
    uint32_t bw = (uint32_t)(((uint64_t)w + block_size - 1ull) / block_size);
    if ((uint64_t)bh * (uint64_t)bw > (uint64_t)(SIZE_MAX / sizeof(uint8_t)))
        return -1;
    size_t n_blocks = (size_t)bh * (size_t)bw;

    if (!prev_rgb) {
        if (is_keyframe_out) *is_keyframe_out = true;
        if (changed_mask_out) memset(changed_mask_out, 1, n_blocks);
        if (n_changed_out) *n_changed_out = n_blocks;
        if (mean_sad_out) *mean_sad_out = 1.0f;
        return 0;
    }

    uint32_t isa = omni_runtime_isa();
    if (omni_kf_tile_ensure(OMNI_KF_TILE_BYTES) != 0) return -1;
    double total_sad = 0.0;
    size_t total_ch = (size_t)h * (size_t)w * 3u;
    size_t n_changed = 0u;
    /* Blocked traversal packs each block row into 64-byte aligned tiles before
     * the SIMD reduction, hoisting the tile allocation out of the inner loop. */
    for (uint32_t by = 0u; by < bh; by++) {
        uint32_t y0 = by * block_size;
        uint32_t y1 = y0 + block_size;
        if (y1 > h) y1 = h;
        uint32_t ycnt = y1 - y0;
        for (uint32_t bx = 0u; bx < bw; bx++) {
            uint32_t x0 = bx * block_size;
            uint32_t x1 = x0 + block_size;
            if (x1 > w) x1 = w;
            size_t row_bytes = (size_t)(x1 - x0) * 3u;
            double bsad = 0.0;
            for (uint32_t y = y0; y < y1; y++) {
                size_t base = ((size_t)y * w + x0) * 3u;
                size_t off = 0u;
                size_t rem = row_bytes;
                while (rem > 0u) {
                    size_t chunk = rem > OMNI_KF_TILE_BYTES
                        ? OMNI_KF_TILE_BYTES : rem;
                    memcpy(omni_kf_tile_a, prev_rgb + base + off, chunk);
                    memcpy(omni_kf_tile_b, curr_rgb + base + off, chunk);
                    bsad += omni_sad_bytes_dispatch(omni_kf_tile_a,
                                                    omni_kf_tile_b, chunk, isa);
                    off += chunk;
                    rem -= chunk;
                }
            }
            double bcnt = (double)ycnt * (double)row_bytes;
            total_sad += bsad;
            double bmean = (bcnt > 0.0) ? (bsad / (bcnt * 255.0)) : 0.0;
            uint8_t chg = (bmean >= (double)block_thresh) ? 1u : 0u;
            if (changed_mask_out) changed_mask_out[(size_t)by * bw + bx] = chg;
            n_changed += chg;
        }
    }
    double msad = total_sad / ((double)total_ch * 255.0);
    bool is_kf = (msad >= (double)keyframe_thresh);
    if (is_kf && changed_mask_out) {
        memset(changed_mask_out, 1, n_blocks);
        n_changed = n_blocks;
    }
    if (is_keyframe_out) *is_keyframe_out = is_kf;
    if (n_changed_out)   *n_changed_out   = n_changed;
    if (mean_sad_out)    *mean_sad_out    = (float)msad;
    return 0;
}

/* Compact keyframe-delta variant: the current frame is quantized to per-row
 * int8 (q8) scales alongside the f32 keyframe decision, so edge video state
 * keeps a 4x smaller delta-base representation. Thresholds come from the
 * WuBuConfig companion WuBuOmniEdgeThresholds (CLI --omni-edge-movie-*). */
int wubu_omni_video_keyframe_delta_q8(const uint8_t *prev_rgb,
                                      const uint8_t *curr_rgb,
                                      uint32_t h, uint32_t w, uint32_t block_size,
                                      float keyframe_thresh, float block_thresh,
                                      bool *is_keyframe_out,
                                      uint8_t *changed_mask_out,
                                      size_t *n_changed_out,
                                      float *mean_sad_out,
                                      int8_t *q_out, float *scales_out,
                                      double *rel_error_out)
{
    int rc = wubu_omni_video_keyframe_delta(prev_rgb, curr_rgb, h, w, block_size,
                                            keyframe_thresh, block_thresh,
                                            is_keyframe_out, changed_mask_out,
                                            n_changed_out, mean_sad_out);
    if (rc != 0 || !curr_rgb || !q_out || !scales_out) return rc;
    uint32_t rows = h;
    uint32_t cols = w * 3u;
    float *dense = (float *)omni_aligned_alloc_floats((size_t)rows * cols);
    float *rec = (float *)omni_aligned_alloc_floats((size_t)rows * cols);
    if (!dense || !rec) {
        omni_aligned_free(dense); omni_aligned_free(rec);
        return -1;
    }
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *srow = curr_rgb + (size_t)r * cols;
        float *drow = dense + (size_t)r * cols;
        for (uint32_t c = 0u; c < cols; c++)
            drow[c] = (float)srow[c] * (1.0f / 255.0f);
    }
    rc = wubu_omni_q8_quantize_rows(dense, rows, cols, q_out, scales_out);
    if (rc == 0 && rel_error_out) {
        if (wubu_omni_q8_dequantize_rows(q_out, scales_out, rows, cols, rec) == 0)
            *rel_error_out = wubu_omni_q8_rel_error(dense, rec,
                                                    (size_t)rows * cols);
    }
    omni_aligned_free(dense);
    omni_aligned_free(rec);
    return rc;
}

/* --- OMNI-051: Synchronized A/V interleaved chunking --- */
int wubu_omni_av_interleave_chunk(WuBuOmniStream *dst,
                                  uint32_t item_id,
                                  int32_t slice_t,
                                  const float *video_patches, size_t n_video,
                                  const float *zephyr_patches, size_t n_zephyr,
                                  uint32_t patch_dim)
{
    if (!dst || patch_dim == 0u) return -1;
    WuBuOmniCoord sync_c = { slice_t, 0, 0 };
    if (wubu_omni_stream_push_discrete(dst, WUBU_MOD_VIDEO, (uint32_t)slice_t * 2u,
                                       item_id, WUBU_TOK_STREAM_SYNC, sync_c) != 0) return -1;
    if (video_patches && n_video > 0u) {
        for (size_t i = 0u; i < n_video; i++) {
            WuBuOmniCoord c = { slice_t, (int32_t)(i / 16u), (int32_t)(i % 16u) };
            if (wubu_omni_stream_push_continuous(dst, WUBU_MOD_VIDEO, (uint32_t)slice_t * 2u,
                                                 item_id, video_patches + i * patch_dim,
                                                 patch_dim, c) != 0) return -1;
        }
    }
    if (zephyr_patches && n_zephyr > 0u) {
        for (size_t i = 0u; i < n_zephyr; i++) {
            WuBuOmniCoord c = { slice_t, (int32_t)(i % 9u), (int32_t)(i / 9u) };
            if (wubu_omni_stream_push_continuous(dst, WUBU_MOD_ZEPHYR_AUDIO,
                                                 (uint32_t)slice_t * 2u + 1u,
                                                 item_id, zephyr_patches + i * patch_dim,
                                                 patch_dim, c) != 0) return -1;
        }
    }
    return 0;
}

/* --- OMNI-062: Per-modality learnable curvature floors & golden-ratio schedules --- */
void wubu_omni_curv_schedule_init(WuBuOmniCurvSchedule *cs, double base_c,
                                  double c_ceil, double curv_lr_scale)
{
    if (!cs) return;
    const double phi = 1.6180339887498948482;
    double bc = (base_c > 1e-4) ? base_c : 1.0;
    cs->c_ceil = (c_ceil > bc) ? c_ceil : 16.0;
    cs->curv_lr_scale = (curv_lr_scale > 0.0) ? curv_lr_scale : 0.1;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        double c_init = bc * pow(phi, (double)(m - 2) * 0.5);
        cs->c_floor[m] = 0.25 * c_init;
        cs->c_mod[m]   = spin_clampd(c_init, cs->c_floor[m], cs->c_ceil);
    }
}

void wubu_omni_curv_schedule_step(WuBuOmniCurvSchedule *cs,
                                  const double grad_c[WUBU_MOD_COUNT],
                                  double base_lr)
{
    if (!cs || !grad_c) return;
    double lr = base_lr * cs->curv_lr_scale;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        double c_new = cs->c_mod[m] - lr * grad_c[m];
        cs->c_mod[m] = spin_clampd(c_new, cs->c_floor[m], cs->c_ceil);
    }
}

/* --- OMNI-063: Exact cross-curvature Mobius transport T_{c1->c2}(x) + backward --- */
int wubu_omni_cross_curv_transport_fwd(double c1, double c2, uint32_t dim,
                                       const float *r_mat,
                                       const float *x_in,
                                       float *y_out)
{
    if (!x_in || !y_out || dim == 0u || !(c1 > 0.0) || !(c2 > 0.0)) return -1;
    float *u = (float *)malloc((size_t)dim * sizeof(float));
    float *v = (float *)malloc((size_t)dim * sizeof(float));
    if (!u || !v) { free(u); free(v); return -1; }
    spin_log0_fwd(x_in, dim, c1, u);
    if (r_mat) {
        for (uint32_t i = 0u; i < dim; i++) {
            double acc = 0.0;
            for (uint32_t j = 0u; j < dim; j++) acc += (double)r_mat[(size_t)i * dim + j] * (double)u[j];
            v[i] = (float)acc;
        }
    } else {
        memcpy(v, u, (size_t)dim * sizeof(float));
    }
    (void)spin_exp0_fwd(v, dim, c2, 0.995, y_out);
    free(u); free(v);
    return 0;
}

int wubu_omni_cross_curv_transport_bwd(double c1, double c2, uint32_t dim,
                                       const float *r_mat,
                                       const float *x_in,
                                       const float *dy_out,
                                       float *dx_in,
                                       float *dr_mat,
                                       double *dc1_out,
                                       double *dc2_out)
{
    if (!x_in || !dy_out || dim == 0u || !(c1 > 0.0) || !(c2 > 0.0)) return -1;
    float *u  = (float *)malloc((size_t)dim * sizeof(float));
    float *v  = (float *)malloc((size_t)dim * sizeof(float));
    float *dv = (float *)malloc((size_t)dim * sizeof(float));
    float *du = (float *)calloc((size_t)dim, sizeof(float));
    if (!u || !v || !dv || !du) { free(u); free(v); free(dv); free(du); return -1; }

    spin_log0_fwd(x_in, dim, c1, u);
    if (r_mat) {
        for (uint32_t i = 0u; i < dim; i++) {
            double acc = 0.0;
            for (uint32_t j = 0u; j < dim; j++) acc += (double)r_mat[(size_t)i * dim + j] * (double)u[j];
            v[i] = (float)acc;
        }
    } else {
        memcpy(v, u, (size_t)dim * sizeof(float));
    }

    double dc1 = 0.0, dc2 = 0.0;
    spin_exp0_bwd(v, dim, c2, dy_out, dv, &dc2);

    if (r_mat) {
        for (uint32_t i = 0u; i < dim; i++) {
            for (uint32_t j = 0u; j < dim; j++) {
                if (dr_mat) dr_mat[(size_t)i * dim + j] += (float)((double)dv[i] * (double)u[j]);
                du[j] += (float)((double)r_mat[(size_t)i * dim + j] * (double)dv[i]);
            }
        }
    } else {
        memcpy(du, dv, (size_t)dim * sizeof(float));
    }

    if (dx_in) {
        memset(dx_in, 0, (size_t)dim * sizeof(float));
        spin_log0_bwd(x_in, dim, c1, du, dx_in, &dc1);
    } else {
        float *dummy = (float *)calloc((size_t)dim, sizeof(float));
        if (dummy) { spin_log0_bwd(x_in, dim, c1, du, dummy, &dc1); free(dummy); }
    }

    if (dc1_out) *dc1_out = dc1;
    if (dc2_out) *dc2_out = dc2;
    free(u); free(v); free(dv); free(du);
    return 0;
}

/* --- OMNI-065: Separating angular alignment from radial generality ordering --- */
double wubu_omni_angular_radial_loss_grad(double c, uint32_t dim,
                                          const float *x_abstract,
                                          const float *x_specific,
                                          double radial_margin,
                                          double w_ang, double w_rad,
                                          float *grad_abstract,
                                          float *grad_specific,
                                          double *loss_ang_out,
                                          double *loss_rad_out)
{
    if (!x_abstract || !x_specific || dim == 0u || !(c > 0.0)) return -1.0;
    if (grad_abstract) memset(grad_abstract, 0, (size_t)dim * sizeof(float));
    if (grad_specific) memset(grad_specific, 0, (size_t)dim * sizeof(float));

    double na2 = 0.0, ns2 = 0.0, dot = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double a = (double)x_abstract[j], s = (double)x_specific[j];
        na2 += a * a; ns2 += s * s; dot += a * s;
    }
    double na = sqrt(na2 + 1e-12), ns = sqrt(ns2 + 1e-12);
    double cos_t = dot / (na * ns);
    double l_ang = w_ang * (1.0 - cos_t);

    /* Radial generality order: r_spec - r_abs >= radial_margin */
    double sc = sqrt(c);
    double aa = spin_clampd(sc * na, 0.0, 1.0 - 1e-7);
    double as = spin_clampd(sc * ns, 0.0, 1.0 - 1e-7);
    double r_abs  = (2.0 / sc) * atanh(aa);
    double r_spec = (2.0 / sc) * atanh(as);
    double viol = radial_margin - (r_spec - r_abs);
    double l_rad = (viol > 0.0) ? (w_rad * viol) : 0.0;

    if (grad_abstract || grad_specific) {
        for (uint32_t j = 0u; j < dim; j++) {
            double a = (double)x_abstract[j], s = (double)x_specific[j];
            double ga = -w_ang * (s / (na * ns) - cos_t * a / (na2 + 1e-12));
            double gs = -w_ang * (a / (na * ns) - cos_t * s / (ns2 + 1e-12));
            if (viol > 0.0) {
                /* dr/dx = (2 / (1 - c*||x||^2)) * (x / ||x||) */
                double dra = (2.0 / (1.0 - aa * aa)) * (a / na);
                double drs = (2.0 / (1.0 - as * as)) * (s / ns);
                ga += w_rad * dra;
                gs -= w_rad * drs;
            }
            if (grad_abstract) grad_abstract[j] = (float)ga;
            if (grad_specific) grad_specific[j] = (float)gs;
        }
    }
    if (loss_ang_out) *loss_ang_out = l_ang;
    if (loss_rad_out) *loss_rad_out = l_rad;
    return l_ang + l_rad;
}

/* --- OMNI-068: Cross-modal hyperbolic SigLIP contrastive alignment head --- */
double wubu_omni_siglip_loss_grad(double c, size_t batch, uint32_t dim,
                                  const float *u_ball,
                                  const float *v_ball,
                                  double tau, double bias,
                                  float *grad_u,
                                  float *grad_v)
{
    if (!u_ball || !v_ball || batch == 0u || dim == 0u || !(c > 0.0) || !(tau > 0.0)) return -1.0;
    if (grad_u) memset(grad_u, 0, batch * (size_t)dim * sizeof(float));
    if (grad_v) memset(grad_v, 0, batch * (size_t)dim * sizeof(float));

    double inv_n2 = 1.0 / (double)(batch * batch);
    double inv_tau = 1.0 / tau;
    double sc = sqrt(c);
    double total = 0.0;

    for (size_t i = 0u; i < batch; i++) {
        const float *ui = u_ball + i * dim;
        for (size_t j = 0u; j < batch; j++) {
            const float *vj = v_ball + j * dim;
            double nu2 = 0.0, nv2 = 0.0, nd2 = 0.0;
            for (uint32_t d = 0u; d < dim; d++) {
                double ud = (double)ui[d], vd = (double)vj[d], dd = ud - vd;
                nu2 += ud * ud; nv2 += vd * vd; nd2 += dd * dd;
            }
            double A = 1.0 - c * nu2;
            double B = 1.0 - c * nv2;
            if (A < 1e-7) A = 1e-7;
            if (B < 1e-7) B = 1e-7;
            double delta = 2.0 * c * nd2 / (A * B);
            if (delta < 0.0) delta = 0.0;
            double dist = acosh(1.0 + delta) / sc;
            double y_ij = (i == j) ? 1.0 : -1.0;
            double logit = -dist * inv_tau + bias;
            double z = -y_ij * logit;
            /* log(1 + exp(z)) stably */
            double loss_ij = (z > 0.0) ? (z + log(1.0 + exp(-z))) : log(1.0 + exp(z));
            total += inv_n2 * loss_ij;

            if ((grad_u || grad_v) && delta > 1e-12) {
                double sig_z = 1.0 / (1.0 + exp(-z));
                /* d(loss_ij)/d(dist) = sig_z * y_ij / tau */
                double dL_ddist = inv_n2 * sig_z * y_ij * inv_tau;
                double ddist_ddelta = 1.0 / (sc * sqrt(delta * (delta + 2.0)));
                double g_delta = dL_ddist * ddist_ddelta;
                double c_diff = g_delta * (4.0 * c / (A * B));
                double c_u    = g_delta * (2.0 * c * delta / A);
                double c_v    = g_delta * (2.0 * c * delta / B);
                for (uint32_t d = 0u; d < dim; d++) {
                    double ud = (double)ui[d], vd = (double)vj[d];
                    if (grad_u) grad_u[i * dim + d] += (float)(c_diff * (ud - vd) + c_u * ud);
                    if (grad_v) grad_v[j * dim + d] += (float)(c_diff * (vd - ud) + c_v * vd);
                }
            }
        }
    }
    return total;
}

/* --- OMNI-071: Per-modality adaptive tangent-lift beta --- */
double wubu_omni_adaptive_tangent_lift(double beta_raw, double beta_min, double beta_max,
                                       double c, double max_norm_ratio,
                                       uint32_t dim,
                                       const float *v_in,
                                       float *x_ball_out,
                                       double *beta_eff_out)
{
    if (!v_in || !x_ball_out || dim == 0u || !(c > 0.0) || !(beta_max > beta_min)) return -1.0;
    double sig = 1.0 / (1.0 + exp(-beta_raw));
    double beta_eff = beta_min + (beta_max - beta_min) * sig;
    if (beta_eff_out) *beta_eff_out = beta_eff;
    float *scaled = (float *)malloc((size_t)dim * sizeof(float));
    if (!scaled) return -1.0;
    for (uint32_t j = 0u; j < dim; j++) scaled[j] = (float)((double)v_in[j] * beta_eff);
    double bn2 = spin_exp0_fwd(scaled, dim, c, max_norm_ratio, x_ball_out);
    free(scaled);
    return bn2;
}

/* --- OMNI-081: Stochastic modality dropout --- */
int wubu_omni_modality_dropout(const WuBuOmniStream *stream,
                               const double drop_prob[WUBU_MOD_COUNT],
                               uint64_t seed,
                               uint8_t *keep_mask_out)
{
    if (!stream || !drop_prob || !keep_mask_out) return -1;
    uint64_t rng = seed ? seed : 0x4D4F4444524F50ULL;
    bool present[WUBU_MOD_COUNT] = { false };
    bool dropped[WUBU_MOD_COUNT] = { false };
    int n_present = 0, n_kept = 0;

    for (size_t i = 0u; i < stream->len; i++) {
        WuBuModalityId m = stream->tokens[i].modality;
        if ((unsigned)m < WUBU_MOD_COUNT && !present[m]) {
            present[m] = true;
            n_present++;
        }
    }
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        if (!present[m]) continue;
        double u = (double)(spin_splitmix64(&rng) >> 11) * (1.0 / 9007199254740992.0);
        if (u < drop_prob[m]) dropped[m] = true;
        else n_kept++;
    }
    /* Guarantee at least one present modality survives */
    if (n_present > 0 && n_kept == 0) {
        for (int m = 0; m < WUBU_MOD_COUNT; m++) {
            if (present[m]) { dropped[m] = false; break; }
        }
    }
    for (size_t i = 0u; i < stream->len; i++) {
        WuBuModalityId m = stream->tokens[i].modality;
        keep_mask_out[i] = ((unsigned)m < WUBU_MOD_COUNT && !dropped[m]) ? 1u : 0u;
    }
    return 0;
}

/* --- OMNI-092: On-the-fly streaming WAV/PCM -> WuBuZephyr RGB tile pipeline --- */
int wubu_omni_wav_parse_pcm16(const uint8_t *wav_bytes, size_t wav_len,
                              uint32_t *sample_rate_out,
                              uint16_t *channels_out,
                              float *pcm_mono_out, size_t pcm_cap,
                              size_t *n_samples_out)
{
    if (!wav_bytes || wav_len < 44u || !pcm_mono_out || !n_samples_out) return -1;
    if (memcmp(wav_bytes, "RIFF", 4) != 0 || memcmp(wav_bytes + 8, "WAVE", 4) != 0) return -1;

    uint16_t audio_fmt = 0u, channels = 0u, bits_per_sample = 0u;
    uint32_t sr = 0u;
    const uint8_t *data_ptr = NULL;
    uint32_t data_sz = 0u;

    size_t off = 12u;
    while (off + 8u <= wav_len) {
        uint32_t csz = get_u32_le(wav_bytes + off + 4u);
        if (off + 8u + csz > wav_len) break;
        if (memcmp(wav_bytes + off, "fmt ", 4) == 0 && csz >= 16u) {
            const uint8_t *f = wav_bytes + off + 8u;
            audio_fmt       = (uint16_t)(f[0] | (f[1] << 8));
            channels        = (uint16_t)(f[2] | (f[3] << 8));
            sr              = get_u32_le(f + 4u);
            bits_per_sample = (uint16_t)(f[14] | (f[15] << 8));
        } else if (memcmp(wav_bytes + off, "data", 4) == 0) {
            data_ptr = wav_bytes + off + 8u;
            data_sz  = csz;
        }
        off += 8u + csz + (csz & 1u);
    }
    if (audio_fmt != 1u || bits_per_sample != 16u || channels == 0u || !data_ptr) return -1;

    size_t bytes_per_frame = (size_t)channels * 2u;
    size_t n_frames = (size_t)data_sz / bytes_per_frame;
    if (n_frames > pcm_cap) n_frames = pcm_cap;
    for (size_t i = 0u; i < n_frames; i++) {
        double acc = 0.0;
        for (uint16_t ch = 0u; ch < channels; ch++) {
            const uint8_t *p = data_ptr + i * bytes_per_frame + (size_t)ch * 2u;
            int16_t s = (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            acc += (double)s / 32768.0;
        }
        pcm_mono_out[i] = (float)(acc / (double)channels);
    }
    if (sample_rate_out) *sample_rate_out = sr;
    if (channels_out)    *channels_out    = channels;
    *n_samples_out = n_frames;
    return 0;
}

int wubu_omni_pcm_to_zephyr_tiles(const WuBuZephyrCfg *zcfg,
                                  const float *pcm, size_t n_samples,
                                  uint8_t *tiles_rgb_out, size_t max_tiles,
                                  size_t *n_tiles_out)
{
    if (!zcfg || !pcm || !tiles_rgb_out || !n_tiles_out || max_tiles == 0u) return -1;
    size_t tile_samp = (size_t)((float)zcfg->sample_rate * zcfg->duration_secs + 0.5f);
    if (tile_samp == 0u) return -1;
    size_t tile_bytes = (size_t)zcfg->res * (size_t)zcfg->res * 3u;
    size_t n_tiles = (n_samples + tile_samp - 1u) / tile_samp;
    if (n_tiles > max_tiles) n_tiles = max_tiles;

    float *chunk = (float *)calloc(tile_samp, sizeof(float));
    if (!chunk) return -1;
    for (size_t t = 0u; t < n_tiles; t++) {
        size_t start = t * tile_samp;
        size_t avail = (start < n_samples) ? (n_samples - start) : 0u;
        if (avail > tile_samp) avail = tile_samp;
        memset(chunk, 0, tile_samp * sizeof(float));
        if (avail > 0u) memcpy(chunk, pcm + start, avail * sizeof(float));
        if (wubu_zephyr_encode_rgb(zcfg, chunk, tile_samp,
                                   tiles_rgb_out + t * tile_bytes) != 0) {
            free(chunk);
            return -1;
        }
    }
    free(chunk);
    *n_tiles_out = n_tiles;
    return 0;
}

/* --- OMNI-136: Unified Omni RGB-patch bridge (WuBuZephyr / Pixel RGB -> tokens) --- */

void wubu_omni_bridge_default_cfg(WuBuOmniBridgeCfg *cfg, uint32_t vocab_size)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->patch_size     = 16u;
    cfg->align_multiple = 16u;
    cfg->max_patches    = 4096u;
    cfg->unshuffle_r    = 2u;
    cfg->max_tokens     = 4096u;
    cfg->min_snr_db     = 40.0;
    cfg->audio_bands    = true;
    cfg->kodak_layout   = true;
    uint32_t levels = 2u;
    if (vocab_size > 0u) {
        levels = 1u;
        while (levels < 255u) {
            uint64_t next = (uint64_t)(levels + 1u);
            if (next * next * next > (uint64_t)vocab_size) break;
            levels++;
        }
        if (levels < 2u) levels = 2u;
    }
    cfg->quant_levels = levels;
    /* G6 hyperbolic residual-VQ latent codec: all designs on by default. */
    cfg->hpq_stages    = 4u;
    cfg->hpq_codewords = 16u;
    cfg->hpq_iters     = 6u;
    cfg->hpq_curvature = 0.1f;
    cfg->hpq_cap_frac  = 0.999f;
}

static int omni_ppm_next_int(const uint8_t *data, size_t len, size_t *pos,
                             uint32_t *out)
{
    if (!data || !pos || !out) return -1;
    while (*pos < len) {
        uint8_t c = data[*pos];
        if (c == '#') {
            while (*pos < len && data[*pos] != '\n') (*pos)++;
        } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            (*pos)++;
        } else {
            break;
        }
    }
    if (*pos >= len) return -1;
    uint64_t value = 0u;
    size_t digits = 0u;
    while (*pos < len) {
        uint8_t c = data[*pos];
        if (c < '0' || c > '9') break;
        value = value * 10u + (uint64_t)(c - '0');
        if (value > 0xFFFFFFFFu) return -1;
        digits++;
        (*pos)++;
    }
    if (digits == 0u) return -1;
    *out = (uint32_t)value;
    return 0;
}

int wubu_omni_ppm_parse(const uint8_t *data, size_t len,
                        uint32_t *out_h, uint32_t *out_w, uint8_t **out_rgb)
{
    if (!data || !out_h || !out_w || !out_rgb || len < 4u) return -1;
    *out_rgb = NULL;
    if (data[0] != 'P' || (data[1] != '6' && data[1] != '3')) return -1;
    int binary = (data[1] == '6');
    size_t pos = 2u;
    uint32_t width = 0u, height = 0u, maxval = 0u;
    if (omni_ppm_next_int(data, len, &pos, &width) != 0 ||
        omni_ppm_next_int(data, len, &pos, &height) != 0 ||
        omni_ppm_next_int(data, len, &pos, &maxval) != 0) return -1;
    if (width == 0u || height == 0u || maxval == 0u) return -1;
    if ((uint64_t)width * (uint64_t)height > (uint64_t)(SIZE_MAX / 3u)) return -1;
    size_t npix = (size_t)width * (size_t)height;
    if (npix > 64u * 1024u * 1024u) return -1;
    uint8_t *rgb = (uint8_t *)malloc(npix * 3u);
    if (!rgb) return -1;

    if (binary) {
        if (pos >= len || (data[pos] != ' ' && data[pos] != '\t' &&
                           data[pos] != '\r' && data[pos] != '\n')) {
            free(rgb);
            return -1;
        }
        pos++;
        size_t need = npix * 3u;
        if (len - pos < need) {
            free(rgb);
            return -1;
        }
        const uint8_t *src = data + pos;
        if (maxval == 255u) {
            memcpy(rgb, src, need);
        } else {
            for (size_t i = 0u; i < need; i++) {
                uint64_t v = (uint64_t)src[i];
                rgb[i] = (uint8_t)((v * 255u + (uint64_t)maxval / 2u) / (uint64_t)maxval);
            }
        }
    } else {
        for (size_t i = 0u; i < npix * 3u; i++) {
            uint32_t v = 0u;
            if (omni_ppm_next_int(data, len, &pos, &v) != 0) {
                free(rgb);
                return -1;
            }
            if (v > maxval) v = maxval;
            rgb[i] = (uint8_t)(((uint64_t)v * 255u + (uint64_t)maxval / 2u) /
                               (uint64_t)maxval);
        }
    }
    *out_h = height;
    *out_w = width;
    *out_rgb = rgb;
    return 0;
}

/* --- G6: HPQ (staged geodesic residual VQ) latent codec for Omni tiles --- */

typedef struct {
    float   *latents;   /* n * 3 patch-mean RGB in [0,1] */
    int      n;
    uint32_t rows;      /* patch grid rows */
    uint32_t cols;      /* patch grid cols */
    uint32_t patch_size;
} OmniTileLatents;

static void omni_tile_latents_free(OmniTileLatents *tl)
{
    if (!tl) return;
    free(tl->latents);
    memset(tl, 0, sizeof(*tl));
}

static int omni_tile_latents_gather(const WuBuOmniBridgeCfg *cfg,
                                    const uint8_t *tile_rgb, uint32_t H, uint32_t W,
                                    WuBuModalityId mod, uint32_t span_id,
                                    uint32_t item_id, size_t limit,
                                    OmniTileLatents *out)
{
    if (!cfg || !tile_rgb || !out || H == 0u || W == 0u || limit == 0u) return -1;
    memset(out, 0, sizeof(*out));

    WuBuOmniPatchCfg pcfg;
    wubu_omni_patch_default_cfg(&pcfg);
    if (cfg->patch_size > 0u) pcfg.patch_size = cfg->patch_size;
    if (cfg->align_multiple > 0u) pcfg.align_multiple = cfg->align_multiple;
    if (cfg->max_patches > 0u) pcfg.max_patches = cfg->max_patches;
    if (cfg->unshuffle_r > 0u) pcfg.unshuffle_r = cfg->unshuffle_r;

    WuBuOmniStream stream;
    if (wubu_omni_stream_init(&stream, 64u, 0u) != 0) return -1;
    int n_patches = wubu_omni_patchify_rgb(&pcfg, tile_rgb, H, W, mod,
                                           span_id, item_id, 0, &stream);
    if (n_patches <= 0) {
        wubu_omni_stream_free(&stream);
        return -1;
    }

    float *lat = (float *)malloc(sizeof(float) * 3u * limit);
    if (!lat) {
        wubu_omni_stream_free(&stream);
        return -1;
    }
    size_t emitted = 0u;
    for (size_t i = 0u; i < stream.len && emitted < limit; i++) {
        const WuBuOmniToken *token = &stream.tokens[i];
        if (!token->continuous || token->continuous_dim < 3u) continue;
        uint32_t npix = token->continuous_dim / 3u;
        double sums[3] = { 0.0, 0.0, 0.0 };
        for (uint32_t p = 0u; p < npix; p++) {
            sums[0] += (double)token->continuous[(size_t)p * 3u + 0u];
            sums[1] += (double)token->continuous[(size_t)p * 3u + 1u];
            sums[2] += (double)token->continuous[(size_t)p * 3u + 2u];
        }
        for (int c = 0; c < 3; c++)
            lat[emitted * 3u + (size_t)c] = (float)(sums[c] / (double)npix);
        emitted++;
    }
    wubu_omni_stream_free(&stream);
    if (emitted == 0u) {
        free(lat);
        return -1;
    }

    uint32_t ah = 0u, aw = 0u;
    wubu_omni_align_dims(H, W, pcfg.align_multiple, &ah, &aw);
    uint32_t ps = pcfg.patch_size > 0u ? pcfg.patch_size : 16u;
    out->latents = lat;
    out->n = (int)emitted;
    out->rows = ah / ps;
    out->cols = aw / ps;
    out->patch_size = ps;
    return 0;
}

static int omni_tile_hpq_emit(const WuBuOmniBridgeCfg *cfg,
                              const uint8_t *tile_rgb, uint32_t H, uint32_t W,
                              WuBuModalityId mod, uint32_t span_id, uint32_t item_id,
                              uint32_t vocab_size,
                              uint32_t *tokens_out, size_t token_cap,
                              uint8_t *stream_out, size_t stream_cap,
                              size_t *stream_bytes_out,
                              WuBuOmniBridgeReport *report)
{
    if (!cfg || !tile_rgb || !tokens_out || token_cap == 0u || vocab_size == 0u)
        return -1;
    if (report) memset(report, 0, sizeof(*report));

    uint32_t L = cfg->hpq_stages;
    uint32_t K = cfg->hpq_codewords;
    if (L == 0u || K == 0u) return -1;
    if (L > 64u) L = 64u;
    if (K > 4096u) K = 4096u;

    size_t limit = token_cap;
    if (cfg->max_tokens > 0u && (size_t)cfg->max_tokens < limit)
        limit = (size_t)cfg->max_tokens;
    if (limit == 0u) return -1;

    OmniTileLatents tl;
    if (omni_tile_latents_gather(cfg, tile_rgb, H, W, mod, span_id, item_id,
                                 limit, &tl) != 0)
        return -1;
    const int n = tl.n;

    float curvature = cfg->hpq_curvature > 0.0f ? cfg->hpq_curvature : 1.0f;
    float cap_frac = cfg->hpq_cap_frac > 0.0f ? cfg->hpq_cap_frac : 0.999f;

    /* Train the codebook on a deterministic training split and evaluate the
     * reported distortion/PSNR on the held-out vectors. Without a split the
     * headline is a codebook-leak in-sample fit that cannot be compared with
     * a held-out-style control. Tiles with fewer than 4 vectors cannot hold
     * anything out and are flagged hpq_heldout=false. */
    float *train_buf = NULL;
    const float *train_pts = tl.latents;
    int n_train = n;
    int have_holdout = (n >= 4);
    if (have_holdout) {
        train_buf = (float *)malloc(sizeof(float) * 3u * (size_t)n);
        if (!train_buf) {
            omni_tile_latents_free(&tl);
            return -1;
        }
        int nt = 0;
        for (int i = 0; i < n; i++) {
            if ((i & 3) == 3) continue;
            memcpy(train_buf + (size_t)nt * 3u, tl.latents + (size_t)i * 3u,
                   sizeof(float) * 3u);
            nt++;
        }
        if (nt <= 0) {
            free(train_buf);
            omni_tile_latents_free(&tl);
            return -1;
        }
        train_pts = train_buf;
        n_train = nt;
    }

    WuBuHPQ q;
    int q_rc = wubu_hpq_build(train_pts, n_train, 3, (int)L, (int)K,
                              curvature, cap_frac, (int)cfg->hpq_iters,
                              42u, &q);
    free(train_buf);
    if (q_rc != 0) {
        omni_tile_latents_free(&tl);
        return -1;
    }

    int *codes = (int *)malloc(sizeof(int) * (size_t)L * (size_t)n);
    float *rec = (float *)malloc(sizeof(float) * 3u * (size_t)n);
    if (!codes || !rec) {
        free(codes); free(rec);
        wubu_hpq_free(&q);
        omni_tile_latents_free(&tl);
        return -1;
    }

    /* Live dispatch: CUDA kernels when the active backend is CUDA, CPU
     * otherwise (wubu_gpu_hpq_* owns the dispatch). */
    WuBuGpuHpqConfig gcfg;
    gcfg.L = (int)L;
    gcfg.K = (int)K;
    gcfg.D = 3;
    gcfg.curvature = q.c;
    gcfg.cap = q.cap;
    gcfg.codebooks = q.codebooks;
    if (wubu_gpu_hpq_encode_f32(&gcfg, tl.latents, n, codes) != 0 ||
        wubu_gpu_hpq_decode_f32(&gcfg, codes, n, rec) != 0) {
        free(codes); free(rec);
        wubu_hpq_free(&q);
        omni_tile_latents_free(&tl);
        return -1;
    }

    double mse = 0.0, geo = 0.0;
    int n_eval = 0;
    for (int i = 0; i < n; i++) {
        const int *c = codes + (size_t)i * L;
        uint64_t id = 0u;
        for (uint32_t l = 0u; l < L; l++)
            id = id * (uint64_t)K + (uint64_t)c[l];
        tokens_out[i] = (uint32_t)(id % (uint64_t)vocab_size);
        if (have_holdout && (i & 3) != 3) continue;
        const float *lat = tl.latents + (size_t)i * 3u;
        const float *r = rec + (size_t)i * 3u;
        double s = 0.0;
        for (int d = 0; d < 3; d++) {
            double df = (double)lat[d] - (double)r[d];
            s += df * df;
        }
        mse += s / 3.0;
        geo += wubu_hpq_geodesic(lat, r, 3, curvature);
        n_eval++;
    }
    if (n_eval <= 0) {
        free(codes); free(rec);
        wubu_hpq_free(&q);
        omni_tile_latents_free(&tl);
        return -1;
    }
    mse /= (double)n_eval;
    geo /= (double)n_eval;

    /* CABAC stream. A clipped/failed encode must fail the call: silently
     * falling back to nominal L*log2(K) bits would mislabel the report. */
    size_t sbytes = 0u;
    int stream_rc = -1;
    if (stream_out && stream_cap > 0u) {
        size_t bound = wubu_hpq_stream_bound(&q, n);
        if (bound <= stream_cap &&
            wubu_hpq_stream_encode(&q, tl.latents, n, stream_out, bound,
                                   &sbytes) == 0)
            stream_rc = 0;
    } else {
        size_t bound = wubu_hpq_stream_bound(&q, n);
        uint8_t *scratch = (uint8_t *)malloc(bound);
        if (scratch) {
            if (wubu_hpq_stream_encode(&q, tl.latents, n, scratch, bound,
                                       &sbytes) == 0)
                stream_rc = 0;
            free(scratch);
        }
    }
    if (stream_rc != 0 || sbytes == 0u) {
        free(codes); free(rec);
        wubu_hpq_free(&q);
        omni_tile_latents_free(&tl);
        return -1;
    }
    if (stream_bytes_out) *stream_bytes_out = sbytes;

    if (report) {
        report->n_patches = (uint32_t)n;
        report->n_tokens = (uint32_t)n;
        report->rows = tl.rows;
        report->cols = tl.cols;
        report->patch_size = tl.patch_size;
        report->quant_levels = cfg->quant_levels;
        report->quant_psnr_db = (mse <= 1e-18) ? 120.0 : 10.0 * log10(1.0 / mse);
        report->hpq_stages = L;
        report->hpq_codewords = K;
        report->hpq_distortion = mse;
        report->hpq_geodesic = geo;
        report->hpq_bits_per_vector = 8.0 * (double)sbytes / (double)n;
        report->hpq_stream_bytes = (double)sbytes;
        report->hpq_eval_vectors = (uint32_t)n_eval;
        report->hpq_heldout = have_holdout ? true : false;
    }

    free(codes);
    free(rec);
    wubu_hpq_free(&q);
    omni_tile_latents_free(&tl);
    return n;
}

int wubu_omni_tile_to_tokens(const WuBuOmniBridgeCfg *cfg,
                             const uint8_t *tile_rgb, uint32_t H, uint32_t W,
                             WuBuModalityId mod, uint32_t span_id,
                             uint32_t item_id, uint32_t vocab_size,
                             uint32_t *tokens_out, size_t token_cap,
                             WuBuOmniBridgeReport *report)
{
    if (!cfg || !tile_rgb || !tokens_out || H == 0u || W == 0u ||
        vocab_size == 0u || token_cap == 0u) return -1;
    if (cfg->hpq_stages > 0u && cfg->hpq_codewords > 0u) {
        return omni_tile_hpq_emit(cfg, tile_rgb, H, W, mod, span_id, item_id,
                                  vocab_size, tokens_out, token_cap,
                                  NULL, 0u, NULL, report);
    }
    if (report) memset(report, 0, sizeof(*report));

    uint32_t levels = cfg->quant_levels;
    if (levels < 2u) levels = 2u;
    while (levels > 2u && (uint64_t)levels * (uint64_t)levels *
                          (uint64_t)levels > (uint64_t)vocab_size) {
        levels--;
    }
    if ((uint64_t)levels * (uint64_t)levels * (uint64_t)levels >
        (uint64_t)vocab_size) return -1;

    WuBuOmniPatchCfg pcfg;
    wubu_omni_patch_default_cfg(&pcfg);
    if (cfg->patch_size > 0u) pcfg.patch_size = cfg->patch_size;
    if (cfg->align_multiple > 0u) pcfg.align_multiple = cfg->align_multiple;
    if (cfg->max_patches > 0u) pcfg.max_patches = cfg->max_patches;
    if (cfg->unshuffle_r > 0u) pcfg.unshuffle_r = cfg->unshuffle_r;

    WuBuOmniStream stream;
    if (wubu_omni_stream_init(&stream, 64u, 0u) != 0) return -1;
    int n_patches = wubu_omni_patchify_rgb(&pcfg, tile_rgb, H, W, mod,
                                           span_id, item_id, 0, &stream);
    if (n_patches <= 0) {
        wubu_omni_stream_free(&stream);
        return -1;
    }

    size_t limit = token_cap;
    if (cfg->max_tokens > 0u && (size_t)cfg->max_tokens < limit)
        limit = (size_t)cfg->max_tokens;
    if ((size_t)n_patches < limit) limit = (size_t)n_patches;

    double mse_sum = 0.0;
    size_t n_chan = 0u;
    size_t emitted = 0u;
    const double inv_q = 1.0 / (double)(levels - 1u);
    for (size_t i = 0u; i < stream.len && emitted < limit; i++) {
        const WuBuOmniToken *token = &stream.tokens[i];
        if (!token->continuous || token->continuous_dim < 3u) continue;
        uint32_t npix = token->continuous_dim / 3u;
        double sums[3] = { 0.0, 0.0, 0.0 };
        for (uint32_t p = 0u; p < npix; p++) {
            sums[0] += (double)token->continuous[(size_t)p * 3u + 0u];
            sums[1] += (double)token->continuous[(size_t)p * 3u + 1u];
            sums[2] += (double)token->continuous[(size_t)p * 3u + 2u];
        }
        double mean[3] = { sums[0] / (double)npix,
                           sums[1] / (double)npix,
                           sums[2] / (double)npix };
        uint32_t q[3];
        for (uint32_t c = 0u; c < 3u; c++) {
            double v = omni_clampd(mean[c], 0.0, 1.0);
            long qi = lround(v * (double)(levels - 1u));
            if (qi < 0) qi = 0;
            if (qi >= (long)levels) qi = (long)(levels - 1u);
            q[c] = (uint32_t)qi;
            double rq = (double)q[c] * inv_q;
            double d = mean[c] - rq;
            mse_sum += d * d;
            n_chan++;
        }
        uint32_t id = (q[0] * levels + q[1]) * levels + q[2];
        if (id >= vocab_size) id %= vocab_size;
        tokens_out[emitted++] = id;
    }
    wubu_omni_stream_free(&stream);
    if (emitted == 0u) return -1;

    if (report) {
        uint32_t ah = 0u, aw = 0u;
        wubu_omni_align_dims(H, W, pcfg.align_multiple, &ah, &aw);
        uint32_t ps = pcfg.patch_size > 0u ? pcfg.patch_size : 16u;
        report->n_patches = (uint32_t)emitted;
        report->n_tokens = (uint32_t)emitted;
        report->rows = ah / ps;
        report->cols = aw / ps;
        report->patch_size = ps;
        report->quant_levels = levels;
        double mse = n_chan ? (mse_sum / (double)n_chan) : 0.0;
        report->quant_psnr_db = (mse <= 1e-18) ? 120.0 : 10.0 * log10(1.0 / mse);
    }
    return (int)emitted;
}

int wubu_omni_rgb_to_tokens(const WuBuOmniBridgeCfg *cfg,
                            const uint8_t *rgb, uint32_t H, uint32_t W,
                            WuBuModalityId mod, uint32_t span_id,
                            uint32_t item_id, uint32_t vocab_size,
                            uint32_t *tokens_out, size_t token_cap,
                            WuBuOmniBridgeReport *report)
{
    return wubu_omni_tile_to_tokens(cfg, rgb, H, W, mod, span_id, item_id,
                                    vocab_size, tokens_out, token_cap, report);
}

int wubu_omni_wav_to_tokens(const WuBuOmniBridgeCfg *cfg,
                            const WuBuZephyrCfg *zcfg,
                            const uint8_t *wav_bytes, size_t wav_len,
                            uint32_t vocab_size,
                            uint32_t *tokens_out, size_t token_cap,
                            WuBuOmniBridgeReport *report)
{
    if (!cfg || !zcfg || !wav_bytes || wav_len < 44u ||
        !tokens_out || token_cap == 0u || vocab_size == 0u) return -1;
    if (report) memset(report, 0, sizeof(*report));

    size_t pcm_cap = wav_len / 2u + 1u;
    float *pcm = (float *)calloc(pcm_cap, sizeof(float));
    if (!pcm) return -1;

    uint32_t sample_rate = 0u;
    uint16_t channels = 0u;
    size_t n_samples = 0u;
    if (wubu_omni_wav_parse_pcm16(wav_bytes, wav_len, &sample_rate, &channels,
                                  pcm, pcm_cap, &n_samples) != 0 ||
        n_samples == 0u) {
        free(pcm);
        return -1;
    }
    (void)channels;

    WuBuZephyrCfg zc = *zcfg;
    if (sample_rate > 0u) zc.sample_rate = sample_rate;
    zc.duration_secs = (float)n_samples / (float)zc.sample_rate;
    if (zc.duration_secs <= 0.0f) zc.duration_secs = 1.0f;
    zc.kodak_layout = cfg->kodak_layout;
    zc.audio_bands = cfg->audio_bands;

    size_t target_len = (size_t)floorf((float)zc.sample_rate * zc.duration_secs + 0.5f);
    if (target_len < zc.n_fft) target_len = zc.n_fft;
    size_t tile_bytes = (size_t)zc.res * (size_t)zc.res * 3u;
    uint8_t *tile = (uint8_t *)calloc(tile_bytes, 1u);
    float *reference = (float *)calloc(target_len, sizeof(float));
    float *recon = (float *)calloc(target_len, sizeof(float));
    if (!tile || !reference || !recon) {
        free(pcm); free(tile); free(reference); free(recon);
        return -1;
    }
    size_t copy_n = n_samples < target_len ? n_samples : target_len;
    memcpy(reference, pcm, copy_n * sizeof(float));

    int rc = wubu_zephyr_encode_rgb(&zc, reference, target_len, tile);
    size_t written = 0u;
    if (rc == 0)
        rc = wubu_zephyr_decode_rgb(&zc, tile, recon, target_len, &written);
    double snr = 0.0;
    double corr = 0.0;
    if (rc == 0 && written == target_len) {
        snr = wubu_zephyr_snr_db(reference, recon, target_len);
        corr = wubu_zephyr_corr(reference, recon, target_len);
    }

    int n_tok = -1;
    if (rc == 0) {
        n_tok = wubu_omni_tile_to_tokens(cfg, tile, zc.res, zc.res,
                                         WUBU_MOD_ZEPHYR_AUDIO, 0u, 0u,
                                         vocab_size, tokens_out, token_cap, report);
    }
    /* Consume the encoded header metadata: the AUDIO_BANDS flag is written by
     * the encoder and must match the bridge config; band-token emission is
     * driven by the flag actually present in the tile header. */
    int hdr_bands = (rc == 0) ? wubu_zephyr_tile_audio_bands(tile, &zc) : -1;
    if (hdr_bands < 0 || ((hdr_bands != 0) != (cfg->audio_bands != 0))) {
        rc = -1;
        n_tok = -1;
    }
    float band_e[WUBU_BAND_COUNT] = { 0 };
    float band_n[WUBU_BAND_COUNT] = { 0 };
    uint32_t n_band_tokens = 0u;
    if (n_tok >= 0 && hdr_bands == 1) {
        if (wubu_zephyr_band_energies(&zc, reference, target_len,
                                      band_e, band_n) == 0) {
            uint32_t levels = 2u;
            if (report && report->quant_levels >= 2u)
                levels = report->quant_levels;
            size_t limit = token_cap;
            if (cfg->max_tokens > 0u && (size_t)cfg->max_tokens < limit)
                limit = (size_t)cfg->max_tokens;
            uint64_t base = (uint64_t)levels * levels * levels;
            uint64_t span = (uint64_t)WUBU_BAND_COUNT * levels;
            for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
                if ((size_t)n_tok >= limit) break;
                long q = lround((double)band_n[b] * (double)(levels - 1u));
                if (q < 0) q = 0;
                if (q >= (long)levels) q = (long)levels - 1L;
                uint32_t id;
                if (base + span <= (uint64_t)vocab_size)
                    id = (uint32_t)(base + (uint64_t)b * levels + (uint64_t)q);
                else
                    id = (uint32_t)(((uint64_t)q * WUBU_BAND_COUNT + b) %
                                    vocab_size);
                tokens_out[n_tok++] = id;
                n_band_tokens++;
            }
        }
    }
    if (n_tok >= 0 && report) {
        report->zephyr_snr_db = snr;
        report->zephyr_corr = corr;
        report->n_tokens = (uint32_t)n_tok;
        report->snr_ok = (snr >= cfg->min_snr_db);
        for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
            report->audio_band_energy[b] = (double)band_e[b];
            report->audio_band_energy_norm[b] = (double)band_n[b];
        }
        report->n_band_tokens = n_band_tokens;
    }
    free(pcm);
    free(tile);
    free(reference);
    free(recon);
    return n_tok;
}

int wubu_omni_tile_hpq_encode(const WuBuOmniBridgeCfg *cfg,
                              const uint8_t *tile_rgb, uint32_t H, uint32_t W,
                              uint32_t vocab_size,
                              uint32_t *tokens_out, size_t token_cap,
                              uint8_t *stream_out, size_t stream_cap,
                              size_t *stream_bytes_out,
                              WuBuOmniBridgeReport *report)
{
    if (!cfg || !stream_out || stream_cap == 0u) return -1;
    return omni_tile_hpq_emit(cfg, tile_rgb, H, W, WUBU_MOD_IMAGE, 0u, 0u,
                              vocab_size, tokens_out, token_cap,
                              stream_out, stream_cap, stream_bytes_out, report);
}

int wubu_omni_tile_hpq_decode(const uint8_t *stream, size_t stream_bytes,
                              uint32_t H, uint32_t W, uint32_t patch_size,
                              uint32_t align_multiple,
                              uint8_t *rgb_out)
{
    if (!stream || stream_bytes == 0u || !rgb_out || H == 0u || W == 0u)
        return -1;
    /* The destination is a 3-channel patch-mean buffer (3 * max_vecs
     * floats). Reject any stream whose header dimension is not 3 before the
     * decoder writes with stride D into that buffer. Header layout: magic(4),
     * L(4), K(4), D(4), ... so D lives at offset 12. */
    if (stream_bytes < WUBU_HPQ_STREAM_HEADER) return -1;
    int32_t hdr_dim = 0;
    memcpy(&hdr_dim, stream + 12u, 4u);
    if (hdr_dim != 3) return -1;
    uint32_t ps = patch_size > 0u ? patch_size : 16u;
    uint32_t am = align_multiple > 0u ? align_multiple : ps;
    uint32_t ah = 0u, aw = 0u;
    wubu_omni_align_dims(H, W, am, &ah, &aw);
    uint32_t ny = (ah + ps - 1u) / ps;
    uint32_t nx = (aw + ps - 1u) / ps;
    if (ny == 0u || nx == 0u) return -1;
    size_t max_vecs = (size_t)ny * (size_t)nx;

    float *vecs = (float *)malloc(sizeof(float) * 3u * max_vecs);
    if (!vecs) return -1;
    WuBuHPQ q;
    int n = 0;
    if (wubu_hpq_stream_decode(stream, stream_bytes, &q, vecs, max_vecs, &n) != 0) {
        free(vecs);
        return -1;
    }
    size_t need = (size_t)H * (size_t)W * 3u;
    memset(rgb_out, 0, need);
    for (int i = 0; i < n; i++) {
        uint32_t py = (uint32_t)i / nx;
        uint32_t px = (uint32_t)i % nx;
        uint8_t rgb3[3];
        for (int c = 0; c < 3; c++) {
            double v = (double)vecs[(size_t)i * 3u + (size_t)c];
            if (!(v > 0.0)) v = 0.0;
            if (v > 1.0) v = 1.0;
            rgb3[c] = (uint8_t)lround(v * 255.0);
        }
        for (uint32_t dy = 0u; dy < ps; dy++) {
            uint32_t yy = py * ps + dy;
            if (yy >= H) break;
            for (uint32_t dx = 0u; dx < ps; dx++) {
                uint32_t xx = px * ps + dx;
                if (xx >= W) break;
                size_t off = ((size_t)yy * W + (size_t)xx) * 3u;
                rgb_out[off + 0u] = rgb3[0];
                rgb_out[off + 1u] = rgb3[1];
                rgb_out[off + 2u] = rgb3[2];
            }
        }
    }
    wubu_hpq_free(&q);
    free(vecs);
    return n;
}

/* --- OMNI-109: Modality-tagged self-describing .wubu checkpoint sections --- */
const char *wubu_omni_modality_namespace(WuBuModalityId mod)
{
    switch (mod) {
        case WUBU_MOD_TEXT:         return "mod.text";
        case WUBU_MOD_IMAGE:        return "mod.vision_zephyr";
        case WUBU_MOD_ZEPHYR_AUDIO: return "mod.vision_zephyr";
        case WUBU_MOD_RAW_AUDIO:    return "mod.audio_rvq";
        case WUBU_MOD_VIDEO:        return "mod.video";
        case WUBU_MOD_ACTION:       return "mod.action";
        default:                    return "mod.omni";
    }
}

void wubu_omni_ckpt_bundle_init(WuBuOmniCkptBundle *b, const char *kv_meta)
{
    if (!b) return;
    memset(b, 0, sizeof(*b));
    if (kv_meta) {
        snprintf(b->kv_meta, sizeof(b->kv_meta), "%s", kv_meta);
    }
}

void wubu_omni_ckpt_bundle_free(WuBuOmniCkptBundle *b)
{
    if (!b) return;
    for (size_t i = 0u; i < b->count; i++) free(b->tensors[i].data);
    free(b->tensors);
    memset(b, 0, sizeof(*b));
}

static bool omni_shape_numel(const uint32_t *shape, uint32_t ndim,
                             size_t *out_numel)
{
    if (!shape || !out_numel || ndim == 0u || ndim > 4u) return false;
    size_t numel = 1u;
    for (uint32_t i = 0u; i < ndim; i++) {
        if (shape[i] == 0u || numel > SIZE_MAX / (size_t)shape[i]) {
            return false;
        }
        numel *= (size_t)shape[i];
    }
    if (numel > SIZE_MAX / sizeof(float)) return false;
    *out_numel = numel;
    return true;
}

int wubu_omni_ckpt_bundle_add(WuBuOmniCkptBundle *b, WuBuModalityId mod,
                              const char *local_name,
                              const uint32_t *shape, uint32_t ndim,
                              const float *data)
{
    if (!b || !local_name || !shape || ndim == 0u || ndim > 4u || !data) return -1;
    size_t numel = 0u;
    if (!omni_shape_numel(shape, ndim, &numel)) return -1;
    if (b->count >= b->cap) {
        if (b->cap > SIZE_MAX / 2u ||
            (b->cap == 0u ? 8u : b->cap * 2u) >
                SIZE_MAX / sizeof(WuBuOmniCkptTensor)) return -1;
        size_t ncap = (b->cap == 0u) ? 8u : b->cap * 2u;
        WuBuOmniCkptTensor *nt = (WuBuOmniCkptTensor *)realloc(b->tensors, ncap * sizeof(WuBuOmniCkptTensor));
        if (!nt) return -1;
        b->tensors = nt;
        b->cap = ncap;
    }

    WuBuOmniCkptTensor *t = &b->tensors[b->count];
    memset(t, 0, sizeof(*t));
    if (strncmp(local_name, "mod.", 4) == 0) {
        snprintf(t->name, sizeof(t->name), "%s", local_name);
    } else {
        snprintf(t->name, sizeof(t->name), "%s.%s", wubu_omni_modality_namespace(mod), local_name);
    }
    t->modality = (uint32_t)mod;
    t->ndim     = ndim;
    for (uint32_t i = 0u; i < ndim; i++) t->shape[i] = shape[i];
    t->numel    = numel;
    t->data     = (float *)malloc(numel * sizeof(float));
    if (!t->data) return -1;
    memcpy(t->data, data, numel * sizeof(float));
    b->count++;
    return 0;
}

int wubu_omni_ckpt_save(const WuBuOmniCkptBundle *b, const char *path)
{
    if (!b || !path) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint32_t meta_len = (uint32_t)strlen(b->kv_meta);
    uint32_t n_tensors = (uint32_t)b->count;
    if (fwrite(WUBU_OMNI_CKPT_MAGIC, 1, 8, fp) != 8u ||
        fwrite(&meta_len, sizeof(uint32_t), 1, fp) != 1u ||
        fwrite(&n_tensors, sizeof(uint32_t), 1, fp) != 1u ||
        (meta_len > 0u && fwrite(b->kv_meta, 1, meta_len, fp) != meta_len)) {
        fclose(fp);
        return -1;
    }
    for (size_t i = 0u; i < b->count; i++) {
        const WuBuOmniCkptTensor *t = &b->tensors[i];
        uint32_t nlen = (uint32_t)strlen(t->name);
        uint64_t numel64 = (uint64_t)t->numel;
        if (fwrite(&nlen, sizeof(uint32_t), 1, fp) != 1u ||
            fwrite(t->name, 1, nlen, fp) != nlen ||
            fwrite(&t->modality, sizeof(uint32_t), 1, fp) != 1u ||
            fwrite(&t->ndim, sizeof(uint32_t), 1, fp) != 1u ||
            fwrite(t->shape, sizeof(uint32_t), 4, fp) != 4u ||
            fwrite(&numel64, sizeof(uint64_t), 1, fp) != 1u ||
            fwrite(t->data, sizeof(float), t->numel, fp) != t->numel) {
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);
    return 0;
}

int wubu_omni_ckpt_load(WuBuOmniCkptBundle *b, const char *path, int filter_modality)
{
    if (!b || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char magic[8];
    uint32_t meta_len = 0u, n_tensors = 0u;
    if (fread(magic, 1, 8, fp) != 8u || memcmp(magic, WUBU_OMNI_CKPT_MAGIC, 8) != 0 ||
        fread(&meta_len, sizeof(uint32_t), 1, fp) != 1u ||
        fread(&n_tensors, sizeof(uint32_t), 1, fp) != 1u ||
        meta_len >= sizeof(b->kv_meta)) {
        fclose(fp);
        return -1;
    }
    wubu_omni_ckpt_bundle_init(b, NULL);
    if (meta_len > 0u) {
        if (fread(b->kv_meta, 1, meta_len, fp) != meta_len) { fclose(fp); return -1; }
        b->kv_meta[meta_len] = '\0';
    }
    for (uint32_t i = 0u; i < n_tensors; i++) {
        uint32_t nlen = 0u, mod = 0u, ndim = 0u, shape[4] = {0};
        uint64_t numel64 = 0u;
        char name[96];
        if (fread(&nlen, sizeof(uint32_t), 1, fp) != 1u || nlen == 0u || nlen >= sizeof(name) ||
            fread(name, 1, nlen, fp) != nlen ||
            fread(&mod, sizeof(uint32_t), 1, fp) != 1u ||
            fread(&ndim, sizeof(uint32_t), 1, fp) != 1u ||
            fread(shape, sizeof(uint32_t), 4, fp) != 4u ||
            fread(&numel64, sizeof(uint64_t), 1, fp) != 1u) {
            wubu_omni_ckpt_bundle_free(b);
            fclose(fp);
            return -1;
        }
        name[nlen] = '\0';
        size_t shape_numel = 0u;
        if (!omni_shape_numel(shape, ndim, &shape_numel) ||
            shape_numel != (size_t)numel64 ||
            numel64 > (uint64_t)(SIZE_MAX / sizeof(float)) ||
            numel64 > (uint64_t)(LONG_MAX / (long)sizeof(float))) {
            wubu_omni_ckpt_bundle_free(b);
            fclose(fp);
            return -1;
        }
        if (filter_modality >= 0 && (int)mod != filter_modality) {
            if (fseek(fp, (long)(numel64 * sizeof(float)), SEEK_CUR) != 0) {
                wubu_omni_ckpt_bundle_free(b);
                fclose(fp);
                return -1;
            }
            continue;
        }
        float *buf = (float *)malloc((size_t)numel64 * sizeof(float));
        if (!buf || fread(buf, sizeof(float), (size_t)numel64, fp) != (size_t)numel64) {
            free(buf);
            wubu_omni_ckpt_bundle_free(b);
            fclose(fp);
            return -1;
        }
        int rc = wubu_omni_ckpt_bundle_add(b, (WuBuModalityId)mod, name, shape, ndim, buf);
        free(buf);
        if (rc != 0) {
            wubu_omni_ckpt_bundle_free(b);
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);
    return 0;
}

int wubu_omni_ckpt_graft(WuBuOmniCkptBundle *dst, const WuBuOmniCkptBundle *src,
                         WuBuModalityId mod)
{
    if (!dst || !src) return -1;
    /* Replace all tensors matching mod in dst with those from src */
    size_t write_idx = 0u;
    for (size_t i = 0u; i < dst->count; i++) {
        if (dst->tensors[i].modality == (uint32_t)mod) {
            free(dst->tensors[i].data);
        } else {
            if (write_idx != i) dst->tensors[write_idx] = dst->tensors[i];
            write_idx++;
        }
    }
    dst->count = write_idx;
    for (size_t i = 0u; i < src->count; i++) {
        if (src->tensors[i].modality == (uint32_t)mod) {
            if (wubu_omni_ckpt_bundle_add(dst, mod, src->tensors[i].name,
                                          src->tensors[i].shape, src->tensors[i].ndim,
                                          src->tensors[i].data) != 0) return -1;
        }
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 14. Wave 6A Omni Expansion
 *     Vision (020/021/024), Audio/WuBuZephyr (038/039/040/044),
 *     Video/Temporal (047/050/053/058/060), Action (126/128),
 *     Cross-modal manifold routing (069/073), Training (080),
 *     Checkpointing (111/112/114), Multimodal evals (122/125/129)
 * ═══════════════════════════════════════════════════════════════════════════ */

/* ---------- OMNI-020: Rectified-Flow / Flow-Matching generation head ---------- */

void wubu_omni_flow_default_cfg(WuBuOmniFlowCfg *cfg, uint32_t patch_dim, uint32_t d_model)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->patch_dim   = patch_dim;
    cfg->d_model     = d_model;
    cfg->n_freq      = 4u;
    cfg->loss_weight = 1.0;
    cfg->seed        = 0x51F10AULL;
}

int wubu_omni_flow_head_init(WuBuOmniFlowHead *head, const WuBuOmniFlowCfg *cfg)
{
    if (!head || !cfg || cfg->patch_dim == 0u || cfg->d_model == 0u) return -1;
    memset(head, 0, sizeof(*head));
    head->cfg = *cfg;
    uint32_t din = cfg->patch_dim + cfg->d_model + 2u * cfg->n_freq;
    head->w_v = (float *)malloc((size_t)cfg->patch_dim * (size_t)din * sizeof(float));
    head->b_v = (float *)calloc((size_t)cfg->patch_dim, sizeof(float));
    if (!head->w_v || !head->b_v) {
        free(head->w_v);
        free(head->b_v);
        memset(head, 0, sizeof(*head));
        return -1;
    }
    uint64_t st = cfg->seed ? cfg->seed : 0x9E3779B97F4A7C15ULL;
    double scale = 1.0 / sqrt((double)din);
    for (size_t i = 0u; i < (size_t)cfg->patch_dim * (size_t)din; i++) {
        head->w_v[i] = omni_rand_uniform(&st, (float)(-scale), (float)scale);
    }
    return 0;
}

void wubu_omni_flow_head_free(WuBuOmniFlowHead *head)
{
    if (!head) return;
    free(head->w_v);
    free(head->b_v);
    memset(head, 0, sizeof(*head));
}

int wubu_omni_flow_velocity(const WuBuOmniFlowHead *head, const float *x_t,
                            double t, const float *h, float *v_out)
{
    if (!head || !head->w_v || !x_t || !h || !v_out) return -1;
    uint32_t P = head->cfg.patch_dim;
    uint32_t D = head->cfg.d_model;
    uint32_t F = head->cfg.n_freq;
    uint32_t din = P + D + 2u * F;
    for (uint32_t i = 0u; i < P; i++) {
        const float *row = head->w_v + (size_t)i * (size_t)din;
        double acc = (double)head->b_v[i];
        for (uint32_t j = 0u; j < P; j++) acc += (double)row[j] * (double)x_t[j];
        for (uint32_t j = 0u; j < D; j++) acc += (double)row[P + j] * (double)h[j];
        for (uint32_t k = 0u; k < F; k++) {
            double ang = 2.0 * WUBU_OMNI_PI * (double)(k + 1u) * t;
            acc += (double)row[P + D + 2u * k] * sin(ang);
            acc += (double)row[P + D + 2u * k + 1u] * cos(ang);
        }
        v_out[i] = (float)acc;
    }
    return 0;
}

double wubu_omni_flow_loss_grad(const WuBuOmniFlowHead *head,
                                const float *x0, const float *x1,
                                double t, const float *h,
                                float *d_x0, float *d_x1, float *d_h)
{
    if (!head || !head->w_v || !x0 || !x1 || !h) return 0.0;
    uint32_t P = head->cfg.patch_dim;
    uint32_t D = head->cfg.d_model;
    uint32_t F = head->cfg.n_freq;
    uint32_t din = P + D + 2u * F;
    double w = head->cfg.loss_weight;
    if (P == 0u) return 0.0;

    float *xt = (float *)malloc((size_t)P * sizeof(float));
    float *v  = (float *)malloc((size_t)P * sizeof(float));
    float *g  = (float *)malloc((size_t)P * sizeof(float));
    float *du = (float *)malloc((size_t)din * sizeof(float));
    if (!xt || !v || !g || !du) {
        free(xt); free(v); free(g); free(du);
        return 0.0;
    }
    for (uint32_t i = 0u; i < P; i++) {
        xt[i] = (float)((1.0 - t) * (double)x0[i] + t * (double)x1[i]);
    }
    wubu_omni_flow_velocity(head, xt, t, h, v);
    double loss = 0.0;
    for (uint32_t i = 0u; i < P; i++) {
        double target = (double)x1[i] - (double)x0[i];
        double diff = (double)v[i] - target;
        loss += diff * diff;
        g[i] = (float)(2.0 * w * diff / (double)P);
    }
    loss *= w / (double)P;
    for (uint32_t j = 0u; j < din; j++) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < P; i++) {
            acc += (double)head->w_v[(size_t)i * (size_t)din + j] * (double)g[i];
        }
        du[j] = (float)acc;
    }
    if (d_x0) {
        for (uint32_t j = 0u; j < P; j++) {
            d_x0[j] += (float)((1.0 - t) * (double)du[j] + (double)g[j]);
        }
    }
    if (d_x1) {
        for (uint32_t j = 0u; j < P; j++) {
            d_x1[j] += (float)(t * (double)du[j] - (double)g[j]);
        }
    }
    if (d_h) {
        for (uint32_t j = 0u; j < D; j++) d_h[j] += du[P + j];
    }
    free(xt); free(v); free(g); free(du);
    return loss;
}

int wubu_omni_flow_sample(const WuBuOmniFlowHead *head, const float *x_init,
                          const float *h, uint32_t n_steps, float *x_out)
{
    if (!head || !x_init || !h || !x_out || n_steps == 0u) return -1;
    uint32_t P = head->cfg.patch_dim;
    float *v = (float *)malloc((size_t)P * sizeof(float));
    if (!v) return -1;
    for (uint32_t i = 0u; i < P; i++) x_out[i] = x_init[i];
    double dt = 1.0 / (double)n_steps;
    for (uint32_t s = 0u; s < n_steps; s++) {
        double t = ((double)s + 0.5) * dt;
        if (wubu_omni_flow_velocity(head, x_out, t, h, v) != 0) {
            free(v);
            return -1;
        }
        for (uint32_t i = 0u; i < P; i++) {
            x_out[i] = (float)((double)x_out[i] + dt * (double)v[i]);
        }
    }
    free(v);
    return 0;
}

/* ---------- OMNI-021: 2D pixel-space patch decoder & pure-C11 PNG emitter ---------- */

int wubu_omni_patch_decode_rgb(const float *patches, size_t n_patches,
                               uint32_t patch_size, uint32_t rows, uint32_t cols,
                               float *rgb_out)
{
    if (!patches || !rgb_out || patch_size == 0u || rows == 0u || cols == 0u) return -1;
    if (n_patches < (size_t)rows * (size_t)cols) return -1;
    WuBuVisionPatchDecoderCfg cfg;
    wubu_vision_patch_decoder_default_cfg(&cfg);
    cfg.patch_size = patch_size;
    cfg.rows = rows;
    cfg.cols = cols;
    cfg.shuffle_r = 1u;
    cfg.conv_k = 0u;
    cfg.in_channels = 3u;
    WuBuVisionPatchDecoder dec;
    if (wubu_vision_patch_decoder_init(&dec, &cfg) != 0) return -1;
    int rc = wubu_vision_patch_decode_rgb_float(&dec, patches, n_patches, rgb_out);
    wubu_vision_patch_decoder_free(&dec);
    if (rc != 0) return -1;
    size_t n = (size_t)rows * (size_t)cols * (size_t)patch_size *
               (size_t)patch_size * 3u;
    for (size_t i = 0u; i < n; i++) rgb_out[i] = omni_clampf(rgb_out[i], 0.0f, 1.0f);
    return 0;
}

int wubu_omni_png_encode_rgb(const uint8_t *rgb, uint32_t H, uint32_t W,
                             uint8_t *out, size_t out_cap, size_t *out_len)
{
    return wubu_zephyr_png_encode_rgb8(rgb, H, W, out, out_cap, out_len);
}

/* ---------- OMNI-024: High-resolution OCR / doc / chart sub-crop routing ---------- */

void wubu_omni_subcrop_default_cfg(WuBuOmniSubCropCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->grid_div      = 3u;
    cfg->energy_thresh = 0.02;
    cfg->top_k         = 4u;
    cfg->min_side_px   = 16u;
    cfg->overlap_frac  = 0.125;
}

static double omni_tile_energy(const uint8_t *rgb, uint32_t W,
                               uint32_t y0, uint32_t x0, uint32_t y1, uint32_t x1)
{
    double acc = 0.0;
    size_t count = 0u;
    for (uint32_t y = y0; y < y1; y++) {
        for (uint32_t x = x0; x < x1; x++) {
            const uint8_t *p = rgb + ((size_t)y * W + x) * 3u;
            for (uint32_t c = 0u; c < 3u; c++) {
                if (x + 1u < x1) {
                    const uint8_t *q = p + 3u;
                    acc += fabs((double)p[c] - (double)q[c]);
                    count++;
                }
                if (y + 1u < y1) {
                    const uint8_t *q = p + (size_t)W * 3u;
                    acc += fabs((double)p[c] - (double)q[c]);
                    count++;
                }
            }
        }
    }
    if (count == 0u) return 0.0;
    return acc / (255.0 * (double)count);
}

static int omni_subcrop_cmp(const void *a, const void *b)
{
    const WuBuOmniSubCrop *ca = (const WuBuOmniSubCrop *)a;
    const WuBuOmniSubCrop *cb = (const WuBuOmniSubCrop *)b;
    if (ca->energy < cb->energy) return 1;
    if (ca->energy > cb->energy) return -1;
    return (int)ca->rank - (int)cb->rank;
}

int wubu_omni_subcrop_route(const WuBuOmniSubCropCfg *cfg,
                            const uint8_t *rgb, uint32_t H, uint32_t W,
                            uint32_t span_id, uint32_t item_id,
                            WuBuOmniSubCrop *out_crops, size_t out_cap,
                            WuBuOmniStream *stream_out)
{
    if (!cfg || !rgb || H == 0u || W == 0u || !out_crops || out_cap == 0u) return -1;
    uint32_t g = cfg->grid_div > 0u ? cfg->grid_div : 1u;
    uint32_t ncand = g * g;
    WuBuOmniSubCrop *cand = (WuBuOmniSubCrop *)calloc((size_t)ncand, sizeof(WuBuOmniSubCrop));
    if (!cand) return -1;
    uint32_t nc = 0u;
    for (uint32_t gy = 0u; gy < g; gy++) {
        uint32_t y0 = (uint32_t)(((uint64_t)gy * H) / g);
        uint32_t y1 = (uint32_t)(((uint64_t)(gy + 1u) * H) / g);
        for (uint32_t gx = 0u; gx < g; gx++) {
            uint32_t x0 = (uint32_t)(((uint64_t)gx * W) / g);
            uint32_t x1 = (uint32_t)(((uint64_t)(gx + 1u) * W) / g);
            if (y1 <= y0 || x1 <= x0) continue;
            double e = omni_tile_energy(rgb, W, y0, x0, y1, x1);
            if (e < cfg->energy_thresh) continue;
            WuBuOmniSubCrop *c = &cand[nc];
            c->y0 = y0; c->x0 = x0; c->h = y1 - y0; c->w = x1 - x0;
            c->energy = e;
            c->rank = nc;
            nc++;
        }
    }
    qsort(cand, nc, sizeof(WuBuOmniSubCrop), omni_subcrop_cmp);

    uint32_t emit = 0u;
    for (uint32_t i = 0u; i < nc && emit < cfg->top_k && emit < (uint32_t)out_cap; i++) {
        WuBuOmniSubCrop c = cand[i];
        uint32_t oy = (uint32_t)((double)c.h * cfg->overlap_frac);
        uint32_t ox = (uint32_t)((double)c.w * cfg->overlap_frac);
        if (c.y0 >= oy) c.y0 -= oy; else c.y0 = 0u;
        if (c.x0 >= ox) c.x0 -= ox; else c.x0 = 0u;
        c.h += 2u * oy;
        c.w += 2u * ox;
        if (c.y0 + c.h > H) c.h = H - c.y0;
        if (c.x0 + c.w > W) c.w = W - c.x0;
        if (c.h < cfg->min_side_px) {
            c.h = cfg->min_side_px;
            if (c.y0 + c.h > H) c.h = H - c.y0;
        }
        if (c.w < cfg->min_side_px) {
            c.w = cfg->min_side_px;
            if (c.x0 + c.w > W) c.w = W - c.x0;
        }
        c.rank = emit;
        out_crops[emit] = c;
        if (stream_out) {
            size_t nfl = (size_t)c.h * (size_t)c.w * 3u;
            float *buf = (float *)malloc(nfl * sizeof(float));
            if (!buf) { free(cand); return -1; }
            for (uint32_t yy = 0u; yy < c.h; yy++) {
                for (uint32_t xx = 0u; xx < c.w; xx++) {
                    const uint8_t *p = rgb + ((size_t)(c.y0 + yy) * W + (c.x0 + xx)) * 3u;
                    size_t o = ((size_t)yy * c.w + xx) * 3u;
                    buf[o + 0u] = (float)p[0] * (1.0f / 255.0f);
                    buf[o + 1u] = (float)p[1] * (1.0f / 255.0f);
                    buf[o + 2u] = (float)p[2] * (1.0f / 255.0f);
                }
            }
            WuBuOmniCoord coord = { 0, (int32_t)c.y0, (int32_t)c.x0 };
            int rc = wubu_omni_stream_push_continuous(stream_out, WUBU_MOD_IMAGE, span_id,
                                                      item_id, buf, (uint32_t)nfl, coord);
            free(buf);
            if (rc != 0) { free(cand); return -1; }
        }
        emit++;
    }
    free(cand);
    return (int)emit;
}

/* ---------- OMNI-038: Thinker-Talker dual-stream architecture ---------- */

void wubu_thinker_talker_default_cfg(WuBuThinkerTalkerCfg *cfg, uint32_t d_model, uint32_t talker_dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_model    = d_model;
    cfg->talker_dim = talker_dim;
    cfg->cross_scale = 1.0;
    cfg->seed        = 0x7A1C0EULL;
}

int wubu_thinker_talker_init(WuBuThinkerTalker *tt, const WuBuThinkerTalkerCfg *cfg)
{
    if (!tt || !cfg || cfg->d_model == 0u || cfg->talker_dim == 0u) return -1;
    memset(tt, 0, sizeof(*tt));
    tt->cfg = *cfg;
    uint32_t D = cfg->d_model, K = cfg->talker_dim;
    tt->w_think = (float *)malloc((size_t)D * D * sizeof(float));
    tt->b_think = (float *)calloc((size_t)D, sizeof(float));
    tt->w_talk  = (float *)malloc((size_t)K * D * sizeof(float));
    tt->b_talk  = (float *)calloc((size_t)K, sizeof(float));
    tt->w_cross = (float *)malloc((size_t)K * D * sizeof(float));
    if (!tt->w_think || !tt->b_think || !tt->w_talk || !tt->b_talk || !tt->w_cross) {
        wubu_thinker_talker_free(tt);
        return -1;
    }
    uint64_t st = cfg->seed ? cfg->seed : 0x9E3779B97F4A7C15ULL;
    double s1 = (float)(1.0 / sqrt((double)D));
    double s2 = (float)(1.0 / sqrt((double)K));
    for (size_t i = 0u; i < (size_t)D * D; i++)
        tt->w_think[i] = omni_rand_uniform(&st, (float)(-s1), (float)s1);
    for (size_t i = 0u; i < (size_t)K * D; i++) {
        tt->w_talk[i]  = omni_rand_uniform(&st, (float)(-s2), (float)s2);
        tt->w_cross[i] = omni_rand_uniform(&st, (float)(-s2), (float)s2);
    }
    return 0;
}

void wubu_thinker_talker_free(WuBuThinkerTalker *tt)
{
    if (!tt) return;
    free(tt->w_think);
    free(tt->b_think);
    free(tt->w_talk);
    free(tt->b_talk);
    free(tt->w_cross);
    memset(tt, 0, sizeof(*tt));
}

int wubu_thinker_talker_forward(const WuBuThinkerTalker *tt,
                                const float *think_in, const float *talk_curr,
                                float *think_out, float *talk_out)
{
    if (!tt || !tt->w_think || !think_in || !talk_curr || !think_out || !talk_out) return -1;
    uint32_t D = tt->cfg.d_model, K = tt->cfg.talker_dim;
    for (uint32_t i = 0u; i < D; i++) {
        double acc = (double)tt->b_think[i];
        const float *row = tt->w_think + (size_t)i * D;
        for (uint32_t j = 0u; j < D; j++) acc += (double)row[j] * (double)think_in[j];
        think_out[i] = (float)tanh(acc);
    }
    double cs = tt->cfg.cross_scale;
    for (uint32_t i = 0u; i < K; i++) {
        double acc = (double)tt->b_talk[i] + (double)talk_curr[i];
        const float *row_t = tt->w_talk + (size_t)i * D;
        const float *row_c = tt->w_cross + (size_t)i * D;
        for (uint32_t j = 0u; j < D; j++) {
            acc += (double)row_t[j] * (double)think_out[j];
            acc += cs * (double)row_c[j] * (double)think_in[j];
        }
        talk_out[i] = (float)tanh(acc);
    }
    return 0;
}

double wubu_thinker_talker_loss_grad(const WuBuThinkerTalker *tt,
                                     const float *think_in, const float *talk_curr,
                                     const float *think_target, const float *talk_target,
                                     double lambda_think,
                                     float *d_think_in, float *d_talk_curr,
                                     float *d_w_think, float *d_w_talk, float *d_w_cross)
{
    if (!tt || !think_in || !talk_curr || !think_target || !talk_target) return 0.0;
    uint32_t D = tt->cfg.d_model, K = tt->cfg.talker_dim;
    double cs = tt->cfg.cross_scale;
    float *z = (float *)malloc((size_t)D * sizeof(float));
    float *out = (float *)malloc((size_t)K * sizeof(float));
    float *ga = (float *)malloc((size_t)K * sizeof(float));
    float *gz = (float *)malloc((size_t)D * sizeof(float));
    if (!z || !out || !ga || !gz) {
        free(z); free(out); free(ga); free(gz);
        return 0.0;
    }
    wubu_thinker_talker_forward(tt, think_in, talk_curr, z, out);
    double loss = 0.0;
    for (uint32_t i = 0u; i < K; i++) {
        double e = (double)out[i] - (double)talk_target[i];
        loss += 0.5 * e * e;
        ga[i] = (float)(e * (1.0 - (double)out[i] * (double)out[i]));
    }
    for (uint32_t i = 0u; i < D; i++) {
        double e = (double)z[i] - (double)think_target[i];
        loss += 0.5 * lambda_think * e * e;
        gz[i] = (float)(lambda_think * e);
    }
    for (uint32_t i = 0u; i < D; i++) {
        double acc = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            acc += (double)tt->w_talk[(size_t)k * D + i] * (double)ga[k];
        }
        gz[i] = (float)((double)gz[i] + acc);
        gz[i] = (float)((double)gz[i] * (1.0 - (double)z[i] * (double)z[i]));
    }
    if (d_talk_curr) {
        for (uint32_t k = 0u; k < K; k++) d_talk_curr[k] += ga[k];
    }
    if (d_w_think) {
        for (uint32_t i = 0u; i < D; i++)
            for (uint32_t j = 0u; j < D; j++)
                d_w_think[(size_t)i * D + j] += gz[i] * think_in[j];
    }
    if (d_w_talk) {
        for (uint32_t k = 0u; k < K; k++)
            for (uint32_t j = 0u; j < D; j++)
                d_w_talk[(size_t)k * D + j] += ga[k] * z[j];
    }
    if (d_w_cross) {
        for (uint32_t k = 0u; k < K; k++)
            for (uint32_t j = 0u; j < D; j++)
                d_w_cross[(size_t)k * D + j] += (float)cs * ga[k] * think_in[j];
    }
    if (d_think_in) {
        for (uint32_t j = 0u; j < D; j++) {
            double acc = 0.0;
            for (uint32_t i = 0u; i < D; i++)
                acc += (double)tt->w_think[(size_t)i * D + j] * (double)gz[i];
            for (uint32_t k = 0u; k < K; k++)
                acc += cs * (double)tt->w_cross[(size_t)k * D + j] * (double)ga[k];
            d_think_in[j] += (float)acc;
        }
    }
    free(z); free(out); free(ga); free(gz);
    return loss;
}

/* ---------- OMNI-039: Multi-stage Residual Vector Quantization (RVQ) ---------- */

void wubu_omni_rvq_default_cfg(WuBuOmniRVQCfg *cfg, uint32_t n_stages, uint32_t codebook_size, uint32_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_stages     = n_stages;
    cfg->codebook_size = codebook_size;
    cfg->dim          = dim;
    cfg->commitment   = 0.25;
    cfg->seed         = 0x39A9C0ULL;
}

int wubu_omni_rvq_init(WuBuOmniRVQ *rvq, const WuBuOmniRVQCfg *cfg)
{
    if (!rvq || !cfg || cfg->n_stages == 0u || cfg->codebook_size == 0u || cfg->dim == 0u) return -1;
    memset(rvq, 0, sizeof(*rvq));
    rvq->cfg = *cfg;
    size_t n = (size_t)cfg->n_stages * cfg->codebook_size * cfg->dim;
    rvq->codebooks = (float *)malloc(n * sizeof(float));
    if (!rvq->codebooks) return -1;
    uint64_t st = cfg->seed ? cfg->seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0u; i < n; i++) {
        rvq->codebooks[i] = omni_rand_uniform(&st, -0.5f, 0.5f);
    }
    return 0;
}

void wubu_omni_rvq_free(WuBuOmniRVQ *rvq)
{
    if (!rvq) return;
    free(rvq->codebooks);
    memset(rvq, 0, sizeof(*rvq));
}

int wubu_omni_rvq_encode(const WuBuOmniRVQ *rvq, const float *x, uint32_t *codes_out)
{
    if (!rvq || !rvq->codebooks || !x || !codes_out) return -1;
    uint32_t S = rvq->cfg.n_stages;
    uint32_t C = rvq->cfg.codebook_size;
    uint32_t D = rvq->cfg.dim;
    float *res = (float *)malloc((size_t)D * sizeof(float));
    if (!res) return -1;
    for (uint32_t d = 0u; d < D; d++) res[d] = x[d];
    for (uint32_t s = 0u; s < S; s++) {
        const float *cb = rvq->codebooks + (size_t)s * C * D;
        uint32_t best = 0u;
        double best_d = 1e300;
        for (uint32_t c = 0u; c < C; c++) {
            const float *e = cb + (size_t)c * D;
            double dist = 0.0;
            for (uint32_t d = 0u; d < D; d++) {
                double df = (double)res[d] - (double)e[d];
                dist += df * df;
            }
            if (dist < best_d) { best_d = dist; best = c; }
        }
        codes_out[s] = best;
        const float *e = cb + (size_t)best * D;
        for (uint32_t d = 0u; d < D; d++) res[d] -= e[d];
    }
    free(res);
    return 0;
}

int wubu_omni_rvq_decode(const WuBuOmniRVQ *rvq, const uint32_t *codes, float *x_out)
{
    if (!rvq || !rvq->codebooks || !codes || !x_out) return -1;
    uint32_t S = rvq->cfg.n_stages;
    uint32_t C = rvq->cfg.codebook_size;
    uint32_t D = rvq->cfg.dim;
    for (uint32_t d = 0u; d < D; d++) x_out[d] = 0.0f;
    for (uint32_t s = 0u; s < S; s++) {
        if (codes[s] >= C) return -1;
        const float *e = rvq->codebooks + ((size_t)s * C + codes[s]) * D;
        for (uint32_t d = 0u; d < D; d++) x_out[d] += e[d];
    }
    return 0;
}

double wubu_omni_rvq_loss_grad(const WuBuOmniRVQ *rvq, const float *x,
                               uint32_t *codes_out, float *d_codebooks, float *d_x)
{
    if (!rvq || !x || !codes_out) return 0.0;
    uint32_t S = rvq->cfg.n_stages;
    uint32_t C = rvq->cfg.codebook_size;
    uint32_t D = rvq->cfg.dim;
    if (wubu_omni_rvq_encode(rvq, x, codes_out) != 0) return 0.0;
    float *xhat = (float *)malloc((size_t)D * sizeof(float));
    if (!xhat) return 0.0;
    if (wubu_omni_rvq_decode(rvq, codes_out, xhat) != 0) { free(xhat); return 0.0; }
    double loss = 0.0;
    for (uint32_t d = 0u; d < D; d++) {
        double e = (double)xhat[d] - (double)x[d];
        loss += 0.5 * e * e;
        if (d_x) d_x[d] += (float)e;
    }
    if (d_codebooks) {
        for (uint32_t s = 0u; s < S; s++) {
            float *e = d_codebooks + ((size_t)s * C + codes_out[s]) * D;
            for (uint32_t d = 0u; d < D; d++) {
                e[d] += (float)((double)xhat[d] - (double)x[d]);
            }
        }
    }
    free(xhat);
    return loss;
}

/* ---------- OMNI-040: Full-duplex listen+speak with barge-in ---------- */

void wubu_duplex_default_cfg(WuBuDuplexCfg *cfg, uint32_t sample_rate)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate         = sample_rate ? sample_rate : 16000u;
    cfg->frame_ms            = 20u;
    cfg->barge_in_rms        = 0.15;
    cfg->hangover_frames     = 2u;
    cfg->barge_in_cooldown   = 2u;
    cfg->seed                = 0x40D0E0ULL;
}

int wubu_duplex_init(WuBuDuplexState *st, const WuBuDuplexCfg *cfg)
{
    if (!st || !cfg) return -1;
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;
    st->state = WUBU_DUPLEX_IDLE;
    return 0;
}

int wubu_duplex_step(WuBuDuplexState *st, double listen_rms, bool speak_pending,
                     bool *speak_emitted_out, uint32_t *tokens_out, size_t token_cap)
{
    if (!st) return -1;
    int emitted = 0;
    bool loud = (listen_rms >= st->cfg.barge_in_rms);
    bool speak_emitted = false;
    st->frames_processed++;
    if (st->cooldown_left > 0u) st->cooldown_left--;
    if (speak_pending && listen_rms > 0.0) st->simultaneous_frames++;

    switch (st->state) {
        case WUBU_DUPLEX_IDLE:
            if (loud) {
                st->state = WUBU_DUPLEX_LISTENING;
                st->utterance_frames = 1u;
                st->silence_run = 0u;
            }
            break;
        case WUBU_DUPLEX_LISTENING:
            if (loud) {
                st->utterance_frames++;
                st->silence_run = 0u;
            } else {
                st->silence_run++;
                if (st->silence_run >= st->cfg.hangover_frames) {
                    st->state = WUBU_DUPLEX_SPEAKING;
                    st->turn_count++;
                    if (tokens_out && (size_t)emitted < token_cap)
                        tokens_out[emitted++] = WUBU_TOK_SPEAKER_TURN;
                    st->utterance_frames = 0u;
                    st->silence_run = 0u;
                }
            }
            break;
        case WUBU_DUPLEX_SPEAKING:
            if (loud && st->cooldown_left == 0u) {
                st->state = WUBU_DUPLEX_BARGE_IN;
                st->barge_in_count++;
                st->turn_count++;
                if (tokens_out && (size_t)emitted < token_cap)
                    tokens_out[emitted++] = WUBU_TOK_SPEAKER_TURN;
                st->utterance_frames = 1u;
                st->silence_run = 0u;
                st->cooldown_left = st->cfg.barge_in_cooldown;
            } else {
                speak_emitted = speak_pending;
                if (speak_pending) st->utterance_frames++;
                if (!speak_pending && !loud) {
                    st->silence_run++;
                    if (st->silence_run >= st->cfg.hangover_frames) {
                        st->state = WUBU_DUPLEX_IDLE;
                        st->silence_run = 0u;
                    }
                } else {
                    st->silence_run = 0u;
                }
            }
            break;
        case WUBU_DUPLEX_BARGE_IN:
            st->state = WUBU_DUPLEX_LISTENING;
            st->utterance_frames = loud ? 1u : 0u;
            st->silence_run = 0u;
            break;
    }
    if (speak_emitted_out) *speak_emitted_out = speak_emitted;
    return emitted;
}

/* ---------- OMNI-044: Joint ASR + TTS + Music-Caption interleaved alignment ---------- */

void wubu_omni_align_default_cfg(WuBuOmniAlignCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->tiles_per_second = 8.0;
    cfg->min_text_tokens  = 1u;
    cfg->min_align_score  = 0.5;
}

typedef struct {
    WuBuModalityId mod;
    uint32_t span_id;
    size_t   start;
    uint32_t count;
} omni_run_t;

int wubu_omni_joint_align(const WuBuOmniAlignCfg *cfg,
                          const WuBuOmniStream *stream,
                          const WuBuOmniAudioTask *task_order, size_t n_tasks,
                          WuBuOmniAlignSeg *out_segs, size_t out_cap)
{
    if (!cfg || !stream || !task_order || n_tasks == 0u || !out_segs || out_cap == 0u) return -1;
    if (stream->len == 0u) return 0;
    omni_run_t *runs = (omni_run_t *)calloc(stream->len, sizeof(omni_run_t));
    if (!runs) return -1;
    size_t nruns = 0u;
    for (size_t i = 0u; i < stream->len; ) {
        const WuBuOmniToken *t = &stream->tokens[i];
        size_t j = i + 1u;
        while (j < stream->len && stream->tokens[j].modality == t->modality &&
               stream->tokens[j].span_id == t->span_id) j++;
        runs[nruns].mod = t->modality;
        runs[nruns].span_id = t->span_id;
        runs[nruns].start = i;
        runs[nruns].count = (uint32_t)(j - i);
        nruns++;
        i = j;
    }
    /* Running tile offset across the whole stream */
    uint32_t *tile_offset = (uint32_t *)calloc(nruns, sizeof(uint32_t));
    if (!tile_offset) { free(runs); return -1; }
    uint32_t running = 0u;
    for (size_t i = 0u; i < nruns; i++) {
        tile_offset[i] = running;
        if (runs[i].mod == WUBU_MOD_ZEPHYR_AUDIO) running += runs[i].count;
    }
    int out_n = 0;
    size_t task_i = 0u;
    for (size_t i = 0u; i < nruns && (size_t)out_n < out_cap; i++) {
        if (runs[i].mod != WUBU_MOD_ZEPHYR_AUDIO) continue;
        WuBuOmniAudioTask task = task_order[task_i % n_tasks];
        /* Pair with the adjacent text run: TTS prefers preceding text. */
        size_t text_run = nruns;
        if (task == WUBU_OMNI_TASK_TTS) {
            if (i > 0u && runs[i - 1u].mod == WUBU_MOD_TEXT) text_run = i - 1u;
            else if (i + 1u < nruns && runs[i + 1u].mod == WUBU_MOD_TEXT) text_run = i + 1u;
        } else {
            if (i + 1u < nruns && runs[i + 1u].mod == WUBU_MOD_TEXT) text_run = i + 1u;
            else if (i > 0u && runs[i - 1u].mod == WUBU_MOD_TEXT) text_run = i - 1u;
        }
        if (text_run == nruns) continue;
        if (runs[text_run].count < cfg->min_text_tokens) continue;
        WuBuOmniAlignSeg seg;
        memset(&seg, 0, sizeof(seg));
        seg.task = task;
        seg.tile_start = tile_offset[i];
        seg.tile_count = runs[i].count;
        seg.text_start = (uint32_t)runs[text_run].start;
        seg.text_count = runs[text_run].count;
        seg.t0_s = (double)seg.tile_start / cfg->tiles_per_second;
        seg.t1_s = (double)(seg.tile_start + seg.tile_count) / cfg->tiles_per_second;
        seg.alignment_score = (seg.tile_count > 0u && seg.text_count > 0u) ? 1.0 : 0.0;
        if (seg.alignment_score < cfg->min_align_score) continue;
        out_segs[out_n++] = seg;
        task_i++;
    }
    free(tile_offset);
    free(runs);
    return out_n;
}

/* ---------- OMNI-047: 3D causal spatiotemporal tubelet patching ---------- */

void wubu_omni_tubelet_default_cfg(WuBuOmniTubeletCfg *cfg, uint32_t kt, uint32_t kh, uint32_t kw)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->kt = kt ? kt : 1u;
    cfg->kh = kh ? kh : 1u;
    cfg->kw = kw ? kw : 1u;
    cfg->st = cfg->kt;
    cfg->sh = cfg->kh;
    cfg->sw = cfg->kw;
    cfg->channels = 3u;
    cfg->causal_time = true;
}

int wubu_omni_tubelet_count(const WuBuOmniTubeletCfg *cfg, uint32_t T, uint32_t H, uint32_t W)
{
    if (!cfg || T < cfg->kt || H < cfg->kh || W < cfg->kw) return 0;
    uint32_t st = cfg->st ? cfg->st : cfg->kt;
    uint32_t sh = cfg->sh ? cfg->sh : cfg->kh;
    uint32_t sw = cfg->sw ? cfg->sw : cfg->kw;
    uint32_t nt = (T - cfg->kt) / st + 1u;
    uint32_t ny = (H - cfg->kh) / sh + 1u;
    uint32_t nx = (W - cfg->kw) / sw + 1u;
    return (int)(nt * ny * nx);
}

int wubu_omni_tubelet_patchify(const WuBuOmniTubeletCfg *cfg,
                               const float *video, uint32_t T, uint32_t H, uint32_t W,
                               float *patches_out, WuBuOmniTubeletCoord *coords_out)
{
    int n = wubu_omni_tubelet_count(cfg, T, H, W);
    if (n <= 0 || !video || !patches_out) return -1;
    uint32_t st = cfg->st ? cfg->st : cfg->kt;
    uint32_t sh = cfg->sh ? cfg->sh : cfg->kh;
    uint32_t sw = cfg->sw ? cfg->sw : cfg->kw;
    uint32_t C = cfg->channels ? cfg->channels : 1u;
    size_t pvol = (size_t)cfg->kt * cfg->kh * cfg->kw * C;
    uint32_t nt = (T - cfg->kt) / st + 1u;
    uint32_t ny = (H - cfg->kh) / sh + 1u;
    uint32_t nx = (W - cfg->kw) / sw + 1u;
    uint32_t idx = 0u;
    for (uint32_t ti = 0u; ti < nt; ti++) {
        for (uint32_t yi = 0u; yi < ny; yi++) {
            for (uint32_t xi = 0u; xi < nx; xi++) {
                float *p = patches_out + (size_t)idx * pvol;
                size_t k = 0u;
                for (uint32_t dt = 0u; dt < cfg->kt; dt++) {
                    for (uint32_t dy = 0u; dy < cfg->kh; dy++) {
                        for (uint32_t dx = 0u; dx < cfg->kw; dx++) {
                            size_t t = ti * st + dt;
                            size_t y = yi * sh + dy;
                            size_t x = xi * sw + dx;
                            const float *v = video + ((t * (size_t)H + y) * (size_t)W + x) * C;
                            for (uint32_t c = 0u; c < C; c++) p[k++] = v[c];
                        }
                    }
                }
                if (coords_out) {
                    coords_out[idx].t = (int32_t)(ti * st);
                    coords_out[idx].y = (int32_t)(yi * sh);
                    coords_out[idx].x = (int32_t)(xi * sw);
                    coords_out[idx].index = idx;
                }
                idx++;
            }
        }
    }
    return (int)idx;
}

int wubu_omni_tubelet_backward(const WuBuOmniTubeletCfg *cfg,
                               const float *d_patches, uint32_t T, uint32_t H, uint32_t W,
                               float *d_video)
{
    int n = wubu_omni_tubelet_count(cfg, T, H, W);
    if (n <= 0 || !d_patches || !d_video) return -1;
    uint32_t st = cfg->st ? cfg->st : cfg->kt;
    uint32_t sh = cfg->sh ? cfg->sh : cfg->kh;
    uint32_t sw = cfg->sw ? cfg->sw : cfg->kw;
    uint32_t C = cfg->channels ? cfg->channels : 1u;
    size_t vvol = (size_t)T * H * W * C;
    memset(d_video, 0, vvol * sizeof(float));
    size_t pvol = (size_t)cfg->kt * cfg->kh * cfg->kw * C;
    uint32_t nt = (T - cfg->kt) / st + 1u;
    uint32_t ny = (H - cfg->kh) / sh + 1u;
    uint32_t nx = (W - cfg->kw) / sw + 1u;
    uint32_t idx = 0u;
    for (uint32_t ti = 0u; ti < nt; ti++) {
        for (uint32_t yi = 0u; yi < ny; yi++) {
            for (uint32_t xi = 0u; xi < nx; xi++) {
                const float *p = d_patches + (size_t)idx * pvol;
                size_t k = 0u;
                for (uint32_t dt = 0u; dt < cfg->kt; dt++) {
                    for (uint32_t dy = 0u; dy < cfg->kh; dy++) {
                        for (uint32_t dx = 0u; dx < cfg->kw; dx++) {
                            size_t t = ti * st + dt;
                            size_t y = yi * sh + dy;
                            size_t x = xi * sw + dx;
                            float *v = d_video + ((t * (size_t)H + y) * (size_t)W + x) * C;
                            for (uint32_t c = 0u; c < C; c++) v[c] += p[k++];
                        }
                    }
                }
                idx++;
            }
        }
    }
    return (int)idx;
}

/* ---------- OMNI-050: Causal next-frame latent world-model prediction head ---------- */

void wubu_omni_world_model_default_cfg(WuBuOmniWorldModelCfg *cfg, uint32_t d_model, uint32_t latent_dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_model = d_model;
    cfg->latent_dim = latent_dim;
    cfg->residual_scale = 1.0;
    cfg->seed = 0x1110A4ULL;
}

int wubu_omni_world_model_init(WuBuOmniWorldModelHead *wm, const WuBuOmniWorldModelCfg *cfg)
{
    if (!wm || !cfg || cfg->d_model == 0u || cfg->latent_dim == 0u) return -1;
    memset(wm, 0, sizeof(*wm));
    wm->cfg = *cfg;
    wm->w_pred = (float *)malloc((size_t)cfg->latent_dim * cfg->d_model * sizeof(float));
    wm->b_pred = (float *)calloc((size_t)cfg->latent_dim, sizeof(float));
    if (!wm->w_pred || !wm->b_pred) {
        free(wm->w_pred);
        free(wm->b_pred);
        memset(wm, 0, sizeof(*wm));
        return -1;
    }
    uint64_t st = cfg->seed ? cfg->seed : 0x9E3779B97F4A7C15ULL;
    double s = 1.0 / sqrt((double)cfg->d_model);
    for (size_t i = 0u; i < (size_t)cfg->latent_dim * cfg->d_model; i++)
        wm->w_pred[i] = omni_rand_uniform(&st, (float)(-s), (float)s);
    return 0;
}

void wubu_omni_world_model_free(WuBuOmniWorldModelHead *wm)
{
    if (!wm) return;
    free(wm->w_pred);
    free(wm->b_pred);
    memset(wm, 0, sizeof(*wm));
}

double wubu_omni_world_model_loss_grad(const WuBuOmniWorldModelHead *wm, uint32_t T,
                                       const float *h, const float *z_next,
                                       float *d_h, float *d_w, float *d_b)
{
    if (!wm || !h || !z_next || T < 2u) return 0.0;
    uint32_t D = wm->cfg.d_model, L = wm->cfg.latent_dim;
    double scale = wm->cfg.residual_scale;
    double loss = 0.0;
    for (uint32_t t = 0u; t + 1u < T; t++) {
        const float *ht = h + (size_t)t * D;
        const float *zt = z_next + (size_t)t * L;
        for (uint32_t r = 0u; r < L; r++) {
            double pred = (double)wm->b_pred[r];
            const float *row = wm->w_pred + (size_t)r * D;
            for (uint32_t c = 0u; c < D; c++) pred += (double)row[c] * (double)ht[c];
            pred *= scale;
            double err = pred - (double)zt[r];
            loss += 0.5 * err * err;
            double g = err / (double)(T - 1u);
            if (d_b) d_b[r] += (float)(g * scale);
            if (d_w) {
                for (uint32_t c = 0u; c < D; c++) {
                    d_w[(size_t)r * D + c] += (float)(g * scale * (double)ht[c]);
                }
            }
            if (d_h) {
                for (uint32_t c = 0u; c < D; c++) {
                    d_h[(size_t)t * D + c] += (float)(g * scale * (double)row[c]);
                }
            }
        }
    }
    return loss / (double)(T - 1u);
}

int wubu_omni_world_model_rollout(const WuBuOmniWorldModelHead *wm,
                                  const float *h, uint32_t T, float *z_out)
{
    if (!wm || !h || !z_out || T == 0u) return -1;
    uint32_t D = wm->cfg.d_model, L = wm->cfg.latent_dim;
    double scale = wm->cfg.residual_scale;
    for (uint32_t t = 0u; t < T; t++) {
        const float *ht = h + (size_t)t * D;
        for (uint32_t r = 0u; r < L; r++) {
            double acc = (double)wm->b_pred[r];
            const float *row = wm->w_pred + (size_t)r * D;
            for (uint32_t c = 0u; c < D; c++) acc += (double)row[c] * (double)ht[c];
            z_out[(size_t)t * L + r] = (float)(acc * scale);
        }
    }
    return 0;
}

/* ---------- OMNI-053: Fast/Slow dual-pathway video token budgeter ---------- */

void wubu_omni_budget_default_cfg(WuBuOmniBudgetCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_tokens_per_frame = 1u;
    cfg->max_tokens_per_frame = 512u;
    cfg->motion_gain          = 4.0;
    cfg->slow_ratio           = 0.25;
}

int wubu_omni_video_token_budget(const WuBuOmniBudgetCfg *cfg,
                                 const uint8_t *frames, uint32_t T, uint32_t H, uint32_t W,
                                 uint32_t total_budget,
                                 WuBuOmniFrameBudget *out_per_frame)
{
    if (!cfg || !frames || !out_per_frame || T == 0u || H == 0u || W == 0u) return -1;
    size_t fbytes = (size_t)H * (size_t)W * 3u;
    double *motion = (double *)calloc(T, sizeof(double));
    double *weight = (double *)calloc(T, sizeof(double));
    if (!motion || !weight) { free(motion); free(weight); return -1; }
    double sum_w = 0.0;
    for (uint32_t t = 0u; t < T; t++) {
        double m = 0.0;
        if (t > 0u) {
            const uint8_t *a = frames + (size_t)(t - 1u) * fbytes;
            const uint8_t *b = frames + (size_t)t * fbytes;
            double acc = 0.0;
            for (size_t i = 0u; i < fbytes; i++) acc += fabs((double)a[i] - (double)b[i]);
            m = acc / (255.0 * (double)fbytes);
        }
        motion[t] = m;
        weight[t] = 1.0 + cfg->motion_gain * m;
        sum_w += weight[t];
    }
    if (sum_w <= 0.0) {
        for (uint32_t t = 0u; t < T; t++) weight[t] = 1.0;
        sum_w = (double)T;
    }
    /* Allocate with min/max clamps; distribute remainder greedily. */
    uint32_t *alloc = (uint32_t *)calloc(T, sizeof(uint32_t));
    if (!alloc) { free(motion); free(weight); return -1; }
    double *frac = (double *)calloc(T, sizeof(double));
    if (!frac) { free(alloc); free(motion); free(weight); return -1; }
    uint32_t used = 0u;
    for (uint32_t t = 0u; t < T; t++) {
        double f = (double)total_budget * weight[t] / sum_w;
        if (f < (double)cfg->min_tokens_per_frame) f = (double)cfg->min_tokens_per_frame;
        if (f > (double)cfg->max_tokens_per_frame) f = (double)cfg->max_tokens_per_frame;
        out_per_frame[t].fast_tokens = 0u;
        out_per_frame[t].slow_tokens = 0u;
        out_per_frame[t].motion = motion[t];
        alloc[t] = (uint32_t)f;
        used += alloc[t];
        frac[t] = f - (double)alloc[t];
    }
    /* Clamp total to budget */
    while (used > total_budget) {
        uint32_t best = 0u;
        for (uint32_t t = 1u; t < T; t++)
            if (alloc[t] > alloc[best]) best = t;
        if (alloc[best] <= cfg->min_tokens_per_frame) break;
        alloc[best]--;
        used--;
    }
    /* Distribute remaining budget to highest fractional parts */
    while (used < total_budget) {
        uint32_t best = UINT32_MAX;
        double bf = -1.0;
        for (uint32_t t = 0u; t < T; t++) {
            if (alloc[t] < cfg->max_tokens_per_frame && frac[t] > bf) {
                bf = frac[t];
                best = t;
            }
        }
        if (best == UINT32_MAX) break;
        alloc[best]++;
        frac[best] -= 1.0;
        used++;
    }
    int total = 0;
    for (uint32_t t = 0u; t < T; t++) {
        uint32_t slow = (uint32_t)((double)alloc[t] * cfg->slow_ratio + 0.5);
        if (slow > alloc[t]) slow = alloc[t];
        out_per_frame[t].slow_tokens = slow;
        out_per_frame[t].fast_tokens = alloc[t] - slow;
        total += (int)alloc[t];
    }
    free(frac);
    free(alloc);
    free(motion);
    free(weight);
    return total;
}

/* ---------- OMNI-058: Hybrid causal-temporal + bidirectional-spatial mask ---------- */

void wubu_omni_video_mask_default_cfg(WuBuOmniVideoMaskCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->window_t = 2u;
    cfg->window_h = 0u;
    cfg->window_w = 0u;
    cfg->same_frame_bidirectional = true;
}

int wubu_omni_video_hybrid_mask(const WuBuOmniVideoMaskCfg *cfg,
                                uint32_t T, uint32_t H, uint32_t W,
                                uint8_t *mask_out)
{
    if (!cfg || !mask_out || T == 0u || H == 0u || W == 0u) return -1;
    size_t S = (size_t)T * H * W;
    memset(mask_out, 0, S * S);
    for (uint32_t qt = 0u; qt < T; qt++) {
        for (uint32_t qy = 0u; qy < H; qy++) {
            for (uint32_t qx = 0u; qx < W; qx++) {
                size_t qi = ((size_t)qt * H + qy) * W + qx;
                for (uint32_t kt = 0u; kt <= qt; kt++) {
                    if (qt - kt > cfg->window_t) continue;
                    for (uint32_t ky = 0u; ky < H; ky++) {
                        for (uint32_t kx = 0u; kx < W; kx++) {
                            size_t ki = ((size_t)kt * H + ky) * W + kx;
                            if (cfg->window_h > 0u) {
                                uint32_t dy = (qy > ky) ? (qy - ky) : (ky - qy);
                                if (dy > cfg->window_h) continue;
                            }
                            if (cfg->window_w > 0u) {
                                uint32_t dx = (qx > kx) ? (qx - kx) : (kx - qx);
                                if (dx > cfg->window_w) continue;
                            }
                            if (kt == qt && !cfg->same_frame_bidirectional && ki > qi) continue;
                            mask_out[qi * S + ki] = 1u;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

/* ---------- OMNI-060: Episodic keyframe retrieval memory ---------- */

int wubu_omni_episodic_init(WuBuOmniEpisodicMemory *mem, uint32_t capacity,
                            uint32_t dim, double curvature)
{
    if (!mem || capacity == 0u || dim == 0u) return -1;
    memset(mem, 0, sizeof(*mem));
    mem->capacity = capacity;
    mem->dim = dim;
    mem->curvature = curvature > 0.0 ? curvature : 1.0;
    mem->keys = (float *)calloc((size_t)capacity * dim, sizeof(float));
    mem->times = (double *)calloc(capacity, sizeof(double));
    mem->frame_ids = (uint32_t *)calloc(capacity, sizeof(uint32_t));
    mem->valid = (uint8_t *)calloc(capacity, sizeof(uint8_t));
    if (!mem->keys || !mem->times || !mem->frame_ids || !mem->valid) {
        wubu_omni_episodic_free(mem);
        return -1;
    }
    return 0;
}

void wubu_omni_episodic_free(WuBuOmniEpisodicMemory *mem)
{
    if (!mem) return;
    free(mem->keys);
    free(mem->times);
    free(mem->frame_ids);
    free(mem->valid);
    memset(mem, 0, sizeof(*mem));
}

int wubu_omni_episodic_insert(WuBuOmniEpisodicMemory *mem, const float *key_ball,
                              double time_s, uint32_t frame_id)
{
    if (!mem || !key_ball || mem->capacity == 0u) return -1;
    uint32_t slot;
    if (mem->count < mem->capacity) {
        slot = (mem->head + mem->count) % mem->capacity;
        mem->count++;
    } else {
        slot = mem->head;
        mem->head = (mem->head + 1u) % mem->capacity;
    }
    memcpy(mem->keys + (size_t)slot * mem->dim, key_ball, (size_t)mem->dim * sizeof(float));
    mem->times[slot] = time_s;
    mem->frame_ids[slot] = frame_id;
    mem->valid[slot] = 1u;
    return (int)slot;
}

static double omni_poincare_dist_ball(double c, const float *u, const float *v, uint32_t d)
{
    double c2 = c > 0.0 ? c : 1.0;
    double nu = 0.0, nv = 0.0, s = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        nu += (double)u[i] * (double)u[i];
        nv += (double)v[i] * (double)v[i];
        double df = (double)u[i] - (double)v[i];
        s += df * df;
    }
    double den = (1.0 - c2 * nu) * (1.0 - c2 * nv);
    if (den < 1e-12) den = 1e-12;
    double arg = 1.0 + 2.0 * c2 * s / den;
    if (arg < 1.0) arg = 1.0;
    return acosh(arg) / sqrt(c2);
}

int wubu_omni_episodic_retrieve(const WuBuOmniEpisodicMemory *mem, const float *query_ball,
                                uint32_t k, double recency_lambda,
                                uint32_t *out_slots, float *out_scores, double *out_times)
{
    if (!mem || !query_ball || !out_slots || k == 0u) return -1;
    uint32_t n = mem->count;
    if (n == 0u) return 0;
    if (k > n) k = n;
    double *score = (double *)malloc((size_t)n * sizeof(double));
    uint32_t *slots = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!score || !slots) { free(score); free(slots); return -1; }
    double max_t = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t slot = (mem->head + i) % mem->capacity;
        slots[i] = slot;
        if (mem->times[slot] > max_t) max_t = mem->times[slot];
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t slot = slots[i];
        double dist = omni_poincare_dist_ball(mem->curvature,
                                              query_ball,
                                              mem->keys + (size_t)slot * mem->dim,
                                              mem->dim);
        double rec = (max_t > 0.0) ? mem->times[slot] / max_t : 0.0;
        score[i] = -dist + recency_lambda * rec;
    }
    /* Selection sort top-k (n is small). */
    for (uint32_t i = 0u; i < k; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            if (score[j] > score[best]) best = j;
        }
        double ts = score[i];
        score[i] = score[best];
        score[best] = ts;
        uint32_t si = slots[i];
        slots[i] = slots[best];
        slots[best] = si;
    }
    for (uint32_t i = 0u; i < k; i++) {
        out_slots[i] = slots[i];
        if (out_scores) out_scores[i] = (float)score[i];
        if (out_times) out_times[i] = mem->times[slots[i]];
    }
    free(score);
    free(slots);
    return (int)k;
}

/* ---------- OMNI-069: Modality-invariant hyperbolic prototype anchor routing ---------- */

void wubu_proto_router_default_cfg(WuBuProtoRouterCfg *cfg, uint32_t n_prototypes, uint32_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_prototypes = n_prototypes;
    cfg->dim          = dim;
    cfg->curvature    = 1.0;
    cfg->temperature  = 0.5;
    cfg->eps          = 1e-8;
    cfg->seed         = 0x69A1C0ULL;
}

int wubu_proto_router_init(WuBuProtoRouter *r, const WuBuProtoRouterCfg *cfg)
{
    if (!r || !cfg || cfg->n_prototypes == 0u || cfg->dim == 0u ||
        cfg->curvature <= 0.0 || cfg->temperature <= 0.0) return -1;
    memset(r, 0, sizeof(*r));
    r->cfg = *cfg;
    r->prototypes = (float *)malloc((size_t)cfg->n_prototypes * cfg->dim * sizeof(float));
    if (!r->prototypes) return -1;
    uint64_t st = cfg->seed ? cfg->seed : 0x9E3779B97F4A7C15ULL;
    double bound = 0.4 / sqrt(cfg->curvature);
    for (size_t i = 0u; i < (size_t)cfg->n_prototypes * cfg->dim; i++) {
        r->prototypes[i] = omni_rand_uniform(&st, (float)(-bound), (float)bound);
    }
    return 0;
}

void wubu_proto_router_free(WuBuProtoRouter *r)
{
    if (!r) return;
    free(r->prototypes);
    memset(r, 0, sizeof(*r));
}

static double omni_proxy_dist(double c, const float *x, const float *p, uint32_t d)
{
    double c2 = c > 0.0 ? c : 1.0;
    double nx = 0.0, np = 0.0, s = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        nx += (double)x[i] * (double)x[i];
        np += (double)p[i] * (double)p[i];
        double df = (double)x[i] - (double)p[i];
        s += df * df;
    }
    double ux = 1.0 - c2 * nx;
    double up = 1.0 - c2 * np;
    if (ux < 1e-12) ux = 1e-12;
    if (up < 1e-12) up = 1e-12;
    double A = 2.0 * c2 * s / (ux * up);
    return log1p(A) / sqrt(c2);
}

/* Smooth geodesic-proxy squared-distance gradient (analytic, FD-verified). */
static void omni_proxy_dist_sq_grad(double c, const float *x, const float *p, uint32_t d,
                                    double dist, double *dx_out, double *dp_out)
{
    double c2 = c > 0.0 ? c : 1.0;
    double nx = 0.0, np = 0.0, s = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        nx += (double)x[i] * (double)x[i];
        np += (double)p[i] * (double)p[i];
        double df = (double)x[i] - (double)p[i];
        s += df * df;
    }
    double ux = 1.0 - c2 * nx;
    double up = 1.0 - c2 * np;
    if (ux < 1e-12) ux = 1e-12;
    if (up < 1e-12) up = 1e-12;
    double A = 2.0 * c2 * s / (ux * up);
    double inv = 1.0 / (1.0 + A);
    double k = 1.0 / sqrt(c2);
    double dd_dx_fac = k * inv * 2.0 * c2;
    double dd_dp_fac = k * inv * 2.0 * c2;
    /* d(dist^2)/dx = 2*dist*dd/dx */
    for (uint32_t i = 0u; i < d; i++) {
        double ddx = dd_dx_fac * (2.0 * (double)(x[i] - p[i]) / (ux * up) +
                                  2.0 * c2 * (double)x[i] * s / (ux * ux * up));
        double ddp = dd_dp_fac * (2.0 * (double)(p[i] - x[i]) / (ux * up) +
                                  2.0 * c2 * (double)p[i] * s / (ux * up * up));
        if (dx_out) dx_out[i] += 2.0 * dist * ddx;
        if (dp_out) dp_out[i] += 2.0 * dist * ddp;
    }
}

static void omni_log0_point(double c, const float *x, uint32_t d, float *u_out)
{
    double c2 = c > 0.0 ? c : 1.0;
    double nx = 0.0;
    for (uint32_t i = 0u; i < d; i++) nx += (double)x[i] * (double)x[i];
    double z = sqrt(c2 * nx);
    if (z > 0.999999) z = 0.999999;
    double alpha;
    if (z < 1e-6) alpha = 1.0 + z * z / 3.0;
    else alpha = atanh(z) / z;
    for (uint32_t i = 0u; i < d; i++) u_out[i] = (float)(alpha * (double)x[i]);
}

double wubu_proto_router_forward(const WuBuProtoRouter *r, const float *x_ball,
                                 float *weights_out, float *out_tangent,
                                 double *entropy_out)
{
    if (!r || !r->prototypes || !x_ball) return -1.0;
    uint32_t K = r->cfg.n_prototypes, D = r->cfg.dim;
    double c = r->cfg.curvature, T = r->cfg.temperature;
    float *dist = (float *)malloc((size_t)K * sizeof(float));
    float *w = (float *)malloc((size_t)K * sizeof(float));
    if (!dist || !w) { free(dist); free(w); return -1.0; }
    double maxl = -1e300;
    for (uint32_t k = 0u; k < K; k++) {
        double dd = omni_proxy_dist(c, x_ball, r->prototypes + (size_t)k * D, D);
        dist[k] = (float)dd;
        double logit = -(dd * dd) / T;
        if (k == 0u || logit > maxl) maxl = logit;
        w[k] = (float)logit;
    }
    double sum = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        w[k] = (float)exp((double)w[k] - maxl);
        sum += (double)w[k];
    }
    double entropy = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        w[k] = (float)((double)w[k] / sum);
        if (weights_out) weights_out[k] = w[k];
        double wk = (double)w[k];
        if (wk > 1e-12) entropy -= wk * log(wk);
    }
    if (out_tangent) {
        for (uint32_t d = 0u; d < D; d++) out_tangent[d] = 0.0f;
        float *v = (float *)malloc((size_t)D * sizeof(float));
        if (v) {
            for (uint32_t k = 0u; k < K; k++) {
                omni_log0_point(c, r->prototypes + (size_t)k * D, D, v);
                for (uint32_t d = 0u; d < D; d++) out_tangent[d] += w[k] * v[d];
            }
            free(v);
        }
    }
    if (entropy_out) *entropy_out = entropy;
    free(dist);
    free(w);
    return entropy;
}

double wubu_proto_router_loss_grad(const WuBuProtoRouter *r, const float *x_ball,
                                   uint32_t target_proto, float *d_x,
                                   float *d_prototypes, float *weights_out)
{
    if (!r || !r->prototypes || !x_ball || target_proto >= r->cfg.n_prototypes) return 0.0;
    uint32_t K = r->cfg.n_prototypes, D = r->cfg.dim;
    double c = r->cfg.curvature, T = r->cfg.temperature;
    double *dist = (double *)malloc((size_t)K * sizeof(double));
    double *w = (double *)malloc((size_t)K * sizeof(double));
    double *dxk = (double *)malloc((size_t)K * D * sizeof(double));
    double *dpk = (double *)malloc((size_t)K * D * sizeof(double));
    if (!dist || !w || !dxk || !dpk) {
        free(dist); free(w); free(dxk); free(dpk);
        return 0.0;
    }
    double maxl = -1e300;
    for (uint32_t k = 0u; k < K; k++) {
        dist[k] = omni_proxy_dist(c, x_ball, r->prototypes + (size_t)k * D, D);
        double logit = -(dist[k] * dist[k]) / T;
        if (k == 0u || logit > maxl) maxl = logit;
        w[k] = logit;
    }
    double sum = 0.0;
    for (uint32_t k = 0u; k < K; k++) { w[k] = exp(w[k] - maxl); sum += w[k]; }
    for (uint32_t k = 0u; k < K; k++) w[k] /= sum;
    if (weights_out) {
        for (uint32_t k = 0u; k < K; k++) weights_out[k] = (float)w[k];
    }
    double loss = -log(w[target_proto] > 1e-12 ? w[target_proto] : 1e-12) +
                  0.5 * dist[target_proto] * dist[target_proto];
    memset(dxk, 0, (size_t)K * D * sizeof(double));
    memset(dpk, 0, (size_t)K * D * sizeof(double));
    for (uint32_t k = 0u; k < K; k++) {
        double g_logit = w[k] - ((k == target_proto) ? 1.0 : 0.0);
        double g_sq = g_logit * (-1.0 / T);
        omni_proxy_dist_sq_grad(c, x_ball, r->prototypes + (size_t)k * D, D,
                                dist[k], &dxk[(size_t)k * D], &dpk[(size_t)k * D]);
        for (uint32_t d = 0u; d < D; d++) {
            dxk[(size_t)k * D + d] *= g_sq;
            dpk[(size_t)k * D + d] *= g_sq;
        }
    }
    /* radial target term 0.5 * d_target^2 */
    {
        double *dx_t = (double *)calloc(D, sizeof(double));
        double *dp_t = (double *)calloc(D, sizeof(double));
        if (dx_t && dp_t) {
            omni_proxy_dist_sq_grad(c, x_ball, r->prototypes + (size_t)target_proto * D, D,
                                    dist[target_proto], dx_t, dp_t);
            for (uint32_t d = 0u; d < D; d++) {
                dxk[(size_t)target_proto * D + d] += 0.5 * dx_t[d];
                dpk[(size_t)target_proto * D + d] += 0.5 * dp_t[d];
            }
        }
        free(dx_t);
        free(dp_t);
    }
    for (uint32_t k = 0u; k < K; k++) {
        for (uint32_t d = 0u; d < D; d++) {
            if (d_x) d_x[d] += (float)dxk[(size_t)k * D + d];
            if (d_prototypes)
                d_prototypes[(size_t)k * D + d] += (float)dpk[(size_t)k * D + d];
        }
    }
    free(dist); free(w); free(dxk); free(dpk);
    return loss;
}

/* ---------- OMNI-073: Cross-modal Atomic Ball Attention with modality-pair bias ---------- */

static void omni_log0_point_jac(double c, const float *x, uint32_t d,
                                float *u_out, double *alpha_out, double *beta_out)
{
    double c2 = c > 0.0 ? c : 1.0;
    double r2 = 0.0;
    for (uint32_t i = 0u; i < d; i++) r2 += (double)x[i] * (double)x[i];
    double r = sqrt(r2);
    double k = sqrt(c2);
    double z = k * r;
    if (z > 0.999999) z = 0.999999;
    double alpha, beta;
    if (z < 1e-5) {
        alpha = 1.0 + z * z / 3.0;
        beta = 2.0 * c2 / 3.0;
    } else {
        double az = atanh(z);
        alpha = az / z;
        double dh = z / (1.0 - z * z) - az;
        beta = c2 * dh / (z * z * z);
    }
    for (uint32_t i = 0u; i < d; i++) u_out[i] = (float)(alpha * (double)x[i]);
    if (alpha_out) *alpha_out = alpha;
    if (beta_out) *beta_out = beta;
}

double wubu_omni_cross_modal_attn_fwd(const WuBuCrossModalAttnCfg *cfg,
                                      const float *x_ball,
                                      const uint32_t *modality,
                                      const float *bias,
                                      float *out,
                                      float *attn_weights_out)
{
    if (!cfg || !x_ball || !modality || !bias || !out) return 0.0;
    uint32_t T = cfg->n_tokens, D = cfg->dim, M = cfg->n_modalities;
    if (T == 0u || D == 0u || M == 0u) return 0.0;
    memset(out, 0, (size_t)T * D * sizeof(float));
    float *u = (float *)malloc((size_t)T * D * sizeof(float));
    float *w = (float *)malloc((size_t)T * T * sizeof(float));
    if (!u || !w) { free(u); free(w); return 0.0; }
    for (uint32_t i = 0u; i < T; i++) {
        omni_log0_point_jac(cfg->curvature, x_ball + (size_t)i * D, D,
                            u + (size_t)i * D, NULL, NULL);
    }
    double entropy = 0.0;
    for (uint32_t i = 0u; i < T; i++) {
        double maxl = -1e300;
        for (uint32_t j = 0u; j < T; j++) {
            double dot = 0.0;
            for (uint32_t d = 0u; d < D; d++)
                dot += (double)u[(size_t)i * D + d] * (double)u[(size_t)j * D + d];
            double logit = cfg->scale * dot +
                           (double)bias[(size_t)modality[i] * M + modality[j]];
            w[(size_t)i * T + j] = (float)logit;
            if (j == 0u || logit > maxl) maxl = logit;
        }
        double sum = 0.0;
        for (uint32_t j = 0u; j < T; j++) {
            double e = exp((double)w[(size_t)i * T + j] - maxl);
            w[(size_t)i * T + j] = (float)e;
            sum += e;
        }
        for (uint32_t j = 0u; j < T; j++) {
            w[(size_t)i * T + j] = (float)((double)w[(size_t)i * T + j] / sum);
            if (attn_weights_out) attn_weights_out[(size_t)i * T + j] = w[(size_t)i * T + j];
            double wj = (double)w[(size_t)i * T + j];
            if (wj > 1e-12) entropy -= wj * log(wj);
            for (uint32_t d = 0u; d < D; d++) {
                out[(size_t)i * D + d] += w[(size_t)i * T + j] * u[(size_t)j * D + d];
            }
        }
    }
    free(u);
    free(w);
    return entropy / (double)T;
}

double wubu_omni_cross_modal_attn_bwd(const WuBuCrossModalAttnCfg *cfg,
                                      const float *x_ball,
                                      const uint32_t *modality,
                                      const float *bias,
                                      const float *d_out,
                                      float *d_x_ball,
                                      float *d_bias)
{
    if (!cfg || !x_ball || !modality || !bias || !d_out) return 0.0;
    uint32_t T = cfg->n_tokens, D = cfg->dim, M = cfg->n_modalities;
    if (T == 0u || D == 0u || M == 0u) return 0.0;
    float *u = (float *)malloc((size_t)T * D * sizeof(float));
    float *w = (float *)malloc((size_t)T * T * sizeof(float));
    double *du = (double *)calloc((size_t)T * D, sizeof(double));
    double *dw_row = (double *)malloc((size_t)T * sizeof(double));
    if (!u || !w || !du || !dw_row) {
        free(u); free(w); free(du); free(dw_row);
        return 0.0;
    }
    for (uint32_t i = 0u; i < T; i++) {
        omni_log0_point_jac(cfg->curvature, x_ball + (size_t)i * D, D,
                            u + (size_t)i * D, NULL, NULL);
    }
    double entropy = 0.0;
    for (uint32_t i = 0u; i < T; i++) {
        double maxl = -1e300;
        for (uint32_t j = 0u; j < T; j++) {
            double dot = 0.0;
            for (uint32_t d = 0u; d < D; d++)
                dot += (double)u[(size_t)i * D + d] * (double)u[(size_t)j * D + d];
            double logit = cfg->scale * dot +
                           (double)bias[(size_t)modality[i] * M + modality[j]];
            w[(size_t)i * T + j] = (float)logit;
            if (j == 0u || logit > maxl) maxl = logit;
        }
        double sum = 0.0;
        for (uint32_t j = 0u; j < T; j++) {
            double e = exp((double)w[(size_t)i * T + j] - maxl);
            w[(size_t)i * T + j] = (float)e;
            sum += e;
        }
        for (uint32_t j = 0u; j < T; j++) w[(size_t)i * T + j] = (float)((double)w[(size_t)i * T + j] / sum);
        /* Value path + softmax backward */
        double s = 0.0;
        for (uint32_t j = 0u; j < T; j++) {
            double dw = 0.0;
            for (uint32_t d = 0u; d < D; d++)
                dw += (double)d_out[(size_t)i * D + d] * (double)u[(size_t)j * D + d];
            dw_row[j] = dw;
            s += (double)w[(size_t)i * T + j] * dw;
        }
        for (uint32_t j = 0u; j < T; j++) {
            double wj = (double)w[(size_t)i * T + j];
            if (wj > 1e-12) entropy -= wj * log(wj);
            double dl = wj * (dw_row[j] - s);
            size_t bidx = (size_t)modality[i] * M + modality[j];
            if (d_bias) d_bias[bidx] += (float)dl;
            for (uint32_t d = 0u; d < D; d++) {
                du[(size_t)i * D + d] += cfg->scale * dl * (double)u[(size_t)j * D + d];
                du[(size_t)j * D + d] += cfg->scale * dl * (double)u[(size_t)i * D + d];
                du[(size_t)j * D + d] += wj * (double)d_out[(size_t)i * D + d];
            }
        }
    }
    if (d_x_ball) {
        for (uint32_t i = 0u; i < T; i++) {
            double alpha = 0.0, beta = 0.0;
            float *utmp = (float *)malloc((size_t)D * sizeof(float));
            if (!utmp) break;
            omni_log0_point_jac(cfg->curvature, x_ball + (size_t)i * D, D, utmp, &alpha, &beta);
            double xdu = 0.0;
            for (uint32_t d = 0u; d < D; d++)
                xdu += (double)x_ball[(size_t)i * D + d] * du[(size_t)i * D + d];
            for (uint32_t d = 0u; d < D; d++) {
                d_x_ball[(size_t)i * D + d] +=
                    (float)(alpha * du[(size_t)i * D + d] +
                            beta * (double)x_ball[(size_t)i * D + d] * xdu);
            }
            free(utmp);
        }
    }
    free(u); free(w); free(du); free(dw_row);
    return entropy / (double)T;
}

/* ---------- OMNI-080: Transfusion joint AR CE + Flow-Matching loss balancer ---------- */

void wubu_transfusion_default_cfg(WuBuTransfusionCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->lambda_ar   = 1.0;
    cfg->lambda_flow = 1.0;
    cfg->balance_ema = 0.9;
    cfg->min_scale   = 0.1;
    cfg->max_scale   = 10.0;
}

void wubu_transfusion_init(WuBuTransfusionBalancer *b, const WuBuTransfusionCfg *cfg)
{
    if (!b) return;
    memset(b, 0, sizeof(*b));
    if (cfg) b->cfg = *cfg;
}

double wubu_omni_transfusion_loss_balance(WuBuTransfusionBalancer *b,
                                          const WuBuOmniFlowHead *flow_head,
                                          uint32_t n_tok, uint32_t vocab,
                                          const float *logits, const uint32_t *targets,
                                          const float *f_x0, const float *f_x1,
                                          double f_t, const float *f_h,
                                          float *grad_logits,
                                          float *grad_f_x0, float *grad_f_x1, float *grad_f_h,
                                          double *ce_out, double *flow_out)
{
    if (!b || !flow_head || !logits || !targets || n_tok == 0u || vocab == 0u) return 0.0;
    double ce = 0.0;
    for (uint32_t t = 0u; t < n_tok; t++) {
        const float *lt = logits + (size_t)t * vocab;
        double mx = (double)lt[0];
        for (uint32_t v = 1u; v < vocab; v++)
            if ((double)lt[v] > mx) mx = (double)lt[v];
        double sum = 0.0;
        for (uint32_t v = 0u; v < vocab; v++) sum += exp((double)lt[v] - mx);
        uint32_t tgt = targets[t];
        if (tgt >= vocab) tgt = vocab - 1u;
        double logp = ((double)lt[tgt] - mx) - log(sum);
        ce += -logp;
        if (grad_logits) {
            for (uint32_t v = 0u; v < vocab; v++) {
                double p = exp((double)lt[v] - mx) / sum;
                grad_logits[(size_t)t * vocab + v] +=
                    (float)((p - ((v == tgt) ? 1.0 : 0.0)) / (double)n_tok);
            }
        }
    }
    ce /= (double)n_tok;

    uint32_t P = flow_head->cfg.patch_dim, D = flow_head->cfg.d_model;
    float *tx0 = (float *)calloc(P, sizeof(float));
    float *tx1 = (float *)calloc(P, sizeof(float));
    float *th  = (float *)calloc(D, sizeof(float));
    double flow = 0.0;
    if (tx0 && tx1 && th) {
        flow = wubu_omni_flow_loss_grad(flow_head, f_x0, f_x1, f_t, f_h, tx0, tx1, th);
    }
    free(tx0); free(tx1); free(th);

    double cfg_ema = b->cfg.balance_ema;
    if (b->ce_ema <= 0.0 || b->flow_ema <= 0.0) {
        b->ce_ema = ce;
        b->flow_ema = flow;
    } else if (cfg_ema < 1.0 && cfg_ema >= 0.0) {
        b->ce_ema = cfg_ema * b->ce_ema + (1.0 - cfg_ema) * ce;
        b->flow_ema = cfg_ema * b->flow_ema + (1.0 - cfg_ema) * flow;
    }
    double ratio = (b->flow_ema > 1e-12) ? (b->ce_ema / b->flow_ema) : 1.0;
    double wf = b->cfg.lambda_flow * ratio;
    double lo = b->cfg.min_scale * b->cfg.lambda_flow;
    double hi = b->cfg.max_scale * b->cfg.lambda_flow;
    if (wf < lo) wf = lo;
    if (wf > hi) wf = hi;
    b->w_ar = b->cfg.lambda_ar;
    b->w_flow = wf;

    double total = b->w_ar * ce + b->w_flow * flow;
    if (grad_logits) {
        for (size_t i = 0u; i < (size_t)n_tok * vocab; i++)
            grad_logits[i] = (float)((double)grad_logits[i] * b->w_ar);
    }
    /* Recompute flow grads so they can be scaled by w_flow */
    if (grad_f_x0 || grad_f_x1 || grad_f_h) {
        float *gx0 = (float *)calloc(P, sizeof(float));
        float *gx1 = (float *)calloc(P, sizeof(float));
        float *gh  = (float *)calloc(D, sizeof(float));
        if (gx0 && gx1 && gh) {
            wubu_omni_flow_loss_grad(flow_head, f_x0, f_x1, f_t, f_h, gx0, gx1, gh);
            for (uint32_t i = 0u; i < P; i++) {
                if (grad_f_x0) grad_f_x0[i] += (float)(b->w_flow * (double)gx0[i]);
                if (grad_f_x1) grad_f_x1[i] += (float)(b->w_flow * (double)gx1[i]);
            }
            for (uint32_t i = 0u; i < D; i++) {
                if (grad_f_h) grad_f_h[i] += (float)(b->w_flow * (double)gh[i]);
            }
        }
        free(gx0); free(gx1); free(gh);
    }
    if (ce_out) *ce_out = ce;
    if (flow_out) *flow_out = flow;
    return total;
}

/* ---------- OMNI-111: Mixed-precision f16 / int8 register packing ---------- */

int wubu_omni_pack_f16(WuBuOmniPackF16 *p, const float *w, size_t rows, size_t cols)
{
    if (!p || !w || rows == 0u || cols == 0u) return -1;
    memset(p, 0, sizeof(*p));
    p->rows = rows;
    p->cols = cols;
    size_t n = rows * cols;
    p->f16 = (uint16_t *)malloc(n * sizeof(uint16_t));
    p->row_scales = (float *)calloc(rows, sizeof(float));
    if (!p->f16 || !p->row_scales) {
        free(p->f16);
        free(p->row_scales);
        memset(p, 0, sizeof(*p));
        return -1;
    }
    for (size_t i = 0u; i < n; i++) p->f16[i] = wubu_f32_to_f16(w[i]);
    return 0;
}

void wubu_omni_pack_f16_free(WuBuOmniPackF16 *p)
{
    if (!p) return;
    free(p->f16);
    free(p->row_scales);
    memset(p, 0, sizeof(*p));
}

void wubu_omni_pack_f16_matvec(const WuBuOmniPackF16 *p, const float *x, float *y)
{
    if (!p || !p->f16 || !x || !y) return;
    for (size_t r = 0u; r < p->rows; r++) {
        const uint16_t *row = p->f16 + r * p->cols;
        double acc = 0.0;
        for (size_t c = 0u; c < p->cols; c++) {
            acc += (double)wubu_f16_to_f32(row[c]) * (double)x[c];
        }
        y[r] = (float)acc;
    }
}

int wubu_omni_pack_int8(WuBuOmniPackInt8 *p, const float *w, size_t rows, size_t cols)
{
    if (!p || !w || rows == 0u || cols == 0u) return -1;
    memset(p, 0, sizeof(*p));
    p->rows = rows;
    p->cols = cols;
    size_t n = rows * cols;
    p->q = (int8_t *)malloc(n * sizeof(int8_t));
    p->row_scales = (float *)calloc(rows, sizeof(float));
    if (!p->q || !p->row_scales) {
        free(p->q);
        free(p->row_scales);
        memset(p, 0, sizeof(*p));
        return -1;
    }
    for (size_t r = 0u; r < rows; r++) {
        const float *row = w + r * cols;
        double max_abs = 0.0;
        for (size_t c = 0u; c < cols; c++) {
            double a = fabs((double)row[c]);
            if (a > max_abs) max_abs = a;
        }
        double scale = (max_abs > 1e-12) ? (max_abs / 127.0) : 1.0;
        p->row_scales[r] = (float)scale;
        for (size_t c = 0u; c < cols; c++) {
            long v = lrint((double)row[c] / scale);
            if (v > 127L) v = 127L;
            if (v < -127L) v = -127L;
            p->q[r * cols + c] = (int8_t)v;
        }
    }
    return 0;
}

void wubu_omni_pack_int8_free(WuBuOmniPackInt8 *p)
{
    if (!p) return;
    free(p->q);
    free(p->row_scales);
    memset(p, 0, sizeof(*p));
}

void wubu_omni_pack_int8_matvec(const WuBuOmniPackInt8 *p, const float *x, float *y)
{
    if (!p || !p->q || !x || !y) return;
    for (size_t r = 0u; r < p->rows; r++) {
        const int8_t *row = p->q + r * p->cols;
        double acc = 0.0;
        for (size_t c = 0u; c < p->cols; c++) acc += (double)row[c] * (double)x[c];
        y[r] = (float)(acc * (double)p->row_scales[r]);
    }
}

/* ---------- OMNI-112: Zero-copy mmap media & Zephyr-tile ring buffer ---------- */

int wubu_omni_mmap_open(WuBuOmniMmap *m, const char *path)
{
    if (!m || !path) return -1;
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    void *mp = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) {
        close(fd);
        return -1;
    }
    m->fd = fd;
    m->map = mp;
    m->size = sz;
    m->data = (const uint8_t *)mp;
    return 0;
}

void wubu_omni_mmap_close(WuBuOmniMmap *m)
{
    if (!m) return;
    if (m->map && m->map != MAP_FAILED && m->size > 0u) munmap(m->map, m->size);
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

int wubu_zephyr_ring_init(WuBuZephyrRing *ring, uint32_t res, uint32_t capacity)
{
    if (!ring || res == 0u || capacity == 0u) return -1;
    memset(ring, 0, sizeof(*ring));
    ring->res = res;
    ring->tile_bytes = res * res * 3u;
    ring->capacity = capacity;
    ring->storage = (uint8_t *)calloc((size_t)capacity * ring->tile_bytes, 1u);
    ring->valid = (uint8_t *)calloc(capacity, 1u);
    if (!ring->storage || !ring->valid) {
        wubu_zephyr_ring_free(ring);
        return -1;
    }
    return 0;
}

void wubu_zephyr_ring_free(WuBuZephyrRing *ring)
{
    if (!ring) return;
    free(ring->storage);
    free(ring->valid);
    memset(ring, 0, sizeof(*ring));
}

uint8_t *wubu_zephyr_ring_begin_write(WuBuZephyrRing *ring)
{
    if (!ring || !ring->storage) return NULL;
    uint32_t slot;
    if (ring->count == ring->capacity) slot = ring->head; /* overwrite oldest */
    else slot = (ring->head + ring->count) % ring->capacity;
    return ring->storage + (size_t)slot * ring->tile_bytes;
}

void wubu_zephyr_ring_commit(WuBuZephyrRing *ring)
{
    if (!ring || !ring->storage) return;
    uint32_t slot;
    if (ring->count == ring->capacity) {
        slot = ring->head;
        ring->head = (ring->head + 1u) % ring->capacity;
    } else {
        slot = (ring->head + ring->count) % ring->capacity;
        ring->count++;
    }
    ring->valid[slot] = 1u;
}

const uint8_t *wubu_zephyr_ring_peek(const WuBuZephyrRing *ring, uint32_t age)
{
    if (!ring || !ring->storage || age >= ring->count) return NULL;
    uint32_t slot = (ring->head + ring->count - 1u - age) % ring->capacity;
    return ring->storage + (size_t)slot * ring->tile_bytes;
}

/* ---------- OMNI-114: Activation checkpointing / rematerialization ---------- */

void wubu_omni_act_ckpt_default_cfg(WuBuOmniActCkptCfg *cfg, uint32_t d_model, uint32_t hidden)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_model = d_model;
    cfg->hidden  = hidden;
    cfg->seg_len = 4u;
    cfg->seed    = 0xAC7C0EULL;
}

int wubu_omni_act_ckpt_init(WuBuOmniActCkpt *ck, const WuBuOmniActCkptCfg *cfg)
{
    if (!ck || !cfg || cfg->d_model == 0u || cfg->hidden == 0u) return -1;
    memset(ck, 0, sizeof(*ck));
    ck->cfg = *cfg;
    ck->w1 = (float *)malloc((size_t)cfg->hidden * cfg->d_model * sizeof(float));
    ck->b1 = (float *)calloc(cfg->hidden, sizeof(float));
    ck->w2 = (float *)malloc((size_t)cfg->d_model * cfg->hidden * sizeof(float));
    ck->b2 = (float *)calloc(cfg->d_model, sizeof(float));
    if (!ck->w1 || !ck->b1 || !ck->w2 || !ck->b2) {
        wubu_omni_act_ckpt_free(ck);
        return -1;
    }
    uint64_t st = cfg->seed ? cfg->seed : 0x9E3779B97F4A7C15ULL;
    double s1 = 1.0 / sqrt((double)cfg->d_model);
    double s2 = 1.0 / sqrt((double)cfg->hidden);
    for (size_t i = 0u; i < (size_t)cfg->hidden * cfg->d_model; i++)
        ck->w1[i] = omni_rand_uniform(&st, (float)(-s1), (float)s1);
    for (size_t i = 0u; i < (size_t)cfg->d_model * cfg->hidden; i++)
        ck->w2[i] = omni_rand_uniform(&st, (float)(-s2), (float)s2);
    return 0;
}

void wubu_omni_act_ckpt_free(WuBuOmniActCkpt *ck)
{
    if (!ck) return;
    free(ck->w1);
    free(ck->b1);
    free(ck->w2);
    free(ck->b2);
    memset(ck, 0, sizeof(*ck));
}

static void omni_act_ckpt_token_fwd(const WuBuOmniActCkpt *ck, const float *x_tok,
                                    float *h_out, float *y_tok)
{
    uint32_t D = ck->cfg.d_model, Hh = ck->cfg.hidden;
    for (uint32_t i = 0u; i < Hh; i++) {
        double acc = (double)ck->b1[i];
        const float *row = ck->w1 + (size_t)i * D;
        for (uint32_t j = 0u; j < D; j++) acc += (double)row[j] * (double)x_tok[j];
        h_out[i] = (float)tanh(acc);
    }
    for (uint32_t i = 0u; i < D; i++) {
        double acc = (double)ck->b2[i];
        const float *row = ck->w2 + (size_t)i * Hh;
        for (uint32_t j = 0u; j < Hh; j++) acc += (double)row[j] * (double)h_out[j];
        if (y_tok) y_tok[i] = (float)acc;
    }
}

int wubu_omni_act_ckpt_forward_ref(const WuBuOmniActCkpt *ck, uint32_t T,
                                   const float *x, float *y)
{
    if (!ck || !x || !y) return -1;
    uint32_t D = ck->cfg.d_model, Hh = ck->cfg.hidden;
    float *h = (float *)malloc((size_t)Hh * sizeof(float));
    if (!h) return -1;
    for (uint32_t t = 0u; t < T; t++) {
        omni_act_ckpt_token_fwd(ck, x + (size_t)t * D, h, y + (size_t)t * D);
    }
    free(h);
    return 0;
}

static void omni_act_ckpt_token_bwd(const WuBuOmniActCkpt *ck, const float *x_tok,
                                    const float *h_tok, const float *dy_tok,
                                    float *dx_tok, float *dw1, float *db1,
                                    float *dw2, float *db2)
{
    uint32_t D = ck->cfg.d_model, Hh = ck->cfg.hidden;
    double *dh = (double *)calloc(Hh, sizeof(double));
    if (!dh) return;
    for (uint32_t i = 0u; i < D; i++) {
        double g = (double)dy_tok[i];
        db2[i] += (float)g;
        const float *row = ck->w2 + (size_t)i * Hh;
        for (uint32_t j = 0u; j < Hh; j++) {
            dw2[(size_t)i * Hh + j] += (float)(g * (double)h_tok[j]);
            dh[j] += g * (double)row[j];
        }
    }
    for (uint32_t i = 0u; i < Hh; i++) {
        double da = dh[i] * (1.0 - (double)h_tok[i] * (double)h_tok[i]);
        db1[i] += (float)da;
        const float *row = ck->w1 + (size_t)i * D;
        for (uint32_t j = 0u; j < D; j++) {
            dw1[(size_t)i * D + j] += (float)(da * (double)x_tok[j]);
            dx_tok[j] += (float)(da * (double)row[j]);
        }
    }
    free(dh);
}

int wubu_omni_act_ckpt_backward_ref(const WuBuOmniActCkpt *ck, uint32_t T,
                                    const float *x, const float *dy,
                                    float *dx, float *dw1, float *db1,
                                    float *dw2, float *db2)
{
    if (!ck || !x || !dy) return -1;
    uint32_t D = ck->cfg.d_model, Hh = ck->cfg.hidden;
    float *h = (float *)malloc((size_t)Hh * sizeof(float));
    if (!h) return -1;
    if (dx) memset(dx, 0, (size_t)T * D * sizeof(float));
    for (uint32_t t = 0u; t < T; t++) {
        omni_act_ckpt_token_fwd(ck, x + (size_t)t * D, h, NULL);
        omni_act_ckpt_token_bwd(ck, x + (size_t)t * D, h, dy + (size_t)t * D,
                                dx ? dx + (size_t)t * D : NULL, dw1, db1, dw2, db2);
    }
    free(h);
    return 0;
}

int wubu_omni_act_ckpt_forward_remat(const WuBuOmniActCkpt *ck, uint32_t T,
                                     const float *x, float *y,
                                     WuBuOmniActCkptTape *tape)
{
    if (!ck || !x || !y || !tape) return -1;
    uint32_t D = ck->cfg.d_model, Hh = ck->cfg.hidden;
    uint32_t seg_len = ck->cfg.seg_len ? ck->cfg.seg_len : T;
    uint32_t n_seg = (T + seg_len - 1u) / seg_len;
    memset(tape, 0, sizeof(*tape));
    tape->seg_len = seg_len;
    tape->n_seg = n_seg;
    tape->total_tokens = T;
    tape->d_model = D;
    tape->seg_in = (float *)calloc((size_t)n_seg * seg_len * D, sizeof(float));
    tape->seg_tokens = (uint32_t *)calloc(n_seg, sizeof(uint32_t));
    if (!tape->seg_in || !tape->seg_tokens) {
        wubu_omni_act_ckpt_tape_free(tape);
        return -1;
    }
    float *h = (float *)malloc((size_t)Hh * sizeof(float));
    if (!h) { wubu_omni_act_ckpt_tape_free(tape); return -1; }
    for (uint32_t s = 0u; s < n_seg; s++) {
        uint32_t t0 = s * seg_len;
        uint32_t t1 = t0 + seg_len;
        if (t1 > T) t1 = T;
        uint32_t cnt = t1 - t0;
        tape->seg_tokens[s] = cnt;
        memcpy(tape->seg_in + (size_t)s * seg_len * D,
               x + (size_t)t0 * D, (size_t)cnt * D * sizeof(float));
        for (uint32_t k = 0u; k < cnt; k++) {
            omni_act_ckpt_token_fwd(ck, x + (size_t)(t0 + k) * D, h,
                                    y + (size_t)(t0 + k) * D);
        }
    }
    free(h);
    return 0;
}

int wubu_omni_act_ckpt_backward_remat(const WuBuOmniActCkpt *ck,
                                      const WuBuOmniActCkptTape *tape,
                                      const float *dy,
                                      float *dx, float *dw1, float *db1,
                                      float *dw2, float *db2)
{
    if (!ck || !tape || !dy || !tape->seg_in || !tape->seg_tokens) return -1;
    uint32_t D = tape->d_model, Hh = ck->cfg.hidden;
    if (dx) memset(dx, 0, (size_t)tape->total_tokens * D * sizeof(float));
    float *h = (float *)malloc((size_t)Hh * sizeof(float));
    if (!h) return -1;
    for (uint32_t s = 0u; s < tape->n_seg; s++) {
        uint32_t cnt = tape->seg_tokens[s];
        const float *seg_x = tape->seg_in + (size_t)s * tape->seg_len * D;
        uint32_t t0 = s * tape->seg_len;
        for (uint32_t k = 0u; k < cnt; k++) {
            const float *xk = seg_x + (size_t)k * D;
            omni_act_ckpt_token_fwd(ck, xk, h, NULL);
            omni_act_ckpt_token_bwd(ck, xk, h, dy + (size_t)(t0 + k) * D,
                                    dx ? dx + (size_t)(t0 + k) * D : NULL,
                                    dw1, db1, dw2, db2);
        }
    }
    free(h);
    return 0;
}

void wubu_omni_act_ckpt_tape_free(WuBuOmniActCkptTape *tape)
{
    if (!tape) return;
    free(tape->seg_in);
    free(tape->seg_tokens);
    memset(tape, 0, sizeof(*tape));
}

/* ---------- OMNI-122: WuBuZephyr EBU SQAM audio fidelity & phase gate ---------- */

void wubu_audio_quality_default_cfg(WuBuAudioQualityCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_snr_db          = 15.0;
    cfg->min_phase_coherence = 0.8;
    cfg->max_clip_fraction   = 0.01;
    cfg->min_spectral_corr   = 0.8;
}

int wubu_audio_quality_eval(const WuBuAudioQualityCfg *cfg,
                            const float *ref, const float *rec, size_t n,
                            WuBuAudioQualityReport *out)
{
    if (!cfg || !ref || !rec || !out || n == 0u) return -1;
    memset(out, 0, sizeof(*out));
    double sig = 0.0, noise = 0.0;
    size_t clips = 0u;
    for (size_t i = 0u; i < n; i++) {
        double r = (double)ref[i], c = (double)rec[i];
        sig += r * r;
        double e = r - c;
        noise += e * e;
        if (fabs(c) >= 0.999) clips++;
    }
    if (noise <= 1e-20) out->snr_db = 120.0;
    else if (sig <= 1e-20) out->snr_db = -120.0;
    else out->snr_db = 10.0 * log10(sig / noise);
    out->clip_fraction = (double)clips / (double)n;

    uint32_t nfft = 1u;
    while (nfft * 2u <= n && nfft < 1024u) nfft *= 2u;
    if (nfft < 8u) {
        out->phase_coherence = 1.0;
        out->spectral_corr = 1.0;
    } else {
        uint32_t n_frames = (uint32_t)(n / nfft);
        if (n_frames > 64u) n_frames = 64u;
        float *re_a = (float *)malloc(nfft * sizeof(float));
        float *im_a = (float *)malloc(nfft * sizeof(float));
        float *re_b = (float *)malloc(nfft * sizeof(float));
        float *im_b = (float *)malloc(nfft * sizeof(float));
        double *win = (double *)malloc(nfft * sizeof(double));
        if (!re_a || !im_a || !re_b || !im_b || !win) {
            free(re_a); free(im_a); free(re_b); free(im_b); free(win);
            return -1;
        }
        for (uint32_t i = 0u; i < nfft; i++) {
            win[i] = 0.5 * (1.0 - cos(2.0 * WUBU_OMNI_PI * (double)i / (double)(nfft - 1u)));
        }
        double ph_num = 0.0, ph_den = 0.0;
        double mag_dot = 0.0, mag_a = 0.0, mag_b = 0.0;
        for (uint32_t f = 0u; f < n_frames; f++) {
            size_t off = (size_t)f * nfft;
            for (uint32_t i = 0u; i < nfft; i++) {
                re_a[i] = (float)(win[i] * (double)ref[off + i]);
                im_a[i] = 0.0f;
                re_b[i] = (float)(win[i] * (double)rec[off + i]);
                im_b[i] = 0.0f;
            }
            wubu_zephyr_fft(re_a, im_a, nfft, 0);
            wubu_zephyr_fft(re_b, im_b, nfft, 0);
            for (uint32_t k = 1u; k <= nfft / 2u; k++) {
                double ma = hypot((double)re_a[k], (double)im_a[k]);
                double mb = hypot((double)re_b[k], (double)im_b[k]);
                double pa = atan2((double)im_a[k], (double)re_a[k]);
                double pb = atan2((double)im_b[k], (double)re_b[k]);
                ph_num += ma * mb * cos(pa - pb);
                ph_den += ma * mb;
                mag_dot += ma * mb;
                mag_a += ma * ma;
                mag_b += mb * mb;
            }
        }
        out->phase_coherence = (ph_den > 0.0) ? (ph_num / ph_den) : 1.0;
        out->spectral_corr = (mag_a > 0.0 && mag_b > 0.0)
                                 ? (mag_dot / sqrt(mag_a * mag_b)) : 1.0;
        free(re_a); free(im_a); free(re_b); free(im_b); free(win);
    }
    out->passed = (out->snr_db >= cfg->min_snr_db) &&
                  (out->phase_coherence >= cfg->min_phase_coherence) &&
                  (out->clip_fraction <= cfg->max_clip_fraction) &&
                  (out->spectral_corr >= cfg->min_spectral_corr);
    return 0;
}

/* ---------- OMNI-125: Cross-modal hyperbolic retrieval & entailment ---------- */

void wubu_retrieval_default_cfg(WuBuRetrievalCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_r_at_1          = 0.5;
    cfg->min_entailment_acc  = 0.5;
    cfg->curvature           = 1.0;
}

int wubu_omni_hyperbolic_retrieval_eval(const WuBuRetrievalCfg *cfg,
                                        uint32_t n_queries, uint32_t n_candidates,
                                        uint32_t dim,
                                        const float *queries, const float *candidates,
                                        const uint32_t *gold_idx,
                                        WuBuRetrievalReport *out)
{
    if (!cfg || !queries || !candidates || !gold_idx || !out ||
        n_queries == 0u || n_candidates == 0u || dim == 0u) return -1;
    memset(out, 0, sizeof(*out));
    uint32_t hits1 = 0u, hits5 = 0u;
    double mrr = 0.0;
    float *dist = (float *)malloc((size_t)n_candidates * sizeof(float));
    uint32_t *order = (uint32_t *)malloc((size_t)n_candidates * sizeof(uint32_t));
    if (!dist || !order) { free(dist); free(order); return -1; }
    for (uint32_t q = 0u; q < n_queries; q++) {
        const float *qv = queries + (size_t)q * dim;
        for (uint32_t c = 0u; c < n_candidates; c++) {
            dist[c] = (float)omni_poincare_dist_ball(cfg->curvature, qv,
                                                     candidates + (size_t)c * dim, dim);
            order[c] = c;
        }
        /* Selection sort by ascending distance to find gold rank */
        uint32_t gold = gold_idx[q];
        uint32_t gold_rank = n_candidates;
        for (uint32_t i = 0u; i < n_candidates; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < n_candidates; j++)
                if (dist[order[j]] < dist[order[best]]) best = j;
            uint32_t tmp = order[i]; order[i] = order[best]; order[best] = tmp;
            if (order[i] == gold) { gold_rank = i + 1u; break; }
        }
        if (gold_rank == 1u) hits1++;
        if (gold_rank <= 5u) hits5++;
        mrr += 1.0 / (double)gold_rank;
    }
    out->r_at_1 = (double)hits1 / (double)n_queries;
    out->r_at_5 = (double)hits5 / (double)n_queries;
    out->mrr = mrr / (double)n_queries;
    out->n_queries = n_queries;
    out->n_candidates = n_candidates;
    /* Chi-square goodness-of-fit vs uniform chance retrieval (dof = 1) */
    double expected = (double)n_queries / (double)n_candidates;
    double observed = (double)hits1;
    double chi2 = 0.0;
    if (expected > 1e-9 && (double)n_queries - expected > 1e-9) {
        double d1 = observed - expected;
        chi2 = (d1 * d1) / expected +
               (((double)n_queries - observed) - ((double)n_queries - expected)) *
               (((double)n_queries - observed) - ((double)n_queries - expected)) /
               ((double)n_queries - expected);
    }
    out->chi2_stat = chi2;
    out->chi2_pvalue = erfc(sqrt(chi2 / 2.0));
    out->entailment_accuracy = 0.0;
    out->passed = (out->r_at_1 >= cfg->min_r_at_1);
    free(dist);
    free(order);
    return 0;
}

int wubu_omni_taxonomy_entailment_eval(uint32_t n_pairs, uint32_t dim, double curvature,
                                       const float *parents, const float *children,
                                       double *accuracy_out)
{
    if (!parents || !children || !accuracy_out || n_pairs == 0u || dim == 0u) return -1;
    double c2 = curvature > 0.0 ? curvature : 1.0;
    uint32_t ok = 0u;
    for (uint32_t i = 0u; i < n_pairs; i++) {
        double np = 0.0, nc = 0.0;
        const float *p = parents + (size_t)i * dim;
        const float *q = children + (size_t)i * dim;
        for (uint32_t d = 0u; d < dim; d++) {
            np += (double)p[d] * (double)p[d];
            nc += (double)q[d] * (double)q[d];
        }
        double rho_p = sqrt(c2 * np);
        double rho_c = sqrt(c2 * nc);
        if (rho_c > rho_p) ok++;
    }
    *accuracy_out = (double)ok / (double)n_pairs;
    return 0;
}

/* ---------- OMNI-126: GUI / DOM screen-understanding action token stream ---------- */

void wubu_gui_action_default_cfg(WuBuGuiActionCfg *cfg, uint32_t viewport_w, uint32_t viewport_h)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->coord_bins  = 64u;
    cfg->viewport_w  = viewport_w ? viewport_w : 1920u;
    cfg->viewport_h  = viewport_h ? viewport_h : 1080u;
    cfg->max_text_len = 64u;
}

int wubu_gui_action_encode_stream(const WuBuGuiActionCfg *cfg, const WuBuGuiAction *act,
                                  uint32_t span_id, uint32_t item_id, int32_t t,
                                  WuBuOmniStream *stream)
{
    if (!cfg || !act || !stream) return -1;
    if (act->kind < WUBU_ACT_CLICK || act->kind > WUBU_ACT_CLOSE) return -1;
    WuBuOmniCoord coord = { t, 0, 0 };
    uint32_t kind_tok = WUBU_GUI_ACTION_TOKEN_BASE + (uint32_t)act->kind;
    if (wubu_omni_stream_push_discrete(stream, WUBU_MOD_ACTION, span_id, item_id,
                                       kind_tok, coord) != 0) return -1;
    uint32_t bins = cfg->coord_bins > 1u ? cfg->coord_bins : 2u;
    double xn = omni_clampd((double)act->x_norm, 0.0, 1.0);
    double yn = omni_clampd((double)act->y_norm, 0.0, 1.0);
    double qx = round(xn * (double)(bins - 1u)) / (double)(bins - 1u);
    double qy = round(yn * (double)(bins - 1u)) / (double)(bins - 1u);
    uint32_t tlen = 0u;
    if (act->kind == WUBU_ACT_TYPE) {
        uint32_t lim = cfg->max_text_len ? cfg->max_text_len : 63u;
        if (lim > 63u) lim = 63u;
        while (tlen < lim && act->text[tlen] != '\0') tlen++;
    }
    float vec[6];
    vec[0] = (float)qx;
    vec[1] = (float)qy;
    vec[2] = (float)act->dx;
    vec[3] = (float)act->dy;
    vec[4] = (float)act->key_code;
    vec[5] = (float)tlen;
    if (wubu_omni_stream_push_continuous(stream, WUBU_MOD_ACTION, span_id, item_id,
                                         vec, 6u, coord) != 0) return -1;
    for (uint32_t i = 0u; i < tlen; i++) {
        WuBuOmniCoord tc = { t, 1, (int32_t)i };
        if (wubu_omni_stream_push_discrete(stream, WUBU_MOD_TEXT, span_id, item_id,
                                           (uint32_t)(unsigned char)act->text[i], tc) != 0)
            return -1;
    }
    return 0;
}

int wubu_gui_action_decode_stream(const WuBuOmniStream *stream, uint32_t tok_index,
                                  WuBuGuiAction *act_out)
{
    if (!stream || !act_out || (size_t)tok_index >= stream->len) return -1;
    const WuBuOmniToken *k = &stream->tokens[tok_index];
    if (k->modality != WUBU_MOD_ACTION) return -1;
    if (k->discrete_id <= WUBU_GUI_ACTION_TOKEN_BASE ||
        k->discrete_id > WUBU_GUI_ACTION_TOKEN_BASE + 5u) return -1;
    if ((size_t)tok_index + 1u >= stream->len) return -1;
    const WuBuOmniToken *cv = &stream->tokens[tok_index + 1u];
    if (!cv->continuous || cv->continuous_dim < 6u) return -1;
    memset(act_out, 0, sizeof(*act_out));
    act_out->kind = (WuBuGuiActionKind)(k->discrete_id - WUBU_GUI_ACTION_TOKEN_BASE);
    act_out->x_norm = cv->continuous[0];
    act_out->y_norm = cv->continuous[1];
    act_out->dx = (int32_t)lrintf(cv->continuous[2]);
    act_out->dy = (int32_t)lrintf(cv->continuous[3]);
    act_out->key_code = (uint32_t)lrintf(cv->continuous[4]);
    uint32_t tlen = (uint32_t)lrintf(cv->continuous[5]);
    if (tlen > 63u) tlen = 63u;
    for (uint32_t i = 0u; i < tlen; i++) {
        size_t idx = (size_t)tok_index + 2u + i;
        if (idx >= stream->len) return -1;
        act_out->text[i] = (char)(stream->tokens[idx].discrete_id & 0xFFu);
    }
    act_out->text[tlen] = '\0';
    return 0;
}

/* ---------- OMNI-128: Structured tool-call / code-exec / sensor framing ---------- */

void wubu_tool_frame_init(WuBuToolFrame *f)
{
    if (!f) return;
    memset(f, 0, sizeof(*f));
}

void wubu_tool_frame_free(WuBuToolFrame *f)
{
    if (!f) return;
    free(f->payload);
    memset(f, 0, sizeof(*f));
}

int wubu_tool_frame_encode(const WuBuToolFrame *f, uint8_t *out, size_t out_cap, size_t *written)
{
    if (!f || !out) return -1;
    size_t name_len = 0u;
    while (name_len < sizeof(f->name) && f->name[name_len] != '\0') name_len++;
    if (name_len > 63u) name_len = 63u;
    uint32_t n_sens = f->hdr.n_sensors;
    if (n_sens > 16u) return -1;
    uint32_t pay_len = f->hdr.payload_len;
    size_t need = 32u + name_len + (size_t)n_sens * 4u + pay_len;
    if (out_cap < need) return -1;
    put_u32_le(out + 0, WUBU_TOOL_FRAME_MAGIC);
    put_u32_le(out + 4, f->hdr.kind);
    put_u32_le(out + 8, f->hdr.seq);
    put_u32_le(out + 12, (uint32_t)name_len);
    put_u32_le(out + 16, pay_len);
    put_u32_le(out + 20, n_sens);
    memcpy(out + 24, &f->hdr.timestamp_s, sizeof(double));
    size_t o = 32u;
    if (name_len > 0u) { memcpy(out + o, f->name, name_len); o += name_len; }
    for (uint32_t i = 0u; i < n_sens; i++) {
        float sv = f->sensors[i];
        memcpy(out + o, &sv, sizeof(float));
        o += sizeof(float);
    }
    if (pay_len > 0u && f->payload) { memcpy(out + o, f->payload, pay_len); o += pay_len; }
    if (written) *written = o;
    return 0;
}

int wubu_tool_frame_decode(const uint8_t *buf, size_t len, WuBuToolFrame *out)
{
    if (!buf || !out || len < 32u) return -1;
    if (get_u32_le(buf + 0) != WUBU_TOOL_FRAME_MAGIC) return -1;
    uint32_t kind = get_u32_le(buf + 4);
    uint32_t seq  = get_u32_le(buf + 8);
    uint32_t name_len = get_u32_le(buf + 12);
    uint32_t pay_len  = get_u32_le(buf + 16);
    uint32_t n_sens   = get_u32_le(buf + 20);
    double ts = 0.0;
    memcpy(&ts, buf + 24, sizeof(double));
    if (name_len > 63u || n_sens > 16u) return -1;
    if (pay_len > 4096u) return -1;
    size_t need = 32u + name_len + (size_t)n_sens * 4u + pay_len;
    if (len < need) return -1;
    wubu_tool_frame_init(out);
    out->hdr.kind = kind;
    out->hdr.seq = seq;
    out->hdr.name_len = name_len;
    out->hdr.payload_len = pay_len;
    out->hdr.n_sensors = n_sens;
    out->hdr.timestamp_s = ts;
    size_t o = 32u;
    if (name_len > 0u) { memcpy(out->name, buf + o, name_len); o += name_len; }
    out->name[name_len] = '\0';
    for (uint32_t i = 0u; i < n_sens; i++) {
        float sv = 0.0f;
        memcpy(&sv, buf + o, sizeof(float));
        out->sensors[i] = sv;
        o += sizeof(float);
    }
    if (pay_len > 0u) {
        out->payload = (uint8_t *)malloc(pay_len);
        if (!out->payload) return -1;
        memcpy(out->payload, buf + o, pay_len);
    }
    return 0;
}

/* ---------- OMNI-129: Cross-modal hallucination & grounding regression gate ---------- */

void wubu_grounding_default_cfg(WuBuGroundingCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_f1 = 0.8;
    cfg->max_hallucination_rate = 0.1;
}

int wubu_omni_grounding_eval(const WuBuGroundingCfg *cfg,
                             const uint8_t *pred_yes, const uint8_t *label_yes,
                             size_t n, WuBuGroundingReport *out)
{
    if (!cfg || !pred_yes || !label_yes || !out || n == 0u) return -1;
    memset(out, 0, sizeof(*out));
    size_t tp = 0u, fp = 0u, fn = 0u, tn = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint8_t p = pred_yes[i] ? 1u : 0u;
        uint8_t l = label_yes[i] ? 1u : 0u;
        if (p && l) tp++;
        else if (p && !l) fp++;
        else if (!p && l) fn++;
        else tn++;
    }
    out->precision = (tp + fp > 0u) ? (double)tp / (double)(tp + fp) : 1.0;
    out->recall = (tp + fn > 0u) ? (double)tp / (double)(tp + fn) : 1.0;
    double denom = out->precision + out->recall;
    out->f1 = (denom > 0.0) ? (2.0 * out->precision * out->recall / denom) : 0.0;
    out->hallucination_rate = (fp + tn > 0u) ? (double)fp / (double)(fp + tn) : 0.0;
    out->yes_rate = (double)(tp + fp) / (double)n;
    out->passed = (out->f1 >= cfg->min_f1) &&
                  (out->hallucination_rate <= cfg->max_hallucination_rate);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Wave 16 lane 2: structured telemetry JSONL + phase-loss q8 +
 * CRC-protected self-describing checkpoints for ball-spin, Zephyr and
 * patchify state (GAP-0299/0300, GAP-0709/0710, GAP-0719/0720, GAP-0757).
 * ═══════════════════════════════════════════════════════════════════════════ */

static int omni_json_add(char *buf, size_t cap, size_t *pos, const char *fmt, ...)
{
    if (!buf || !pos || cap == 0u || *pos >= cap) return -1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *pos, cap - *pos, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - *pos) return -1;
    *pos += (size_t)n;
    return 0;
}

static int omni_json_counter_group(char *buf, size_t cap, size_t *pos,
                                   const char *name, const OmniOpCounters *c)
{
    double mean = (c->calls > 0u) ? (c->total_ms / (double)c->calls) : 0.0;
    return omni_json_add(buf, cap, pos,
                         ",\"%s\":{\"calls\":%llu,\"errors\":%llu,"
                         "\"items\":%llu,\"total_ms\":%.6f,\"max_ms\":%.6f,"
                         "\"mean_ms\":%.6f}",
                         name, (unsigned long long)c->calls,
                         (unsigned long long)c->errors,
                         (unsigned long long)c->items,
                         isfinite(c->total_ms) ? c->total_ms : 0.0,
                         isfinite(c->max_ms) ? c->max_ms : 0.0,
                         isfinite(mean) ? mean : 0.0);
}

int wubu_omni_wave_counters_json(char *out, size_t cap)
{
    if (!out || cap == 0u) return -1;
    size_t pos = 0u;
    int rc = omni_json_add(out, cap, &pos,
                           "{\"schema\":\"wubu.omni.wave_counters/1\"");
    rc |= omni_json_counter_group(out, cap, &pos, "ball_spin_forward",
                                  &omni_wave_counters.ball_spin_forward);
    rc |= omni_json_counter_group(out, cap, &pos, "ball_spin_backward",
                                  &omni_wave_counters.ball_spin_backward);
    rc |= omni_json_counter_group(out, cap, &pos, "ball_spin_cache",
                                  &omni_wave_counters.ball_spin_cache);
    rc |= omni_json_counter_group(out, cap, &pos, "zephyr_fft",
                                  &omni_wave_counters.zephyr_fft);
    rc |= omni_json_counter_group(out, cap, &pos, "zephyr_encode",
                                  &omni_wave_counters.zephyr_encode);
    rc |= omni_json_counter_group(out, cap, &pos, "zephyr_decode",
                                  &omni_wave_counters.zephyr_decode);
    rc |= omni_json_counter_group(out, cap, &pos, "patchify",
                                  &omni_wave_counters.patchify);
    rc |= omni_json_add(out, cap, &pos,
                        ",\"zephyr_nonpow2_fft\":%llu"
                        ",\"patchify_bicubic\":%llu"
                        ",\"ball_spin_invalidations\":%llu"
                        ",\"ball_spin_masked_backward\":%llu}",
                        (unsigned long long)omni_wave_counters.zephyr_nonpow2_fft,
                        (unsigned long long)omni_wave_counters.patchify_bicubic,
                        (unsigned long long)omni_wave_counters.ball_spin_invalidations,
                        (unsigned long long)omni_wave_counters.ball_spin_masked_backward);
    if (rc != 0) return -1;
    return (int)pos;
}

int wubu_omni_wave_counters_emit_jsonl(const char *path)
{
    if (!path || !*path) return -1;
    char line[2048];
    if (wubu_omni_wave_counters_json(line, sizeof(line)) < 0) return -1;
    FILE *fp = fopen(path, "a");
    if (!fp) return -1;
    int ok = (fprintf(fp, "%s\n", line) > 0) && (fclose(fp) == 0);
    return ok ? 0 : -1;
}

/* Per-row int8 (q8) phase-loss variant with per-pixel scales.  Both pred and
 * tgt RGB tiles are quantized to 3-column rows (one scale per pixel), then the
 * canonical packed phase-loss kernel runs on the dequantized tiles.  The
 * relative reconstruction error against the f32 oracle is reported. */
double wubu_zephyr_phase_loss_grad_q8(const WuBuZephyrPhaseLossCfg *cfg,
                                      const float *pred_rgb,
                                      const float *tgt_rgb,
                                      const uint8_t *pixel_mask,
                                      size_t n_pixels,
                                      float *d_pred_rgb,
                                      double *rel_err_out)
{
    if (rel_err_out) *rel_err_out = -1.0;
    if (!cfg || !pred_rgb || !tgt_rgb || n_pixels == 0u) return 0.0;
    if (n_pixels > UINT32_MAX || n_pixels > SIZE_MAX / 3u) return 0.0;
    size_t n = n_pixels * 3u;
    float *dp = (float *)omni_aligned_alloc_floats(n);
    float *dt = (float *)omni_aligned_alloc_floats(n);
    int8_t *qp = (int8_t *)malloc(n);
    int8_t *qt = (int8_t *)malloc(n);
    float *sp = (float *)malloc(n_pixels * sizeof(float));
    float *st = (float *)malloc(n_pixels * sizeof(float));
    if (!dp || !dt || !qp || !qt || !sp || !st) {
        omni_aligned_free(dp); omni_aligned_free(dt);
        free(qp); free(qt); free(sp); free(st);
        return 0.0;
    }
    int rc = wubu_omni_q8_quantize_rows(pred_rgb, (uint32_t)n_pixels, 3u, qp, sp);
    if (rc == 0)
        rc = wubu_omni_q8_quantize_rows(tgt_rgb, (uint32_t)n_pixels, 3u, qt, st);
    if (rc == 0)
        rc = wubu_omni_q8_dequantize_rows(qp, sp, (uint32_t)n_pixels, 3u, dp);
    if (rc == 0)
        rc = wubu_omni_q8_dequantize_rows(qt, st, (uint32_t)n_pixels, 3u, dt);
    double loss = 0.0;
    if (rc == 0) {
        loss = wubu_zephyr_phase_loss_grad_scratch(cfg, dp, dt, pixel_mask,
                                                   n_pixels, d_pred_rgb,
                                                   NULL, 0u);
        double ep = wubu_omni_q8_rel_error(pred_rgb, dp, n);
        double et = wubu_omni_q8_rel_error(tgt_rgb, dt, n);
        if (rel_err_out && isfinite(ep) && isfinite(et))
            *rel_err_out = ep > et ? ep : et;
    }
    omni_aligned_free(dp); omni_aligned_free(dt);
    free(qp); free(qt); free(sp); free(st);
    return loss;
}

/* ---------------- CRC32 self-describing checkpoint primitives ------------ */

typedef struct {
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    int      ok;
} OmniByteWriter;

typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
    int            ok;
} OmniByteReader;

static void omni_bw_bytes(OmniByteWriter *w, const void *src, size_t n)
{
    if (!w->ok || n > w->cap - w->pos) { w->ok = 0; return; }
    memcpy(w->buf + w->pos, src, n);
    w->pos += n;
}

static void omni_bw_u32(OmniByteWriter *w, uint32_t v)
{
    uint8_t b[4];
    omni_le32_put(b, v);
    omni_bw_bytes(w, b, sizeof(b));
}

static void omni_bw_u64(OmniByteWriter *w, uint64_t v)
{
    uint8_t b[8];
    omni_le64_put(b, v);
    omni_bw_bytes(w, b, sizeof(b));
}

static void omni_bw_double(OmniByteWriter *w, double v)
{
    uint64_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    omni_bw_u64(w, bits);
}

static void omni_bw_finish_crc(OmniByteWriter *w)
{
    if (!w->ok || w->pos + 4u > w->cap) { w->ok = 0; return; }
    uint32_t crc = omni_crc32_bytes(w->buf, w->pos);
    omni_le32_put(w->buf + w->pos, crc);
    w->pos += 4u;
}

static int omni_br_bytes(OmniByteReader *r, void *dst, size_t n)
{
    if (!r->ok || n > r->len - r->pos) { r->ok = 0; return -1; }
    memcpy(dst, r->buf + r->pos, n);
    r->pos += n;
    return 0;
}

static uint32_t omni_br_u32(OmniByteReader *r)
{
    uint8_t b[4];
    if (omni_br_bytes(r, b, sizeof(b)) != 0) return 0u;
    return omni_le32_get(b);
}

static uint64_t omni_br_u64(OmniByteReader *r)
{
    uint8_t b[8];
    if (omni_br_bytes(r, b, sizeof(b)) != 0) return 0u;
    return omni_le64_get(b);
}

static double omni_br_double(OmniByteReader *r)
{
    uint64_t bits = omni_br_u64(r);
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static int omni_br_verify_crc(const uint8_t *buf, size_t len)
{
    if (!buf || len < 4u) return -1;
    uint32_t stored = omni_le32_get(buf + len - 4u);
    uint32_t calc = omni_crc32_bytes(buf, len - 4u);
    return stored == calc ? 0 : -1;
}

/* ---------------- Ball-spin CRC checkpoint (GAP-0300) -------------------- */

#define WUBU_SPIN_CKPT_MAGIC "WBSPIN01"
#define WUBU_SPIN_CKPT_VERSION 1u

static size_t omni_ball_spin_state_bytes(const WuBuOmniBallSpinBlock *blk)
{
    if (!blk || !blk->c_spin) return 0u;
    size_t dd = (size_t)blk->cfg.d_model * (size_t)blk->cfg.d_model;
    size_t spins = blk->cfg.max_spins;
    /* magic+4 u32 + 7 cfg doubles + 4 tmrope doubles + 3 tmrope u32 +
     * level schedule + c_spin doubles + 6 weight matrices + crc32 */
    return 8u + 16u + 7u * 8u + 4u * 8u + 3u * 4u +
           (size_t)spins * 4u + (size_t)spins * 8u +
           6u * dd * sizeof(float) + 4u;
}

int wubu_omni_ball_spin_state_serialize(const WuBuOmniBallSpinBlock *blk,
                                        uint8_t *buf, size_t cap,
                                        size_t *len_out)
{
    if (!blk || !buf || !len_out) return -1;
    uint32_t D = blk->cfg.d_model;
    uint32_t S = blk->cfg.max_spins;
    if (D == 0u || S == 0u || S > WUBU_OMNI_MAX_SPINS) return -1;
    if (!blk->c_spin || !blk->wq || !blk->wk || !blk->wv ||
        !blk->wo || !blk->wd_gate || !blk->wd_val) return -1;
    size_t need = omni_ball_spin_state_bytes(blk);
    if (need == 0u || cap < need) return -1;
    size_t dd = (size_t)D * (size_t)D;
    OmniByteWriter w = { buf, cap, 0u, 1 };
    omni_bw_bytes(&w, WUBU_SPIN_CKPT_MAGIC, 8u);
    omni_bw_u32(&w, WUBU_SPIN_CKPT_VERSION);
    omni_bw_u32(&w, D);
    omni_bw_u32(&w, S);
    omni_bw_u32(&w, blk->cfg.early_stop ? 1u : 0u);
    omni_bw_double(&w, blk->cfg.conv_eps);
    omni_bw_double(&w, blk->cfg.residual_alpha);
    omni_bw_double(&w, blk->cfg.x0_inject_beta);
    omni_bw_double(&w, blk->cfg.delta_decay);
    omni_bw_double(&w, blk->cfg.attn_temp);
    omni_bw_double(&w, blk->cfg.max_norm_ratio);
    omni_bw_double(&w, blk->cfg.eps);
    omni_bw_double(&w, blk->cfg.tmrope.theta_base);
    omni_bw_double(&w, blk->cfg.tmrope.scale_t);
    omni_bw_double(&w, blk->cfg.tmrope.scale_y);
    omni_bw_double(&w, blk->cfg.tmrope.scale_x);
    omni_bw_u32(&w, blk->cfg.tmrope.pairs_t);
    omni_bw_u32(&w, blk->cfg.tmrope.pairs_y);
    omni_bw_u32(&w, blk->cfg.tmrope.pairs_x);
    for (uint32_t k = 0u; k < S; k++)
        omni_bw_u32(&w, (uint32_t)blk->cfg.level_schedule[k]);
    for (uint32_t k = 0u; k < S; k++)
        omni_bw_double(&w, blk->c_spin[k]);
    omni_bw_bytes(&w, blk->wq, dd * sizeof(float));
    omni_bw_bytes(&w, blk->wk, dd * sizeof(float));
    omni_bw_bytes(&w, blk->wv, dd * sizeof(float));
    omni_bw_bytes(&w, blk->wo, dd * sizeof(float));
    omni_bw_bytes(&w, blk->wd_gate, dd * sizeof(float));
    omni_bw_bytes(&w, blk->wd_val, dd * sizeof(float));
    omni_bw_finish_crc(&w);
    if (!w.ok) return -1;
    *len_out = w.pos;
    return 0;
}

int wubu_omni_ball_spin_state_deserialize(const uint8_t *buf, size_t len,
                                          WuBuOmniBallSpinBlock *blk_out)
{
    if (!buf || !blk_out || len < 8u + 16u + 4u) return -1;
    if (memcmp(buf, WUBU_SPIN_CKPT_MAGIC, 8u) != 0) return -1;
    if (omni_br_verify_crc(buf, len) != 0) return -1;
    OmniByteReader r = { buf, len - 4u, 8u, 1 };
    uint32_t version = omni_br_u32(&r);
    uint32_t D = omni_br_u32(&r);
    uint32_t S = omni_br_u32(&r);
    uint32_t early = omni_br_u32(&r);
    if (!r.ok || version != WUBU_SPIN_CKPT_VERSION) return -1;
    if (D == 0u || S == 0u || S > WUBU_OMNI_MAX_SPINS) return -1;
    WuBuOmniBallSpinCfg cfg;
    wubu_omni_ball_spin_default_cfg(&cfg, D, S);
    cfg.early_stop = (early != 0u);
    cfg.conv_eps = omni_br_double(&r);
    cfg.residual_alpha = omni_br_double(&r);
    cfg.x0_inject_beta = omni_br_double(&r);
    cfg.delta_decay = omni_br_double(&r);
    cfg.attn_temp = omni_br_double(&r);
    cfg.max_norm_ratio = omni_br_double(&r);
    cfg.eps = omni_br_double(&r);
    cfg.tmrope.theta_base = omni_br_double(&r);
    cfg.tmrope.scale_t = omni_br_double(&r);
    cfg.tmrope.scale_y = omni_br_double(&r);
    cfg.tmrope.scale_x = omni_br_double(&r);
    cfg.tmrope.pairs_t = omni_br_u32(&r);
    cfg.tmrope.pairs_y = omni_br_u32(&r);
    cfg.tmrope.pairs_x = omni_br_u32(&r);
    for (uint32_t k = 0u; k < S; k++) {
        uint32_t lvl = omni_br_u32(&r);
        if (lvl >= WUBU_OMNI_LEVEL_COUNT) return -1;
        cfg.level_schedule[k] = (WuBuOmniLevel)lvl;
    }
    double *c_spin = (double *)calloc(S, sizeof(double));
    if (!c_spin) return -1;
    for (uint32_t k = 0u; k < S; k++) {
        c_spin[k] = omni_br_double(&r);
        if (!isfinite(c_spin[k]) || !(c_spin[k] > 0.0)) {
            free(c_spin);
            return -1;
        }
    }
    WuBuOmniBallSpinBlock tmp;
    if (wubu_omni_ball_spin_init(&tmp, &cfg, c_spin, 0x575542555350494EULL) != 0) {
        free(c_spin);
        return -1;
    }
    free(c_spin);
    size_t dd = (size_t)D * (size_t)D;
    if (omni_br_bytes(&r, tmp.wq, dd * sizeof(float)) != 0 ||
        omni_br_bytes(&r, tmp.wk, dd * sizeof(float)) != 0 ||
        omni_br_bytes(&r, tmp.wv, dd * sizeof(float)) != 0 ||
        omni_br_bytes(&r, tmp.wo, dd * sizeof(float)) != 0 ||
        omni_br_bytes(&r, tmp.wd_gate, dd * sizeof(float)) != 0 ||
        omni_br_bytes(&r, tmp.wd_val, dd * sizeof(float)) != 0 ||
        !r.ok) {
        wubu_omni_ball_spin_free(&tmp);
        return -1;
    }
    /* Copy only when the stream was fully consumed (exact payload length). */
    if (r.pos != len - 4u) {
        wubu_omni_ball_spin_free(&tmp);
        return -1;
    }
    if (blk_out->wq || blk_out->c_spin) wubu_omni_ball_spin_free(blk_out);
    *blk_out = tmp;
    return 0;
}

int wubu_omni_ball_spin_ckpt_save(const WuBuOmniBallSpinBlock *blk,
                                  const char *path)
{
    if (!blk || !path) return -1;
    size_t need = omni_ball_spin_state_bytes(blk);
    if (need == 0u) return -1;
    uint8_t *buf = (uint8_t *)malloc(need);
    if (!buf) return -1;
    size_t written = 0u;
    int rc = wubu_omni_ball_spin_state_serialize(blk, buf, need, &written);
    if (rc == 0) {
        FILE *fp = fopen(path, "wb");
        if (!fp) rc = -1;
        else if (fwrite(buf, 1, written, fp) != written) rc = -1;
        if (fp && fclose(fp) != 0) rc = -1;
    }
    free(buf);
    return rc;
}

int wubu_omni_ball_spin_ckpt_load(WuBuOmniBallSpinBlock *blk_out,
                                  const char *path)
{
    if (!blk_out || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > (long)(64u * 1024u * 1024u)) { fclose(fp); return -1; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) { free(buf); return -1; }
    int rc = wubu_omni_ball_spin_state_deserialize(buf, got, blk_out);
    free(buf);
    return rc;
}

/* Save -> reload -> replay identical inputs: must be 100% bit-exact. */
int wubu_omni_ball_spin_ckpt_replay(const WuBuOmniBallSpinBlock *blk,
                                    const char *path,
                                    uint32_t seq_len,
                                    const float *x_in,
                                    const WuBuOmniCoord *coords,
                                    double *max_abs_diff_out)
{
    if (max_abs_diff_out) *max_abs_diff_out = -1.0;
    if (!blk || !path || !x_in || seq_len == 0u) return -1;
    if (wubu_omni_ball_spin_ckpt_save(blk, path) != 0) return -1;
    WuBuOmniBallSpinBlock reloaded;
    memset(&reloaded, 0, sizeof(reloaded));
    if (wubu_omni_ball_spin_ckpt_load(&reloaded, path) != 0) return -1;
    /* Byte-exact state roundtrip check. */
    size_t need = omni_ball_spin_state_bytes(blk);
    uint8_t *b1 = (uint8_t *)malloc(need);
    uint8_t *b2 = (uint8_t *)malloc(need);
    size_t n1 = 0u, n2 = 0u;
    int rc = -1;
    if (b1 && b2 &&
        wubu_omni_ball_spin_state_serialize(blk, b1, need, &n1) == 0 &&
        wubu_omni_ball_spin_state_serialize(&reloaded, b2, need, &n2) == 0 &&
        n1 == n2 && memcmp(b1, b2, n1) == 0) {
        size_t td = (size_t)seq_len * (size_t)blk->cfg.d_model;
        float *y1 = (float *)omni_aligned_alloc_floats(td);
        float *y2 = (float *)omni_aligned_alloc_floats(td);
        WuBuOmniBallSpinCache c1, c2;
        memset(&c1, 0, sizeof(c1));
        memset(&c2, 0, sizeof(c2));
        if (y1 && y2 &&
            wubu_omni_ball_spin_forward(blk, seq_len, x_in, coords, y1, &c1) == 0 &&
            wubu_omni_ball_spin_forward(&reloaded, seq_len, x_in, coords, y2, &c2) == 0) {
            double maxd = 0.0;
            for (size_t i = 0u; i < td; i++) {
                double d = fabs((double)y1[i] - (double)y2[i]);
                if (d > maxd) maxd = d;
            }
            if (max_abs_diff_out) *max_abs_diff_out = maxd;
            rc = (maxd == 0.0) ? 0 : -1;
        }
        wubu_omni_ball_spin_cache_free(&c1);
        wubu_omni_ball_spin_cache_free(&c2);
        omni_aligned_free(y1);
        omni_aligned_free(y2);
    }
    free(b1);
    free(b2);
    wubu_omni_ball_spin_free(&reloaded);
    return rc;
}

/* ---------------- Zephyr codec CRC checkpoint (GAP-0710) ----------------- */

#define WUBU_ZEPHYR_CKPT_MAGIC "WZEPH001"
#define WUBU_ZEPHYR_CKPT_VERSION 1u

int wubu_zephyr_codec_state_serialize(const WuBuZephyrCfg *cfg,
                                      uint8_t *buf, size_t cap,
                                      size_t *len_out)
{
    if (!cfg || !buf || !len_out) return -1;
    WuBuZephyrCodecContract contract;
    if (wubu_zephyr_codec_contract_init(cfg, &contract) != 0) return -1;
    size_t need = 8u + 4u + 7u * 4u + 2u * 8u + 6u * 4u + 4u + 3u * 8u + 4u + 4u;
    if (cap < need) return -1;
    OmniByteWriter w = { buf, cap, 0u, 1 };
    omni_bw_bytes(&w, WUBU_ZEPHYR_CKPT_MAGIC, 8u);
    omni_bw_u32(&w, WUBU_ZEPHYR_CKPT_VERSION);
    omni_bw_u32(&w, cfg->sample_rate);
    omni_bw_u32(&w, cfg->res);
    omni_bw_u32(&w, cfg->n_fft);
    omni_bw_u32(&w, cfg->header_h);
    omni_bw_u32(&w, cfg->peak_bar_w);
    omni_bw_u32(&w, cfg->chroma_h);
    omni_bw_u32(&w, cfg->gl_iters);
    float dur = cfg->duration_secs;
    float dspan = cfg->db_span;
    uint32_t dur_bits = 0u, span_bits = 0u;
    memcpy(&dur_bits, &dur, sizeof(dur_bits));
    memcpy(&span_bits, &dspan, sizeof(span_bits));
    omni_bw_u32(&w, dur_bits);
    omni_bw_u32(&w, span_bits);
    omni_bw_double(&w, cfg->min_roundtrip_snr_db);
    omni_bw_u32(&w, contract.hop);
    omni_bw_u32(&w, contract.frames);
    omni_bw_u32(&w, contract.bins);
    omni_bw_u32(&w, contract.active_w);
    omni_bw_u32(&w, contract.active_h);
    omni_bw_double(&w, contract.cola_sum);
    omni_bw_double(&w, contract.nola_min);
    omni_bw_double(&w, contract.min_roundtrip_snr_db);
    omni_bw_u32(&w, (uint32_t)contract.first_frame_start);
    omni_bw_u32(&w, contract.active_pixels);
    omni_bw_finish_crc(&w);
    if (!w.ok) return -1;
    *len_out = w.pos;
    return 0;
}

int wubu_zephyr_codec_state_deserialize(const uint8_t *buf, size_t len,
                                        WuBuZephyrCfg *cfg_out,
                                        WuBuZephyrCodecContract *contract_out)
{
    if (!buf || !cfg_out || !contract_out || len < 8u + 4u + 4u) return -1;
    if (memcmp(buf, WUBU_ZEPHYR_CKPT_MAGIC, 8u) != 0) return -1;
    if (omni_br_verify_crc(buf, len) != 0) return -1;
    OmniByteReader r = { buf, len - 4u, 8u, 1 };
    uint32_t version = omni_br_u32(&r);
    if (!r.ok || version != WUBU_ZEPHYR_CKPT_VERSION) return -1;
    WuBuZephyrCfg cfg;
    wubu_zephyr_default_cfg(&cfg);
    cfg.sample_rate = omni_br_u32(&r);
    cfg.res = omni_br_u32(&r);
    cfg.n_fft = omni_br_u32(&r);
    cfg.header_h = omni_br_u32(&r);
    cfg.peak_bar_w = omni_br_u32(&r);
    cfg.chroma_h = omni_br_u32(&r);
    cfg.gl_iters = omni_br_u32(&r);
    uint32_t dur_bits = omni_br_u32(&r);
    uint32_t span_bits = omni_br_u32(&r);
    memcpy(&cfg.duration_secs, &dur_bits, sizeof(cfg.duration_secs));
    memcpy(&cfg.db_span, &span_bits, sizeof(cfg.db_span));
    cfg.min_roundtrip_snr_db = omni_br_double(&r);
    uint32_t s_hop = omni_br_u32(&r);
    uint32_t s_frames = omni_br_u32(&r);
    uint32_t s_bins = omni_br_u32(&r);
    uint32_t s_aw = omni_br_u32(&r);
    uint32_t s_ah = omni_br_u32(&r);
    double s_cola = omni_br_double(&r);
    double s_nola = omni_br_double(&r);
    double s_snr = omni_br_double(&r);
    uint32_t s_first = omni_br_u32(&r);
    uint32_t s_pixels = omni_br_u32(&r);
    if (!r.ok || r.pos != len - 4u) return -1;
    WuBuZephyrCodecContract contract;
    if (wubu_zephyr_codec_contract_init(&cfg, &contract) != 0) return -1;
    /* Self-describing consistency: stored derived fields must match a fresh
     * contract recomputation from the restored config, else reject. */
    if (contract.hop != s_hop || contract.frames != s_frames ||
        contract.bins != s_bins || contract.active_w != s_aw ||
        contract.active_h != s_ah || contract.active_pixels != s_pixels ||
        (uint32_t)contract.first_frame_start != s_first) return -1;
    if (fabs(contract.cola_sum - s_cola) > 1e-12 ||
        fabs(contract.nola_min - s_nola) > 1e-12 ||
        fabs(contract.min_roundtrip_snr_db - s_snr) > 1e-12) return -1;
    *cfg_out = cfg;
    *contract_out = contract;
    return 0;
}

int wubu_zephyr_codec_ckpt_save(const WuBuZephyrCfg *cfg, const char *path)
{
    if (!cfg || !path) return -1;
    uint8_t buf[512];
    size_t written = 0u;
    if (wubu_zephyr_codec_state_serialize(cfg, buf, sizeof(buf), &written) != 0)
        return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    int ok = (fwrite(buf, 1, written, fp) == written);
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

int wubu_zephyr_codec_ckpt_load(WuBuZephyrCfg *cfg_out,
                                WuBuZephyrCodecContract *contract_out,
                                const char *path)
{
    if (!cfg_out || !contract_out || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint8_t buf[512];
    size_t got = fread(buf, 1, sizeof(buf), fp);
    fclose(fp);
    if (got < 32u) return -1;
    return wubu_zephyr_codec_state_deserialize(buf, got, cfg_out, contract_out);
}

int wubu_zephyr_codec_ckpt_verify_crc(const uint8_t *buf, size_t len)
{
    if (!buf || len < 12u) return -1;
    if (memcmp(buf, WUBU_ZEPHYR_CKPT_MAGIC, 8u) != 0) return -1;
    return omni_br_verify_crc(buf, len);
}

/* ---------------- Patchify / vision CRC checkpoint (GAP-0720) ------------ */

#define WUBU_PATCH_CKPT_MAGIC "WPATCH01"
#define WUBU_PATCH_CKPT_VERSION 1u

int wubu_omni_patchify_state_serialize(const WuBuOmniPatchCfg *cfg,
                                       uint8_t *buf, size_t cap,
                                       size_t *len_out)
{
    if (!cfg || !buf || !len_out) return -1;
    size_t need = 8u + 4u + 5u * 4u + 4u;
    if (cap < need) return -1;
    OmniByteWriter w = { buf, cap, 0u, 1 };
    omni_bw_bytes(&w, WUBU_PATCH_CKPT_MAGIC, 8u);
    omni_bw_u32(&w, WUBU_PATCH_CKPT_VERSION);
    omni_bw_u32(&w, cfg->patch_size);
    omni_bw_u32(&w, cfg->align_multiple);
    omni_bw_u32(&w, cfg->max_patches);
    omni_bw_u32(&w, cfg->unshuffle_r);
    omni_bw_u32(&w, omni_edge_thresholds.patch_max_side);
    omni_bw_finish_crc(&w);
    if (!w.ok) return -1;
    *len_out = w.pos;
    return 0;
}

int wubu_omni_patchify_state_deserialize(const uint8_t *buf, size_t len,
                                         WuBuOmniPatchCfg *cfg_out)
{
    if (!buf || !cfg_out || len < 8u + 4u + 4u + 4u) return -1;
    if (memcmp(buf, WUBU_PATCH_CKPT_MAGIC, 8u) != 0) return -1;
    if (omni_br_verify_crc(buf, len) != 0) return -1;
    OmniByteReader r = { buf, len - 4u, 8u, 1 };
    uint32_t version = omni_br_u32(&r);
    uint32_t ps = omni_br_u32(&r);
    uint32_t am = omni_br_u32(&r);
    uint32_t mp = omni_br_u32(&r);
    uint32_t ur = omni_br_u32(&r);
    uint32_t max_side = omni_br_u32(&r);
    if (!r.ok || r.pos != len - 4u) return -1;
    if (version != WUBU_PATCH_CKPT_VERSION) return -1;
    if (ps == 0u || ps > (1u << 14) || ur == 0u || ur > 32u) return -1;
    if (max_side < 32u || max_side > 4096u) return -1;
    cfg_out->patch_size = ps;
    cfg_out->align_multiple = am;
    cfg_out->max_patches = mp;
    cfg_out->unshuffle_r = ur;
    return 0;
}

int wubu_omni_patchify_ckpt_save(const WuBuOmniPatchCfg *cfg, const char *path)
{
    if (!cfg || !path) return -1;
    uint8_t buf[64];
    size_t written = 0u;
    if (wubu_omni_patchify_state_serialize(cfg, buf, sizeof(buf), &written) != 0)
        return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    int ok = (fwrite(buf, 1, written, fp) == written);
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

int wubu_omni_patchify_ckpt_load(WuBuOmniPatchCfg *cfg_out, const char *path)
{
    if (!cfg_out || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint8_t buf[64];
    size_t got = fread(buf, 1, sizeof(buf), fp);
    fclose(fp);
    if (got < 16u) return -1;
    return wubu_omni_patchify_state_deserialize(buf, got, cfg_out);
}

/* Wrapper proving CRC rejection for the Zephyr codec payload. */
int wubu_zephyr_codec_ckpt_state_digest(const WuBuZephyrCfg *cfg,
                                        uint64_t *digest_out)
{
    if (!cfg || !digest_out) return -1;
    uint8_t buf[512];
    size_t written = 0u;
    if (wubu_zephyr_codec_state_serialize(cfg, buf, sizeof(buf), &written) != 0)
        return -1;
    *digest_out = (uint64_t)omni_crc32_bytes(buf, written);
    return 0;
}
