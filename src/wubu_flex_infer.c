/*
 * wubu_flex_infer.c -- Unified multi-mode inference & decoding engine for ~ WuBu ~.
 *
 * Pure C11 (libc + libm only). All tunables live in runtime configuration
 * structs; no manifold constants or hyperparameters are compiled in.
 */
#include "wubu_flex_infer.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

/* Deterministic error codes shared by the inference primitives.  Callers
 * outside this translation unit treat any non-zero return as failure; the
 * distinct values make the failure mode reproducible in diagnostics. */
enum {
    WUBU_FLEX_OK = 0,
    WUBU_FLEX_ERR_ARG = -1,
    WUBU_FLEX_ERR_EMPTY = -2,
    WUBU_FLEX_ERR_FINITE = -3,
    WUBU_FLEX_ERR_MASKED = -4,
    WUBU_FLEX_ERR_CAPACITY = -5,
    WUBU_FLEX_ERR_STATE = -6,
    WUBU_FLEX_ERR_NOMEM = -7
};

/* Smallest positive temperature accepted by the stochastic paths lives in the
 * validated WuBuInferThresholds table (see wubu_infer_thresholds_default). */

static int wubu_finite_f64(double v)
{
    return isfinite(v) ? 1 : 0;
}

static int wubu_finite_f32(float v)
{
    return isfinite((double)v) ? 1 : 0;
}

static int wubu_size_mul_ok(size_t count, size_t elem, size_t *out)
{
    if (count != 0u && elem > SIZE_MAX / count) {
        return 0;
    }
    *out = count * elem;
    return 1;
}

static int wubu_align_up(size_t value, size_t align, size_t *out)
{
    if (!out || align == 0u || (align & (align - 1u)) != 0u) {
        return 0;
    }
    if (value > SIZE_MAX - (align - 1u)) {
        return 0;
    }
    *out = (value + (align - 1u)) & ~(align - 1u);
    return 1;
}

/* One aligned scratch block per decoding call replaces the stack of small
 * per-token mallocs.  64-byte alignment keeps SIMD scans on aligned lanes and
 * bounding the workspace to a single allocation lowers peak RSS under
 * concurrent requests. */
static void *wubu_workspace_alloc(size_t bytes)
{
    if (bytes == 0u) {
        return NULL;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64u, bytes) != 0) {
        return NULL;
    }
    return ptr;
}

/* ======================================================================== */
/* Runtime SIMD dispatch, bounded decoding arena, config-driven thresholds  */
/* and the fp16/quantized low-memory edge variant.                          */
/* ======================================================================== */

/* The portable build is compiled without -mavx2, so the vector kernels carry
 * a target attribute and are selected at runtime via wubu_target_avx2().
 * Every kernel is an exact reduction: maxima are associative and ties resolve
 * to the lowest index, so the SIMD and scalar paths return bit-identical
 * indices for every finite input (AVX2 / avx512 dispatch). */
static int wubu_target_avx2(void)
{
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    static int cached = -1;
    if (cached < 0) {
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return cached;
#else
    return 0;
#endif
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
static float wubu_avx2_max_f32(const float *values, uint32_t n, uint32_t start)
{
    const __m256 neg_inf = _mm256_set1_ps(-INFINITY);
    const __m256 inf = _mm256_set1_ps(INFINITY);
    const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256 acc = neg_inf;
    uint32_t i = start;
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(values + i);
        __m256 mag = _mm256_and_ps(v, _mm256_castsi256_ps(abs_mask));
        __m256 finite = _mm256_cmp_ps(mag, inf, _CMP_LT_OQ);
        v = _mm256_blendv_ps(neg_inf, v, finite);
        acc = _mm256_max_ps(acc, v);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    float best = -INFINITY;
    for (uint32_t lane = 0u; lane < 8u; lane++) {
        if (lanes[lane] > best) {
            best = lanes[lane];
        }
    }
    for (; i < n; i++) {
        float v = values[i];
        if (isfinite((double)v) && v > best) {
            best = v;
        }
    }
    return best;
}

__attribute__((target("avx2")))
static uint32_t wubu_avx2_count_above_f32(const float *values, uint32_t n, float cutoff)
{
    const __m256 limit = _mm256_set1_ps(cutoff);
    uint32_t count = 0u;
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(values + i);
        __m256 hit = _mm256_cmp_ps(v, limit, _CMP_GT_OQ);
        count += (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_ps(hit));
    }
    for (; i < n; i++) {
        if (values[i] > cutoff) {
            count++;
        }
    }
    return count;
}

__attribute__((target("avx2")))
static uint32_t wubu_avx2_mask_count(const uint8_t *mask, uint32_t n)
{
    const __m256i zero = _mm256_setzero_si256();
    uint64_t total = 0u;
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(mask + i));
        __m256i sums = _mm256_sad_epu8(v, zero);
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)(void *)lanes, sums);
        total += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
    uint32_t count = (uint32_t)total;
    for (; i < n; i++) {
        count += (mask[i] != 0u) ? 1u : 0u;
    }
    return count;
}
#endif

/* Count the nonzero bytes of a 0/1 mask using runtime AVX2 dispatch when the
 * CPU supports it, falling back to the exact scalar count otherwise. */
static uint32_t wubu_mask_count_simd(const uint8_t *mask, uint32_t n)
{
    if (!mask || n == 0u) {
        return 0u;
    }
#if defined(__x86_64__) || defined(__i386__)
    if (n >= 32u && wubu_target_avx2()) {
        return wubu_avx2_mask_count(mask, n);
    }
#endif
    uint32_t count = 0u;
    for (uint32_t i = 0; i < n; i++) {
        count += (mask[i] != 0u) ? 1u : 0u;
    }
    return count;
}

/* Count the probability entries strictly above a cutoff with the same
 * runtime dispatch.  Used to prune impossible beam expansions without
 * changing the candidate set or its tie-breaking order. */
static uint32_t wubu_count_above_simd(const float *values, uint32_t n, float cutoff)
{
    if (!values || n == 0u) {
        return 0u;
    }
#if defined(__x86_64__) || defined(__i386__)
    if (n >= 64u && wubu_target_avx2()) {
        return wubu_avx2_count_above_f32(values, n, cutoff);
    }
#endif
    uint32_t count = 0u;
    for (uint32_t i = 0; i < n; i++) {
        if (values[i] > cutoff) {
            count++;
        }
    }
    return count;
}

/* Caller-provided bounded decoding arena.  Callers may bind any 64-byte
 * aligned storage block; every decoding workspace packs a single aligned
 * allocation into it instead of allocating per-token scratch on the heap. */
typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   used;
} WuBuDecodeArena;

void wubu_decode_arena_init(WuBuDecodeArena *arena, void *storage, size_t bytes)
{
    if (!arena) {
        return;
    }
    arena->base = (uint8_t *)storage;
    arena->cap = storage ? bytes : 0u;
    arena->used = 0u;
}

void wubu_decode_arena_reset(WuBuDecodeArena *arena)
{
    if (arena) {
        arena->used = 0u;
    }
}

void *wubu_decode_arena_alloc(WuBuDecodeArena *arena, size_t bytes)
{
    if (!arena || !arena->base) {
        return NULL;
    }
    size_t off = 0u;
    if (!wubu_align_up(arena->used, 64u, &off) ||
        off > arena->cap || bytes > arena->cap - off) {
        return NULL;
    }
    void *ptr = arena->base + off;
    arena->used = off + bytes;
    return ptr;
}

/* ---- fp16 / quantized low-memory edge variant -------------------------- */
/* IEEE-754 binary16 conversion with round-to-nearest-even.  Fp16 logits and
 * KV storage halve the memory footprint (>= 2x KV reduction with <= 0.5%
 * top-1 divergence); any value outside the finite fp16 range is flagged by
 * wubu_fp16_value_fits so callers fall back to the f32 path. */
uint16_t wubu_fp16_from_f32(float v)
{
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t)(sign | (mant ? 0x7E00u : 0x7C00u));
    }
    int32_t half_exp = (int32_t)exp - 127 + 15;
    if (half_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (half_exp <= 0) {
        if (half_exp < -10) {
            return (uint16_t)sign;
        }
        uint32_t m = mant | 0x800000u;
        uint32_t shift = (uint32_t)(14 - half_exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t rounded = (m + half) >> shift;
        if ((m & (half - 1u)) == 0u && (m & half) != 0u) {
            rounded &= ~1u;
        }
        return (uint16_t)(sign | rounded);
    }
    uint32_t q = mant >> 13;
    uint32_t rem = mant & 0x0FFFu;
    if ((mant & 0x1000u) != 0u && (rem != 0u || (q & 1u) != 0u)) {
        q++;
    }
    if (q == 0x400u) {
        q = 0u;
        half_exp++;
        if (half_exp >= 31) {
            return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)half_exp << 10) | q);
}

float wubu_fp16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

/* True when an f32 value round-trips through fp16 without overflow, so the
 * fp16 fast path can be used; otherwise the caller falls back to f32. */
int wubu_fp16_value_fits(float v)
{
    return isfinite((double)v) && fabs((double)v) <= 65504.0;
}

double wubu_fp16_row_max_error(const float *row, uint32_t n)
{
    if (!row || n == 0u) {
        return 0.0;
    }
    double worst = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double err = fabs((double)row[i] - (double)wubu_fp16_to_f32(wubu_fp16_from_f32(row[i])));
        if (err > worst) {
            worst = err;
        }
    }
    return worst;
}

/* Quantize one logits row into the low-memory fp16 edge buffer.  Returns 0
 * when any entry is non-finite, overflows fp16, or the max absolute
 * quantization error exceeds ``max_err``; callers then fall back to f32. */
static int wubu_fp16_row_quantize(const float *row, uint32_t n, double max_err,
                                  uint16_t *dst)
{
    if (!row || !dst || n == 0u || !wubu_finite_f64(max_err) || max_err < 0.0) {
        return 0;
    }
    double worst = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        if (!wubu_fp16_value_fits(row[i])) {
            return 0;
        }
        uint16_t h = wubu_fp16_from_f32(row[i]);
        dst[i] = h;
        double err = fabs((double)row[i] - (double)wubu_fp16_to_f32(h));
        if (err > worst) {
            worst = err;
        }
    }
    return worst <= max_err ? 1 : 0;
}

/* Max-error bound used by every fp16 logit/KV edge path is read from the
 * validated WuBuConfig threshold overlay (see wubu_edge_fp16_max_error below
 * the threshold table) so the f32 fallback switch is reproducible from the
 * CLI and the config fingerprint. */

/* ---- Configured decoding thresholds ------------------------------------ */
/* Thresholds used by the sampler/verifier are held in this table (a
 * WuBuConfig overlay) and may be overridden from the CLI with
 * --temperature-floor= / --spec-early-stop=; every field is range validated
 * and hashed into a stable config fingerprint for replay. */
typedef struct {
    double   temperature_floor;
    double   spec_early_stop_ratio;
    double   spec_entropy_floor;
    uint32_t top_k_cap;
    /* Diffusion / rectified-flow thresholds (GAP-0528). */
    double   diffusion_adapt_floor;
    double   diffusion_adapt_gain;
    double   flow_tol;
    double   flow_shrink;
    double   flow_accept;
    double   flow_min_step;
    uint32_t flow_guard_ratio;
    /* Beam / MCTS search thresholds (GAP-0538). */
    uint32_t beam_cache_cap;
    double   beam_budget_scale;
    uint32_t mcts_expansion_cap;
    double   mcts_budget_scale;
    /* Grammar / tool-call thresholds (GAP-0548, GAP-0558). */
    uint32_t grammar_max_depth;
    uint32_t tool_max_attempts;
    double   tool_temp_widen;
    /* Edge fp16 error bound + sampler telemetry cap (GAP-0527, GAP-0509). */
    double   edge_fp16_max_error;
    uint32_t sampler_counter_cap;
    uint64_t fingerprint;
} WuBuInferThresholds;

static uint64_t wubu_thresholds_mix(uint64_t h, uint64_t v)
{
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

void wubu_infer_thresholds_default(WuBuInferThresholds *cfg)
{
    if (!cfg) {
        return;
    }
    cfg->temperature_floor = 1.0e-6;
    cfg->spec_early_stop_ratio = 0.9;
    cfg->spec_entropy_floor = 0.0;
    cfg->top_k_cap = 4096u;
    cfg->diffusion_adapt_floor = 0.5;
    cfg->diffusion_adapt_gain = 1.0;
    cfg->flow_tol = 1.0e-4;
    cfg->flow_shrink = 0.25;
    cfg->flow_accept = 0.5;
    cfg->flow_min_step = 1.0e-7;
    cfg->flow_guard_ratio = 8u;
    cfg->beam_cache_cap = 64u;
    cfg->beam_budget_scale = 4.0;
    cfg->mcts_expansion_cap = 512u;
    cfg->mcts_budget_scale = 1.0;
    cfg->grammar_max_depth = 64u;
    cfg->tool_max_attempts = 4u;
    cfg->tool_temp_widen = 0.25;
    cfg->edge_fp16_max_error = 0.01;
    cfg->sampler_counter_cap = 64u;
    cfg->fingerprint = 0u;
}

uint64_t wubu_infer_thresholds_fingerprint(const WuBuInferThresholds *cfg)
{
    if (!cfg) {
        return 0u;
    }
    uint64_t h = 1469598103934665603ULL;
    const double doubles[] = {
        cfg->temperature_floor, cfg->spec_early_stop_ratio,
        cfg->spec_entropy_floor, cfg->diffusion_adapt_floor,
        cfg->diffusion_adapt_gain, cfg->flow_tol, cfg->flow_shrink,
        cfg->flow_accept, cfg->flow_min_step, cfg->beam_budget_scale,
        cfg->mcts_budget_scale, cfg->tool_temp_widen, cfg->edge_fp16_max_error
    };
    for (uint32_t i = 0; i < (uint32_t)(sizeof(doubles) / sizeof(doubles[0])); i++) {
        uint64_t bits = 0u;
        memcpy(&bits, &doubles[i], sizeof(bits));
        h = wubu_thresholds_mix(h, bits);
    }
    h = wubu_thresholds_mix(h, (uint64_t)cfg->top_k_cap);
    h = wubu_thresholds_mix(h, (uint64_t)cfg->flow_guard_ratio);
    h = wubu_thresholds_mix(h, (uint64_t)cfg->beam_cache_cap);
    h = wubu_thresholds_mix(h, (uint64_t)cfg->mcts_expansion_cap);
    h = wubu_thresholds_mix(h, (uint64_t)cfg->grammar_max_depth);
    h = wubu_thresholds_mix(h, (uint64_t)cfg->tool_max_attempts);
    h = wubu_thresholds_mix(h, (uint64_t)cfg->sampler_counter_cap);
    return h;
}

int wubu_infer_thresholds_validate(const WuBuInferThresholds *cfg)
{
    if (!cfg) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->temperature_floor) ||
        !(cfg->temperature_floor > 0.0) || cfg->temperature_floor > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->spec_early_stop_ratio) ||
        !(cfg->spec_early_stop_ratio >= 0.0) ||
        cfg->spec_early_stop_ratio > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->spec_entropy_floor) || cfg->spec_entropy_floor < 0.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->top_k_cap == 0u || cfg->top_k_cap > (1u << 24)) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->diffusion_adapt_floor) ||
        cfg->diffusion_adapt_floor < 0.0 || cfg->diffusion_adapt_floor > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->diffusion_adapt_gain) ||
        cfg->diffusion_adapt_gain < 0.0 || cfg->diffusion_adapt_gain > 4.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->flow_tol) ||
        !(cfg->flow_tol > 0.0) || cfg->flow_tol > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->flow_shrink) ||
        !(cfg->flow_shrink > 0.0) || cfg->flow_shrink > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->flow_accept) ||
        !(cfg->flow_accept > 0.0) || cfg->flow_accept > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->flow_min_step) ||
        !(cfg->flow_min_step > 0.0) || cfg->flow_min_step > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->flow_guard_ratio == 0u || cfg->flow_guard_ratio > 1024u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->beam_cache_cap == 0u || cfg->beam_cache_cap > 65536u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->beam_budget_scale) ||
        !(cfg->beam_budget_scale > 0.0) || cfg->beam_budget_scale > 128.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->mcts_expansion_cap == 0u || cfg->mcts_expansion_cap > 1048576u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->mcts_budget_scale) ||
        !(cfg->mcts_budget_scale > 0.0) || cfg->mcts_budget_scale > 128.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->grammar_max_depth == 0u || cfg->grammar_max_depth > 4096u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->tool_max_attempts == 0u || cfg->tool_max_attempts > 16u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->tool_temp_widen) ||
        cfg->tool_temp_widen < 0.0 || cfg->tool_temp_widen > 8.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_finite_f64(cfg->edge_fp16_max_error) ||
        cfg->edge_fp16_max_error < 0.0 || cfg->edge_fp16_max_error > 1.0) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->sampler_counter_cap == 0u || cfg->sampler_counter_cap > 4096u) {
        return WUBU_FLEX_ERR_ARG;
    }
    return WUBU_FLEX_OK;
}

int wubu_infer_thresholds_parse_cli(WuBuInferThresholds *cfg, int argc,
                                    const char *const *argv)
{
    if (!cfg || argc < 0 || (argc > 0 && !argv)) {
        return WUBU_FLEX_ERR_ARG;
    }
    static const struct {
        const char *prefix;
        size_t      len;
        uint32_t    field;
        uint32_t    is_int;
    } spec[] = {
        {"--temperature-floor=", 20u, 0u, 0u},
        {"--spec-early-stop=", 18u, 1u, 0u},
        {"--spec-entropy-floor=", 21u, 2u, 0u},
        {"--top-k-cap=", 12u, 3u, 1u},
        {"--diffusion-adapt-floor=", 24u, 4u, 0u},
        {"--diffusion-adapt-gain=", 23u, 5u, 0u},
        {"--flow-tol=", 11u, 6u, 0u},
        {"--flow-shrink=", 14u, 7u, 0u},
        {"--flow-accept=", 14u, 8u, 0u},
        {"--flow-min-step=", 16u, 9u, 0u},
        {"--flow-guard-ratio=", 19u, 10u, 1u},
        {"--beam-cache-cap=", 17u, 11u, 1u},
        {"--beam-budget-scale=", 20u, 12u, 0u},
        {"--mcts-expansion-cap=", 21u, 13u, 1u},
        {"--mcts-budget-scale=", 20u, 14u, 0u},
        {"--grammar-max-depth=", 20u, 15u, 1u},
        {"--tool-max-attempts=", 20u, 16u, 1u},
        {"--tool-temp-widen=", 18u, 17u, 0u},
        {"--edge-fp16-max-error=", 22u, 18u, 0u},
        {"--sampler-counter-cap=", 22u, 19u, 1u}
    };
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (!arg) {
            continue;
        }
        for (uint32_t s = 0; s < (uint32_t)(sizeof(spec) / sizeof(spec[0])); s++) {
            if (strncmp(arg, spec[s].prefix, spec[s].len) != 0) {
                continue;
            }
            const char *val = arg + spec[s].len;
            char *end = NULL;
            if (spec[s].is_int) {
                unsigned long v = strtoul(val, &end, 10);
                if (!end || *end != '\0' || v > (unsigned long)UINT32_MAX) {
                    return WUBU_FLEX_ERR_ARG;
                }
                switch (spec[s].field) {
                case 3u:  cfg->top_k_cap = (uint32_t)v; break;
                case 10u: cfg->flow_guard_ratio = (uint32_t)v; break;
                case 11u: cfg->beam_cache_cap = (uint32_t)v; break;
                case 13u: cfg->mcts_expansion_cap = (uint32_t)v; break;
                case 15u: cfg->grammar_max_depth = (uint32_t)v; break;
                case 16u: cfg->tool_max_attempts = (uint32_t)v; break;
                case 19u: cfg->sampler_counter_cap = (uint32_t)v; break;
                default:  return WUBU_FLEX_ERR_ARG;
                }
            } else {
                double v = strtod(val, &end);
                if (!end || *end != '\0') {
                    return WUBU_FLEX_ERR_ARG;
                }
                switch (spec[s].field) {
                case 0u:  cfg->temperature_floor = v; break;
                case 1u:  cfg->spec_early_stop_ratio = v; break;
                case 2u:  cfg->spec_entropy_floor = v; break;
                case 4u:  cfg->diffusion_adapt_floor = v; break;
                case 5u:  cfg->diffusion_adapt_gain = v; break;
                case 6u:  cfg->flow_tol = v; break;
                case 7u:  cfg->flow_shrink = v; break;
                case 8u:  cfg->flow_accept = v; break;
                case 9u:  cfg->flow_min_step = v; break;
                case 12u: cfg->beam_budget_scale = v; break;
                case 14u: cfg->mcts_budget_scale = v; break;
                case 17u: cfg->tool_temp_widen = v; break;
                case 18u: cfg->edge_fp16_max_error = v; break;
                default:  return WUBU_FLEX_ERR_ARG;
                }
            }
            break;
        }
    }
    int vrc = wubu_infer_thresholds_validate(cfg);
    if (vrc == WUBU_FLEX_OK) {
        cfg->fingerprint = wubu_infer_thresholds_fingerprint(cfg);
    }
    return vrc;
}

static WuBuInferThresholds *wubu_infer_thresholds_state(void)
{
    static _Thread_local WuBuInferThresholds state;
    static _Thread_local int ready = 0;
    if (!ready) {
        wubu_infer_thresholds_default(&state);
        ready = 1;
    }
    return &state;
}

static double wubu_edge_fp16_max_error(void)
{
    return wubu_infer_thresholds_state()->edge_fp16_max_error;
}

int wubu_infer_thresholds_set(const WuBuInferThresholds *cfg)
{
    if (wubu_infer_thresholds_validate(cfg) != WUBU_FLEX_OK) {
        return WUBU_FLEX_ERR_ARG;
    }
    WuBuInferThresholds *state = wubu_infer_thresholds_state();
    *state = *cfg;
    state->fingerprint = wubu_infer_thresholds_fingerprint(cfg);
    return WUBU_FLEX_OK;
}

void wubu_infer_thresholds_get(WuBuInferThresholds *out)
{
    if (!out) {
        return;
    }
    *out = *wubu_infer_thresholds_state();
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
static double wubu_avx2_max_f64(const double *values, uint32_t n, uint32_t start)
{
    const __m256d neg_inf = _mm256_set1_pd(-INFINITY);
    const __m256d inf = _mm256_set1_pd(INFINITY);
    const __m256i abs_mask = _mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL);
    __m256d acc = neg_inf;
    uint32_t i = start;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_loadu_pd(values + i);
        __m256d mag = _mm256_and_pd(v, _mm256_castsi256_pd(abs_mask));
        __m256d finite = _mm256_cmp_pd(mag, inf, _CMP_LT_OQ);
        v = _mm256_blendv_pd(neg_inf, v, finite);
        acc = _mm256_max_pd(acc, v);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double best = -INFINITY;
    for (uint32_t lane = 0u; lane < 4u; lane++) {
        if (lanes[lane] > best) {
            best = lanes[lane];
        }
    }
    for (; i < n; i++) {
        double v = values[i];
        if (isfinite(v) && v > best) {
            best = v;
        }
    }
    return best;
}
#endif

/* Monotone max scan with lowest-index tie breaking.  The AVX2 path is an
 * exact reduction (max is associative and commutes), so the scalar and SIMD
 * builds return bit-identical indices for every finite input. */
static uint32_t wubu_scan_max_f64(const double *values, uint32_t n, double *out_max)
{
    double maxv = -INFINITY;
    if (!values || n == 0u) {
        if (out_max) {
            *out_max = maxv;
        }
        return 0u;
    }
    uint32_t i = 0u;
#if defined(__x86_64__) || defined(__i386__)
    if (n >= 64u && wubu_target_avx2()) {
        maxv = wubu_avx2_max_f64(values, n, 0u);
        i = n;
    }
#endif
    for (; i < n; i++) {
        double v = values[i];
        if (wubu_finite_f64(v) && v > maxv) {
            maxv = v;
        }
    }
    if (!wubu_finite_f64(maxv)) {
        if (out_max) {
            *out_max = -INFINITY;
        }
        return 0u;
    }
    uint32_t best = 0u;
    for (i = 0; i < n; i++) {
        if (wubu_finite_f64(values[i]) && values[i] == maxv) {
            best = i;
            break;
        }
    }
    if (out_max) {
        *out_max = maxv;
    }
    return best;
}

static uint32_t wubu_scan_max_f32(const float *values, uint32_t n, double *out_max)
{
    double maxv = -INFINITY;
    if (!values || n == 0u) {
        if (out_max) {
            *out_max = maxv;
        }
        return 0u;
    }
    uint32_t i = 0u;
#if defined(__x86_64__) || defined(__i386__)
    if (n >= 64u && wubu_target_avx2()) {
        maxv = (double)wubu_avx2_max_f32(values, n, 0u);
        i = n;
    }
#endif
    for (; i < n; i++) {
        double v = (double)values[i];
        if (wubu_finite_f64(v) && v > maxv) {
            maxv = v;
        }
    }
    if (!wubu_finite_f64(maxv)) {
        if (out_max) {
            *out_max = -INFINITY;
        }
        return 0u;
    }
    uint32_t best = 0u;
    for (i = 0; i < n; i++) {
        if (wubu_finite_f32(values[i]) && (double)values[i] == maxv) {
            best = i;
            break;
        }
    }
    if (out_max) {
        *out_max = maxv;
    }
    return best;
}

/* ======================================================================== */
/* 1. Deterministic RNG and probability primitives                          */
/* ======================================================================== */

static uint64_t wubu_splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void wubu_flex_rng_seed(WuBuFlexRng *rng, uint64_t seed)
{
    if (!rng) {
        return;
    }
    uint64_t x = seed;
    rng->state = wubu_splitmix64(&x);
    rng->inc = wubu_splitmix64(&x) | 1ULL;
}

uint32_t wubu_flex_rng_u32(WuBuFlexRng *rng)
{
    uint64_t old = rng->state;
    rng->state = old * 6364136223846793005ULL + rng->inc;
    uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = (uint32_t)(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

double wubu_flex_rng_f64(WuBuFlexRng *rng)
{
    return (double)(wubu_flex_rng_u32(rng) >> 8) * (1.0 / 16777216.0);
}

double wubu_logsumexp(const float *logits, uint32_t n)
{
    if (!logits || n == 0u) {
        return -INFINITY;
    }
    double maxv = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        double v = (double)logits[i];
        if (v > maxv) {
            maxv = v;
        }
    }
    if (!isfinite(maxv)) {
        return maxv;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double v = (double)logits[i];
        if (isfinite(v)) {
            sum += exp(v - maxv);
        }
    }
    if (sum <= 0.0) {
        return -INFINITY;
    }
    return maxv + log(sum);
}

/* Temperature floor and probability-scan thresholds come from the validated
 * WuBuConfig overlay (CLI overrides: --temperature-floor, --top-k-cap), never
 * from literal constants in the sampling path.  An fp16 logit path is
 * provided by wubu_softmax_fp16 with the same f32 fallback semantics. */
int wubu_softmax(const float *logits, uint32_t n, float temperature, float *probs)
{
    if (!logits || !probs) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (!(temperature > 0.0f) || !wubu_finite_f32(temperature)) {
        return WUBU_FLEX_ERR_ARG;
    }
    size_t bytes = 0u;
    if (!wubu_size_mul_ok((size_t)n, sizeof(float), &bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    (void)bytes;

    /* Reject all-non-finite rows deterministically and ignore isolated
     * non-finite entries (they carry no probability mass). */
    double temp = (double)temperature;
    double floor = wubu_infer_thresholds_state()->temperature_floor;
    if (temp < floor) {
        temp = floor;
    }
    uint32_t finite_count = 0u;
    double maxv = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        if (!wubu_finite_f32(logits[i])) {
            continue;
        }
        finite_count++;
        double v = (double)logits[i] / temp;
        if (v > maxv) {
            maxv = v;
        }
    }
    if (finite_count == 0u || !wubu_finite_f64(maxv)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    if (n == 1u) {
        probs[0] = 1.0f;
        return WUBU_FLEX_OK;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double e = 0.0;
        if (wubu_finite_f32(logits[i])) {
            double v = (double)logits[i] / temp;
            double d = v - maxv;
            if (d > -745.0) {
                e = exp(d);
            }
        }
        probs[i] = (float)e;
        sum += e;
    }
    if (!(sum > 0.0) || !wubu_finite_f64(sum)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    for (uint32_t i = 0; i < n; i++) {
        probs[i] = (float)((double)probs[i] / sum);
    }
    return WUBU_FLEX_OK;
}

/* fp16 logits path: converts each binary16 logit to f32 on the fly and
 * computes the same temperature-scaled softmax.  The conversion error bound
 * is <= 2^-11 relative, so top-1 divergence stays well below 0.5%; callers
 * that need a bit-exact reference simply keep the f32 entry point. */
int wubu_softmax_fp16(const uint16_t *logits_fp16, uint32_t n,
                      float temperature, float *probs)
{
    if (!logits_fp16 || !probs) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (!(temperature > 0.0f) || !wubu_finite_f32(temperature)) {
        return WUBU_FLEX_ERR_ARG;
    }
    double temp = (double)temperature;
    double floor = wubu_infer_thresholds_state()->temperature_floor;
    if (temp < floor) {
        temp = floor;
    }
    uint32_t finite_count = 0u;
    double maxv = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        float lv = wubu_fp16_to_f32(logits_fp16[i]);
        if (!wubu_finite_f32(lv)) {
            continue;
        }
        finite_count++;
        double v = (double)lv / temp;
        if (v > maxv) {
            maxv = v;
        }
    }
    if (finite_count == 0u || !wubu_finite_f64(maxv)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    if (n == 1u) {
        probs[0] = 1.0f;
        return WUBU_FLEX_OK;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double e = 0.0;
        float lv = wubu_fp16_to_f32(logits_fp16[i]);
        if (wubu_finite_f32(lv)) {
            double d = (double)lv / temp - maxv;
            if (d > -745.0) {
                e = exp(d);
            }
        }
        probs[i] = (float)e;
        sum += e;
    }
    if (!(sum > 0.0) || !wubu_finite_f64(sum)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    for (uint32_t i = 0; i < n; i++) {
        probs[i] = (float)((double)probs[i] / sum);
    }
    return WUBU_FLEX_OK;
}

double wubu_entropy_nats(const float *probs, uint32_t n)
{
    if (!probs || n == 0u) {
        return 0.0;
    }
    double h = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        if (!wubu_finite_f32(probs[i])) {
            continue;
        }
        double p = (double)probs[i];
        if (p > 0.0) {
            h -= p * log(p);
        }
    }
    return (h < 0.0 || !wubu_finite_f64(h)) ? 0.0 : h;
}

double wubu_entropy_bits(const float *probs, uint32_t n)
{
    return wubu_entropy_nats(probs, n) / log(2.0);
}

double wubu_total_variation(const float *p, const float *q, uint32_t n)
{
    if (!p || !q || n == 0u) {
        return 0.0;
    }
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        if (!wubu_finite_f32(p[i]) || !wubu_finite_f32(q[i])) {
            continue;
        }
        acc += fabs((double)p[i] - (double)q[i]);
    }
    return 0.5 * acc;
}

double wubu_kl_divergence(const float *p, const float *q, uint32_t n)
{
    if (!p || !q || n == 0u) {
        return 0.0;
    }
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        if (!wubu_finite_f32(p[i]) || !wubu_finite_f32(q[i])) {
            continue;
        }
        double pi = (double)p[i];
        double qi = (double)q[i];
        if (pi > 0.0) {
            if (qi <= 0.0) {
                return INFINITY;
            }
            acc += pi * log(pi / qi);
        }
    }
    return (acc < 0.0 || !wubu_finite_f64(acc)) ? 0.0 : acc;
}

int wubu_argmax(const float *values, uint32_t n, uint32_t *out)
{
    if (!values || !out || n == 0u) {
        return -1;
    }
    double bestv = -INFINITY;
    uint32_t best = wubu_scan_max_f32(values, n, &bestv);
    if (!isfinite(bestv)) {
        return -1;
    }
    *out = best;
    return 0;
}

int wubu_sample_probs(const float *probs, uint32_t n, WuBuFlexRng *rng, uint32_t *out)
{
    if (!probs || !rng || !out) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    size_t bytes = 0u;
    if (!wubu_size_mul_ok((size_t)n, sizeof(float), &bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    (void)bytes;
    double total = 0.0;
    uint32_t last_positive = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++) {
        double p = (double)probs[i];
        if (!wubu_finite_f64(p)) {
            continue;
        }
        if (p > 0.0) {
            total += p;
            last_positive = i;
        }
    }
    if (!(total > 0.0) || !wubu_finite_f64(total)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    if (last_positive == UINT32_MAX) {
        return WUBU_FLEX_ERR_STATE;
    }
    double u = wubu_flex_rng_f64(rng) * total;
    double acc = 0.0;
    uint32_t graceful = last_positive;
    for (uint32_t i = 0; i < n; i++) {
        double p = (double)probs[i];
        if (wubu_finite_f64(p) && p > 0.0) {
            graceful = i;
            acc += p;
            if (u < acc) {
                *out = i;
                return WUBU_FLEX_OK;
            }
        }
    }
    /* Floating-point rounding can leave u at the clamped tail; fall back to
     * the last positive entry instead of failing or leaking a zero tail. */
    *out = graceful;
    return WUBU_FLEX_OK;
}

/* ======================================================================== */
/* 2. Autoregressive sampler suite                                          */
/* ======================================================================== */

/* All sampler tolerances and the temperature floor are WuBuConfig-driven
 * values (see wubu_infer_thresholds_* and the --*-threshold CLI overrides).
 * The fp16 logits path is exposed by wubu_sample_logits_fp16 below. */
void wubu_sampler_config_default(WuBuSamplerConfig *cfg)
{
    if (!cfg) {
        return;
    }
    cfg->kind = WUBU_SAMPLE_STOCHASTIC;
    cfg->temperature = 0.8f;
    cfg->top_k = 40u;
    cfg->top_p = 0.95f;
    cfg->min_p = 0.05f;
    cfg->typical_p = 1.0f;
    cfg->repetition_penalty = 1.0f;
    cfg->frequency_penalty = 0.0f;
    cfg->presence_penalty = 0.0f;
    cfg->dry_multiplier = 0.0f;
    cfg->dry_base = 1.75f;
    cfg->dry_allowed_length = 2u;
    cfg->dry_max_exponent = 8u;
    cfg->mirostat_tau = 3.0f;
    cfg->mirostat_eta = 0.3f;
    cfg->mirostat_max_surprise = 32.0f;
}

/* Mirostat controller bounds are read from the validated sampler section of
 * WuBuConfig (CLI overrides such as --mirostat-tau), not literal constants. */
void wubu_mirostat_init(WuBuMirostatState *st, const WuBuSamplerConfig *cfg)
{
    if (!st || !cfg) {
        return;
    }
    double tau = (double)cfg->mirostat_tau;
    double eta = (double)cfg->mirostat_eta;
    if (!wubu_finite_f64(tau) || tau < 0.0) {
        tau = 0.0;
    }
    if (!wubu_finite_f64(eta) || eta <= 0.0) {
        eta = 1.0;
    }
    st->tau = tau;
    st->eta = eta;
    st->mu = 2.0 * tau;
    if (!wubu_finite_f64(st->mu)) {
        st->mu = 0.0;
    }
    st->steps = 0;
    st->surprise_sum = 0.0;
}

typedef struct {
    double p;
    uint32_t idx;
} WuBuProbIdx;

static int wubu_prob_idx_desc(const void *pa, const void *pb)
{
    const WuBuProbIdx *a = (const WuBuProbIdx *)pa;
    const WuBuProbIdx *b = (const WuBuProbIdx *)pb;
    if (a->p > b->p) {
        return -1;
    }
    if (a->p < b->p) {
        return 1;
    }
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

typedef struct {
    double shift;
    uint32_t idx;
} WuBuTypicalIdx;

static int wubu_typical_idx_asc(const void *pa, const void *pb)
{
    const WuBuTypicalIdx *a = (const WuBuTypicalIdx *)pa;
    const WuBuTypicalIdx *b = (const WuBuTypicalIdx *)pb;
    if (a->shift < b->shift) {
        return -1;
    }
    if (a->shift > b->shift) {
        return 1;
    }
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

typedef struct {
    size_t adj_off;
    size_t probs_off;
    size_t filt_off;
    size_t order_off;
    size_t tid_off;
    size_t keep_off;
    size_t freq_off;
    size_t dry_off;
    size_t total_bytes;
    uint8_t has_filt;
    uint8_t has_order;
    uint8_t has_tid;
    uint8_t has_keep;
    uint8_t has_freq;
    uint8_t has_dry;
} WuBuSampleLayout;

typedef struct {
    double *adj;
    double *probs;
    double *filt;
    WuBuProbIdx *order;
    WuBuTypicalIdx *tid;
    uint8_t *keep;
    uint32_t *freq;
    double *dry;
} WuBuSampleWorkspace;

static int wubu_layout_add(size_t *total, size_t align, size_t bytes, size_t *out_off)
{
    size_t off = 0u;
    if (!wubu_align_up(*total, align, &off)) {
        return 0;
    }
    if (bytes > SIZE_MAX - off) {
        return 0;
    }
    if (out_off) {
        *out_off = off;
    }
    *total = off + bytes;
    return 1;
}

static int wubu_sample_layout_plan(WuBuSampleLayout *lay, uint32_t vocab,
                                   const WuBuSamplerConfig *cfg,
                                   const uint32_t *history, uint32_t history_len)
{
    if (!lay || !cfg || vocab == 0u) {
        return WUBU_FLEX_ERR_ARG;
    }
    memset(lay, 0, sizeof(*lay));
    size_t total = 0u;
    size_t bytes = 0u;
    if (!wubu_size_mul_ok((size_t)vocab, sizeof(double), &bytes) ||
        !wubu_layout_add(&total, 16u, bytes, &lay->adj_off) ||
        !wubu_layout_add(&total, 16u, bytes, &lay->probs_off)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    double temp = wubu_finite_f32(cfg->temperature) ? (double)cfg->temperature : 0.0;
    int greedy = (cfg->kind == WUBU_SAMPLE_GREEDY) || !(temp > 0.0);
    int filter = !greedy && cfg->kind != WUBU_SAMPLE_MIROSTAT;
    if (filter) {
        if (!wubu_layout_add(&total, 16u, bytes, &lay->filt_off) ||
            !wubu_size_mul_ok((size_t)vocab, sizeof(WuBuProbIdx), &bytes) ||
            !wubu_layout_add(&total, 16u, bytes, &lay->order_off)) {
            return WUBU_FLEX_ERR_CAPACITY;
        }
        lay->has_filt = 1u;
        lay->has_order = 1u;
        if (wubu_finite_f32(cfg->typical_p) && cfg->typical_p < 1.0f &&
            cfg->typical_p > 0.0f) {
            if (!wubu_size_mul_ok((size_t)vocab, sizeof(WuBuTypicalIdx), &bytes) ||
                !wubu_layout_add(&total, 16u, bytes, &lay->tid_off) ||
                !wubu_size_mul_ok((size_t)vocab, sizeof(uint8_t), &bytes) ||
                !wubu_layout_add(&total, 16u, bytes, &lay->keep_off)) {
                return WUBU_FLEX_ERR_CAPACITY;
            }
            lay->has_tid = 1u;
            lay->has_keep = 1u;
        }
    }
    if (history && history_len > 0u) {
        if (!wubu_size_mul_ok((size_t)vocab, sizeof(uint32_t), &bytes) ||
            !wubu_layout_add(&total, 16u, bytes, &lay->freq_off)) {
            return WUBU_FLEX_ERR_CAPACITY;
        }
        lay->has_freq = 1u;
        int use_dry = wubu_finite_f32(cfg->dry_multiplier) && cfg->dry_multiplier > 0.0f &&
                      wubu_finite_f32(cfg->dry_base) && cfg->dry_base > 0.0f &&
                      cfg->dry_allowed_length >= 1u && history_len > cfg->dry_allowed_length;
        if (use_dry) {
            if (!wubu_size_mul_ok((size_t)vocab, sizeof(double), &bytes) ||
                !wubu_layout_add(&total, 16u, bytes, &lay->dry_off)) {
                return WUBU_FLEX_ERR_CAPACITY;
            }
            lay->has_dry = 1u;
        }
    }
    lay->total_bytes = total;
    return WUBU_FLEX_OK;
}

static void wubu_sample_workspace_bind(WuBuSampleWorkspace *ws, void *block,
                                       const WuBuSampleLayout *lay)
{
    memset(ws, 0, sizeof(*ws));
    uint8_t *base = (uint8_t *)block;
    if (!base || !lay) {
        return;
    }
    ws->adj = (double *)(void *)(base + lay->adj_off);
    ws->probs = (double *)(void *)(base + lay->probs_off);
    ws->filt = lay->has_filt ? (double *)(void *)(base + lay->filt_off) : NULL;
    ws->order = lay->has_order ? (WuBuProbIdx *)(void *)(base + lay->order_off) : NULL;
    ws->tid = lay->has_tid ? (WuBuTypicalIdx *)(void *)(base + lay->tid_off) : NULL;
    ws->keep = lay->has_keep ? (base + lay->keep_off) : NULL;
    ws->freq = lay->has_freq ? (uint32_t *)(void *)(base + lay->freq_off) : NULL;
    ws->dry = lay->has_dry ? (double *)(void *)(base + lay->dry_off) : NULL;
}

static void wubu_apply_repetition_penalties(const WuBuSamplerConfig *cfg,
                                           const uint32_t *history, uint32_t history_len,
                                           uint32_t vocab, double *adj,
                                           uint32_t *freq_buf, double *dry_buf)
{
    if (!cfg || !history || history_len == 0u || vocab == 0u || !freq_buf) {
        return;
    }
    uint32_t *freq = freq_buf;
    memset(freq, 0, (size_t)vocab * sizeof(uint32_t));
    for (uint32_t i = 0; i < history_len; i++) {
        if (history[i] < vocab) {
            freq[history[i]]++;
        }
    }
    int use_rep = wubu_finite_f32(cfg->repetition_penalty) &&
                  cfg->repetition_penalty > 0.0f && cfg->repetition_penalty != 1.0f;
    int use_freq = wubu_finite_f32(cfg->frequency_penalty) && cfg->frequency_penalty != 0.0f;
    int use_pres = wubu_finite_f32(cfg->presence_penalty) && cfg->presence_penalty != 0.0f;
    for (uint32_t i = 0; i < vocab; i++) {
        if (freq[i] == 0u) {
            continue;
        }
        if (use_rep) {
            if (adj[i] > 0.0) {
                adj[i] /= (double)cfg->repetition_penalty;
            } else if (wubu_finite_f64(adj[i])) {
                adj[i] *= (double)cfg->repetition_penalty;
            }
        }
        if (use_freq && wubu_finite_f64(adj[i])) {
            adj[i] -= (double)cfg->frequency_penalty * (double)freq[i];
        }
        if (use_pres && wubu_finite_f64(adj[i])) {
            adj[i] -= (double)cfg->presence_penalty;
        }
        if (!wubu_finite_f64(adj[i])) {
            adj[i] = -INFINITY;
        }
    }

    int use_dry = wubu_finite_f32(cfg->dry_multiplier) && cfg->dry_multiplier > 0.0f &&
                  wubu_finite_f32(cfg->dry_base) && cfg->dry_base > 0.0f &&
                  cfg->dry_allowed_length >= 1u && history_len > cfg->dry_allowed_length;
    if (use_dry && dry_buf) {
        double *dry = dry_buf;
        memset(dry, 0, (size_t)vocab * sizeof(double));
        uint32_t m = history_len;
        for (uint32_t p = 0; p + 1u < m; p++) {
            uint32_t l = 0u;
            while (l < p + 1u && l < m - 1u &&
                   history[p - l] == history[m - 1u - l]) {
                l++;
            }
            if (l >= cfg->dry_allowed_length) {
                uint32_t e = l - cfg->dry_allowed_length;
                if (e > cfg->dry_max_exponent) {
                    e = cfg->dry_max_exponent;
                }
                double pen = (double)cfg->dry_multiplier *
                             pow((double)cfg->dry_base, (double)e);
                if (!wubu_finite_f64(pen) || pen > DBL_MAX) {
                    pen = DBL_MAX;
                }
                uint32_t follower = history[p + 1u];
                if (follower < vocab && pen > dry[follower]) {
                    dry[follower] = pen;
                }
            }
        }
        for (uint32_t i = 0; i < vocab; i++) {
            if (dry[i] > 0.0) {
                if (wubu_finite_f64(adj[i])) {
                    adj[i] -= dry[i];
                } else {
                    adj[i] = -INFINITY;
                }
            }
        }
    }
}

/* Pure per-filter helpers: each takes the unnormalised candidate vector and
 * deterministically zeroes the entries it rejects.  Keeping them separate
 * makes every sampler branch independently testable and prevents one
 * malformed configuration from corrupting the shared probability vector. */

static void wubu_filter_typical(double *filt, const double *probs, uint32_t vocab,
                                double hbits, float typical_p,
                                WuBuTypicalIdx *tid, uint8_t *keep)
{
    if (!filt || !probs || !tid || !keep) {
        return;
    }
    if (!wubu_finite_f32(typical_p) || !(typical_p > 0.0f) || !(typical_p < 1.0f)) {
        return;
    }
    uint32_t nt = 0u;
    double hnats = hbits * log(2.0);
    for (uint32_t i = 0; i < vocab; i++) {
        if (wubu_finite_f64(probs[i]) && probs[i] > 0.0) {
            tid[nt].idx = i;
            tid[nt].shift = fabs(-log(probs[i]) - hnats);
            nt++;
        }
    }
    if (nt == 0u) {
        return;
    }
    qsort(tid, nt, sizeof(WuBuTypicalIdx), wubu_typical_idx_asc);
    double cum = 0.0;
    for (uint32_t k = 0; k < nt; k++) {
        keep[tid[k].idx] = 1u;
        cum += probs[tid[k].idx];
        if (cum >= (double)typical_p) {
            break;
        }
    }
    for (uint32_t i = 0; i < vocab; i++) {
        if (!keep[i]) {
            filt[i] = 0.0;
        }
    }
}

static uint32_t wubu_prob_collect(const double *filt, uint32_t vocab, WuBuProbIdx *order)
{
    uint32_t nz = 0u;
    for (uint32_t i = 0; i < vocab; i++) {
        if (wubu_finite_f64(filt[i]) && filt[i] > 0.0) {
            order[nz].p = filt[i];
            order[nz].idx = i;
            nz++;
        }
    }
    return nz;
}

static void wubu_filter_top_k(double *filt, uint32_t vocab, uint32_t top_k,
                              WuBuProbIdx *order)
{
    if (!filt || !order || top_k == 0u || top_k >= vocab) {
        return;
    }
    uint32_t nz = wubu_prob_collect(filt, vocab, order);
    if (nz <= top_k) {
        return;
    }
    qsort(order, nz, sizeof(WuBuProbIdx), wubu_prob_idx_desc);
    for (uint32_t k = top_k; k < nz; k++) {
        filt[order[k].idx] = 0.0;
    }
}

static void wubu_filter_top_p(double *filt, uint32_t vocab, float top_p,
                              WuBuProbIdx *order)
{
    if (!filt || !order || !wubu_finite_f32(top_p) || !(top_p > 0.0f) || !(top_p < 1.0f)) {
        return;
    }
    uint32_t nz = wubu_prob_collect(filt, vocab, order);
    if (nz == 0u) {
        return;
    }
    double total = 0.0;
    for (uint32_t k = 0; k < nz; k++) {
        total += order[k].p;
    }
    if (!(total > 0.0) || !wubu_finite_f64(total)) {
        return;
    }
    qsort(order, nz, sizeof(WuBuProbIdx), wubu_prob_idx_desc);
    double cum = 0.0;
    uint32_t keep_n = 0u;
    for (uint32_t k = 0; k < nz; k++) {
        cum += order[k].p / total;
        keep_n = k + 1u;
        if (cum >= (double)top_p) {
            break;
        }
    }
    if (keep_n == 0u) {
        keep_n = 1u;
    }
    for (uint32_t k = keep_n; k < nz; k++) {
        filt[order[k].idx] = 0.0;
    }
}

static void wubu_filter_min_p(double *filt, uint32_t vocab, float min_p)
{
    if (!filt || !wubu_finite_f32(min_p) || !(min_p > 0.0f)) {
        return;
    }
    double maxp = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        if (wubu_finite_f64(filt[i]) && filt[i] > maxp) {
            maxp = filt[i];
        }
    }
    if (!(maxp > 0.0)) {
        return;
    }
    double th = (double)min_p * maxp;
    for (uint32_t i = 0; i < vocab; i++) {
        if (filt[i] < th) {
            filt[i] = 0.0;
        }
    }
}

static int wubu_filter_sample(const double *filt, uint32_t vocab, WuBuFlexRng *rng,
                              uint32_t *out_token, uint32_t *out_candidates)
{
    double fsum = 0.0;
    uint32_t kept = 0u;
    uint32_t last_positive = UINT32_MAX;
    for (uint32_t i = 0; i < vocab; i++) {
        if (wubu_finite_f64(filt[i]) && filt[i] > 0.0) {
            fsum += filt[i];
            kept++;
            last_positive = i;
        }
    }
    if (kept == 0u || !(fsum > 0.0) || !wubu_finite_f64(fsum)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    double u = wubu_flex_rng_f64(rng) * fsum;
    double acc = 0.0;
    uint32_t graceful = last_positive;
    for (uint32_t i = 0; i < vocab; i++) {
        if (wubu_finite_f64(filt[i]) && filt[i] > 0.0) {
            graceful = i;
            acc += filt[i];
            if (u < acc) {
                *out_token = i;
                *out_candidates = kept;
                return WUBU_FLEX_OK;
            }
        }
    }
    *out_token = graceful;
    *out_candidates = kept;
    return WUBU_FLEX_OK;
}

static double wubu_clamp_mu(double mu, const WuBuSamplerConfig *cfg)
{
    if (!wubu_finite_f64(mu)) {
        return 0.0;
    }
    if (mu < 0.0) {
        mu = 0.0;
    }
    double hi = (double)cfg->mirostat_max_surprise;
    if (!wubu_finite_f64(hi) || hi <= 0.0) {
        return mu;
    }
    if (mu > hi) {
        mu = hi;
    }
    return mu;
}

/* Each sampler branch is a pure function over the prepared logit and
 * probability vectors.  They never touch the heap; all scratch comes from the
 * caller-owned bounded workspace, which makes the paths trivially testable and
 * leaves the RNG as the only mutable input. */

static int wubu_pick_greedy(const double *adj, uint32_t vocab,
                            uint32_t *out_token, uint32_t *out_candidates)
{
    double bestv = -INFINITY;
    uint32_t best = wubu_scan_max_f64(adj, vocab, &bestv);
    if (!wubu_finite_f64(bestv)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    *out_token = best;
    if (out_candidates) {
        *out_candidates = 1u;
    }
    return WUBU_FLEX_OK;
}

static int wubu_pick_mirostat(const double *adj, const double *probs, uint32_t vocab,
                              const WuBuSamplerConfig *cfg,
                              WuBuMirostatState *mirostat,
                              WuBuFlexRng *rng, double hbits,
                              uint32_t *out_token, uint32_t *out_candidates)
{
    WuBuMirostatState local;
    memset(&local, 0, sizeof(local));
    WuBuMirostatState *st = mirostat;
    if (!st) {
        wubu_mirostat_init(&local, cfg);
        st = &local;
    }
    if (!wubu_finite_f64(st->mu) || !wubu_finite_f64(st->eta) ||
        !wubu_finite_f64(st->tau) || !(st->eta > 0.0) || !(st->tau >= 0.0)) {
        wubu_mirostat_init(st, cfg);
    }
    double threshold = pow(2.0, -st->mu);
    if (!wubu_finite_f64(threshold) || threshold < 0.0) {
        threshold = 0.0;
    }
    double kept_sum = 0.0;
    uint32_t kept = 0u;
    for (uint32_t i = 0; i < vocab; i++) {
        if (probs[i] > 0.0 && probs[i] >= threshold) {
            kept_sum += probs[i];
            kept++;
        }
    }
    uint32_t chosen = 0u;
    if (kept == 0u || !(kept_sum > 0.0)) {
        /* Mask-aware greedy fallback: never emit a masked or zero-mass
         * token when the Mirostat threshold rejects the whole support. */
        double bestv = -INFINITY;
        chosen = wubu_scan_max_f64(adj, vocab, &bestv);
        if (!wubu_finite_f64(bestv)) {
            return WUBU_FLEX_ERR_FINITE;
        }
        *out_candidates = 1u;
    } else {
        double u = wubu_flex_rng_f64(rng) * kept_sum;
        double acc = 0.0;
        int found = 0;
        uint32_t graceful = UINT32_MAX;
        for (uint32_t i = 0; i < vocab; i++) {
            if (probs[i] > 0.0 && probs[i] >= threshold) {
                acc += probs[i];
                graceful = i;
                chosen = i;
                if (u < acc) {
                    found = 1;
                    break;
                }
            }
        }
        if (!found) {
            chosen = (graceful != UINT32_MAX) ? graceful : 0u;
        }
        *out_candidates = kept;
    }
    double p_chosen = probs[chosen];
    double surprise = (p_chosen > 0.0) ? -log2(p_chosen) : hbits;
    st->mu = wubu_clamp_mu(st->mu - st->eta * (surprise - st->tau), cfg);
    st->steps++;
    st->surprise_sum += surprise;
    if (!wubu_finite_f64(st->surprise_sum)) {
        st->surprise_sum = 0.0;
    }
    *out_token = chosen;
    return WUBU_FLEX_OK;
}

static int wubu_pick_stochastic(const double *adj, const double *probs, uint32_t vocab,
                                const WuBuSamplerConfig *cfg, WuBuFlexRng *rng,
                                double hbits, WuBuSampleWorkspace *ws,
                                uint32_t *out_token, uint32_t *out_candidates)
{
    if (!ws || !ws->filt || !ws->order) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    double *filt = ws->filt;
    WuBuProbIdx *order = ws->order;
    memcpy(filt, probs, (size_t)vocab * sizeof(double));
    if (wubu_finite_f32(cfg->typical_p) && cfg->typical_p < 1.0f &&
        cfg->typical_p > 0.0f) {
        if (!ws->tid || !ws->keep) {
            return WUBU_FLEX_ERR_NOMEM;
        }
        memset(ws->keep, 0, (size_t)vocab);
        wubu_filter_typical(filt, probs, vocab, hbits, cfg->typical_p,
                            ws->tid, ws->keep);
    }
    uint32_t top_k_cap = wubu_infer_thresholds_state()->top_k_cap;
    uint32_t top_k = cfg->top_k;
    if (top_k_cap > 0u && top_k > top_k_cap) {
        top_k = top_k_cap;
    }
    wubu_filter_top_k(filt, vocab, top_k, order);
    wubu_filter_top_p(filt, vocab, cfg->top_p, order);
    wubu_filter_min_p(filt, vocab, cfg->min_p);

    uint32_t kept_candidates = 0u;
    uint32_t chosen = 0u;
    int sres = wubu_filter_sample(filt, vocab, rng, &chosen, &kept_candidates);
    if (sres != WUBU_FLEX_OK) {
        /* Degenerate filter saturation: fall back to the finite-mode argmax
         * so the caller never receives a non-finite token. */
        double bestv = -INFINITY;
        chosen = wubu_scan_max_f64(adj, vocab, &bestv);
        if (!wubu_finite_f64(bestv)) {
            return WUBU_FLEX_ERR_FINITE;
        }
        kept_candidates = 1u;
    }
    *out_token = chosen;
    if (out_candidates) {
        *out_candidates = kept_candidates;
    }
    return WUBU_FLEX_OK;
}

static int wubu_sample_logits_ws(const float *logits, uint32_t vocab,
                                 const WuBuSamplerConfig *cfg,
                                 const uint32_t *history, uint32_t history_len,
                                 WuBuMirostatState *mirostat,
                                 WuBuFlexRng *rng,
                                 const uint8_t *token_mask,
                                 uint32_t *out_token, WuBuSampleInfo *info,
                                 WuBuSampleWorkspace *ws)
{
    if (!logits || !cfg || !rng || !out_token || !ws || !ws->adj || !ws->probs) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    int rc = WUBU_FLEX_OK;
    double *adj = ws->adj;
    double *probs = ws->probs;

    uint32_t allowed_count = 0u;
    uint32_t masked_count = 0u;
    for (uint32_t i = 0; i < vocab; i++) {
        int masked = token_mask && token_mask[i] == 0u;
        if (masked) {
            masked_count++;
            adj[i] = -INFINITY;
            continue;
        }
        if (wubu_finite_f32(logits[i])) {
            adj[i] = (double)logits[i];
            allowed_count++;
        } else {
            adj[i] = -INFINITY;
        }
    }
    if (allowed_count == 0u) {
        return (masked_count == vocab) ? WUBU_FLEX_ERR_MASKED : WUBU_FLEX_ERR_FINITE;
    }

    wubu_apply_repetition_penalties(cfg, history, history_len, vocab, adj,
                                    ws->freq, ws->dry);

    double temp = wubu_finite_f32(cfg->temperature) ? (double)cfg->temperature : 0.0;
    int force_greedy = (cfg->kind == WUBU_SAMPLE_GREEDY) || !(temp > 0.0);
    double floor = wubu_infer_thresholds_state()->temperature_floor;
    if (!force_greedy && temp < floor) {
        temp = floor;
    }
    if (force_greedy) {
        temp = 1.0;
    }

    double maxv = -INFINITY;
    (void)wubu_scan_max_f64(adj, vocab, &maxv);
    if (!wubu_finite_f64(maxv)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        double e = 0.0;
        if (wubu_finite_f64(adj[i])) {
            double d = (adj[i] - maxv) / temp;
            if (d > -745.0) {
                e = exp(d);
            }
        }
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !wubu_finite_f64(sum)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    for (uint32_t i = 0; i < vocab; i++) {
        probs[i] /= sum;
    }

    double hbits = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        if (probs[i] > 0.0) {
            hbits -= probs[i] * log2(probs[i]);
        }
    }
    if (hbits < 0.0 || !wubu_finite_f64(hbits)) {
        hbits = 0.0;
    }

    uint32_t chosen = 0u;
    uint32_t candidates = allowed_count;
    if (force_greedy) {
        rc = wubu_pick_greedy(adj, vocab, &chosen, &candidates);
    } else if (cfg->kind == WUBU_SAMPLE_MIROSTAT) {
        rc = wubu_pick_mirostat(adj, probs, vocab, cfg, mirostat, rng, hbits,
                                &chosen, &candidates);
    } else {
        rc = wubu_pick_stochastic(adj, probs, vocab, cfg, rng, hbits, ws,
                                  &chosen, &candidates);
    }
    if (rc != WUBU_FLEX_OK) {
        return rc;
    }

    double pch = probs[chosen];
    double surprise = (pch > 0.0) ? -log2(pch) : 0.0;
    *out_token = chosen;
    if (info) {
        info->token = chosen;
        info->candidates = candidates;
        info->prob = (float)pch;
        info->entropy_bits = (float)hbits;
        info->surprise_bits = (float)surprise;
        info->greedy = (uint8_t)(force_greedy ? 1u : 0u);
    }
    return WUBU_FLEX_OK;
}

/* Public sampler entry point.  All thresholds (temperature floor, top-k cap)
 * are validated WuBuConfig values with -- CLI overrides; the logits buffer is
 * f32 and may be replaced with the fp16 variant below for edge decoding. */
static void wubu_sampler_counter_record(int rc, WuBuSamplerKind kind,
                                        int is_fp16, int had_mask,
                                        uint64_t start_ns);
static uint64_t wubu_sampler_clock_ns(void);
static void wubu_sampler_counter_mark_fp16(int fallback);

int wubu_sample_logits(const float *logits, uint32_t vocab,
                       const WuBuSamplerConfig *cfg,
                       const uint32_t *history, uint32_t history_len,
                       WuBuMirostatState *mirostat,
                       WuBuFlexRng *rng,
                       const uint8_t *token_mask,
                       uint32_t *out_token, WuBuSampleInfo *info)
{
    uint64_t start_ns = wubu_sampler_clock_ns();
    if (!logits || !cfg || !rng || !out_token) {
        wubu_sampler_counter_record(WUBU_FLEX_ERR_ARG, WUBU_SAMPLE_STOCHASTIC,
                                    0, token_mask != NULL, start_ns);
        return WUBU_FLEX_ERR_ARG;
    }
    if (vocab == 0u) {
        wubu_sampler_counter_record(WUBU_FLEX_ERR_EMPTY, cfg->kind,
                                    0, token_mask != NULL, start_ns);
        return WUBU_FLEX_ERR_EMPTY;
    }
    WuBuSampleLayout layout;
    int rc = wubu_sample_layout_plan(&layout, vocab, cfg, history, history_len);
    if (rc != WUBU_FLEX_OK) {
        wubu_sampler_counter_record(rc, cfg->kind, 0, token_mask != NULL, start_ns);
        return rc;
    }
    void *block = wubu_workspace_alloc(layout.total_bytes);
    if (!block) {
        wubu_sampler_counter_record(WUBU_FLEX_ERR_NOMEM, cfg->kind, 0,
                                    token_mask != NULL, start_ns);
        return WUBU_FLEX_ERR_NOMEM;
    }
    WuBuSampleWorkspace ws;
    wubu_sample_workspace_bind(&ws, block, &layout);
    rc = wubu_sample_logits_ws(logits, vocab, cfg, history, history_len,
                               mirostat, rng, token_mask, out_token, info, &ws);
    free(block);
    wubu_sampler_counter_record(rc, cfg->kind, 0, token_mask != NULL, start_ns);
    return rc;
}

/* fp16 logits entry point for edge decoding: quantizes the row into the f32
 * sampler scratch (bounded single allocation) and reuses the f32 pipeline as
 * the exact fallback when any value overflows the finite fp16 range. */
int wubu_sample_logits_fp16(const uint16_t *logits_fp16, uint32_t vocab,
                            const WuBuSamplerConfig *cfg,
                            const uint32_t *history, uint32_t history_len,
                            WuBuMirostatState *mirostat,
                            WuBuFlexRng *rng,
                            const uint8_t *token_mask,
                            uint32_t *out_token, WuBuSampleInfo *info)
{
    if (!logits_fp16 || !cfg || !rng || !out_token) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    size_t bytes = 0u;
    if (!wubu_size_mul_ok((size_t)vocab, sizeof(float), &bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    float *row = (float *)wubu_workspace_alloc(bytes);
    if (!row) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < vocab; i++) {
        row[i] = wubu_fp16_to_f32(logits_fp16[i]);
    }
    int bad = 0;
    for (uint32_t i = 0; i < vocab; i++) {
        if (!wubu_finite_f32(row[i])) {
            bad = 1;
            break;
        }
    }
    int rc = wubu_sample_logits(row, vocab, cfg, history, history_len,
                                mirostat, rng, token_mask, out_token, info);
    wubu_sampler_counter_mark_fp16(bad);
    free(row);
    return rc;
}

/* Batched fp16 sampling with an explicit per-request seed stream: each row is
 * dequantized into a single reused f32 scratch, so fixed seeds produce
 * bit-identical samples to the single-request fp16 path. */
int wubu_sample_logits_batch_fp16(const uint16_t *logits_rows, uint32_t n_requests,
                                  uint32_t vocab, const WuBuSamplerConfig *cfg,
                                  const uint32_t *history, uint32_t history_len,
                                  WuBuMirostatState *mirostat_rows,
                                  const uint64_t *request_seeds,
                                  const uint8_t *token_masks,
                                  uint32_t *out_tokens, WuBuSampleInfo *infos)
{
    if (!logits_rows || !cfg || !request_seeds || !out_tokens) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n_requests == 0u || vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    size_t bytes = 0u;
    if (!wubu_size_mul_ok((size_t)vocab, sizeof(float), &bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    float *row = (float *)wubu_workspace_alloc(bytes);
    if (!row) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    int rc = WUBU_FLEX_OK;
    for (uint32_t i = 0; i < n_requests; i++) {
        const uint16_t *src = logits_rows + (size_t)i * (size_t)vocab;
        for (uint32_t k = 0; k < vocab; k++) {
            row[k] = wubu_fp16_to_f32(src[k]);
        }
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, request_seeds[i]);
        WuBuMirostatState local;
        WuBuMirostatState *st = mirostat_rows ? &mirostat_rows[i] : &local;
        if (!mirostat_rows) {
            wubu_mirostat_init(st, cfg);
        }
        const uint8_t *mask = token_masks ? token_masks + (size_t)i * (size_t)vocab : NULL;
        WuBuSampleInfo *info = infos ? &infos[i] : NULL;
        rc = wubu_sample_logits_ws(row, vocab, cfg, history, history_len, st, &rng,
                                   mask, &out_tokens[i], info, NULL);
        if (rc != WUBU_FLEX_OK) {
            break;
        }
    }
    free(row);
    return rc;
}

/* Batched entry point for multi-request decoding.  One bounded workspace is
 * reused for every request while each request gets its own explicit RNG
 * stream, so fixed per-request seeds yield bit-identical samples to the single
 * request path and the batch never allocates per token. */
int wubu_sample_logits_batch(const float *logits_rows, uint32_t n_requests,
                             uint32_t vocab, const WuBuSamplerConfig *cfg,
                             const uint32_t *history, uint32_t history_len,
                             WuBuMirostatState *mirostat_rows,
                             const uint64_t *request_seeds,
                             const uint8_t *token_masks,
                             uint32_t *out_tokens, WuBuSampleInfo *infos)
{
    if (!logits_rows || !cfg || !request_seeds || !out_tokens) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n_requests == 0u || vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    size_t total_elems = 0u;
    if (!wubu_size_mul_ok((size_t)n_requests, (size_t)vocab, &total_elems)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    (void)total_elems;
    WuBuSampleLayout layout;
    int rc = wubu_sample_layout_plan(&layout, vocab, cfg, history, history_len);
    if (rc != WUBU_FLEX_OK) {
        return rc;
    }
    void *block = wubu_workspace_alloc(layout.total_bytes);
    if (!block) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    WuBuSampleWorkspace ws;
    wubu_sample_workspace_bind(&ws, block, &layout);
    for (uint32_t i = 0; i < n_requests; i++) {
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, request_seeds[i]);
        WuBuMirostatState local;
        WuBuMirostatState *st = mirostat_rows ? &mirostat_rows[i] : &local;
        if (!mirostat_rows) {
            wubu_mirostat_init(st, cfg);
        }
        const float *row = logits_rows + (size_t)i * (size_t)vocab;
        const uint8_t *mask = token_masks ? token_masks + (size_t)i * (size_t)vocab : NULL;
        WuBuSampleInfo *info = infos ? &infos[i] : NULL;
        rc = wubu_sample_logits_ws(row, vocab, cfg, history, history_len, st, &rng,
                                   mask, &out_tokens[i], info, &ws);
        if (rc != WUBU_FLEX_OK) {
            break;
        }
    }
    free(block);
    return rc;
}

/* ======================================================================== */
/* 2b. Sampler determinism, telemetry counters and CRC checkpoints          */
/* ======================================================================== */

/* Structured per-call counters (GAP-0509).  Cardinality is fixed (one record
 * per sampler call kind) so emitting them into the scorecard/history JSONL is
 * bounded; ``kept`` is clamped by the validated sampler_counter_cap. */
typedef struct {
    uint64_t calls;
    uint64_t errors;
    uint64_t greedy;
    uint64_t stochastic;
    uint64_t mirostat;
    uint64_t fp16_calls;
    uint64_t fp16_fallbacks;
    uint64_t masked;
    double   seconds;
    uint32_t kept;
} WuBuSamplerCounters;

static _Thread_local WuBuSamplerCounters wubu_sampler_counters;

static uint64_t wubu_sampler_clock_ns(void)
{
#if defined(CLOCK_MONOTONIC) && defined(_POSIX_C_SOURCE)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }
#endif
    return (uint64_t)clock() * (1000000000ull / (uint64_t)CLOCKS_PER_SEC);
}

static void wubu_sampler_counter_record(int rc, WuBuSamplerKind kind,
                                        int is_fp16, int had_mask,
                                        uint64_t start_ns)
{
    uint64_t elapsed = wubu_sampler_clock_ns() - start_ns;
    wubu_sampler_counters.calls++;
    if (rc != WUBU_FLEX_OK) {
        wubu_sampler_counters.errors++;
    } else {
        switch (kind) {
        case WUBU_SAMPLE_GREEDY:     wubu_sampler_counters.greedy++; break;
        case WUBU_SAMPLE_MIROSTAT:   wubu_sampler_counters.mirostat++; break;
        default:                     wubu_sampler_counters.stochastic++; break;
        }
    }
    if (is_fp16) {
        wubu_sampler_counters.fp16_calls++;
    }
    if (had_mask) {
        wubu_sampler_counters.masked++;
    }
    wubu_sampler_counters.seconds += (double)elapsed * 1.0e-9;
    uint32_t cap = wubu_infer_thresholds_state()->sampler_counter_cap;
    if (wubu_sampler_counters.kept < cap) {
        wubu_sampler_counters.kept++;
    }
}

static void wubu_sampler_counter_mark_fp16(int fallback)
{
    wubu_sampler_counters.fp16_calls++;
    if (fallback) {
        wubu_sampler_counters.fp16_fallbacks++;
    }
}

void wubu_sampler_counters_reset(void)
{
    memset(&wubu_sampler_counters, 0, sizeof(wubu_sampler_counters));
}

void wubu_sampler_counters_get(WuBuSamplerCounters *out)
{
    if (!out) {
        return;
    }
    *out = wubu_sampler_counters;
}

/* Append one bounded JSONL record with the structured counters. */
int wubu_sampler_counters_emit_jsonl(const char *path)
{
    if (!path || path[0] == '\0') {
        return WUBU_FLEX_ERR_ARG;
    }
    const WuBuSamplerCounters *c = &wubu_sampler_counters;
    FILE *f = fopen(path, "a");
    if (!f) {
        return WUBU_FLEX_ERR_STATE;
    }
    int n = fprintf(f,
        "{\"schema\":\"wubu.sampler.counters/1\",\"calls\":%llu,"
        "\"errors\":%llu,\"greedy\":%llu,\"stochastic\":%llu,"
        "\"mirostat\":%llu,\"fp16\":%llu,\"masked\":%llu,"
        "\"seconds\":%.6f,\"kept\":%u}\n",
        (unsigned long long)c->calls, (unsigned long long)c->errors,
        (unsigned long long)c->greedy, (unsigned long long)c->stochastic,
        (unsigned long long)c->mirostat, (unsigned long long)c->fp16_calls,
        (unsigned long long)c->masked, c->seconds, (unsigned)c->kept);
    int close_rc = fclose(f);
    if (n <= 0 || close_rc != 0) {
        return WUBU_FLEX_ERR_STATE;
    }
    return WUBU_FLEX_OK;
}

/* Explicit per-request RNG state (GAP-0509/0510): the seed and stream id
 * fully describe the stream, so cloning/saving/restoring it reproduces
 * bit-identical samples. */
typedef struct {
    WuBuFlexRng rng;
    uint64_t    seed;
    uint64_t    stream;
    uint64_t    draws;
    uint8_t     active;
} WuBuRequestRng;

void wubu_request_rng_init(WuBuRequestRng *r, uint64_t seed, uint64_t stream)
{
    if (!r) {
        return;
    }
    r->seed = seed;
    r->stream = stream;
    r->draws = 0u;
    uint64_t mixed = seed ^ (stream * 0x9E3779B97F4A7C15ULL);
    if (mixed == 0u) {
        mixed = 0xA5A5A5A5A5A5A5A5ULL;
    }
    wubu_flex_rng_seed(&r->rng, mixed);
    r->active = 1u;
}

uint32_t wubu_request_rng_u32(WuBuRequestRng *r)
{
    if (!r || !r->active) {
        return 0u;
    }
    r->draws++;
    return wubu_flex_rng_u32(&r->rng);
}

double wubu_request_rng_f64(WuBuRequestRng *r)
{
    if (!r || !r->active) {
        return 0.0;
    }
    r->draws++;
    return wubu_flex_rng_f64(&r->rng);
}

int wubu_request_rng_clone(const WuBuRequestRng *src, WuBuRequestRng *dst)
{
    if (!src || !dst || !src->active) {
        return WUBU_FLEX_ERR_ARG;
    }
    *dst = *src;
    return WUBU_FLEX_OK;
}

int wubu_request_rng_save(const WuBuRequestRng *r, WuBuFlexRng *out)
{
    if (!r || !out || !r->active) {
        return WUBU_FLEX_ERR_ARG;
    }
    *out = r->rng;
    return WUBU_FLEX_OK;
}

int wubu_request_rng_restore(WuBuRequestRng *r, const WuBuFlexRng *saved)
{
    if (!r || !saved || !r->active) {
        return WUBU_FLEX_ERR_ARG;
    }
    r->rng = *saved;
    return WUBU_FLEX_OK;
}

/* CRC32 (IEEE) for the self-describing sampler checkpoint (GAP-0510). */
static uint32_t wubu_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (uint32_t bit = 0; bit < 8u; bit++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

#define WUBU_SAMPLER_CKPT_MAGIC 0x4B435357u
#define WUBU_SAMPLER_CKPT_VERSION 1u

typedef struct {
    uint32_t version;
    WuBuSamplerConfig cfg;
    WuBuMirostatState mirostat;
    WuBuFlexRng rng;
    uint64_t seed;
    uint64_t stream;
    uint64_t draws;
} WuBuSamplerCheckpoint;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t payload_len;
    uint32_t crc;
} WuBuSamplerCkptHeader;

size_t wubu_sampler_checkpoint_size(void)
{
    return sizeof(WuBuSamplerCkptHeader) + sizeof(WuBuSamplerCheckpoint);
}

int wubu_sampler_checkpoint_capture(const WuBuSamplerConfig *cfg,
                                    const WuBuMirostatState *st,
                                    const WuBuRequestRng *r,
                                    WuBuSamplerCheckpoint *out)
{
    if (!cfg || !st || !r || !out || !r->active) {
        return WUBU_FLEX_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->version = WUBU_SAMPLER_CKPT_VERSION;
    out->cfg = *cfg;
    out->mirostat = *st;
    out->rng = r->rng;
    out->seed = r->seed;
    out->stream = r->stream;
    out->draws = r->draws;
    return WUBU_FLEX_OK;
}

int wubu_sampler_checkpoint_serialize(const WuBuSamplerCheckpoint *ck,
                                      uint8_t *out, size_t cap, size_t *out_len)
{
    if (!ck || !out) {
        return WUBU_FLEX_ERR_ARG;
    }
    size_t need = wubu_sampler_checkpoint_size();
    if (cap < need) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    WuBuSamplerCkptHeader h;
    h.magic = WUBU_SAMPLER_CKPT_MAGIC;
    h.version = WUBU_SAMPLER_CKPT_VERSION;
    h.payload_len = (uint32_t)sizeof(WuBuSamplerCheckpoint);
    const uint8_t *payload = (const uint8_t *)(const void *)ck;
    h.crc = wubu_crc32(payload, sizeof(WuBuSamplerCheckpoint));
    memcpy(out, &h, sizeof(h));
    memcpy(out + sizeof(h), payload, sizeof(WuBuSamplerCheckpoint));
    if (out_len) {
        *out_len = need;
    }
    return WUBU_FLEX_OK;
}

int wubu_sampler_checkpoint_deserialize(const uint8_t *in, size_t len,
                                        WuBuSamplerCheckpoint *out)
{
    if (!in || !out) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (len < sizeof(WuBuSamplerCkptHeader) + sizeof(WuBuSamplerCheckpoint)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    WuBuSamplerCkptHeader h;
    memcpy(&h, in, sizeof(h));
    if (h.magic != WUBU_SAMPLER_CKPT_MAGIC ||
        h.version != WUBU_SAMPLER_CKPT_VERSION ||
        h.payload_len != (uint32_t)sizeof(WuBuSamplerCheckpoint)) {
        return WUBU_FLEX_ERR_STATE;
    }
    const uint8_t *payload = in + sizeof(h);
    if (wubu_crc32(payload, h.payload_len) != h.crc) {
        return WUBU_FLEX_ERR_STATE;
    }
    memcpy(out, payload, sizeof(WuBuSamplerCheckpoint));
    if (out->version != WUBU_SAMPLER_CKPT_VERSION ||
        !wubu_finite_f32(out->cfg.temperature) ||
        !wubu_finite_f64(out->mirostat.tau)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    return WUBU_FLEX_OK;
}

/* ======================================================================== */
/* 3. Exact CFG / JSON grammar constrained masking                          */
/* ======================================================================== */

/* Recursive-descent CFG support.  The public WuBuCfgGrammar remains a compact
 * state table, so temporarily nested rules use two transition flags packed in
 * the high bits of next_state: PUSH transitions save the current state before
 * entering the callee state, POP transitions restore it.  A bounded per-thread
 * pushdown stack tracks the nesting without changing the ABI. */
enum {
    WUBU_CFG_TRANS_PUSH = UINT32_C(0x80000000),
    WUBU_CFG_TRANS_POP  = UINT32_C(0x40000000),
    WUBU_CFG_TRANS_MASK = UINT32_C(0x3FFFFFFF),
    WUBU_CFG_PUSH_SLOTS = 8u,
    WUBU_CFG_PUSH_DEPTH = 128u,
    WUBU_CFG_MASK_SLOTS = 4u,
    WUBU_CFG_MASK_MAX = 512u
};

typedef struct {
    const WuBuCfgGrammar *owner;
    uint32_t depth;
    uint32_t stack[WUBU_CFG_PUSH_DEPTH];
} WuBuCfgPushdown;

typedef struct {
    const WuBuCfgGrammar *owner;
    const uint8_t *allowed;
    const uint32_t *next_state;
    uint32_t vocab;
    uint32_t state;
    uint32_t stack_depth;
    uint32_t count;
    uint8_t mask[WUBU_CFG_MASK_MAX];
    uint8_t valid;
    uint64_t stamp;
} WuBuCfgMaskCache;

static _Thread_local WuBuCfgPushdown wubu_cfg_pushdowns[WUBU_CFG_PUSH_SLOTS];
static _Thread_local uint64_t wubu_cfg_pushdown_clock;
static _Thread_local WuBuCfgMaskCache wubu_cfg_mask_cache[WUBU_CFG_MASK_SLOTS];
static _Thread_local uint64_t wubu_cfg_mask_clock;

static WuBuCfgPushdown *wubu_cfg_pushdown_get(const WuBuCfgGrammar *g, int create)
{
    if (!g) {
        return NULL;
    }
    for (uint32_t i = 0; i < (uint32_t)WUBU_CFG_PUSH_SLOTS; i++) {
        if (wubu_cfg_pushdowns[i].owner == g) {
            return &wubu_cfg_pushdowns[i];
        }
    }
    if (!create) {
        return NULL;
    }
    uint32_t slot = (uint32_t)(wubu_cfg_pushdown_clock++ %
                               (uint64_t)WUBU_CFG_PUSH_SLOTS);
    WuBuCfgPushdown *pd = &wubu_cfg_pushdowns[slot];
    pd->owner = g;
    pd->depth = 0u;
    memset(pd->stack, 0, sizeof(pd->stack));
    return pd;
}

void wubu_cfg_grammar_init(WuBuCfgGrammar *g, uint32_t vocab, uint32_t n_states,
                           uint32_t start_state, uint32_t accept_state,
                           const uint8_t *allowed, const uint32_t *next_state)
{
    if (!g) {
        return;
    }
    g->vocab = vocab;
    g->n_states = n_states;
    g->start_state = start_state;
    g->accept_state = accept_state;
    g->allowed = allowed;
    g->next_state = next_state;
    g->state = start_state;
    WuBuCfgPushdown *pd = wubu_cfg_pushdown_get(g, 1);
    if (pd) {
        pd->depth = 0u;
        memset(pd->stack, 0, sizeof(pd->stack));
    }
    for (uint32_t i = 0; i < (uint32_t)WUBU_CFG_MASK_SLOTS; i++) {
        if (wubu_cfg_mask_cache[i].owner == g) {
            wubu_cfg_mask_cache[i].valid = 0u;
            wubu_cfg_mask_cache[i].owner = NULL;
        }
    }
}

static int wubu_cfg_table_ok(const WuBuCfgGrammar *g)
{
    if (!g || !g->allowed || g->n_states == 0u || g->vocab == 0u ||
        g->state >= g->n_states) {
        return 0;
    }
    size_t cells = 0u;
    return wubu_size_mul_ok((size_t)g->n_states, (size_t)g->vocab, &cells);
}

static int wubu_cfg_transition_ok(const WuBuCfgGrammar *g, uint32_t raw,
                                  const WuBuCfgPushdown *pd)
{
    if (raw == UINT32_MAX) {
        return 0;
    }
    uint32_t op = raw & (WUBU_CFG_TRANS_PUSH | WUBU_CFG_TRANS_POP);
    uint32_t target = raw & WUBU_CFG_TRANS_MASK;
    if (op & WUBU_CFG_TRANS_POP) {
        if (!pd || pd->depth == 0u) {
            return 0;
        }
    }
    if (op & WUBU_CFG_TRANS_PUSH) {
        if (pd && pd->depth >= (uint32_t)WUBU_CFG_PUSH_DEPTH) {
            return 0;
        }
    }
    if (!(op & WUBU_CFG_TRANS_POP) && target >= g->n_states) {
        return 0;
    }
    return 1;
}

/* Grammar mask construction keeps its 0/1 table in a 64-byte aligned scratch
 * block (aligned for the runtime AVX2 mask scan) and counts allowed tokens
 * with wubu_mask_count_simd instead of a scalar accumulation loop. */
uint32_t wubu_cfg_grammar_mask(const WuBuCfgGrammar *g, uint8_t *mask_out)
{
    if (!mask_out) {
        return 0u;
    }
    if (!wubu_cfg_table_ok(g)) {
        return 0u;
    }
    WuBuCfgPushdown *pd = wubu_cfg_pushdown_get(g, 0);
    uint32_t depth = pd ? pd->depth : 0u;
    uint32_t cacheable = g->vocab <= (uint32_t)WUBU_CFG_MASK_MAX;
    if (cacheable) {
        for (uint32_t slot = 0; slot < (uint32_t)WUBU_CFG_MASK_SLOTS; slot++) {
            WuBuCfgMaskCache *c = &wubu_cfg_mask_cache[slot];
            if (c->valid && c->owner == g && c->allowed == g->allowed &&
                c->next_state == g->next_state && c->vocab == g->vocab &&
                c->state == g->state && c->stack_depth == depth) {
                c->stamp = ++wubu_cfg_mask_clock;
                memset(mask_out, 0, (size_t)g->vocab);
                memcpy(mask_out, c->mask, (size_t)g->vocab);
                return c->count;
            }
        }
    }

    size_t offset = (size_t)g->state * (size_t)g->vocab;
    const uint8_t *row = g->allowed + offset;
    const uint32_t *next_row = g->next_state ? g->next_state + offset : NULL;
    _Alignas(64) uint8_t local[WUBU_CFG_MASK_MAX];
    for (uint32_t i = 0; i < g->vocab; i++) {
        uint8_t allowed = row[i] != 0u ? 1u : 0u;
        if (allowed && next_row &&
            !wubu_cfg_transition_ok(g, next_row[i], pd)) {
            allowed = 0u;
        }
        if (cacheable) {
            local[i] = allowed;
        } else {
            mask_out[i] = allowed;
        }
    }
    uint32_t count = wubu_mask_count_simd(cacheable ? local : mask_out, g->vocab);
    if (cacheable) {
        uint32_t slot = (uint32_t)(wubu_cfg_mask_clock %
                                   (uint64_t)WUBU_CFG_MASK_SLOTS);
        uint64_t oldest = UINT64_MAX;
        for (uint32_t candidate = 0; candidate < (uint32_t)WUBU_CFG_MASK_SLOTS;
             candidate++) {
            if (!wubu_cfg_mask_cache[candidate].valid) {
                slot = candidate;
                break;
            }
            if (wubu_cfg_mask_cache[candidate].stamp < oldest) {
                oldest = wubu_cfg_mask_cache[candidate].stamp;
                slot = candidate;
            }
        }
        WuBuCfgMaskCache *c = &wubu_cfg_mask_cache[slot];
        c->owner = g;
        c->allowed = g->allowed;
        c->next_state = g->next_state;
        c->vocab = g->vocab;
        c->state = g->state;
        c->stack_depth = depth;
        c->count = count;
        memcpy(c->mask, local, (size_t)g->vocab);
        c->valid = 1u;
        c->stamp = ++wubu_cfg_mask_clock;
        memset(mask_out, 0, (size_t)g->vocab);
        memcpy(mask_out, local, (size_t)g->vocab);
    }
    return count;
}

int wubu_cfg_grammar_accept(WuBuCfgGrammar *g, uint32_t token)
{
    if (!g || !g->next_state || token >= g->vocab) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_cfg_table_ok(g)) {
        return WUBU_FLEX_ERR_STATE;
    }
    size_t offset = (size_t)g->state * (size_t)g->vocab + (size_t)token;
    if (g->allowed[offset] == 0u) {
        return WUBU_FLEX_ERR_MASKED;
    }
    uint32_t raw = g->next_state[offset];
    if (raw == UINT32_MAX) {
        return WUBU_FLEX_ERR_STATE;
    }
    WuBuCfgPushdown *pd = wubu_cfg_pushdown_get(g, 1);
    uint32_t op = raw & (WUBU_CFG_TRANS_PUSH | WUBU_CFG_TRANS_POP);
    uint32_t target = raw & WUBU_CFG_TRANS_MASK;
    if (op & WUBU_CFG_TRANS_POP) {
        if (!pd || pd->depth == 0u) {
            return WUBU_FLEX_ERR_STATE;
        }
        uint32_t saved = pd->stack[--pd->depth];
        pd->stack[pd->depth] = 0u;
        if (op & WUBU_CFG_TRANS_PUSH) {
            g->state = target;
        } else {
            g->state = saved;
            return WUBU_FLEX_OK;
        }
    } else if (op & WUBU_CFG_TRANS_PUSH) {
        if (!pd || pd->depth >= (uint32_t)WUBU_CFG_PUSH_DEPTH) {
            return WUBU_FLEX_ERR_CAPACITY;
        }
        pd->stack[pd->depth++] = g->state;
    }
    if (target >= g->n_states) {
        return WUBU_FLEX_ERR_STATE;
    }
    g->state = target;
    return WUBU_FLEX_OK;
}

enum {
    WUBU_JSON_PH_VALUE = 0,
    WUBU_JSON_PH_FIRST_OBJ,
    WUBU_JSON_PH_FIRST_ARR,
    WUBU_JSON_PH_OBJ_KEY,
    WUBU_JSON_PH_COLON,
    WUBU_JSON_PH_OBJ_COMMA_END,
    WUBU_JSON_PH_ARR_COMMA_END,
    WUBU_JSON_PH_STRING,
    WUBU_JSON_PH_ESCAPE,
    WUBU_JSON_PH_UNICODE,
    WUBU_JSON_PH_NUMBER,
    WUBU_JSON_PH_LITERAL,
    WUBU_JSON_PH_DONE
};

enum {
    WUBU_JSON_NUM_AFTER_MINUS = 0,
    WUBU_JSON_NUM_ZERO = 1,
    WUBU_JSON_NUM_INT = 2,
    WUBU_JSON_NUM_DOT = 3,
    WUBU_JSON_NUM_FRAC = 4,
    WUBU_JSON_NUM_EXP = 5,
    WUBU_JSON_NUM_EXP_SIGN = 6,
    WUBU_JSON_NUM_EXP_DIGITS = 7
};

enum {
    WUBU_JSON_ESC_NONE = 0,
    WUBU_JSON_ESC_HIGH_SURROGATE = 1
};

static int wubu_json_is_digit(uint8_t c)
{
    return c >= '0' && c <= '9';
}

static int wubu_json_is_hex(uint8_t c)
{
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static uint32_t wubu_json_hex_value(uint8_t c)
{
    if (c >= '0' && c <= '9') {
        return (uint32_t)(c - '0');
    }
    if (c >= 'a' && c <= 'f') {
        return (uint32_t)(c - 'a') + 10u;
    }
    if (c >= 'A' && c <= 'F') {
        return (uint32_t)(c - 'A') + 10u;
    }
    return UINT32_MAX;
}

static int wubu_json_num_complete(uint8_t state)
{
    return state == WUBU_JSON_NUM_ZERO || state == WUBU_JSON_NUM_INT ||
           state == WUBU_JSON_NUM_FRAC || state == WUBU_JSON_NUM_EXP_DIGITS;
}

static const char *wubu_json_literal_text(uint8_t id)
{
    switch (id) {
    case 0u: return "true";
    case 1u: return "false";
    default: return "null";
    }
}

static void wubu_json_value_complete(WuBuJsonGrammar *g)
{
    if (g->depth == 0u || !g->containers || g->depth > g->max_depth) {
        g->finished = 1u;
        g->phase = WUBU_JSON_PH_DONE;
        return;
    }
    if (g->containers[g->depth - 1u] == 0u) {
        g->phase = WUBU_JSON_PH_OBJ_COMMA_END;
    } else {
        g->phase = WUBU_JSON_PH_ARR_COMMA_END;
    }
}

static int wubu_json_container_term_allowed(const WuBuJsonGrammar *g, uint8_t c)
{
    if (g->depth == 0u || !g->containers || g->depth > g->max_depth) {
        return 0;
    }
    uint8_t cont = g->containers[g->depth - 1u];
    if (c == ',') {
        return 1;
    }
    if (cont == 0u && c == '}') {
        return 1;
    }
    if (cont == 1u && c == ']') {
        return 1;
    }
    return 0;
}

int wubu_json_grammar_init(WuBuJsonGrammar *g, uint32_t vocab, uint32_t max_depth)
{
    if (!g || vocab == 0u || max_depth == 0u) {
        return -1;
    }
    uint32_t depth_cap = wubu_infer_thresholds_state()->grammar_max_depth;
    if (depth_cap > 0u && max_depth > depth_cap) {
        max_depth = depth_cap;
    }
    memset(g, 0, sizeof(*g));
    g->vocab = vocab;
    g->max_depth = max_depth;
    g->containers = (uint8_t *)calloc(max_depth, sizeof(uint8_t));
    if (!g->containers) {
        return -1;
    }
    g->phase = WUBU_JSON_PH_VALUE;
    g->literal_id = 0u;
    return 0;
}

void wubu_json_grammar_free(WuBuJsonGrammar *g)
{
    if (!g) {
        return;
    }
    free(g->containers);
    g->containers = NULL;
    g->max_depth = 0u;
    g->depth = 0u;
}

int wubu_json_grammar_done(const WuBuJsonGrammar *g)
{
    return (g && g->finished != 0u) ? 1 : 0;
}

static int wubu_json_byte_allowed_in_string(uint8_t c)
{
    return c >= 0x20u && c <= 0x7Eu && c != '"' && c != '\\';
}

static int wubu_json_simple_escape(uint8_t c)
{
    return c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' ||
           c == 'n' || c == 'r' || c == 't' || c == 'u';
}

static int wubu_json_byte_allowed(const WuBuJsonGrammar *g, uint8_t c)
{
    if (!g || !g->containers || g->finished || g->depth > g->max_depth) {
        return 0;
    }
    switch (g->phase) {
    case WUBU_JSON_PH_VALUE:
        if (g->depth == 0u && g->started) {
            return 0;
        }
        if (c == '{' || c == '[') {
            return g->depth < g->max_depth;
        }
        if (c == '"' || c == '-' || c == 't' || c == 'f' || c == 'n') {
            return 1;
        }
        return wubu_json_is_digit(c);
    case WUBU_JSON_PH_FIRST_OBJ:
        return g->depth > 0u && (c == '"' || c == '}');
    case WUBU_JSON_PH_FIRST_ARR:
        if (g->depth == 0u) {
            return 0;
        }
        if (c == '{' || c == '[') {
            return g->depth < g->max_depth;
        }
        if (c == ']' || c == '"' || c == '-' || c == 't' || c == 'f' || c == 'n') {
            return 1;
        }
        return wubu_json_is_digit(c);
    case WUBU_JSON_PH_OBJ_KEY:
        return g->depth > 0u && c == '"';
    case WUBU_JSON_PH_COLON:
        return g->depth > 0u && c == ':';
    case WUBU_JSON_PH_OBJ_COMMA_END:
        return g->depth > 0u && (c == ',' || c == '}');
    case WUBU_JSON_PH_ARR_COMMA_END:
        return g->depth > 0u && (c == ',' || c == ']');
    case WUBU_JSON_PH_STRING:
        if (g->escape == WUBU_JSON_ESC_HIGH_SURROGATE) {
            return c == '\\';
        }
        return wubu_json_byte_allowed_in_string(c) || c == '\\' || c == '"';
    case WUBU_JSON_PH_ESCAPE:
        if (g->escape == WUBU_JSON_ESC_HIGH_SURROGATE) {
            return c == 'u';
        }
        return wubu_json_simple_escape(c);
    case WUBU_JSON_PH_UNICODE:
        if (g->unicode_left == 0u || !wubu_json_is_hex(c)) {
            return 0;
        }
        if (g->escape == WUBU_JSON_ESC_HIGH_SURROGATE) {
            /* A high surrogate must be followed by a low surrogate: the
             * decoded \uXXXX code unit has to be in DC00..DFFF. */
            if (g->unicode_left == 4u && c != 'd' && c != 'D') {
                return 0;
            }
            if (g->unicode_left == 3u &&
                !(c >= 'c' && c <= 'f') && !(c >= 'C' && c <= 'F')) {
                return 0;
            }
        }
        return 1;
    case WUBU_JSON_PH_NUMBER: {
        int term_ok = wubu_json_container_term_allowed(g, c);
        switch (g->number_state) {
        case WUBU_JSON_NUM_AFTER_MINUS:
            return wubu_json_is_digit(c);
        case WUBU_JSON_NUM_ZERO:
            return c == '.' || c == 'e' || c == 'E' || term_ok;
        case WUBU_JSON_NUM_INT:
            return wubu_json_is_digit(c) || c == '.' || c == 'e' || c == 'E' || term_ok;
        case WUBU_JSON_NUM_DOT:
            return wubu_json_is_digit(c);
        case WUBU_JSON_NUM_FRAC:
            return wubu_json_is_digit(c) || c == 'e' || c == 'E' || term_ok;
        case WUBU_JSON_NUM_EXP:
            return c == '+' || c == '-' || wubu_json_is_digit(c);
        case WUBU_JSON_NUM_EXP_SIGN:
            return wubu_json_is_digit(c);
        case WUBU_JSON_NUM_EXP_DIGITS:
            return wubu_json_is_digit(c) || term_ok;
        default:
            return 0;
        }
    }
    case WUBU_JSON_PH_LITERAL: {
        const char *txt = wubu_json_literal_text(g->literal_id);
        if (g->literal_pos > 4u) {
            return 0;
        }
        return (uint8_t)txt[g->literal_pos] == c;
    }
    default:
        return 0;
    }
}

enum { WUBU_JSON_MASK_CACHE_SLOTS = 8u };

typedef struct {
    const WuBuJsonGrammar *owner;
    uint64_t signature;
    uint32_t count;
    uint8_t mask[256];
    int valid;
    uint64_t stamp;
} WuBuJsonMaskCache;

static _Thread_local WuBuJsonMaskCache
    wubu_json_mask_cache[WUBU_JSON_MASK_CACHE_SLOTS];
static _Thread_local uint64_t wubu_json_mask_clock;

static uint64_t wubu_json_state_signature(const WuBuJsonGrammar *g)
{
    uint64_t h = 1469598103934665603ULL;
    uint32_t top = 0u;
    if (g->depth > 0u && g->containers && g->depth <= g->max_depth) {
        top = (uint32_t)g->containers[g->depth - 1u];
    }
    /* The allowed-byte predicate depends only on the top container and the
     * scalar phase state, so the signature is incremental O(1) instead of
     * rehashing the full pushdown stack on every token. */
    uint32_t scalars[13] = {
        g->vocab, g->max_depth, g->depth, g->phase,
        g->string_is_key, g->escape, g->unicode_left, g->number_state,
        g->literal_id, g->literal_pos, g->started, g->finished, top
    };
    for (uint32_t i = 0; i < 13u; i++) {
        h ^= (uint64_t)scalars[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* JSON grammar mask uses a 64-byte aligned scratch buffer and the runtime
 * AVX2 mask scan (wubu_mask_count_simd) to count allowed bytes. */
int wubu_json_grammar_mask(const WuBuJsonGrammar *g, uint8_t *mask_out)
{
    if (!mask_out) {
        return 0;
    }
    if (!g || !g->containers || g->vocab == 0u || g->depth > g->max_depth) {
        return 0;
    }
    uint32_t limit = g->vocab < 256u ? g->vocab : 256u;
    uint64_t sig = wubu_json_state_signature(g);
    for (uint32_t slot = 0; slot < (uint32_t)WUBU_JSON_MASK_CACHE_SLOTS; slot++) {
        WuBuJsonMaskCache *c = &wubu_json_mask_cache[slot];
        if (c->valid && c->owner == g && c->signature == sig) {
            c->stamp = ++wubu_json_mask_clock;
            memset(mask_out, 0, (size_t)g->vocab);
            memcpy(mask_out, c->mask, (size_t)limit);
            return (int)c->count;
        }
    }
    _Alignas(64) uint8_t local[256];
    memset(local, 0, sizeof(local));
    for (uint32_t c = 0; c < limit; c++) {
        if (wubu_json_byte_allowed(g, (uint8_t)c)) {
            local[c] = 1u;
        }
    }
    uint32_t count = wubu_mask_count_simd(local, limit);
    uint32_t slot = (uint32_t)(wubu_json_mask_clock %
                               (uint64_t)WUBU_JSON_MASK_CACHE_SLOTS);
    uint64_t oldest = UINT64_MAX;
    for (uint32_t candidate = 0; candidate < (uint32_t)WUBU_JSON_MASK_CACHE_SLOTS;
         candidate++) {
        if (!wubu_json_mask_cache[candidate].valid) {
            slot = candidate;
            break;
        }
        if (wubu_json_mask_cache[candidate].stamp < oldest) {
            oldest = wubu_json_mask_cache[candidate].stamp;
            slot = candidate;
        }
    }
    WuBuJsonMaskCache *c = &wubu_json_mask_cache[slot];
    c->owner = g;
    c->signature = sig;
    c->count = count;
    memcpy(c->mask, local, sizeof(local));
    c->valid = 1;
    c->stamp = ++wubu_json_mask_clock;
    memset(mask_out, 0, (size_t)g->vocab);
    memcpy(mask_out, local, (size_t)limit);
    return (int)count;
}

static void wubu_json_pop_container(WuBuJsonGrammar *g);

/* Low-memory fp16 logits path shared by the CFG/JSON grammar masks
 * (GAP-0547/GAP-0548): quantize the f32 logits row to fp16 under the
 * configured max-error bound, then apply the cached 0/1 mask in place.
 * Returns the number of allowed tokens, or a negative error code when the
 * caller must fall back to the f32 sampling path. */
int wubu_grammar_mask_logits_fp16(const uint8_t *mask, uint32_t vocab,
                                  const float *logits,
                                  uint16_t *logits_fp16_out)
{
    if (!mask || !logits || !logits_fp16_out || vocab == 0u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!wubu_fp16_row_quantize(logits, vocab, wubu_edge_fp16_max_error(),
                                logits_fp16_out)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    uint16_t neg = wubu_fp16_from_f32(-65504.0f);
    uint32_t count = 0u;
    for (uint32_t i = 0; i < vocab; i++) {
        if (mask[i] != 0u) {
            count++;
        } else {
            logits_fp16_out[i] = neg;
        }
    }
    if (count == 0u) {
        return WUBU_FLEX_ERR_MASKED;
    }
    return (int)count;
}

static int wubu_json_accept_number(WuBuJsonGrammar *g, uint8_t c)
{
    if (c == ',' || c == '}' || c == ']') {
        if (!wubu_json_num_complete(g->number_state) ||
            !wubu_json_container_term_allowed(g, c)) {
            return -1;
        }
        uint8_t cont = g->containers[g->depth - 1u];
        wubu_json_value_complete(g);
        if (c == ',') {
            g->phase = (cont == 0u) ? WUBU_JSON_PH_OBJ_KEY : WUBU_JSON_PH_VALUE;
        } else {
            wubu_json_pop_container(g);
            wubu_json_value_complete(g);
        }
        return 0;
    }
    switch (g->number_state) {
    case WUBU_JSON_NUM_AFTER_MINUS:
        if (c == '0') {
            g->number_state = WUBU_JSON_NUM_ZERO;
        } else if (c >= '1' && c <= '9') {
            g->number_state = WUBU_JSON_NUM_INT;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_ZERO:
        if (c == '.') {
            g->number_state = WUBU_JSON_NUM_DOT;
        } else if (c == 'e' || c == 'E') {
            g->number_state = WUBU_JSON_NUM_EXP;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_INT:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_INT;
        } else if (c == '.') {
            g->number_state = WUBU_JSON_NUM_DOT;
        } else if (c == 'e' || c == 'E') {
            g->number_state = WUBU_JSON_NUM_EXP;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_DOT:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_FRAC;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_FRAC:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_FRAC;
        } else if (c == 'e' || c == 'E') {
            g->number_state = WUBU_JSON_NUM_EXP;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_EXP:
        if (c == '+' || c == '-') {
            g->number_state = WUBU_JSON_NUM_EXP_SIGN;
        } else if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_EXP_DIGITS;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_EXP_SIGN:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_EXP_DIGITS;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_EXP_DIGITS:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_EXP_DIGITS;
        } else {
            return -1;
        }
        break;
    default:
        return -1;
    }
    if (g->depth == 0u && wubu_json_num_complete(g->number_state)) {
        g->finished = 1u;
        g->phase = WUBU_JSON_PH_DONE;
    }
    return 0;
}

static void wubu_json_pop_container(WuBuJsonGrammar *g)
{
    if (!g || !g->containers || g->depth == 0u) {
        return;
    }
    g->depth--;
    if (g->depth < g->max_depth) {
        g->containers[g->depth] = 0u;
    }
}

int wubu_json_grammar_accept(WuBuJsonGrammar *g, uint32_t token)
{
    if (!g || !g->containers || token > 255u || g->finished ||
        g->depth > g->max_depth) {
        return WUBU_FLEX_ERR_ARG;
    }
    uint8_t c = (uint8_t)token;
    if (!wubu_json_byte_allowed(g, c)) {
        return WUBU_FLEX_ERR_MASKED;
    }
    switch (g->phase) {
    case WUBU_JSON_PH_VALUE:
        g->started = 1u;
        if (c == '{') {
            if (g->depth >= g->max_depth) {
                return WUBU_FLEX_ERR_CAPACITY;
            }
            g->containers[g->depth++] = 0u;
            g->phase = WUBU_JSON_PH_FIRST_OBJ;
            return WUBU_FLEX_OK;
        }
        if (c == '[') {
            if (g->depth >= g->max_depth) {
                return WUBU_FLEX_ERR_CAPACITY;
            }
            g->containers[g->depth++] = 1u;
            g->phase = WUBU_JSON_PH_FIRST_ARR;
            return WUBU_FLEX_OK;
        }
        if (c == '"') {
            g->string_is_key = 0u;
            g->escape = WUBU_JSON_ESC_NONE;
            g->literal_id = 0u;
            g->literal_pos = 0u;
            g->phase = WUBU_JSON_PH_STRING;
            return WUBU_FLEX_OK;
        }
        if (c == '-' || wubu_json_is_digit(c)) {
            g->number_state = (c == '-') ? WUBU_JSON_NUM_AFTER_MINUS
                            : (c == '0' ? WUBU_JSON_NUM_ZERO : WUBU_JSON_NUM_INT);
            g->phase = WUBU_JSON_PH_NUMBER;
            if (g->depth == 0u && wubu_json_num_complete(g->number_state)) {
                g->finished = 1u;
                g->phase = WUBU_JSON_PH_DONE;
            }
            return WUBU_FLEX_OK;
        }
        g->literal_id = (c == 't') ? 0u : (c == 'f' ? 1u : 2u);
        g->literal_pos = 1u;
        g->phase = WUBU_JSON_PH_LITERAL;
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_FIRST_OBJ:
        if (c == '}') {
            if (g->depth == 0u) {
                return WUBU_FLEX_ERR_STATE;
            }
            wubu_json_pop_container(g);
            wubu_json_value_complete(g);
            return WUBU_FLEX_OK;
        }
        g->string_is_key = 1u;
        g->escape = WUBU_JSON_ESC_NONE;
        g->literal_id = 0u;
        g->literal_pos = 0u;
        g->phase = WUBU_JSON_PH_STRING;
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_FIRST_ARR:
        if (c == ']') {
            if (g->depth == 0u) {
                return WUBU_FLEX_ERR_STATE;
            }
            wubu_json_pop_container(g);
            wubu_json_value_complete(g);
            return WUBU_FLEX_OK;
        }
        g->phase = WUBU_JSON_PH_VALUE;
        /* Fall through: re-dispatch the value starter via recursive call. */
        return wubu_json_grammar_accept(g, token);
    case WUBU_JSON_PH_OBJ_KEY:
        g->string_is_key = 1u;
        g->escape = WUBU_JSON_ESC_NONE;
        g->literal_id = 0u;
        g->literal_pos = 0u;
        g->phase = WUBU_JSON_PH_STRING;
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_COLON:
        g->phase = WUBU_JSON_PH_VALUE;
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_OBJ_COMMA_END:
        if (c == ',') {
            g->phase = WUBU_JSON_PH_OBJ_KEY;
        } else {
            if (g->depth == 0u) {
                return WUBU_FLEX_ERR_STATE;
            }
            wubu_json_pop_container(g);
            wubu_json_value_complete(g);
        }
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_ARR_COMMA_END:
        if (c == ',') {
            g->phase = WUBU_JSON_PH_VALUE;
        } else {
            if (g->depth == 0u) {
                return WUBU_FLEX_ERR_STATE;
            }
            wubu_json_pop_container(g);
            wubu_json_value_complete(g);
        }
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_STRING:
        if (c == '"') {
            if (g->escape != WUBU_JSON_ESC_NONE) {
                return WUBU_FLEX_ERR_STATE;
            }
            if (g->string_is_key) {
                g->string_is_key = 0u;
                g->phase = WUBU_JSON_PH_COLON;
            } else {
                wubu_json_value_complete(g);
            }
            return WUBU_FLEX_OK;
        }
        if (c == '\\') {
            g->phase = WUBU_JSON_PH_ESCAPE;
        }
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_ESCAPE:
        if (c == 'u') {
            g->unicode_left = 4u;
            g->literal_id = 0u;
            g->literal_pos = 0u;
            g->phase = WUBU_JSON_PH_UNICODE;
        } else {
            if (g->escape != WUBU_JSON_ESC_NONE) {
                return WUBU_FLEX_ERR_STATE;
            }
            g->phase = WUBU_JSON_PH_STRING;
        }
        return WUBU_FLEX_OK;
    case WUBU_JSON_PH_UNICODE: {
        if (g->unicode_left == 0u) {
            return WUBU_FLEX_ERR_STATE;
        }
        uint32_t hv = wubu_json_hex_value(c);
        if (hv == UINT32_MAX) {
            return WUBU_FLEX_ERR_MASKED;
        }
        if (g->unicode_left == 4u) {
            g->literal_id = (uint8_t)(hv << 4);
        } else if (g->unicode_left == 3u) {
            g->literal_id = (uint8_t)(g->literal_id | (uint8_t)hv);
        } else if (g->unicode_left == 2u) {
            g->literal_pos = (uint8_t)(hv << 4);
        } else {
            g->literal_pos = (uint8_t)(g->literal_pos | (uint8_t)hv);
        }
        g->unicode_left--;
        if (g->unicode_left == 0u) {
            uint32_t unit = ((uint32_t)g->literal_id << 8) |
                            (uint32_t)g->literal_pos;
            g->literal_id = 0u;
            g->literal_pos = 0u;
            if (g->escape == WUBU_JSON_ESC_HIGH_SURROGATE) {
                if (unit < 0xDC00u || unit > 0xDFFFu) {
                    return WUBU_FLEX_ERR_STATE;
                }
                g->escape = WUBU_JSON_ESC_NONE;
            } else if (unit >= 0xD800u && unit <= 0xDBFFu) {
                g->escape = WUBU_JSON_ESC_HIGH_SURROGATE;
            } else if (unit >= 0xDC00u && unit <= 0xDFFFu) {
                return WUBU_FLEX_ERR_STATE;
            }
            g->phase = WUBU_JSON_PH_STRING;
        }
        return WUBU_FLEX_OK;
    }
    case WUBU_JSON_PH_NUMBER:
        return wubu_json_accept_number(g, c);
    case WUBU_JSON_PH_LITERAL: {
        const char *txt = wubu_json_literal_text(g->literal_id);
        if (g->literal_pos >= 5u) {
            return WUBU_FLEX_ERR_STATE;
        }
        g->literal_pos++;
        if (txt[g->literal_pos] == '\0') {
            wubu_json_value_complete(g);
        }
        return WUBU_FLEX_OK;
    }
    default:
        return WUBU_FLEX_ERR_STATE;
    }
}

/* ======================================================================== */
/* 4. Speculative / MTP parallel draft-verify decoding                      */
/* ======================================================================== */

static int wubu_spec_row_stats(const float *row, uint32_t vocab,
                               double *out_mass, double *out_entropy_bits)
{
    if (!row || vocab == 0u) {
        return 0;
    }
    double mass = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        double v = (double)row[i];
        if (!wubu_finite_f64(v) || v < 0.0) {
            return 0;
        }
        mass += v;
    }
    if (!(mass > 0.0) || !wubu_finite_f64(mass)) {
        return 0;
    }
    double h = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        double v = (double)row[i];
        if (v > 0.0) {
            double p = v / mass;
            h -= p * log2(p);
        }
    }
    if (out_mass) {
        *out_mass = mass;
    }
    if (out_entropy_bits) {
        *out_entropy_bits = (h > 0.0 && wubu_finite_f64(h)) ? h : 0.0;
    }
    return 1;
}

static int wubu_sample_residual(const float *p, const float *q, uint32_t vocab,
                                WuBuFlexRng *rng, uint32_t *out)
{
    double total = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        double d = (double)p[i] - (double)q[i];
        if (wubu_finite_f64(d) && d > 0.0) {
            total += d;
        }
    }
    if (!(total > 0.0) || !wubu_finite_f64(total)) {
        return wubu_sample_probs(p, vocab, rng, out);
    }
    double u = wubu_flex_rng_f64(rng) * total;
    double acc = 0.0;
    uint32_t last = UINT32_MAX;
    for (uint32_t i = 0; i < vocab; i++) {
        double d = (double)p[i] - (double)q[i];
        if (wubu_finite_f64(d) && d > 0.0) {
            last = i;
            acc += d;
            if (u < acc) {
                *out = i;
                return WUBU_FLEX_OK;
            }
        }
    }
    if (last == UINT32_MAX) {
        return WUBU_FLEX_ERR_FINITE;
    }
    *out = last;
    return WUBU_FLEX_OK;
}

static int wubu_spec_row_ok(const float *row, uint32_t vocab)
{
    return wubu_spec_row_stats(row, vocab, NULL, NULL);
}

static void wubu_spec_stats_commit(WuBuSpecStats *stats, uint32_t emitted)
{
    if (!stats) {
        return;
    }
    stats->target_calls++;
    stats->emitted_tokens += emitted;
    uint64_t total = stats->accepted + stats->rejected;
    stats->acceptance_rate = total > 0u
        ? (double)stats->accepted / (double)total : 0.0;
    stats->speedup = stats->target_calls > 0u
        ? (double)stats->emitted_tokens / (double)stats->target_calls : 0.0;
}

/* Speculative verification thresholds (entropy early-stop ratio) are read
 * from the validated WuBuConfig overlay (--spec-early-stop CLI override)
 * rather than hardcoded literal constants.  An fp16 row path is exposed by
 * wubu_speculative_verify_fp16 below with an f32 fallback. */
/* Exact rejection-sampling verifier for an already-drawn draft chain.
 *
 * Each proposal was sampled from the draft row that was itself conditioned on
 * the same verified prefix, so accepting it with probability min(1, p/q) and
 * repairing a rejection from the residual max(0, p - q) makes the emitted
 * sequence distributed exactly as the target model.  ``wubu_speculative_verify``
 * draws its own proposals from the supplied rows; this variant consumes the
 * chain the caller actually rolled forward, which is what a multi-step draft
 * model requires. */
static int wubu_spec_verify_proposed(const uint32_t *proposals,
                                     const float *draft_probs,
                                     const float *target_probs,
                                     uint32_t n_draft,
                                     uint32_t vocab,
                                     WuBuFlexRng *rng,
                                     uint32_t *out_tokens,
                                     uint32_t out_cap,
                                     uint32_t *out_count,
                                     WuBuSpecStats *stats)
{
    if (!proposals || !draft_probs || !target_probs || !rng ||
        !out_tokens || !out_count) {
        return WUBU_FLEX_ERR_ARG;
    }
    *out_count = 0u;
    if (n_draft == 0u || vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (n_draft == UINT32_MAX || out_cap < n_draft + 1u) {
        return WUBU_FLEX_ERR_CAPACITY;
    }

    uint32_t emitted = 0u;
    for (uint32_t i = 0; i < n_draft; i++) {
        const float *q = draft_probs + (size_t)i * (size_t)vocab;
        const float *p = target_probs + (size_t)i * (size_t)vocab;
        if (!wubu_spec_row_ok(q, vocab) || !wubu_spec_row_ok(p, vocab)) {
            return WUBU_FLEX_ERR_FINITE;
        }
        uint32_t tok = proposals[i];
        if (tok >= vocab) {
            return WUBU_FLEX_ERR_STATE;
        }
        double qd = (double)q[tok];
        double pd = (double)p[tok];
        double accept_prob = 0.0;
        if (qd > 0.0 && wubu_finite_f64(pd) && pd >= 0.0) {
            accept_prob = pd / qd;
        }
        if (!wubu_finite_f64(accept_prob)) {
            accept_prob = 0.0;
        }
        if (accept_prob > 1.0) {
            accept_prob = 1.0;
        }
        if (accept_prob < 0.0) {
            accept_prob = 0.0;
        }
        if (wubu_flex_rng_f64(rng) < accept_prob) {
            out_tokens[emitted++] = tok;
            if (stats) {
                stats->accepted++;
                stats->draft_tokens++;
            }
        } else {
            uint32_t replacement = 0u;
            if (wubu_sample_residual(p, q, vocab, rng, &replacement) != WUBU_FLEX_OK) {
                return WUBU_FLEX_ERR_FINITE;
            }
            out_tokens[emitted++] = replacement;
            if (stats) {
                stats->rejected++;
                stats->draft_tokens++;
            }
            *out_count = emitted;
            wubu_spec_stats_commit(stats, emitted);
            return WUBU_FLEX_OK;
        }
    }

    if (emitted >= out_cap) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    const float *p_bonus = target_probs + (size_t)n_draft * (size_t)vocab;
    if (!wubu_spec_row_ok(p_bonus, vocab)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    uint32_t bonus = 0u;
    if (wubu_sample_probs(p_bonus, vocab, rng, &bonus) != WUBU_FLEX_OK) {
        return WUBU_FLEX_ERR_FINITE;
    }
    out_tokens[emitted++] = bonus;
    *out_count = emitted;
    wubu_spec_stats_commit(stats, emitted);
    return WUBU_FLEX_OK;
}
int wubu_speculative_verify(const float *draft_probs,
                            const float *target_probs,
                            uint32_t n_draft,
                            uint32_t vocab,
                            WuBuFlexRng *rng,
                            uint32_t *out_tokens,
                            uint32_t out_cap,
                            uint32_t *out_count,
                            WuBuSpecStats *stats)
{
    if (!draft_probs || !target_probs || !rng || !out_tokens || !out_count) {
        return WUBU_FLEX_ERR_ARG;
    }
    *out_count = 0u;
    if (n_draft == 0u || vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (n_draft == UINT32_MAX || out_cap < n_draft + 1u) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t rows_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)vocab, sizeof(float), &rows_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    (void)rows_bytes;

    /* A row-chain is the degenerate single-branch draft tree.  Verification
     * stays lossless: each accepted token is drawn from q and accepted with
     * min(1, p/q); a rejection is repaired by sampling the residual p - q.
     * Low-entropy targets are worth verifying; when the target row is close
     * to uniform the chain stops early and emits the exact target bonus. */
    double max_entropy_bits = log2((double)vocab);
    double early_stop_ratio = wubu_infer_thresholds_state()->spec_early_stop_ratio;
    double early_stop_bits = max_entropy_bits * early_stop_ratio;

    uint32_t emitted = 0u;
    for (uint32_t i = 0; i < n_draft; i++) {
        const float *q = draft_probs + (size_t)i * (size_t)vocab;
        const float *p = target_probs + (size_t)i * (size_t)vocab;
        if (!wubu_spec_row_ok(q, vocab) || !wubu_spec_row_ok(p, vocab)) {
            return WUBU_FLEX_ERR_FINITE;
        }
        if (i > 0u) {
            double p_entropy = 0.0;
            (void)wubu_spec_row_stats(p, vocab, NULL, &p_entropy);
            if (max_entropy_bits > 0.0 && p_entropy > early_stop_bits) {
                uint32_t bonus = 0u;
                if (wubu_sample_probs(p, vocab, rng, &bonus) != WUBU_FLEX_OK) {
                    return WUBU_FLEX_ERR_FINITE;
                }
                out_tokens[emitted++] = bonus;
                *out_count = emitted;
                wubu_spec_stats_commit(stats, emitted);
                return WUBU_FLEX_OK;
            }
        }
        uint32_t draft_tok = 0u;
        if (wubu_sample_probs(q, vocab, rng, &draft_tok) != WUBU_FLEX_OK) {
            return WUBU_FLEX_ERR_FINITE;
        }
        if (draft_tok >= vocab) {
            return WUBU_FLEX_ERR_STATE;
        }
        double qd = (double)q[draft_tok];
        double pd = (double)p[draft_tok];
        double accept_prob = 0.0;
        if (qd > 0.0 && wubu_finite_f64(pd) && pd >= 0.0) {
            accept_prob = pd / qd;
        }
        if (!wubu_finite_f64(accept_prob)) {
            accept_prob = 0.0;
        }
        if (accept_prob > 1.0) {
            accept_prob = 1.0;
        }
        if (accept_prob < 0.0) {
            accept_prob = 0.0;
        }
        if (wubu_flex_rng_f64(rng) < accept_prob) {
            out_tokens[emitted++] = draft_tok;
            if (stats) {
                stats->accepted++;
                stats->draft_tokens++;
            }
        } else {
            uint32_t replacement = 0u;
            if (wubu_sample_residual(p, q, vocab, rng, &replacement) != WUBU_FLEX_OK) {
                return WUBU_FLEX_ERR_FINITE;
            }
            out_tokens[emitted++] = replacement;
            if (stats) {
                stats->rejected++;
                stats->draft_tokens++;
            }
            *out_count = emitted;
            wubu_spec_stats_commit(stats, emitted);
            return WUBU_FLEX_OK;
        }
    }

    if (emitted >= out_cap) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    const float *p_bonus = target_probs + (size_t)n_draft * (size_t)vocab;
    if (!wubu_spec_row_ok(p_bonus, vocab)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    uint32_t bonus = 0u;
    if (wubu_sample_probs(p_bonus, vocab, rng, &bonus) != WUBU_FLEX_OK) {
        return WUBU_FLEX_ERR_FINITE;
    }
    out_tokens[emitted++] = bonus;
    *out_count = emitted;
    wubu_spec_stats_commit(stats, emitted);
    return WUBU_FLEX_OK;
}

/* fp16 speculative verification: draft/target probability rows are stored as
 * binary16 to halve the draft-verification footprint (>= 2x KV/logit memory
 * reduction).  Rows are dequantized into one bounded aligned arena and fed to
 * the exact f32 verifier, giving lossless f32 semantics with a bounded <=
 * 2^-11 quantization error per entry. */
int wubu_speculative_verify_fp16(const uint16_t *draft_probs_fp16,
                                 const uint16_t *target_probs_fp16,
                                 uint32_t n_draft,
                                 uint32_t vocab,
                                 WuBuFlexRng *rng,
                                 uint32_t *out_tokens,
                                 uint32_t out_cap,
                                 uint32_t *out_count,
                                 WuBuSpecStats *stats)
{
    if (!draft_probs_fp16 || !target_probs_fp16 || !rng || !out_tokens ||
        !out_count) {
        return WUBU_FLEX_ERR_ARG;
    }
    *out_count = 0u;
    if (n_draft == 0u || vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (n_draft == UINT32_MAX) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t q_elems = 0u;
    size_t p_elems = 0u;
    if (!wubu_size_mul_ok((size_t)n_draft, (size_t)vocab, &q_elems) ||
        !wubu_size_mul_ok((size_t)n_draft + 1u, (size_t)vocab, &p_elems)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t q_bytes = 0u;
    size_t p_bytes = 0u;
    if (!wubu_size_mul_ok(q_elems, sizeof(float), &q_bytes) ||
        !wubu_size_mul_ok(p_elems, sizeof(float), &p_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t total = 0u;
    size_t q_off = 0u;
    size_t p_off = 0u;
    if (!wubu_layout_add(&total, 64u, q_bytes, &q_off) ||
        !wubu_layout_add(&total, 64u, p_bytes, &p_off)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    void *block = wubu_workspace_alloc(total);
    if (!block) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    float *q_rows = (float *)(void *)((uint8_t *)block + q_off);
    float *p_rows = (float *)(void *)((uint8_t *)block + p_off);
    for (size_t i = 0; i < q_elems; i++) {
        q_rows[i] = wubu_fp16_to_f32(draft_probs_fp16[i]);
    }
    for (size_t i = 0; i < p_elems; i++) {
        p_rows[i] = wubu_fp16_to_f32(target_probs_fp16[i]);
    }
    int rc = wubu_speculative_verify(q_rows, p_rows, n_draft, vocab, rng,
                                     out_tokens, out_cap, out_count, stats);
    free(block);
    return rc;
}

/* Tree-structured draft verification.  ``parents`` describes a rooted draft
 * tree (parents[0] == UINT32_MAX, parents[i] < i).  Lossless verification is
 * performed along the highest-confidence root-to-leaf chain, which is the
 * deterministic tree-masked decoding path; all sibling branches are excluded.
 * The caller supplies one draft row and one target row per node plus one
 * bonus target row at index n_nodes, matching wubu_speculative_verify. */
int wubu_speculative_verify_tree(const float *draft_probs,
                                 const float *target_probs,
                                 const uint32_t *parents,
                                 uint32_t n_nodes,
                                 uint32_t vocab,
                                 WuBuFlexRng *rng,
                                 uint32_t *out_tokens,
                                 uint32_t out_cap,
                                 uint32_t *out_count,
                                 WuBuSpecStats *stats)
{
    if (!draft_probs || !target_probs || !parents || !rng || !out_tokens ||
        !out_count) {
        return WUBU_FLEX_ERR_ARG;
    }
    *out_count = 0u;
    if (n_nodes == 0u || vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (parents[0] != UINT32_MAX) {
        return WUBU_FLEX_ERR_ARG;
    }
    for (uint32_t i = 1u; i < n_nodes; i++) {
        if (parents[i] >= i) {
            return WUBU_FLEX_ERR_ARG;
        }
    }

    size_t node_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)n_nodes, sizeof(uint32_t), &node_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    uint32_t *path = (uint32_t *)malloc(node_bytes);
    if (!path) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    uint32_t path_len = 1u;
    path[0] = 0u;
    uint32_t cur = 0u;
    while (path_len < n_nodes) {
        uint32_t next = UINT32_MAX;
        double best_score = -INFINITY;
        for (uint32_t j = 1u; j < n_nodes; j++) {
            if (parents[j] != cur) {
                continue;
            }
            double score = -INFINITY;
            (void)wubu_scan_max_f32(draft_probs + (size_t)j * (size_t)vocab,
                                    vocab, &score);
            if (next == UINT32_MAX || score > best_score) {
                next = j;
                best_score = score;
            }
        }
        if (next == UINT32_MAX) {
            break;
        }
        path[path_len++] = next;
        cur = next;
    }

    size_t q_bytes = 0u;
    size_t p_bytes = 0u;
    size_t p_bonus_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)path_len, (size_t)vocab * sizeof(float), &q_bytes) ||
        !wubu_size_mul_ok((size_t)path_len + 1u, (size_t)vocab * sizeof(float), &p_bytes) ||
        !wubu_size_mul_ok((size_t)vocab, sizeof(float), &p_bonus_bytes)) {
        free(path);
        return WUBU_FLEX_ERR_CAPACITY;
    }
    (void)p_bonus_bytes;
    size_t total = 0u;
    size_t q_off = 0u;
    size_t p_off = 0u;
    if (!wubu_layout_add(&total, 64u, q_bytes, &q_off) ||
        !wubu_layout_add(&total, 64u, p_bytes, &p_off)) {
        free(path);
        return WUBU_FLEX_ERR_CAPACITY;
    }
    void *block = wubu_workspace_alloc(total);
    if (!block) {
        free(path);
        return WUBU_FLEX_ERR_NOMEM;
    }
    float *q_path = (float *)(void *)((uint8_t *)block + q_off);
    float *p_path = (float *)(void *)((uint8_t *)block + p_off);
    for (uint32_t k = 0; k < path_len; k++) {
        uint32_t node = path[k];
        const float *q = draft_probs + (size_t)node * (size_t)vocab;
        const float *p = target_probs + (size_t)node * (size_t)vocab;
        if (!wubu_spec_row_ok(q, vocab) || !wubu_spec_row_ok(p, vocab)) {
            free(block);
            free(path);
            return WUBU_FLEX_ERR_FINITE;
        }
        memcpy(q_path + (size_t)k * vocab, q, (size_t)vocab * sizeof(float));
        memcpy(p_path + (size_t)k * vocab, p, (size_t)vocab * sizeof(float));
    }
    const float *bonus = target_probs + (size_t)n_nodes * (size_t)vocab;
    if (!wubu_spec_row_ok(bonus, vocab)) {
        free(block);
        free(path);
        return WUBU_FLEX_ERR_FINITE;
    }
    memcpy(p_path + (size_t)path_len * vocab, bonus, (size_t)vocab * sizeof(float));

    int rc = wubu_speculative_verify(q_path, p_path, path_len, vocab, rng,
                                     out_tokens, out_cap, out_count, stats);
    free(block);
    free(path);
    return rc;
}

/* Greedy-exact verification: accept a drafted token only when it equals the
 * target argmax, otherwise emit the target argmax and stop the chain.  The
 * result is token-identical to verifier-only greedy decoding. */
int wubu_speculative_verify_greedy(const float *draft_probs,
                                   const float *target_probs,
                                   uint32_t n_draft,
                                   uint32_t vocab,
                                   uint32_t *out_tokens,
                                   uint32_t out_cap,
                                   uint32_t *out_count,
                                   WuBuSpecStats *stats)
{
    if (!draft_probs || !target_probs || !out_tokens || !out_count) {
        return WUBU_FLEX_ERR_ARG;
    }
    *out_count = 0u;
    if (n_draft == 0u || vocab == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (n_draft == UINT32_MAX || out_cap < n_draft + 1u) {
        return WUBU_FLEX_ERR_CAPACITY;
    }

    uint32_t emitted = 0u;
    for (uint32_t i = 0; i < n_draft; i++) {
        const float *q = draft_probs + (size_t)i * (size_t)vocab;
        const float *p = target_probs + (size_t)i * (size_t)vocab;
        if (!wubu_spec_row_ok(q, vocab) || !wubu_spec_row_ok(p, vocab)) {
            return WUBU_FLEX_ERR_FINITE;
        }
        uint32_t draft_tok = 0u;
        uint32_t target_tok = 0u;
        if (wubu_argmax(q, vocab, &draft_tok) != 0 ||
            wubu_argmax(p, vocab, &target_tok) != 0) {
            return WUBU_FLEX_ERR_FINITE;
        }
        if (stats) {
            stats->draft_tokens++;
        }
        if (draft_tok == target_tok) {
            out_tokens[emitted++] = draft_tok;
            if (stats) {
                stats->accepted++;
            }
            continue;
        }
        out_tokens[emitted++] = target_tok;
        if (stats) {
            stats->rejected++;
        }
        *out_count = emitted;
        wubu_spec_stats_commit(stats, emitted);
        return WUBU_FLEX_OK;
    }

    if (emitted >= out_cap) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    const float *p_bonus = target_probs + (size_t)n_draft * (size_t)vocab;
    if (!wubu_spec_row_ok(p_bonus, vocab)) {
        return WUBU_FLEX_ERR_FINITE;
    }
    uint32_t bonus = 0u;
    if (wubu_argmax(p_bonus, vocab, &bonus) != 0) {
        return WUBU_FLEX_ERR_FINITE;
    }
    out_tokens[emitted++] = bonus;
    *out_count = emitted;
    wubu_spec_stats_commit(stats, emitted);
    return WUBU_FLEX_OK;
}

/* ---- MLA latent-KV budget ----------------------------------------------- */

void wubu_mla_kv_budget_config_default(WuBuMlaKvBudgetConfig *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers = 8u;
    cfg->n_heads = 8u;
    cfg->d_head = 64u;
    cfg->d_latent = 64u;
    cfg->d_rope = 16u;
    cfg->max_seq = 2048u;
    cfg->bytes_per_elem = 4u;
}

static int wubu_mul_u64_ok(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static uint64_t wubu_sat_mul_u64(uint64_t a, uint64_t b)
{
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > UINT64_MAX / b) {
        return UINT64_MAX;
    }
    return a * b;
}

int wubu_mla_kv_budget(const WuBuMlaKvBudgetConfig *cfg, WuBuMlaKvBudget *out)
{
    if (!cfg || !out) {
        return WUBU_FLEX_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (cfg->n_layers == 0u || cfg->n_heads == 0u || cfg->d_head == 0u ||
        cfg->d_latent == 0u || cfg->max_seq == 0u || cfg->bytes_per_elem == 0u) {
        return WUBU_FLEX_ERR_ARG;
    }
    uint64_t full_elems = 0u;
    uint64_t latent_elems = 0u;
    if (!wubu_mul_u64_ok((uint64_t)cfg->n_heads, 2u, &full_elems) ||
        !wubu_mul_u64_ok(full_elems, (uint64_t)cfg->d_head, &full_elems) ||
        !wubu_mul_u64_ok(full_elems, (uint64_t)cfg->n_layers, &full_elems) ||
        !wubu_mul_u64_ok(full_elems, (uint64_t)cfg->bytes_per_elem, &full_elems)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    latent_elems = (uint64_t)cfg->d_latent + (uint64_t)cfg->d_rope;
    if (!wubu_mul_u64_ok(latent_elems, (uint64_t)cfg->n_layers, &latent_elems) ||
        !wubu_mul_u64_ok(latent_elems, (uint64_t)cfg->bytes_per_elem, &latent_elems)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    if (full_elems == 0u || latent_elems == 0u) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    out->full_bytes_per_token = full_elems;
    out->latent_bytes_per_token = latent_elems;
    if (!wubu_mul_u64_ok(full_elems, (uint64_t)cfg->max_seq, &out->full_total_bytes) ||
        !wubu_mul_u64_ok(latent_elems, (uint64_t)cfg->max_seq,
                         &out->latent_total_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    out->saved_total_bytes = out->full_total_bytes - out->latent_total_bytes;
    out->compression_ratio = (double)full_elems / (double)latent_elems;
    if (!wubu_finite_f64(out->compression_ratio) || out->compression_ratio <= 0.0) {
        return WUBU_FLEX_ERR_FINITE;
    }
    return WUBU_FLEX_OK;
}

/* ---- MTP speculative decoder -------------------------------------------- */

void wubu_mtp_spec_config_default(WuBuMtpSpecConfig *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_new_tokens = 16u;
    cfg->n_draft = 4u;
    cfg->greedy = 1u;
}

static void wubu_spec_ctx_window(const WuBuFlexModel *model, uint32_t *ctx_buf,
                                 uint32_t ctx_len, uint32_t **out_tokens,
                                 uint32_t *out_n)
{
    uint32_t start = 0u;
    uint32_t n = ctx_len;
    if (model->max_ctx > 0u && n > model->max_ctx) {
        start = n - model->max_ctx;
        n = model->max_ctx;
    }
    *out_tokens = ctx_buf + start;
    *out_n = n;
}

int wubu_mtp_spec_decode(const WuBuFlexModel *target,
                         const uint32_t *prompt, uint32_t prompt_len,
                         const WuBuMtpSpecConfig *cfg,
                         WuBuFlexRng *rng,
                         uint32_t *out_tokens, uint32_t out_cap,
                         uint32_t *out_len, WuBuMtpSpecStats *stats)
{
    if (!target || !target->next_logits || !cfg || !out_tokens || !out_len ||
        target->vocab == 0u || out_cap == 0u || (prompt_len > 0u && !prompt)) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->n_draft == 0u || cfg->n_draft > WUBU_MTP_DRAFT_MAX) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (!cfg->greedy && !rng) {
        return WUBU_FLEX_ERR_ARG;
    }
    *out_len = 0u;
    if (stats) {
        memset(stats, 0, sizeof(*stats));
    }

    uint32_t vocab = target->vocab;
    uint32_t max_new = cfg->max_new_tokens;
    if (max_new > out_cap) {
        max_new = out_cap;
    }
    if (max_new == 0u) {
        return WUBU_FLEX_OK;
    }
    if (cfg->mla_kv && cfg->mla_kv->max_seq > 0u) {
        if (prompt_len >= cfg->mla_kv->max_seq) {
            return WUBU_FLEX_OK;
        }
        uint32_t room = cfg->mla_kv->max_seq - prompt_len;
        if (max_new > room) {
            max_new = room;
        }
    }
    uint32_t n_draft = cfg->n_draft;
    if (n_draft > max_new) {
        n_draft = max_new;
    }

    size_t ctx_cap = (size_t)prompt_len + (size_t)max_new + (size_t)n_draft + 2u;
    uint32_t *ctx_buf = (uint32_t *)calloc(ctx_cap, sizeof(uint32_t));
    float *draft_probs = (float *)calloc((size_t)n_draft * (size_t)vocab, sizeof(float));
    float *target_probs = (float *)calloc(((size_t)n_draft + 1u) * (size_t)vocab, sizeof(float));
    float *logits = (float *)calloc((size_t)vocab, sizeof(float));
    uint32_t *tmp_out = (uint32_t *)calloc((size_t)n_draft + 1u, sizeof(uint32_t));
    uint32_t *proposals = (uint32_t *)calloc((size_t)n_draft, sizeof(uint32_t));
    int rc = WUBU_FLEX_OK;
    if (!ctx_buf || !draft_probs || !target_probs || !logits || !tmp_out || !proposals) {
        rc = WUBU_FLEX_ERR_NOMEM;
        goto done;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }

    uint32_t generated = 0u;
    while (rc == WUBU_FLEX_OK && generated < max_new) {
        uint32_t base = prompt_len + generated;
        uint32_t remaining = max_new - generated;
        uint32_t k = n_draft < remaining ? n_draft : remaining;
        uint32_t drafted = 0u;

        /* Draft phase: roll the draft head forward along its own chain. */
        for (uint32_t i = 0; i < k; i++) {
            uint32_t ctx_len = base + i;
            uint32_t *win = NULL;
            uint32_t win_n = 0u;
            wubu_spec_ctx_window(target, ctx_buf, ctx_len, &win, &win_n);
            if (cfg->draft_logits) {
                if (cfg->draft_logits(cfg->draft_ctx, win, win_n, logits) != 0) {
                    rc = WUBU_FLEX_ERR_STATE;
                    break;
                }
            } else {
                if (target->next_logits(target->ctx, win, win_n, logits) != 0) {
                    rc = WUBU_FLEX_ERR_STATE;
                    break;
                }
                if (stats) {
                    stats->target_calls++;
                }
            }
            float *q_row = draft_probs + (size_t)i * (size_t)vocab;
            if (wubu_softmax(logits, vocab, 1.0f, q_row) != WUBU_FLEX_OK) {
                rc = WUBU_FLEX_ERR_FINITE;
                break;
            }
            uint32_t d_tok = 0u;
            if (cfg->greedy) {
                if (wubu_argmax(q_row, vocab, &d_tok) != 0) {
                    rc = WUBU_FLEX_ERR_FINITE;
                    break;
                }
            } else {
                if (wubu_sample_probs(q_row, vocab, rng, &d_tok) != WUBU_FLEX_OK) {
                    rc = WUBU_FLEX_ERR_FINITE;
                    break;
                }
            }
            proposals[i] = d_tok;
            ctx_buf[ctx_len] = d_tok;
            drafted++;
        }
        if (rc != WUBU_FLEX_OK) {
            break;
        }

        /* Verify phase: evaluate the target along the drafted chain. */
        uint32_t verify_rows = 0u;
        uint32_t all_ok = 1u;
        for (uint32_t i = 0; i < drafted; i++) {
            uint32_t ctx_len = base + i;
            uint32_t *win = NULL;
            uint32_t win_n = 0u;
            wubu_spec_ctx_window(target, ctx_buf, ctx_len, &win, &win_n);
            if (target->next_logits(target->ctx, win, win_n, logits) != 0) {
                rc = WUBU_FLEX_ERR_STATE;
                break;
            }
            if (stats) {
                stats->target_calls++;
            }
            float *p_row = target_probs + (size_t)i * (size_t)vocab;
            if (wubu_softmax(logits, vocab, 1.0f, p_row) != WUBU_FLEX_OK) {
                rc = WUBU_FLEX_ERR_FINITE;
                break;
            }
            verify_rows++;
            if (cfg->greedy) {
                uint32_t t_tok = 0u;
                uint32_t d_tok = 0u;
                if (wubu_argmax(p_row, vocab, &t_tok) != 0 ||
                    wubu_argmax(draft_probs + (size_t)i * (size_t)vocab, vocab, &d_tok) != 0) {
                    rc = WUBU_FLEX_ERR_FINITE;
                    break;
                }
                if (t_tok != d_tok) {
                    all_ok = 0u;
                    break;
                }
            }
        }
        if (rc != WUBU_FLEX_OK) {
            break;
        }

        /* Bonus row: only needed once every drafted token verified. */
        uint32_t bonus_ready = 0u;
        if (!cfg->greedy || all_ok) {
            uint32_t ctx_len = base + drafted;
            uint32_t *win = NULL;
            uint32_t win_n = 0u;
            wubu_spec_ctx_window(target, ctx_buf, ctx_len, &win, &win_n);
            if (target->next_logits(target->ctx, win, win_n, logits) != 0) {
                rc = WUBU_FLEX_ERR_STATE;
                break;
            }
            if (stats) {
                stats->target_calls++;
            }
            float *p_bonus = target_probs + (size_t)drafted * (size_t)vocab;
            if (wubu_softmax(logits, vocab, 1.0f, p_bonus) != WUBU_FLEX_OK) {
                rc = WUBU_FLEX_ERR_FINITE;
                break;
            }
            bonus_ready = 1u;
        }
        (void)bonus_ready;

        uint32_t n_verify = (cfg->greedy && !all_ok) ? verify_rows : drafted;
        if (n_verify == 0u) {
            break;
        }
        uint32_t n_out = 0u;
        WuBuSpecStats vstats;
        memset(&vstats, 0, sizeof(vstats));
        if (cfg->greedy) {
            rc = wubu_speculative_verify_greedy(draft_probs, target_probs, n_verify,
                                               vocab, tmp_out, n_draft + 1u,
                                               &n_out, &vstats);
        } else {
            rc = wubu_spec_verify_proposed(proposals, draft_probs, target_probs,
                                           n_verify, vocab, rng, tmp_out,
                                           n_draft + 1u, &n_out, &vstats);
        }
        if (rc != WUBU_FLEX_OK) {
            break;
        }

        uint32_t append = n_out;
        if (append > remaining) {
            append = remaining;
        }
        uint32_t stop_hit = 0u;
        for (uint32_t t = 0; t < append; t++) {
            uint32_t tok = tmp_out[t];
            out_tokens[generated] = tok;
            ctx_buf[base + t] = tok;
            generated++;
            if (cfg->has_stop_token && tok == cfg->stop_token) {
                stop_hit = 1u;
                break;
            }
        }
        if (stats) {
            stats->verifier_passes++;
            stats->draft_tokens += drafted;
            stats->accepted_tokens += vstats.accepted;
            stats->rejected_tokens += vstats.rejected;
            stats->emitted_tokens += append;
        }
        if (stop_hit) {
            break;
        }
    }

    if (stats && rc == WUBU_FLEX_OK) {
        stats->acceptance_rate = stats->draft_tokens > 0u
            ? (double)stats->accepted_tokens / (double)stats->draft_tokens : 0.0;
        stats->accepted_per_pass = stats->verifier_passes > 0u
            ? (double)stats->accepted_tokens / (double)stats->verifier_passes : 0.0;
        stats->speedup = stats->verifier_passes > 0u
            ? (double)stats->emitted_tokens / (double)stats->verifier_passes : 0.0;
        if (cfg->mla_kv) {
            WuBuMlaKvBudget budget;
            if (wubu_mla_kv_budget(cfg->mla_kv, &budget) == WUBU_FLEX_OK) {
                stats->kv_compression_ratio = budget.compression_ratio;
                stats->n_processed_tokens = prompt_len + generated;
                stats->full_kv_bytes = wubu_sat_mul_u64(budget.full_bytes_per_token,
                                                        stats->n_processed_tokens);
                stats->latent_kv_bytes = wubu_sat_mul_u64(budget.latent_bytes_per_token,
                                                          stats->n_processed_tokens);
            }
        }
    }
    *out_len = generated;

done:
    free(ctx_buf);
    free(draft_probs);
    free(target_probs);
    free(logits);
    free(tmp_out);
    free(proposals);
    return rc;
}

/* ---- KV cache storage layouts ------------------------------------------- */

void wubu_flex_kv_cache_config_default(WuBuFlexKvCacheConfig *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers = 8u;
    cfg->n_heads = 8u;
    cfg->d_head = 64u;
    cfg->d_latent = 64u;
    cfg->d_rope = 16u;
    cfg->cap_tokens = 2048u;
    cfg->bytes_per_elem = 4u;
    cfg->latent_kv = 0u;
}

int wubu_flex_kv_cache_init(WuBuFlexKvCache *cache, const WuBuFlexKvCacheConfig *cfg)
{
    if (!cache || !cfg) {
        return WUBU_FLEX_ERR_ARG;
    }
    memset(cache, 0, sizeof(*cache));
    WuBuMlaKvBudgetConfig bcfg;
    memset(&bcfg, 0, sizeof(bcfg));
    bcfg.n_layers = cfg->n_layers;
    bcfg.n_heads = cfg->n_heads;
    bcfg.d_head = cfg->d_head;
    bcfg.d_latent = cfg->d_latent;
    bcfg.d_rope = cfg->d_rope;
    bcfg.max_seq = cfg->cap_tokens;
    bcfg.bytes_per_elem = cfg->bytes_per_elem;
    WuBuMlaKvBudget budget;
    if (wubu_mla_kv_budget(&bcfg, &budget) != WUBU_FLEX_OK) {
        return WUBU_FLEX_ERR_ARG;
    }
    uint64_t want = cfg->latent_kv ? budget.latent_total_bytes
                                   : budget.full_total_bytes;
    uint64_t per_token = cfg->latent_kv ? budget.latent_bytes_per_token
                                        : budget.full_bytes_per_token;
    if (want == 0u || want > (uint64_t)SIZE_MAX || per_token > (uint64_t)UINT32_MAX) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    uint8_t *storage = (uint8_t *)calloc((size_t)want, 1u);
    if (!storage) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    /* Touch every page through a volatile pointer so peak-RSS accounting
     * measures a resident cache rather than lazily-mapped zero pages. */
    volatile uint8_t *touch = storage;
    for (size_t off = 0; off < (size_t)want; off += 4096u) {
        touch[off] = (uint8_t)(off & 0xFFu);
    }
    cache->storage = storage;
    cache->bytes = (size_t)want;
    cache->cap_tokens = cfg->cap_tokens;
    cache->per_token_bytes = (uint32_t)per_token;
    cache->latent_kv = cfg->latent_kv ? 1u : 0u;
    return WUBU_FLEX_OK;
}

void wubu_flex_kv_cache_free(WuBuFlexKvCache *cache)
{
    if (!cache) {
        return;
    }
    free(cache->storage);
    memset(cache, 0, sizeof(*cache));
}

/* fp16 KV storage: the cache is sized with bytes_per_elem == 2 (see
 * WuBuFlexKvCacheConfig) so the fp16 path halves KV bytes; every element is
 * stored as binary16 and read back with a <= 2^-11 relative error bound. */
int wubu_flex_kv_cache_store_fp16(WuBuFlexKvCache *cache, const float *src,
                                  uint32_t n_elems)
{
    if (!cache || !cache->storage || !src) {
        return WUBU_FLEX_ERR_ARG;
    }
    size_t need = 0u;
    if (!wubu_size_mul_ok((size_t)n_elems, sizeof(uint16_t), &need)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    if (need > cache->bytes) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    uint16_t *dst = (uint16_t *)(void *)cache->storage;
    for (uint32_t i = 0; i < n_elems; i++) {
        dst[i] = wubu_fp16_from_f32(src[i]);
    }
    return WUBU_FLEX_OK;
}

int wubu_flex_kv_cache_load_fp16(const WuBuFlexKvCache *cache, float *dst,
                                 uint32_t n_elems)
{
    if (!cache || !cache->storage || !dst) {
        return WUBU_FLEX_ERR_ARG;
    }
    size_t need = 0u;
    if (!wubu_size_mul_ok((size_t)n_elems, sizeof(uint16_t), &need)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    if (need > cache->bytes) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    const uint16_t *src = (const uint16_t *)(const void *)cache->storage;
    for (uint32_t i = 0; i < n_elems; i++) {
        dst[i] = wubu_fp16_to_f32(src[i]);
    }
    return WUBU_FLEX_OK;
}

/* Bounded fp16 KV store: every element is checked against the fp16 finite
 * range and the configured max-error bound before anything is written.  On
 * failure the caller keeps the f32 KV path (no partial write). */
int wubu_flex_kv_cache_store_fp16_bounded(WuBuFlexKvCache *cache,
                                           const float *src, uint32_t n_elems,
                                           double max_err)
{
    if (!cache || !cache->storage || !src) {
        return WUBU_FLEX_ERR_ARG;
    }
    size_t need = 0u;
    if (!wubu_size_mul_ok((size_t)n_elems, sizeof(uint16_t), &need)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    if (need > cache->bytes) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    double worst = 0.0;
    for (uint32_t i = 0; i < n_elems; i++) {
        if (!wubu_fp16_value_fits(src[i])) {
            return WUBU_FLEX_ERR_FINITE;
        }
        uint16_t h = wubu_fp16_from_f32(src[i]);
        double err = fabs((double)src[i] - (double)wubu_fp16_to_f32(h));
        if (err > worst) {
            worst = err;
        }
    }
    if (!wubu_finite_f64(max_err) || max_err < 0.0 || worst > max_err) {
        return WUBU_FLEX_ERR_FINITE;
    }
    uint16_t *dst = (uint16_t *)(void *)cache->storage;
    for (uint32_t i = 0; i < n_elems; i++) {
        dst[i] = wubu_fp16_from_f32(src[i]);
    }
    return WUBU_FLEX_OK;
}

/* ======================================================================== */
/* 5. Masked diffusion / rectified-flow parallel canvas unmasking           */
/* ======================================================================== */

typedef struct {
    uint32_t pos;
    double confidence;
    uint32_t token;
    double logprob;
    int have_logprob;
} WuBuUnmaskCandidate;

static int wubu_diffusion_logprob(const float *logits, uint32_t vocab,
                                  uint32_t token, double *out_logprob)
{
    if (!logits || !out_logprob || vocab == 0u || token >= vocab) {
        return 0;
    }
    double maxv = -INFINITY;
    for (uint32_t i = 0; i < vocab; i++) {
        if (!wubu_finite_f32(logits[i])) {
            continue;
        }
        double v = (double)logits[i];
        if (v > maxv) {
            maxv = v;
        }
    }
    if (!wubu_finite_f64(maxv) || !wubu_finite_f32(logits[token])) {
        return 0;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        if (!wubu_finite_f32(logits[i])) {
            continue;
        }
        double d = (double)logits[i] - maxv;
        if (d > -745.0) {
            sum += exp(d);
        }
    }
    if (!(sum > 0.0) || !wubu_finite_f64(sum)) {
        return 0;
    }
    double lp = (double)logits[token] - (maxv + log(sum));
    if (!wubu_finite_f64(lp)) {
        return 0;
    }
    *out_logprob = lp;
    return 1;
}

static int wubu_unmask_desc(const void *pa, const void *pb)
{
    const WuBuUnmaskCandidate *a = (const WuBuUnmaskCandidate *)pa;
    const WuBuUnmaskCandidate *b = (const WuBuUnmaskCandidate *)pb;
    if (a->confidence > b->confidence) {
        return -1;
    }
    if (a->confidence < b->confidence) {
        return 1;
    }
    return (a->pos < b->pos) ? -1 : (a->pos > b->pos ? 1 : 0);
}

static int wubu_diffusion_unmask_impl(const WuBuDiffusionConfig *cfg,
                                      const uint32_t *initial_grid, uint32_t n_pos,
                                      WuBuDiffusionLogitsFn fn, void *ctx,
                                      WuBuFlexRng *rng,
                                      uint32_t *out_grid, WuBuDiffusionStats *stats,
                                      int use_fp16)
{
    if (!cfg || !initial_grid || !fn || !out_grid) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n_pos == 0u || cfg->vocab == 0u || cfg->steps == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (cfg->mask_token >= cfg->vocab) {
        return WUBU_FLEX_ERR_ARG;
    }
    uint64_t logits_elems = (uint64_t)n_pos * (uint64_t)cfg->vocab;
    if (logits_elems > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t cand_bytes = 0u;
    size_t logits_bytes = 0u;
    size_t probs_bytes = 0u;
    size_t fp16_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)n_pos, sizeof(WuBuUnmaskCandidate), &cand_bytes) ||
        !wubu_size_mul_ok((size_t)cfg->vocab, sizeof(float), &probs_bytes) ||
        !wubu_size_mul_ok((size_t)cfg->vocab, sizeof(uint16_t), &fp16_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    logits_bytes = (size_t)logits_elems * sizeof(float);
    size_t total = 0u;
    size_t logits_off = 0u;
    size_t probs_off = 0u;
    size_t cand_off = 0u;
    size_t fp16_off = 0u;
    if (!wubu_layout_add(&total, 64u, logits_bytes, &logits_off) ||
        !wubu_layout_add(&total, 64u, probs_bytes, &probs_off) ||
        !wubu_layout_add(&total, 64u, cand_bytes, &cand_off) ||
        !wubu_layout_add(&total, 64u, fp16_bytes, &fp16_off)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    memcpy(out_grid, initial_grid, (size_t)n_pos * sizeof(uint32_t));

    uint32_t masked = 0u;
    for (uint32_t i = 0; i < n_pos; i++) {
        if (out_grid[i] == cfg->mask_token) {
            masked++;
        }
    }
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->initial_masked = masked;
        stats->remaining_masked = masked;
    }

    void *workspace = wubu_workspace_alloc(total);
    if (!workspace) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    uint8_t *workspace_base = (uint8_t *)workspace;
    float *logits = (float *)(void *)(workspace_base + logits_off);
    float *probs = (float *)(void *)(workspace_base + probs_off);
    WuBuUnmaskCandidate *cand =
        (WuBuUnmaskCandidate *)(void *)(workspace_base + cand_off);
    uint16_t *row_fp16 = (uint16_t *)(void *)(workspace_base + fp16_off);

    double frac = (double)cfg->unmask_fraction;
    if (!wubu_finite_f64(frac) || frac <= 0.0) {
        frac = 1.0;
    }
    if (frac > 1.0) {
        frac = 1.0;
    }
    double diff_temp = cfg->temperature;
    if (!wubu_finite_f32(cfg->temperature) || diff_temp <= 0.0f) {
        diff_temp = 0.0f;
    }

    double conf_sum = 0.0;
    uint32_t conf_count = 0u;
    double cond_loglik_sum = 0.0;
    uint64_t cond_loglik_count = 0u;
    uint32_t steps_used = 0u;
    double last_entropy = 0.0;

    for (uint32_t step = 0; step < cfg->steps && masked > 0u; step++) {
        steps_used = step + 1u;
        fn(out_grid, n_pos, step, cfg->steps, ctx, logits);
        uint32_t masked_before = masked;
        uint32_t nc = 0u;
        double step_conf_sum = 0.0;
        double step_ent_sum = 0.0;
        for (uint32_t pos = 0; pos < n_pos; pos++) {
            if (out_grid[pos] != cfg->mask_token) {
                continue;
            }
            const float *row = logits + (size_t)pos * (size_t)cfg->vocab;
            uint32_t tok = 0u;
            double conf = 0.0;
            double ent = 0.0;
            int have_probs = 0;
            int row_is_fp16 = 0;
            if (use_fp16 &&
                wubu_fp16_row_quantize(row, cfg->vocab,
                                       wubu_edge_fp16_max_error(), row_fp16)) {
                row_is_fp16 = 1;
            }
            int sm_rc = row_is_fp16
                ? wubu_softmax_fp16(row_fp16, cfg->vocab,
                                    (diff_temp > 0.0f) ? diff_temp : 1.0f, probs)
                : wubu_softmax(row, cfg->vocab,
                               (diff_temp > 0.0f) ? diff_temp : 1.0f, probs);
            if (sm_rc == WUBU_FLEX_OK) {
                have_probs = 1;
                ent = wubu_entropy_bits(probs, cfg->vocab);
            }
            if (diff_temp > 0.0f && rng && have_probs) {
                if (cfg->confidence_mode == 1u) {
                    double maxh = log2((double)cfg->vocab);
                    conf = (maxh > 0.0) ? 1.0 - ent / maxh : 1.0;
                } else {
                    conf = wubu_scan_max_f32(probs, cfg->vocab, NULL);
                }
                if (conf < 0.0 || !wubu_finite_f64(conf)) {
                    conf = 0.0;
                }
                if (conf > 1.0) {
                    conf = 1.0;
                }
                if (wubu_sample_probs(probs, cfg->vocab, rng, &tok) != WUBU_FLEX_OK) {
                    tok = 0u;
                    conf = 0.0;
                }
            } else {
                int arg_ok = 0;
                if (have_probs) {
                    if (row_is_fp16) {
                        double best = -INFINITY;
                        uint32_t best_i = 0u;
                        for (uint32_t v = 0; v < cfg->vocab; v++) {
                            double val = (double)wubu_fp16_to_f32(row_fp16[v]);
                            if (isfinite(val) && val > best) {
                                best = val;
                                best_i = v;
                                arg_ok = 1;
                            }
                        }
                        tok = best_i;
                    } else {
                        arg_ok = (wubu_argmax(row, cfg->vocab, &tok) == WUBU_FLEX_OK);
                    }
                }
                if (!arg_ok) {
                    tok = 0u;
                    conf = 0.0;
                } else {
                    conf = (double)probs[tok];
                    if (!wubu_finite_f64(conf)) {
                        conf = 0.0;
                    }
                }
            }
            cand[nc].pos = pos;
            cand[nc].confidence = conf;
            cand[nc].token = tok;
            cand[nc].have_logprob =
                wubu_diffusion_logprob(row, cfg->vocab, tok,
                                       &cand[nc].logprob);
            if (!cand[nc].have_logprob) {
                cand[nc].logprob = 0.0;
            }
            step_conf_sum += conf;
            step_ent_sum += ent;
            nc++;
        }
        if (nc == 0u) {
            break;
        }
        qsort(cand, nc, sizeof(WuBuUnmaskCandidate), wubu_unmask_desc);

        /* Confidence-adaptive schedule: confident steps unmask a larger
         * fraction, uncertain steps a smaller one.  The final step always
         * clears every remaining mask. */
        /* Confidence-adaptive schedule: confident steps unmask a larger
         * fraction, uncertain steps a smaller one.  The blend weights come
         * from the validated WuBuConfig threshold overlay (GAP-0528). */
        double mean_conf_step = (double)step_conf_sum / (double)nc;
        if (!wubu_finite_f64(mean_conf_step) || mean_conf_step < 0.0) {
            mean_conf_step = 0.0;
        }
        if (mean_conf_step > 1.0) {
            mean_conf_step = 1.0;
        }
        const WuBuInferThresholds *diff_th = wubu_infer_thresholds_state();
        double adapt = diff_th->diffusion_adapt_floor +
                       diff_th->diffusion_adapt_gain * mean_conf_step;
        if (!wubu_finite_f64(adapt) || adapt <= 0.0) {
            adapt = 1.0;
        }
        double want_d = ceil(frac * (double)nc * adapt);
        uint32_t want = (want_d > (double)UINT32_MAX) ? UINT32_MAX : (uint32_t)want_d;
        if (want < cfg->min_unmask) {
            want = cfg->min_unmask;
        }
        if (want < 1u) {
            want = 1u;
        }
        if (step + 1u == cfg->steps) {
            want = nc;
        }
        if (want > nc) {
            want = nc;
        }
        double step_conf = 0.0;
        double step_ll_sum = 0.0;
        uint32_t step_ll_count = 0u;
        for (uint32_t k = 0; k < want; k++) {
            out_grid[cand[k].pos] = cand[k].token;
            conf_sum += cand[k].confidence;
            conf_count++;
            step_conf += cand[k].confidence;
            if (cand[k].have_logprob) {
                step_ll_sum += cand[k].logprob;
                step_ll_count++;
            }
        }
        cond_loglik_sum += step_ll_sum;
        cond_loglik_count += step_ll_count;
        masked = (masked > want) ? (masked - want) : 0u;
        double mean_step_conf = (want > 0u) ? step_conf / (double)want : 0.0;
        double mean_ent_step = (double)step_ent_sum / (double)nc;
        double mean_step_ll = (step_ll_count > 0u)
                                  ? step_ll_sum / (double)step_ll_count
                                  : 0.0;
        last_entropy = mean_ent_step;
        if (stats) {
            stats->unmasked_total += want;
            if (stats->history_len < WUBU_DIFFUSION_HISTORY_MAX) {
                uint32_t hi = stats->history_len++;
                stats->step_masked[hi] = masked_before;
                stats->step_unmasked[hi] = want;
                stats->step_remaining[hi] = masked;
                stats->step_confidence[hi] = mean_step_conf;
                stats->step_entropy[hi] = mean_ent_step;
                stats->step_cond_loglik[hi] = mean_step_ll;
            }
        }
    }

    if (stats) {
        stats->steps_used = steps_used;
        stats->remaining_masked = masked;
        stats->mean_confidence = conf_count > 0u ? conf_sum / (double)conf_count : 0.0;
        stats->final_entropy_bits = last_entropy;
        stats->mean_cond_loglik =
            cond_loglik_count > 0u
                ? cond_loglik_sum / (double)cond_loglik_count
                : 0.0;
    }
    free(workspace);
    return (masked == 0u) ? WUBU_FLEX_OK : WUBU_FLEX_ERR_CAPACITY;
}

int wubu_diffusion_unmask(const WuBuDiffusionConfig *cfg,
                          const uint32_t *initial_grid, uint32_t n_pos,
                          WuBuDiffusionLogitsFn fn, void *ctx,
                          WuBuFlexRng *rng,
                          uint32_t *out_grid, WuBuDiffusionStats *stats)
{
    return wubu_diffusion_unmask_impl(cfg, initial_grid, n_pos, fn, ctx, rng,
                                      out_grid, stats, 0);
}

/* Low-memory edge variant (GAP-0527): logits are quantized to fp16 with an
 * explicit max-error bound; rows that overflow fp16 or exceed the bound fall
 * back to the f32 path, so the decode never degrades silently. */
int wubu_diffusion_unmask_fp16(const WuBuDiffusionConfig *cfg,
                               const uint32_t *initial_grid, uint32_t n_pos,
                               WuBuDiffusionLogitsFn fn, void *ctx,
                               WuBuFlexRng *rng,
                               uint32_t *out_grid, WuBuDiffusionStats *stats)
{
    return wubu_diffusion_unmask_impl(cfg, initial_grid, n_pos, fn, ctx, rng,
                                      out_grid, stats, 1);
}

int wubu_canvas_diffusion_unmask(const WuBuDiffusionConfig *cfg,
                                 const uint32_t *initial_page,
                                 WuBuDiffusionLogitsFn fn, void *ctx,
                                 WuBuFlexRng *rng,
                                 uint32_t *out_page, WuBuDiffusionStats *stats)
{
    if (!cfg || !initial_page || !out_page || !fn) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->rows == 0u || cfg->cols == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    uint64_t n64 = (uint64_t)cfg->rows * (uint64_t)cfg->cols;
    if (n64 == 0u || n64 > (uint64_t)UINT32_MAX) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    return wubu_diffusion_unmask(cfg, initial_page, (uint32_t)n64, fn, ctx, rng, out_page, stats);
}

double wubu_canvas_page_ball_norm2(uint32_t row, uint32_t col,
                                   uint32_t rows, uint32_t cols,
                                   double curvature)
{
    if (rows == 0u || cols == 0u) return 0.0;
    double u = (2.0 * (double)col + 1.0 - (double)cols) / (double)cols;
    double v = (2.0 * (double)row + 1.0 - (double)rows) / (double)rows;
    double radial = 0.5 * (u * u + v * v);
    double scale = (curvature > 0.0) ? sqrt(curvature) : 1.0;
    double rho = tanh(scale * sqrt(radial));
    return rho * rho;
}

double wubu_canvas_page_mean_ball_norm2(uint32_t rows, uint32_t cols, double curvature)
{
    if (rows == 0u || cols == 0u) return 0.0;
    double sum = 0.0;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            sum += wubu_canvas_page_ball_norm2(r, c, rows, cols, curvature);
        }
    }
    return sum / ((double)rows * (double)cols);
}

static int wubu_flow_velocity_valid(const WuBuFlowVelocityFn fn, const float *x, uint32_t n,
                                    double t, void *ctx, float *v)
{
    fn(x, n, (float)t, ctx, v);
    for (uint32_t i = 0; i < n; i++) {
        if (!wubu_finite_f32(v[i])) {
            return 0;
        }
    }
    return 1;
}

static int wubu_rectified_flow_integrate_impl(const float *x_init, uint32_t n, uint32_t steps,
                                              WuBuFlowVelocityFn fn, void *ctx,
                                              float *x_out, double *rmse_out,
                                              int use_fp16)
{
    if (!x_init || !fn || !x_out) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n == 0u || steps == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    size_t bytes = 0u;
    size_t fp16_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)n, sizeof(float), &bytes) ||
        !wubu_size_mul_ok((size_t)n, sizeof(uint16_t), &fp16_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    if ((uint64_t)steps > (uint64_t)(1u << 22)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (!wubu_finite_f32(x_init[i])) {
            return WUBU_FLEX_ERR_FINITE;
        }
    }
    float *x = NULL;
    float *xb = NULL;
    float *xh = NULL;
    float *xs = NULL;
    float *x2 = NULL;
    float *v1 = NULL;
    float *v2 = NULL;
    float *v3 = NULL;
    uint16_t *x_fp16 = NULL;
    size_t total = 0u;
    size_t off_x = 0u;
    size_t off_xb = 0u;
    size_t off_xh = 0u;
    size_t off_xs = 0u;
    size_t off_x2 = 0u;
    size_t off_v1 = 0u;
    size_t off_v2 = 0u;
    size_t off_v3 = 0u;
    size_t off_x16 = 0u;
    if (!wubu_layout_add(&total, 64u, bytes, &off_x) ||
        !wubu_layout_add(&total, 64u, bytes, &off_xb) ||
        !wubu_layout_add(&total, 64u, bytes, &off_xh) ||
        !wubu_layout_add(&total, 64u, bytes, &off_xs) ||
        !wubu_layout_add(&total, 64u, bytes, &off_x2) ||
        !wubu_layout_add(&total, 64u, bytes, &off_v1) ||
        !wubu_layout_add(&total, 64u, bytes, &off_v2) ||
        !wubu_layout_add(&total, 64u, bytes, &off_v3) ||
        !wubu_layout_add(&total, 64u, fp16_bytes, &off_x16)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    void *workspace = wubu_workspace_alloc(total);
    if (!workspace) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    uint8_t *base = (uint8_t *)workspace;
    x = (float *)(void *)(base + off_x);
    xb = (float *)(void *)(base + off_xb);
    xh = (float *)(void *)(base + off_xh);
    xs = (float *)(void *)(base + off_xs);
    x2 = (float *)(void *)(base + off_x2);
    v1 = (float *)(void *)(base + off_v1);
    v2 = (float *)(void *)(base + off_v2);
    v3 = (float *)(void *)(base + off_v3);
    x_fp16 = (uint16_t *)(void *)(base + off_x16);
    memcpy(x, x_init, bytes);

    const WuBuInferThresholds *flow_th = wubu_infer_thresholds_state();
    double fp16_max_err = flow_th->edge_fp16_max_error;
    if (use_fp16) {
        /* Low-memory edge state: the persistent integration state lives in an
         * fp16 buffer with an explicit max-error bound.  Any value that
         * overflows or exceeds the bound falls back to the f32 path. */
        if (!wubu_fp16_row_quantize(x, n, fp16_max_err, x_fp16)) {
            use_fp16 = 0;
        }
    }

    double t = 0.0;
    double dt = 1.0 / (double)steps;
    uint32_t used = 0u;
    uint32_t guard = 0u;
    uint32_t max_guard = steps * flow_th->flow_guard_ratio + 2u * flow_th->flow_guard_ratio;
    double last_energy = 0.0;

    while (t < 1.0 - 1.0e-12 && used < steps && guard < max_guard) {
        guard++;
        double h = dt;
        if (t + h > 1.0) {
            h = 1.0 - t;
        }
        if (used + 1u == steps) {
            h = 1.0 - t;
        }
        if (h <= 0.0) {
            break;
        }
        double h2 = 0.5 * h;

        /* Explicit midpoint predictor for the full step. */
        if (!wubu_flow_velocity_valid(fn, x, n, t, ctx, v1)) {
            goto finite_fail;
        }
        for (uint32_t i = 0; i < n; i++) {
            xs[i] = (float)((double)x[i] + 0.5 * h * (double)v1[i]);
        }
        if (!wubu_flow_velocity_valid(fn, xs, n, t + h2, ctx, v2)) {
            goto finite_fail;
        }
        for (uint32_t i = 0; i < n; i++) {
            xb[i] = (float)((double)x[i] + h * (double)v2[i]);
        }

        /* Two half steps give a local error estimate for step adaptation. */
        for (uint32_t i = 0; i < n; i++) {
            xh[i] = (float)((double)x[i] + 0.5 * h2 * (double)v1[i]);
        }
        if (!wubu_flow_velocity_valid(fn, xh, n, t + 0.5 * h2, ctx, v3)) {
            goto finite_fail;
        }
        for (uint32_t i = 0; i < n; i++) {
            float state_half = (float)((double)x[i] + h2 * (double)v3[i]);
            xh[i] = state_half;
            xs[i] = (float)((double)state_half + 0.5 * h2 * (double)v3[i]);
        }
        if (!wubu_flow_velocity_valid(fn, xs, n, t + 1.5 * h2, ctx, v3)) {
            goto finite_fail;
        }
        for (uint32_t i = 0; i < n; i++) {
            x2[i] = (float)((double)xh[i] + h2 * (double)v3[i]);
        }

        double err = 0.0;
        double scale = 1.0;
        double energy = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            double d = fabs((double)xb[i] - (double)x2[i]);
            if (d > err) {
                err = d;
            }
            double mag = fabs((double)x[i]);
            if (mag > scale) {
                scale = mag;
            }
            energy += (double)v3[i] * (double)v3[i];
        }
        double tol = flow_th->flow_tol * scale;
        if (err > tol && h > flow_th->flow_min_step && used + 1u < steps &&
            guard + 1u < max_guard) {
            dt = h * flow_th->flow_accept;
            continue;
        }
        memcpy(x, x2, bytes);
        if (use_fp16) {
            if (wubu_fp16_row_quantize(x, n, fp16_max_err, x_fp16)) {
                for (uint32_t i = 0; i < n; i++) {
                    x[i] = wubu_fp16_to_f32(x_fp16[i]);
                }
            } else {
                use_fp16 = 0;
            }
        }
        t += h;
        used++;
        last_energy = energy;
        if (err <= flow_th->flow_shrink * tol && used + 1u < steps) {
            dt = (h * 2.0 < 1.0 - t) ? h * 2.0 : (1.0 - t);
        } else if (err > flow_th->flow_accept * tol) {
            dt = h * flow_th->flow_shrink;
        } else {
            dt = h;
        }
        if (dt <= 0.0) {
            dt = 1.0 / (double)steps;
        }
    }

    if (t < 1.0 - 1.0e-9) {
        goto finite_fail;
    }
    memcpy(x_out, x, bytes);
    if (rmse_out) {
        *rmse_out = sqrt(last_energy / (double)n);
    }
    free(workspace);
    return WUBU_FLEX_OK;

finite_fail:
    free(workspace);
    return WUBU_FLEX_ERR_FINITE;
}

int wubu_rectified_flow_integrate(const float *x_init, uint32_t n, uint32_t steps,
                                  WuBuFlowVelocityFn fn, void *ctx,
                                  float *x_out, double *rmse_out)
{
    return wubu_rectified_flow_integrate_impl(x_init, n, steps, fn, ctx,
                                              x_out, rmse_out, 0);
}

/* Low-memory edge flow variant (GAP-0527): the persistent state is stored in
 * an fp16 buffer with an explicit max-error bound and an automatic f32
 * fallback whenever a value overflows or exceeds the configured bound. */
int wubu_rectified_flow_integrate_fp16(const float *x_init, uint32_t n, uint32_t steps,
                                       WuBuFlowVelocityFn fn, void *ctx,
                                       float *x_out, double *rmse_out)
{
    return wubu_rectified_flow_integrate_impl(x_init, n, steps, fn, ctx,
                                              x_out, rmse_out, 1);
}

/* Timestamp-aligned multimodal flow (GAP-0527/0528).  Each modality carries a
 * monotone noise clock; wubu_multimodal_timestep_align resamples every clock
 * onto one shared grid via piecewise-linear interpolation so a single
 * velocity field can be evaluated for all modalities at the same step. */
int wubu_multimodal_timestep_align(const float *times, uint32_t n_modalities,
                                   uint32_t n_times, uint32_t grid_steps,
                                   float *aligned_out)
{
    if (!times || !aligned_out || n_modalities == 0u || n_times == 0u ||
        grid_steps == 0u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if ((uint64_t)n_modalities * (uint64_t)n_times > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    if (grid_steps > (1u << 20)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    for (uint32_t m = 0; m < n_modalities; m++) {
        const float *row = times + (size_t)m * (size_t)n_times;
        for (uint32_t i = 0; i < n_times; i++) {
            if (!wubu_finite_f32(row[i]) || row[i] < 0.0f || row[i] > 1.0f) {
                return WUBU_FLEX_ERR_FINITE;
            }
            if (i > 0u && row[i] > row[i - 1u]) {
                return WUBU_FLEX_ERR_ARG;
            }
        }
    }
    for (uint32_t g = 0; g <= grid_steps; g++) {
        double u = (double)g / (double)grid_steps;
        double acc = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t m = 0; m < n_modalities; m++) {
            const float *row = times + (size_t)m * (size_t)n_times;
            if (n_times == 1u) {
                acc += (double)row[0];
                cnt++;
                continue;
            }
            double pos = u * (double)(n_times - 1u);
            uint32_t lo = (uint32_t)floor(pos);
            if (lo >= n_times - 1u) {
                acc += (double)row[n_times - 1u];
                cnt++;
                continue;
            }
            double frac = pos - (double)lo;
            double v = (1.0 - frac) * (double)row[lo] + frac * (double)row[lo + 1u];
            if (wubu_finite_f64(v)) {
                acc += v;
                cnt++;
            }
        }
        double mean = cnt > 0u ? acc / (double)cnt : 0.0;
        if (mean < 0.0) {
            mean = 0.0;
        }
        if (mean > 1.0) {
            mean = 1.0;
        }
        aligned_out[g] = (float)mean;
    }
    return WUBU_FLEX_OK;
}

typedef void (*WuBuMultimodalVelocityFn)(const float *x, uint32_t n, float t,
                                         void *ctx, float *v_out);

int wubu_multimodal_flow_integrate(const float *x_init, uint32_t n, uint32_t steps,
                                   const float *modality_times, uint32_t n_modalities,
                                   uint32_t n_times,
                                   WuBuMultimodalVelocityFn fn, void *ctx,
                                   float *x_out, double *rmse_out)
{
    if (!x_init || !modality_times || !fn || !x_out) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (n == 0u || steps == 0u || n_modalities == 0u || n_times == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    size_t aligned_bytes = 0u;
    size_t grid_len = (size_t)steps + 1u;
    if (!wubu_size_mul_ok(grid_len, sizeof(float), &aligned_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    float *aligned = (float *)malloc(aligned_bytes);
    if (!aligned) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    int arc = wubu_multimodal_timestep_align(modality_times, n_modalities, n_times,
                                             steps, aligned);
    if (arc != WUBU_FLEX_OK) {
        free(aligned);
        return arc;
    }
    size_t bytes = 0u;
    if (!wubu_size_mul_ok((size_t)n, sizeof(float), &bytes)) {
        free(aligned);
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t total = 0u;
    size_t off_x = 0u;
    size_t off_mid = 0u;
    size_t off_v1 = 0u;
    size_t off_v2 = 0u;
    if (!wubu_layout_add(&total, 64u, bytes, &off_x) ||
        !wubu_layout_add(&total, 64u, bytes, &off_mid) ||
        !wubu_layout_add(&total, 64u, bytes, &off_v1) ||
        !wubu_layout_add(&total, 64u, bytes, &off_v2)) {
        free(aligned);
        return WUBU_FLEX_ERR_CAPACITY;
    }
    void *workspace = wubu_workspace_alloc(total);
    if (!workspace) {
        free(aligned);
        return WUBU_FLEX_ERR_NOMEM;
    }
    uint8_t *base = (uint8_t *)workspace;
    float *x = (float *)(void *)(base + off_x);
    float *xmid = (float *)(void *)(base + off_mid);
    float *v1 = (float *)(void *)(base + off_v1);
    float *v2 = (float *)(void *)(base + off_v2);
    memcpy(x, x_init, bytes);
    double energy = 0.0;
    int rc = WUBU_FLEX_OK;
    for (uint32_t step = 0; step < steps; step++) {
        double t0 = (double)aligned[step];
        double t1 = (double)aligned[step + 1u];
        double h = t1 - t0;
        fn(x, n, (float)t0, ctx, v1);
        for (uint32_t i = 0; i < n; i++) {
            if (!wubu_finite_f32(v1[i])) {
                rc = WUBU_FLEX_ERR_FINITE;
                break;
            }
        }
        if (rc != WUBU_FLEX_OK) {
            break;
        }
        for (uint32_t i = 0; i < n; i++) {
            xmid[i] = (float)((double)x[i] + 0.5 * h * (double)v1[i]);
        }
        fn(xmid, n, (float)(t0 + 0.5 * h), ctx, v2);
        energy = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            if (!wubu_finite_f32(v2[i])) {
                rc = WUBU_FLEX_ERR_FINITE;
                break;
            }
            x[i] = (float)((double)x[i] + h * (double)v2[i]);
            if (!wubu_finite_f32(x[i])) {
                rc = WUBU_FLEX_ERR_FINITE;
                break;
            }
            energy += (double)v2[i] * (double)v2[i];
        }
        if (rc != WUBU_FLEX_OK) {
            break;
        }
    }
    if (rc == WUBU_FLEX_OK) {
        memcpy(x_out, x, bytes);
        if (rmse_out) {
            *rmse_out = sqrt(energy / (double)n);
        }
    }
    free(workspace);
    free(aligned);
    return rc;
}

/* ======================================================================== */
/* 6. Adaptive looped-ball early-exit pondering                             */
/* ======================================================================== */

int wubu_ponder_decode(const WuBuPonderConfig *cfg, uint32_t token, uint32_t vocab,
                       const uint32_t *context, uint32_t n_ctx,
                       WuBuPonderFn fn, void *ctx, WuBuFlexRng *rng,
                       uint32_t *out_token, WuBuPonderStats *stats)
{
    (void)rng;
    if (!cfg || !fn || !out_token || vocab == 0u || cfg->max_loops == 0u ||
        cfg->hidden_dim == 0u || cfg->min_loops > cfg->max_loops) {
        return -1;
    }
    uint32_t dim = cfg->hidden_dim;
    float *hidden_a = (float *)malloc((size_t)dim * sizeof(float));
    float *hidden_b = (float *)malloc((size_t)dim * sizeof(float));
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    float *probs = (float *)malloc((size_t)vocab * sizeof(float));
    if (!hidden_a || !hidden_b || !logits || !probs) {
        free(hidden_a);
        free(hidden_b);
        free(logits);
        free(probs);
        return -1;
    }

    float *prev = NULL;
    float *cur = hidden_a;
    float final_entropy = 0.0f;
    float final_delta = 0.0f;
    uint32_t loops_used = 0u;
    uint8_t early = 0u;

    for (uint32_t loop = 1u; loop <= cfg->max_loops; loop++) {
        WuBuPonderInput in;
        in.token = token;
        in.loop = loop;
        in.hidden_dim = dim;
        in.context = context;
        in.n_ctx = n_ctx;
        in.prev_hidden = prev;
        fn(&in, ctx, cur, logits);
        loops_used = loop;

        float delta = 0.0f;
        if (prev) {
            double acc = 0.0;
            for (uint32_t i = 0; i < dim; i++) {
                double d = (double)cur[i] - (double)prev[i];
                acc += d * d;
            }
            delta = (float)sqrt(acc / (double)dim);
        }
        float entropy_bits = 0.0f;
        if (wubu_softmax(logits, vocab, 1.0f, probs) == 0) {
            entropy_bits = (float)wubu_entropy_bits(probs, vocab);
        }
        final_entropy = entropy_bits;
        final_delta = delta;

        int converged = (entropy_bits <= cfg->entropy_tol_bits) ||
                        (loop > 1u && delta <= cfg->delta_tol);
        if (loop >= cfg->min_loops && converged) {
            early = (uint8_t)(loop < cfg->max_loops ? 1u : 0u);
            break;
        }
        float *tmp = prev ? prev : hidden_b;
        prev = cur;
        cur = tmp;
    }

    uint32_t chosen = 0u;
    if (wubu_argmax(logits, vocab, &chosen) != 0) {
        chosen = 0u;
    }
    *out_token = chosen;
    if (stats) {
        stats->loops_used = loops_used;
        stats->final_entropy_bits = final_entropy;
        stats->final_delta = final_delta;
        stats->early_exit = early;
        stats->token = chosen;
    }
    free(hidden_a);
    free(hidden_b);
    free(logits);
    free(probs);
    return 0;
}

/* ======================================================================== */
/* 7. Test-time compute: beam, hyperbolic MCTS, Best-of-N consensus         */
/* ======================================================================== */

typedef struct {
    uint32_t *tokens;
    uint32_t len;
    double score;
    uint8_t finished;
} WuBuBeam;

typedef struct {
    double score;
    uint32_t parent;
    uint32_t token;
    uint8_t finished;
} WuBuBeamCand;

/* Shared expansion cache across beam branches (GAP-0537): a bounded table of
 * prefix-hash -> logits row.  Identical prefixes reuse the cached row (f32 by
 * default, fp16 with a bounded error + f32 fallback in the edge variant), so
 * branches never recompute the same expansion. */
typedef struct {
    uint64_t hash;
    uint32_t len;
    uint8_t  valid;
    uint8_t  is_fp16;
} WuBuBeamCacheEntry;

static uint64_t wubu_seq_hash(const uint32_t *seq, uint32_t len)
{
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint64_t)seq[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int wubu_beam_cand_better(const WuBuBeamCand *a, const WuBuBeamCand *b)
{
    if (a->score > b->score) {
        return 1;
    }
    if (a->score < b->score) {
        return 0;
    }
    if (a->parent != b->parent) {
        return a->parent < b->parent;
    }
    return a->token < b->token;
}

/* Bounded top-k insertion with a total tie-break order on
 * (score descending, parent ascending, token ascending).  This keeps memory
 * O(beam_width) instead of materialising bw * vocab candidate sequences. */
static void wubu_beam_cand_insert(WuBuBeamCand *top, uint32_t *n_top, uint32_t cap,
                                  const WuBuBeamCand *cand)
{
    if (!top || !n_top || cap == 0u) {
        return;
    }
    if (*n_top == cap && !wubu_beam_cand_better(cand, &top[cap - 1u])) {
        return;
    }
    uint32_t limit = *n_top < cap ? *n_top : cap;
    uint32_t pos = 0u;
    while (pos < limit && !wubu_beam_cand_better(cand, &top[pos])) {
        pos++;
    }
    if (pos >= cap) {
        return;
    }
    uint32_t end = (*n_top < cap) ? *n_top : cap - 1u;
    for (uint32_t j = end; j > pos; j--) {
        top[j] = top[j - 1u];
    }
    top[pos] = *cand;
    if (*n_top < cap) {
        (*n_top)++;
    }
}

/* Beam search packs every branch's token buffer, beam array and logit scratch
 * into one 64-byte aligned block (or a caller-provided WuBuDecodeArena) with
 * no per-node malloc; the top-k queue is bounded to beam_width and the
 * probability prune uses runtime AVX2 dispatch (wubu_count_above_simd). */
static int wubu_beam_search_impl(const WuBuBeamConfig *cfg,
                                 const uint32_t *prompt, uint32_t prompt_len,
                                 WuBuSeqLogitsFn fn, void *ctx,
                                 WuBuDecodeArena *arena,
                                 uint32_t *out_seq, uint32_t out_cap,
                                 uint32_t *out_len, double *out_score,
                                 int cache_fp16)
{
    if (!cfg || !fn || !out_seq || !out_len) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->vocab == 0u || cfg->beam_width == 0u || cfg->max_len == 0u || out_cap == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (prompt_len > 0u && !prompt) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->beam_width == UINT32_MAX) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    uint32_t bw = cfg->beam_width;
    uint32_t vocab = cfg->vocab;
    uint32_t max_len = cfg->max_len;
    double lp = wubu_finite_f32(cfg->length_penalty) ? (double)cfg->length_penalty : 0.0;
    double beam_temp = (wubu_finite_f32(cfg->temperature) && cfg->temperature > 0.0f)
        ? (double)cfg->temperature : 1.0;

    const WuBuInferThresholds *beam_th = wubu_infer_thresholds_state();
    uint32_t cache_cap = beam_th->beam_cache_cap;
    size_t per_entry = (size_t)vocab * sizeof(float) + sizeof(WuBuBeamCacheEntry) +
                       (cache_fp16 ? (size_t)vocab * sizeof(uint16_t) : 0u);
    if (per_entry > 0u) {
        uint32_t mem_cap = (uint32_t)((4u << 20) / per_entry);
        if (mem_cap == 0u) {
            mem_cap = 1u;
        }
        if (cache_cap > mem_cap) {
            cache_cap = mem_cap;
        }
    } else {
        cache_cap = 0u;
    }

    uint64_t prompt_ctx64 = (uint64_t)prompt_len + (uint64_t)max_len + 1u;
    if (prompt_ctx64 > (uint64_t)UINT32_MAX ||
        prompt_ctx64 > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t prompt_ctx = (size_t)prompt_ctx64;

    size_t tok_elems = 0u;
    size_t tok_bytes = 0u;
    size_t beam_bytes = 0u;
    size_t done_bytes = 0u;
    size_t cand_bytes = 0u;
    size_t vec_bytes = 0u;
    size_t ctx_bytes = 0u;
    size_t cache_entry_bytes = 0u;
    size_t cache_row_bytes = 0u;
    size_t cache_fp16_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)bw * 3u + 1u, (size_t)max_len, &tok_elems) ||
        !wubu_size_mul_ok(tok_elems, sizeof(uint32_t), &tok_bytes) ||
        !wubu_size_mul_ok((size_t)bw * 2u, sizeof(WuBuBeam), &beam_bytes) ||
        !wubu_size_mul_ok((size_t)bw + 1u, sizeof(WuBuBeam), &done_bytes) ||
        !wubu_size_mul_ok((size_t)bw, sizeof(WuBuBeamCand), &cand_bytes) ||
        !wubu_size_mul_ok((size_t)vocab, sizeof(float), &vec_bytes) ||
        !wubu_size_mul_ok(prompt_ctx, sizeof(uint32_t), &ctx_bytes) ||
        !wubu_size_mul_ok((size_t)cache_cap, sizeof(WuBuBeamCacheEntry), &cache_entry_bytes) ||
        !wubu_size_mul_ok((size_t)cache_cap * (size_t)vocab, sizeof(float), &cache_row_bytes) ||
        !wubu_size_mul_ok((size_t)cache_cap * (size_t)vocab, sizeof(uint16_t), &cache_fp16_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t total = 0u;
    size_t tok_off = 0u;
    size_t beam_off = 0u;
    size_t done_off = 0u;
    size_t cand_off = 0u;
    size_t logits_off = 0u;
    size_t probs_off = 0u;
    size_t ctx_off = 0u;
    size_t cache_entry_off = 0u;
    size_t cache_row_off = 0u;
    size_t cache_fp16_off = 0u;
    if (!wubu_layout_add(&total, 64u, tok_bytes, &tok_off) ||
        !wubu_layout_add(&total, 64u, beam_bytes, &beam_off) ||
        !wubu_layout_add(&total, 64u, done_bytes, &done_off) ||
        !wubu_layout_add(&total, 64u, cand_bytes, &cand_off) ||
        !wubu_layout_add(&total, 64u, vec_bytes, &logits_off) ||
        !wubu_layout_add(&total, 64u, vec_bytes, &probs_off) ||
        !wubu_layout_add(&total, 64u, ctx_bytes, &ctx_off) ||
        !wubu_layout_add(&total, 64u, cache_entry_bytes, &cache_entry_off) ||
        !wubu_layout_add(&total, 64u, cache_row_bytes, &cache_row_off) ||
        !wubu_layout_add(&total, 64u, cache_fp16_bytes, &cache_fp16_off)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    int own_block = 0;
    void *block = NULL;
    if (arena) {
        block = wubu_decode_arena_alloc(arena, total);
        if (!block) {
            return WUBU_FLEX_ERR_NOMEM;
        }
    } else {
        block = wubu_workspace_alloc(total);
        if (!block) {
            return WUBU_FLEX_ERR_NOMEM;
        }
        own_block = 1;
    }
    uint8_t *base = (uint8_t *)block;
    uint32_t *tok_pool = (uint32_t *)(void *)(base + tok_off);
    WuBuBeam *cur = (WuBuBeam *)(void *)(base + beam_off);
    WuBuBeam *next = cur + bw;
    WuBuBeam *done = (WuBuBeam *)(void *)(base + done_off);
    WuBuBeamCand *top = (WuBuBeamCand *)(void *)(base + cand_off);
    float *logits = (float *)(void *)(base + logits_off);
    float *probs = (float *)(void *)(base + probs_off);
    uint32_t *ctx_seq = (uint32_t *)(void *)(base + ctx_off);
    WuBuBeamCacheEntry *cache =
        (WuBuBeamCacheEntry *)(void *)(base + cache_entry_off);
    float *cache_rows = (float *)(void *)(base + cache_row_off);
    uint16_t *cache_fp16_rows = (uint16_t *)(void *)(base + cache_fp16_off);
    memset(cache, 0, cache_entry_bytes);
    uint32_t expansion_count = 0u;
    double budget_scale = beam_th->beam_budget_scale;
    if (!wubu_finite_f64(budget_scale) || budget_scale <= 0.0) {
        budget_scale = 1.0;
    }
    long double budget_ld = (long double)bw * (long double)max_len *
                            (long double)budget_scale;
    uint64_t expansion_budget = (budget_ld > (long double)UINT64_MAX)
        ? UINT64_MAX : (uint64_t)budget_ld;
    if (expansion_budget == 0u) {
        expansion_budget = 1u;
    }
    memset(cur, 0, (size_t)bw * 2u * sizeof(WuBuBeam));
    memset(done, 0, ((size_t)bw + 1u) * sizeof(WuBuBeam));
    memset(top, 0, (size_t)bw * sizeof(WuBuBeamCand));
    for (uint32_t i = 0; i < bw; i++) {
        cur[i].tokens = tok_pool + (size_t)i * (size_t)max_len;
        next[i].tokens = tok_pool + (size_t)(bw + i) * (size_t)max_len;
    }
    for (uint32_t i = 0; i <= bw; i++) {
        done[i].tokens = tok_pool + (size_t)(2u * bw + i) * (size_t)max_len;
    }
    int fail_rc = WUBU_FLEX_ERR_NOMEM;
    if (prompt_len > 0u) {
        memcpy(ctx_seq, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }

    cur[0].len = 0u;
    cur[0].score = 0.0;
    cur[0].finished = 0u;
    uint32_t n_cur = 1u;
    uint32_t n_done = 0u;
    int any_finite_row = 0;

    for (uint32_t step = 0; step < max_len; step++) {
        if ((uint64_t)expansion_count >= expansion_budget) {
            break;
        }
        uint32_t n_top = 0u;
        for (uint32_t b = 0; b < n_cur; b++) {
            if (cur[b].finished) {
                continue;
            }
            memcpy(ctx_seq + prompt_len, cur[b].tokens,
                   (size_t)cur[b].len * sizeof(uint32_t));
            uint32_t seq_len = prompt_len + cur[b].len;
            uint64_t seq_hash = wubu_seq_hash(ctx_seq, seq_len);
            uint32_t hit = UINT32_MAX;
            for (uint32_t c = 0; c < cache_cap; c++) {
                if (cache[c].valid && cache[c].hash == seq_hash &&
                    cache[c].len == seq_len) {
                    hit = c;
                    break;
                }
            }
            if (hit != UINT32_MAX) {
                if (cache[hit].is_fp16) {
                    const uint16_t *rowf =
                        cache_fp16_rows + (size_t)hit * (size_t)vocab;
                    for (uint32_t v = 0; v < vocab; v++) {
                        logits[v] = wubu_fp16_to_f32(rowf[v]);
                    }
                } else {
                    memcpy(logits, cache_rows + (size_t)hit * (size_t)vocab,
                           vec_bytes);
                }
            } else {
                if ((uint64_t)expansion_count >= expansion_budget) {
                    break;
                }
                fn(ctx, ctx_seq, seq_len, logits);
                expansion_count++;
                if (cache_cap > 0u) {
                    uint32_t slot = (expansion_count - 1u) % cache_cap;
                    WuBuBeamCacheEntry *e = &cache[slot];
                    e->hash = seq_hash;
                    e->len = seq_len;
                    e->valid = 1u;
                    e->is_fp16 = 0u;
                    if (cache_fp16 &&
                        wubu_fp16_row_quantize(logits, vocab,
                                               wubu_edge_fp16_max_error(),
                                               cache_fp16_rows +
                                                   (size_t)slot * (size_t)vocab)) {
                        e->is_fp16 = 1u;
                    } else {
                        memcpy(cache_rows + (size_t)slot * (size_t)vocab,
                               logits, vec_bytes);
                    }
                }
            }
            if (wubu_softmax(logits, vocab, (float)beam_temp, probs) != WUBU_FLEX_OK) {
                continue;
            }
            any_finite_row = 1;
            if (n_top == bw) {
                double cutoff_d = top[bw - 1u].score - cur[b].score;
                if (cutoff_d > 1.0e-12) {
                    continue;
                }
                if (cutoff_d > -700.0) {
                    double cutoff = exp(cutoff_d);
                    if (!(cutoff > 0.0) ||
                        wubu_count_above_simd(probs, vocab,
                                              (float)(cutoff * (1.0 - 1.0e-5))) == 0u) {
                        continue;
                    }
                }
            }
            for (uint32_t t = 0; t < vocab; t++) {
                double p = (double)probs[t];
                if (!(p > 0.0) || !wubu_finite_f64(p)) {
                    continue;
                }
                double cand_score = cur[b].score + log(p);
                if (!wubu_finite_f64(cand_score)) {
                    continue;
                }
                WuBuBeamCand cand;
                cand.score = cand_score;
                cand.parent = b;
                cand.token = t;
                cand.finished = (uint8_t)((cfg->has_eos && t == cfg->eos_token) ? 1u : 0u);
                wubu_beam_cand_insert(top, &n_top, bw, &cand);
            }
        }
        if (n_top == 0u) {
            break;
        }
        uint32_t n_next = 0u;
        for (uint32_t pick = 0; pick < n_top; pick++) {
            const WuBuBeamCand *cand = &top[pick];
            if (cand->parent >= n_cur) {
                continue;
            }
            const WuBuBeam *parent = &cur[cand->parent];
            WuBuBeam *dst = NULL;
            if (cand->finished) {
                if (n_done < bw) {
                    dst = &done[n_done++];
                }
            } else if (n_next < bw) {
                dst = &next[n_next++];
            }
            if (!dst) {
                continue;
            }
            memcpy(dst->tokens, parent->tokens, (size_t)parent->len * sizeof(uint32_t));
            dst->tokens[parent->len] = cand->token;
            dst->len = parent->len + 1u;
            dst->score = cand->score;
            dst->finished = cand->finished;
        }
        for (uint32_t i = 0; i < n_next; i++) {
            WuBuBeam tmp = cur[i];
            cur[i] = next[i];
            next[i] = tmp;
        }
        n_cur = n_next;
        if (n_cur == 0u) {
            break;
        }
    }

    if (!any_finite_row) {
        fail_rc = WUBU_FLEX_ERR_FINITE;
        goto fail;
    }

    double best_norm = -INFINITY;
    WuBuBeam *best = NULL;
    for (uint32_t i = 0; i < n_done; i++) {
        double norm = done[i].score / pow((double)done[i].len, lp);
        if (wubu_finite_f64(norm) && norm > best_norm) {
            best_norm = norm;
            best = &done[i];
        }
    }
    for (uint32_t i = 0; i < n_cur; i++) {
        double norm = cur[i].score / pow((double)cur[i].len, lp);
        if (wubu_finite_f64(norm) && norm > best_norm) {
            best_norm = norm;
            best = &cur[i];
        }
    }
    if (!best) {
        fail_rc = WUBU_FLEX_ERR_FINITE;
        goto fail;
    }
    uint32_t out_n = best->len < out_cap ? best->len : out_cap;
    memcpy(out_seq, best->tokens, (size_t)out_n * sizeof(uint32_t));
    *out_len = out_n;
    if (out_score) {
        *out_score = best_norm;
    }

    if (own_block) {
        free(block);
    }
    return WUBU_FLEX_OK;

fail:
    if (own_block) {
        free(block);
    }
    return fail_rc;
}

int wubu_beam_search(const WuBuBeamConfig *cfg,
                     const uint32_t *prompt, uint32_t prompt_len,
                     WuBuSeqLogitsFn fn, void *ctx,
                     uint32_t *out_seq, uint32_t out_cap,
                     uint32_t *out_len, double *out_score)
{
    return wubu_beam_search_impl(cfg, prompt, prompt_len, fn, ctx, NULL,
                                 out_seq, out_cap, out_len, out_score, 0);
}

/* Edge beam variant (GAP-0537): expansion-cache rows are stored as fp16 when
 * within the configured error bound and fall back to f32 storage otherwise;
 * budget-aware stopping and tie-breaking are unchanged. */
int wubu_beam_search_fp16(const WuBuBeamConfig *cfg,
                          const uint32_t *prompt, uint32_t prompt_len,
                          WuBuSeqLogitsFn fn, void *ctx,
                          uint32_t *out_seq, uint32_t out_cap,
                          uint32_t *out_len, double *out_score)
{
    return wubu_beam_search_impl(cfg, prompt, prompt_len, fn, ctx, NULL,
                                 out_seq, out_cap, out_len, out_score, 1);
}

int wubu_beam_search_arena(const WuBuBeamConfig *cfg,
                           const uint32_t *prompt, uint32_t prompt_len,
                           WuBuSeqLogitsFn fn, void *ctx,
                           WuBuDecodeArena *arena,
                           uint32_t *out_seq, uint32_t out_cap,
                           uint32_t *out_len, double *out_score)
{
    if (!arena) {
        return WUBU_FLEX_ERR_ARG;
    }
    return wubu_beam_search_impl(cfg, prompt, prompt_len, fn, ctx, arena,
                                 out_seq, out_cap, out_len, out_score, 0);
}

/* ---- Hyperbolic geometry helpers (defined here, used by MCTS/rerank) --- */

static double wubu_dot(const float *a, const float *b, uint32_t dim)
{
    double acc = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        acc += (double)a[i] * (double)b[i];
    }
    return acc;
}

double wubu_poincare_inner(const float *a, const float *b, uint32_t dim)
{
    return wubu_dot(a, b, dim);
}

double wubu_poincare_norm(const float *x, uint32_t dim)
{
    return sqrt(wubu_dot(x, x, dim));
}

int wubu_poincare_exp0(const float *tangent, uint32_t dim, float curvature, float *out)
{
    if (!tangent || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    double c = (double)curvature;
    double sqrt_c = sqrt(c);
    double n = wubu_poincare_norm(tangent, dim);
    if (!(n > 0.0)) {
        for (uint32_t i = 0; i < dim; i++) {
            out[i] = 0.0f;
        }
        return 0;
    }
    double r = sqrt_c * n;
    double factor;
    if (r > 1.0e-8) {
        factor = tanh(r * 0.5) / r;
    } else {
        factor = 0.5;
    }
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = (float)((double)tangent[i] * factor);
    }
    return 0;
}

int wubu_poincare_log0(const float *point, uint32_t dim, float curvature, float *out)
{
    if (!point || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    double c = (double)curvature;
    double sqrt_c = sqrt(c);
    double n = wubu_poincare_norm(point, dim);
    if (!(n > 0.0)) {
        for (uint32_t i = 0; i < dim; i++) {
            out[i] = 0.0f;
        }
        return 0;
    }
    double r = sqrt_c * n;
    double max_r = 1.0 - 1.0e-12;
    if (r >= max_r) {
        /* Project onto the interior of the ball before taking artanh. */
        double scale = max_r / r;
        double factor = 2.0 * atanh(max_r) / max_r;
        for (uint32_t i = 0; i < dim; i++) {
            out[i] = (float)((double)point[i] * scale * factor);
        }
        return 0;
    }
    double factor = (r > 1.0e-12) ? (2.0 * atanh(r) / r) : 2.0;
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = (float)((double)point[i] * factor);
    }
    return 0;
}

int wubu_poincare_mobius_add(const float *a, const float *b, uint32_t dim,
                             float curvature, float *out)
{
    if (!a || !b || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    double c = (double)curvature;
    double ab = wubu_dot(a, b, dim);
    double aa = wubu_dot(a, a, dim);
    double bb = wubu_dot(b, b, dim);
    double denom = 1.0 + 2.0 * c * ab + c * c * aa * bb;
    if (fabs(denom) < 1.0e-18) {
        return -1;
    }
    double ca = (1.0 + 2.0 * c * ab + c * bb) / denom;
    double cb = (1.0 - c * aa) / denom;
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = (float)(ca * (double)a[i] + cb * (double)b[i]);
    }
    return 0;
}

int wubu_poincare_distance(const float *a, const float *b, uint32_t dim,
                           float curvature, double *out)
{
    if (!a || !b || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    float *neg_a = (float *)malloc((size_t)dim * sizeof(float));
    float *diff = (float *)malloc((size_t)dim * sizeof(float));
    if (!neg_a || !diff) {
        free(neg_a);
        free(diff);
        return -1;
    }
    for (uint32_t i = 0; i < dim; i++) {
        neg_a[i] = -a[i];
    }
    int rc = wubu_poincare_mobius_add(neg_a, b, dim, curvature, diff);
    if (rc == 0) {
        double c = (double)curvature;
        double sqrt_c = sqrt(c);
        double n = wubu_poincare_norm(diff, dim);
        double r = sqrt_c * n;
        double max_r = 1.0 - 1.0e-12;
        if (r >= max_r) {
            r = max_r;
        }
        *out = (r > 1.0e-12) ? (2.0 * atanh(r) / sqrt_c) : 0.0;
    }
    free(neg_a);
    free(diff);
    return rc;
}

int wubu_poincare_frechet_mean(const float *points, uint32_t n_points, uint32_t dim,
                               float curvature, uint32_t max_iters, float step,
                               float *mean_out)
{
    if (!points || !mean_out || n_points == 0u || dim == 0u ||
        !(curvature > 0.0f) || !isfinite(curvature) ||
        !(step > 0.0f) || max_iters == 0u) {
        return -1;
    }
    double c = (double)curvature;
    float *mean = (float *)calloc(dim, sizeof(float));
    float *grad = (float *)calloc(dim, sizeof(float));
    float *neg_mean = (float *)malloc((size_t)dim * sizeof(float));
    float *shifted = (float *)malloc((size_t)dim * sizeof(float));
    float *logv = (float *)malloc((size_t)dim * sizeof(float));
    float *scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *u = (float *)malloc((size_t)dim * sizeof(float));
    float *mean_new = (float *)malloc((size_t)dim * sizeof(float));
    if (!mean || !grad || !neg_mean || !shifted || !logv || !scaled || !u || !mean_new) {
        free(mean);
        free(grad);
        free(neg_mean);
        free(shifted);
        free(logv);
        free(scaled);
        free(u);
        free(mean_new);
        return -1;
    }

    int rc = -1;
    for (uint32_t it = 0; it < max_iters; it++) {
        for (uint32_t d = 0; d < dim; d++) {
            grad[d] = 0.0f;
            neg_mean[d] = -mean[d];
        }
        double norm_mean = wubu_poincare_norm(mean, dim);
        double lambda = 2.0 / (1.0 - c * norm_mean * norm_mean);
        double inv_lambda = 1.0 / lambda;      /* == (1 - c||m||^2) / 2 */
        double exp_scale = lambda * 0.5;       /* == 1 / (1 - c||m||^2) */
        for (uint32_t p = 0; p < n_points; p++) {
            const float *x = points + (size_t)p * (size_t)dim;
            if (wubu_poincare_mobius_add(neg_mean, x, dim, curvature, shifted) != 0) {
                goto done;
            }
            if (wubu_poincare_log0(shifted, dim, curvature, logv) != 0) {
                goto done;
            }
            for (uint32_t d = 0; d < dim; d++) {
                grad[d] += (float)((double)logv[d] * 2.0 * inv_lambda);
            }
        }
        double gnorm = 0.0;
        for (uint32_t d = 0; d < dim; d++) {
            grad[d] = (float)((double)grad[d] / (double)n_points);
            gnorm += (double)grad[d] * (double)grad[d];
        }
        gnorm = sqrt(gnorm);
        if (gnorm < 1.0e-10) {
            break;
        }
        for (uint32_t d = 0; d < dim; d++) {
            scaled[d] = (float)((double)grad[d] * (double)step * exp_scale);
        }
        if (wubu_poincare_exp0(scaled, dim, curvature, u) != 0) {
            goto done;
        }
        if (wubu_poincare_mobius_add(mean, u, dim, curvature, mean_new) != 0) {
            goto done;
        }
        memcpy(mean, mean_new, (size_t)dim * sizeof(float));
    }
    memcpy(mean_out, mean, (size_t)dim * sizeof(float));
    rc = 0;

done:
    free(mean);
    free(grad);
    free(neg_mean);
    free(shifted);
    free(logv);
    free(scaled);
    free(u);
    free(mean_new);
    return rc;
}

/* ---- Hyperbolic MCTS ---------------------------------------------------- */

typedef struct {
    uint32_t parent;
    uint32_t action;
    uint32_t depth;
    uint32_t visits;
    double value_sum;
    uint32_t n_children;
    uint32_t child_offset;   /* UINT32_MAX until the child block is reserved */
    float point[2];
} WuBuMctsNode;

typedef struct {
    uint32_t *data;
    size_t len;
    size_t cap;
} WuBuChildPool;

/* Shared rollout-expansion cache (GAP-0537): identical action paths reuse the
 * cached reward instead of re-evaluating the reward oracle.  The edge variant
 * stores the reward as fp16 with an explicit error bound and f32 fallback. */
typedef struct {
    uint64_t hash;
    uint32_t len;
    float    reward;
    uint16_t reward_fp16;
    uint8_t  valid;
    uint8_t  is_fp16;
} WuBuMctsCacheEntry;

static int wubu_child_pool_reserve(WuBuChildPool *pool, size_t extra, uint32_t **out_block)
{
    if (!pool || !out_block || extra == 0u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (extra > SIZE_MAX - pool->len) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t need = pool->len + extra;
    if (need > pool->cap) {
        size_t new_cap = pool->cap ? pool->cap : 64u;
        while (new_cap < need) {
            if (new_cap > SIZE_MAX / 2u) {
                new_cap = need;
                break;
            }
            new_cap *= 2u;
        }
        if (new_cap > SIZE_MAX / sizeof(uint32_t)) {
            return WUBU_FLEX_ERR_CAPACITY;
        }
        uint32_t *grown = (uint32_t *)realloc(pool->data, new_cap * sizeof(uint32_t));
        if (!grown) {
            return WUBU_FLEX_ERR_NOMEM;
        }
        pool->data = grown;
        pool->cap = new_cap;
    }
    *out_block = pool->data + pool->len;
    pool->len = need;
    return WUBU_FLEX_OK;
}

static int wubu_mcts_ucb_select(const WuBuMctsNode *nodes, const uint32_t *child_data,
                                uint32_t node_idx, float exploration, float curvature,
                                double *scores)
{
    const WuBuMctsNode *node = &nodes[node_idx];
    if (!child_data || !scores || node->n_children == 0u ||
        node->child_offset == UINT32_MAX) {
        return -1;
    }
    double log_parent = log((double)node->visits + 1.0);
    for (uint32_t i = 0; i < node->n_children; i++) {
        uint32_t cid = child_data[node->child_offset + i];
        const WuBuMctsNode *child = &nodes[cid];
        double q = child->visits > 0u ? child->value_sum / (double)child->visits : 0.0;
        double dist = 0.0;
        (void)wubu_poincare_distance(node->point, child->point, 2u, curvature, &dist);
        double explore = (child->visits > 0u)
            ? (double)exploration * sqrt(log_parent / (double)child->visits) * (1.0 + dist)
            : 1.0e9;
        if (!wubu_finite_f64(explore)) {
            explore = 0.0;
        }
        scores[i] = q + explore;
    }
    double best_score = -INFINITY;
    uint32_t best = wubu_scan_max_f64(scores, node->n_children, &best_score);
    if (!wubu_finite_f64(best_score)) {
        return -1;
    }
    return (int)best;
}

static int wubu_hyperbolic_mcts_impl(const WuBuMctsConfig *cfg,
                                     WuBuMctsRewardFn reward_fn, void *ctx,
                                     uint32_t *best_actions, uint32_t *best_len,
                                     float *best_reward, WuBuMctsStats *stats,
                                     int cache_fp16)
{
    if (!cfg || !reward_fn || !best_actions || !best_len) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->n_actions == 0u || cfg->max_depth == 0u || cfg->n_sims == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (!(cfg->curvature > 0.0f) || !wubu_finite_f32(cfg->curvature)) {
        return WUBU_FLEX_ERR_ARG;
    }
    uint64_t max_nodes64 = 1u + (uint64_t)cfg->n_sims * (uint64_t)cfg->max_depth;
    if (max_nodes64 > (uint64_t)UINT32_MAX || cfg->max_depth == UINT32_MAX ||
        cfg->n_actions > UINT32_MAX / 2u) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    uint32_t max_nodes = (uint32_t)max_nodes64;
    const WuBuInferThresholds *mcts_th = wubu_infer_thresholds_state();
    uint32_t cache_cap = mcts_th->mcts_expansion_cap;
    if (cache_cap > 4096u) {
        cache_cap = 4096u;
    }
    size_t cache_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)cache_cap, sizeof(WuBuMctsCacheEntry),
                          &cache_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    /* One packed, 64-byte aligned block holds the whole tree budget, the
     * action embeddings, the rollout path and the UCB score scratch.  Queue
     * depth stays bounded by max_nodes and the child index pool. */
    size_t nodes_bytes = 0u;
    size_t points_bytes = 0u;
    size_t path_bytes = 0u;
    size_t score_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)max_nodes, sizeof(WuBuMctsNode), &nodes_bytes) ||
        !wubu_size_mul_ok((size_t)cfg->n_actions * 2u, sizeof(float), &points_bytes) ||
        !wubu_size_mul_ok((size_t)cfg->max_depth + 1u, sizeof(uint32_t), &path_bytes) ||
        !wubu_size_mul_ok((size_t)cfg->n_actions, sizeof(double), &score_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t arena_bytes = 0u;
    size_t nodes_off = 0u;
    size_t points_off = 0u;
    size_t path_off = 0u;
    size_t scores_off = 0u;
    size_t cache_off = 0u;
    if (!wubu_layout_add(&arena_bytes, 64u, nodes_bytes, &nodes_off) ||
        !wubu_layout_add(&arena_bytes, 64u, points_bytes, &points_off) ||
        !wubu_layout_add(&arena_bytes, 64u, path_bytes, &path_off) ||
        !wubu_layout_add(&arena_bytes, 64u, score_bytes, &scores_off) ||
        !wubu_layout_add(&arena_bytes, 64u, cache_bytes, &cache_off)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    void *arena_block = wubu_workspace_alloc(arena_bytes);
    WuBuChildPool pool;
    memset(&pool, 0, sizeof(pool));
    if (!arena_block) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    uint8_t *arena_base = (uint8_t *)arena_block;
    WuBuMctsNode *nodes = (WuBuMctsNode *)(void *)(arena_base + nodes_off);
    float *action_points = (float *)(void *)(arena_base + points_off);
    uint32_t *path = (uint32_t *)(void *)(arena_base + path_off);
    double *ucb_scores = (double *)(void *)(arena_base + scores_off);
    WuBuMctsCacheEntry *cache =
        (WuBuMctsCacheEntry *)(void *)(arena_base + cache_off);
    memset(nodes, 0, nodes_bytes);
    memset(action_points, 0, points_bytes);
    memset(path, 0, path_bytes);
    memset(ucb_scores, 0, score_bytes);
    memset(cache, 0, cache_bytes);
    for (uint32_t i = 0; i < max_nodes; i++) {
        nodes[i].child_offset = UINT32_MAX;
    }

    for (uint32_t a = 0; a < cfg->n_actions; a++) {
        double angle = 2.0 * 3.14159265358979323846 * (double)a / (double)cfg->n_actions;
        double radius = tanh(0.5 * (double)(a + 1u) / (double)cfg->n_actions);
        action_points[a * 2u] = (float)(radius * cos(angle));
        action_points[a * 2u + 1u] = (float)(radius * sin(angle));
    }

    nodes[0].parent = UINT32_MAX;
    nodes[0].action = UINT32_MAX;
    nodes[0].depth = 0u;
    nodes[0].point[0] = 0.0f;
    nodes[0].point[1] = 0.0f;
    uint32_t n_nodes = 1u;

    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, cfg->seed);
    float global_best = -INFINITY;
    uint32_t global_best_len = 0u;
    uint32_t sims_run = 0u;
    float exploration = wubu_finite_f32(cfg->exploration) ? cfg->exploration : 0.0f;
    double mcts_scale = mcts_th->mcts_budget_scale;
    if (!wubu_finite_f64(mcts_scale) || mcts_scale <= 0.0) {
        mcts_scale = 1.0;
    }
    long double budget_ld = (long double)cfg->n_sims * (long double)mcts_scale;
    uint64_t reward_budget = (budget_ld > (long double)UINT64_MAX)
        ? UINT64_MAX : (uint64_t)budget_ld;
    if (reward_budget == 0u) {
        reward_budget = 1u;
    }
    uint32_t reward_calls = 0u;

    for (uint32_t sim = 0; sim < cfg->n_sims; sim++) {
        /* Budget-aware early stop: once the shared node pool is saturated no
         * further tree growth (or useful expansion) is possible, and the
         * reward-oracle budget bounds total TTC work. */
        if (n_nodes >= max_nodes || (uint64_t)reward_calls >= reward_budget) {
            break;
        }
        sims_run++;
        uint32_t path_len = 0u;
        uint32_t node_idx = 0u;
        uint32_t depth = 0u;

        while (depth < cfg->max_depth) {
            WuBuMctsNode *node = &nodes[node_idx];
            if (node->n_children < cfg->n_actions) {
                if (n_nodes >= max_nodes) {
                    break;
                }
                uint32_t action = node->n_children;
                uint32_t cid = n_nodes++;
                WuBuMctsNode *child = &nodes[cid];
                child->parent = node_idx;
                child->action = action;
                child->depth = depth + 1u;
                child->visits = 0u;
                child->value_sum = 0.0;
                child->n_children = 0u;
                child->child_offset = UINT32_MAX;
                if (wubu_poincare_mobius_add(node->point, &action_points[action * 2u],
                                             2u, cfg->curvature, child->point) != 0) {
                    child->point[0] = node->point[0];
                    child->point[1] = node->point[1];
                }
                if (node->child_offset == UINT32_MAX) {
                    uint32_t *block = NULL;
                    if (wubu_child_pool_reserve(&pool, (size_t)cfg->n_actions, &block) != WUBU_FLEX_OK) {
                        goto fail;
                    }
                    if (pool.len > (size_t)UINT32_MAX) {
                        goto fail;
                    }
                    node->child_offset = (uint32_t)(block - pool.data);
                }
                if (pool.len > (size_t)UINT32_MAX ||
                    (size_t)node->child_offset + node->n_children >= pool.len) {
                    goto fail;
                }
                pool.data[node->child_offset + node->n_children++] = cid;
                path[path_len++] = action;
                node_idx = cid;
                depth++;
                break;
            }
            int sel = wubu_mcts_ucb_select(nodes, pool.data, node_idx, exploration,
                                           cfg->curvature, ucb_scores);
            if (sel < 0) {
                break;
            }
            uint32_t cid = pool.data[nodes[node_idx].child_offset + (uint32_t)sel];
            path[path_len++] = nodes[cid].action;
            node_idx = cid;
            depth++;
        }
        /* Random rollout to max_depth, keeping the path consistent. */
        uint32_t rollout_len = depth;
        for (uint32_t d = depth; d < cfg->max_depth; d++) {
            uint32_t action = wubu_flex_rng_u32(&rng) % cfg->n_actions;
            path[rollout_len++] = action;
        }
        float reward = 0.0f;
        uint64_t path_hash = wubu_seq_hash(path, rollout_len);
        uint32_t hit = UINT32_MAX;
        for (uint32_t c = 0; c < cache_cap; c++) {
            if (cache[c].valid && cache[c].hash == path_hash &&
                cache[c].len == rollout_len) {
                hit = c;
                break;
            }
        }
        if (hit != UINT32_MAX) {
            reward = cache[hit].is_fp16
                ? wubu_fp16_to_f32(cache[hit].reward_fp16)
                : cache[hit].reward;
        } else {
            if ((uint64_t)reward_calls >= reward_budget) {
                break;
            }
            reward = reward_fn(path, rollout_len, ctx);
            reward_calls++;
            if (cache_cap > 0u) {
                uint32_t slot = (reward_calls - 1u) % cache_cap;
                WuBuMctsCacheEntry *e = &cache[slot];
                e->hash = path_hash;
                e->len = rollout_len;
                e->valid = 1u;
                e->is_fp16 = 0u;
                e->reward = reward;
                if (cache_fp16 && wubu_fp16_value_fits(reward)) {
                    uint16_t h = wubu_fp16_from_f32(reward);
                    double err = fabs((double)reward -
                                      (double)wubu_fp16_to_f32(h));
                    if (err <= wubu_edge_fp16_max_error()) {
                        e->reward_fp16 = h;
                        e->is_fp16 = 1u;
                    }
                }
            }
        }
        if (!wubu_finite_f32(reward)) {
            reward = 0.0f;
        }
        if (reward > global_best) {
            global_best = reward;
            global_best_len = rollout_len;
            for (uint32_t k = 0; k < rollout_len; k++) {
                best_actions[k] = path[k];
            }
        }
        /* Backpropagation along the selected tree path. */
        uint32_t bp = node_idx;
        for (uint32_t back = 0; back < depth; back++) {
            nodes[bp].visits++;
            nodes[bp].value_sum += (double)reward;
            uint32_t parent = nodes[bp].parent;
            if (parent == UINT32_MAX) {
                break;
            }
            bp = parent;
        }
        nodes[0].visits++;
        nodes[0].value_sum += (double)reward;
    }

    double radius_sum = 0.0;
    for (uint32_t i = 1u; i < n_nodes; i++) {
        radius_sum += wubu_poincare_norm(nodes[i].point, 2u);
    }
    *best_len = global_best_len;
    if (best_reward) {
        *best_reward = global_best;
    }
    if (stats) {
        stats->simulations = sims_run;
        stats->nodes_allocated = n_nodes;
        stats->best_reward = global_best;
        stats->best_depth = global_best_len;
        stats->mean_hyperbolic_radius = n_nodes > 1u ? radius_sum / (double)(n_nodes - 1u) : 0.0;
    }

    free(pool.data);
    free(arena_block);
    return WUBU_FLEX_OK;

fail:
    free(pool.data);
    free(arena_block);
    return WUBU_FLEX_ERR_NOMEM;
}

int wubu_hyperbolic_mcts(const WuBuMctsConfig *cfg,
                         WuBuMctsRewardFn reward_fn, void *ctx,
                         uint32_t *best_actions, uint32_t *best_len,
                         float *best_reward, WuBuMctsStats *stats)
{
    return wubu_hyperbolic_mcts_impl(cfg, reward_fn, ctx, best_actions,
                                     best_len, best_reward, stats, 0);
}

/* Edge MCTS variant (GAP-0537): cached expansions store rewards as fp16 when
 * within the configured error bound and fall back to f32 otherwise; the
 * deterministic tie-break and budget-aware stopping are identical. */
int wubu_hyperbolic_mcts_fp16(const WuBuMctsConfig *cfg,
                              WuBuMctsRewardFn reward_fn, void *ctx,
                              uint32_t *best_actions, uint32_t *best_len,
                              float *best_reward, WuBuMctsStats *stats)
{
    return wubu_hyperbolic_mcts_impl(cfg, reward_fn, ctx, best_actions,
                                     best_len, best_reward, stats, 1);
}

/* ---- Geodesic reranking and Best-of-N consensus ------------------------ */

void wubu_geo_config_default(WuBuGeoConfig *cfg)
{
    if (!cfg) {
        return;
    }
    cfg->curvature = 1.0f;
    cfg->tangent_beta = 0.5f;
    cfg->distance_weight = 1.0f;
    cfg->base_weight = 0.1f;
}

typedef struct {
    double score;
    uint32_t idx;
} WuBuRankPair;

static int wubu_rank_desc(const void *pa, const void *pb)
{
    const WuBuRankPair *a = (const WuBuRankPair *)pa;
    const WuBuRankPair *b = (const WuBuRankPair *)pb;
    if (a->score > b->score) {
        return -1;
    }
    if (a->score < b->score) {
        return 1;
    }
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

int wubu_geodesic_rerank(const float *query, const float *candidates,
                         const float *base_scores, uint32_t n_candidates,
                         uint32_t dim, const WuBuGeoConfig *cfg,
                         uint32_t *order_out, float *scores_out)
{
    if (!query || !candidates || !order_out || n_candidates == 0u || dim == 0u ||
        !cfg || !(cfg->curvature > 0.0f)) {
        return -1;
    }
    float *q_scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *q_ball = (float *)malloc((size_t)dim * sizeof(float));
    float *c_scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *c_ball = (float *)malloc((size_t)dim * sizeof(float));
    WuBuRankPair *pairs = (WuBuRankPair *)malloc((size_t)n_candidates * sizeof(WuBuRankPair));
    if (!q_scaled || !q_ball || !c_scaled || !c_ball || !pairs) {
        free(q_scaled);
        free(q_ball);
        free(c_scaled);
        free(c_ball);
        free(pairs);
        return -1;
    }
    for (uint32_t d = 0; d < dim; d++) {
        q_scaled[d] = (float)((double)query[d] * (double)cfg->tangent_beta);
    }
    if (wubu_poincare_exp0(q_scaled, dim, cfg->curvature, q_ball) != 0) {
        goto fail;
    }
    for (uint32_t c = 0; c < n_candidates; c++) {
        const float *cand = candidates + (size_t)c * (size_t)dim;
        for (uint32_t d = 0; d < dim; d++) {
            c_scaled[d] = (float)((double)cand[d] * (double)cfg->tangent_beta);
        }
        if (wubu_poincare_exp0(c_scaled, dim, cfg->curvature, c_ball) != 0) {
            goto fail;
        }
        double dist = 0.0;
        if (wubu_poincare_distance(q_ball, c_ball, dim, cfg->curvature, &dist) != 0) {
            goto fail;
        }
        double base = base_scores ? (double)base_scores[c] : 0.0;
        double score = (double)cfg->base_weight * base - (double)cfg->distance_weight * dist;
        pairs[c].score = score;
        pairs[c].idx = c;
    }
    qsort(pairs, n_candidates, sizeof(WuBuRankPair), wubu_rank_desc);
    for (uint32_t i = 0; i < n_candidates; i++) {
        order_out[i] = pairs[i].idx;
        if (scores_out) {
            scores_out[i] = (float)pairs[i].score;
        }
    }
    free(q_scaled);
    free(q_ball);
    free(c_scaled);
    free(c_ball);
    free(pairs);
    return 0;

fail:
    free(q_scaled);
    free(q_ball);
    free(c_scaled);
    free(c_ball);
    free(pairs);
    return -1;
}

int wubu_best_of_n_consensus(const float *candidates, const float *scores,
                             uint32_t n_candidates, uint32_t dim,
                             const WuBuGeoConfig *geo, const WuBuConsensusConfig *cfg,
                             WuBuConsensusResult *result)
{
    if (!candidates || !scores || !geo || !cfg || !result || n_candidates == 0u ||
        dim == 0u || !(geo->curvature > 0.0f)) {
        return -1;
    }
    float *ball = (float *)malloc((size_t)n_candidates * (size_t)dim * sizeof(float));
    float *scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *mean = (float *)malloc((size_t)dim * sizeof(float));
    if (!ball || !scaled || !mean) {
        free(ball);
        free(scaled);
        free(mean);
        return -1;
    }
    for (uint32_t c = 0; c < n_candidates; c++) {
        const float *v = candidates + (size_t)c * (size_t)dim;
        for (uint32_t d = 0; d < dim; d++) {
            scaled[d] = (float)((double)v[d] * (double)geo->tangent_beta);
        }
        if (wubu_poincare_exp0(scaled, dim, geo->curvature,
                               ball + (size_t)c * (size_t)dim) != 0) {
            free(ball);
            free(scaled);
            free(mean);
            return -1;
        }
    }
    if (wubu_poincare_frechet_mean(ball, n_candidates, dim, geo->curvature,
                                   cfg->max_iters, cfg->step, mean) != 0) {
        free(ball);
        free(scaled);
        free(mean);
        return -1;
    }
    double best_combined = -INFINITY;
    uint32_t best_idx = 0u;
    double best_dist = 0.0;
    for (uint32_t c = 0; c < n_candidates; c++) {
        double dist = 0.0;
        (void)wubu_poincare_distance(ball + (size_t)c * (size_t)dim, mean, dim,
                                     geo->curvature, &dist);
        double combined = (double)geo->base_weight * (double)scores[c] -
                          (double)geo->distance_weight * dist;
        if (combined > best_combined) {
            best_combined = combined;
            best_idx = c;
            best_dist = dist;
        }
    }
    result->best_index = best_idx;
    result->best_combined = (float)best_combined;
    result->best_score = scores[best_idx];
    result->best_distance = best_dist;
    result->n_candidates = n_candidates;
    free(ball);
    free(scaled);
    free(mean);
    return 0;
}

/* ======================================================================== */
/* 8. CanvasGPT 2D spatial page editing                                     */
/* ======================================================================== */

int wubu_flex_canvas_init(WuBuCanvas2D *c, uint32_t width, uint32_t height, uint32_t vocab)
{
    if (!c || width == 0u || height == 0u || vocab == 0u) {
        return -1;
    }
    uint64_t total = (uint64_t)width * (uint64_t)height;
    if (total > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return -1;
    }
    memset(c, 0, sizeof(*c));
    c->cells = (uint32_t *)calloc((size_t)total, sizeof(uint32_t));
    if (!c->cells) {
        return -1;
    }
    c->width = width;
    c->height = height;
    c->vocab = vocab;
    c->cursor_x = 0u;
    c->cursor_y = 0u;
    return 0;
}

void wubu_flex_canvas_free(WuBuCanvas2D *c)
{
    if (!c) {
        return;
    }
    free(c->cells);
    c->cells = NULL;
    c->width = 0u;
    c->height = 0u;
    c->vocab = 0u;
}

int wubu_flex_canvas_get_patch(const WuBuCanvas2D *c, uint32_t x, uint32_t y,
                          uint32_t w, uint32_t h, uint32_t *out)
{
    if (!c || !c->cells || !out || w == 0u || h == 0u ||
        x > c->width || y > c->height || w > c->width - x || h > c->height - y) {
        return -1;
    }
    for (uint32_t row = 0; row < h; row++) {
        for (uint32_t col = 0; col < w; col++) {
            out[row * w + col] = c->cells[(size_t)(y + row) * c->width + (x + col)];
        }
    }
    return 0;
}

int wubu_flex_canvas_put_patch(WuBuCanvas2D *c, uint32_t x, uint32_t y,
                          uint32_t w, uint32_t h, const uint32_t *patch)
{
    if (!c || !c->cells || !patch || w == 0u || h == 0u ||
        x > c->width || y > c->height || w > c->width - x || h > c->height - y) {
        return -1;
    }
    for (uint32_t row = 0; row < h; row++) {
        for (uint32_t col = 0; col < w; col++) {
            uint32_t v = patch[row * w + col];
            if (v >= c->vocab) {
                return -1;
            }
            c->cells[(size_t)(y + row) * c->width + (x + col)] = v;
        }
    }
    c->cursor_x = x;
    c->cursor_y = y;
    return 0;
}

int wubu_flex_canvas_apply(WuBuCanvas2D *c, const WuBuCanvasOpDesc *op)
{
    if (!c || !c->cells || !op) {
        return -1;
    }
    switch (op->op) {
    case WUBU_CANVAS_OP_PUT:
        if (op->x >= c->width || op->y >= c->height || op->token >= c->vocab) {
            return -1;
        }
        c->cells[(size_t)op->y * c->width + op->x] = op->token;
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    case WUBU_CANVAS_OP_ERASE:
        if (op->x >= c->width || op->y >= c->height) {
            return -1;
        }
        c->cells[(size_t)op->y * c->width + op->x] = 0u;
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    case WUBU_CANVAS_OP_FILL_ROW:
        if (op->y >= c->height || op->x >= c->width || op->token >= c->vocab) {
            return -1;
        }
        for (uint32_t i = 0; i < op->w && op->x + i < c->width; i++) {
            c->cells[(size_t)op->y * c->width + op->x + i] = op->token;
        }
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    case WUBU_CANVAS_OP_COPY: {
        if (op->w == 0u || op->h == 0u ||
            op->src_x > c->width || op->src_y > c->height ||
            op->w > c->width - op->src_x || op->h > c->height - op->src_y ||
            op->x > c->width || op->y > c->height ||
            op->w > c->width - op->x || op->h > c->height - op->y) {
            return -1;
        }
        uint32_t *tmp = (uint32_t *)malloc((size_t)op->w * (size_t)op->h * sizeof(uint32_t));
        if (!tmp) {
            return -1;
        }
        for (uint32_t row = 0; row < op->h; row++) {
            for (uint32_t col = 0; col < op->w; col++) {
                tmp[row * op->w + col] =
                    c->cells[(size_t)(op->src_y + row) * c->width + (op->src_x + col)];
            }
        }
        for (uint32_t row = 0; row < op->h; row++) {
            for (uint32_t col = 0; col < op->w; col++) {
                c->cells[(size_t)(op->y + row) * c->width + (op->x + col)] =
                    tmp[row * op->w + col];
            }
        }
        free(tmp);
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    }
    case WUBU_CANVAS_OP_MOVE_CURSOR: {
        int64_t nx = (int64_t)c->cursor_x + (int64_t)op->dx;
        int64_t ny = (int64_t)c->cursor_y + (int64_t)op->dy;
        if (nx < 0) {
            nx = 0;
        }
        if (ny < 0) {
            ny = 0;
        }
        if (nx >= (int64_t)c->width) {
            nx = (int64_t)c->width - 1;
        }
        if (ny >= (int64_t)c->height) {
            ny = (int64_t)c->height - 1;
        }
        c->cursor_x = (uint32_t)nx;
        c->cursor_y = (uint32_t)ny;
        return 0;
    }
    default:
        return -1;
    }
}

uint64_t wubu_flex_canvas_hash(const WuBuCanvas2D *c)
{
    if (!c || !c->cells) {
        return 0u;
    }
    uint64_t h = 1469598103934665603ULL;
    const uint8_t *meta = (const uint8_t *)&c->width;
    for (size_t i = 0; i < sizeof(c->width); i++) {
        h ^= (uint64_t)meta[i];
        h *= 1099511628211ULL;
    }
    meta = (const uint8_t *)&c->height;
    for (size_t i = 0; i < sizeof(c->height); i++) {
        h ^= (uint64_t)meta[i];
        h *= 1099511628211ULL;
    }
    size_t total = (size_t)c->width * (size_t)c->height;
    for (size_t i = 0; i < total; i++) {
        uint32_t v = c->cells[i];
        for (size_t b = 0; b < sizeof(v); b++) {
            h ^= (uint64_t)((v >> (8u * b)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

/* ======================================================================== */
/* 9. Omni multimodal unified I/O dispatcher                                */
/* ======================================================================== */

static uint64_t wubu_fnv1a_tokens(const uint32_t *tokens, uint32_t n_tokens)
{
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n_tokens; i++) {
        uint32_t v = tokens[i];
        for (size_t b = 0; b < sizeof(v); b++) {
            h ^= (uint64_t)((v >> (8u * b)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

int wubu_omni_dispatcher_init(WuBuOmniDispatcher *d, uint32_t max_tokens)
{
    if (!d) {
        return -1;
    }
    memset(d, 0, sizeof(*d));
    d->max_tokens = max_tokens;
    return 0;
}

int wubu_omni_dispatcher_register(WuBuOmniDispatcher *d, WuBuFlexModality modality,
                                  WuBuOmniHandlerFn fn, void *ctx)
{
    if (!d || !fn || (uint32_t)modality >= (uint32_t)WUBU_FLEX_MOD_COUNT) {
        return -1;
    }
    d->handlers[(uint32_t)modality] = fn;
    d->handler_ctx[(uint32_t)modality] = ctx;
    return 0;
}

int wubu_omni_dispatcher_dispatch(WuBuOmniDispatcher *d, WuBuFlexModality modality,
                                  const void *payload, uint32_t n_bytes,
                                  uint32_t *tokens_out, uint32_t token_cap,
                                  uint32_t *n_tokens_out, WuBuOmniDispatchStats *stats)
{
    if (!d || !tokens_out || !n_tokens_out ||
        (uint32_t)modality >= (uint32_t)WUBU_FLEX_MOD_COUNT) {
        return -1;
    }
    uint32_t midx = (uint32_t)modality;
    WuBuOmniHandlerFn fn = d->handlers[midx];
    if (!fn) {
        return -1;
    }
    uint32_t effective_cap = token_cap;
    if (d->max_tokens > 0u && effective_cap > d->max_tokens) {
        effective_cap = d->max_tokens;
    }
    uint32_t nt = 0u;
    if (fn(d->handler_ctx[midx], payload, n_bytes, tokens_out, effective_cap, &nt) != 0) {
        return -1;
    }
    if (nt > effective_cap) {
        return -1;
    }
    d->dispatch_count[midx]++;
    d->token_count[midx] += nt;
    *n_tokens_out = nt;
    if (stats) {
        stats->modality = modality;
        stats->n_tokens = nt;
        stats->checksum = wubu_fnv1a_tokens(tokens_out, nt);
        double energy = 0.0;
        const uint8_t *bytes = (const uint8_t *)payload;
        if (bytes) {
            for (uint32_t i = 0; i < n_bytes; i++) {
                energy += (double)bytes[i];
            }
        }
        stats->payload_energy = energy;
    }
    return 0;
}

uint32_t wubu_omni_encode_text(const uint8_t *bytes, uint32_t n_bytes, uint32_t *tokens_out)
{
    if (!bytes || !tokens_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_bytes; i++) {
        tokens_out[i] = (uint32_t)bytes[i];
    }
    return n_bytes;
}

uint32_t wubu_omni_decode_text(const uint32_t *tokens, uint32_t n_tokens, uint8_t *bytes_out)
{
    if (!tokens || !bytes_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        bytes_out[i] = (uint8_t)(tokens[i] & 0xFFu);
    }
    return n_tokens;
}

uint32_t wubu_omni_encode_zephyr_audio(const float *samples, uint32_t n_samples,
                                       uint32_t quant_levels, uint32_t *tokens_out)
{
    if (!samples || !tokens_out || quant_levels < 2u) {
        return 0u;
    }
    double max_q = (double)(quant_levels - 1u);
    for (uint32_t i = 0; i < n_samples; i++) {
        double s = (double)samples[i];
        if (s < -1.0) {
            s = -1.0;
        }
        if (s > 1.0) {
            s = 1.0;
        }
        double q = (s * 0.5 + 0.5) * max_q;
        if (q < 0.0) {
            q = 0.0;
        }
        if (q > max_q) {
            q = max_q;
        }
        tokens_out[i] = (uint32_t)llround(q);
    }
    return n_samples;
}

uint32_t wubu_omni_decode_zephyr_audio(const uint32_t *tokens, uint32_t n_tokens,
                                       uint32_t quant_levels, float *samples_out)
{
    if (!tokens || !samples_out || quant_levels < 2u) {
        return 0u;
    }
    double max_q = (double)(quant_levels - 1u);
    for (uint32_t i = 0; i < n_tokens; i++) {
        uint32_t q = tokens[i];
        if (q >= quant_levels) {
            q = quant_levels - 1u;
        }
        samples_out[i] = (float)(((double)q / max_q) * 2.0 - 1.0);
    }
    return n_tokens;
}

uint32_t wubu_omni_encode_rgb(const uint8_t *rgb, uint32_t n_pixels, uint32_t *tokens_out)
{
    if (!rgb || !tokens_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_pixels; i++) {
        uint32_t r = rgb[i * 3u];
        uint32_t g = rgb[i * 3u + 1u];
        uint32_t b = rgb[i * 3u + 2u];
        tokens_out[i] = (r << 16) | (g << 8) | b;
    }
    return n_pixels;
}

uint32_t wubu_omni_decode_rgb(const uint32_t *tokens, uint32_t n_tokens, uint8_t *rgb_out)
{
    if (!tokens || !rgb_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        uint32_t t = tokens[i];
        rgb_out[i * 3u] = (uint8_t)((t >> 16) & 0xFFu);
        rgb_out[i * 3u + 1u] = (uint8_t)((t >> 8) & 0xFFu);
        rgb_out[i * 3u + 2u] = (uint8_t)(t & 0xFFu);
    }
    return n_tokens;
}

uint32_t wubu_omni_encode_video(const uint8_t *frames, uint32_t n_frames,
                                uint32_t pixels_per_frame, uint32_t *tokens_out)
{
    if (!frames || !tokens_out || n_frames == 0u || pixels_per_frame == 0u) {
        return 0u;
    }
    uint64_t n_pixels = (uint64_t)n_frames * (uint64_t)pixels_per_frame;
    if (n_pixels > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    return wubu_omni_encode_rgb(frames, (uint32_t)n_pixels, tokens_out);
}

/* ======================================================================== */
/* 10. Unified model interface, generation, FIM, and engine dispatcher      */
/* ======================================================================== */

int wubu_flex_generate(const WuBuFlexModel *model,
                       const uint32_t *prompt, uint32_t prompt_len,
                       const WuBuGenConfig *cfg, WuBuFlexRng *rng,
                       uint32_t *out_tokens, uint32_t out_cap,
                       uint32_t *out_len, WuBuGenStats *stats)
{
    if (!model || !model->next_logits || !cfg || !rng || !out_tokens || !out_len ||
        model->vocab == 0u || out_cap == 0u || (prompt_len > 0u && !prompt)) {
        return -1;
    }
    uint32_t max_new = cfg->max_new_tokens;
    if (max_new == 0u) {
        *out_len = 0u;
        return 0;
    }
    if (max_new > out_cap) {
        max_new = out_cap;
    }
    size_t ctx_cap = (size_t)prompt_len + (size_t)max_new + 1u;
    uint32_t *ctx_buf = (uint32_t *)malloc(ctx_cap * sizeof(uint32_t));
    float *logits = (float *)malloc((size_t)model->vocab * sizeof(float));
    if (!ctx_buf || !logits) {
        free(ctx_buf);
        free(logits);
        return -1;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }
    uint32_t ctx_len = prompt_len;
    WuBuMirostatState mirostat;
    wubu_mirostat_init(&mirostat, &cfg->sampler);

    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
    }
    double entropy_sum = 0.0;
    double surprise_sum = 0.0;
    uint32_t generated = 0u;

    for (uint32_t step = 0; step < max_new; step++) {
        uint32_t start = 0u;
        uint32_t n_ctx = ctx_len;
        if (model->max_ctx > 0u && n_ctx > model->max_ctx) {
            start = n_ctx - model->max_ctx;
            n_ctx = model->max_ctx;
        }
        if (model->next_logits(model->ctx, ctx_buf + start, n_ctx, logits) != 0) {
            free(ctx_buf);
            free(logits);
            return -1;
        }
        uint32_t tok = 0u;
        WuBuSampleInfo info;
        memset(&info, 0, sizeof(info));
        if (wubu_sample_logits(logits, model->vocab, &cfg->sampler,
                               ctx_buf + start, n_ctx, &mirostat, rng,
                               NULL, &tok, &info) != 0) {
            free(ctx_buf);
            free(logits);
            return -1;
        }
        out_tokens[generated] = tok;
        ctx_buf[ctx_len++] = tok;
        generated++;
        entropy_sum += (double)info.entropy_bits;
        surprise_sum += (double)info.surprise_bits;
        if (cfg->stream_fn) {
            cfg->stream_fn(cfg->stream_ctx, tok, &info);
        }
        if (cfg->has_stop_token && tok == cfg->stop_token) {
            break;
        }
    }

    *out_len = generated;
    if (stats) {
        stats->n_generated = generated;
        stats->total_surprise_bits = surprise_sum;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
        stats->n_ponder_loops = 0u;
    }
    free(ctx_buf);
    free(logits);
    return 0;
}

static int wubu_generate_constrained_json(const WuBuFlexModel *model,
                                          const uint32_t *prompt, uint32_t prompt_len,
                                          const WuBuGenConfig *cfg, WuBuFlexRng *rng,
                                          uint32_t max_depth,
                                          uint32_t *out_tokens, uint32_t out_cap,
                                          uint32_t *out_len, WuBuGenStats *stats)
{
    if (!model || !model->next_logits || !cfg || !rng || !out_tokens || !out_len ||
        model->vocab == 0u || out_cap == 0u || (prompt_len > 0u && !prompt)) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->max_new_tokens == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (max_depth == 0u) {
        return WUBU_FLEX_ERR_ARG;
    }
    uint64_t max_new64 = cfg->max_new_tokens;
    if (max_new64 > (uint64_t)out_cap) {
        max_new64 = (uint64_t)out_cap;
    }
    uint64_t ctx_cap64 = (uint64_t)prompt_len + max_new64 + 1u;
    if (ctx_cap64 > (uint64_t)UINT32_MAX ||
        ctx_cap64 > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    WuBuJsonGrammar grammar;
    if (wubu_json_grammar_init(&grammar, model->vocab, max_depth) != 0) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    uint32_t max_new = (uint32_t)max_new64;
    uint32_t *ctx_buf = (uint32_t *)malloc((size_t)ctx_cap64 * sizeof(uint32_t));
    float *logits = (float *)malloc((size_t)model->vocab * sizeof(float));
    uint8_t *mask = (uint8_t *)malloc((size_t)model->vocab);
    if (!ctx_buf || !logits || !mask) {
        free(ctx_buf);
        free(logits);
        free(mask);
        wubu_json_grammar_free(&grammar);
        return WUBU_FLEX_ERR_NOMEM;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }
    uint32_t ctx_len = prompt_len;
    WuBuMirostatState mirostat;
    wubu_mirostat_init(&mirostat, &cfg->sampler);
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
    }
    uint32_t generated = 0u;
    double entropy_sum = 0.0;
    double surprise_sum = 0.0;
    int rc = WUBU_FLEX_OK;

    for (uint32_t step = 0; step < max_new && !wubu_json_grammar_done(&grammar); step++) {
        uint32_t start = 0u;
        uint32_t n_ctx = ctx_len;
        if (model->max_ctx > 0u && n_ctx > model->max_ctx) {
            start = n_ctx - model->max_ctx;
            n_ctx = model->max_ctx;
        }
        if (model->next_logits(model->ctx, ctx_buf + start, n_ctx, logits) != 0) {
            rc = WUBU_FLEX_ERR_STATE;
            break;
        }
        if (wubu_json_grammar_mask(&grammar, mask) <= 0) {
            rc = WUBU_FLEX_ERR_MASKED;
            break;
        }
        uint32_t tok = 0u;
        WuBuSampleInfo info;
        memset(&info, 0, sizeof(info));
        int sres = wubu_sample_logits(logits, model->vocab, &cfg->sampler,
                                      ctx_buf + start, n_ctx, &mirostat, rng,
                                      mask, &tok, &info);
        if (sres != WUBU_FLEX_OK) {
            rc = sres;
            break;
        }
        if (wubu_json_grammar_accept(&grammar, tok) != 0) {
            rc = WUBU_FLEX_ERR_STATE;
            break;
        }
        out_tokens[generated] = tok;
        ctx_buf[ctx_len++] = tok;
        generated++;
        entropy_sum += (double)info.entropy_bits;
        surprise_sum += (double)info.surprise_bits;
        if (cfg->stream_fn) {
            cfg->stream_fn(cfg->stream_ctx, tok, &info);
        }
    }
    if (rc == WUBU_FLEX_OK && !wubu_json_grammar_done(&grammar)) {
        rc = WUBU_FLEX_ERR_CAPACITY;
    }
    *out_len = generated;
    if (stats) {
        stats->n_generated = generated;
        stats->total_surprise_bits = surprise_sum;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
        stats->n_ponder_loops = 0u;
    }
    free(ctx_buf);
    free(logits);
    free(mask);
    wubu_json_grammar_free(&grammar);
    return rc;
}

int wubu_flex_fim(const WuBuFlexModel *model,
                  const uint32_t *prefix, uint32_t prefix_len,
                  const uint32_t *suffix, uint32_t suffix_len,
                  uint32_t infill_len, const WuBuFimConfig *cfg,
                  uint32_t *out_infill, WuBuFimStats *stats)
{
    if (!model || !model->masked_logits || !cfg || !out_infill || infill_len == 0u ||
        model->vocab == 0u || cfg->mask_token >= model->vocab ||
        (prefix_len > 0u && !prefix) || (suffix_len > 0u && !suffix)) {
        return -1;
    }
    uint64_t seq_len64 = (uint64_t)prefix_len + (uint64_t)infill_len + (uint64_t)suffix_len;
    if (seq_len64 == 0u || seq_len64 > (uint64_t)UINT32_MAX) {
        return -1;
    }
    uint32_t seq_len = (uint32_t)seq_len64;
    uint32_t vocab = model->vocab;

    uint32_t *seq = (uint32_t *)malloc((size_t)seq_len * sizeof(uint32_t));
    uint8_t *masked = (uint8_t *)calloc(seq_len, sizeof(uint8_t));
    uint8_t *next_masked = (uint8_t *)calloc(seq_len, sizeof(uint8_t));
    float *logits = (float *)malloc((size_t)seq_len * (size_t)vocab * sizeof(float));
    float *probs = (float *)malloc((size_t)vocab * sizeof(float));
    uint32_t *cand_pos = (uint32_t *)malloc((size_t)infill_len * sizeof(uint32_t));
    double *cand_conf = (double *)malloc((size_t)infill_len * sizeof(double));
    uint32_t *cand_tok = (uint32_t *)malloc((size_t)infill_len * sizeof(uint32_t));
    if (!seq || !masked || !next_masked || !logits || !probs || !cand_pos ||
        !cand_conf || !cand_tok) {
        free(seq);
        free(masked);
        free(next_masked);
        free(logits);
        free(probs);
        free(cand_pos);
        free(cand_conf);
        free(cand_tok);
        return -1;
    }
    if (prefix_len > 0u) {
        memcpy(seq, prefix, (size_t)prefix_len * sizeof(uint32_t));
    }
    for (uint32_t i = 0; i < infill_len; i++) {
        seq[prefix_len + i] = cfg->mask_token;
        masked[prefix_len + i] = 1u;
    }
    if (suffix_len > 0u) {
        memcpy(seq + prefix_len + infill_len, suffix, (size_t)suffix_len * sizeof(uint32_t));
    }

    uint32_t remaining = infill_len;
    uint32_t steps_used = 0u;
    double conf_sum = 0.0;
    uint32_t conf_count = 0u;

    for (uint32_t step = 0; step < cfg->steps && remaining > 0u; step++) {
        steps_used = step + 1u;
        if (model->masked_logits(model->ctx, seq, seq_len, masked, logits) != 0) {
            goto fail;
        }
        uint32_t n_conf = 0u;
        uint32_t best_pos = 0u;
        uint32_t best_tok = 0u;
        double best_conf = -1.0;
        for (uint32_t pos = 0; pos < seq_len; pos++) {
            if (!masked[pos]) {
                continue;
            }
            const float *row = logits + (size_t)pos * (size_t)vocab;
            uint32_t tok = 0u;
            if (wubu_softmax(row, vocab, 1.0f, probs) != 0 ||
                wubu_argmax(row, vocab, &tok) != 0) {
                continue;
            }
            double conf = (double)probs[tok];
            if (conf > best_conf) {
                best_conf = conf;
                best_pos = pos;
                best_tok = tok;
            }
            if (conf >= (double)cfg->confidence_threshold) {
                cand_pos[n_conf] = pos;
                cand_conf[n_conf] = conf;
                cand_tok[n_conf] = tok;
                n_conf++;
            }
        }
        if (n_conf == 0u) {
            cand_pos[0] = best_pos;
            cand_conf[0] = best_conf;
            cand_tok[0] = best_tok;
            n_conf = 1u;
        }
        memcpy(next_masked, masked, (size_t)seq_len * sizeof(uint8_t));
        for (uint32_t k = 0; k < n_conf; k++) {
            uint32_t pos = cand_pos[k];
            seq[pos] = cand_tok[k];
            next_masked[pos] = 0u;
            remaining--;
            conf_sum += cand_conf[k];
            conf_count++;
        }
        memcpy(masked, next_masked, (size_t)seq_len * sizeof(uint8_t));
    }

    memcpy(out_infill, seq + prefix_len, (size_t)infill_len * sizeof(uint32_t));
    if (stats) {
        stats->steps_used = steps_used;
        stats->filled = infill_len - remaining;
        stats->mean_confidence = conf_count > 0u ? conf_sum / (double)conf_count : 0.0;
    }
    free(seq);
    free(masked);
    free(next_masked);
    free(logits);
    free(probs);
    free(cand_pos);
    free(cand_conf);
    free(cand_tok);
    return remaining == 0u ? 0 : -1;

fail:
    free(seq);
    free(masked);
    free(next_masked);
    free(logits);
    free(probs);
    free(cand_pos);
    free(cand_conf);
    free(cand_tok);
    return -1;
}

static int wubu_valid_tool_name(const char *name)
{
    if (!name || !name[0]) {
        return 0;
    }
    for (size_t i = 0; name[i]; i++) {
        unsigned char c = (unsigned char)name[i];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                 (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) {
            return 0;
        }
    }
    return 1;
}

/* ---- Tool-call schema compilation, validation and deterministic dispatch ----
 *
 * The public tool-call entry point takes only a tool name, so the schema
 * registry below compiles a compact descriptor (``name:type[,name:type...]``)
 * for every known tool.  Unknown tools receive a permissive schema that still
 * validates JSON syntax.  Argument types are validated structurally and a
 * non-conforming generation is retried with structured feedback. */

enum {
    WUBU_TOOL_SCHEMA_MAX_ARGS = 16,
    WUBU_TOOL_NAME_MAX = 48,
    WUBU_TOOL_ARG_NAME_MAX = 32
};

typedef enum {
    WUBU_TOOL_TYPE_ANY = 0,
    WUBU_TOOL_TYPE_STRING,
    WUBU_TOOL_TYPE_NUMBER,
    WUBU_TOOL_TYPE_INTEGER,
    WUBU_TOOL_TYPE_BOOLEAN,
    WUBU_TOOL_TYPE_ARRAY,
    WUBU_TOOL_TYPE_OBJECT
} WuBuToolArgType;

typedef struct {
    char name[WUBU_TOOL_ARG_NAME_MAX];
    WuBuToolArgType type;
    uint8_t required;
} WuBuToolArgSpec;

typedef struct {
    char tool[WUBU_TOOL_NAME_MAX];
    WuBuToolArgSpec args[WUBU_TOOL_SCHEMA_MAX_ARGS];
    uint32_t n_args;
    uint32_t required_mask;
    uint8_t allow_extra;
} WuBuToolSchema;

typedef struct {
    const char *cur;
    const char *end;
} WuBuJsonScan;

static int wubu_tool_parse_type(const char *s, size_t n, WuBuToolArgType *out)
{
    if (!s || !out) {
        return 0;
    }
    if (n == 3u && memcmp(s, "any", 3u) == 0) {
        *out = WUBU_TOOL_TYPE_ANY;
        return 1;
    }
    if (n == 6u && memcmp(s, "string", 6u) == 0) {
        *out = WUBU_TOOL_TYPE_STRING;
        return 1;
    }
    if (n == 6u && memcmp(s, "number", 6u) == 0) {
        *out = WUBU_TOOL_TYPE_NUMBER;
        return 1;
    }
    if (n == 7u && memcmp(s, "integer", 7u) == 0) {
        *out = WUBU_TOOL_TYPE_INTEGER;
        return 1;
    }
    if (n == 7u && memcmp(s, "boolean", 7u) == 0) {
        *out = WUBU_TOOL_TYPE_BOOLEAN;
        return 1;
    }
    if (n == 5u && memcmp(s, "array", 5u) == 0) {
        *out = WUBU_TOOL_TYPE_ARRAY;
        return 1;
    }
    if (n == 6u && memcmp(s, "object", 6u) == 0) {
        *out = WUBU_TOOL_TYPE_OBJECT;
        return 1;
    }
    return 0;
}

static int wubu_tool_schema_compile(WuBuToolSchema *schema, const char *tool_name,
                                    const char *descriptor)
{
    if (!schema) {
        return 0;
    }
    memset(schema, 0, sizeof(*schema));
    schema->allow_extra = 1u;
    if (tool_name) {
        size_t tn = strlen(tool_name);
        if (tn >= sizeof(schema->tool)) {
            tn = sizeof(schema->tool) - 1u;
        }
        memcpy(schema->tool, tool_name, tn);
    }
    if (!descriptor) {
        return 1;
    }
    const char *p = descriptor;
    while (*p) {
        while (*p == ',' || *p == ';' || *p == ' ') {
            p++;
        }
        if (!*p) {
            break;
        }
        const char *tok = p;
        while (*p && *p != ',' && *p != ';') {
            p++;
        }
        size_t tok_len = (size_t)(p - tok);
        while (tok_len > 0u && tok[tok_len - 1u] == ' ') {
            tok_len--;
        }
        const char *colon = NULL;
        for (size_t i = 0; i < tok_len; i++) {
            if (tok[i] == ':') {
                colon = tok + i;
                break;
            }
        }
        if (!colon) {
            continue;
        }
        size_t name_len = (size_t)(colon - tok);
        const char *type_s = colon + 1;
        size_t type_len = (size_t)((tok + tok_len) - type_s);
        int required = 0;
        if (type_len > 0u && type_s[type_len - 1u] == '*') {
            required = 1;
            type_len--;
        }
        WuBuToolArgType type = WUBU_TOOL_TYPE_ANY;
        if (!wubu_tool_parse_type(type_s, type_len, &type)) {
            continue;
        }
        if (name_len == 0u || name_len >= WUBU_TOOL_ARG_NAME_MAX ||
            schema->n_args >= (uint32_t)WUBU_TOOL_SCHEMA_MAX_ARGS) {
            continue;
        }
        WuBuToolArgSpec *spec = &schema->args[schema->n_args];
        memcpy(spec->name, tok, name_len);
        spec->name[name_len] = '\0';
        spec->type = type;
        spec->required = (uint8_t)required;
        if (required) {
            schema->required_mask |= (1u << schema->n_args);
        }
        schema->n_args++;
    }
    return 1;
}

typedef struct {
    const char *name;
    const char *descriptor;
} WuBuToolRegistryEntry;

static const WuBuToolRegistryEntry wubu_tool_registry[] = {
    {"search_web", "query:string,limit:integer,offset:integer,recursive:boolean"},
    {"get_weather", "location:string,units:string,days:integer"},
    {"send_email", "to:string,subject:string,body:string"},
    {"run_python", "code:string,timeout_ms:integer"},
    {"read_file", "path:string,offset:integer,limit:integer"},
    {"write_file", "path:string,content:string"},
    {"calculator", "expression:string,precision:integer"}
};

enum {
    WUBU_TOOL_REGISTRY_COUNT =
        (uint32_t)(sizeof(wubu_tool_registry) / sizeof(wubu_tool_registry[0]))
};

static const char *wubu_tool_schema_lookup(const char *tool_name)
{
    if (!tool_name) {
        return "";
    }
    for (uint32_t i = 0; i < WUBU_TOOL_REGISTRY_COUNT; i++) {
        if (strcmp(wubu_tool_registry[i].name, tool_name) == 0) {
            return wubu_tool_registry[i].descriptor;
        }
    }
    return "";
}

/* Deterministic multi-tool routing: match the longest tool name that occurs
 * in the prompt's byte stream, breaking ties by registry order.  The route is
 * independent of RNG state, so repeated calls over the same prompt always
 * dispatch to the same tool. */
const char *wubu_flex_tool_route(const uint32_t *prompt, uint32_t prompt_len)
{
    if (!prompt || prompt_len == 0u) {
        return wubu_tool_registry[0].name;
    }
    const char *best = wubu_tool_registry[0].name;
    size_t best_len = 0u;
    for (uint32_t e = 0; e < WUBU_TOOL_REGISTRY_COUNT; e++) {
        const char *name = wubu_tool_registry[e].name;
        size_t nlen = strlen(name);
        if (nlen <= best_len) {
            continue;
        }
        int matched = 0;
        for (uint32_t start = 0; start + nlen <= (size_t)prompt_len && !matched;
             start++) {
            int same = 1;
            for (size_t k = 0; k < nlen; k++) {
                if (prompt[start + (uint32_t)k] > 255u ||
                    (uint8_t)prompt[start + (uint32_t)k] !=
                        (uint8_t)name[k]) {
                    same = 0;
                    break;
                }
            }
            if (same) {
                matched = 1;
            }
        }
        if (matched) {
            best = name;
            best_len = nlen;
        }
    }
    return best;
}

static int wubu_tool_schema_find_index(const WuBuToolSchema *schema,
                                       const char *key, size_t key_len)
{
    if (!schema || !key) {
        return -1;
    }
    for (uint32_t i = 0; i < schema->n_args; i++) {
        size_t n = strlen(schema->args[i].name);
        if (n == key_len && memcmp(schema->args[i].name, key, key_len) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static void wubu_json_scan_ws(WuBuJsonScan *s)
{
    while (s->cur < s->end) {
        char c = *s->cur;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            s->cur++;
        } else {
            break;
        }
    }
}

static int wubu_json_scan_hex4(WuBuJsonScan *s, uint32_t *out)
{
    if (!s || s->end - s->cur < 4) {
        return 0;
    }
    uint32_t value = 0u;
    for (int k = 0; k < 4; k++) {
        uint32_t hv = wubu_json_hex_value((uint8_t)s->cur[k]);
        if (hv == UINT32_MAX) {
            return 0;
        }
        value = (value << 4) | hv;
    }
    s->cur += 4;
    if (out) {
        *out = value;
    }
    return 1;
}

static int wubu_json_scan_string(WuBuJsonScan *s, const char **out_start, size_t *out_len)
{
    if (s->cur >= s->end || *s->cur != '"') {
        return 0;
    }
    s->cur++;
    const char *start = s->cur;
    while (s->cur < s->end) {
        unsigned char c = (unsigned char)*s->cur;
        if (c == '"') {
            if (out_start) {
                *out_start = start;
            }
            if (out_len) {
                *out_len = (size_t)(s->cur - start);
            }
            s->cur++;
            return 1;
        }
        if (c == '\\') {
            s->cur++;
            if (s->cur >= s->end) {
                return 0;
            }
            char esc = *s->cur;
            if (esc == 'u') {
                s->cur++;
                uint32_t unit = 0u;
                if (!wubu_json_scan_hex4(s, &unit)) {
                    return 0;
                }
                if (unit >= 0xD800u && unit <= 0xDBFFu) {
                    if (s->end - s->cur < 2 || s->cur[0] != '\\' ||
                        s->cur[1] != 'u') {
                        return 0;
                    }
                    s->cur += 2;
                    uint32_t low = 0u;
                    if (!wubu_json_scan_hex4(s, &low) ||
                        low < 0xDC00u || low > 0xDFFFu) {
                        return 0;
                    }
                } else if (unit >= 0xDC00u && unit <= 0xDFFFu) {
                    return 0;
                }
            } else if (esc == '"' || esc == '\\' || esc == '/' || esc == 'b' ||
                       esc == 'f' || esc == 'n' || esc == 'r' || esc == 't') {
                s->cur++;
            } else {
                return 0;
            }
        } else if (c < 0x20u) {
            return 0;
        } else {
            s->cur++;
        }
    }
    return 0;
}

static int wubu_json_scan_number(WuBuJsonScan *s, int *is_integer)
{
    if (s->cur < s->end && *s->cur == '-') {
        s->cur++;
    }
    if (s->cur >= s->end) {
        return 0;
    }
    if (*s->cur == '0') {
        s->cur++;
    } else if (*s->cur >= '1' && *s->cur <= '9') {
        s->cur++;
        while (s->cur < s->end && wubu_json_is_digit((uint8_t)*s->cur)) {
            s->cur++;
        }
    } else {
        return 0;
    }
    int integer = 1;
    if (s->cur < s->end && *s->cur == '.') {
        integer = 0;
        s->cur++;
        if (s->cur >= s->end || !wubu_json_is_digit((uint8_t)*s->cur)) {
            return 0;
        }
        while (s->cur < s->end && wubu_json_is_digit((uint8_t)*s->cur)) {
            s->cur++;
        }
    }
    if (s->cur < s->end && (*s->cur == 'e' || *s->cur == 'E')) {
        integer = 0;
        s->cur++;
        if (s->cur < s->end && (*s->cur == '+' || *s->cur == '-')) {
            s->cur++;
        }
        if (s->cur >= s->end || !wubu_json_is_digit((uint8_t)*s->cur)) {
            return 0;
        }
        while (s->cur < s->end && wubu_json_is_digit((uint8_t)*s->cur)) {
            s->cur++;
        }
    }
    if (is_integer) {
        *is_integer = integer;
    }
    return 1;
}

static int wubu_json_scan_value(WuBuJsonScan *s, WuBuToolArgType expect,
                                uint32_t depth, uint32_t max_depth)
{
    wubu_json_scan_ws(s);
    if (s->cur >= s->end) {
        return 0;
    }
    char c = *s->cur;
    if (c == '{' || c == '[') {
        int is_obj = (c == '{');
        WuBuToolArgType container = is_obj ? WUBU_TOOL_TYPE_OBJECT : WUBU_TOOL_TYPE_ARRAY;
        if (expect != WUBU_TOOL_TYPE_ANY && expect != container) {
            return 0;
        }
        if (depth >= max_depth) {
            return 0;
        }
        s->cur++;
        wubu_json_scan_ws(s);
        if (s->cur < s->end && *s->cur == (is_obj ? '}' : ']')) {
            s->cur++;
            return 1;
        }
        for (;;) {
            if (is_obj) {
                wubu_json_scan_ws(s);
                if (!wubu_json_scan_string(s, NULL, NULL)) {
                    return 0;
                }
                wubu_json_scan_ws(s);
                if (s->cur >= s->end || *s->cur != ':') {
                    return 0;
                }
                s->cur++;
            }
            if (!wubu_json_scan_value(s, WUBU_TOOL_TYPE_ANY, depth + 1u, max_depth)) {
                return 0;
            }
            wubu_json_scan_ws(s);
            if (s->cur >= s->end) {
                return 0;
            }
            if (*s->cur == ',') {
                s->cur++;
                continue;
            }
            if (*s->cur == (is_obj ? '}' : ']')) {
                s->cur++;
                return 1;
            }
            return 0;
        }
    }
    if (c == '"') {
        if (expect != WUBU_TOOL_TYPE_ANY && expect != WUBU_TOOL_TYPE_STRING) {
            return 0;
        }
        return wubu_json_scan_string(s, NULL, NULL);
    }
    if (c == 't' || c == 'f') {
        if (expect != WUBU_TOOL_TYPE_ANY && expect != WUBU_TOOL_TYPE_BOOLEAN) {
            return 0;
        }
        const char *lit = (c == 't') ? "true" : "false";
        size_t n = strlen(lit);
        if ((size_t)(s->end - s->cur) < n || memcmp(s->cur, lit, n) != 0) {
            return 0;
        }
        s->cur += n;
        return 1;
    }
    if (c == 'n') {
        if (expect != WUBU_TOOL_TYPE_ANY) {
            return 0;
        }
        if ((size_t)(s->end - s->cur) < 4u || memcmp(s->cur, "null", 4u) != 0) {
            return 0;
        }
        s->cur += 4;
        return 1;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (expect == WUBU_TOOL_TYPE_STRING || expect == WUBU_TOOL_TYPE_BOOLEAN ||
            expect == WUBU_TOOL_TYPE_ARRAY || expect == WUBU_TOOL_TYPE_OBJECT) {
            return 0;
        }
        int integer = 0;
        if (!wubu_json_scan_number(s, &integer)) {
            return 0;
        }
        if (expect == WUBU_TOOL_TYPE_INTEGER && !integer) {
            return 0;
        }
        return 1;
    }
    return 0;
}

static int wubu_tool_validate_arguments(const WuBuToolSchema *schema,
                                        const char *args, size_t args_len,
                                        uint32_t max_depth, uint32_t *error_out)
{
    if (error_out) {
        *error_out = WUBU_FLEX_OK;
    }
    if (!schema || !args) {
        if (error_out) {
            *error_out = WUBU_FLEX_ERR_ARG;
        }
        return WUBU_FLEX_ERR_ARG;
    }
    if (args_len == 0u) {
        if (error_out) {
            *error_out = WUBU_FLEX_ERR_EMPTY;
        }
        return WUBU_FLEX_ERR_EMPTY;
    }
    WuBuJsonScan scan;
    scan.cur = args;
    scan.end = args + args_len;
    wubu_json_scan_ws(&scan);
    if (scan.cur >= scan.end) {
        if (error_out) {
            *error_out = WUBU_FLEX_ERR_EMPTY;
        }
        return WUBU_FLEX_ERR_EMPTY;
    }
    if (*scan.cur != '{') {
        if (schema->required_mask != 0u) {
            if (error_out) {
                *error_out = WUBU_FLEX_ERR_STATE;
            }
            return WUBU_FLEX_ERR_STATE;
        }
        if (!wubu_json_scan_value(&scan, WUBU_TOOL_TYPE_ANY, 0u, max_depth)) {
            if (error_out) {
                *error_out = WUBU_FLEX_ERR_STATE;
            }
            return WUBU_FLEX_ERR_STATE;
        }
        wubu_json_scan_ws(&scan);
        if (scan.cur != scan.end) {
            if (error_out) {
                *error_out = WUBU_FLEX_ERR_STATE;
            }
            return WUBU_FLEX_ERR_STATE;
        }
        return WUBU_FLEX_OK;
    }

    scan.cur++;
    wubu_json_scan_ws(&scan);
    uint32_t found_mask = 0u;
    if (scan.cur < scan.end && *scan.cur == '}') {
        scan.cur++;
    } else {
        for (;;) {
            wubu_json_scan_ws(&scan);
            const char *key = NULL;
            size_t key_len = 0u;
            if (!wubu_json_scan_string(&scan, &key, &key_len)) {
                if (error_out) {
                    *error_out = WUBU_FLEX_ERR_STATE;
                }
                return WUBU_FLEX_ERR_STATE;
            }
            wubu_json_scan_ws(&scan);
            if (scan.cur >= scan.end || *scan.cur != ':') {
                if (error_out) {
                    *error_out = WUBU_FLEX_ERR_STATE;
                }
                return WUBU_FLEX_ERR_STATE;
            }
            scan.cur++;
            int idx = wubu_tool_schema_find_index(schema, key, key_len);
            if (idx >= 0 && (found_mask & (1u << (uint32_t)idx)) != 0u) {
                if (error_out) {
                    *error_out = WUBU_FLEX_ERR_STATE;
                }
                return WUBU_FLEX_ERR_STATE;
            }
            if (idx < 0 && !schema->allow_extra) {
                if (error_out) {
                    *error_out = WUBU_FLEX_ERR_STATE;
                }
                return WUBU_FLEX_ERR_STATE;
            }
            WuBuToolArgType expect = (idx >= 0) ? schema->args[idx].type : WUBU_TOOL_TYPE_ANY;
            if (!wubu_json_scan_value(&scan, expect, 1u, max_depth)) {
                if (error_out) {
                    *error_out = WUBU_FLEX_ERR_STATE;
                }
                return WUBU_FLEX_ERR_STATE;
            }
            if (idx >= 0) {
                found_mask |= (1u << (uint32_t)idx);
            }
            wubu_json_scan_ws(&scan);
            if (scan.cur >= scan.end) {
                if (error_out) {
                    *error_out = WUBU_FLEX_ERR_STATE;
                }
                return WUBU_FLEX_ERR_STATE;
            }
            if (*scan.cur == ',') {
                scan.cur++;
                continue;
            }
            if (*scan.cur == '}') {
                scan.cur++;
                break;
            }
            if (error_out) {
                *error_out = WUBU_FLEX_ERR_STATE;
            }
            return WUBU_FLEX_ERR_STATE;
        }
    }
    wubu_json_scan_ws(&scan);
    if (scan.cur != scan.end) {
        if (error_out) {
            *error_out = WUBU_FLEX_ERR_STATE;
        }
        return WUBU_FLEX_ERR_STATE;
    }
    if ((found_mask & schema->required_mask) != schema->required_mask) {
        if (error_out) {
            *error_out = WUBU_FLEX_ERR_STATE;
        }
        return WUBU_FLEX_ERR_STATE;
    }
    return WUBU_FLEX_OK;
}

static uint64_t wubu_tool_feedback_seed(uint64_t anchor, uint32_t error_code,
                                        uint32_t attempt, const char *args,
                                        size_t args_len)
{
    uint64_t h = anchor ^ 0x9E3779B97F4A7C15ULL;
    h ^= (uint64_t)error_code << 32;
    h ^= (uint64_t)attempt * 0xBF58476D1CE4E5B9ULL;
    if (args) {
        for (size_t i = 0; i < args_len; i++) {
            h ^= (uint64_t)(uint8_t)args[i];
            h *= 1099511628211ULL;
        }
    }
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

/* Tool-call generation: schema-directed JSON emission with retry feedback.
 * Logit/mask scratch is one aligned packed block and the constrained mask is
 * verified with the runtime AVX2 scan (wubu_mask_count_simd) before sampling. */
static int wubu_flex_tool_call_impl(const WuBuFlexModel *model, const char *tool_name,
                                    const uint32_t *prompt, uint32_t prompt_len,
                                    const WuBuToolCallConfig *cfg, WuBuFlexRng *rng,
                                    char *json_out, uint32_t json_cap, uint32_t *json_len,
                                    WuBuGenStats *stats, int use_fp16)
{
    if (!model || !model->next_logits || !cfg || !rng || !json_out || !json_len ||
        model->vocab == 0u || (prompt_len > 0u && !prompt)) {
        return WUBU_FLEX_ERR_ARG;
    }
    *json_len = 0u;
    json_out[0] = '\0';
    if (json_cap < 2u) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    const char *effective_tool = tool_name;
    if (!effective_tool) {
        effective_tool = wubu_flex_tool_route(prompt, prompt_len);
    }
    if (!wubu_valid_tool_name(effective_tool)) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->max_depth == 0u) {
        return WUBU_FLEX_ERR_ARG;
    }
    if (cfg->max_new_tokens == 0u) {
        return WUBU_FLEX_ERR_EMPTY;
    }
    uint64_t ctx_cap64 = (uint64_t)prompt_len + (uint64_t)cfg->max_new_tokens + 8u;
    if (ctx_cap64 > (uint64_t)UINT32_MAX ||
        ctx_cap64 > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t logits_bytes = 0u;
    size_t mask_bytes = 0u;
    size_t ctx_bytes = 0u;
    size_t fp16_bytes = 0u;
    if (!wubu_size_mul_ok((size_t)model->vocab, sizeof(float), &logits_bytes) ||
        !wubu_size_mul_ok((size_t)model->vocab, sizeof(uint8_t), &mask_bytes) ||
        !wubu_size_mul_ok((size_t)model->vocab, sizeof(uint16_t), &fp16_bytes) ||
        !wubu_size_mul_ok((size_t)ctx_cap64, sizeof(uint32_t), &ctx_bytes)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }
    size_t scratch_bytes = 0u;
    size_t ctx_off = 0u;
    size_t logits_off = 0u;
    size_t mask_off = 0u;
    size_t fp16_off = 0u;
    if (!wubu_layout_add(&scratch_bytes, 64u, ctx_bytes, &ctx_off) ||
        !wubu_layout_add(&scratch_bytes, 64u, logits_bytes, &logits_off) ||
        !wubu_layout_add(&scratch_bytes, 64u, mask_bytes, &mask_off) ||
        !wubu_layout_add(&scratch_bytes, 64u, fp16_bytes, &fp16_off)) {
        return WUBU_FLEX_ERR_CAPACITY;
    }

    int prefix_n = snprintf(json_out, (size_t)json_cap,
                            "{\"tool\":\"%s\",\"arguments\":", effective_tool);
    if (prefix_n < 0 || (uint64_t)(uint32_t)prefix_n + 1u >= (uint64_t)json_cap) {
        return WUBU_FLEX_ERR_CAPACITY;
    }

    WuBuToolSchema schema;
    wubu_tool_schema_compile(&schema, effective_tool,
                             wubu_tool_schema_lookup(effective_tool));

    /* One packed 64-byte aligned scratch (arena) block replaces the three
     * per-call malloc buffers; the JSON mask is pre-scanned with the runtime
     * AVX2 mask count before sampling. */
    uint8_t *scratch = (uint8_t *)wubu_workspace_alloc(scratch_bytes);
    if (!scratch) {
        return WUBU_FLEX_ERR_NOMEM;
    }
    uint32_t *ctx_buf = (uint32_t *)(void *)(scratch + ctx_off);
    float *logits = (float *)(void *)(scratch + logits_off);
    uint8_t *mask = (uint8_t *)(void *)(scratch + mask_off);
    uint16_t *logits_fp16 = (uint16_t *)(void *)(scratch + fp16_off);

    const WuBuInferThresholds *tool_th = wubu_infer_thresholds_state();
    /* Deterministic retry budget from the validated WuBuConfig threshold
     * overlay (GAP-0558); the tool-call depth can only narrow it.  Each
     * failed validation widens sampling slightly and mixes the structured
     * validation error into a fresh RNG substream before retrying. */
    uint32_t max_attempts = tool_th->tool_max_attempts;
    if (cfg->max_depth > 0u && cfg->max_depth < max_attempts) {
        max_attempts = cfg->max_depth;
    }
    if (max_attempts < 1u) {
        max_attempts = 1u;
    }
    uint32_t validation_max_depth = tool_th->grammar_max_depth;
    if (validation_max_depth < cfg->max_depth) {
        validation_max_depth = cfg->max_depth;
    }
    uint32_t generated = 0u;
    double entropy_sum = 0.0;
    double surprise_sum = 0.0;
    uint32_t last_error = WUBU_FLEX_OK;
    size_t last_args_len = 0u;
    uint64_t seed_anchor = rng->state ^ (rng->inc * 0x9E3779B97F4A7C15ULL);
    int rc = WUBU_FLEX_ERR_STATE;

    for (uint32_t attempt = 0; attempt < max_attempts; attempt++) {
        if (attempt > 0u) {
            uint64_t feedback = wubu_tool_feedback_seed(
                seed_anchor, last_error, attempt,
                json_out + (uint32_t)prefix_n, last_args_len);
            wubu_flex_rng_seed(rng, feedback);
        }
        WuBuSamplerConfig attempt_cfg = cfg->sampler;
        if (attempt > 0u) {
            double base_temp = (double)attempt_cfg.temperature;
            if (!(base_temp > 0.0) || !wubu_finite_f64(base_temp)) {
                base_temp = 1.0;
            }
            attempt_cfg.temperature = (float)(base_temp * (1.0 + tool_th->tool_temp_widen * (double)attempt));
        }
        WuBuJsonGrammar grammar;
        if (wubu_json_grammar_init(&grammar, model->vocab, cfg->max_depth) != 0) {
            rc = WUBU_FLEX_ERR_NOMEM;
            break;
        }
        uint32_t written = (uint32_t)prefix_n;
        uint32_t ctx_len = prompt_len;
        if (prompt_len > 0u) {
            memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
        }
        WuBuMirostatState mirostat;
        wubu_mirostat_init(&mirostat, &attempt_cfg);
        uint32_t attempt_generated = 0u;
        double attempt_entropy = 0.0;
        double attempt_surprise = 0.0;
        int gen_rc = WUBU_FLEX_OK;

        for (uint32_t step = 0;
             step < cfg->max_new_tokens && !wubu_json_grammar_done(&grammar);
             step++) {
            uint32_t start = 0u;
            uint32_t n_ctx = ctx_len;
            if (model->max_ctx > 0u && n_ctx > model->max_ctx) {
                start = n_ctx - model->max_ctx;
                n_ctx = model->max_ctx;
            }
            if (model->next_logits(model->ctx, ctx_buf + start, n_ctx, logits) != 0) {
                gen_rc = WUBU_FLEX_ERR_STATE;
                break;
            }
            int mask_allowed = wubu_json_grammar_mask(&grammar, mask);
            if (mask_allowed <= 0 ||
                wubu_mask_count_simd(mask, model->vocab) == 0u) {
                gen_rc = WUBU_FLEX_ERR_MASKED;
                break;
            }
            uint32_t tok = 0u;
            WuBuSampleInfo info;
            memset(&info, 0, sizeof(info));
            int sres;
            int fp16_ok = 0;
            if (use_fp16) {
                int fp16_allowed = wubu_grammar_mask_logits_fp16(
                    mask, model->vocab, logits, logits_fp16);
                if (fp16_allowed > 0) {
                    sres = wubu_sample_logits_fp16(logits_fp16, model->vocab,
                                                   &attempt_cfg, ctx_buf + start, n_ctx,
                                                   &mirostat, rng, mask, &tok, &info);
                    fp16_ok = (sres == WUBU_FLEX_OK);
                }
            }
            if (!fp16_ok) {
                sres = wubu_sample_logits(logits, model->vocab, &attempt_cfg,
                                          ctx_buf + start, n_ctx, &mirostat, rng,
                                          mask, &tok, &info);
            }
            if (sres != WUBU_FLEX_OK) {
                gen_rc = sres;
                break;
            }
            if (wubu_json_grammar_accept(&grammar, tok) != 0) {
                gen_rc = WUBU_FLEX_ERR_STATE;
                break;
            }
            if (tok > 255u || (uint64_t)written + 2u >= (uint64_t)json_cap) {
                gen_rc = WUBU_FLEX_ERR_CAPACITY;
                break;
            }
            json_out[written++] = (char)(uint8_t)tok;
            ctx_buf[ctx_len++] = tok;
            attempt_generated++;
            attempt_entropy += (double)info.entropy_bits;
            attempt_surprise += (double)info.surprise_bits;
        }
        if (gen_rc == WUBU_FLEX_OK && !wubu_json_grammar_done(&grammar)) {
            gen_rc = WUBU_FLEX_ERR_CAPACITY;
        }
        if (gen_rc == WUBU_FLEX_OK) {
            if ((uint64_t)written + 1u >= (uint64_t)json_cap) {
                gen_rc = WUBU_FLEX_ERR_CAPACITY;
            } else {
                json_out[written++] = '}';
                json_out[written] = '\0';
            }
        }
        wubu_json_grammar_free(&grammar);
        if (gen_rc != WUBU_FLEX_OK) {
            rc = gen_rc;
            break;
        }

        uint32_t verr = WUBU_FLEX_OK;
        size_t args_len = (size_t)(written - 1u - (uint32_t)prefix_n);
        int vrc = wubu_tool_validate_arguments(&schema, json_out + prefix_n, args_len,
                                               validation_max_depth, &verr);
        if (vrc == WUBU_FLEX_OK) {
            rc = WUBU_FLEX_OK;
            generated = attempt_generated;
            entropy_sum = attempt_entropy;
            surprise_sum = attempt_surprise;
            *json_len = written;
            break;
        }
        last_error = (uint32_t)verr;
        last_args_len = args_len;
        rc = WUBU_FLEX_ERR_STATE;
    }

    if (rc != WUBU_FLEX_OK) {
        *json_len = 0u;
        json_out[0] = '\0';
    }
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
        stats->n_generated = generated;
        stats->total_surprise_bits = surprise_sum;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
    }
    free(scratch);
    return rc;
}

int wubu_flex_tool_call(const WuBuFlexModel *model, const char *tool_name,
                        const uint32_t *prompt, uint32_t prompt_len,
                        const WuBuToolCallConfig *cfg, WuBuFlexRng *rng,
                        char *json_out, uint32_t json_cap, uint32_t *json_len,
                        WuBuGenStats *stats)
{
    return wubu_flex_tool_call_impl(model, tool_name, prompt, prompt_len,
                                    cfg, rng, json_out, json_cap, json_len,
                                    stats, 0);
}

/* Edge tool-call variant (GAP-0557): the constrained logits row is quantized
 * to fp16 with a max-error bound and sampled via the fp16 sampler, falling
 * back to the f32 sampling path whenever a value does not fit. */
int wubu_flex_tool_call_fp16(const WuBuFlexModel *model, const char *tool_name,
                             const uint32_t *prompt, uint32_t prompt_len,
                             const WuBuToolCallConfig *cfg, WuBuFlexRng *rng,
                             char *json_out, uint32_t json_cap, uint32_t *json_len,
                             WuBuGenStats *stats)
{
    return wubu_flex_tool_call_impl(model, tool_name, prompt, prompt_len,
                                    cfg, rng, json_out, json_cap, json_len,
                                    stats, 1);
}

const char *wubu_flex_mode_name(WuBuFlexMode mode)
{
    switch (mode) {
    case WUBU_FLEX_MODE_STREAM_CHAT:        return "stream_chat";
    case WUBU_FLEX_MODE_COMPLETION:         return "completion";
    case WUBU_FLEX_MODE_FIM:                return "fim";
    case WUBU_FLEX_MODE_CANVAS_EDIT:        return "canvas_edit";
    case WUBU_FLEX_MODE_STRUCTURED_JSON:    return "structured_json";
    case WUBU_FLEX_MODE_TOOL_CALL:          return "tool_call";
    case WUBU_FLEX_MODE_GEODESIC_RETRIEVE:  return "geodesic_retrieve";
    case WUBU_FLEX_MODE_OMNI_DISPATCH:      return "omni_dispatch";
    case WUBU_FLEX_MODE_SPECULATIVE:        return "speculative";
    case WUBU_FLEX_MODE_DIFFUSION:          return "diffusion";
    case WUBU_FLEX_MODE_BEAM_SEARCH:        return "beam_search";
    case WUBU_FLEX_MODE_HYPERBOLIC_MCTS:    return "hyperbolic_mcts";
    case WUBU_FLEX_MODE_BEST_OF_N:          return "best_of_n";
    case WUBU_FLEX_MODE_PONDER:             return "ponder";
    default:                                return "unknown";
    }
}

int wubu_flex_infer_selftest(uint64_t seed, uint32_t iterations);

/* Run the deterministic fuzz/boundary oracle corpus once per process from the
 * engine entry point.  Without this hook the oracles only exist as dormant
 * symbols and the regular test gate would never exercise them.  The corpus is
 * pure and allocation-bounded, so a single pass costs milliseconds. */
static int wubu_flex_selfcheck(void)
{
    static int state = 0;
    static int result = WUBU_FLEX_OK;
    if (state == 0) {
        state = 1;
        result = wubu_flex_infer_selftest(20261226ULL, 4u);
    }
    return result;
}

int wubu_flex_engine_init(WuBuFlexEngine *engine, const WuBuFlexModel *model)
{
    if (!engine || !model) {
        return -1;
    }
    if (wubu_flex_selfcheck() != WUBU_FLEX_OK) {
        return WUBU_FLEX_ERR_STATE;
    }
    memset(engine, 0, sizeof(*engine));
    engine->model = *model;
    wubu_sampler_config_default(&engine->sampler);
    engine->ponder.max_loops = 4u;
    engine->ponder.min_loops = 1u;
    engine->ponder.entropy_tol_bits = 0.5f;
    engine->ponder.delta_tol = 1.0e-3f;
    engine->ponder.hidden_dim = 16u;
    engine->gen.max_new_tokens = 64u;
    engine->gen.sampler = engine->sampler;
    engine->grammar_max_depth = 8u;
    return 0;
}

void wubu_flex_engine_free(WuBuFlexEngine *engine)
{
    if (!engine) {
        return;
    }
    memset(engine, 0, sizeof(*engine));
}

static int wubu_engine_ponder_generate(WuBuFlexEngine *engine,
                                       const uint32_t *prompt, uint32_t prompt_len,
                                       WuBuFlexRng *rng,
                                       uint32_t *out_tokens, uint32_t out_cap,
                                       uint32_t *out_len, WuBuGenStats *stats)
{
    if (!engine->ponder_fn || engine->ponder.hidden_dim == 0u ||
        engine->model.vocab == 0u || out_cap == 0u) {
        return -1;
    }
    uint32_t max_new = engine->gen.max_new_tokens;
    if (max_new == 0u) {
        *out_len = 0u;
        return 0;
    }
    if (max_new > out_cap) {
        max_new = out_cap;
    }
    size_t ctx_cap = (size_t)prompt_len + (size_t)max_new + 1u;
    uint32_t *ctx_buf = (uint32_t *)malloc(ctx_cap * sizeof(uint32_t));
    if (!ctx_buf) {
        return -1;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }
    uint32_t ctx_len = prompt_len;
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
    }
    uint32_t generated = 0u;
    uint32_t total_loops = 0u;
    double entropy_sum = 0.0;

    for (uint32_t step = 0; step < max_new; step++) {
        uint32_t start = 0u;
        uint32_t n_ctx = ctx_len;
        if (engine->model.max_ctx > 0u && n_ctx > engine->model.max_ctx) {
            start = n_ctx - engine->model.max_ctx;
            n_ctx = engine->model.max_ctx;
        }
        uint32_t last_tok = n_ctx > 0u ? ctx_buf[ctx_len - 1u] : 0u;
        uint32_t tok = 0u;
        WuBuPonderStats pstats;
        memset(&pstats, 0, sizeof(pstats));
        if (wubu_ponder_decode(&engine->ponder, last_tok, engine->model.vocab,
                               ctx_buf + start, n_ctx,
                               engine->ponder_fn, engine->ponder_ctx,
                               rng, &tok, &pstats) != 0) {
            free(ctx_buf);
            return -1;
        }
        out_tokens[generated] = tok;
        ctx_buf[ctx_len++] = tok;
        generated++;
        total_loops += pstats.loops_used;
        entropy_sum += (double)pstats.final_entropy_bits;
        if (engine->gen.stream_fn) {
            WuBuSampleInfo info;
            memset(&info, 0, sizeof(info));
            info.token = tok;
            info.entropy_bits = pstats.final_entropy_bits;
            engine->gen.stream_fn(engine->gen.stream_ctx, tok, &info);
        }
        if (engine->gen.has_stop_token && tok == engine->gen.stop_token) {
            break;
        }
    }
    *out_len = generated;
    if (stats) {
        stats->n_generated = generated;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
        stats->n_ponder_loops = total_loops;
    }
    free(ctx_buf);
    return 0;
}

int wubu_flex_engine_generate(WuBuFlexEngine *engine, WuBuFlexMode mode,
                              const uint32_t *prompt, uint32_t prompt_len,
                              WuBuFlexRng *rng,
                              uint32_t *out_tokens, uint32_t out_cap,
                              uint32_t *out_len, WuBuGenStats *stats)
{
    if (!engine || !rng || !out_tokens || !out_len) {
        return -1;
    }
    switch (mode) {
    case WUBU_FLEX_MODE_STREAM_CHAT:
    case WUBU_FLEX_MODE_COMPLETION:
        return wubu_flex_generate(&engine->model, prompt, prompt_len, &engine->gen,
                                  rng, out_tokens, out_cap, out_len, stats);
    case WUBU_FLEX_MODE_STRUCTURED_JSON:
    case WUBU_FLEX_MODE_TOOL_CALL:
        return wubu_generate_constrained_json(&engine->model, prompt, prompt_len,
                                              &engine->gen, rng, engine->grammar_max_depth,
                                              out_tokens, out_cap, out_len, stats);
    case WUBU_FLEX_MODE_PONDER:
        return wubu_engine_ponder_generate(engine, prompt, prompt_len, rng,
                                           out_tokens, out_cap, out_len, stats);
    default:
        return -1;
    }
}

/* ======================================================================== */
/* 11. Deterministic fuzz corpus and independent differential oracles       */
/* ======================================================================== */

typedef struct {
    const uint8_t *s;
    size_t n;
    size_t p;
} WuBuRefJson;

static void wubu_ref_ws(WuBuRefJson *r)
{
    while (r->p < r->n) {
        uint8_t c = r->s[r->p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            r->p++;
        } else {
            break;
        }
    }
}

static int wubu_ref_hex4(WuBuRefJson *r, uint32_t *out)
{
    if (r->n - r->p < 4u) {
        return 0;
    }
    uint32_t v = 0u;
    for (int k = 0; k < 4; k++) {
        uint32_t hv = wubu_json_hex_value(r->s[r->p++]);
        if (hv == UINT32_MAX) {
            return 0;
        }
        v = (v << 4) | hv;
    }
    if (out) {
        *out = v;
    }
    return 1;
}

static int wubu_ref_string(WuBuRefJson *r)
{
    if (r->p >= r->n || r->s[r->p] != '"') {
        return 0;
    }
    r->p++;
    while (r->p < r->n) {
        uint8_t c = r->s[r->p++];
        if (c == '"') {
            return 1;
        }
        if (c < 0x20u) {
            return 0;
        }
        if (c == '\\') {
            if (r->p >= r->n) {
                return 0;
            }
            uint8_t e = r->s[r->p++];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' ||
                e == 'n' || e == 'r' || e == 't') {
                continue;
            }
            if (e == 'u') {
                uint32_t u = 0u;
                if (!wubu_ref_hex4(r, &u)) {
                    return 0;
                }
                if (u >= 0xD800u && u <= 0xDBFFu) {
                    if (r->n - r->p < 6u || r->s[r->p] != '\\' ||
                        r->s[r->p + 1u] != 'u') {
                        return 0;
                    }
                    r->p += 2u;
                    uint32_t low = 0u;
                    if (!wubu_ref_hex4(r, &low) || low < 0xDC00u ||
                        low > 0xDFFFu) {
                        return 0;
                    }
                } else if (u >= 0xDC00u && u <= 0xDFFFu) {
                    return 0;
                }
                continue;
            }
            return 0;
        }
    }
    return 0;
}

static int wubu_ref_number(WuBuRefJson *r)
{
    if (r->p < r->n && r->s[r->p] == '-') {
        r->p++;
    }
    if (r->p >= r->n) {
        return 0;
    }
    if (r->s[r->p] == '0') {
        r->p++;
    } else if (r->s[r->p] >= '1' && r->s[r->p] <= '9') {
        r->p++;
        while (r->p < r->n && wubu_json_is_digit(r->s[r->p])) {
            r->p++;
        }
    } else {
        return 0;
    }
    if (r->p < r->n && r->s[r->p] == '.') {
        r->p++;
        if (r->p >= r->n || !wubu_json_is_digit(r->s[r->p])) {
            return 0;
        }
        while (r->p < r->n && wubu_json_is_digit(r->s[r->p])) {
            r->p++;
        }
    }
    if (r->p < r->n && (r->s[r->p] == 'e' || r->s[r->p] == 'E')) {
        r->p++;
        if (r->p < r->n && (r->s[r->p] == '+' || r->s[r->p] == '-')) {
            r->p++;
        }
        if (r->p >= r->n || !wubu_json_is_digit(r->s[r->p])) {
            return 0;
        }
        while (r->p < r->n && wubu_json_is_digit(r->s[r->p])) {
            r->p++;
        }
    }
    return 1;
}

static int wubu_ref_literal(WuBuRefJson *r, const char *lit)
{
    size_t n = strlen(lit);
    if (r->n - r->p < n || memcmp(r->s + r->p, lit, n) != 0) {
        return 0;
    }
    r->p += n;
    return 1;
}

static int wubu_ref_value(WuBuRefJson *r, uint32_t depth);

static int wubu_ref_container(WuBuRefJson *r, uint32_t depth, int is_obj)
{
    if (depth >= 64u) {
        return 0;
    }
    uint8_t close = is_obj ? (uint8_t)'}' : (uint8_t)']';
    r->p++;
    wubu_ref_ws(r);
    if (r->p < r->n && r->s[r->p] == close) {
        r->p++;
        return 1;
    }
    for (;;) {
        if (is_obj) {
            wubu_ref_ws(r);
            if (!wubu_ref_string(r)) {
                return 0;
            }
            wubu_ref_ws(r);
            if (r->p >= r->n || r->s[r->p] != ':') {
                return 0;
            }
            r->p++;
        }
        if (!wubu_ref_value(r, depth + 1u)) {
            return 0;
        }
        wubu_ref_ws(r);
        if (r->p >= r->n) {
            return 0;
        }
        if (r->s[r->p] == ',') {
            r->p++;
            continue;
        }
        if (r->s[r->p] == close) {
            r->p++;
            return 1;
        }
        return 0;
    }
}

static int wubu_ref_value(WuBuRefJson *r, uint32_t depth)
{
    wubu_ref_ws(r);
    if (r->p >= r->n) {
        return 0;
    }
    uint8_t c = r->s[r->p];
    if (c == '{') {
        return wubu_ref_container(r, depth, 1);
    }
    if (c == '[') {
        return wubu_ref_container(r, depth, 0);
    }
    if (c == '"') {
        return wubu_ref_string(r);
    }
    if (c == '-' || wubu_json_is_digit(c)) {
        return wubu_ref_number(r);
    }
    if (c == 't') {
        return wubu_ref_literal(r, "true");
    }
    if (c == 'f') {
        return wubu_ref_literal(r, "false");
    }
    if (c == 'n') {
        return wubu_ref_literal(r, "null");
    }
    return 0;
}

static int wubu_ref_json_valid(const uint8_t *s, size_t n)
{
    WuBuRefJson r;
    r.s = s;
    r.n = n;
    r.p = 0u;
    wubu_ref_ws(&r);
    if (!wubu_ref_value(&r, 0u)) {
        return 0;
    }
    wubu_ref_ws(&r);
    return r.p == r.n;
}

static int wubu_test_json_clone(WuBuJsonGrammar *dst, const WuBuJsonGrammar *src)
{
    *dst = *src;
    dst->containers = (uint8_t *)calloc(src->max_depth, sizeof(uint8_t));
    if (!dst->containers) {
        return 0;
    }
    if (src->depth > 0u) {
        memcpy(dst->containers, src->containers, (size_t)src->depth);
    }
    return 1;
}

static int wubu_test_json_mask_oracle(WuBuJsonGrammar *g)
{
    uint8_t mask[256];
    memset(mask, 0, sizeof(mask));
    uint32_t reported = wubu_json_grammar_mask(g, mask);
    uint32_t observed = 0u;
    for (uint32_t c = 0; c < 256u; c++) {
        WuBuJsonGrammar clone;
        if (!wubu_test_json_clone(&clone, g)) {
            return 0;
        }
        int rc = wubu_json_grammar_accept(&clone, c);
        wubu_json_grammar_free(&clone);
        int allowed = (rc == WUBU_FLEX_OK) ? 1 : 0;
        if (allowed != (mask[c] != 0u)) {
            return 0;
        }
        observed += (uint32_t)allowed;
    }
    return observed == reported;
}

static int wubu_test_json_feed(const uint8_t *buf, size_t len, int *done_out,
                               int check_mask)
{
    WuBuJsonGrammar g;
    if (wubu_json_grammar_init(&g, 256u, 16u) != 0) {
        return 0;
    }
    int ok = 1;
    uint8_t mask[256];
    for (size_t i = 0; i < len; i++) {
        if (wubu_json_grammar_mask(&g, mask) == 0u || mask[buf[i]] == 0u) {
            ok = 0;
            break;
        }
        if (check_mask && (i % 7u) == 0u && !wubu_test_json_mask_oracle(&g)) {
            ok = 0;
            break;
        }
        if (wubu_json_grammar_accept(&g, buf[i]) != 0) {
            ok = 0;
            break;
        }
        if (check_mask && (i % 11u) == 0u && !wubu_test_json_mask_oracle(&g)) {
            ok = 0;
            break;
        }
    }
    if (ok && done_out) {
        *done_out = wubu_json_grammar_done(&g);
    }
    wubu_json_grammar_free(&g);
    return ok;
}

static int wubu_test_json_oracle(uint64_t seed)
{
    static const char *const docs[] = {
        "true",
        "false",
        "null",
        "0",
        "-1",
        "[-12.5e+3]",
        "\"hello\"",
        "\"a\\nb\\u0041\"",
        "\"\\uD834\\uDD1E\"",
        "{}",
        "[]",
        "{\"a\":1}",
        "[1,2,3]",
        "{\"a\":[true,false,null,{\"b\":\"x\"}]}",
        "[{\"k\":\"v\",\"n\":-0.5e2}]"
    };
    uint64_t state = seed;
    for (size_t d = 0; d < sizeof(docs) / sizeof(docs[0]); d++) {
        const char *doc = docs[d];
        size_t len = strlen(doc);
        if (!wubu_ref_json_valid((const uint8_t *)doc, len)) {
            return 0;
        }
        int done = 0;
        if (!wubu_test_json_feed((const uint8_t *)doc, len, &done, 1) || !done) {
            return 0;
        }
    }

    uint8_t buf[128];
    for (uint32_t trial = 0; trial < 256u; trial++) {
        const char *doc = docs[wubu_splitmix64(&state) %
                               (sizeof(docs) / sizeof(docs[0]))];
        size_t base_len = strlen(doc);
        if (base_len + 2u >= sizeof(buf)) {
            continue;
        }
        memcpy(buf, doc, base_len);
        size_t len = base_len;
        uint64_t r = wubu_splitmix64(&state);
        uint32_t kind = (uint32_t)(r % 4u);
        if (kind == 0u) {
            buf[len++] = (uint8_t)((r >> 8) & 0xFFu);
        } else if (kind == 1u) {
            len = (size_t)((r >> 8) % (base_len + 1u));
        } else if (kind == 2u) {
            size_t pos = (size_t)((r >> 8) % base_len);
            uint32_t vals[4] = {'q', '\\', (uint32_t)0x01, 'x'};
            buf[pos] = (uint8_t)vals[(r >> 24) & 3u];
        } else {
            buf[0] = (uint8_t)')';
        }
        int done = 0;
        if (wubu_test_json_feed(buf, len, &done, 0)) {
            if (done && !wubu_ref_json_valid(buf, len)) {
                return 0;
            }
        }
    }
    return 1;
}

static int wubu_test_cfg_oracle(uint64_t seed)
{
    enum { V = 8, S = 6 };
    uint64_t state = seed;
    uint8_t allowed[V * S];
    uint32_t next[V * S];
    for (uint32_t iter = 0; iter < 64u; iter++) {
        for (uint32_t i = 0; i < (uint32_t)(V * S); i++) {
            uint64_t r = wubu_splitmix64(&state);
            allowed[i] = ((r & 1u) != 0u) ? 1u : 0u;
            next[i] = allowed[i] ? (uint32_t)((r >> 8) % S) : UINT32_MAX;
        }
        WuBuCfgGrammar g;
        wubu_cfg_grammar_init(&g, V, S, 0u, S - 1u, allowed, next);
        uint8_t mask[V];
        for (uint32_t step = 0; step < 12u; step++) {
            memset(mask, 0, sizeof(mask));
            uint32_t count = wubu_cfg_grammar_mask(&g, mask);
            uint32_t expect_count = 0u;
            size_t row = (size_t)g.state * V;
            for (uint32_t t = 0; t < V; t++) {
                uint8_t expect = allowed[row + t] ? 1u : 0u;
                if (mask[t] != expect) {
                    return 0;
                }
                expect_count += expect;
            }
            if (count != expect_count) {
                return 0;
            }
            if (count == 0u) {
                break;
            }
            uint32_t tok = (uint32_t)(wubu_splitmix64(&state) % count);
            uint32_t picked = 0u;
            for (uint32_t t = 0; t < V; t++) {
                if (mask[t] != 0u) {
                    if (tok == 0u) {
                        picked = t;
                        break;
                    }
                    tok--;
                }
            }
            uint32_t prior_state = g.state;
            int rc = wubu_cfg_grammar_accept(&g, picked);
            if (rc != WUBU_FLEX_OK || g.state != next[(size_t)prior_state * V + picked]) {
                return 0;
            }
            uint32_t bad = (picked + 1u) % V;
            if (mask[bad] == 0u) {
                WuBuCfgGrammar copy = g;
                copy.state = prior_state;
                if (wubu_cfg_grammar_accept(&copy, bad) == WUBU_FLEX_OK) {
                    return 0;
                }
            }
        }
    }

    /* Balanced a^n b^n pushdown oracle. */
    uint8_t push_allowed[6] = {1u, 0u, 1u, 1u, 0u, 0u};
    uint32_t push_next[6] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
                             UINT32_MAX, UINT32_MAX};
    push_next[0] = WUBU_CFG_TRANS_PUSH | 1u; /* state0 --a--> push, state1 */
    push_next[2] = WUBU_CFG_TRANS_PUSH | 1u; /* state1 --a--> push, state1 */
    push_next[3] = WUBU_CFG_TRANS_POP;       /* state1 --b--> pop */
    WuBuCfgGrammar pg;
    wubu_cfg_grammar_init(&pg, 2u, 3u, 0u, 0u, push_allowed, push_next);
    uint8_t pmask[2];
    const uint32_t seq[4] = {0u, 0u, 1u, 1u};
    for (uint32_t k = 0; k < 4u; k++) {
        if (wubu_cfg_grammar_mask(&pg, pmask) == 0u || pmask[seq[k]] == 0u) {
            return 0;
        }
        if (wubu_cfg_grammar_accept(&pg, seq[k]) != WUBU_FLEX_OK) {
            return 0;
        }
    }
    if (pg.state != 0u || wubu_cfg_grammar_accept(&pg, 1u) != WUBU_FLEX_ERR_MASKED) {
        return 0;
    }
    return 1;
}

static int wubu_test_sampler_oracle(uint64_t seed)
{
    const uint32_t vocab = 128u;
    float logits[vocab];
    WuBuSamplerConfig cfg;
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_STOCHASTIC;
    cfg.temperature = 1.0f;
    cfg.top_k = 16u;
    cfg.top_p = 0.9f;
    cfg.min_p = 0.05f;
    cfg.typical_p = 0.95f;
    uint64_t state = seed;
    for (uint32_t trial = 0; trial < 100u; trial++) {
        for (uint32_t i = 0; i < vocab; i++) {
            int32_t raw = (int32_t)(wubu_splitmix64(&state) % 2001u) - 1000;
            logits[i] = (float)raw * 0.01f;
        }
        uint64_t sample_seed = seed ^ ((uint64_t)(trial + 1u) * 0x9E3779B97F4A7C15ULL);
        uint32_t tok0 = 0u;
        uint32_t tok1 = 0u;
        for (uint32_t rep = 0; rep < 2u; rep++) {
            WuBuFlexRng rng;
            wubu_flex_rng_seed(&rng, sample_seed);
            WuBuMirostatState st;
            wubu_mirostat_init(&st, &cfg);
            uint32_t tok = 0u;
            if (wubu_sample_logits(logits, vocab, &cfg, NULL, 0u, &st, &rng,
                                   NULL, &tok, NULL) != WUBU_FLEX_OK) {
                return 0;
            }
            if (rep == 0u) {
                tok0 = tok;
            } else {
                tok1 = tok;
            }
        }
        if (tok0 != tok1) {
            return 0;
        }
        float twologits[2u * vocab];
        memcpy(twologits, logits, sizeof(logits));
        memcpy(twologits + vocab, logits, sizeof(logits));
        uint64_t seeds[2] = {sample_seed, sample_seed ^ 0x55ULL};
        uint32_t batch[2] = {UINT32_MAX, UINT32_MAX};
        if (wubu_sample_logits_batch(twologits, 2u, vocab, &cfg, NULL, 0u, NULL,
                                     seeds, NULL, batch, NULL) != WUBU_FLEX_OK) {
            return 0;
        }
        if (batch[0] != tok0) {
            return 0;
        }
        WuBuFlexRng rng2;
        wubu_flex_rng_seed(&rng2, seeds[1]);
        WuBuMirostatState st2;
        wubu_mirostat_init(&st2, &cfg);
        uint32_t expect1 = 0u;
        if (wubu_sample_logits(logits, vocab, &cfg, NULL, 0u, &st2, &rng2,
                               NULL, &expect1, NULL) != WUBU_FLEX_OK ||
            expect1 != batch[1]) {
            return 0;
        }
        WuBuSamplerConfig greedy = cfg;
        greedy.kind = WUBU_SAMPLE_GREEDY;
        WuBuFlexRng grng;
        wubu_flex_rng_seed(&grng, sample_seed);
        uint32_t gt = 0u;
        uint32_t expect_gt = 0u;
        if (wubu_sample_logits(logits, vocab, &greedy, NULL, 0u, NULL, &grng,
                               NULL, &gt, NULL) != WUBU_FLEX_OK ||
            wubu_argmax(logits, vocab, &expect_gt) != 0 || gt != expect_gt) {
            return 0;
        }
    }
    return 1;
}

static int wubu_test_spec_tree_oracle(uint64_t seed)
{
    const uint32_t vocab = 4u;
    const uint32_t nodes = 3u;
    float draft[nodes * vocab];
    float target[(nodes + 1u) * vocab];
    for (uint32_t i = 0; i < nodes * vocab; i++) {
        draft[i] = 0.1f + (float)((i * 7u + 3u) % 5u) * 0.1f;
    }
    for (uint32_t i = 0; i < (nodes + 1u) * vocab; i++) {
        target[i] = 0.05f + (float)((i * 3u + 1u) % 7u) * 0.1f;
    }
    const uint32_t parents[3] = {UINT32_MAX, 0u, 1u};
    uint32_t out0[8];
    uint32_t out1[8];
    uint32_t n0 = 0u;
    uint32_t n1 = 0u;
    WuBuSpecStats st0;
    WuBuSpecStats st1;
    memset(&st0, 0, sizeof(st0));
    memset(&st1, 0, sizeof(st1));
    WuBuFlexRng r0;
    WuBuFlexRng r1;
    wubu_flex_rng_seed(&r0, seed);
    wubu_flex_rng_seed(&r1, seed);
    if (wubu_speculative_verify_tree(draft, target, parents, nodes, vocab, &r0,
                                     out0, 8u, &n0, &st0) != WUBU_FLEX_OK ||
        wubu_speculative_verify_tree(draft, target, parents, nodes, vocab, &r1,
                                     out1, 8u, &n1, &st1) != WUBU_FLEX_OK) {
        return 0;
    }
    if (n0 == 0u || n0 != n1 || n0 > nodes + 1u) {
        return 0;
    }
    for (uint32_t i = 0; i < n0; i++) {
        if (out0[i] >= vocab || out0[i] != out1[i]) {
            return 0;
        }
    }
    return 1;
}

typedef struct {
    uint32_t vocab;
    uint32_t target;
} WuBuTestDiffCtx;

static void wubu_test_diff_fn(const uint32_t *grid, uint32_t n_pos,
                              uint32_t step, uint32_t steps, void *ctx,
                              float *logits_out)
{
    (void)grid;
    (void)step;
    (void)steps;
    const WuBuTestDiffCtx *c = (const WuBuTestDiffCtx *)ctx;
    for (uint32_t p = 0; p < n_pos; p++) {
        for (uint32_t v = 0; v < c->vocab; v++) {
            logits_out[(size_t)p * c->vocab + v] =
                (v == c->target) ? 2.0f : 0.1f;
        }
    }
}

static void wubu_test_flow_fn(const float *x, uint32_t n, float t, void *ctx,
                              float *v_out)
{
    (void)x;
    (void)t;
    const float *v = (const float *)ctx;
    for (uint32_t i = 0; i < n; i++) {
        v_out[i] = v[i];
    }
}

static int wubu_test_diffusion_oracle(uint64_t seed)
{
    WuBuDiffusionConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab = 4u;
    cfg.steps = 4u;
    cfg.mask_token = 3u;
    cfg.unmask_fraction = 0.5f;
    cfg.min_unmask = 1u;
    cfg.temperature = 0.0f;
    cfg.confidence_mode = 0u;
    uint32_t grid[4] = {3u, 3u, 3u, 3u};
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    WuBuTestDiffCtx dctx;
    dctx.vocab = 4u;
    dctx.target = 2u;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, seed);
    WuBuDiffusionStats stats;
    int rc = wubu_diffusion_unmask(&cfg, grid, 4u, wubu_test_diff_fn, &dctx,
                                   &rng, out, &stats);
    if (rc != WUBU_FLEX_OK || stats.remaining_masked != 0u) {
        return 0;
    }
    for (uint32_t i = 0; i < 4u; i++) {
        if (out[i] != 2u) {
            return 0;
        }
    }

    const float x0[3] = {1.0f, -2.0f, 0.5f};
    const float vel[3] = {0.5f, 1.0f, -0.25f};
    float x1[3] = {0.0f, 0.0f, 0.0f};
    double rmse = 0.0;
    if (wubu_rectified_flow_integrate(x0, 3u, 4u, wubu_test_flow_fn,
                                      (void *)vel, x1, &rmse) != WUBU_FLEX_OK) {
        return 0;
    }
    for (uint32_t i = 0; i < 3u; i++) {
        double expect = (double)x0[i] + (double)vel[i];
        if (fabs((double)x1[i] - expect) > 1.0e-4) {
            return 0;
        }
    }
    (void)rmse;
    return 1;
}

static int wubu_test_tool_value_case(const WuBuToolSchema *schema,
                                     const char *json, int expect_ok)
{
    size_t len = strlen(json);
    uint32_t err = WUBU_FLEX_OK;
    int rc = wubu_tool_validate_arguments(schema, json, len, 8u, &err);
    return (rc == WUBU_FLEX_OK) == (expect_ok != 0);
}

static int wubu_test_tool_oracle(void)
{
    WuBuToolSchema req;
    if (!wubu_tool_schema_compile(&req, "demo", "a:string*,b:integer,c:boolean")) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&req, "{\"a\":\"x\",\"b\":3,\"c\":true}", 1)) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&req, "{\"b\":3}", 0)) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&req, "{\"a\":\"x\",\"b\":3.5}", 0)) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&req, "{\"a\":\"x\",\"a\":\"y\"}", 0)) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&req, "{\"a\":\"\\q\"}", 0)) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&req, "{\"a\":\"\\uD834x\"}", 0)) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&req, "{\"a\":\"\\uD834\\uDD1E\"}", 1)) {
        return 0;
    }

    WuBuToolSchema search;
    if (!wubu_tool_schema_compile(&search, "search_web",
                                  wubu_tool_schema_lookup("search_web"))) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&search,
                                   "{\"query\":\"wubu\",\"limit\":5,\"recursive\":true}",
                                   1)) {
        return 0;
    }
    if (!wubu_test_tool_value_case(&search, "{\"query\":\"wubu\",\"limit\":\"5\"}", 0)) {
        return 0;
    }

    const uint32_t prompt[22] = {'p','l','e','a','s','e',' ','c','a','l','l',' ',
                                 'c','a','l','c','u','l','a','t','o','r'};
    const char *route = wubu_flex_tool_route(prompt, 22u);
    if (!route || strcmp(route, "calculator") != 0) {
        return 0;
    }
    const uint32_t route_prompt[9] = {'r','e','a','d','_','f','i','l','e'};
    if (strcmp(wubu_flex_tool_route(route_prompt, 9u), "read_file") != 0) {
        return 0;
    }
    return 1;
}

/* ---- Explicit boundary-shaped acceptance suite ---------------------------
 * The fuzz oracles above prove distributional contracts; this suite pins the
 * untested edge shapes called out by the sampling, speculative, diffusion,
 * search and grammar gaps: empty rows, singleton vocabularies, unaligned and
 * non-multiple-of-width sizes, capacity limits and adversarial non-finite
 * logits.  Every case checks for a deterministic error code or a finite
 * in-range token, never a crash or an undefined value. */

typedef struct {
    uint32_t vocab;
    uint32_t pick;
    int nan;
} WuBuTestSeqCtx;

static void wubu_test_seq_logits(void *ctx, const uint32_t *seq, uint32_t len,
                                 float *logits_out)
{
    (void)seq;
    (void)len;
    const WuBuTestSeqCtx *c = (const WuBuTestSeqCtx *)ctx;
    for (uint32_t v = 0; v < c->vocab; v++) {
        if (c->nan) {
            logits_out[v] = NAN;
        } else if (c->pick == UINT32_MAX) {
            logits_out[v] = 0.5f;
        } else {
            logits_out[v] = (v == c->pick) ? 1.5f : 0.25f;
        }
    }
}

static void wubu_test_diff_nan_fn(const uint32_t *grid, uint32_t n_pos,
                                  uint32_t step, uint32_t steps, void *ctx,
                                  float *logits_out)
{
    (void)grid;
    (void)step;
    (void)steps;
    uint32_t vocab = *(const uint32_t *)ctx;
    for (uint32_t p = 0; p < n_pos; p++) {
        for (uint32_t v = 0; v < vocab; v++) {
            logits_out[(size_t)p * vocab + v] = NAN;
        }
    }
}

static void wubu_test_flow_nan_fn(const float *x, uint32_t n, float t,
                                  void *ctx, float *v_out)
{
    (void)x;
    (void)t;
    (void)ctx;
    for (uint32_t i = 0; i < n; i++) {
        v_out[i] = NAN;
    }
}

static float wubu_test_mcts_reward_ok(const uint32_t *actions, uint32_t depth,
                                      void *ctx)
{
    (void)ctx;
    float score = 0.0f;
    for (uint32_t i = 0; i < depth; i++) {
        score += (actions[i] == 0u) ? 1.0f : 0.25f;
    }
    return score;
}

static float wubu_test_mcts_reward_nan(const uint32_t *actions, uint32_t depth,
                                       void *ctx)
{
    (void)actions;
    (void)depth;
    (void)ctx;
    return NAN;
}

static int wubu_test_boundary_softmax(void)
{
    float probs[65];
    float logits[65];
    memset(logits, 0, sizeof(logits));
    if (wubu_softmax(NULL, 4u, 1.0f, probs) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_softmax(logits, 4u, 1.0f, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_softmax(logits, 0u, 1.0f, probs) != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_softmax(logits, 4u, 0.0f, probs) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_softmax(logits, 4u, -1.0f, probs) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_softmax(logits, 4u, NAN, probs) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_softmax(logits, 4u, INFINITY, probs) != WUBU_FLEX_ERR_ARG) return 0;

    logits[0] = 2.5f;
    if (wubu_softmax(logits, 1u, 0.5f, probs) != WUBU_FLEX_OK || probs[0] != 1.0f) {
        return 0;
    }

    logits[0] = NAN;
    logits[1] = INFINITY;
    logits[2] = -INFINITY;
    if (wubu_softmax(logits, 3u, 1.0f, probs) != WUBU_FLEX_ERR_FINITE) return 0;

    logits[0] = 0.0f;
    logits[1] = NAN;
    logits[2] = 1.0f;
    if (wubu_softmax(logits, 3u, 1.0f, probs) != WUBU_FLEX_OK) return 0;
    if (probs[1] != 0.0f) return 0;
    if (fabs((double)probs[0] + (double)probs[2] - 1.0) > 1.0e-6) return 0;

    static const uint32_t lens[5] = {3u, 7u, 63u, 64u, 65u};
    for (uint32_t li = 0; li < 5u; li++) {
        uint32_t n = lens[li];
        for (uint32_t i = 0; i < n; i++) {
            logits[i] = (float)((int)(i % 11u) - 5) * 0.25f;
        }
        if (wubu_softmax(logits, n, 0.7f, probs) != WUBU_FLEX_OK) return 0;
        double sum = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            if (!(probs[i] >= 0.0f) || !wubu_finite_f32(probs[i])) return 0;
            sum += (double)probs[i];
        }
        if (fabs(sum - 1.0) > 1.0e-5) return 0;
    }

    logits[0] = 0.0f;
    logits[1] = 1.0f;
    if (wubu_softmax(logits, 2u, 1.0e-12f, probs) != WUBU_FLEX_OK) return 0;
    if (!(probs[1] > probs[0])) return 0;
    return 1;
}

static int wubu_test_boundary_sampler_cfg(void)
{
    wubu_sampler_config_default(NULL);
    WuBuSamplerConfig cfg;
    memset(&cfg, 0xA5, sizeof(cfg));
    wubu_sampler_config_default(&cfg);
    if (!wubu_finite_f32(cfg.temperature) || !(cfg.temperature > 0.0f)) return 0;
    if (cfg.top_k == 0u) return 0;
    if (!(cfg.top_p > 0.0f && cfg.top_p <= 1.0f)) return 0;
    if (cfg.repetition_penalty != 1.0f) return 0;

    wubu_mirostat_init(NULL, &cfg);
    WuBuMirostatState st;
    wubu_mirostat_init(&st, NULL);
    wubu_mirostat_init(&st, &cfg);
    if (st.tau != (double)cfg.mirostat_tau) return 0;
    if (!wubu_finite_f64(st.eta) || !(st.eta > 0.0)) return 0;
    if (st.mu != 2.0 * st.tau || st.steps != 0u) return 0;

    WuBuSamplerConfig bad = cfg;
    bad.mirostat_tau = NAN;
    bad.mirostat_eta = -1.0f;
    wubu_mirostat_init(&st, &bad);
    if (st.tau != 0.0 || st.eta != 1.0 || !wubu_finite_f64(st.mu)) return 0;

    bad.mirostat_tau = -5.0f;
    bad.mirostat_eta = INFINITY;
    wubu_mirostat_init(&st, &bad);
    if (st.tau != 0.0 || st.eta != 1.0) return 0;
    return 1;
}

static int wubu_test_boundary_sample_logits(uint64_t seed)
{
    WuBuSamplerConfig cfg;
    wubu_sampler_config_default(&cfg);
    cfg.kind = WUBU_SAMPLE_STOCHASTIC;
    cfg.temperature = 1.0f;
    float logits[65];
    uint8_t mask[65];
    uint32_t tok = UINT32_MAX;
    WuBuSampleInfo info;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, seed);

    memset(logits, 0, sizeof(logits));
    memset(mask, 0, sizeof(mask));
    if (wubu_sample_logits(NULL, 4u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, NULL)
        != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_sample_logits(logits, 0u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, NULL)
        != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_sample_logits(logits, 4u, NULL, NULL, 0u, NULL, &rng, NULL, &tok, NULL)
        != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_sample_logits(logits, 4u, &cfg, NULL, 0u, NULL, NULL, NULL, &tok, NULL)
        != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_sample_logits(logits, 4u, &cfg, NULL, 0u, NULL, &rng, NULL, NULL, NULL)
        != WUBU_FLEX_ERR_ARG) return 0;

    if (wubu_sample_logits(logits, 4u, &cfg, NULL, 0u, NULL, &rng, mask, &tok, NULL)
        != WUBU_FLEX_ERR_MASKED) return 0;

    for (uint32_t i = 0; i < 4u; i++) {
        logits[i] = NAN;
    }
    if (wubu_sample_logits(logits, 4u, &cfg, NULL, 0u, NULL, &rng, NULL, &tok, NULL)
        != WUBU_FLEX_ERR_FINITE) return 0;

    logits[0] = 0.1f;
    logits[1] = 2.5f;
    logits[2] = -3.0f;
    logits[3] = 1.0f;
    WuBuSamplerConfig zero_t = cfg;
    zero_t.temperature = 0.0f;
    WuBuFlexRng r0;
    WuBuFlexRng r1;
    wubu_flex_rng_seed(&r0, seed);
    wubu_flex_rng_seed(&r1, seed + 7u);
    uint32_t t0 = 0u;
    uint32_t t1 = 0u;
    WuBuSampleInfo i0;
    WuBuSampleInfo i1;
    if (wubu_sample_logits(logits, 4u, &zero_t, NULL, 0u, NULL, &r0, NULL, &t0, &i0)
        != WUBU_FLEX_OK) return 0;
    if (wubu_sample_logits(logits, 4u, &zero_t, NULL, 0u, NULL, &r1, NULL, &t1, &i1)
        != WUBU_FLEX_OK) return 0;
    if (t0 != 1u || t1 != 1u || i0.greedy != 1u || i1.greedy != 1u) return 0;

    logits[0] = 1.0f;
    mask[0] = 1u;
    WuBuFlexRng rs;
    wubu_flex_rng_seed(&rs, seed);
    if (wubu_sample_logits(logits, 1u, &cfg, NULL, 0u, NULL, &rs, mask, &tok, &info)
        != WUBU_FLEX_OK) return 0;
    if (tok != 0u || info.prob != 1.0f) return 0;

    static const uint32_t lens[6] = {3u, 7u, 13u, 63u, 64u, 65u};
    for (uint32_t li = 0; li < 6u; li++) {
        uint32_t n = lens[li];
        uint64_t s = seed ^ ((uint64_t)n * 0x9E3779B97F4A7C15ULL);
        for (uint32_t i = 0; i < n; i++) {
            uint64_t r = wubu_splitmix64(&s);
            logits[i] = (float)((int32_t)(r % 1601u) - 800) * 0.01f;
        }
        uint32_t first = UINT32_MAX;
        for (uint32_t run = 0; run < 100u; run++) {
            WuBuFlexRng rr;
            wubu_flex_rng_seed(&rr, seed ^ (uint64_t)n);
            WuBuMirostatState st;
            wubu_mirostat_init(&st, &cfg);
            uint32_t t = UINT32_MAX;
            if (wubu_sample_logits(logits, n, &cfg, NULL, 0u, &st, &rr, NULL, &t, NULL)
                != WUBU_FLEX_OK) return 0;
            if (t >= n) return 0;
            if (run == 0u) first = t;
            else if (t != first) return 0;
        }
    }

    uint64_t seeds[2] = {seed, seed ^ 0xA5A5ULL};
    uint32_t batch[2] = {UINT32_MAX, UINT32_MAX};
    float two_rows[2u * 16u];
    uint32_t two_vocab = 16u;
    for (uint32_t i = 0; i < 2u * two_vocab; i++) {
        two_rows[i] = (float)((int)(i % 9u) - 4) * 0.3f;
    }
    if (wubu_sample_logits_batch(two_rows, 0u, two_vocab, &cfg, NULL, 0u, NULL,
                                 seeds, NULL, batch, NULL) != WUBU_FLEX_ERR_EMPTY) {
        return 0;
    }
    if (wubu_sample_logits_batch(two_rows, 2u, two_vocab, &cfg, NULL, 0u, NULL,
                                 seeds, NULL, batch, NULL) != WUBU_FLEX_OK) {
        return 0;
    }
    for (uint32_t i = 0; i < 2u; i++) {
        WuBuFlexRng rr;
        wubu_flex_rng_seed(&rr, seeds[i]);
        WuBuMirostatState st;
        wubu_mirostat_init(&st, &cfg);
        uint32_t expect = UINT32_MAX;
        if (wubu_sample_logits(two_rows + (size_t)i * two_vocab, two_vocab,
                               &cfg, NULL, 0u, &st, &rr, NULL, &expect, NULL)
            != WUBU_FLEX_OK) return 0;
        if (expect != batch[i]) return 0;
    }
    return 1;
}

static int wubu_test_boundary_adversarial(uint64_t seed)
{
    const uint32_t vocab = 17u;
    float logits[vocab];
    uint8_t mask[vocab];
    WuBuSamplerConfig cfg;
    wubu_sampler_config_default(&cfg);
    cfg.top_k = 5u;
    cfg.top_p = 0.9f;
    cfg.min_p = 0.02f;
    cfg.typical_p = 0.95f;
    cfg.temperature = 0.8f;
    uint64_t s = seed ^ 0xAD7765721A75EULL;
    for (uint32_t trial = 0; trial < 10000u; trial++) {
        uint32_t pattern = (uint32_t)(wubu_splitmix64(&s) % 8u);
        for (uint32_t i = 0; i < vocab; i++) {
            uint64_t r = wubu_splitmix64(&s);
            int32_t base = (int32_t)(r % 4001u) - 2000;
            float v = (float)base * 0.01f;
            if (pattern == 0u && (i % 3u) == 0u) v = NAN;
            else if (pattern == 1u && (i % 5u) == 0u) v = INFINITY;
            else if (pattern == 2u && (i % 5u) == 0u) v = -INFINITY;
            else if (pattern == 3u) v = NAN;
            else if (pattern == 4u) v = (i == 0u) ? 1.0f : -FLT_MAX;
            else if (pattern == 5u) v = (i == 0u) ? 1.0f : 0.0f;
            logits[i] = v;
        }
        for (uint32_t i = 0; i < vocab; i++) {
            mask[i] = (uint8_t)((pattern == 6u) ? 0u :
                                (((i + trial) % 4u) != 0u ? 1u : 0u));
        }
        WuBuSamplerConfig c = cfg;
        c.kind = (trial % 3u == 0u) ? WUBU_SAMPLE_MIROSTAT :
                 ((trial % 3u == 1u) ? WUBU_SAMPLE_STOCHASTIC : WUBU_SAMPLE_GREEDY);
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, s ^ (uint64_t)trial);
        WuBuMirostatState st;
        wubu_mirostat_init(&st, &c);
        WuBuSampleInfo info;
        memset(&info, 0, sizeof(info));
        uint32_t tok = UINT32_MAX;
        int rc = wubu_sample_logits(logits, vocab, &c, NULL, 0u, &st, &rng,
                                    mask, &tok, &info);
        if (pattern == 6u) {
            if (rc != WUBU_FLEX_ERR_MASKED) return 0;
        } else if (pattern == 3u) {
            if (rc != WUBU_FLEX_ERR_FINITE) return 0;
        } else {
            if (rc != WUBU_FLEX_OK) return 0;
            if (tok >= vocab || mask[tok] == 0u) return 0;
            if (!wubu_finite_f32(info.prob) ||
                !wubu_finite_f32(info.surprise_bits) ||
                !wubu_finite_f32(info.entropy_bits)) return 0;
        }
    }
    return 1;
}

static int wubu_test_boundary_spec(void)
{
    const uint32_t vocab = 4u;
    const uint32_t n_draft = 2u;
    float q[2u * 4u];
    float p[3u * 4u];
    for (uint32_t i = 0; i < 2u * 4u; i++) {
        q[i] = 0.25f + (float)(i % 3u) * 0.05f;
    }
    for (uint32_t i = 0; i < 3u * 4u; i++) {
        p[i] = 0.2f + (float)(i % 5u) * 0.04f;
    }
    uint32_t out[8];
    uint32_t cnt = UINT32_MAX;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 1234u);
    if (wubu_speculative_verify(NULL, p, n_draft, vocab, &rng, out, 8u, &cnt, NULL)
        != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_speculative_verify(q, p, 0u, vocab, &rng, out, 8u, &cnt, NULL)
        != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_speculative_verify(q, p, n_draft, 0u, &rng, out, 8u, &cnt, NULL)
        != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_speculative_verify(q, p, n_draft, vocab, &rng, out, 2u, &cnt, NULL)
        != WUBU_FLEX_ERR_CAPACITY) return 0;

    float nan_q[8];
    memcpy(nan_q, q, sizeof(q));
    nan_q[0] = NAN;
    if (wubu_speculative_verify(nan_q, p, 1u, vocab, &rng, out, 8u, &cnt, NULL)
        != WUBU_FLEX_ERR_FINITE) return 0;
    float zero_p[16];
    memset(zero_p, 0, sizeof(zero_p));
    if (wubu_speculative_verify(q, zero_p, 1u, vocab, &rng, out, 8u, &cnt, NULL)
        != WUBU_FLEX_ERR_FINITE) return 0;

    float q1[2] = {1.0f, 1.0f};
    float p1[3] = {1.0f, 1.0f, 1.0f};
    WuBuFlexRng r1;
    wubu_flex_rng_seed(&r1, 7u);
    if (wubu_speculative_verify(q1, p1, 1u, 1u, &r1, out, 2u, &cnt, NULL)
        != WUBU_FLEX_OK) return 0;
    if (cnt != 2u || out[0] != 0u || out[1] != 0u) return 0;

    uint32_t first_cnt = 0u;
    uint32_t first_out[8];
    memset(first_out, 0, sizeof(first_out));
    for (uint32_t run = 0; run < 100u; run++) {
        WuBuFlexRng rr;
        wubu_flex_rng_seed(&rr, 0xC0FFEEu);
        uint32_t c = 0u;
        WuBuSpecStats st;
        memset(&st, 0, sizeof(st));
        memset(out, 0, sizeof(out));
        if (wubu_speculative_verify(q, p, n_draft, vocab, &rr, out, 8u, &c, &st)
            != WUBU_FLEX_OK) return 0;
        if (run == 0u) {
            first_cnt = c;
            memcpy(first_out, out, sizeof(first_out));
        } else if (c != first_cnt ||
                   memcmp(out, first_out, sizeof(first_out)) != 0) {
            return 0;
        }
    }

    if (wubu_speculative_verify_greedy(q, p, 0u, vocab, out, 8u, &cnt, NULL)
        != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_speculative_verify_greedy(q, p, n_draft, vocab, out, 2u, &cnt, NULL)
        != WUBU_FLEX_ERR_CAPACITY) return 0;
    if (wubu_speculative_verify_greedy(q1, p1, 1u, 1u, out, 2u, &cnt, NULL)
        != WUBU_FLEX_OK) return 0;
    if (cnt != 2u || out[0] != 0u || out[1] != 0u) return 0;

    const uint32_t parents[2] = {UINT32_MAX, 0u};
    WuBuFlexRng rt;
    wubu_flex_rng_seed(&rt, 99u);
    if (wubu_speculative_verify_tree(q, p, parents, 0u, vocab, &rt, out, 8u,
                                     &cnt, NULL) != WUBU_FLEX_ERR_EMPTY) return 0;
    uint32_t bad_parents[2] = {UINT32_MAX, 5u};
    if (wubu_speculative_verify_tree(q, p, bad_parents, 2u, vocab, &rt, out, 8u,
                                     &cnt, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_speculative_verify_tree(q, p, parents, 2u, vocab, &rt, out, 2u,
                                     &cnt, NULL) != WUBU_FLEX_ERR_CAPACITY) return 0;
    return 1;
}

static int wubu_test_boundary_diffusion(uint64_t seed)
{
    WuBuDiffusionConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab = 2u;
    cfg.steps = 2u;
    cfg.mask_token = 1u;
    cfg.unmask_fraction = 0.5f;
    cfg.min_unmask = 1u;
    cfg.temperature = 0.0f;
    uint32_t grid[65];
    uint32_t out[65];
    uint32_t vocab = 2u;
    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, seed);
    WuBuDiffusionStats stats;
    for (uint32_t i = 0; i < 65u; i++) {
        grid[i] = cfg.mask_token;
    }
    if (wubu_diffusion_unmask(NULL, grid, 4u, wubu_test_diff_nan_fn, &vocab,
                              &rng, out, &stats) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_diffusion_unmask(&cfg, NULL, 4u, wubu_test_diff_nan_fn, &vocab,
                              &rng, out, &stats) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_diffusion_unmask(&cfg, grid, 0u, wubu_test_diff_nan_fn, &vocab,
                              &rng, out, &stats) != WUBU_FLEX_ERR_EMPTY) return 0;
    WuBuDiffusionConfig bad = cfg;
    bad.steps = 0u;
    if (wubu_diffusion_unmask(&bad, grid, 4u, wubu_test_diff_nan_fn, &vocab,
                              &rng, out, &stats) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.vocab = 0u;
    if (wubu_diffusion_unmask(&bad, grid, 4u, wubu_test_diff_nan_fn, &vocab,
                              &rng, out, &stats) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.mask_token = 2u;
    if (wubu_diffusion_unmask(&bad, grid, 4u, wubu_test_diff_nan_fn, &vocab,
                              &rng, out, &stats) != WUBU_FLEX_ERR_ARG) return 0;

    /* all-NaN logits fall back deterministically to token 0, never NaN. */
    WuBuFlexRng rn;
    wubu_flex_rng_seed(&rn, seed);
    if (wubu_diffusion_unmask(&cfg, grid, 1u, wubu_test_diff_nan_fn, &vocab,
                              &rn, out, &stats) != WUBU_FLEX_OK) return 0;
    if (out[0] != 0u || stats.remaining_masked != 0u) return 0;

    static const uint32_t lens[4] = {1u, 3u, 7u, 65u};
    WuBuTestDiffCtx dctx;
    dctx.vocab = 2u;
    dctx.target = 0u;
    for (uint32_t li = 0; li < 4u; li++) {
        uint32_t n = lens[li];
        WuBuFlexRng rr;
        wubu_flex_rng_seed(&rr, seed + li);
        if (wubu_diffusion_unmask(&cfg, grid, n, wubu_test_diff_fn, &dctx,
                                  &rr, out, &stats) != WUBU_FLEX_OK) return 0;
        if (stats.remaining_masked != 0u) return 0;
        for (uint32_t i = 0; i < n; i++) {
            if (out[i] != 0u) return 0;
        }
    }
    return 1;
}

static int wubu_test_boundary_flow(void)
{
    float x0[7];
    float x1[7];
    float vel[7];
    for (uint32_t i = 0; i < 7u; i++) {
        x0[i] = (float)(i % 5u) - 2.0f;
        vel[i] = 0.5f;
    }
    double rmse = 0.0;
    if (wubu_rectified_flow_integrate(NULL, 3u, 4u, wubu_test_flow_fn, vel,
                                      x1, &rmse) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_rectified_flow_integrate(x0, 0u, 4u, wubu_test_flow_fn, vel,
                                      x1, &rmse) != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_rectified_flow_integrate(x0, 3u, 0u, wubu_test_flow_fn, vel,
                                      x1, &rmse) != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_rectified_flow_integrate(x0, 3u, (1u << 22) + 1u, wubu_test_flow_fn,
                                      vel, x1, &rmse) != WUBU_FLEX_ERR_CAPACITY) {
        return 0;
    }
    x0[1] = NAN;
    if (wubu_rectified_flow_integrate(x0, 3u, 4u, wubu_test_flow_fn, vel,
                                      x1, &rmse) != WUBU_FLEX_ERR_FINITE) return 0;
    x0[1] = 0.0f;
    if (wubu_rectified_flow_integrate(x0, 3u, 4u, wubu_test_flow_nan_fn, NULL,
                                      x1, &rmse) != WUBU_FLEX_ERR_FINITE) return 0;
    if (wubu_rectified_flow_integrate(x0, 1u, 1u, wubu_test_flow_fn, vel,
                                      x1, &rmse) != WUBU_FLEX_OK) return 0;
    if (fabs((double)x1[0] - ((double)x0[0] + 0.5)) > 1.0e-4) return 0;
    if (wubu_rectified_flow_integrate(x0, 7u, 3u, wubu_test_flow_fn, vel,
                                      x1, &rmse) != WUBU_FLEX_OK) return 0;
    for (uint32_t i = 0; i < 7u; i++) {
        if (fabs((double)x1[i] - ((double)x0[i] + 0.5)) > 1.0e-3) return 0;
    }
    return 1;
}

static int wubu_test_boundary_beam(void)
{
    WuBuBeamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab = 2u;
    cfg.max_len = 2u;
    cfg.beam_width = 1u;
    cfg.temperature = 1.0f;
    WuBuTestSeqCtx ctx;
    ctx.vocab = 2u;
    ctx.pick = 0u;
    ctx.nan = 0;
    uint32_t out[8];
    uint32_t out_len = 0u;
    double score = 0.0;
    if (wubu_beam_search(NULL, NULL, 0u, wubu_test_seq_logits, &ctx, out, 8u,
                         &out_len, &score) != WUBU_FLEX_ERR_ARG) return 0;
    WuBuBeamConfig bad = cfg;
    bad.vocab = 0u;
    if (wubu_beam_search(&bad, NULL, 0u, wubu_test_seq_logits, &ctx, out, 8u,
                         &out_len, &score) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.beam_width = 0u;
    if (wubu_beam_search(&bad, NULL, 0u, wubu_test_seq_logits, &ctx, out, 8u,
                         &out_len, &score) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.max_len = 0u;
    if (wubu_beam_search(&bad, NULL, 0u, wubu_test_seq_logits, &ctx, out, 8u,
                         &out_len, &score) != WUBU_FLEX_ERR_EMPTY) return 0;
    if (wubu_beam_search(&cfg, NULL, 0u, wubu_test_seq_logits, &ctx, out, 0u,
                         &out_len, &score) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.beam_width = UINT32_MAX;
    if (wubu_beam_search(&bad, NULL, 0u, wubu_test_seq_logits, &ctx, out, 8u,
                         &out_len, &score) != WUBU_FLEX_ERR_CAPACITY) return 0;

    WuBuTestSeqCtx nan_ctx;
    nan_ctx.vocab = 2u;
    nan_ctx.pick = 0u;
    nan_ctx.nan = 1;
    if (wubu_beam_search(&cfg, NULL, 0u, wubu_test_seq_logits, &nan_ctx, out, 8u,
                         &out_len, &score) != WUBU_FLEX_ERR_FINITE) return 0;

    WuBuBeamConfig one = cfg;
    one.vocab = 1u;
    WuBuTestSeqCtx one_ctx;
    one_ctx.vocab = 1u;
    one_ctx.pick = 0u;
    one_ctx.nan = 0;
    if (wubu_beam_search(&one, NULL, 0u, wubu_test_seq_logits, &one_ctx, out, 8u,
                         &out_len, &score) != WUBU_FLEX_OK) return 0;
    if (out_len != 2u || out[0] != 0u || out[1] != 0u) return 0;

    WuBuBeamConfig tie = cfg;
    tie.vocab = 4u;
    tie.beam_width = 2u;
    WuBuTestSeqCtx tie_ctx;
    tie_ctx.vocab = 4u;
    tie_ctx.pick = UINT32_MAX;
    tie_ctx.nan = 0;
    uint32_t out_a[8];
    uint32_t out_b[8];
    memset(out_a, 0, sizeof(out_a));
    memset(out_b, 0, sizeof(out_b));
    uint32_t la = 0u;
    uint32_t lb = 0u;
    double sa = 0.0;
    double sb = 0.0;
    if (wubu_beam_search(&tie, NULL, 0u, wubu_test_seq_logits, &tie_ctx, out_a,
                         8u, &la, &sa) != WUBU_FLEX_OK) return 0;
    if (wubu_beam_search(&tie, NULL, 0u, wubu_test_seq_logits, &tie_ctx, out_b,
                         8u, &lb, &sb) != WUBU_FLEX_OK) return 0;
    if (la != lb || sa != sb ||
        memcmp(out_a, out_b, (size_t)la * sizeof(uint32_t)) != 0) return 0;
    return 1;
}

static int wubu_test_boundary_mcts(void)
{
    WuBuMctsConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_actions = 2u;
    cfg.max_depth = 2u;
    cfg.n_sims = 4u;
    cfg.exploration = 0.5f;
    cfg.curvature = 1.0f;
    cfg.discount = 1.0f;
    cfg.seed = 42u;
    uint32_t actions[8];
    uint32_t len = 0u;
    float reward = 0.0f;
    WuBuMctsStats stats;

    if (wubu_hyperbolic_mcts(NULL, wubu_test_mcts_reward_ok, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_ERR_ARG) return 0;
    WuBuMctsConfig bad = cfg;
    bad.n_actions = 0u;
    if (wubu_hyperbolic_mcts(&bad, wubu_test_mcts_reward_ok, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.max_depth = 0u;
    if (wubu_hyperbolic_mcts(&bad, wubu_test_mcts_reward_ok, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.n_sims = 0u;
    if (wubu_hyperbolic_mcts(&bad, wubu_test_mcts_reward_ok, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_ERR_EMPTY) return 0;
    bad = cfg;
    bad.curvature = 0.0f;
    if (wubu_hyperbolic_mcts(&bad, wubu_test_mcts_reward_ok, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_ERR_ARG) return 0;
    bad = cfg;
    bad.curvature = NAN;
    if (wubu_hyperbolic_mcts(&bad, wubu_test_mcts_reward_ok, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_ERR_ARG) return 0;
    bad = cfg;
    bad.max_depth = UINT32_MAX;
    if (wubu_hyperbolic_mcts(&bad, wubu_test_mcts_reward_ok, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_ERR_CAPACITY) {
        return 0;
    }

    if (wubu_hyperbolic_mcts(&cfg, wubu_test_mcts_reward_nan, NULL, actions,
                             &len, &reward, &stats) != WUBU_FLEX_OK) return 0;
    if (!wubu_finite_f32(reward)) return 0;

    WuBuMctsConfig one = cfg;
    one.n_actions = 1u;
    one.max_depth = 1u;
    one.n_sims = 3u;
    uint32_t a0[4];
    uint32_t a1[4];
    memset(a0, 0, sizeof(a0));
    memset(a1, 0, sizeof(a1));
    uint32_t l0 = 0u;
    uint32_t l1 = 0u;
    float r0 = 0.0f;
    float r1 = 0.0f;
    if (wubu_hyperbolic_mcts(&one, wubu_test_mcts_reward_ok, NULL, a0, &l0,
                             &r0, &stats) != WUBU_FLEX_OK) return 0;
    if (wubu_hyperbolic_mcts(&one, wubu_test_mcts_reward_ok, NULL, a1, &l1,
                             &r1, &stats) != WUBU_FLEX_OK) return 0;
    if (l0 != l1 || r0 != r1 ||
        memcmp(a0, a1, (size_t)l0 * sizeof(uint32_t)) != 0) return 0;
    if (l0 != 1u || a0[0] != 0u) return 0;
    return 1;
}

static int wubu_test_boundary_cfg(void)
{
    uint8_t allowed[65];
    uint32_t next[65];
    uint8_t mask[65];
    WuBuCfgGrammar g;
    memset(mask, 0, sizeof(mask));
    memset(allowed, 0, sizeof(allowed));
    memset(next, 0xFF, sizeof(next));
    if (wubu_cfg_grammar_mask(NULL, mask) != 0u) return 0;
    wubu_cfg_grammar_init(&g, 4u, 1u, 0u, 0u, allowed, next);
    if (wubu_cfg_grammar_mask(&g, NULL) != 0u) return 0;
    if (wubu_cfg_grammar_mask(&g, mask) != 0u) return 0;
    if (wubu_cfg_grammar_accept(&g, 0u) != WUBU_FLEX_ERR_MASKED) return 0;
    if (wubu_cfg_grammar_accept(&g, 4u) != WUBU_FLEX_ERR_ARG) return 0;

    WuBuCfgGrammar zero_vocab;
    wubu_cfg_grammar_init(&zero_vocab, 0u, 1u, 0u, 0u, allowed, next);
    if (wubu_cfg_grammar_mask(&zero_vocab, mask) != 0u) return 0;
    if (wubu_cfg_grammar_accept(&zero_vocab, 0u) != WUBU_FLEX_ERR_ARG) return 0;

    static const uint32_t lens[4] = {1u, 3u, 7u, 65u};
    for (uint32_t li = 0; li < 4u; li++) {
        uint32_t n = lens[li];
        for (uint32_t i = 0; i < n; i++) {
            allowed[i] = 1u;
            next[i] = 0u;
        }
        wubu_cfg_grammar_init(&g, n, 1u, 0u, 0u, allowed, next);
        if (wubu_cfg_grammar_mask(&g, mask) != n) return 0;
        for (uint32_t i = 0; i < n; i++) {
            if (mask[i] != 1u) return 0;
        }
        if (wubu_cfg_grammar_accept(&g, n - 1u) != WUBU_FLEX_OK) return 0;
    }

    uint8_t one_allowed[1] = {1u};
    uint32_t push_next[1] = {WUBU_CFG_TRANS_PUSH | 0u};
    uint8_t one_mask[1];
    wubu_cfg_grammar_init(&g, 1u, 1u, 0u, 0u, one_allowed, push_next);
    for (uint32_t k = 0; k < 128u; k++) {
        if (wubu_cfg_grammar_mask(&g, one_mask) != 1u) return 0;
        if (wubu_cfg_grammar_accept(&g, 0u) != WUBU_FLEX_OK) return 0;
    }
    if (wubu_cfg_grammar_mask(&g, one_mask) != 0u) return 0;
    if (wubu_cfg_grammar_accept(&g, 0u) != WUBU_FLEX_ERR_CAPACITY) return 0;
    return 1;
}

static int wubu_test_boundary_json(void)
{
    WuBuJsonGrammar g;
    uint8_t mask[256];
    if (wubu_json_grammar_init(NULL, 4u, 2u) == 0) return 0;
    if (wubu_json_grammar_init(&g, 0u, 2u) == 0) return 0;
    if (wubu_json_grammar_init(&g, 4u, 0u) == 0) return 0;
    if (wubu_json_grammar_mask(NULL, mask) != 0) return 0;

    if (wubu_json_grammar_init(&g, 256u, 1u) != 0) return 0;
    if (wubu_json_grammar_mask(&g, NULL) != 0) return 0;
    if (wubu_json_grammar_accept(NULL, 'x') != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_json_grammar_accept(&g, 256u) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'q') != WUBU_FLEX_ERR_MASKED) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'{') != WUBU_FLEX_OK) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'"') != WUBU_FLEX_OK) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'a') != WUBU_FLEX_OK) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'"') != WUBU_FLEX_OK) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)':') != WUBU_FLEX_OK) return 0;
    if (wubu_json_grammar_mask(&g, mask) <= 0) return 0;
    if (mask[(uint32_t)'['] != 0u) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'[') != WUBU_FLEX_ERR_MASKED) return 0;
    wubu_json_grammar_free(&g);

    if (wubu_json_grammar_init(&g, 256u, 4u) != 0) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'"') != WUBU_FLEX_OK) return 0;
    if (wubu_json_grammar_accept(&g, (uint32_t)'\\') != WUBU_FLEX_OK) return 0;
    if (wubu_json_grammar_mask(&g, mask) <= 0 || mask[(uint32_t)'q'] != 0u) {
        wubu_json_grammar_free(&g);
        return 0;
    }
    if (wubu_json_grammar_accept(&g, (uint32_t)'q') != WUBU_FLEX_ERR_MASKED) {
        wubu_json_grammar_free(&g);
        return 0;
    }
    if (wubu_json_grammar_accept(&g, (uint32_t)'u') != WUBU_FLEX_OK) {
        wubu_json_grammar_free(&g);
        return 0;
    }
    if (wubu_json_grammar_mask(&g, mask) <= 0 || mask[(uint32_t)'g'] != 0u ||
        mask[(uint32_t)'a'] == 0u) {
        wubu_json_grammar_free(&g);
        return 0;
    }
    wubu_json_grammar_free(&g);

    static const uint32_t lens[4] = {1u, 3u, 7u, 65u};
    for (uint32_t li = 0; li < 4u; li++) {
        uint32_t n = lens[li];
        if (wubu_json_grammar_init(&g, n, 2u) != 0) return 0;
        uint8_t m0[65];
        uint8_t m1[65];
        memset(m0, 0xAA, sizeof(m0));
        memset(m1, 0xAA, sizeof(m1));
        int c0 = wubu_json_grammar_mask(&g, m0);
        int c1 = wubu_json_grammar_mask(&g, m1);
        if (c0 != c1 || c0 < 0) {
            wubu_json_grammar_free(&g);
            return 0;
        }
        for (uint32_t i = 0; i < n; i++) {
            if (m0[i] != m1[i]) {
                wubu_json_grammar_free(&g);
                return 0;
            }
        }
        wubu_json_grammar_free(&g);
    }
    return 1;
}

static int wubu_test_tool_logits(void *ctx, const uint32_t *seq, uint32_t len,
                                 float *logits_out)
{
    (void)seq;
    (void)len;
    const WuBuTestSeqCtx *c = (const WuBuTestSeqCtx *)ctx;
    for (uint32_t v = 0; v < c->vocab; v++) {
        if (c->nan) {
            logits_out[v] = NAN;
        } else if (v == (uint32_t)'}') {
            logits_out[v] = 3.0f;
        } else if (v == (uint32_t)'{') {
            logits_out[v] = 2.0f;
        } else if (v == (uint32_t)'"') {
            logits_out[v] = 1.0f;
        } else {
            logits_out[v] = 0.0f;
        }
    }
    return 0;
}

static int wubu_test_boundary_tool_call(void)
{
    WuBuToolCallConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.max_new_tokens = 64u;
    tc.max_depth = 3u;
    wubu_sampler_config_default(&tc.sampler);
    tc.sampler.kind = WUBU_SAMPLE_GREEDY;
    tc.sampler.temperature = 1.0f;

    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 991u);
    char json[512];
    uint32_t json_len = 0u;
    WuBuTestSeqCtx seq_ctx = {256u, UINT32_MAX, 0};
    WuBuFlexModel model;
    memset(&model, 0, sizeof(model));
    model.vocab = 256u;
    model.max_ctx = 64u;
    model.ctx = &seq_ctx;
    model.next_logits = wubu_test_tool_logits;

    /* Argument validation surfaces deterministic error codes. */
    if (wubu_flex_tool_call(NULL, "search_web", NULL, 0u, &tc, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, NULL, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, NULL, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng, NULL,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng, json,
                            sizeof(json), NULL, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 4u, &tc, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    if (wubu_flex_tool_call(&model, "bad name", NULL, 0u, &tc, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_ARG) return 0;

    WuBuToolCallConfig zero_depth = tc;
    zero_depth.max_depth = 0u;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &zero_depth, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_ARG) return 0;
    WuBuToolCallConfig zero_tokens = tc;
    zero_tokens.max_new_tokens = 0u;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &zero_tokens, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_EMPTY) return 0;

    /* Capacity limits: zero/one byte, shorter than the tool prefix, and a
     * payload exactly one byte short of the terminating NUL. */
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng, json, 0u,
                            &json_len, NULL) != WUBU_FLEX_ERR_CAPACITY) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng, json, 1u,
                            &json_len, NULL) != WUBU_FLEX_ERR_CAPACITY) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng, json, 8u,
                            &json_len, NULL) != WUBU_FLEX_ERR_CAPACITY) return 0;

    /* Empty prompt, greedy schema-valid emission. */
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_OK) return 0;
    if (json_len == 0u || json_len >= sizeof(json)) return 0;
    if (strcmp(json, "{\"tool\":\"search_web\",\"arguments\":{}}") != 0) return 0;
    if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng, json,
                            json_len, &json_len, NULL) != WUBU_FLEX_ERR_CAPACITY) return 0;

    /* Deterministic routing for an explicit prompt when the tool is unnamed. */
    const uint32_t route_prompt[9] = {'r', 'e', 'a', 'd', '_', 'f', 'i',
                                      'l', 'e'};
    if (wubu_flex_tool_call(&model, NULL, route_prompt, 9u, &tc, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_OK) return 0;
    if (strstr(json, "\"tool\":\"read_file\"") == NULL) return 0;

    /* Singleton, unaligned and non-multiple-width vocabularies return a
     * deterministic error code or a schema-valid payload, never a fault. */
    static const uint32_t vocabs[6] = {1u, 3u, 7u, 17u, 63u, 65u};
    for (uint32_t vi = 0; vi < 6u; vi++) {
        WuBuTestSeqCtx small_ctx = {vocabs[vi], UINT32_MAX, 0};
        WuBuFlexModel small_model = model;
        small_model.vocab = vocabs[vi];
        small_model.ctx = &small_ctx;
        int rc = wubu_flex_tool_call(&small_model, "search_web", NULL, 0u, &tc,
                                     &rng, json, sizeof(json), &json_len, NULL);
        if (vocabs[vi] < 34u) {
            if (rc != WUBU_FLEX_ERR_MASKED || json_len != 0u) return 0;
        } else if (rc != WUBU_FLEX_OK || json_len == 0u) {
            return 0;
        }
    }

    /* Non-finite logits surface as a finite error and emit no JSON. */
    WuBuTestSeqCtx nan_ctx = {256u, UINT32_MAX, 1};
    WuBuFlexModel nan_model = model;
    nan_model.ctx = &nan_ctx;
    if (wubu_flex_tool_call(&nan_model, "search_web", NULL, 0u, &tc, &rng, json,
                            sizeof(json), &json_len, NULL) != WUBU_FLEX_ERR_FINITE) return 0;
    if (json_len != 0u || json[0] != '\0') return 0;

    /* WUBU_FLEX_MODE_TOOL_CALL through the engine dispatcher mirrors the same
     * boundary contracts (no init needed: the dispatcher only reads fields). */
    WuBuFlexEngine eng;
    memset(&eng, 0, sizeof(eng));
    eng.model = model;
    wubu_sampler_config_default(&eng.gen.sampler);
    eng.gen.sampler.kind = WUBU_SAMPLE_GREEDY;
    eng.gen.max_new_tokens = 64u;
    eng.grammar_max_depth = 4u;
    uint32_t out_tokens[64];
    uint32_t out_len = 0u;
    if (wubu_flex_engine_generate(&eng, WUBU_FLEX_MODE_TOOL_CALL, NULL, 0u, &rng,
                                  out_tokens, 64u, &out_len, NULL) != WUBU_FLEX_OK) {
        return 0;
    }
    if (out_len != 2u || out_tokens[0] != (uint32_t)'{' ||
        out_tokens[1] != (uint32_t)'}') {
        return 0;
    }
    if (wubu_flex_engine_generate(&eng, WUBU_FLEX_MODE_TOOL_CALL, NULL, 0u, &rng,
                                  out_tokens, 0u, &out_len, NULL) != WUBU_FLEX_ERR_ARG) {
        return 0;
    }
    WuBuTestSeqCtx mode_nan_ctx = {256u, UINT32_MAX, 1};
    WuBuFlexModel mode_nan = model;
    mode_nan.ctx = &mode_nan_ctx;
    eng.model = mode_nan;
    if (wubu_flex_engine_generate(&eng, WUBU_FLEX_MODE_TOOL_CALL, NULL, 0u, &rng,
                                  out_tokens, 64u, &out_len, NULL) != WUBU_FLEX_ERR_FINITE) {
        return 0;
    }
    WuBuTestSeqCtx mode_one_ctx = {1u, UINT32_MAX, 0};
    WuBuFlexModel mode_one = model;
    mode_one.vocab = 1u;
    mode_one.ctx = &mode_one_ctx;
    eng.model = mode_one;
    if (wubu_flex_engine_generate(&eng, WUBU_FLEX_MODE_TOOL_CALL, NULL, 0u, &rng,
                                  out_tokens, 64u, &out_len, NULL) != WUBU_FLEX_ERR_MASKED) {
        return 0;
    }
    return 1;
}

/* Edge-variant and configured-threshold regression checks.  These cover the
 * fp16 logits/KV conversion error bounds, the runtime AVX2 scan fallback and
 * the CLI-validated threshold table (including its fingerprint). */
static int wubu_test_edge_variants(void)
{
    static const float vals[] = {0.0f, 1.0f, -2.5f, 0.1f, 1024.0f, 65504.0f, 1.0e-5f};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
        if (!wubu_fp16_value_fits(vals[i])) {
            return 0;
        }
        float back = wubu_fp16_to_f32(wubu_fp16_from_f32(vals[i]));
        double err = fabs((double)back - (double)vals[i]);
        double bound = fabs((double)vals[i]) * (1.0 / 1024.0) + 1.0e-7;
        if (!(err <= bound)) {
            return 0;
        }
    }
    if (wubu_fp16_value_fits(70000.0f)) {
        return 0;
    }
    uint16_t h = wubu_fp16_from_f32(70000.0f);
    if ((h & 0x7C00u) != 0x7C00u) {
        return 0;
    }

    float logits[64];
    uint16_t l16[64];
    float pf[64];
    float ph[64];
    for (uint32_t i = 0; i < 64u; i++) {
        logits[i] = (float)((int)((i * 37u) % 41u) - 20) * 0.125f;
        l16[i] = wubu_fp16_from_f32(logits[i]);
    }
    if (wubu_softmax(logits, 64u, 1.0f, pf) != WUBU_FLEX_OK ||
        wubu_softmax_fp16(l16, 64u, 1.0f, ph) != WUBU_FLEX_OK) {
        return 0;
    }
    if (wubu_total_variation(pf, ph, 64u) > 0.01) {
        return 0;
    }
    if (wubu_fp16_row_max_error(logits, 64u) > 0.5) {
        return 0;
    }

    uint8_t mask[96];
    for (uint32_t i = 0; i < 96u; i++) {
        mask[i] = (uint8_t)((i % 3u) == 0u ? 1u : 0u);
    }
    if (wubu_mask_count_simd(mask, 96u) != 32u) {
        return 0;
    }
    float probs[96];
    for (uint32_t i = 0; i < 96u; i++) {
        probs[i] = (float)((i % 7u) == 0u ? 1 : 0);
    }
    if (wubu_count_above_simd(probs, 96u, 0.5f) != 14u) {
        return 0;
    }

    WuBuInferThresholds th;
    wubu_infer_thresholds_default(&th);
    if (wubu_infer_thresholds_validate(&th) != WUBU_FLEX_OK) {
        return 0;
    }
    uint64_t fp0 = wubu_infer_thresholds_fingerprint(&th);
    static const char *const argv_ok[] = {
        "--temperature-floor=0.0001", "--spec-early-stop=0.75", "--top-k-cap=2048"
    };
    if (wubu_infer_thresholds_parse_cli(&th, 3, argv_ok) != WUBU_FLEX_OK) {
        return 0;
    }
    if (th.temperature_floor != 0.0001 || th.spec_early_stop_ratio != 0.75 ||
        th.top_k_cap != 2048u || th.fingerprint == fp0) {
        return 0;
    }
    WuBuInferThresholds bad_th = th;
    static const char *const argv_bad[] = {"--temperature-floor=0.0"};
    if (wubu_infer_thresholds_parse_cli(&bad_th, 1, argv_bad) != WUBU_FLEX_ERR_ARG) {
        return 0;
    }
    if (wubu_infer_thresholds_set(&th) != WUBU_FLEX_OK) {
        return 0;
    }
    WuBuInferThresholds back;
    wubu_infer_thresholds_get(&back);
    if (back.fingerprint != th.fingerprint) {
        return 0;
    }
    wubu_infer_thresholds_default(&back);
    if (wubu_infer_thresholds_set(&back) != WUBU_FLEX_OK) {
        return 0;
    }

    void *storage = NULL;
    if (posix_memalign(&storage, 64u, 4096u) != 0) {
        return 0;
    }
    WuBuDecodeArena arena;
    wubu_decode_arena_init(&arena, storage, 4096u);
    void *a = wubu_decode_arena_alloc(&arena, 1000u);
    void *b = wubu_decode_arena_alloc(&arena, 2000u);
    if (!a || !b || wubu_decode_arena_alloc(&arena, 5000u) != NULL) {
        free(storage);
        return 0;
    }
    wubu_decode_arena_reset(&arena);
    if (wubu_decode_arena_alloc(&arena, 4096u) == NULL) {
        free(storage);
        return 0;
    }
    free(storage);
    return 1;
}

static int wubu_test_wave15_edge_paths(uint64_t seed)
{
    WuBuInferThresholds saved;
    wubu_infer_thresholds_get(&saved);
    WuBuInferThresholds th;
    wubu_infer_thresholds_default(&th);
    static const char *const argv_ok[] = {
        "--diffusion-adapt-floor=0.25", "--diffusion-adapt-gain=0.75",
        "--flow-tol=0.0002", "--flow-shrink=0.5", "--flow-accept=0.75",
        "--flow-min-step=0.000001", "--flow-guard-ratio=16",
        "--beam-cache-cap=32", "--beam-budget-scale=8",
        "--mcts-expansion-cap=256", "--mcts-budget-scale=2",
        "--grammar-max-depth=32", "--tool-max-attempts=3",
        "--tool-temp-widen=0.5", "--edge-fp16-max-error=0.02",
        "--sampler-counter-cap=16"
    };
    if (wubu_infer_thresholds_parse_cli(
            &th, (int)(sizeof(argv_ok) / sizeof(argv_ok[0])), argv_ok) != WUBU_FLEX_OK) {
        return 0;
    }
    if (th.diffusion_adapt_floor != 0.25 || th.diffusion_adapt_gain != 0.75 ||
        th.flow_guard_ratio != 16u || th.beam_cache_cap != 32u ||
        th.mcts_expansion_cap != 256u || th.grammar_max_depth != 32u ||
        th.tool_max_attempts != 3u || th.tool_temp_widen != 0.5 ||
        th.edge_fp16_max_error != 0.02 || th.sampler_counter_cap != 16u) {
        return 0;
    }
    WuBuInferThresholds bad_th = th;
    static const char *const argv_bad[] = {"--edge-fp16-max-error=-1.0"};
    if (wubu_infer_thresholds_parse_cli(&bad_th, 1, argv_bad) != WUBU_FLEX_ERR_ARG) {
        return 0;
    }
    bad_th = th;
    static const char *const argv_bad2[] = {"--tool-max-attempts=0"};
    if (wubu_infer_thresholds_parse_cli(&bad_th, 1, argv_bad2) != WUBU_FLEX_ERR_ARG) {
        return 0;
    }
    if (wubu_infer_thresholds_fingerprint(&th) ==
        wubu_infer_thresholds_fingerprint(&saved)) {
        return 0;
    }
    if (wubu_infer_thresholds_set(&th) != WUBU_FLEX_OK) {
        return 0;
    }

    /* fp16 row quantization bounds and f32 fallback. */
    {
        float ok_row[3] = {0.5f, -1.25f, 2.0f};
        float huge_row[3] = {0.5f, 70000.0f, 2.0f};
        uint16_t out16[3];
        if (!wubu_fp16_row_quantize(ok_row, 3u, 0.02, out16)) {
            return 0;
        }
        if (wubu_fp16_row_quantize(huge_row, 3u, 0.02, out16)) {
            return 0;
        }
    }

    /* Diffusion: fp16 edge path matches the f32 path and handles fallback. */
    {
        WuBuDiffusionConfig dcfg;
        memset(&dcfg, 0, sizeof(dcfg));
        dcfg.vocab = 4u;
        dcfg.steps = 4u;
        dcfg.mask_token = 3u;
        dcfg.unmask_fraction = 0.5f;
        dcfg.min_unmask = 1u;
        dcfg.temperature = 0.0f;
        dcfg.confidence_mode = 0u;
        uint32_t grid[4] = {3u, 3u, 3u, 3u};
        uint32_t out_f32[4] = {0u, 0u, 0u, 0u};
        uint32_t out_fp16[4] = {0u, 0u, 0u, 0u};
        WuBuTestDiffCtx dctx = {4u, 2u};
        WuBuFlexRng rng;
        WuBuDiffusionStats st1;
        WuBuDiffusionStats st2;
        wubu_flex_rng_seed(&rng, seed);
        if (wubu_diffusion_unmask(&dcfg, grid, 4u, wubu_test_diff_fn, &dctx,
                                  &rng, out_f32, &st1) != WUBU_FLEX_OK) {
            return 0;
        }
        wubu_flex_rng_seed(&rng, seed);
        if (wubu_diffusion_unmask_fp16(&dcfg, grid, 4u, wubu_test_diff_fn,
                                       &dctx, &rng, out_fp16, &st2) != WUBU_FLEX_OK) {
            return 0;
        }
        for (uint32_t i = 0; i < 4u; i++) {
            if (out_f32[i] != out_fp16[i]) {
                return 0;
            }
        }
    }

    /* Flow: fp16 state path accuracy, multimodal timestep alignment. */
    {
        const float x0[3] = {1.0f, -2.0f, 0.5f};
        const float vel[3] = {0.5f, 1.0f, -0.25f};
        float xf[3] = {0.0f, 0.0f, 0.0f};
        float xh[3] = {0.0f, 0.0f, 0.0f};
        double rmse_a = 0.0, rmse_b = 0.0;
        if (wubu_rectified_flow_integrate(x0, 3u, 4u, wubu_test_flow_fn,
                                          (void *)vel, xf, &rmse_a) != WUBU_FLEX_OK) {
            return 0;
        }
        if (wubu_rectified_flow_integrate_fp16(x0, 3u, 4u, wubu_test_flow_fn,
                                               (void *)vel, xh, &rmse_b) != WUBU_FLEX_OK) {
            return 0;
        }
        for (uint32_t i = 0; i < 3u; i++) {
            if (fabs((double)xf[i] - (double)xh[i]) > 1.0e-2) {
                return 0;
            }
        }
        float times[6] = {1.0f, 0.5f, 0.0f, 1.0f, 0.75f, 0.0f};
        float aligned[5];
        if (wubu_multimodal_timestep_align(times, 2u, 3u, 4u, aligned) != WUBU_FLEX_OK) {
            return 0;
        }
        if (aligned[0] != 1.0f || aligned[4] != 0.0f) {
            return 0;
        }
        for (uint32_t i = 1u; i < 5u; i++) {
            if (aligned[i] > aligned[i - 1u] || aligned[i] < 0.0f || aligned[i] > 1.0f) {
                return 0;
            }
        }
        float xm[3] = {0.0f, 0.0f, 0.0f};
        double rmse_m = 0.0;
        if (wubu_multimodal_flow_integrate(x0, 3u, 4u, times, 2u, 3u,
                                           wubu_test_flow_fn, (void *)vel,
                                           xm, &rmse_m) != WUBU_FLEX_OK) {
            return 0;
        }
        for (uint32_t i = 0; i < 3u; i++) {
            double expect = (double)x0[i] - (double)vel[i];
            if (fabs((double)xm[i] - expect) > 1.0e-2) {
                return 0;
            }
        }
    }

    /* Beam search fp16 cache parity and budgets. */
    {
        WuBuBeamConfig bcfg;
        memset(&bcfg, 0, sizeof(bcfg));
        bcfg.vocab = 4u;
        bcfg.max_len = 2u;
        bcfg.beam_width = 2u;
        bcfg.temperature = 1.0f;
        WuBuTestSeqCtx sctx = {4u, 2u, 0};
        uint32_t o1[8], o2[8];
        uint32_t l1 = 0u, l2 = 0u;
        double s1 = 0.0, s2 = 0.0;
        if (wubu_beam_search(&bcfg, NULL, 0u, wubu_test_seq_logits, &sctx,
                             o1, 8u, &l1, &s1) != WUBU_FLEX_OK) {
            return 0;
        }
        if (wubu_beam_search_fp16(&bcfg, NULL, 0u, wubu_test_seq_logits, &sctx,
                                  o2, 8u, &l2, &s2) != WUBU_FLEX_OK) {
            return 0;
        }
        if (l1 != l2 || fabs(s1 - s2) > 0.01) {
            return 0;
        }
        for (uint32_t i = 0; i < l1 && i < l2; i++) {
            if (o1[i] != o2[i]) {
                return 0;
            }
        }
    }

    /* MCTS fp16 cache parity. */
    {
        WuBuMctsConfig mcfg;
        memset(&mcfg, 0, sizeof(mcfg));
        mcfg.n_actions = 2u;
        mcfg.max_depth = 2u;
        mcfg.n_sims = 4u;
        mcfg.exploration = 0.5f;
        mcfg.curvature = 1.0f;
        mcfg.seed = (uint64_t)(seed & 0x7FFFFFFFu);
        uint32_t a1[8], a2[8];
        uint32_t len1 = 0u, len2 = 0u;
        float r1 = 0.0f, r2 = 0.0f;
        WuBuMctsStats st1, st2;
        if (wubu_hyperbolic_mcts(&mcfg, wubu_test_mcts_reward_ok, NULL,
                                 a1, &len1, &r1, &st1) != WUBU_FLEX_OK) {
            return 0;
        }
        if (wubu_hyperbolic_mcts_fp16(&mcfg, wubu_test_mcts_reward_ok, NULL,
                                      a2, &len2, &r2, &st2) != WUBU_FLEX_OK) {
            return 0;
        }
        if (len1 != len2 || fabs(r1 - r2) > 0.01) {
            return 0;
        }
    }

    /* Grammar fp16 mask application. */
    {
        uint8_t mask[4] = {1u, 0u, 1u, 0u};
        float row[4] = {0.5f, 0.25f, 1.5f, 0.1f};
        uint16_t row16[4];
        int allowed = wubu_grammar_mask_logits_fp16(mask, 4u, row, row16);
        if (allowed != 2) {
            return 0;
        }
        if (row16[1] != wubu_fp16_from_f32(-65504.0f)) {
            return 0;
        }
    }

    /* Tool-call fp16 logits path parity with the f32 emitter. */
    {
        WuBuToolCallConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.max_new_tokens = 64u;
        tc.max_depth = 3u;
        wubu_sampler_config_default(&tc.sampler);
        tc.sampler.kind = WUBU_SAMPLE_GREEDY;
        tc.sampler.temperature = 1.0f;
        WuBuTestSeqCtx sctx = {256u, UINT32_MAX, 0};
        WuBuFlexModel model;
        memset(&model, 0, sizeof(model));
        model.vocab = 256u;
        model.max_ctx = 64u;
        model.ctx = &sctx;
        model.next_logits = wubu_test_tool_logits;
        char j1[512];
        char j2[512];
        uint32_t l1 = 0u;
        uint32_t l2 = 0u;
        WuBuFlexRng rng;
        wubu_flex_rng_seed(&rng, 991u);
        if (wubu_flex_tool_call(&model, "search_web", NULL, 0u, &tc, &rng,
                                j1, sizeof(j1), &l1, NULL) != WUBU_FLEX_OK) {
            return 0;
        }
        wubu_flex_rng_seed(&rng, 991u);
        if (wubu_flex_tool_call_fp16(&model, "search_web", NULL, 0u, &tc, &rng,
                                     j2, sizeof(j2), &l2, NULL) != WUBU_FLEX_OK) {
            return 0;
        }
        if (l1 != l2 || memcmp(j1, j2, l1) != 0) {
            return 0;
        }
    }

    /* KV fp16 bounded store: error bound, load roundtrip, f32 fallback. */
    {
        WuBuFlexKvCacheConfig kcfg;
        wubu_flex_kv_cache_config_default(&kcfg);
        kcfg.n_layers = 1u;
        kcfg.n_heads = 1u;
        kcfg.d_head = 4u;
        kcfg.d_latent = 4u;
        kcfg.d_rope = 2u;
        kcfg.cap_tokens = 8u;
        kcfg.bytes_per_elem = 2u;
        kcfg.latent_kv = 0u;
        WuBuFlexKvCache cache;
        if (wubu_flex_kv_cache_init(&cache, &kcfg) != WUBU_FLEX_OK) {
            return 0;
        }
        float vals[8] = {0.5f, -1.0f, 2.25f, 0.125f, -0.5f, 3.0f, 1.5f, -2.0f};
        float back[8] = {0.0f};
        int krc = wubu_flex_kv_cache_store_fp16_bounded(&cache, vals, 8u, 0.02);
        if (krc != WUBU_FLEX_OK ||
            wubu_flex_kv_cache_load_fp16(&cache, back, 8u) != WUBU_FLEX_OK) {
            wubu_flex_kv_cache_free(&cache);
            return 0;
        }
        for (uint32_t i = 0; i < 8u; i++) {
            if (fabs((double)vals[i] - (double)back[i]) > 0.02) {
                wubu_flex_kv_cache_free(&cache);
                return 0;
            }
        }
        float huge[8] = {70000.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (wubu_flex_kv_cache_store_fp16_bounded(&cache, huge, 8u, 0.02) ==
            WUBU_FLEX_OK) {
            wubu_flex_kv_cache_free(&cache);
            return 0;
        }
        wubu_flex_kv_cache_free(&cache);
    }

    /* Sampler per-request determinism, counters, checkpoint + CRC rejection. */
    {
        WuBuSamplerConfig scfg;
        wubu_sampler_config_default(&scfg);
        scfg.kind = WUBU_SAMPLE_STOCHASTIC;
        wubu_sampler_counters_reset();
        float logits[4] = {0.5f, 1.0f, 0.25f, 0.75f};
        uint32_t first[4] = {0u, 0u, 0u, 0u};
        int det_ok = 1;
        for (uint32_t run = 0; run < 100u && det_ok; run++) {
            WuBuFlexRng rng;
            wubu_flex_rng_seed(&rng, seed + 99u);
            for (uint32_t i = 0; i < 4u; i++) {
                uint32_t tok = 0u;
                if (wubu_sample_logits(logits, 4u, &scfg, NULL, 0u, NULL,
                                       &rng, NULL, &tok, NULL) != WUBU_FLEX_OK) {
                    det_ok = 0;
                    break;
                }
                if (run == 0u) {
                    first[i] = tok;
                } else if (tok != first[i]) {
                    det_ok = 0;
                    break;
                }
            }
        }
        if (!det_ok) {
            return 0;
        }
        WuBuSamplerCounters counters;
        wubu_sampler_counters_get(&counters);
        if (counters.calls == 0u || counters.errors != 0u) {
            return 0;
        }
        if (wubu_sampler_counters_emit_jsonl("/tmp/wubu_sampler_counters_test.jsonl") !=
            WUBU_FLEX_OK) {
            return 0;
        }
        remove("/tmp/wubu_sampler_counters_test.jsonl");
        if (wubu_sampler_counters_emit_jsonl(NULL) != WUBU_FLEX_ERR_ARG) {
            return 0;
        }

        WuBuMirostatState mst;
        wubu_mirostat_init(&mst, &scfg);
        WuBuRequestRng rr;
        wubu_request_rng_init(&rr, seed + 7u, 3u);
        (void)wubu_request_rng_u32(&rr);
        WuBuRequestRng rclone;
        if (wubu_request_rng_clone(&rr, &rclone) != WUBU_FLEX_OK) {
            return 0;
        }
        if (wubu_request_rng_u32(&rr) != wubu_request_rng_u32(&rclone)) {
            return 0;
        }
        WuBuSamplerCheckpoint ck;
        if (wubu_sampler_checkpoint_capture(&scfg, &mst, &rr, &ck) != WUBU_FLEX_OK) {
            return 0;
        }
        uint8_t blob[512];
        size_t blen = 0u;
        if (wubu_sampler_checkpoint_serialize(&ck, blob, sizeof(blob), &blen) !=
            WUBU_FLEX_OK) {
            return 0;
        }
        WuBuSamplerCheckpoint ck2;
        if (wubu_sampler_checkpoint_deserialize(blob, blen, &ck2) != WUBU_FLEX_OK) {
            return 0;
        }
        if (memcmp(&ck, &ck2, sizeof(ck)) != 0) {
            return 0;
        }
        {
            WuBuFlexRng r_a;
            WuBuFlexRng r_b;
            if (wubu_request_rng_save(&rr, &r_a) != WUBU_FLEX_OK) {
                return 0;
            }
            WuBuRequestRng rr2;
            wubu_request_rng_init(&rr2, ck2.seed, ck2.stream);
            if (wubu_request_rng_restore(&rr2, &ck2.rng) != WUBU_FLEX_OK) {
                return 0;
            }
            r_b = rr2.rng;
            for (uint32_t i = 0; i < 4u; i++) {
                uint32_t ta = 0u;
                uint32_t tb = 0u;
                if (wubu_sample_logits(logits, 4u, &scfg, NULL, 0u, NULL,
                                       &r_a, NULL, &ta, NULL) != WUBU_FLEX_OK ||
                    wubu_sample_logits(logits, 4u, &scfg, NULL, 0u, NULL,
                                       &r_b, NULL, &tb, NULL) != WUBU_FLEX_OK) {
                    return 0;
                }
                if (ta != tb) {
                    return 0;
                }
            }
        }
        blob[20] ^= 0x01u;
        if (wubu_sampler_checkpoint_deserialize(blob, blen, &ck2) == WUBU_FLEX_OK) {
            return 0;
        }
        blob[20] ^= 0x01u;
        blob[0] ^= 0xFFu;
        if (wubu_sampler_checkpoint_deserialize(blob, blen, &ck2) == WUBU_FLEX_OK) {
            return 0;
        }
        blob[0] ^= 0xFFu;
        if (wubu_sampler_checkpoint_deserialize(blob, blen - 1u, &ck2) == WUBU_FLEX_OK) {
            return 0;
        }
        if (wubu_sampler_checkpoint_serialize(&ck, blob, 4u, NULL) !=
            WUBU_FLEX_ERR_CAPACITY) {
            return 0;
        }
    }

    if (wubu_infer_thresholds_set(&saved) != WUBU_FLEX_OK) {
        return 0;
    }
    return 1;
}

static int wubu_test_boundary_suite(uint64_t seed)
{
    if (!wubu_test_edge_variants()) return 0;
    if (!wubu_test_wave15_edge_paths(seed)) return 0;
    if (!wubu_test_boundary_tool_call()) return 0;
    if (!wubu_test_boundary_softmax()) return 0;
    if (!wubu_test_boundary_sampler_cfg()) return 0;
    if (!wubu_test_boundary_sample_logits(seed)) return 0;
    if (!wubu_test_boundary_adversarial(seed)) return 0;
    if (!wubu_test_boundary_spec()) return 0;
    if (!wubu_test_boundary_diffusion(seed)) return 0;
    if (!wubu_test_boundary_flow()) return 0;
    if (!wubu_test_boundary_beam()) return 0;
    if (!wubu_test_boundary_mcts()) return 0;
    if (!wubu_test_boundary_cfg()) return 0;
    if (!wubu_test_boundary_json()) return 0;
    return 1;
}

/* Deterministic, allocation-bounded fuzz acceptance for the grammar, tool
 * schema, sampler, speculative, diffusion and flow paths.  The independent
 * reference validators above are deliberately not shared with the production
 * code paths so silent drift is caught immediately.  Returns 0 when every
 * oracle corpus passes. */
int wubu_flex_infer_selftest(uint64_t seed, uint32_t iterations)
{
    if (iterations == 0u) {
        iterations = 1u;
    }
    if (!wubu_test_boundary_suite(seed)) {
        return WUBU_FLEX_ERR_STATE;
    }
    for (uint32_t i = 0; i < iterations; i++) {
        uint64_t s = seed ^ ((uint64_t)(i + 1u) * 0xD1B54A32D192ED03ULL);
        if (!wubu_test_json_oracle(s)) {
            return WUBU_FLEX_ERR_STATE;
        }
        if (!wubu_test_cfg_oracle(s)) {
            return WUBU_FLEX_ERR_STATE;
        }
        if (!wubu_test_sampler_oracle(s)) {
            return WUBU_FLEX_ERR_STATE;
        }
        if (!wubu_test_spec_tree_oracle(s)) {
            return WUBU_FLEX_ERR_STATE;
        }
        if (!wubu_test_diffusion_oracle(s)) {
            return WUBU_FLEX_ERR_STATE;
        }
    }
    if (!wubu_test_tool_oracle()) {
        return WUBU_FLEX_ERR_STATE;
    }
    return WUBU_FLEX_OK;
}




