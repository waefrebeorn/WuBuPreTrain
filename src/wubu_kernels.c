/*
 * wubu_kernels.c -- WuBu Wave 8C SIMD / quantization / tiled GEMM / Mobius kernels.
 *
 * Pure C11. The scalar implementation is always available; AVX2+FMA and
 * AVX-512F kernels are compiled as target-attributed functions and selected at
 * run time from CPUID + XGETBV state, independent of build flags.
 */
#include "wubu_kernels.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define WUBU_KERNELS_X86 1
#include <cpuid.h>
#include <immintrin.h>
#define WUBU_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WUBU_TARGET_F16C   __attribute__((target("avx2,fma,f16c")))
#define WUBU_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#define WUBU_TARGET_AVX512VNNI __attribute__((target("avx512f,avx512vnni,fma")))
#else
#define WUBU_KERNELS_X86 0
#define WUBU_TARGET_AVX2
#define WUBU_TARGET_F16C
#define WUBU_TARGET_AVX512
#define WUBU_TARGET_AVX512VNNI
#endif

#define WUBU_PI_F        3.14159265358979323846f
#define WUBU_LN2_F       0.69314718055994530942f
#define WUBU_INV_LN2_F   1.44269504088896340736f
#define WUBU_SQRT2_F     1.41421356237309504880f
#define WUBU_SQRT_2_OVER_PI_F 0.79788456080286535588f

#if defined(__GNUC__) && !defined(__clang__)
#define WUBU_NO_VEC __attribute__((optimize("no-tree-vectorize")))
#define WUBU_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#define WUBU_NO_VEC
#define WUBU_ALWAYS_INLINE static inline
#endif

/* ========================================================================= */
/* Fast scalar math helpers (W2500-2532 .. W2500-2534)                       */
/* ========================================================================= */

WUBU_ALWAYS_INLINE uint16_t k_f32_to_f16_bits(float f)
{
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mantissa = x & 0x7FFFFFu;
    int32_t exponent = (int32_t)((x >> 23) & 0xFFu) - 127;

    if (exponent == 128) {
        if (mantissa == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | 0x0200u | (mantissa >> 13));
    }
    if (exponent > 15) return (uint16_t)(sign | 0x7C00u);
    if (exponent >= -14) {
        uint32_t h = sign | ((uint32_t)(exponent + 15) << 10) | (mantissa >> 13);
        uint32_t rem = mantissa & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        return (uint16_t)h;
    }
    if (exponent >= -24) {
        uint32_t full = mantissa | 0x800000u;
        int shift = -14 - exponent;
        uint32_t h = full >> (13 + shift);
        uint32_t rem = full & ((1u << (13 + shift)) - 1u);
        uint32_t halfway = 1u << (12 + shift);
        if (rem > halfway || (rem == halfway && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    return (uint16_t)sign;
}

WUBU_ALWAYS_INLINE float k_f16_bits_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -14;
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
        bits = sign | (((exp - 15u) + 127u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

float wubu_kfast_exp_f32(float x)
{
    if (x > 88.3762626647949f) return INFINITY;
    if (x < -87.3365447505531f) return 0.0f;
    float n = roundf(x * WUBU_INV_LN2_F);
    float r = fmaf(-n, WUBU_LN2_F, x);
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6.0f +
              r * (1.0f / 24.0f + r * (1.0f / 120.0f + r * (1.0f / 720.0f))))));
    return ldexpf(p, (int)n);
}

static float k_fast_log_f32(float x)
{
    if (x <= 0.0f) return (x == 0.0f) ? -INFINITY : NAN;
    int e = 0;
    float m = frexpf(x, &e);
    m *= 2.0f;
    e -= 1;
    if (m > WUBU_SQRT2_F) {
        m *= 0.5f;
        e += 1;
    }
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float poly = y * (2.0f + y2 * (2.0f / 3.0f + y2 * (2.0f / 5.0f +
                        y2 * (2.0f / 7.0f + y2 * (2.0f / 9.0f)))));
    return poly + (float)e * WUBU_LN2_F;
}

static float k_fast_log1p_f32(float t)
{
    if (t <= -1.0f) return (t == -1.0f) ? -INFINITY : NAN;
    if (t < 2.0f) {
        float y = t / (2.0f + t);
        float y2 = y * y;
        float p = 2.0f / 19.0f;
        p = fmaf(p, y2, 2.0f / 17.0f);
        p = fmaf(p, y2, 2.0f / 15.0f);
        p = fmaf(p, y2, 2.0f / 13.0f);
        p = fmaf(p, y2, 2.0f / 11.0f);
        p = fmaf(p, y2, 2.0f / 9.0f);
        p = fmaf(p, y2, 2.0f / 7.0f);
        p = fmaf(p, y2, 2.0f / 5.0f);
        p = fmaf(p, y2, 2.0f / 3.0f);
        p = fmaf(p, y2, 2.0f);
        return y * p;
    }
    return k_fast_log_f32(1.0f + t);
}

float wubu_kfast_tanh_f32(float x)
{
    float a = fabsf(x);
    if (a >= 9.0f) return copysignf(1.0f, x);
    if (a < 2.0f) {
        float x2 = x * x;
        float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
        float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2));
        return num / den;
    }
    float e = wubu_kfast_exp_f32(2.0f * a);
    float t = (e - 1.0f) / (e + 1.0f);
    return copysignf(t, x);
}

float wubu_kfast_atanh_f32(float x)
{
    if (x <= -1.0f) return -INFINITY;
    if (x >= 1.0f) return INFINITY;
    float a = fabsf(x);
    if (a < 0.5f) {
        float x2 = x * x;
        float p = 1.0f / 19.0f;
        p = fmaf(p, x2, 1.0f / 17.0f);
        p = fmaf(p, x2, 1.0f / 15.0f);
        p = fmaf(p, x2, 1.0f / 13.0f);
        p = fmaf(p, x2, 1.0f / 11.0f);
        p = fmaf(p, x2, 1.0f / 9.0f);
        p = fmaf(p, x2, 1.0f / 7.0f);
        p = fmaf(p, x2, 1.0f / 5.0f);
        p = fmaf(p, x2, 1.0f / 3.0f);
        p = fmaf(p, x2, 1.0f);
        return x * p;
    }
    float t = 0.5f * k_fast_log_f32((1.0f + a) / (1.0f - a));
    return copysignf(t, x);
}

float wubu_kfast_acosh_f32(float x)
{
    if (x < 1.0f) return 0.0f;
    if (x > 1.0e19f) return k_fast_log_f32(x) + WUBU_LN2_F;
    float d = x - 1.0f;
    float s = sqrtf(d * (x + 1.0f));
    return k_fast_log1p_f32(d + s);
}

/* ========================================================================= */
/* Kernel threshold configuration (WuBuConfig kernel section)                  */
/* ========================================================================= */
/*
 * Tunable thresholds used by the audited kernel paths live in this validated
 * table; block-format constants (8-bit code range, 4-bit nibbles, binary16
 * exponent layout) remain part of the format definitions. Callers that own
 * WuBuConfig can embed these four fields and fold the fingerprint below into
 * the model config fingerprint. This file owns the defaults, range checks and
 * the "--kernel-<name>=<value>" CLI override parser.
 */
typedef struct {
    float    eps_floor;      /* minimum epsilon, [FLT_EPSILON, 1.0]         */
    float    ball_margin;    /* 1 - interior ball limit, (0.0, 0.5]        */
    uint32_t q8_code_max;    /* Q8_0 symmetric code limit, [1, 127]        */
    uint32_t q4_code_max;    /* Q4_K sub-block code limit, [1, 15]         */
} WuBuKernelConfig;

static _Atomic float    g_cfg_eps_floor   = FLT_EPSILON;
static _Atomic float    g_cfg_ball_margin = 16384.0f * FLT_EPSILON;
static _Atomic uint32_t g_cfg_q8_code_max = 127u;
static _Atomic uint32_t g_cfg_q4_code_max = 15u;

static void k_cfg_default_value(WuBuKernelConfig *cfg)
{
    cfg->eps_floor   = FLT_EPSILON;
    cfg->ball_margin = 16384.0f * FLT_EPSILON;
    cfg->q8_code_max = 127u;
    cfg->q4_code_max = 15u;
}

void wubu_kernel_config_default(WuBuKernelConfig *cfg)
{
    if (cfg) k_cfg_default_value(cfg);
}

/* Range validation. Returns 0 when every field is representable and inside
 * its documented interval; fills err_buf with a single-line reason otherwise. */
int wubu_kernel_config_validate(const WuBuKernelConfig *cfg,
                                char *err_buf, size_t err_cap)
{
    if (!cfg) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "config is NULL");
        return -1;
    }
    const char *why = NULL;
    if (!isfinite(cfg->eps_floor) || cfg->eps_floor < FLT_EPSILON ||
        cfg->eps_floor > 1.0f) {
        why = "eps_floor must be in [FLT_EPSILON, 1.0]";
    } else if (!isfinite(cfg->ball_margin) || cfg->ball_margin <= 0.0f ||
               cfg->ball_margin > 0.5f) {
        why = "ball_margin must be in (0.0, 0.5]";
    } else if (cfg->q8_code_max < 1u || cfg->q8_code_max > 127u) {
        why = "q8_code_max must be in [1, 127]";
    } else if (cfg->q4_code_max < 1u || cfg->q4_code_max > 15u) {
        why = "q4_code_max must be in [1, 15]";
    }
    if (why) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "%s", why);
        return -1;
    }
    if (err_buf && err_cap) err_buf[0] = '\0';
    return 0;
}

int wubu_kernel_config_set(const WuBuKernelConfig *cfg)
{
    if (wubu_kernel_config_validate(cfg, NULL, 0) != 0) return -1;
    atomic_store_explicit(&g_cfg_eps_floor, cfg->eps_floor, memory_order_relaxed);
    atomic_store_explicit(&g_cfg_ball_margin, cfg->ball_margin, memory_order_relaxed);
    atomic_store_explicit(&g_cfg_q8_code_max, cfg->q8_code_max, memory_order_relaxed);
    atomic_store_explicit(&g_cfg_q4_code_max, cfg->q4_code_max, memory_order_relaxed);
    return 0;
}

void wubu_kernel_config_get(WuBuKernelConfig *cfg)
{
    if (!cfg) return;
    cfg->eps_floor   = atomic_load_explicit(&g_cfg_eps_floor, memory_order_relaxed);
    cfg->ball_margin = atomic_load_explicit(&g_cfg_ball_margin, memory_order_relaxed);
    cfg->q8_code_max = atomic_load_explicit(&g_cfg_q8_code_max, memory_order_relaxed);
    cfg->q4_code_max = atomic_load_explicit(&g_cfg_q4_code_max, memory_order_relaxed);
}

static uint64_t k_fnv1a_bytes(uint64_t hash, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

/* Stable 64-bit FNV-1a fingerprint of the active kernel thresholds. Folding
 * this into wubu_config_fingerprint() makes threshold changes a config
 * mismatch on resume instead of a silent behavioural drift. */uint64_t wubu_kernel_config_fingerprint(void)
{
    WuBuKernelConfig cfg;
    wubu_kernel_config_get(&cfg);
    uint32_t q8 = cfg.q8_code_max, q4 = cfg.q4_code_max;
    uint64_t h = 1469598103934665603ull;
    h = k_fnv1a_bytes(h, &cfg.eps_floor, sizeof(cfg.eps_floor));
    h = k_fnv1a_bytes(h, &cfg.ball_margin, sizeof(cfg.ball_margin));
    h = k_fnv1a_bytes(h, &q8, sizeof(q8));
    h = k_fnv1a_bytes(h, &q4, sizeof(q4));
    return h;
}

/* CLI override parser: accepts "--kernel-<name>=<value>" (or the bare
 * "<name>=<value>" form). Returns 0 on success, -1 on malformed/unknown or
 * out-of-range input, leaving the active config untouched on failure. */
int wubu_kernel_config_parse_cli(const char *arg)
{
    if (!arg) return -1;
    while (*arg == '-') arg++;
    if (strncmp(arg, "kernel-", 7) == 0) arg += 7;
    const char *eq = strchr(arg, '=');
    if (!eq) return -1;
    size_t klen = (size_t)(eq - arg);
    const char *vs = eq + 1;
    char *end = NULL;
    double dv = strtod(vs, &end);
    if (end == vs || *end != '\0' || !isfinite(dv)) return -1;

    WuBuKernelConfig cfg;
    wubu_kernel_config_get(&cfg);
    if (klen == 9 && strncmp(arg, "eps-floor", 9) == 0) {
        cfg.eps_floor = (float)dv;
    } else if (klen == 11 && strncmp(arg, "ball-margin", 11) == 0) {
        cfg.ball_margin = (float)dv;
    } else if (klen == 11 && strncmp(arg, "q8-code-max", 11) == 0) {
        if (dv < 1.0 || dv > 127.0 || dv != (double)(uint32_t)dv) return -1;
        cfg.q8_code_max = (uint32_t)dv;
    } else if (klen == 11 && strncmp(arg, "q4-code-max", 11) == 0) {
        if (dv < 1.0 || dv > 15.0 || dv != (double)(uint32_t)dv) return -1;
        cfg.q4_code_max = (uint32_t)dv;
    } else {
        return -1;
    }
    return wubu_kernel_config_set(&cfg);
}

/* ========================================================================= */
/* Finite / epsilon / norm-bound guards shared by every dispatched kernel      */
/* ========================================================================= */

/* Saturate non-finite results to finite values so extreme curvature/scale
 * inputs cannot propagate NaN/Inf silently through the attention and
 * hyperbolic fast paths. NaN maps to 0, +/-Inf saturates to +/-FLT_MAX. */
WUBU_ALWAYS_INLINE float k_clamp_finite_f32(float v)
{
    if (isnan(v)) return 0.0f;
    if (isinf(v)) return (v > 0.0f) ? FLT_MAX : -FLT_MAX;
    return v;
}

/* Derive an epsilon floor from the caller-supplied epsilon. Negated/zero/NaN
 * epsilons are replaced by the validated eps_floor threshold from the kernel
 * configuration (default FLT_EPSILON, a representation property). */
WUBU_ALWAYS_INLINE float k_eps_floor_f32(float eps)
{
    float floor_v = atomic_load_explicit(&g_cfg_eps_floor, memory_order_relaxed);
    if (!(eps > 0.0f) || !isfinite(eps)) return floor_v;
    return (eps < floor_v) ? floor_v : eps;
}

/* Curvature guard: finite, non-negative. Degenerate curvature falls back to
 * the Euclidean limit (c == 0), which the formulas handle exactly. */
WUBU_ALWAYS_INLINE float k_curvature_guard_f32(float c)
{
    if (!isfinite(c) || c <= 0.0f) return 0.0f;
    return c;
}

/* Interior-of-ball limit derived from the configured ball_margin threshold
 * (default 2^14 * FLT_EPSILON = 0.001953125 -> limit 0.998046875), keeping
 * c * ||x||^2 <= 0.999 with headroom for accumulated rounding. */
WUBU_ALWAYS_INLINE float k_ball_limit_f32(void)
{
    float margin = atomic_load_explicit(&g_cfg_ball_margin, memory_order_relaxed);
    return 1.0f - margin;
}

/* Overflow-free bounded element count for the block-quantized matvecs. */
WUBU_ALWAYS_INLINE bool k_size_mul_ok(size_t a, size_t b, size_t elem_size)
{
    if (a != 0u && b > SIZE_MAX / a) return false;
    size_t total = a * b;
    if (elem_size != 0u && total > SIZE_MAX / elem_size) return false;
    return true;
}

/* ========================================================================= */
/* W2500-2500 / W2500-2501: CPUID + XGETBV dispatch                           */
/* ========================================================================= */

static _Atomic int g_forced_isa = WUBU_KERNEL_ISA_AUTO;
static _Atomic int g_caps_ready = 0;
static _Atomic int g_caps_bits = 0;
static _Atomic int g_best_isa = WUBU_KERNEL_ISA_SCALAR;
static _Atomic int g_active_isa = 0;
static _Atomic unsigned g_dispatch_gen = 1u;
static _Atomic int g_selfcheck_state = 0; /* 0 pending, 1 running, 2 done */
static _Atomic size_t g_selfcheck_failures = 0;

/* D18 hot-path instrumentation: counts scalar libm exp/log calls made by the
 * wired RMSNorm/softmax path and by any scalar-ISA kernel fallback. */
static _Atomic uint64_t g_scalar_transcendental_calls = 0;

void wubu_kernel_scalar_transcendental_reset(void)
{
    atomic_store_explicit(&g_scalar_transcendental_calls, 0u, memory_order_release);
}

void wubu_kernel_scalar_transcendental_note(void)
{
    atomic_fetch_add_explicit(&g_scalar_transcendental_calls, 1u, memory_order_relaxed);
}

uint64_t wubu_kernel_scalar_transcendental_count(void)
{
    return atomic_load_explicit(&g_scalar_transcendental_calls, memory_order_acquire);
}

static void k_maybe_run_self_check(void);
size_t wubu_kernel_self_check_failures(void);

/* Hoisted dispatch state: each thread caches the resolved ISA and only pays
 * one relaxed atomic generation check per kernel call instead of an acquire
 * load of the active-ISA table plus a branchy re-resolution. */
static _Thread_local WuBuKernelIsa t_active_isa = WUBU_KERNEL_ISA_SCALAR;
static _Thread_local unsigned t_active_gen = 0u;

WUBU_ALWAYS_INLINE WuBuKernelIsa k_get_isa(void)
{
    unsigned gen = atomic_load_explicit(&g_dispatch_gen, memory_order_acquire);
    if (t_active_gen != gen) {
        t_active_isa = wubu_kernel_active_isa();
        t_active_gen = gen;
    }
    return t_active_isa;
}

static void k_bump_dispatch_gen(void)
{
    atomic_fetch_add_explicit(&g_dispatch_gen, 1u, memory_order_release);
}

static WuBuKernelIsa k_resolve_active_isa(void)
{
    WuBuKernelIsa best = (WuBuKernelIsa)atomic_load_explicit(&g_best_isa, memory_order_relaxed);
    WuBuKernelIsa forced = (WuBuKernelIsa)atomic_load_explicit(&g_forced_isa, memory_order_relaxed);
    if (forced == WUBU_KERNEL_ISA_AUTO) return best;
    if (forced == WUBU_KERNEL_ISA_SCALAR) return WUBU_KERNEL_ISA_SCALAR;
    if (forced == WUBU_KERNEL_ISA_AVX2) {
        return (best == WUBU_KERNEL_ISA_AVX2 || best == WUBU_KERNEL_ISA_AVX512F)
                   ? WUBU_KERNEL_ISA_AVX2
                   : best;
    }
    if (forced == WUBU_KERNEL_ISA_AVX512F) {
        return (best == WUBU_KERNEL_ISA_AVX512F) ? WUBU_KERNEL_ISA_AVX512F : best;
    }
    return best;
}

static void k_refresh_active_isa(void)
{
    atomic_store_explicit(&g_active_isa, (int)k_resolve_active_isa(), memory_order_release);
}

static unsigned k_caps_to_bits(WuBuKernelCaps c)
{
    return (unsigned)((c.avx2 ? 1u : 0u) |
                      (c.fma ? 2u : 0u) |
                      (c.f16c ? 4u : 0u) |
                      (c.avx512f ? 8u : 0u) |
                      (c.avx512_vnni ? 16u : 0u) |
                      (c.os_avx ? 32u : 0u) |
                      (c.os_avx512 ? 64u : 0u));
}

static WuBuKernelCaps k_bits_to_caps(unsigned b)
{
    WuBuKernelCaps c;
    memset(&c, 0, sizeof(c));
    c.avx2        = (b & 1u) != 0u;
    c.fma         = (b & 2u) != 0u;
    c.f16c        = (b & 4u) != 0u;
    c.avx512f     = (b & 8u) != 0u;
    c.avx512_vnni = (b & 16u) != 0u;
    c.os_avx      = (b & 32u) != 0u;
    c.os_avx512   = (b & 64u) != 0u;
    return c;
}

static WuBuKernelCaps k_detect_caps_raw(void)
{
    WuBuKernelCaps caps;
    memset(&caps, 0, sizeof(caps));
#if WUBU_KERNELS_X86
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool fma_hw  = (ecx & (1u << 12)) != 0u;
        bool f16c_hw = (ecx & (1u << 29)) != 0u;
        if (osxsave) {
            uint32_t xcr0_lo = 0, xcr0_hi = 0;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            (void)xcr0_hi;
            caps.os_avx    = (xcr0_lo & 0x06u) == 0x06u;
            caps.os_avx512 = (xcr0_lo & 0xE6u) == 0xE6u;
        }
        unsigned int max_leaf = __get_cpuid_max(0, NULL);
        if (max_leaf >= 7u) {
            unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
            __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
            if (caps.os_avx) {
                caps.avx2 = (ebx7 & (1u << 5)) != 0u;
                caps.fma  = fma_hw;
                caps.f16c = f16c_hw;
            }
            if (caps.os_avx512) {
                caps.avx512f     = (ebx7 & (1u << 16)) != 0u;
                caps.avx512_vnni = (ecx7 & (1u << 11)) != 0u;
            }
        }
    }
#endif
    return caps;
}

WuBuKernelCaps wubu_kernel_detect_caps(void)
{
    if (!atomic_load_explicit(&g_caps_ready, memory_order_acquire)) {
        WuBuKernelCaps caps = k_detect_caps_raw();
        atomic_store_explicit(&g_caps_bits, (int)k_caps_to_bits(caps), memory_order_relaxed);
        WuBuKernelIsa best = WUBU_KERNEL_ISA_SCALAR;
        if (caps.avx512f) best = WUBU_KERNEL_ISA_AVX512F;
        else if (caps.avx2 && caps.fma) best = WUBU_KERNEL_ISA_AVX2;
        atomic_store_explicit(&g_best_isa, (int)best, memory_order_relaxed);
        atomic_store_explicit(&g_caps_ready, 1, memory_order_release);
        k_refresh_active_isa();
        k_bump_dispatch_gen();
        k_maybe_run_self_check();
    }
    return k_bits_to_caps((unsigned)atomic_load_explicit(&g_caps_bits, memory_order_relaxed));
}

void wubu_kernel_set_forced_isa(WuBuKernelIsa isa)
{
    atomic_store(&g_forced_isa, (int)isa);
    k_refresh_active_isa();
    k_bump_dispatch_gen();
}

WuBuKernelIsa wubu_kernel_forced_isa(void)
{
    return (WuBuKernelIsa)atomic_load(&g_forced_isa);
}

static WuBuKernelIsa k_best_supported_isa(void)
{
    if (!atomic_load_explicit(&g_caps_ready, memory_order_acquire)) {
        (void)wubu_kernel_detect_caps();
    }
    return (WuBuKernelIsa)atomic_load_explicit(&g_best_isa, memory_order_relaxed);
}

WuBuKernelIsa wubu_kernel_active_isa(void)
{
    int active = atomic_load_explicit(&g_active_isa, memory_order_acquire);
    if (active != 0) return (WuBuKernelIsa)active;
    (void)k_best_supported_isa();
    k_refresh_active_isa();
    return (WuBuKernelIsa)atomic_load_explicit(&g_active_isa, memory_order_relaxed);
}

const char *wubu_kernel_isa_name(WuBuKernelIsa isa)
{
    switch (isa) {
    case WUBU_KERNEL_ISA_SCALAR:  return "scalar_c11";
    case WUBU_KERNEL_ISA_AVX2:    return "avx2_fma";
    case WUBU_KERNEL_ISA_AVX512F: return "avx512f_fma";
    case WUBU_KERNEL_ISA_AUTO:
    default:                      return "auto";
    }
}

/* ========================================================================= */
/* W2500-2536: structured kernel scorecard + CRC-protected state section      */
/* ========================================================================= */
/*
 * Bounded-cardinality telemetry for the dispatched reductions/axpy and the
 * quantized/fused kernels: one fixed slot per operation (WUBU_KOP_COUNT), so
 * the JSONL scorecard cardinality can never grow with input shape. Each slot
 * records calls, elements processed, CPU cycle totals and error totals.
 */
typedef enum {
    WUBU_KOP_DOT = 0,
    WUBU_KOP_AXPY,
    WUBU_KOP_NORM2,
    WUBU_KOP_DOT3,
    WUBU_KOP_DOT_AXPY_NORM,
    WUBU_KOP_MATVEC_Q8,
    WUBU_KOP_MATVEC_Q8_VNNI4,
    WUBU_KOP_MATVEC_Q4,
    WUBU_KOP_MATVEC_Q4_VNNI4,
    WUBU_KOP_MATVEC_FP16,
    WUBU_KOP_MOBIUS_NORM2_EXP,
    WUBU_KOP_RMSNORM_SWIGLU,
    WUBU_KOP_RMSNORM_SWIGLU_BWD,
    WUBU_KOP_QUANTIZE,
    WUBU_KOP_COUNT
} WuBuKernelOp;

typedef struct {
    uint64_t calls;
    uint64_t elements;
    uint64_t cycles;
    uint64_t errors;
} WuBuKernelOpCounters;

static _Atomic uint64_t g_kop_calls[WUBU_KOP_COUNT];
static _Atomic uint64_t g_kop_elements[WUBU_KOP_COUNT];
static _Atomic uint64_t g_kop_cycles[WUBU_KOP_COUNT];
static _Atomic uint64_t g_kop_errors[WUBU_KOP_COUNT];

WUBU_ALWAYS_INLINE uint64_t k_cycle_stamp(void)
{
#if WUBU_KERNELS_X86
    return (uint64_t)__rdtsc();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

WUBU_ALWAYS_INLINE void k_op_record(WuBuKernelOp op, size_t elems,
                                           uint64_t t0, bool error)
{
    uint64_t dt = k_cycle_stamp() - t0;
    atomic_fetch_add_explicit(&g_kop_calls[op], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_kop_elements[op], (uint64_t)elems,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&g_kop_cycles[op], dt, memory_order_relaxed);
    if (error)
        atomic_fetch_add_explicit(&g_kop_errors[op], 1u, memory_order_relaxed);
}

void wubu_kernel_counters_reset(void)
{
    for (int op = 0; op < WUBU_KOP_COUNT; op++) {
        atomic_store_explicit(&g_kop_calls[op], 0u, memory_order_relaxed);
        atomic_store_explicit(&g_kop_elements[op], 0u, memory_order_relaxed);
        atomic_store_explicit(&g_kop_cycles[op], 0u, memory_order_relaxed);
        atomic_store_explicit(&g_kop_errors[op], 0u, memory_order_relaxed);
    }
}

const char *wubu_kernel_op_name(WuBuKernelOp op)
{
    switch (op) {
    case WUBU_KOP_DOT:               return "dot_f32";
    case WUBU_KOP_AXPY:              return "axpy_f32";
    case WUBU_KOP_NORM2:             return "norm2_f32";
    case WUBU_KOP_DOT3:              return "dot3_f32";
    case WUBU_KOP_DOT_AXPY_NORM:     return "dot_axpy_norm_f32";
    case WUBU_KOP_MATVEC_Q8:         return "matvec_q8_0";
    case WUBU_KOP_MATVEC_Q8_VNNI4:   return "matvec_q8_0_vnni4";
    case WUBU_KOP_MATVEC_Q4:         return "matvec_q4_k";
    case WUBU_KOP_MATVEC_Q4_VNNI4:   return "matvec_q4_k_vnni4";
    case WUBU_KOP_MATVEC_FP16:       return "matvec_fp16";
    case WUBU_KOP_MOBIUS_NORM2_EXP:  return "mobius_add_norm2_exp_f32";
    case WUBU_KOP_RMSNORM_SWIGLU:    return "fused_rmsnorm_swiglu_f32";
    case WUBU_KOP_RMSNORM_SWIGLU_BWD:return "fused_rmsnorm_swiglu_bwd_f32";
    case WUBU_KOP_QUANTIZE:          return "quantize_blocks";
    default:                         return "unknown";
    }
}

size_t wubu_kernel_counters_snapshot(WuBuKernelOpCounters *out, size_t cap)
{
    size_t n = (cap < (size_t)WUBU_KOP_COUNT) ? cap : (size_t)WUBU_KOP_COUNT;
    if (!out) return 0u;
    for (size_t i = 0; i < n; i++) {
        out[i].calls = atomic_load_explicit(&g_kop_calls[i], memory_order_relaxed);
        out[i].elements = atomic_load_explicit(&g_kop_elements[i], memory_order_relaxed);
        out[i].cycles = atomic_load_explicit(&g_kop_cycles[i], memory_order_relaxed);
        out[i].errors = atomic_load_explicit(&g_kop_errors[i], memory_order_relaxed);
    }
    return n;
}

/* Append one bounded-cardinality JSONL scorecard record per operation. */
int wubu_kernel_counters_append_jsonl(const char *path)
{
    if (!path) return -1;
    FILE *f = fopen(path, "a");
    if (!f) return -1;
    WuBuKernelOpCounters snap[WUBU_KOP_COUNT];
    size_t n = wubu_kernel_counters_snapshot(snap, WUBU_KOP_COUNT);
    for (size_t i = 0; i < n; i++) {
        fprintf(f,
                "{\"schema\":\"wubu-kernel-scorecard-v1\",\"op\":\"%s\","
                "\"calls\":%llu,\"elements\":%llu,\"cycles\":%llu,"
                "\"errors\":%llu}\n",
                wubu_kernel_op_name((WuBuKernelOp)i),
                (unsigned long long)snap[i].calls,
                (unsigned long long)snap[i].elements,
                (unsigned long long)snap[i].cycles,
                (unsigned long long)snap[i].errors);
    }
    return fclose(f) == 0 ? 0 : -1;
}

/* --- self-describing, CRC-protected kernel state section ----------------- */

#define WUBU_KSTATE_MAGIC   0x534B4257u /* "WBKS" */
#define WUBU_KSTATE_VERSION 1u
#define WUBU_KSTATE_HEADER  16u
#define WUBU_KSTATE_PAYLOAD \
    (8u + 8u + (size_t)WUBU_KOP_COUNT * 4u * 8u)

static uint32_t k_crc32_ieee(const uint8_t *data, size_t n)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static void k_put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static void k_put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static uint32_t k_get_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, sizeof(v)); return v; }
static uint64_t k_get_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, sizeof(v)); return v; }

size_t wubu_kernel_state_size(void)
{
    return WUBU_KSTATE_HEADER + WUBU_KSTATE_PAYLOAD;
}

size_t wubu_kernel_state_serialize(uint8_t *buf, size_t cap)
{
    size_t total = wubu_kernel_state_size();
    if (!buf || cap < total) return 0u;
    WuBuKernelConfig cfg;
    wubu_kernel_config_get(&cfg);
    uint8_t *p = buf + WUBU_KSTATE_HEADER;
    memcpy(p, &cfg.eps_floor, sizeof(cfg.eps_floor));
    memcpy(p + 4, &cfg.ball_margin, sizeof(cfg.ball_margin));
    k_put_u32(p + 8, cfg.q8_code_max);
    k_put_u32(p + 12, cfg.q4_code_max);
    p += 16;
    WuBuKernelOpCounters snap[WUBU_KOP_COUNT];
    (void)wubu_kernel_counters_snapshot(snap, WUBU_KOP_COUNT);
    for (int i = 0; i < WUBU_KOP_COUNT; i++) {
        k_put_u64(p + 0, snap[i].calls);
        k_put_u64(p + 8, snap[i].elements);
        k_put_u64(p + 16, snap[i].cycles);
        k_put_u64(p + 24, snap[i].errors);
        p += 32;
    }
    k_put_u32(buf + 0, WUBU_KSTATE_MAGIC);
    k_put_u32(buf + 4, WUBU_KSTATE_VERSION);
    k_put_u32(buf + 8, (uint32_t)WUBU_KSTATE_PAYLOAD);
    uint32_t crc = k_crc32_ieee(buf + WUBU_KSTATE_HEADER, WUBU_KSTATE_PAYLOAD);
    k_put_u32(buf + 12, crc);
    return total;
}

/* Returns 0 on a verified reload, -1 on malformed geometry/magic/version and
 * -2 when the CRC does not match (corruption or truncation). */
int wubu_kernel_state_deserialize(const uint8_t *buf, size_t len)
{
    if (!buf || len != wubu_kernel_state_size()) return -1;
    if (k_get_u32(buf + 0) != WUBU_KSTATE_MAGIC) return -1;
    if (k_get_u32(buf + 4) != WUBU_KSTATE_VERSION) return -1;
    if (k_get_u32(buf + 8) != (uint32_t)WUBU_KSTATE_PAYLOAD) return -1;
    uint32_t crc = k_crc32_ieee(buf + WUBU_KSTATE_HEADER, WUBU_KSTATE_PAYLOAD);
    if (crc != k_get_u32(buf + 12)) return -2;
    const uint8_t *p = buf + WUBU_KSTATE_HEADER;
    WuBuKernelConfig cfg;
    memcpy(&cfg.eps_floor, p, sizeof(cfg.eps_floor));
    memcpy(&cfg.ball_margin, p + 4, sizeof(cfg.ball_margin));
    cfg.q8_code_max = k_get_u32(p + 8);
    cfg.q4_code_max = k_get_u32(p + 12);
    if (wubu_kernel_config_validate(&cfg, NULL, 0) != 0) return -1;
    for (int i = 0; i < WUBU_KOP_COUNT; i++) {
        const uint8_t *q = p + 16 + (size_t)i * 32u;
        atomic_store_explicit(&g_kop_calls[i], k_get_u64(q + 0), memory_order_relaxed);
        atomic_store_explicit(&g_kop_elements[i], k_get_u64(q + 8), memory_order_relaxed);
        atomic_store_explicit(&g_kop_cycles[i], k_get_u64(q + 16), memory_order_relaxed);
        atomic_store_explicit(&g_kop_errors[i], k_get_u64(q + 24), memory_order_relaxed);
    }
    return wubu_kernel_config_set(&cfg);
}

/* ========================================================================= */
/* W2500-2502 .. W2500-2505: f32 primitives                                   */
/* ========================================================================= */

WUBU_NO_VEC static float k_dot_scalar(const float *a, const float *b, size_t n)
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 3u < n; i += 4u) {
        s0 = fmaf(a[i + 0u], b[i + 0u], s0);
        s1 = fmaf(a[i + 1u], b[i + 1u], s1);
        s2 = fmaf(a[i + 2u], b[i + 2u], s2);
        s3 = fmaf(a[i + 3u], b[i + 3u], s3);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s = fmaf(a[i], b[i], s);
    return s;
}

WUBU_NO_VEC static void k_axpy_scalar(float alpha, const float *x, float *y, size_t n)
{
    for (size_t i = 0; i < n; i++) y[i] = k_clamp_finite_f32(fmaf(alpha, x[i], y[i]));
}

WUBU_NO_VEC static float k_norm2_scalar(const float *x, size_t n)
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 3u < n; i += 4u) {
        s0 = fmaf(x[i + 0u], x[i + 0u], s0);
        s1 = fmaf(x[i + 1u], x[i + 1u], s1);
        s2 = fmaf(x[i + 2u], x[i + 2u], s2);
        s3 = fmaf(x[i + 3u], x[i + 3u], s3);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
}

WUBU_NO_VEC static void k_dot3_scalar(const float *u, const float *v, size_t n,
                          float *uu, float *vv, float *uv)
{
    float a0 = 0.0f, b0 = 0.0f, c0 = 0.0f;
    for (size_t i = 0; i < n; i++) {
        a0 = fmaf(u[i], u[i], a0);
        b0 = fmaf(v[i], v[i], b0);
        c0 = fmaf(u[i], v[i], c0);
    }
    if (uu) *uu = a0;
    if (vv) *vv = b0;
    if (uv) *uv = c0;
}

/* Six simultaneous reductions over (a,b,c) in one memory pass. Used by the
 * parallel-transport coefficients, replacing five separate reduction passes. */
WUBU_NO_VEC static void k_reduce3_full_scalar(const float *a, const float *b,
                                              const float *c, size_t n,
                                              float *aa, float *bb, float *cc,
                                              float *ab, float *ac, float *bc)
{
    float s_aa = 0.0f, s_bb = 0.0f, s_cc = 0.0f;
    float s_ab = 0.0f, s_ac = 0.0f, s_bc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float av = a[i], bv = b[i], cv = c[i];
        s_aa = fmaf(av, av, s_aa);
        s_bb = fmaf(bv, bv, s_bb);
        s_cc = fmaf(cv, cv, s_cc);
        s_ab = fmaf(av, bv, s_ab);
        s_ac = fmaf(av, cv, s_ac);
        s_bc = fmaf(bv, cv, s_bc);
    }
    if (aa) *aa = s_aa;
    if (bb) *bb = s_bb;
    if (cc) *cc = s_cc;
    if (ab) *ab = s_ab;
    if (ac) *ac = s_ac;
    if (bc) *bc = s_bc;
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static inline __m256 k_finite_avx2(__m256 v)
{
    const __m256 big = _mm256_set1_ps(FLT_MAX);
    const __m256 nbig = _mm256_set1_ps(-FLT_MAX);
    v = _mm256_min_ps(v, big);
    return _mm256_max_ps(v, nbig);
}

WUBU_TARGET_AVX512 static inline __m512 k_finite_avx512(__m512 v)
{
    const __m512 big = _mm512_set1_ps(FLT_MAX);
    const __m512 nbig = _mm512_set1_ps(-FLT_MAX);
    v = _mm512_min_ps(v, big);
    return _mm512_max_ps(v, nbig);
}

WUBU_TARGET_AVX2 static float k_hsum256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

WUBU_TARGET_AVX2 static float k_dot_avx2(const float *a, const float *b, size_t n)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16u), _mm256_loadu_ps(b + i + 16u), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24u), _mm256_loadu_ps(b + i + 24u), acc3);
    }
    for (; i + 7u < n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float s = k_hsum256(acc);
    for (; i < n; i++) s = fmaf(a[i], b[i], s);
    return s;
}

WUBU_TARGET_AVX2 static void k_axpy_avx2(float alpha, const float *x, float *y, size_t n)
{
    __m256 va = _mm256_set1_ps(alpha);
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 vy = _mm256_loadu_ps(y + i);
        _mm256_storeu_ps(y + i, k_finite_avx2(_mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), vy)));
    }
    for (; i < n; i++) y[i] = k_clamp_finite_f32(fmaf(alpha, x[i], y[i]));
}

WUBU_TARGET_AVX2 static float k_norm2_avx2(const float *x, size_t n)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 63u < n; i += 64u) {
        __m256 a0 = _mm256_loadu_ps(x + i);
        __m256 a1 = _mm256_loadu_ps(x + i + 8u);
        __m256 a2 = _mm256_loadu_ps(x + i + 16u);
        __m256 a3 = _mm256_loadu_ps(x + i + 24u);
        __m256 a4 = _mm256_loadu_ps(x + i + 32u);
        __m256 a5 = _mm256_loadu_ps(x + i + 40u);
        __m256 a6 = _mm256_loadu_ps(x + i + 48u);
        __m256 a7 = _mm256_loadu_ps(x + i + 56u);
        acc0 = _mm256_fmadd_ps(a0, a0, acc0);
        acc1 = _mm256_fmadd_ps(a1, a1, acc1);
        acc2 = _mm256_fmadd_ps(a2, a2, acc2);
        acc3 = _mm256_fmadd_ps(a3, a3, acc3);
        acc4 = _mm256_fmadd_ps(a4, a4, acc4);
        acc5 = _mm256_fmadd_ps(a5, a5, acc5);
        acc6 = _mm256_fmadd_ps(a6, a6, acc6);
        acc7 = _mm256_fmadd_ps(a7, a7, acc7);
    }
    for (; i + 7u < n; i += 8u) {
        __m256 a = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(a, a, acc0);
    }
    __m256 acc = _mm256_add_ps(
        _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)),
        _mm256_add_ps(_mm256_add_ps(acc4, acc5), _mm256_add_ps(acc6, acc7)));
    float s = k_hsum256(acc);
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
}

WUBU_TARGET_AVX2 static void k_dot3_avx2(const float *u, const float *v, size_t n,
                                         float *uu, float *vv, float *uv)
{
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m256 u0 = _mm256_loadu_ps(u + i);
        __m256 v0 = _mm256_loadu_ps(v + i);
        __m256 u1 = _mm256_loadu_ps(u + i + 8u);
        __m256 v1 = _mm256_loadu_ps(v + i + 8u);
        a0 = _mm256_fmadd_ps(u0, u0, a0);
        b0 = _mm256_fmadd_ps(v0, v0, b0);
        c0 = _mm256_fmadd_ps(u0, v0, c0);
        a1 = _mm256_fmadd_ps(u1, u1, a1);
        b1 = _mm256_fmadd_ps(v1, v1, b1);
        c1 = _mm256_fmadd_ps(u1, v1, c1);
    }
    for (; i + 7u < n; i += 8u) {
        __m256 uu8 = _mm256_loadu_ps(u + i);
        __m256 vv8 = _mm256_loadu_ps(v + i);
        a0 = _mm256_fmadd_ps(uu8, uu8, a0);
        b0 = _mm256_fmadd_ps(vv8, vv8, b0);
        c0 = _mm256_fmadd_ps(uu8, vv8, c0);
    }
    float sa = k_hsum256(_mm256_add_ps(a0, a1));
    float sb = k_hsum256(_mm256_add_ps(b0, b1));
    float sc = k_hsum256(_mm256_add_ps(c0, c1));
    for (; i < n; i++) {
        sa = fmaf(u[i], u[i], sa);
        sb = fmaf(v[i], v[i], sb);
        sc = fmaf(u[i], v[i], sc);
    }
    if (uu) *uu = sa;
    if (vv) *vv = sb;
    if (uv) *uv = sc;
}

WUBU_TARGET_AVX512 static float k_hsum512(__m512 v)
{
    return _mm512_reduce_add_ps(v);
}

WUBU_TARGET_AVX512 static float k_dot_avx512(const float *a, const float *b, size_t n)
{
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 63u < n; i += 64u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32u), _mm512_loadu_ps(b + i + 32u), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48u), _mm512_loadu_ps(b + i + 48u), acc3);
    }
    for (; i + 15u < n; i += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    float s = k_hsum512(acc);
    for (; i < n; i++) s = fmaf(a[i], b[i], s);
    return s;
}

WUBU_TARGET_AVX512 static void k_axpy_avx512(float alpha, const float *x, float *y, size_t n)
{
    __m512 va = _mm512_set1_ps(alpha);
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 vy = _mm512_loadu_ps(y + i);
        _mm512_storeu_ps(y + i, k_finite_avx512(_mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), vy)));
    }
    for (; i < n; i++) y[i] = k_clamp_finite_f32(fmaf(alpha, x[i], y[i]));
}

WUBU_TARGET_AVX512 static float k_norm2_avx512(const float *x, size_t n)
{
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 63u < n; i += 64u) {
        __m512 a0 = _mm512_loadu_ps(x + i);
        __m512 a1 = _mm512_loadu_ps(x + i + 16u);
        __m512 a2 = _mm512_loadu_ps(x + i + 32u);
        __m512 a3 = _mm512_loadu_ps(x + i + 48u);
        acc0 = _mm512_fmadd_ps(a0, a0, acc0);
        acc1 = _mm512_fmadd_ps(a1, a1, acc1);
        acc2 = _mm512_fmadd_ps(a2, a2, acc2);
        acc3 = _mm512_fmadd_ps(a3, a3, acc3);
    }
    for (; i + 15u < n; i += 16u) {
        __m512 a = _mm512_loadu_ps(x + i);
        acc0 = _mm512_fmadd_ps(a, a, acc0);
    }
    __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    float s = k_hsum512(acc);
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
}

WUBU_TARGET_AVX512 static void k_dot3_avx512(const float *u, const float *v, size_t n,
                                             float *uu, float *vv, float *uv)
{
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        __m512 u0 = _mm512_loadu_ps(u + i);
        __m512 v0 = _mm512_loadu_ps(v + i);
        __m512 u1 = _mm512_loadu_ps(u + i + 16u);
        __m512 v1 = _mm512_loadu_ps(v + i + 16u);
        a0 = _mm512_fmadd_ps(u0, u0, a0);
        b0 = _mm512_fmadd_ps(v0, v0, b0);
        c0 = _mm512_fmadd_ps(u0, v0, c0);
        a1 = _mm512_fmadd_ps(u1, u1, a1);
        b1 = _mm512_fmadd_ps(v1, v1, b1);
        c1 = _mm512_fmadd_ps(u1, v1, c1);
    }
    for (; i + 15u < n; i += 16u) {
        __m512 u16 = _mm512_loadu_ps(u + i);
        __m512 v16 = _mm512_loadu_ps(v + i);
        a0 = _mm512_fmadd_ps(u16, u16, a0);
        b0 = _mm512_fmadd_ps(v16, v16, b0);
        c0 = _mm512_fmadd_ps(u16, v16, c0);
    }
    float sa = k_hsum512(_mm512_add_ps(a0, a1));
    float sb = k_hsum512(_mm512_add_ps(b0, b1));
    float sc = k_hsum512(_mm512_add_ps(c0, c1));
    for (; i < n; i++) {
        sa = fmaf(u[i], u[i], sa);
        sb = fmaf(v[i], v[i], sb);
        sc = fmaf(u[i], v[i], sc);
    }
    if (uu) *uu = sa;
    if (vv) *vv = sb;
    if (uv) *uv = sc;
}

WUBU_TARGET_AVX2 static void k_reduce3_full_avx2(const float *a, const float *b,
                                                 const float *c, size_t n,
                                                 float *aa, float *bb, float *cc,
                                                 float *ab, float *ac, float *bc)
{
    __m256 v_aa = _mm256_setzero_ps(), v_bb = _mm256_setzero_ps();
    __m256 v_cc = _mm256_setzero_ps(), v_ab = _mm256_setzero_ps();
    __m256 v_ac = _mm256_setzero_ps(), v_bc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 bv = _mm256_loadu_ps(b + i);
        __m256 cv = _mm256_loadu_ps(c + i);
        v_aa = _mm256_fmadd_ps(av, av, v_aa);
        v_bb = _mm256_fmadd_ps(bv, bv, v_bb);
        v_cc = _mm256_fmadd_ps(cv, cv, v_cc);
        v_ab = _mm256_fmadd_ps(av, bv, v_ab);
        v_ac = _mm256_fmadd_ps(av, cv, v_ac);
        v_bc = _mm256_fmadd_ps(bv, cv, v_bc);
    }
    float s_aa = k_hsum256(v_aa), s_bb = k_hsum256(v_bb), s_cc = k_hsum256(v_cc);
    float s_ab = k_hsum256(v_ab), s_ac = k_hsum256(v_ac), s_bc = k_hsum256(v_bc);
    for (; i < n; i++) {
        float av = a[i], bv = b[i], cv = c[i];
        s_aa = fmaf(av, av, s_aa);
        s_bb = fmaf(bv, bv, s_bb);
        s_cc = fmaf(cv, cv, s_cc);
        s_ab = fmaf(av, bv, s_ab);
        s_ac = fmaf(av, cv, s_ac);
        s_bc = fmaf(bv, cv, s_bc);
    }
    if (aa) *aa = s_aa;
    if (bb) *bb = s_bb;
    if (cc) *cc = s_cc;
    if (ab) *ab = s_ab;
    if (ac) *ac = s_ac;
    if (bc) *bc = s_bc;
}

WUBU_TARGET_AVX512 static void k_reduce3_full_avx512(const float *a, const float *b,
                                                     const float *c, size_t n,
                                                     float *aa, float *bb, float *cc,
                                                     float *ab, float *ac, float *bc)
{
    __m512 v_aa = _mm512_setzero_ps(), v_bb = _mm512_setzero_ps();
    __m512 v_cc = _mm512_setzero_ps(), v_ab = _mm512_setzero_ps();
    __m512 v_ac = _mm512_setzero_ps(), v_bc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 av = _mm512_loadu_ps(a + i);
        __m512 bv = _mm512_loadu_ps(b + i);
        __m512 cv = _mm512_loadu_ps(c + i);
        v_aa = _mm512_fmadd_ps(av, av, v_aa);
        v_bb = _mm512_fmadd_ps(bv, bv, v_bb);
        v_cc = _mm512_fmadd_ps(cv, cv, v_cc);
        v_ab = _mm512_fmadd_ps(av, bv, v_ab);
        v_ac = _mm512_fmadd_ps(av, cv, v_ac);
        v_bc = _mm512_fmadd_ps(bv, cv, v_bc);
    }
    float s_aa = k_hsum512(v_aa), s_bb = k_hsum512(v_bb), s_cc = k_hsum512(v_cc);
    float s_ab = k_hsum512(v_ab), s_ac = k_hsum512(v_ac), s_bc = k_hsum512(v_bc);
    for (; i < n; i++) {
        float av = a[i], bv = b[i], cv = c[i];
        s_aa = fmaf(av, av, s_aa);
        s_bb = fmaf(bv, bv, s_bb);
        s_cc = fmaf(cv, cv, s_cc);
        s_ab = fmaf(av, bv, s_ab);
        s_ac = fmaf(av, cv, s_ac);
        s_bc = fmaf(bv, cv, s_bc);
    }
    if (aa) *aa = s_aa;
    if (bb) *bb = s_bb;
    if (cc) *cc = s_cc;
    if (ab) *ab = s_ab;
    if (ac) *ac = s_ac;
    if (bc) *bc = s_bc;
}
#endif /* WUBU_KERNELS_X86 */

static void k_reduce3_full(const float *a, const float *b, const float *c,
                           size_t n, float *aa, float *bb, float *cc,
                           float *ab, float *ac, float *bc)
{
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_reduce3_full_avx512(a, b, c, n, aa, bb, cc, ab, ac, bc);
        return;
    case WUBU_KERNEL_ISA_AVX2:
        k_reduce3_full_avx2(a, b, c, n, aa, bb, cc, ab, ac, bc);
        return;
    default: break;
    }
#endif
    k_reduce3_full_scalar(a, b, c, n, aa, bb, cc, ab, ac, bc);
}

float wubu_kdot_f32(const float *a, const float *b, size_t n)
{
    if (n == 0u || !a || !b) return 0.0f;
    uint64_t t0 = k_cycle_stamp();
    float r;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: r = k_dot_avx512(a, b, n); goto done;
    case WUBU_KERNEL_ISA_AVX2:    r = k_dot_avx2(a, b, n); goto done;
    default: break;
    }
#endif
    r = k_dot_scalar(a, b, n);
done:
    k_op_record(WUBU_KOP_DOT, n, t0, !isfinite(r));
    return isfinite(r) ? r : k_clamp_finite_f32(r);
}

void wubu_kaxpy_f32(float alpha, const float *x, float *y, size_t n)
{
    if (n == 0u || !x || !y) return;
    uint64_t t0 = k_cycle_stamp();
    alpha = k_clamp_finite_f32(alpha);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_axpy_avx512(alpha, x, y, n); goto done;
    case WUBU_KERNEL_ISA_AVX2:    k_axpy_avx2(alpha, x, y, n); goto done;
    default: break;
    }
#endif
    k_axpy_scalar(alpha, x, y, n);
done:
    k_op_record(WUBU_KOP_AXPY, n, t0, false);
}

float wubu_knorm2_f32(const float *x, size_t n)
{
    if (n == 0u || !x) return 0.0f;
    uint64_t t0 = k_cycle_stamp();
    float r;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: r = k_norm2_avx512(x, n); goto done;
    case WUBU_KERNEL_ISA_AVX2:    r = k_norm2_avx2(x, n); goto done;
    default: break;
    }
#endif
    r = k_norm2_scalar(x, n);
done:
    k_op_record(WUBU_KOP_NORM2, n, t0, !isfinite(r));
    if (!isfinite(r)) r = isinf(r) ? FLT_MAX : 0.0f;
    return (r < 0.0f) ? 0.0f : r;
}

void wubu_kdot3_f32(const float *u, const float *v, size_t n,
                    float *uu, float *vv, float *uv)
{
    if (n == 0u || !u || !v) {
        if (uu) *uu = 0.0f;
        if (vv) *vv = 0.0f;
        if (uv) *uv = 0.0f;
        return;
    }
    uint64_t t0 = k_cycle_stamp();
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_dot3_avx512(u, v, n, uu, vv, uv); goto clamp;
    case WUBU_KERNEL_ISA_AVX2:    k_dot3_avx2(u, v, n, uu, vv, uv); goto clamp;
    default: break;
    }
#endif
    k_dot3_scalar(u, v, n, uu, vv, uv);
clamp:
    k_op_record(WUBU_KOP_DOT3, n, t0, false);
    if (uu) *uu = k_clamp_finite_f32(*uu);
    if (vv) *vv = k_clamp_finite_f32(*vv);
    if (uv) *uv = k_clamp_finite_f32(*uv);
}

/* Fused attention-score normalization micro-kernel: one sweep computes the
 * query/key dot product, applies the alpha-axpy to the score vector, and
 * accumulates its squared norm. y is updated in place. */
#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_dot_axpy_norm_avx2(float alpha, const float *a,
                                                  const float *b, const float *x,
                                                  float *y, size_t n,
                                                  float *out_dot,
                                                  float *out_norm2)
{
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vdot0 = _mm256_setzero_ps(), vdot1 = _mm256_setzero_ps();
    __m256 vnorm0 = _mm256_setzero_ps(), vnorm1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m256 av0 = _mm256_loadu_ps(a + i);
        __m256 bv0 = _mm256_loadu_ps(b + i);
        __m256 av1 = _mm256_loadu_ps(a + i + 8u);
        __m256 bv1 = _mm256_loadu_ps(b + i + 8u);
        vdot0 = _mm256_fmadd_ps(av0, bv0, vdot0);
        vdot1 = _mm256_fmadd_ps(av1, bv1, vdot1);
        __m256 yv0 = k_finite_avx2(_mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),
                                                   _mm256_loadu_ps(y + i)));
        __m256 yv1 = k_finite_avx2(_mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8u),
                                                   _mm256_loadu_ps(y + i + 8u)));
        _mm256_storeu_ps(y + i, yv0);
        _mm256_storeu_ps(y + i + 8u, yv1);
        vnorm0 = _mm256_fmadd_ps(yv0, yv0, vnorm0);
        vnorm1 = _mm256_fmadd_ps(yv1, yv1, vnorm1);
    }
    for (; i + 7u < n; i += 8u) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 bv = _mm256_loadu_ps(b + i);
        vdot0 = _mm256_fmadd_ps(av, bv, vdot0);
        __m256 yv = k_finite_avx2(_mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),
                                                 _mm256_loadu_ps(y + i)));
        _mm256_storeu_ps(y + i, yv);
        vnorm0 = _mm256_fmadd_ps(yv, yv, vnorm0);
    }
    float dot = k_hsum256(_mm256_add_ps(vdot0, vdot1));
    float nrm = k_hsum256(_mm256_add_ps(vnorm0, vnorm1));
    for (; i < n; i++) {
        dot = fmaf(a[i], b[i], dot);
        float yv = k_clamp_finite_f32(fmaf(alpha, x[i], y[i]));
        y[i] = yv;
        nrm = fmaf(yv, yv, nrm);
    }
    if (out_dot) *out_dot = k_clamp_finite_f32(dot);
    if (out_norm2) {
        if (!isfinite(nrm)) nrm = isinf(nrm) ? FLT_MAX : 0.0f;
        *out_norm2 = (nrm < 0.0f) ? 0.0f : nrm;
    }
}

WUBU_TARGET_AVX512 static void k_dot_axpy_norm_avx512(float alpha, const float *a,
                                                      const float *b, const float *x,
                                                      float *y, size_t n,
                                                      float *out_dot,
                                                      float *out_norm2)
{
    __m512 va = _mm512_set1_ps(alpha);
    __m512 vdot0 = _mm512_setzero_ps(), vdot1 = _mm512_setzero_ps();
    __m512 vnorm0 = _mm512_setzero_ps(), vnorm1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        __m512 av0 = _mm512_loadu_ps(a + i);
        __m512 bv0 = _mm512_loadu_ps(b + i);
        __m512 av1 = _mm512_loadu_ps(a + i + 16u);
        __m512 bv1 = _mm512_loadu_ps(b + i + 16u);
        vdot0 = _mm512_fmadd_ps(av0, bv0, vdot0);
        vdot1 = _mm512_fmadd_ps(av1, bv1, vdot1);
        __m512 yv0 = k_finite_avx512(_mm512_fmadd_ps(va, _mm512_loadu_ps(x + i),
                                                     _mm512_loadu_ps(y + i)));
        __m512 yv1 = k_finite_avx512(_mm512_fmadd_ps(va, _mm512_loadu_ps(x + i + 16u),
                                                     _mm512_loadu_ps(y + i + 16u)));
        _mm512_storeu_ps(y + i, yv0);
        _mm512_storeu_ps(y + i + 16u, yv1);
        vnorm0 = _mm512_fmadd_ps(yv0, yv0, vnorm0);
        vnorm1 = _mm512_fmadd_ps(yv1, yv1, vnorm1);
    }
    for (; i + 15u < n; i += 16u) {
        __m512 av = _mm512_loadu_ps(a + i);
        __m512 bv = _mm512_loadu_ps(b + i);
        vdot0 = _mm512_fmadd_ps(av, bv, vdot0);
        __m512 yv = k_finite_avx512(_mm512_fmadd_ps(va, _mm512_loadu_ps(x + i),
                                                   _mm512_loadu_ps(y + i)));
        _mm512_storeu_ps(y + i, yv);
        vnorm0 = _mm512_fmadd_ps(yv, yv, vnorm0);
    }
    float dot = k_hsum512(_mm512_add_ps(vdot0, vdot1));
    float nrm = k_hsum512(_mm512_add_ps(vnorm0, vnorm1));
    for (; i < n; i++) {
        dot = fmaf(a[i], b[i], dot);
        float yv = k_clamp_finite_f32(fmaf(alpha, x[i], y[i]));
        y[i] = yv;
        nrm = fmaf(yv, yv, nrm);
    }
    if (out_dot) *out_dot = k_clamp_finite_f32(dot);
    if (out_norm2) {
        if (!isfinite(nrm)) nrm = isinf(nrm) ? FLT_MAX : 0.0f;
        *out_norm2 = (nrm < 0.0f) ? 0.0f : nrm;
    }
}
#endif

void wubu_kdot_axpy_norm_f32(float alpha, const float *a, const float *b,
                             const float *x, float *y, size_t n,
                             float *out_dot, float *out_norm2)
{
    if (!a || !b || !x || !y || n == 0u) {
        if (out_dot) *out_dot = 0.0f;
        if (out_norm2) *out_norm2 = 0.0f;
        return;
    }
    uint64_t t0 = k_cycle_stamp();
    alpha = k_clamp_finite_f32(alpha);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_dot_axpy_norm_avx512(alpha, a, b, x, y, n, out_dot, out_norm2);
        goto done;
    case WUBU_KERNEL_ISA_AVX2:
        k_dot_axpy_norm_avx2(alpha, a, b, x, y, n, out_dot, out_norm2);
        goto done;
    default: break;
    }
#endif
    {
        float dot = 0.0f, nrm = 0.0f;
        for (size_t i = 0; i < n; i++) {
            dot = fmaf(a[i], b[i], dot);
            float yv = k_clamp_finite_f32(fmaf(alpha, x[i], y[i]));
            y[i] = yv;
            nrm = fmaf(yv, yv, nrm);
        }
        if (out_dot) *out_dot = k_clamp_finite_f32(dot);
        if (out_norm2) {
            if (!isfinite(nrm)) nrm = isinf(nrm) ? FLT_MAX : 0.0f;
            *out_norm2 = (nrm < 0.0f) ? 0.0f : nrm;
        }
    }
done:
    k_op_record(WUBU_KOP_DOT_AXPY_NORM, n, t0, false);
}

/* ========================================================================= */
/* Elementwise helpers shared by hyperbolic kernels                           */
/* ========================================================================= */

WUBU_NO_VEC static void k_lincomb_scalar(float a, const float *u, float b, const float *v,
                             float *out, size_t n)
{
    for (size_t i = 0; i < n; i++)
        out[i] = k_clamp_finite_f32(fmaf(a, u[i], b * v[i]));
}

WUBU_NO_VEC static void k_lincomb3_scalar(float a, const float *u, float b, const float *v,
                              float c, const float *w, float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        out[i] = k_clamp_finite_f32(fmaf(a, u[i], fmaf(b, v[i], c * w[i])));
    }
}

WUBU_NO_VEC static float k_lincomb_norm2_scalar(float a, const float *u, float b,
                                    const float *v, float *out, size_t n)
{
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float o = k_clamp_finite_f32(fmaf(a, u[i], b * v[i]));
        out[i] = o;
        s = fmaf(o, o, s);
    }
    return isfinite(s) ? s : (s > 0.0f ? FLT_MAX : 0.0f);
}

WUBU_NO_VEC static void k_scale_scalar(float f, const float *x, float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) out[i] = k_clamp_finite_f32(f * x[i]);
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_lincomb_avx2(float a, const float *u, float b,
                                            const float *v, float *out, size_t n)
{
    __m256 va = _mm256_set1_ps(a);
    __m256 vb = _mm256_set1_ps(b);
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 r = _mm256_fmadd_ps(va, _mm256_loadu_ps(u + i),
                                   _mm256_mul_ps(vb, _mm256_loadu_ps(v + i)));
        _mm256_storeu_ps(out + i, k_finite_avx2(r));
    }
    for (; i < n; i++) out[i] = k_clamp_finite_f32(fmaf(a, u[i], b * v[i]));
}

WUBU_TARGET_AVX2 static void k_lincomb3_avx2(float a, const float *u, float b,
                                             const float *v, float c,
                                             const float *w, float *out, size_t n)
{
    __m256 va = _mm256_set1_ps(a);
    __m256 vb = _mm256_set1_ps(b);
    __m256 vc = _mm256_set1_ps(c);
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 r = _mm256_fmadd_ps(va, _mm256_loadu_ps(u + i),
                    _mm256_fmadd_ps(vb, _mm256_loadu_ps(v + i),
                                    _mm256_mul_ps(vc, _mm256_loadu_ps(w + i))));
        _mm256_storeu_ps(out + i, k_finite_avx2(r));
    }
    for (; i < n; i++)
        out[i] = k_clamp_finite_f32(fmaf(a, u[i], fmaf(b, v[i], c * w[i])));
}

WUBU_TARGET_AVX2 static float k_lincomb_norm2_avx2(float a, const float *u, float b,
                                                   const float *v, float *out, size_t n)
{
    __m256 va = _mm256_set1_ps(a);
    __m256 vb = _mm256_set1_ps(b);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m256 r0 = k_finite_avx2(_mm256_fmadd_ps(va, _mm256_loadu_ps(u + i),
                                    _mm256_mul_ps(vb, _mm256_loadu_ps(v + i))));
        __m256 r1 = k_finite_avx2(_mm256_fmadd_ps(va, _mm256_loadu_ps(u + i + 8u),
                                    _mm256_mul_ps(vb, _mm256_loadu_ps(v + i + 8u))));
        _mm256_storeu_ps(out + i, r0);
        _mm256_storeu_ps(out + i + 8u, r1);
        acc0 = _mm256_fmadd_ps(r0, r0, acc0);
        acc1 = _mm256_fmadd_ps(r1, r1, acc1);
    }
    for (; i + 7u < n; i += 8u) {
        __m256 r = k_finite_avx2(_mm256_fmadd_ps(va, _mm256_loadu_ps(u + i),
                                  _mm256_mul_ps(vb, _mm256_loadu_ps(v + i))));
        _mm256_storeu_ps(out + i, r);
        acc0 = _mm256_fmadd_ps(r, r, acc0);
    }
    float s = k_hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) {
        float o = k_clamp_finite_f32(fmaf(a, u[i], b * v[i]));
        out[i] = o;
        s = fmaf(o, o, s);
    }
    return isfinite(s) ? s : (s > 0.0f ? FLT_MAX : 0.0f);
}

WUBU_TARGET_AVX2 static void k_scale_avx2(float f, const float *x, float *out, size_t n)
{
    __m256 vf = _mm256_set1_ps(f);
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        _mm256_storeu_ps(out + i, k_finite_avx2(_mm256_mul_ps(vf, _mm256_loadu_ps(x + i))));
        _mm256_storeu_ps(out + i + 8u, k_finite_avx2(_mm256_mul_ps(vf, _mm256_loadu_ps(x + i + 8u))));
        _mm256_storeu_ps(out + i + 16u, k_finite_avx2(_mm256_mul_ps(vf, _mm256_loadu_ps(x + i + 16u))));
        _mm256_storeu_ps(out + i + 24u, k_finite_avx2(_mm256_mul_ps(vf, _mm256_loadu_ps(x + i + 24u))));
    }
    for (; i + 7u < n; i += 8u) {
        _mm256_storeu_ps(out + i, k_finite_avx2(_mm256_mul_ps(vf, _mm256_loadu_ps(x + i))));
    }
    for (; i < n; i++) out[i] = k_clamp_finite_f32(f * x[i]);
}

WUBU_TARGET_AVX512 static void k_lincomb_avx512(float a, const float *u, float b,
                                                const float *v, float *out, size_t n)
{
    __m512 va = _mm512_set1_ps(a);
    __m512 vb = _mm512_set1_ps(b);
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 r = _mm512_fmadd_ps(va, _mm512_loadu_ps(u + i),
                                   _mm512_mul_ps(vb, _mm512_loadu_ps(v + i)));
        _mm512_storeu_ps(out + i, k_finite_avx512(r));
    }
    for (; i < n; i++) out[i] = k_clamp_finite_f32(fmaf(a, u[i], b * v[i]));
}

WUBU_TARGET_AVX512 static void k_lincomb3_avx512(float a, const float *u, float b,
                                                 const float *v, float c,
                                                 const float *w, float *out, size_t n)
{
    __m512 va = _mm512_set1_ps(a);
    __m512 vb = _mm512_set1_ps(b);
    __m512 vc = _mm512_set1_ps(c);
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 r = _mm512_fmadd_ps(va, _mm512_loadu_ps(u + i),
                    _mm512_fmadd_ps(vb, _mm512_loadu_ps(v + i),
                                    _mm512_mul_ps(vc, _mm512_loadu_ps(w + i))));
        _mm512_storeu_ps(out + i, k_finite_avx512(r));
    }
    for (; i < n; i++)
        out[i] = k_clamp_finite_f32(fmaf(a, u[i], fmaf(b, v[i], c * w[i])));
}

WUBU_TARGET_AVX512 static float k_lincomb_norm2_avx512(float a, const float *u, float b,
                                                       const float *v, float *out, size_t n)
{
    __m512 va = _mm512_set1_ps(a);
    __m512 vb = _mm512_set1_ps(b);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        __m512 r0 = k_finite_avx512(_mm512_fmadd_ps(va, _mm512_loadu_ps(u + i),
                                    _mm512_mul_ps(vb, _mm512_loadu_ps(v + i))));
        __m512 r1 = k_finite_avx512(_mm512_fmadd_ps(va, _mm512_loadu_ps(u + i + 16u),
                                    _mm512_mul_ps(vb, _mm512_loadu_ps(v + i + 16u))));
        _mm512_storeu_ps(out + i, r0);
        _mm512_storeu_ps(out + i + 16u, r1);
        acc0 = _mm512_fmadd_ps(r0, r0, acc0);
        acc1 = _mm512_fmadd_ps(r1, r1, acc1);
    }
    for (; i + 15u < n; i += 16u) {
        __m512 r = k_finite_avx512(_mm512_fmadd_ps(va, _mm512_loadu_ps(u + i),
                                _mm512_mul_ps(vb, _mm512_loadu_ps(v + i))));
        _mm512_storeu_ps(out + i, r);
        acc0 = _mm512_fmadd_ps(r, r, acc0);
    }
    float s = k_hsum512(_mm512_add_ps(acc0, acc1));
    for (; i < n; i++) {
        float o = k_clamp_finite_f32(fmaf(a, u[i], b * v[i]));
        out[i] = o;
        s = fmaf(o, o, s);
    }
    return isfinite(s) ? s : (s > 0.0f ? FLT_MAX : 0.0f);
}

WUBU_TARGET_AVX512 static void k_scale_avx512(float f, const float *x, float *out, size_t n)
{
    __m512 vf = _mm512_set1_ps(f);
    size_t i = 0;
    for (; i + 63u < n; i += 64u) {
        _mm512_storeu_ps(out + i, k_finite_avx512(_mm512_mul_ps(vf, _mm512_loadu_ps(x + i))));
        _mm512_storeu_ps(out + i + 16u, k_finite_avx512(_mm512_mul_ps(vf, _mm512_loadu_ps(x + i + 16u))));
        _mm512_storeu_ps(out + i + 32u, k_finite_avx512(_mm512_mul_ps(vf, _mm512_loadu_ps(x + i + 32u))));
        _mm512_storeu_ps(out + i + 48u, k_finite_avx512(_mm512_mul_ps(vf, _mm512_loadu_ps(x + i + 48u))));
    }
    for (; i + 15u < n; i += 16u) {
        _mm512_storeu_ps(out + i, k_finite_avx512(_mm512_mul_ps(vf, _mm512_loadu_ps(x + i))));
    }
    for (; i < n; i++) out[i] = k_clamp_finite_f32(f * x[i]);
}

WUBU_TARGET_AVX512 static void k_scale_fast_avx512(float f, const float *x, float *out, size_t n)
{
    __m512 vf = _mm512_set1_ps(f);
    size_t i = 0;
    for (; i + 63u < n; i += 64u) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(vf, _mm512_loadu_ps(x + i)));
        _mm512_storeu_ps(out + i + 16u, _mm512_mul_ps(vf, _mm512_loadu_ps(x + i + 16u)));
        _mm512_storeu_ps(out + i + 32u, _mm512_mul_ps(vf, _mm512_loadu_ps(x + i + 32u)));
        _mm512_storeu_ps(out + i + 48u, _mm512_mul_ps(vf, _mm512_loadu_ps(x + i + 48u)));
    }
    for (; i + 15u < n; i += 16u) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(vf, _mm512_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = f * x[i];
}
#endif /* WUBU_KERNELS_X86 */

/* ========================================================================= */
/* W2500-2506 .. W2500-2518: hyperbolic kernels                               */
/* ========================================================================= */

static void k_mobius_coeffs(float c, float uu, float vv, float uv,
                            float *a, float *b, float *denom)
{
    c = k_curvature_guard_f32(c);
    if (!isfinite(uu) || !isfinite(vv) || !isfinite(uv)) {
        *a = 0.0f;
        *b = 0.0f;
        if (denom) *denom = 1.0f;
        return;
    }
    float A = 1.0f + 2.0f * c * uv + c * vv;
    float B = 1.0f - c * uu;
    float D = 1.0f + 2.0f * c * uv + c * c * uu * vv;
    if (!isfinite(D) || fabsf(D) < FLT_MIN) {
        D = (D < 0.0f) ? -FLT_MIN : FLT_MIN;
    }
    float invD = 1.0f / D;
    *a = k_clamp_finite_f32(A * invD);
    *b = k_clamp_finite_f32(B * invD);
    if (denom) *denom = D;
}

/* Pull an output vector back inside the Poincare ball when an extreme input
 * would exceed the guard limit. Returns the updated squared norm. The norm is
 * recomputed in double precision only on the slow overflow path, so the common
 * case pays no extra memory pass. */
static float k_ball_clamp_out(float c, float *out, size_t d, float n2)
{
    float cg = k_curvature_guard_f32(c);
    float limit = k_ball_limit_f32();
    if (isfinite(n2) && n2 >= 0.0f) {
        if (cg <= 0.0f) return n2;
        if ((double)cg * (double)n2 <= (double)limit) return n2;
    }
    /* Slow path: elements leave the fused kernel finite (clamped), but the
     * float reduction may have saturated at FLT_MAX. Recover the true norm in
     * double precision before deriving the scale factor. */
    double true_n2 = 0.0;
    for (size_t i = 0; i < d; i++) {
        float v = k_clamp_finite_f32(out[i]);
        out[i] = v;
        double t = (double)v;
        true_n2 += t * t;
    }
    if (cg > 0.0f) {
        double target = (double)limit / (double)cg;
        double ratio = (true_n2 > 0.0 && isfinite(true_n2))
                           ? sqrt(target / true_n2) : 0.0;
        if (!isfinite(ratio)) ratio = 0.0;
        for (size_t i = 0; i < d; i++) {
            out[i] = k_clamp_finite_f32((float)((double)out[i] * ratio));
        }
        return (float)target;
    }
    return (isfinite(true_n2) && true_n2 >= 0.0) ? (float)true_n2 : 0.0f;
}

void wubu_kmobius_add_f32(float c, const float *u, const float *v, float *out, size_t d)
{
    if (d == 0u || !u || !v || !out) return;
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float a = 0.0f, b = 0.0f;
    k_mobius_coeffs(c, uu, vv, uv, &a, &b, NULL);
    float n2;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: n2 = k_lincomb_norm2_avx512(a, u, b, v, out, d); goto clamp;
    case WUBU_KERNEL_ISA_AVX2:    n2 = k_lincomb_norm2_avx2(a, u, b, v, out, d); goto clamp;
    default: break;
    }
#endif
    n2 = k_lincomb_norm2_scalar(a, u, b, v, out, d);
clamp:
    (void)k_ball_clamp_out(c, out, d, n2);
}

float wubu_kmobius_add_norm2_f32(float c, const float *u, const float *v,
                                 float *out, size_t d)
{
    if (d == 0u || !u || !v || !out) return 0.0f;
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float a = 0.0f, b = 0.0f;
    k_mobius_coeffs(c, uu, vv, uv, &a, &b, NULL);
    float n2;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: n2 = k_lincomb_norm2_avx512(a, u, b, v, out, d); goto clamp;
    case WUBU_KERNEL_ISA_AVX2:    n2 = k_lincomb_norm2_avx2(a, u, b, v, out, d); goto clamp;
    default: break;
    }
#endif
    n2 = k_lincomb_norm2_scalar(a, u, b, v, out, d);
clamp:
    n2 = k_ball_clamp_out(c, out, d, n2);
    return isfinite(n2) ? n2 : 0.0f;
}

static float k_exp_map_factor(float c, float n2, bool *identity)
{
    float n = sqrtf(n2 > 0.0f ? n2 : 0.0f);
    float cg = k_curvature_guard_f32(c);
    float sc = sqrtf(cg);
    if (!isfinite(n) || sc <= FLT_MIN || n < FLT_EPSILON) {
        *identity = true;
        return 1.0f;
    }
    *identity = false;
    float u = sc * n;
    if (!isfinite(u)) u = FLT_MAX;
    float t = wubu_kfast_tanh_f32(u);
    return isfinite(t / u) ? (t / u) : 0.0f;
}

static float k_log_map_factor(float c, float n2)
{
    float n = sqrtf(n2 > 0.0f ? n2 : 0.0f);
    float cg = k_curvature_guard_f32(c);
    float sc = sqrtf(cg);
    if (!isfinite(n) || sc <= FLT_MIN || n < FLT_EPSILON) return 1.0f;
    float u = sc * n;
    float cap = k_ball_limit_f32();
    if (!isfinite(u) || u >= cap) u = cap;
    float f = wubu_kfast_atanh_f32(u) / (sc * n);
    return isfinite(f) ? f : 0.0f;
}

#if WUBU_KERNELS_X86
/* Inline fast-exp copy used by the fused exp-map body. Same minimax polynomial
 * and exponent split as wubu_kfast_exp_f32, but kept local so the AVX2 path
 * pays no scalar call/libm round trip per invocation. */
WUBU_ALWAYS_INLINE float k_exp_map_exp_inline(float x)
{
    if (x > 88.3762626647949f) return INFINITY;
    if (x < -87.3365447505531f) return 0.0f;
    float nf = (float)(int)(x * WUBU_INV_LN2_F + 0.5f);
    float r = fmaf(-nf, WUBU_LN2_F, x);
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6.0f +
              r * (1.0f / 24.0f + r * (1.0f / 120.0f + r * (1.0f / 720.0f))))));
    int32_t bits = (int32_t)((uint32_t)((int)nf + 127u) << 23);
    float scale = _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128(bits)));
    return p * scale;
}

WUBU_ALWAYS_INLINE float k_exp_map_tanh_inline(float x)
{
    float a = fabsf(x);
    if (a >= 9.0f) return copysignf(1.0f, x);
    if (a < 2.0f) {
        float x2 = x * x;
        float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
        float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2));
        return num / den;
    }
    float e = k_exp_map_exp_inline(2.0f * a);
    float t = (e - 1.0f) / (e + 1.0f);
    return copysignf(t, x);
}

/* Single-sweep-norm + scale fused AVX2 exp-map body: the norm reduction keeps
 * eight independent accumulators to hide latency, then the cached vector is
 * scaled in a reverse L1-resident sweep with the factor's finiteness proven
 * once. Returns the squared norm. */
WUBU_TARGET_AVX2 static float k_exp_map_zero_avx2(float c, const float *v,
                                                  float *out, size_t d)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 63u < d; i += 64u) {
        __m256 a0 = _mm256_loadu_ps(v + i);
        __m256 a1 = _mm256_loadu_ps(v + i + 8u);
        __m256 a2 = _mm256_loadu_ps(v + i + 16u);
        __m256 a3 = _mm256_loadu_ps(v + i + 24u);
        __m256 a4 = _mm256_loadu_ps(v + i + 32u);
        __m256 a5 = _mm256_loadu_ps(v + i + 40u);
        __m256 a6 = _mm256_loadu_ps(v + i + 48u);
        __m256 a7 = _mm256_loadu_ps(v + i + 56u);
        acc0 = _mm256_fmadd_ps(a0, a0, acc0);
        acc1 = _mm256_fmadd_ps(a1, a1, acc1);
        acc2 = _mm256_fmadd_ps(a2, a2, acc2);
        acc3 = _mm256_fmadd_ps(a3, a3, acc3);
        acc4 = _mm256_fmadd_ps(a4, a4, acc4);
        acc5 = _mm256_fmadd_ps(a5, a5, acc5);
        acc6 = _mm256_fmadd_ps(a6, a6, acc6);
        acc7 = _mm256_fmadd_ps(a7, a7, acc7);
    }
    for (; i + 7u < d; i += 8u) {
        __m256 a = _mm256_loadu_ps(v + i);
        acc0 = _mm256_fmadd_ps(a, a, acc0);
    }
    __m256 acc = _mm256_add_ps(
        _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)),
        _mm256_add_ps(_mm256_add_ps(acc4, acc5), _mm256_add_ps(acc6, acc7)));
    float n2 = k_hsum256(acc);
    for (; i < d; i++) n2 = fmaf(v[i], v[i], n2);
    if (!isfinite(n2)) {
        k_scale_scalar(0.0f, v, out, d);
        return 0.0f;
    }

    /* Factor math is inlined here so the AVX2 path uses one hardware sqrt and
     * avoids a scalar call/ABI transition in the steady state. */
    float n = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(n2 > 0.0f ? n2 : 0.0f)));
    float cg = k_curvature_guard_f32(c);
    float sc = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(cg)));
    if (!isfinite(n) || sc <= FLT_MIN || n < FLT_EPSILON) {
        k_scale_scalar(1.0f, v, out, d);
        return n2;
    }
    float u = sc * n;
    if (!isfinite(u)) u = FLT_MAX;
    /* tanh(u)/u with a single division: u = sc*n is strictly positive, so
     * the odd symmetry of tanh collapses and the two divisions fold into
     * one denominator product. */
    float f;
    if (u >= 9.0f) {
        f = 1.0f / u;
    } else if (u < 2.0f) {
        float x2 = u * u;
        float num = 135135.0f + x2 * (17325.0f + x2 * (378.0f + x2));
        float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2));
        f = num / den;
    } else {
        float e = k_exp_map_exp_inline(2.0f * u);
        f = (e - 1.0f) / ((e + 1.0f) * u);
    }
    bool safe_fast = isfinite(f) && fabsf(f) * n <= 0.5f * FLT_MAX;
    __m256 vf = _mm256_set1_ps(f);
    if (safe_fast) {
        /* Streaming forward sweep: both v and out are walked in the same
         * direction the norm pass used, so the hardware prefetchers and the
         * L1 replacement policy keep the recently read lines resident. */
        size_t j = 0;
        if (d >= 64u) {
            __m256 r0 = _mm256_loadu_ps(v);
            __m256 r1 = _mm256_loadu_ps(v + 8u);
            __m256 r2 = _mm256_loadu_ps(v + 16u);
            __m256 r3 = _mm256_loadu_ps(v + 24u);
            __m256 r4 = _mm256_loadu_ps(v + 32u);
            __m256 r5 = _mm256_loadu_ps(v + 40u);
            __m256 r6 = _mm256_loadu_ps(v + 48u);
            __m256 r7 = _mm256_loadu_ps(v + 56u);
            while (j + 191u < d) {
                _mm256_storeu_ps(out + j, _mm256_mul_ps(vf, r0));
                _mm256_storeu_ps(out + j + 8u, _mm256_mul_ps(vf, r1));
                _mm256_storeu_ps(out + j + 16u, _mm256_mul_ps(vf, r2));
                _mm256_storeu_ps(out + j + 24u, _mm256_mul_ps(vf, r3));
                _mm256_storeu_ps(out + j + 32u, _mm256_mul_ps(vf, r4));
                _mm256_storeu_ps(out + j + 40u, _mm256_mul_ps(vf, r5));
                _mm256_storeu_ps(out + j + 48u, _mm256_mul_ps(vf, r6));
                _mm256_storeu_ps(out + j + 56u, _mm256_mul_ps(vf, r7));
                r0 = _mm256_loadu_ps(v + j + 64u);
                r1 = _mm256_loadu_ps(v + j + 72u);
                r2 = _mm256_loadu_ps(v + j + 80u);
                r3 = _mm256_loadu_ps(v + j + 88u);
                r4 = _mm256_loadu_ps(v + j + 96u);
                r5 = _mm256_loadu_ps(v + j + 104u);
                r6 = _mm256_loadu_ps(v + j + 112u);
                r7 = _mm256_loadu_ps(v + j + 120u);
                _mm256_storeu_ps(out + j + 64u, _mm256_mul_ps(vf, r0));
                _mm256_storeu_ps(out + j + 72u, _mm256_mul_ps(vf, r1));
                _mm256_storeu_ps(out + j + 80u, _mm256_mul_ps(vf, r2));
                _mm256_storeu_ps(out + j + 88u, _mm256_mul_ps(vf, r3));
                _mm256_storeu_ps(out + j + 96u, _mm256_mul_ps(vf, r4));
                _mm256_storeu_ps(out + j + 104u, _mm256_mul_ps(vf, r5));
                _mm256_storeu_ps(out + j + 112u, _mm256_mul_ps(vf, r6));
                _mm256_storeu_ps(out + j + 120u, _mm256_mul_ps(vf, r7));
                r0 = _mm256_loadu_ps(v + j + 128u);
                r1 = _mm256_loadu_ps(v + j + 136u);
                r2 = _mm256_loadu_ps(v + j + 144u);
                r3 = _mm256_loadu_ps(v + j + 152u);
                r4 = _mm256_loadu_ps(v + j + 160u);
                r5 = _mm256_loadu_ps(v + j + 168u);
                r6 = _mm256_loadu_ps(v + j + 176u);
                r7 = _mm256_loadu_ps(v + j + 184u);
                j += 128u;
            }
            while (j + 127u < d) {
                _mm256_storeu_ps(out + j, _mm256_mul_ps(vf, r0));
                _mm256_storeu_ps(out + j + 8u, _mm256_mul_ps(vf, r1));
                _mm256_storeu_ps(out + j + 16u, _mm256_mul_ps(vf, r2));
                _mm256_storeu_ps(out + j + 24u, _mm256_mul_ps(vf, r3));
                _mm256_storeu_ps(out + j + 32u, _mm256_mul_ps(vf, r4));
                _mm256_storeu_ps(out + j + 40u, _mm256_mul_ps(vf, r5));
                _mm256_storeu_ps(out + j + 48u, _mm256_mul_ps(vf, r6));
                _mm256_storeu_ps(out + j + 56u, _mm256_mul_ps(vf, r7));
                r0 = _mm256_loadu_ps(v + j + 64u);
                r1 = _mm256_loadu_ps(v + j + 72u);
                r2 = _mm256_loadu_ps(v + j + 80u);
                r3 = _mm256_loadu_ps(v + j + 88u);
                r4 = _mm256_loadu_ps(v + j + 96u);
                r5 = _mm256_loadu_ps(v + j + 104u);
                r6 = _mm256_loadu_ps(v + j + 112u);
                r7 = _mm256_loadu_ps(v + j + 120u);
                j += 64u;
            }
            _mm256_storeu_ps(out + j, _mm256_mul_ps(vf, r0));
            _mm256_storeu_ps(out + j + 8u, _mm256_mul_ps(vf, r1));
            _mm256_storeu_ps(out + j + 16u, _mm256_mul_ps(vf, r2));
            _mm256_storeu_ps(out + j + 24u, _mm256_mul_ps(vf, r3));
            _mm256_storeu_ps(out + j + 32u, _mm256_mul_ps(vf, r4));
            _mm256_storeu_ps(out + j + 40u, _mm256_mul_ps(vf, r5));
            _mm256_storeu_ps(out + j + 48u, _mm256_mul_ps(vf, r6));
            _mm256_storeu_ps(out + j + 56u, _mm256_mul_ps(vf, r7));
            j += 64u;
        }
        for (; j + 7u < d; j += 8u)
            _mm256_storeu_ps(out + j, _mm256_mul_ps(vf, _mm256_loadu_ps(v + j)));
        for (; j < d; j++) out[j] = f * v[j];
    } else {
        i = 0;
        for (; i + 7u < d; i += 8u)
            _mm256_storeu_ps(out + i, k_finite_avx2(_mm256_mul_ps(vf, _mm256_loadu_ps(v + i))));
        for (; i < d; i++) out[i] = k_clamp_finite_f32(f * v[i]);
    }
    return n2;
}
#endif

void wubu_kexp_map_zero_f32(float c, const float *v, float *out, size_t d)
{
    if (d == 0u || !v || !out) return;
#if WUBU_KERNELS_X86
    if (k_get_isa() == WUBU_KERNEL_ISA_AVX2) {
        (void)k_exp_map_zero_avx2(c, v, out, d);
        return;
    }
#endif
    float n2 = wubu_knorm2_f32(v, d);
    bool identity = false;
    float f = k_exp_map_factor(c, n2, &identity);
    if (identity) {
        k_scale_scalar(1.0f, v, out, d);
        return;
    }
    /* |v_i| <= sqrt(n2) for finite inputs, so a bounded factor guarantees the
     * whole scaled vector is finite without a per-element clamp. */
    bool safe_fast = isfinite(n2) && isfinite(f) &&
                     fabsf(f) * sqrtf(n2) <= 0.5f * FLT_MAX;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        if (safe_fast) k_scale_fast_avx512(f, v, out, d);
        else k_scale_avx512(f, v, out, d);
        return;
    default: break;
    }
#endif
    k_scale_scalar(f, v, out, d);
}

void wubu_klog_map_zero_f32(float c, const float *y, float *out, size_t d)
{
    if (d == 0u || !y || !out) return;
    float n2 = wubu_knorm2_f32(y, d);
    float f = k_log_map_factor(c, n2);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_scale_avx512(f, y, out, d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_scale_avx2(f, y, out, d); return;
    default: break;
    }
#endif
    k_scale_scalar(f, y, out, d);
}

/* Compute P_{x->y}(v) coefficients: out = alpha*v + beta*y + gamma*x.
 * All five reductions run in a single fused three-vector pass. */
static void k_transport_coeffs(float c, const float *x, const float *y,
                               const float *v, size_t d,
                               float *alpha, float *beta, float *gamma)
{
    float xx = 0.0f, yy = 0.0f, vv = 0.0f, xy = 0.0f, xv = 0.0f, yv = 0.0f;
    k_reduce3_full(x, y, v, d, &xx, &yy, &vv, &xy, &xv, &yv);
    (void)vv;
    c = k_curvature_guard_f32(c);
    if (c <= 0.0f) {
        *alpha = 1.0f;
        *beta = 0.0f;
        *gamma = 0.0f;
        return;
    }
    if (!isfinite(xx) || !isfinite(yy) || !isfinite(xy) ||
        !isfinite(xv) || !isfinite(yv)) {
        *alpha = 1.0f;
        *beta = 0.0f;
        *gamma = 0.0f;
        return;
    }
    float limit = k_ball_limit_f32();
    float max_n2 = limit / c;
    if (xx > max_n2) xx = max_n2;
    if (yy > max_n2) yy = max_n2;

    float c2 = c * c;
    float uv = -xy;
    float uw = yv;
    float vw = -xv;
    float A = -c2 * uw * xx + c * vw + 2.0f * c2 * uv * vw;
    float B = -c2 * vw * yy - c * uw;
    float D = 1.0f + 2.0f * c * uv + c2 * xx * yy;
    if (!isfinite(D) || fabsf(D) < FLT_MIN) {
        D = (D < 0.0f) ? -FLT_MIN : FLT_MIN;
    }

    float lam_x = 2.0f / fmaxf(1.0f - c * xx, FLT_MIN);
    float lam_y = 2.0f / fmaxf(1.0f - c * yy, FLT_MIN);
    float ratio = lam_x / lam_y;

    *alpha = k_clamp_finite_f32(ratio);
    *beta  = k_clamp_finite_f32(ratio * (2.0f * A / D));
    *gamma = k_clamp_finite_f32(ratio * (-2.0f * B / D));
}

void wubu_kparallel_transport_f32(float c, const float *x, const float *y,
                                  const float *v, float *out, size_t d)
{
    if (d == 0u || !x || !y || !v || !out) return;
    float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
    k_transport_coeffs(c, x, y, v, d, &alpha, &beta, &gamma);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_lincomb3_avx512(alpha, v, beta, y, gamma, x, out, d);
        return;
    case WUBU_KERNEL_ISA_AVX2:
        k_lincomb3_avx2(alpha, v, beta, y, gamma, x, out, d);
        return;
    default: break;
    }
#endif
    k_lincomb3_scalar(alpha, v, beta, y, gamma, x, out, d);
}

void wubu_kmobius_add_exp_f32(float c, const float *u, const float *v,
                              float *out, size_t d)
{
    if (d == 0u || !u || !v || !out) return;
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float a = 0.0f, b = 0.0f;
    k_mobius_coeffs(c, uu, vv, uv, &a, &b, NULL);
    float n2 = a * a * uu + 2.0f * a * b * uv + b * b * vv;
    bool identity = false;
    float f = k_exp_map_factor(c, n2, &identity);
    if (!identity) {
        a = k_clamp_finite_f32(a * f);
        b = k_clamp_finite_f32(b * f);
    }
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(a, u, b, v, out, d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(a, u, b, v, out, d); return;
    default: break;
    }
#endif
    k_lincomb_scalar(a, u, b, v, out, d);
}

/* Single-pass fused Mobius add + norm2 + exp_0: the conformal coefficients
 * and the squared norm ||u (+)_c v||^2 are derived in registers from one
 * three-vector reduction, the exp_0 scale is folded into the coefficients, and
 * the output vector plus its squared norm are produced in one sweep. */
float wubu_kmobius_add_norm2_exp_f32(float c, const float *u, const float *v,
                                     float *out, size_t d)
{
    if (d == 0u || !u || !v || !out) return 0.0f;
    uint64_t t0 = k_cycle_stamp();
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float a = 0.0f, b = 0.0f;
    k_mobius_coeffs(c, uu, vv, uv, &a, &b, NULL);
    float n2 = a * a * uu + 2.0f * a * b * uv + b * b * vv;
    if (!isfinite(n2) || n2 < 0.0f) n2 = 0.0f;
    bool identity = false;
    float f = k_exp_map_factor(c, n2, &identity);
    if (!identity && isfinite(f)) {
        a = k_clamp_finite_f32(a * f);
        b = k_clamp_finite_f32(b * f);
    }
    float out_n2;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: out_n2 = k_lincomb_norm2_avx512(a, u, b, v, out, d); goto clamp;
    case WUBU_KERNEL_ISA_AVX2:    out_n2 = k_lincomb_norm2_avx2(a, u, b, v, out, d); goto clamp;
    default: break;
    }
#endif
    out_n2 = k_lincomb_norm2_scalar(a, u, b, v, out, d);
clamp:
    out_n2 = k_ball_clamp_out(c, out, d, out_n2);
    k_op_record(WUBU_KOP_MOBIUS_NORM2_EXP, d, t0, !isfinite(out_n2));
    return isfinite(out_n2) ? out_n2 : 0.0f;
}

void wubu_kmobius_add_log_f32(float c, const float *u, const float *v,
                              float *out, size_t d)
{
    if (d == 0u || !u || !v || !out) return;
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float a = 0.0f, b = 0.0f;
    k_mobius_coeffs(c, uu, vv, uv, &a, &b, NULL);
    float n2 = a * a * uu + 2.0f * a * b * uv + b * b * vv;
    float f = k_log_map_factor(c, n2);
    a = k_clamp_finite_f32(a * f);
    b = k_clamp_finite_f32(b * f);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(a, u, b, v, out, d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(a, u, b, v, out, d); return;
    default: break;
    }
#endif
    k_lincomb_scalar(a, u, b, v, out, d);
}

void wubu_klog_transport_f32(float c, const float *x, const float *y,
                             const float *p, float *out, size_t d)
{
    if (d == 0u || !x || !y || !p || !out) return;
    float f = k_log_map_factor(c, wubu_knorm2_f32(p, d));
    float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
    k_transport_coeffs(c, x, y, p, d, &alpha, &beta, &gamma);
    alpha = k_clamp_finite_f32(alpha * f);
    beta = k_clamp_finite_f32(beta * f);
    gamma = k_clamp_finite_f32(gamma * f);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_lincomb3_avx512(alpha, p, beta, y, gamma, x, out, d);
        return;
    case WUBU_KERNEL_ISA_AVX2:
        k_lincomb3_avx2(alpha, p, beta, y, gamma, x, out, d);
        return;
    default: break;
    }
#endif
    k_lincomb3_scalar(alpha, p, beta, y, gamma, x, out, d);
}

void wubu_kexp_transport_f32(float c, const float *x, const float *y,
                             const float *v, float *out, size_t d)
{
    if (d == 0u || !x || !y || !v || !out) return;
    bool identity = false;
    float f = k_exp_map_factor(c, wubu_knorm2_f32(v, d), &identity);
    float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
    k_transport_coeffs(c, x, y, v, d, &alpha, &beta, &gamma);
    if (!identity) {
        alpha = k_clamp_finite_f32(alpha * f);
        beta = k_clamp_finite_f32(beta * f);
        gamma = k_clamp_finite_f32(gamma * f);
    }
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_lincomb3_avx512(alpha, v, beta, y, gamma, x, out, d);
        return;
    case WUBU_KERNEL_ISA_AVX2:
        k_lincomb3_avx2(alpha, v, beta, y, gamma, x, out, d);
        return;
    default: break;
    }
#endif
    k_lincomb3_scalar(alpha, v, beta, y, gamma, x, out, d);
}

#define WUBU_K_STACK_DIM 256u

static float *k_tmp_alloc(float *stack_buf, size_t d)
{
    if (d <= WUBU_K_STACK_DIM) return stack_buf;
    return (float *)malloc(d * sizeof(float));
}

static void k_tmp_free(float *ptr, float *stack_buf)
{
    if (ptr && ptr != stack_buf) free(ptr);
}

void wubu_khyperbolic_pipeline_f32(float c, const float *x, const float *y,
                                   const float *u, const float *v,
                                   float *out, size_t d)
{
    if (d == 0u || !x || !y || !u || !v || !out) return;
    float stack_buf[WUBU_K_STACK_DIM];
    float *tmp = k_tmp_alloc(stack_buf, d);
    if (!tmp) return;
    wubu_kmobius_add_f32(c, u, v, tmp, d);
    wubu_kparallel_transport_f32(c, x, y, tmp, out, d);
    k_tmp_free(tmp, stack_buf);
}

/* W2500-2516: analytical Mobius-add backward. */
void wubu_kmobius_add_bwd_f32(float c, const float *u, const float *v,
                              const float *dy, float *du, float *dv,
                              float *dc, size_t d)
{
    if (d == 0u || !u || !v || !dy || !du || !dv) return;
    c = k_curvature_guard_f32(c);
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float A = 1.0f + 2.0f * c * uv + c * vv;
    float B = 1.0f - c * uu;
    float D = 1.0f + 2.0f * c * uv + c * c * uu * vv;
    if (!isfinite(D) || fabsf(D) < FLT_MIN) {
        D = (D < 0.0f) ? -FLT_MIN : FLT_MIN;
    }
    float invD = 1.0f / D;

    float du_dot = wubu_kdot_f32(dy, u, d);
    float dv_dot = wubu_kdot_f32(dy, v, d);
    float gu = invD * du_dot;
    float gv = invD * dv_dot;
    float gy = invD * invD * (A * du_dot + B * dv_dot);

    float dA = gu;
    float dB = gv;
    float dD = -gy;
    float duu = -c * dB + c * c * vv * dD;
    float dvv =  c * dA + c * c * uu * dD;
    float duv = 2.0f * c * dA + 2.0f * c * dD;

    float a_du = A * invD;
    float b_dv = B * invD;
    float c2u = 2.0f * duu;
    float c2v = 2.0f * dvv;
    float cuv = duv;

#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_lincomb3_avx512(a_du, dy, c2u, u, cuv, v, du, d);
        k_lincomb3_avx512(b_dv, dy, c2v, v, cuv, u, dv, d);
        break;
    case WUBU_KERNEL_ISA_AVX2:
        k_lincomb3_avx2(a_du, dy, c2u, u, cuv, v, du, d);
        k_lincomb3_avx2(b_dv, dy, c2v, v, cuv, u, dv, d);
        break;
    default:
        k_lincomb3_scalar(a_du, dy, c2u, u, cuv, v, du, d);
        k_lincomb3_scalar(b_dv, dy, c2v, v, cuv, u, dv, d);
        break;
    }
#else
    k_lincomb3_scalar(a_du, dy, c2u, u, cuv, v, du, d);
    k_lincomb3_scalar(b_dv, dy, c2v, v, cuv, u, dv, d);
#endif
    for (size_t i = 0; i < d; i++) {
        du[i] = k_clamp_finite_f32(du[i]);
        dv[i] = k_clamp_finite_f32(dv[i]);
    }
    if (dc) {
        *dc = k_clamp_finite_f32((2.0f * uv + vv) * dA - uu * dB +
              (2.0f * uv + 2.0f * c * uu * vv) * dD);
    }
}

/* W2500-2517: analytical exp_map_zero backward. */
void wubu_kexp_map_zero_bwd_f32(float c, const float *v, const float *dy,
                                float *dv, float *dc, size_t d)
{
    if (d == 0u || !v || !dy || !dv) {
        if (dc) *dc = 0.0f;
        return;
    }
    c = k_curvature_guard_f32(c);
    float r = sqrtf(fmaxf(wubu_knorm2_f32(v, d), 0.0f));
    float ee = k_eps_floor_f32(FLT_EPSILON);
    if (!(r > ee) || c <= 0.0f) {
        for (size_t i = 0; i < d; i++) dv[i] = k_clamp_finite_f32(dy[i]);
        if (dc) *dc = 0.0f;
        return;
    }
    float sc = sqrtf(c);
    float u = sc * r;
    float th = wubu_kfast_tanh_f32(u);
    float g = th / u;
    float sech2 = 1.0f - th * th;
    float gp = (u * sech2 - th) / (u * u);
    float dot = wubu_kdot_f32(dy, v, d);
    float coef = gp * (sc / r) * dot;

#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(g, dy, coef, v, dv, d); break;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(g, dy, coef, v, dv, d); break;
    default: k_lincomb_scalar(g, dy, coef, v, dv, d); break;
    }
#else
    k_lincomb_scalar(g, dy, coef, v, dv, d);
#endif
    for (size_t i = 0; i < d; i++) dv[i] = k_clamp_finite_f32(dv[i]);
    if (dc) *dc = k_clamp_finite_f32(gp * (r / (2.0f * sc)) * dot);
}

/* W2500-2518: analytical log_map_zero backward. */
void wubu_klog_map_zero_bwd_f32(float c, const float *y, const float *dy,
                                float *dy_out, float *dc, size_t d)
{
    if (d == 0u || !y || !dy || !dy_out) {
        if (dc) *dc = 0.0f;
        return;
    }
    c = k_curvature_guard_f32(c);
    float r = sqrtf(fmaxf(wubu_knorm2_f32(y, d), 0.0f));
    float ee = k_eps_floor_f32(FLT_EPSILON);
    if (!(r > ee) || c <= 0.0f) {
        for (size_t i = 0; i < d; i++) dy_out[i] = k_clamp_finite_f32(dy[i]);
        if (dc) *dc = 0.0f;
        return;
    }
    float sc = sqrtf(c);
    float u = sc * r;
    float cap = k_ball_limit_f32();
    if (!isfinite(u) || u >= cap) u = cap;
    float ath = atanhf(u);
    float h = ath / u;
    float hp = (u / (1.0f - u * u) - ath) / (u * u);
    float dot = wubu_kdot_f32(dy, y, d);
    float coef = hp * (sc / r) * dot;

#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(h, dy, coef, y, dy_out, d); break;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(h, dy, coef, y, dy_out, d); break;
    default: k_lincomb_scalar(h, dy, coef, y, dy_out, d); break;
    }
#else
    k_lincomb_scalar(h, dy, coef, y, dy_out, d);
#endif
    for (size_t i = 0; i < d; i++) dy_out[i] = k_clamp_finite_f32(dy_out[i]);
    if (dc) *dc = k_clamp_finite_f32(hp * (r / (2.0f * sc)) * dot);
}

/* ========================================================================= */
/* W2500-2519 .. W2500-2529: quantization & hyperbolic quantized matvec       */
/* ========================================================================= */

/* Structured validation results shared by the block encoders/decoders.
 *   WUBU_KQ_OK             success
 *   WUBU_KQ_ERR_INVALID    NULL pointer, unaligned length or size overflow
 *   WUBU_KQ_ERR_NONFINITE  NaN/Inf encountered in the source or block metadata
 * The header still documents the legacy 0/-1 contract; the finer -2 code lets
 * callers distinguish malformed geometry from non-finite payloads without
 * aborting on the first bad value. */
enum {
    WUBU_KQ_OK             =  0,
    WUBU_KQ_ERR_INVALID    = -1,
    WUBU_KQ_ERR_NONFINITE  = -2
};

/* Largest finite binary16 value, derived from the block format definition
 * (0x7BFF) rather than a tuned manifold constant. Used to saturate extreme
 * finite scales before conversion so a quantizer never emits an Inf scale. */
WUBU_ALWAYS_INLINE float k_f16_max_finite(void)
{
    return k_f16_bits_to_f32(0x7BFFu);
}

/* Saturating float -> binary16 conversion. Non-finite inputs map to the
 * corresponding finite extremum/zero so downstream dequantize can never see a
 * non-finite scale. */
WUBU_ALWAYS_INLINE uint16_t k_f32_to_f16_bits_sat(float f)
{
    if (isnan(f)) return 0u;
    float lim = k_f16_max_finite();
    if (!isfinite(f)) return (f > 0.0f) ? 0x7BFFu : (uint16_t)(0x8000u | 0x7BFFu);
    if (f > lim) f = lim;
    if (f < -lim) f = -lim;
    return k_f32_to_f16_bits(f);
}

/* Clamp a ratio into the representable quantization range before lrintf() so
 * extreme finite scales can never trigger an out-of-range float-to-int cast. */
WUBU_ALWAYS_INLINE long k_q_round_clamped(float v, long lo, long hi)
{
    float fl = (float)lo, fh = (float)hi;
    if (!(v > fl)) v = fl;
    if (v > fh) v = fh;
    return (long)lrintf(v);
}

static int k_q8_0_round(float v)
{
    return (int)k_q_round_clamped(v, -127, 127);
}

WUBU_NO_VEC static bool k_q8_0_amax_scalar(const float *xp, float *amax)
{
    float m = 0.0f;
    for (size_t i = 0; i < WUBU_QK32; i++) {
        if (!isfinite(xp[i])) return false;
        float a = fabsf(xp[i]);
        if (a > m) m = a;
    }
    *amax = m;
    return true;
}

WUBU_NO_VEC static void k_q8_0_store_block_scalar(const float *xp, float inv_d,
                                                  int8_t *qs)
{
    for (size_t i = 0; i < WUBU_QK32; i++) {
        int q = (inv_d > 0.0f) ? k_q8_0_round(xp[i] * inv_d) : 0;
        qs[i] = (int8_t)q;
    }
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static bool k_q8_0_amax_avx2(const float *xp, float *amax)
{
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 lim  = _mm256_set1_ps(FLT_MAX);
    __m256 vmax = _mm256_setzero_ps();
    __m256 bad  = _mm256_setzero_ps();
    for (size_t i = 0; i < WUBU_QK32; i += 8u) {
        __m256 v = _mm256_loadu_ps(xp + i);
        __m256 a = _mm256_andnot_ps(sign, v);
        bad  = _mm256_or_ps(bad, _mm256_cmp_ps(a, lim, _CMP_NLE_UQ));
        vmax = _mm256_max_ps(vmax, a);
    }
    if (_mm256_movemask_ps(bad) != 0) return false;
    __m128 lo = _mm256_castps256_ps128(vmax);
    __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    *amax = _mm_cvtss_f32(m);
    return true;
}

WUBU_TARGET_AVX2 static void k_q8_0_store_block_avx2(const float *xp, float inv_d,
                                                     int8_t *qs)
{
    __m256 vd  = _mm256_set1_ps(inv_d);
    __m256 vlo = _mm256_set1_ps(-127.0f);
    __m256 vhi = _mm256_set1_ps(127.0f);
    __m256i q[4];
    for (int g = 0; g < 4; g++) {
        __m256 x = _mm256_loadu_ps(xp + (size_t)g * 8u);
        x = (inv_d > 0.0f) ? _mm256_mul_ps(x, vd) : _mm256_setzero_ps();
        x = _mm256_min_ps(_mm256_max_ps(x, vlo), vhi);
        q[g] = _mm256_cvtps_epi32(x);
    }
    __m256i p0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q[0], q[1]), 0xD8);
    __m256i p1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q[2], q[3]), 0xD8);
    __m256i b  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p0, p1), 0xD8);
    _mm256_storeu_si256((__m256i *)qs, b);
}

WUBU_TARGET_AVX512 static bool k_q8_0_amax_avx512(const float *xp, float *amax)
{
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 vmax = _mm512_setzero_ps();
    __mmask16 bad = 0;
    for (size_t i = 0; i < WUBU_QK32; i += 16u) {
        __m512 v = _mm512_loadu_ps(xp + i);
        __m512 a = _mm512_castsi512_ps(
            _mm512_and_si512(_mm512_castps_si512(v), absmask));
        bad |= _mm512_cmp_ps_mask(a, _mm512_set1_ps(FLT_MAX), _CMP_NLE_UQ);
        vmax = _mm512_max_ps(vmax, a);
    }
    if (bad != 0) return false;
    *amax = _mm512_reduce_max_ps(vmax);
    return true;
}

WUBU_TARGET_AVX512 static void k_q8_0_store_block_avx512(const float *xp, float inv_d,
                                                         int8_t *qs)
{
    __m512 vd  = _mm512_set1_ps(inv_d);
    __m512 vlo = _mm512_set1_ps(-127.0f);
    __m512 vhi = _mm512_set1_ps(127.0f);
    for (int g = 0; g < 2; g++) {
        __m512 x = _mm512_loadu_ps(xp + (size_t)g * 16u);
        x = (inv_d > 0.0f) ? _mm512_mul_ps(x, vd) : _mm512_setzero_ps();
        x = _mm512_min_ps(_mm512_max_ps(x, vlo), vhi);
        __m512i qi = _mm512_cvtps_epi32(x);
        __m128i qb = _mm512_cvtepi32_epi8(qi);
        _mm_storeu_si128((__m128i *)(qs + (size_t)g * 16u), qb);
    }
}
#endif

int wubu_kquantize_q8_0(const float *src, WuBuBlockQ8_0 *dst, size_t n)
{
    if (!src || !dst) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    if ((n % WUBU_QK32) != 0u) return WUBU_KQ_ERR_INVALID;
    size_t nb = n / WUBU_QK32;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ8_0), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return WUBU_KQ_ERR_INVALID;

    uint64_t t0 = k_cycle_stamp();
    WuBuKernelIsa isa = k_get_isa();
    uint32_t q8_code_max = atomic_load_explicit(&g_cfg_q8_code_max,
                                                memory_order_relaxed);
    for (size_t b = 0; b < nb; b++) {
        const float *xp = src + b * WUBU_QK32;
        float amax = 0.0f;
        bool finite;
#if WUBU_KERNELS_X86
        if (isa == WUBU_KERNEL_ISA_AVX512F)       finite = k_q8_0_amax_avx512(xp, &amax);
        else if (isa == WUBU_KERNEL_ISA_AVX2)     finite = k_q8_0_amax_avx2(xp, &amax);
        else                                      finite = k_q8_0_amax_scalar(xp, &amax);
#else
        (void)isa;
        finite = k_q8_0_amax_scalar(xp, &amax);
#endif
        if (!finite) {
            k_op_record(WUBU_KOP_QUANTIZE, n, t0, true);
            return WUBU_KQ_ERR_NONFINITE;
        }
        uint16_t dh = k_f32_to_f16_bits_sat(amax / (float)q8_code_max);
        float d = k_f16_bits_to_f32(dh);
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = dh;
#if WUBU_KERNELS_X86
        if (isa == WUBU_KERNEL_ISA_AVX512F)       k_q8_0_store_block_avx512(xp, inv_d, dst[b].qs);
        else if (isa == WUBU_KERNEL_ISA_AVX2)     k_q8_0_store_block_avx2(xp, inv_d, dst[b].qs);
        else                                      k_q8_0_store_block_scalar(xp, inv_d, dst[b].qs);
#else
        k_q8_0_store_block_scalar(xp, inv_d, dst[b].qs);
#endif
    }
    k_op_record(WUBU_KOP_QUANTIZE, n, t0, false);
    return WUBU_KQ_OK;
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_q8_0_dequant_block_avx2(const WuBuBlockQ8_0 *bl,
                                                       float *yp)
{
    __m256 vd = _mm256_set1_ps(k_f16_bits_to_f32(bl->d));
    for (size_t i = 0; i < WUBU_QK32; i += 8u) {
        __m128i q8 = _mm_loadl_epi64((const __m128i *)(bl->qs + i));
        __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        _mm256_storeu_ps(yp + i, _mm256_mul_ps(vd, qf));
    }
}

WUBU_TARGET_AVX512 static void k_q8_0_dequant_block_avx512(const WuBuBlockQ8_0 *bl,
                                                           float *yp)
{
    __m512 vd = _mm512_set1_ps(k_f16_bits_to_f32(bl->d));
    for (size_t i = 0; i < WUBU_QK32; i += 16u) {
        __m128i q8 = _mm_loadu_si128((const __m128i *)(bl->qs + i));
        __m512 qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q8));
        _mm512_storeu_ps(yp + i, _mm512_mul_ps(vd, qf));
    }
}
#endif

int wubu_kdequantize_q8_0(const WuBuBlockQ8_0 *src, float *dst, size_t n)
{
    if (!src || !dst) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    if ((n % WUBU_QK32) != 0u) return WUBU_KQ_ERR_INVALID;
    size_t nb = n / WUBU_QK32;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ8_0), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return WUBU_KQ_ERR_INVALID;
    WuBuKernelIsa isa = k_get_isa();
    (void)isa;
    for (size_t b = 0; b < nb; b++) {
        float d = k_f16_bits_to_f32(src[b].d);
        if (!isfinite(d)) return WUBU_KQ_ERR_NONFINITE;
        float *yp = dst + b * WUBU_QK32;
#if WUBU_KERNELS_X86
        if (isa == WUBU_KERNEL_ISA_AVX512F) {
            k_q8_0_dequant_block_avx512(&src[b], yp);
            continue;
        }
        if (isa == WUBU_KERNEL_ISA_AVX2) {
            k_q8_0_dequant_block_avx2(&src[b], yp);
            continue;
        }
#endif
        for (size_t i = 0; i < WUBU_QK32; i++)
            yp[i] = k_clamp_finite_f32(d * (float)src[b].qs[i]);
    }
    return WUBU_KQ_OK;
}

WUBU_NO_VEC static float k_dot_q8_0_scalar(const WuBuBlockQ8_0 *W, const float *x, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        float d = k_f16_bits_to_f32(W[b].d);
        float acc = 0.0f;
        const float *xp = x + b * WUBU_QK32;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            acc = fmaf((float)W[b].qs[i], xp[i], acc);
        }
        sum = fmaf(d, acc, sum);
    }
    return sum;
}

#if WUBU_KERNELS_X86
/* Block contribution as a lane-wise vector so a row only needs one horizontal
 * reduction at the very end instead of one per 32-element block. */
WUBU_TARGET_AVX2 static inline __m256 k_q8_0_blockvec_avx2(const WuBuBlockQ8_0 *bl,
                                                          const float *xp)
{
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < WUBU_QK32; i += 8u) {
        __m128i q8 = _mm_loadl_epi64((const __m128i *)(bl->qs + i));
        __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        acc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xp + i), acc);
    }
    return _mm256_mul_ps(acc, _mm256_set1_ps(k_f16_bits_to_f32(bl->d)));
}

WUBU_TARGET_AVX2 static float k_dot_q8_0_avx2(const WuBuBlockQ8_0 *W,
                                             const float *x, size_t nb)
{
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; b++)
        acc = _mm256_add_ps(acc, k_q8_0_blockvec_avx2(&W[b], x + b * WUBU_QK32));
    return k_hsum256(acc);
}

WUBU_TARGET_AVX512 static inline __m512 k_q8_0_blockvec_avx512(const WuBuBlockQ8_0 *bl,
                                                              __m512 x0, __m512 x1)
{
    __m128i qlo = _mm_loadu_si128((const __m128i *)bl->qs);
    __m128i qhi = _mm_loadu_si128((const __m128i *)(bl->qs + 16));
    __m512 bd = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qlo)), x0);
    bd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qhi)), x1, bd);
    return _mm512_mul_ps(bd, _mm512_set1_ps(k_f16_bits_to_f32(bl->d)));
}

WUBU_TARGET_AVX512 static float k_dot_q8_0_avx512(const WuBuBlockQ8_0 *W,
                                                 const float *x, size_t nb)
{
    __m512 acc = _mm512_setzero_ps();
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        acc = _mm512_add_ps(acc, k_q8_0_blockvec_avx512(&W[b],
                                                        _mm512_loadu_ps(xp),
                                                        _mm512_loadu_ps(xp + 16)));
    }
    return k_hsum512(acc);
}

/* Four-row blocked quantized matvec: the activation block is loaded once into
 * registers and reused across four weight rows, amortizing dispatch while
 * keeping the activation tile hot and halving weight-stream passes. */
WUBU_TARGET_AVX2 static void k_matvec_q8_0_avx2(const WuBuBlockQ8_0 *W,
                                                const float *x, float *y,
                                                size_t rows, size_t bpr,
                                                bool accumulate)
{
    size_t r = 0;
    for (; r + 3u < rows; r += 4u) {
        const WuBuBlockQ8_0 *w0 = W + (r + 0u) * bpr;
        const WuBuBlockQ8_0 *w1 = W + (r + 1u) * bpr;
        const WuBuBlockQ8_0 *w2 = W + (r + 2u) * bpr;
        const WuBuBlockQ8_0 *w3 = W + (r + 3u) * bpr;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (size_t b = 0; b < bpr; b++) {
            const float *xp = x + b * WUBU_QK32;
            a0 = _mm256_add_ps(a0, k_q8_0_blockvec_avx2(&w0[b], xp));
            a1 = _mm256_add_ps(a1, k_q8_0_blockvec_avx2(&w1[b], xp));
            a2 = _mm256_add_ps(a2, k_q8_0_blockvec_avx2(&w2[b], xp));
            a3 = _mm256_add_ps(a3, k_q8_0_blockvec_avx2(&w3[b], xp));
        }
        float s0 = k_hsum256(a0), s1 = k_hsum256(a1);
        float s2 = k_hsum256(a2), s3 = k_hsum256(a3);
        y[r + 0u] = k_clamp_finite_f32(accumulate ? (y[r + 0u] + s0) : s0);
        y[r + 1u] = k_clamp_finite_f32(accumulate ? (y[r + 1u] + s1) : s1);
        y[r + 2u] = k_clamp_finite_f32(accumulate ? (y[r + 2u] + s2) : s2);
        y[r + 3u] = k_clamp_finite_f32(accumulate ? (y[r + 3u] + s3) : s3);
    }
    for (; r < rows; r++) {
        float s = k_dot_q8_0_avx2(W + r * bpr, x, bpr);
        y[r] = k_clamp_finite_f32(accumulate ? (y[r] + s) : s);
    }
}

WUBU_TARGET_AVX512 static void k_matvec_q8_0_avx512(const WuBuBlockQ8_0 *W,
                                                    const float *x, float *y,
                                                    size_t rows, size_t bpr,
                                                    bool accumulate)
{
    size_t r = 0;
    for (; r + 3u < rows; r += 4u) {
        const WuBuBlockQ8_0 *w0 = W + (r + 0u) * bpr;
        const WuBuBlockQ8_0 *w1 = W + (r + 1u) * bpr;
        const WuBuBlockQ8_0 *w2 = W + (r + 2u) * bpr;
        const WuBuBlockQ8_0 *w3 = W + (r + 3u) * bpr;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (size_t b = 0; b < bpr; b++) {
            const float *xp = x + b * WUBU_QK32;
            __m512 x0 = _mm512_loadu_ps(xp);
            __m512 x1 = _mm512_loadu_ps(xp + 16);
            a0 = _mm512_add_ps(a0, k_q8_0_blockvec_avx512(&w0[b], x0, x1));
            a1 = _mm512_add_ps(a1, k_q8_0_blockvec_avx512(&w1[b], x0, x1));
            a2 = _mm512_add_ps(a2, k_q8_0_blockvec_avx512(&w2[b], x0, x1));
            a3 = _mm512_add_ps(a3, k_q8_0_blockvec_avx512(&w3[b], x0, x1));
        }
        float s0 = k_hsum512(a0), s1 = k_hsum512(a1);
        float s2 = k_hsum512(a2), s3 = k_hsum512(a3);
        y[r + 0u] = k_clamp_finite_f32(accumulate ? (y[r + 0u] + s0) : s0);
        y[r + 1u] = k_clamp_finite_f32(accumulate ? (y[r + 1u] + s1) : s1);
        y[r + 2u] = k_clamp_finite_f32(accumulate ? (y[r + 2u] + s2) : s2);
        y[r + 3u] = k_clamp_finite_f32(accumulate ? (y[r + 3u] + s3) : s3);
    }
    for (; r < rows; r++) {
        float s = k_dot_q8_0_avx512(W + r * bpr, x, bpr);
        y[r] = k_clamp_finite_f32(accumulate ? (y[r] + s) : s);
    }
}
#endif

float wubu_kdot_q8_0(const WuBuBlockQ8_0 *W, const float *x, size_t n)
{
    if (!W || !x || (n % WUBU_QK32) != 0u || n == 0u) return 0.0f;
    size_t nb = n / WUBU_QK32;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ8_0), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return 0.0f;
    float r;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: r = k_dot_q8_0_avx512(W, x, nb); goto done;
    case WUBU_KERNEL_ISA_AVX2:    r = k_dot_q8_0_avx2(W, x, nb); goto done;
    default: break;
    }
#endif
    r = k_dot_q8_0_scalar(W, x, nb);
done:
    return isfinite(r) ? r : k_clamp_finite_f32(r);
}

/* --- Q4_K helpers -------------------------------------------------------- */

static void k_q4_k_get_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63u);
        *m = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void k_q4_k_pack_scales(uint8_t *q, const uint8_t *d, const uint8_t *m)
{
    for (int j = 0; j < 4; j++) {
        q[j]     = (uint8_t)((d[j] & 0x3Fu) | ((d[j + 4] >> 4) << 6));
        q[j + 4] = (uint8_t)((m[j] & 0x3Fu) | ((m[j + 4] >> 4) << 6));
        q[j + 8] = (uint8_t)((d[j + 4] & 0x0Fu) | ((m[j + 4] & 0x0Fu) << 4));
    }
}

WUBU_NO_VEC static bool k_q4_k_minmax32_scalar(const float *sp,
                                              float *vmin, float *vmax)
{
    float mn = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; i++) {
        if (!isfinite(sp[i])) return false;
        if (sp[i] < mn) mn = sp[i];
        if (sp[i] > mx) mx = sp[i];
    }
    *vmin = mn;
    *vmax = mx;
    return true;
}

WUBU_NO_VEC static void k_q4_k_pack32_scalar(const float *sp, float inv_step,
                                             float eff_min, uint8_t *out)
{
    for (int i = 0; i < 32; i++) {
        long q = 0;
        if (inv_step > 0.0f)
            q = k_q_round_clamped((sp[i] - eff_min) * inv_step, 0, 15);
        out[i] = (uint8_t)q;
    }
}

static void k_q4_k_pack_nibbles_scalar(const uint8_t *L, uint8_t *qs)
{
    for (int k = 0; k < 4; k++) {
        for (int i = 0; i < 32; i++) {
            uint8_t qlo = (uint8_t)(L[(2 * k) * 32 + i] & 0x0Fu);
            uint8_t qhi = (uint8_t)(L[(2 * k + 1) * 32 + i] & 0x0Fu);
            qs[k * 32 + i] = (uint8_t)(qlo | (qhi << 4));
        }
    }
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static float k_hmin256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

WUBU_TARGET_AVX2 static float k_hmax256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

WUBU_TARGET_AVX2 static bool k_q4_k_minmax32_avx2(const float *sp,
                                                 float *vmin, float *vmax)
{
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 lim  = _mm256_set1_ps(FLT_MAX);
    __m256 mn = _mm256_setzero_ps();
    __m256 mx = _mm256_setzero_ps();
    __m256 bad = _mm256_setzero_ps();
    for (int i = 0; i < 32; i += 8) {
        __m256 v = _mm256_loadu_ps(sp + i);
        __m256 a = _mm256_andnot_ps(sign, v);
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(a, lim, _CMP_NLE_UQ));
        mn = _mm256_min_ps(mn, v);
        mx = _mm256_max_ps(mx, v);
    }
    if (_mm256_movemask_ps(bad) != 0) return false;
    *vmin = k_hmin256(mn);
    *vmax = k_hmax256(mx);
    return true;
}

WUBU_TARGET_AVX2 static void k_q4_k_pack32_avx2(const float *sp, float inv_step,
                                                float eff_min, uint8_t *out)
{
    __m256 vstep = _mm256_set1_ps(inv_step);
    __m256 vmin_eff = _mm256_set1_ps(eff_min);
    __m256 vlo = _mm256_setzero_ps();
    __m256 vhi = _mm256_set1_ps(15.0f);
    __m256i q[4];
    for (int g = 0; g < 4; g++) {
        __m256 x = _mm256_loadu_ps(sp + (size_t)g * 8u);
        if (inv_step > 0.0f) {
            x = _mm256_mul_ps(_mm256_sub_ps(x, vmin_eff), vstep);
        } else {
            x = _mm256_setzero_ps();
        }
        x = _mm256_min_ps(_mm256_max_ps(x, vlo), vhi);
        q[g] = _mm256_cvtps_epi32(x);
    }
    __m256i p0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q[0], q[1]), 0xD8);
    __m256i p1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q[2], q[3]), 0xD8);
    __m256i b  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p0, p1), 0xD8);
    _mm256_storeu_si256((__m256i *)out, b);
}

WUBU_TARGET_AVX2 static void k_q4_k_pack_nibbles_avx2(const uint8_t *L,
                                                     uint8_t *qs)
{
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (int k = 0; k < 4; k++) {
        __m256i lo = _mm256_loadu_si256(
            (const __m256i *)(L + (size_t)(2 * k) * 32u));
        __m256i hi = _mm256_loadu_si256(
            (const __m256i *)(L + (size_t)(2 * k + 1) * 32u));
        __m256i packed = _mm256_or_si256(
            _mm256_and_si256(lo, mask),
            _mm256_slli_epi16(_mm256_and_si256(hi, mask), 4));
        _mm256_storeu_si256((__m256i *)(qs + (size_t)k * 32u), packed);
    }
}

WUBU_TARGET_AVX512 static bool k_q4_k_minmax32_avx512(const float *sp,
                                                     float *vmin, float *vmax)
{
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 mn = _mm512_setzero_ps();
    __m512 mx = _mm512_setzero_ps();
    __mmask16 bad = 0;
    for (int i = 0; i < 32; i += 16) {
        __m512 v = _mm512_loadu_ps(sp + i);
        __m512 a = _mm512_castsi512_ps(
            _mm512_and_si512(_mm512_castps_si512(v), absmask));
        bad |= _mm512_cmp_ps_mask(a, _mm512_set1_ps(FLT_MAX), _CMP_NLE_UQ);
        mn = _mm512_min_ps(mn, v);
        mx = _mm512_max_ps(mx, v);
    }
    if (bad != 0) return false;
    *vmin = _mm512_reduce_min_ps(mn);
    *vmax = _mm512_reduce_max_ps(mx);
    return true;
}

WUBU_TARGET_AVX512 static void k_q4_k_pack32_avx512(const float *sp, float inv_step,
                                                    float eff_min, uint8_t *out)
{
    __m512 vstep = _mm512_set1_ps(inv_step);
    __m512 vmin_eff = _mm512_set1_ps(eff_min);
    __m512 vlo = _mm512_setzero_ps();
    __m512 vhi = _mm512_set1_ps(15.0f);
    for (int g = 0; g < 2; g++) {
        __m512 x = _mm512_loadu_ps(sp + (size_t)g * 16u);
        if (inv_step > 0.0f) {
            x = _mm512_mul_ps(_mm512_sub_ps(x, vmin_eff), vstep);
        } else {
            x = _mm512_setzero_ps();
        }
        x = _mm512_min_ps(_mm512_max_ps(x, vlo), vhi);
        __m512i qi = _mm512_cvtps_epi32(x);
        __m128i qb = _mm512_cvtepi32_epi8(qi);
        _mm_storeu_si128((__m128i *)(out + (size_t)g * 16u), qb);
    }
}

WUBU_TARGET_AVX512 static void k_q4_k_pack_nibbles_avx512(const uint8_t *L,
                                                         uint8_t *qs)
{
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (int k = 0; k < 4; k++) {
        __m256i lo = _mm256_loadu_si256(
            (const __m256i *)(L + (size_t)(2 * k) * 32u));
        __m256i hi = _mm256_loadu_si256(
            (const __m256i *)(L + (size_t)(2 * k + 1) * 32u));
        __m256i packed = _mm256_or_si256(
            _mm256_and_si256(lo, mask),
            _mm256_slli_epi16(_mm256_and_si256(hi, mask), 4));
        _mm256_storeu_si256((__m256i *)(qs + (size_t)k * 32u), packed);
    }
}
#endif

int wubu_kquantize_q4_k(const float *src, WuBuBlockQ4_K *dst, size_t n)
{
    if (!src || !dst) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    if ((n % WUBU_QK_K) != 0u) return WUBU_KQ_ERR_INVALID;
    size_t nb = n / WUBU_QK_K;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ4_K), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return WUBU_KQ_ERR_INVALID;

    uint64_t t0 = k_cycle_stamp();
    WuBuKernelIsa isa = k_get_isa();
#if !WUBU_KERNELS_X86
    (void)isa;
#endif
    uint8_t L[WUBU_QK_K];
    for (size_t b = 0; b < nb; b++) {
        const float *xp = src + b * WUBU_QK_K;
        float step[8];
        float lo[8];
        float max_step = 0.0f;
        float max_neg_lo = 0.0f;

        for (int j = 0; j < 8; j++) {
            const float *sp = xp + j * 32;
            float vmin = 0.0f, vmax = 0.0f;
            bool finite;
#if WUBU_KERNELS_X86
            if (isa == WUBU_KERNEL_ISA_AVX512F)
                finite = k_q4_k_minmax32_avx512(sp, &vmin, &vmax);
            else if (isa == WUBU_KERNEL_ISA_AVX2)
                finite = k_q4_k_minmax32_avx2(sp, &vmin, &vmax);
            else
                finite = k_q4_k_minmax32_scalar(sp, &vmin, &vmax);
#else
            finite = k_q4_k_minmax32_scalar(sp, &vmin, &vmax);
#endif
            if (!finite) {
                k_op_record(WUBU_KOP_QUANTIZE, n, t0, true);
                return WUBU_KQ_ERR_NONFINITE;
            }

            float span = vmax - vmin;
            if (!isfinite(span)) span = FLT_MAX;
            if (!(span > 0.0f)) span = 0.0f;
            step[j] = span / 15.0f;
            if (!isfinite(step[j])) step[j] = FLT_MAX;
            lo[j] = vmin;
            if (step[j] > max_step) max_step = step[j];
            float neg_lo = -vmin;
            if (neg_lo > max_neg_lo) max_neg_lo = neg_lo;
        }

        float d_target = (max_step > 0.0f) ? (max_step / 63.0f) : 0.0f;
        float dmin_target = (max_neg_lo > 0.0f) ? (max_neg_lo / 63.0f) : 0.0f;
        dst[b].d = k_f32_to_f16_bits_sat(d_target);
        dst[b].dmin = k_f32_to_f16_bits_sat(dmin_target);
        float d = k_f16_bits_to_f32(dst[b].d);
        float dmin = k_f16_bits_to_f32(dst[b].dmin);

        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) {
            long s_q = (d > 0.0f)
                ? k_q_round_clamped(step[j] / d, 0, 63) : 0;
            long m_q = (dmin > 0.0f)
                ? k_q_round_clamped(-lo[j] / dmin, 0, 63) : 0;
            sc[j] = (uint8_t)s_q;
            mn[j] = (uint8_t)m_q;
            float eff_step = d * (float)sc[j];
            float eff_min = -dmin * (float)mn[j];
            float inv_step = (eff_step > 0.0f) ? (1.0f / eff_step) : 0.0f;
            const float *sp = xp + j * 32;
            uint8_t *lp = L + j * 32;
#if WUBU_KERNELS_X86
            if (isa == WUBU_KERNEL_ISA_AVX512F)
                k_q4_k_pack32_avx512(sp, inv_step, eff_min, lp);
            else if (isa == WUBU_KERNEL_ISA_AVX2)
                k_q4_k_pack32_avx2(sp, inv_step, eff_min, lp);
            else
                k_q4_k_pack32_scalar(sp, inv_step, eff_min, lp);
#else
            k_q4_k_pack32_scalar(sp, inv_step, eff_min, lp);
#endif
        }

#if WUBU_KERNELS_X86
        if (isa == WUBU_KERNEL_ISA_AVX512F)
            k_q4_k_pack_nibbles_avx512(L, dst[b].qs);
        else if (isa == WUBU_KERNEL_ISA_AVX2)
            k_q4_k_pack_nibbles_avx2(L, dst[b].qs);
        else
            k_q4_k_pack_nibbles_scalar(L, dst[b].qs);
#else
        k_q4_k_pack_nibbles_scalar(L, dst[b].qs);
#endif
        k_q4_k_pack_scales(dst[b].scales, sc, mn);
    }
    k_op_record(WUBU_KOP_QUANTIZE, n, t0, false);
    return WUBU_KQ_OK;
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_q4_k_dequant_block_avx2(const WuBuBlockQ4_K *bl,
                                                       float *yp)
{
    float d = k_f16_bits_to_f32(bl->d);
    float dmin = k_f16_bits_to_f32(bl->dmin);
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (int chunk = 0; chunk < 4; chunk++) {
        __m256i bytes = _mm256_loadu_si256(
            (const __m256i *)(bl->qs + (size_t)chunk * 32u));
        __m256i lo = _mm256_and_si256(bytes, mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
        __attribute__((aligned(32))) uint8_t nib[2][32];
        _mm256_store_si256((__m256i *)nib[0], lo);
        _mm256_store_si256((__m256i *)nib[1], hi);
        for (int half = 0; half < 2; half++) {
            int j = chunk * 2 + half;
            uint8_t sc, mn;
            k_q4_k_get_scale_min(j, bl->scales, &sc, &mn);
            __m256 vds = _mm256_set1_ps(d * (float)sc);
            __m256 vdm = _mm256_set1_ps(-dmin * (float)mn);
            float *dstp = yp + (size_t)j * 32u;
            for (int h = 0; h < 4; h++) {
                __m128i q8 = _mm_loadl_epi64(
                    (const __m128i *)(nib[half] + h * 8));
                __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q8));
                _mm256_storeu_ps(dstp + h * 8, _mm256_fmadd_ps(vds, qf, vdm));
            }
        }
    }
}

WUBU_TARGET_AVX512 static void k_q4_k_dequant_block_avx512(const WuBuBlockQ4_K *bl,
                                                           float *yp)
{
    float d = k_f16_bits_to_f32(bl->d);
    float dmin = k_f16_bits_to_f32(bl->dmin);
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (int chunk = 0; chunk < 4; chunk++) {
        __m256i bytes = _mm256_loadu_si256(
            (const __m256i *)(bl->qs + (size_t)chunk * 32u));
        __m256i lo = _mm256_and_si256(bytes, mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
        __attribute__((aligned(32))) uint8_t nib[2][32];
        _mm256_store_si256((__m256i *)nib[0], lo);
        _mm256_store_si256((__m256i *)nib[1], hi);
        for (int half = 0; half < 2; half++) {
            int j = chunk * 2 + half;
            uint8_t sc, mn;
            k_q4_k_get_scale_min(j, bl->scales, &sc, &mn);
            __m512 vds = _mm512_set1_ps(d * (float)sc);
            __m512 vdm = _mm512_set1_ps(-dmin * (float)mn);
            float *dstp = yp + (size_t)j * 32u;
            for (int h = 0; h < 2; h++) {
                __m128i q8 = _mm_loadu_si128(
                    (const __m128i *)(nib[half] + h * 16));
                __m512 qf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q8));
                _mm512_storeu_ps(dstp + h * 16, _mm512_fmadd_ps(vds, qf, vdm));
            }
        }
    }
}
#endif

int wubu_kdequantize_q4_k(const WuBuBlockQ4_K *src, float *dst, size_t n)
{
    if (!src || !dst) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    if ((n % WUBU_QK_K) != 0u) return WUBU_KQ_ERR_INVALID;
    size_t nb = n / WUBU_QK_K;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ4_K), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return WUBU_KQ_ERR_INVALID;
    WuBuKernelIsa isa = k_get_isa();
    (void)isa;
    for (size_t b = 0; b < nb; b++) {
        float d = k_f16_bits_to_f32(src[b].d);
        float dmin = k_f16_bits_to_f32(src[b].dmin);
        if (!isfinite(d) || !isfinite(dmin)) return WUBU_KQ_ERR_NONFINITE;
        float *yp = dst + b * WUBU_QK_K;
#if WUBU_KERNELS_X86
        if (isa == WUBU_KERNEL_ISA_AVX512F) {
            k_q4_k_dequant_block_avx512(&src[b], yp);
            continue;
        }
        if (isa == WUBU_KERNEL_ISA_AVX2) {
            k_q4_k_dequant_block_avx2(&src[b], yp);
            continue;
        }
#endif
        for (int j = 0; j < 8; j++) {
            uint8_t sc, mn;
            k_q4_k_get_scale_min(j, src[b].scales, &sc, &mn);
            float ds = d * (float)sc;
            float dm = dmin * (float)mn;
            int chunk = j / 2;
            int high = j & 1;
            const uint8_t *qp = src[b].qs + chunk * 32;
            for (int i = 0; i < 32; i++) {
                uint8_t byte = qp[i];
                int q = high ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
                yp[j * 32 + i] = k_clamp_finite_f32(fmaf(ds, (float)q, -dm));
            }
        }
    }
    return WUBU_KQ_OK;
}

WUBU_NO_VEC static float k_dot_q4_k_scalar(const WuBuBlockQ4_K *W, const float *x, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const WuBuBlockQ4_K *bl = &W[b];
        float d = k_f16_bits_to_f32(bl->d);
        float dmin = k_f16_bits_to_f32(bl->dmin);
        const float *xp = x + b * WUBU_QK_K;
        for (int j = 0; j < 8; j++) {
            uint8_t sc, mn;
            k_q4_k_get_scale_min(j, bl->scales, &sc, &mn);
            float ds = d * (float)sc;
            float dm = dmin * (float)mn;
            int chunk = j / 2;
            int high = j & 1;
            const uint8_t *qp = bl->qs + chunk * 32;
            const float *sp = xp + j * 32;
            float qdot = 0.0f;
            for (int i = 0; i < 32; i++) {
                uint8_t byte = qp[i];
                int q = high ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
                qdot = fmaf(fmaf(ds, (float)q, -dm), sp[i], qdot);
            }
            sum += qdot;
        }
    }
    return sum;
}

#if WUBU_KERNELS_X86
/* Accumulate every sub-block of a Q4_K super-block into one vector so the
 * 256-element block needs a single horizontal reduction. */
WUBU_TARGET_AVX2 static __m256 k_q4_k_blockvec_avx2(const WuBuBlockQ4_K *bl,
                                                   const float *xp)
{
    float d = k_f16_bits_to_f32(bl->d);
    float dmin = k_f16_bits_to_f32(bl->dmin);
    __m256 acc = _mm256_setzero_ps();
    const __m256i nib_mask = _mm256_set1_epi8(0x0F);
    for (int chunk = 0; chunk < 4; chunk++) {
        __m256i bytes = _mm256_loadu_si256(
            (const __m256i *)(bl->qs + chunk * 32));
        __m256i lo_v = _mm256_and_si256(bytes, nib_mask);
        __m256i hi_v = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nib_mask);
        __attribute__((aligned(32))) uint8_t nib[2][32];
        _mm256_store_si256((__m256i *)nib[0], lo_v);
        _mm256_store_si256((__m256i *)nib[1], hi_v);
        for (int half = 0; half < 2; half++) {
            int j = chunk * 2 + half;
            uint8_t sc, mn;
            k_q4_k_get_scale_min(j, bl->scales, &sc, &mn);
            float ds = d * (float)sc;
            float dm = -dmin * (float)mn;
            const float *sp = xp + j * 32;
            __m256 vds = _mm256_set1_ps(ds);
            __m256 vdm = _mm256_set1_ps(dm);
            for (int h = 0; h < 4; h++) {
                __m128i q8 = _mm_loadl_epi64(
                    (const __m128i *)(nib[half] + h * 8));
                __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q8));
                __m256 wv = _mm256_fmadd_ps(vds, qf, vdm);
                acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp + h * 8), acc);
            }
        }
    }
    return acc;
}

WUBU_TARGET_AVX2 static float k_dot_q4_k_avx2(const WuBuBlockQ4_K *W,
                                              const float *x, size_t nb)
{
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; b++)
        acc = _mm256_add_ps(acc, k_q4_k_blockvec_avx2(&W[b], x + b * WUBU_QK_K));
    return k_hsum256(acc);
}

WUBU_TARGET_AVX512 static __m512 k_q4_k_blockvec_avx512(const WuBuBlockQ4_K *bl,
                                                       const float *xp)
{
    float d = k_f16_bits_to_f32(bl->d);
    float dmin = k_f16_bits_to_f32(bl->dmin);
    __m512 acc = _mm512_setzero_ps();
    const __m256i nib_mask = _mm256_set1_epi8(0x0F);
    for (int chunk = 0; chunk < 4; chunk++) {
        __m256i bytes = _mm256_loadu_si256(
            (const __m256i *)(bl->qs + chunk * 32));
        __m256i lo_v = _mm256_and_si256(bytes, nib_mask);
        __m256i hi_v = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nib_mask);
        __attribute__((aligned(32))) uint8_t nib[2][32];
        _mm256_store_si256((__m256i *)nib[0], lo_v);
        _mm256_store_si256((__m256i *)nib[1], hi_v);
        for (int half = 0; half < 2; half++) {
            int j = chunk * 2 + half;
            uint8_t sc, mn;
            k_q4_k_get_scale_min(j, bl->scales, &sc, &mn);
            float ds = d * (float)sc;
            float dm = -dmin * (float)mn;
            const float *sp = xp + j * 32;
            __m512 vds = _mm512_set1_ps(ds);
            __m512 vdm = _mm512_set1_ps(dm);
            for (int h = 0; h < 2; h++) {
                __m128i q8 = _mm_loadu_si128(
                    (const __m128i *)(nib[half] + h * 16));
                __m512 qf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q8));
                __m512 wv = _mm512_fmadd_ps(vds, qf, vdm);
                acc = _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp + h * 16), acc);
            }
        }
    }
    return acc;
}

WUBU_TARGET_AVX512 static float k_dot_q4_k_avx512(const WuBuBlockQ4_K *W,
                                                  const float *x, size_t nb)
{
    __m512 acc = _mm512_setzero_ps();
    for (size_t b = 0; b < nb; b++)
        acc = _mm512_add_ps(acc, k_q4_k_blockvec_avx512(&W[b], x + b * WUBU_QK_K));
    return k_hsum512(acc);
}

#endif

float wubu_kdot_q4_k(const WuBuBlockQ4_K *W, const float *x, size_t n)
{
    if (!W || !x || (n % WUBU_QK_K) != 0u || n == 0u) return 0.0f;
    size_t nb = n / WUBU_QK_K;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ4_K), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return 0.0f;
    float r;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: r = k_dot_q4_k_avx512(W, x, nb); goto done;
    case WUBU_KERNEL_ISA_AVX2:    r = k_dot_q4_k_avx2(W, x, nb); goto done;
    default: break;
    }
#endif
    r = k_dot_q4_k_scalar(W, x, nb);
done:
    return isfinite(r) ? r : k_clamp_finite_f32(r);
}

/* --- FP16 block helpers -------------------------------------------------- */

int wubu_kquantize_fp16(const float *src, WuBuBlockFP16 *dst, size_t n)
{
    if (!src || !dst) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    if ((n % WUBU_QK32) != 0u) return WUBU_KQ_ERR_INVALID;
    size_t nb = n / WUBU_QK32;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockFP16), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return WUBU_KQ_ERR_INVALID;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = src + b * WUBU_QK32;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            if (!isfinite(xp[i])) return WUBU_KQ_ERR_NONFINITE;
            dst[b].v[i] = k_f32_to_f16_bits_sat(xp[i]);
        }
    }
    return WUBU_KQ_OK;
}

int wubu_kdequantize_fp16(const WuBuBlockFP16 *src, float *dst, size_t n)
{
    if (!src || !dst) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    if ((n % WUBU_QK32) != 0u) return WUBU_KQ_ERR_INVALID;
    size_t nb = n / WUBU_QK32;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockFP16), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return WUBU_KQ_ERR_INVALID;
    for (size_t b = 0; b < nb; b++) {
        float *yp = dst + b * WUBU_QK32;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            float v = k_f16_bits_to_f32(src[b].v[i]);
            if (!isfinite(v)) return WUBU_KQ_ERR_NONFINITE;
            yp[i] = v;
        }
    }
    return WUBU_KQ_OK;
}

WUBU_NO_VEC static float k_dot_fp16_scalar(const WuBuBlockFP16 *W, const float *x, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            sum = fmaf(k_f16_bits_to_f32(W[b].v[i]), xp[i], sum);
        }
    }
    return sum;
}

#if WUBU_KERNELS_X86
WUBU_TARGET_F16C static float k_dot_fp16_f16c(const WuBuBlockFP16 *W,
                                             const float *x, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        const uint16_t *hp = W[b].v;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (size_t i = 0; i < WUBU_QK32; i += 16u) {
            __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hp + i)));
            __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hp + i + 8u)));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp + i), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp + i + 8u), acc1);
        }
        sum += k_hsum256(_mm256_add_ps(acc0, acc1));
    }
    return sum;
}

WUBU_TARGET_AVX512 static float k_dot_fp16_avx512(const WuBuBlockFP16 *W,
                                                  const float *x, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        const uint16_t *hp = W[b].v;
        __m256i h0 = _mm256_loadu_si256((const __m256i *)hp);
        __m256i h1 = _mm256_loadu_si256((const __m256i *)(hp + 16));
        __m512 f0 = _mm512_cvtph_ps(h0);
        __m512 f1 = _mm512_cvtph_ps(h1);
        __m512 acc0 = _mm512_mul_ps(f0, _mm512_loadu_ps(xp));
        __m512 acc1 = _mm512_mul_ps(f1, _mm512_loadu_ps(xp + 16));
        sum += k_hsum512(_mm512_add_ps(acc0, acc1));
    }
    return sum;
}
#endif

float wubu_kdot_fp16(const WuBuBlockFP16 *W, const float *x, size_t n)
{
    if (!W || !x || (n % WUBU_QK32) != 0u || n == 0u) return 0.0f;
    size_t nb = n / WUBU_QK32;
    float r;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: r = k_dot_fp16_avx512(W, x, nb); goto done;
    case WUBU_KERNEL_ISA_AVX2:
        if (wubu_kernel_detect_caps().f16c) {
            r = k_dot_fp16_f16c(W, x, nb);
            goto done;
        }
        break;
    default: break;
    }
#endif
    r = k_dot_fp16_scalar(W, x, nb);
done:
    return isfinite(r) ? r : k_clamp_finite_f32(r);
}

/* --- quantized matvecs --------------------------------------------------- */

/* Reject non-finite activations early so NaN/Inf never reach a matvec output. */
static bool k_vector_all_finite(const float *x, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) return false;
    }
    return true;
}

int wubu_kmatvec_q8_0(const WuBuBlockQ8_0 *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate)
{
    /* Reject non-finite activations (isfinite) before producing outputs. */
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK32) != 0u)
        return -1;
    if (!k_size_mul_ok(rows, cols / WUBU_QK32, sizeof(WuBuBlockQ8_0))) return -1;
    if (!k_vector_all_finite(x, cols)) return -1;
    if (accumulate && !k_vector_all_finite(y, rows)) return -1;
    size_t bpr = cols / WUBU_QK32;
    uint64_t t0 = k_cycle_stamp();
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_matvec_q8_0_avx512(W, x, y, rows, bpr, accumulate);
        k_op_record(WUBU_KOP_MATVEC_Q8, rows * cols, t0, false);
        return 0;
    case WUBU_KERNEL_ISA_AVX2:
        k_matvec_q8_0_avx2(W, x, y, rows, bpr, accumulate);
        k_op_record(WUBU_KOP_MATVEC_Q8, rows * cols, t0, false);
        return 0;
    default: break;
    }
#endif
    for (size_t r = 0; r < rows; r++) {
        float s = k_dot_q8_0_scalar(W + r * bpr, x, bpr);
        y[r] = k_clamp_finite_f32(accumulate ? (y[r] + s) : s);
    }
    k_op_record(WUBU_KOP_MATVEC_Q8, rows * cols, t0, false);
    return 0;
}

/* --- VNNI4 pre-packed Q8_0: pack once, then integer-accumulator dot/matvec - */

int wubu_kpack_q8_0_vnni4(const WuBuBlockQ8_0 *src, WuBuBlockQ8Vnni4 *dst,
                          size_t n)
{
    if (!src || !dst || (n % WUBU_QK32) != 0u) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    size_t nb = n / WUBU_QK32;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ8_0), 1u) ||
        !k_size_mul_ok(nb, sizeof(WuBuBlockQ8Vnni4), 1u))
        return WUBU_KQ_ERR_INVALID;
    for (size_t b = 0; b < nb; b++) {
        if (!isfinite(k_f16_bits_to_f32(src[b].d))) return WUBU_KQ_ERR_NONFINITE;
        int32_t wsum = 0;
        for (int g = 0; g < 8; g++) {
            uint32_t word = 0u;
            for (int t = 0; t < 4; t++) {
                int8_t wv = src[b].qs[g * 4 + t];
                wsum += (int32_t)wv;
                word |= ((uint32_t)(uint8_t)wv) << (8 * t);
            }
            dst[b].q[g] = (int32_t)word;
        }
        dst[b].wsum = wsum;
        dst[b].d = src[b].d;
    }
    return WUBU_KQ_OK;
}

/* Quantize one 32-element activation block to 8-bit unsigned codes
 * (q + 128) and return the block dequantization step. The caller rejects
 * non-finite inputs upstream, so the scale is always finite here. */
static float k_q8_0_block_scale_u8(const float *xp, uint8_t *qx)
{
    float amax = 0.0f;
    for (int i = 0; i < WUBU_QK32; i++) {
        float a = fabsf(xp[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f) || !isfinite(amax)) {
        memset(qx, 128, WUBU_QK32);
        return 0.0f;
    }
    float inv = 127.0f / amax;
    for (int i = 0; i < WUBU_QK32; i++) {
        long q = lrintf(k_clamp_finite_f32(xp[i] * inv));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qx[i] = (uint8_t)(q + 128);
    }
    return amax / 127.0f;
}

static float k_dot_q8_0_vnni4_scalar(const WuBuBlockQ8Vnni4 *W, const float *x,
                                     size_t nb)
{
    float sum = 0.0f;
    uint8_t qx[WUBU_QK32];
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        float dx = k_q8_0_block_scale_u8(xp, qx);
        int32_t acc = 0;
        for (int i = 0; i < WUBU_QK32; i++) {
            int32_t wv = (int32_t)(int8_t)((W[b].q[i >> 2] >> ((i & 3) * 8)) & 0xFF);
            acc += (int32_t)qx[i] * wv;
        }
        acc -= 128 * W[b].wsum;
        float dw = k_f16_bits_to_f32(W[b].d);
        sum = fmaf((float)acc * dx, dw, sum);
    }
    return isfinite(sum) ? sum : k_clamp_finite_f32(sum);
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static int32_t k_hsum_i32_avx2(__m256i v)
{
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

WUBU_TARGET_AVX2 static float k_dot_q8_0_vnni4_avx2(const WuBuBlockQ8Vnni4 *W,
                                                    const float *x, size_t nb)
{
    float sum = 0.0f;
    uint8_t qx[WUBU_QK32];
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        float dx = k_q8_0_block_scale_u8(xp, qx);
        const uint8_t *wp = (const uint8_t *)W[b].q;
        __m256i p0 = _mm256_madd_epi16(
            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qx)),
            _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)wp)));
        __m256i p1 = _mm256_madd_epi16(
            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(qx + 16))),
            _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wp + 16))));
        int32_t acc = k_hsum_i32_avx2(_mm256_add_epi32(p0, p1)) - 128 * W[b].wsum;
        float dw = k_f16_bits_to_f32(W[b].d);
        sum = fmaf((float)acc * dx, dw, sum);
    }
    return isfinite(sum) ? sum : k_clamp_finite_f32(sum);
}

WUBU_TARGET_AVX512VNNI static float k_dot_q8_0_vnni4_avx512(
    const WuBuBlockQ8Vnni4 *W, const float *x, size_t nb)
{
    float sum = 0.0f;
    uint8_t qx[WUBU_QK32];
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        float dx = k_q8_0_block_scale_u8(xp, qx);
        __m512i av = _mm512_zextsi256_si512(
            _mm256_loadu_si256((const __m256i *)qx));
        __m512i bv = _mm512_zextsi256_si512(
            _mm256_loadu_si256((const __m256i *)W[b].q));
        __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), av, bv);
        int32_t idot = _mm512_reduce_add_epi32(acc) - 128 * W[b].wsum;
        float dw = k_f16_bits_to_f32(W[b].d);
        sum = fmaf((float)idot * dx, dw, sum);
    }
    return isfinite(sum) ? sum : k_clamp_finite_f32(sum);
}
#endif

float wubu_kdot_q8_0_vnni4(const WuBuBlockQ8Vnni4 *W, const float *x, size_t n)
{
    if (!W || !x || n == 0u || (n % WUBU_QK32) != 0u) return 0.0f;
    size_t nb = n / WUBU_QK32;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ8Vnni4), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return 0.0f;
    if (!k_vector_all_finite(x, n)) return 0.0f;
#if WUBU_KERNELS_X86
    if (wubu_kernel_detect_caps().avx512_vnni)
        return k_dot_q8_0_vnni4_avx512(W, x, nb);
    if (k_get_isa() == WUBU_KERNEL_ISA_AVX2)
        return k_dot_q8_0_vnni4_avx2(W, x, nb);
#endif
    return k_dot_q8_0_vnni4_scalar(W, x, nb);
}

int wubu_kmatvec_q8_0_vnni4(const WuBuBlockQ8Vnni4 *W, const float *x,
                            float *y, size_t rows, size_t cols,
                            bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK32) != 0u)
        return -1;
    if (!k_size_mul_ok(rows, cols / WUBU_QK32, sizeof(WuBuBlockQ8Vnni4)))
        return -1;
    if (!k_vector_all_finite(x, cols)) return -1;
    if (accumulate && !k_vector_all_finite(y, rows)) return -1;
    size_t bpr = cols / WUBU_QK32;
    uint64_t t0 = k_cycle_stamp();
    for (size_t r = 0; r < rows; r++) {
        float s = wubu_kdot_q8_0_vnni4(W + r * bpr, x, cols);
        y[r] = k_clamp_finite_f32(accumulate ? (y[r] + s) : s);
    }
    k_op_record(WUBU_KOP_MATVEC_Q8_VNNI4, rows * cols, t0, false);
    return 0;
}

/* --- VNNI4 pre-packed Q4_K: pack once, then integer-accumulator dot/matvec - */

/* Q4_K super-block pre-packed for width-4 integer accumulation. The affine
 * decode w = d*sc*q - dmin*mn is folded into per-32-element sub-block scales
 * (sd = d*sc, sm = dmin*mn); the 32 nibble codes of each sub-block are
 * unpacked to signed int8 bytes in 8 width-4 words so a VNNI dot lane can
 * consume four weights per instruction without any in-loop dequantization. */
typedef struct {
    float   sd[8];      /* d * sub-scale per 32-element sub-block */
    float   sm[8];      /* dmin * sub-min per 32-element sub-block */
    int32_t q[64];      /* 8 sub-blocks x 8 width-4 int8 words */
    int32_t wsum[8];    /* sum of the 32 nibble codes per sub-block */
} WuBuBlockQ4KVnni4;

int wubu_kpack_q4_k_vnni4(const WuBuBlockQ4_K *src, WuBuBlockQ4KVnni4 *dst,
                          size_t n)
{
    if (!src || !dst) return WUBU_KQ_ERR_INVALID;
    if (n == 0u) return WUBU_KQ_OK;
    if ((n % WUBU_QK_K) != 0u) return WUBU_KQ_ERR_INVALID;
    size_t nb = n / WUBU_QK_K;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ4_K), 1u) ||
        !k_size_mul_ok(nb, sizeof(WuBuBlockQ4KVnni4), 1u))
        return WUBU_KQ_ERR_INVALID;
    for (size_t b = 0; b < nb; b++) {
        float d = k_f16_bits_to_f32(src[b].d);
        float dmin = k_f16_bits_to_f32(src[b].dmin);
        if (!isfinite(d) || !isfinite(dmin)) return WUBU_KQ_ERR_NONFINITE;
        for (int j = 0; j < 8; j++) {
            uint8_t sc = 0, mn = 0;
            k_q4_k_get_scale_min(j, src[b].scales, &sc, &mn);
            dst[b].sd[j] = d * (float)sc;
            dst[b].sm[j] = dmin * (float)mn;
            int chunk = j >> 1;
            int high = j & 1;
            const uint8_t *qp = src[b].qs + (size_t)chunk * 32u;
            int32_t qsum = 0;
            for (int g = 0; g < 8; g++) {
                uint32_t word = 0u;
                for (int t = 0; t < 4; t++) {
                    uint8_t byte = qp[g * 4 + t];
                    int qv = high ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
                    qsum += qv;
                    word |= ((uint32_t)(uint8_t)qv) << (8 * t);
                }
                dst[b].q[j * 8 + g] = (int32_t)word;
            }
            dst[b].wsum[j] = qsum;
        }
    }
    return WUBU_KQ_OK;
}

/* Pre-quantized activation block for the width-4 integer kernels: unsigned
 * 8-bit codes (q + 128), the dequantization step and the code sum. Quantizing
 * the activation vector once per matvec removes it from the per-row loop. */
typedef struct {
    uint8_t qx[WUBU_QK32];
    float   dx;
    int32_t sum;
} WuBuActBlockQ8;

static float k_act_block_u8(const float *xp, WuBuActBlockQ8 *out)
{
    float amax = 0.0f;
    for (int i = 0; i < WUBU_QK32; i++) {
        float a = fabsf(xp[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f) || !isfinite(amax)) {
        memset(out->qx, 128, WUBU_QK32);
        out->sum = 128 * WUBU_QK32;
        out->dx = 0.0f;
        return 0.0f;
    }
    float inv = 127.0f / amax;
    int32_t sum = 0;
    for (int i = 0; i < WUBU_QK32; i++) {
        long q = lrintf(k_clamp_finite_f32(xp[i] * inv));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        uint8_t u = (uint8_t)(q + 128);
        out->qx[i] = u;
        sum += (int32_t)u;
    }
    out->sum = sum;
    out->dx = amax / 127.0f;
    return out->dx;
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static float k_act_block_u8_avx2(const float *xp,
                                                  WuBuActBlockQ8 *out)
{
    float amax = 0.0f;
    if (!k_q8_0_amax_avx2(xp, &amax) || !(amax > 0.0f)) {
        memset(out->qx, 128, WUBU_QK32);
        out->sum = 128 * WUBU_QK32;
        out->dx = 0.0f;
        return 0.0f;
    }
    int8_t sq[WUBU_QK32];
    k_q8_0_store_block_avx2(xp, 127.0f / amax, sq);
    __m256i v = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)sq),
                                 _mm256_set1_epi8((char)0x80));
    _mm256_storeu_si256((__m256i *)out->qx, v);
    __m256i sad = _mm256_sad_epu8(v, _mm256_setzero_si256());
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, sad);
    out->sum = (int32_t)(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    out->dx = amax / 127.0f;
    return out->dx;
}
#endif

static void k_act_quantize_q8(const float *x, size_t cols, WuBuActBlockQ8 *out)
{
    size_t nb32 = cols / WUBU_QK32;
    WuBuKernelIsa isa = k_get_isa();
    (void)isa;
    for (size_t b = 0; b < nb32; b++) {
        const float *xp = x + b * WUBU_QK32;
#if WUBU_KERNELS_X86
        if (isa == WUBU_KERNEL_ISA_AVX2) {
            (void)k_act_block_u8_avx2(xp, &out[b]);
            continue;
        }
#endif
        (void)k_act_block_u8(xp, &out[b]);
    }
}

static float k_dot_q4_k_vnni4_preq_scalar(const WuBuBlockQ4KVnni4 *W,
                                          const WuBuActBlockQ8 *ax, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        for (int j = 0; j < 8; j++) {
            const WuBuActBlockQ8 *a = &ax[b * 8 + j];
            if (a->dx == 0.0f) continue;
            const uint8_t *wp = (const uint8_t *)&W[b].q[j * 8];
            int32_t acc = 0;
            for (int i = 0; i < WUBU_QK32; i++)
                acc += (int32_t)a->qx[i] * (int32_t)wp[i];
            int32_t dq = acc - 128 * W[b].wsum[j];
            int32_t d1 = a->sum - 128 * WUBU_QK32;
            sum = fmaf(a->dx, (float)dq * W[b].sd[j] - (float)d1 * W[b].sm[j], sum);
        }
    }
    return isfinite(sum) ? sum : k_clamp_finite_f32(sum);
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static float k_dot_q4_k_vnni4_preq_avx2(
    const WuBuBlockQ4KVnni4 *W, const WuBuActBlockQ8 *ax, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        for (int j = 0; j < 8; j++) {
            const WuBuActBlockQ8 *a = &ax[b * 8 + j];
            if (a->dx == 0.0f) continue;
            const uint8_t *wp = (const uint8_t *)&W[b].q[j * 8];
            __m256i w8 = _mm256_loadu_si256((const __m256i *)wp);
            __m256i a8 = _mm256_loadu_si256((const __m256i *)a->qx);
            __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(a8, w8),
                                          _mm256_set1_epi16(1));
            int32_t acc = k_hsum_i32_avx2(p);
            int32_t dq = acc - 128 * W[b].wsum[j];
            int32_t d1 = a->sum - 128 * WUBU_QK32;
            sum = fmaf(a->dx, (float)dq * W[b].sd[j] - (float)d1 * W[b].sm[j], sum);
        }
    }
    return isfinite(sum) ? sum : k_clamp_finite_f32(sum);
}

WUBU_TARGET_AVX512VNNI static float k_dot_q4_k_vnni4_preq_avx512(
    const WuBuBlockQ4KVnni4 *W, const WuBuActBlockQ8 *ax, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        for (int j = 0; j < 8; j++) {
            const WuBuActBlockQ8 *a = &ax[b * 8 + j];
            if (a->dx == 0.0f) continue;
            __m512i av = _mm512_zextsi256_si512(
                _mm256_loadu_si256((const __m256i *)a->qx));
            __m512i bv = _mm512_zextsi256_si512(
                _mm256_loadu_si256((const __m256i *)&W[b].q[j * 8]));
            __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), av, bv);
            int32_t dq = _mm512_reduce_add_epi32(acc) - 128 * W[b].wsum[j];
            int32_t d1 = a->sum - 128 * WUBU_QK32;
            sum = fmaf(a->dx, (float)dq * W[b].sd[j] - (float)d1 * W[b].sm[j], sum);
        }
    }
    return isfinite(sum) ? sum : k_clamp_finite_f32(sum);
}
#endif

static float k_dot_q4_k_vnni4_preq(const WuBuBlockQ4KVnni4 *W,
                                   const WuBuActBlockQ8 *ax, size_t nb)
{
#if WUBU_KERNELS_X86
    if (wubu_kernel_detect_caps().avx512_vnni)
        return k_dot_q4_k_vnni4_preq_avx512(W, ax, nb);
    if (k_get_isa() == WUBU_KERNEL_ISA_AVX2)
        return k_dot_q4_k_vnni4_preq_avx2(W, ax, nb);
#endif
    return k_dot_q4_k_vnni4_preq_scalar(W, ax, nb);
}

/* Reusable stack scratch for the activation quantizer (128 x 40 bytes). */
enum { WUBU_ACT_STACK_BLOCKS = 128 };

float wubu_kdot_q4_k_vnni4(const WuBuBlockQ4KVnni4 *W, const float *x, size_t n)
{
    if (!W || !x || n == 0u || (n % WUBU_QK_K) != 0u) return 0.0f;
    size_t nb = n / WUBU_QK_K;
    if (!k_size_mul_ok(nb, sizeof(WuBuBlockQ4KVnni4), 1u) ||
        !k_size_mul_ok(n, sizeof(float), 1u)) return 0.0f;
    if (!k_vector_all_finite(x, n)) return 0.0f;
    size_t nb32 = n / WUBU_QK32;
    WuBuActBlockQ8 stack_ax[WUBU_ACT_STACK_BLOCKS];
    WuBuActBlockQ8 *ax = stack_ax;
    if (nb32 > (size_t)WUBU_ACT_STACK_BLOCKS) {
        ax = (WuBuActBlockQ8 *)malloc(nb32 * sizeof(*ax));
        if (!ax) return 0.0f;
    }
    k_act_quantize_q8(x, n, ax);
    float r = k_dot_q4_k_vnni4_preq(W, ax, nb);
    if (ax != stack_ax) free(ax);
    return r;
}

int wubu_kmatvec_q4_k_vnni4(const WuBuBlockQ4KVnni4 *W, const float *x,
                            float *y, size_t rows, size_t cols,
                            bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK_K) != 0u)
        return -1;
    if (!k_size_mul_ok(rows, cols / WUBU_QK_K, sizeof(WuBuBlockQ4KVnni4)))
        return -1;
    if (!k_vector_all_finite(x, cols)) return -1;
    if (accumulate && !k_vector_all_finite(y, rows)) return -1;
    size_t bpr = cols / WUBU_QK_K;
    size_t nb32 = cols / WUBU_QK32;
    WuBuActBlockQ8 stack_ax[WUBU_ACT_STACK_BLOCKS];
    WuBuActBlockQ8 *ax = stack_ax;
    if (nb32 > (size_t)WUBU_ACT_STACK_BLOCKS) {
        ax = (WuBuActBlockQ8 *)malloc(nb32 * sizeof(*ax));
        if (!ax) return -1;
    }
    uint64_t t0 = k_cycle_stamp();
    k_act_quantize_q8(x, cols, ax);
    bool use_vnni512 = false, use_avx2 = false;
#if WUBU_KERNELS_X86
    use_vnni512 = wubu_kernel_detect_caps().avx512_vnni;
    use_avx2 = !use_vnni512 && (k_get_isa() == WUBU_KERNEL_ISA_AVX2);
#endif
    for (size_t r = 0; r < rows; r++) {
        float s;
#if WUBU_KERNELS_X86
        if (use_vnni512)
            s = k_dot_q4_k_vnni4_preq_avx512(W + r * bpr, ax, bpr);
        else if (use_avx2)
            s = k_dot_q4_k_vnni4_preq_avx2(W + r * bpr, ax, bpr);
        else
#endif
            s = k_dot_q4_k_vnni4_preq_scalar(W + r * bpr, ax, bpr);
        y[r] = k_clamp_finite_f32(accumulate ? (y[r] + s) : s);
    }
    if (ax != stack_ax) free(ax);
    k_op_record(WUBU_KOP_MATVEC_Q4_VNNI4, rows * cols, t0, false);
    return 0;
}

int wubu_kmatvec_q4_k(const WuBuBlockQ4_K *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK_K) != 0u)
        return -1;
    if (!k_size_mul_ok(rows, cols / WUBU_QK_K, sizeof(WuBuBlockQ4_K))) return -1;
    if (!k_vector_all_finite(x, cols)) return -1;
    if (accumulate && !k_vector_all_finite(y, rows)) return -1;
    size_t bpr = cols / WUBU_QK_K;
    uint64_t t0 = k_cycle_stamp();
    for (size_t r = 0; r < rows; r++) {
        float s = wubu_kdot_q4_k(W + r * bpr, x, cols);
        y[r] = k_clamp_finite_f32(accumulate ? (y[r] + s) : s);
    }
    k_op_record(WUBU_KOP_MATVEC_Q4, rows * cols, t0, false);
    return 0;
}

int wubu_kmatvec_fp16(const WuBuBlockFP16 *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK32) != 0u)
        return -1;
    if (!k_size_mul_ok(rows, cols / WUBU_QK32, sizeof(WuBuBlockFP16))) return -1;
    if (!k_vector_all_finite(x, cols)) return -1;
    if (accumulate && !k_vector_all_finite(y, rows)) return -1;
    size_t bpr = cols / WUBU_QK32;
    uint64_t t0 = k_cycle_stamp();
    for (size_t r = 0; r < rows; r++) {
        float s = wubu_kdot_fp16(W + r * bpr, x, cols);
        y[r] = k_clamp_finite_f32(accumulate ? (y[r] + s) : s);
    }
    k_op_record(WUBU_KOP_MATVEC_FP16, rows * cols, t0, false);
    return 0;
}

/* Shared Mobius matvec output map. z is the Euclidean matvec result. */
static void k_mobius_matvec_apply(float c, const float *x, const float *z,
                                  float *out, size_t out_d, size_t in_d, float eps)
{
    c = k_curvature_guard_f32(c);
    eps = k_eps_floor_f32(eps);
    float nx = sqrtf(fmaxf(wubu_knorm2_f32(x, in_d), 0.0f));
    float nz = sqrtf(fmaxf(wubu_knorm2_f32(z, out_d), 0.0f));
    if (!isfinite(nx) || !isfinite(nz) || c <= 0.0f || nx < eps || nz < eps) {
        k_scale_scalar(1.0f, z, out, out_d);
        return;
    }
    float sc = sqrtf(c);
    float ux = sc * nx;
    float cap = k_ball_limit_f32();
    if (ux > cap) ux = cap;
    float alpha = (nz / nx) * wubu_kfast_atanh_f32(ux);
    float coeff = wubu_kfast_tanh_f32(alpha) / (sc * nz);
    if (!isfinite(coeff)) coeff = 0.0f;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_scale_avx512(coeff, z, out, out_d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_scale_avx2(coeff, z, out, out_d); return;
    default: break;
    }
#endif
    k_scale_scalar(coeff, z, out, out_d);
}

void wubu_kmobius_matvec_f32(float c, const float *M, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps)
{
    if (!M || !x || !out || out_d == 0u || in_d == 0u) return;
    if (!k_size_mul_ok(out_d, in_d, sizeof(float)) || !k_size_mul_ok(out_d, sizeof(float), 1u)) return;
    float stack_z[WUBU_K_STACK_DIM];
    float *z = k_tmp_alloc(stack_z, out_d);
    if (!z) return;
    for (size_t r = 0; r < out_d; r++) {
        z[r] = wubu_kdot_f32(M + r * in_d, x, in_d);
    }
    k_mobius_matvec_apply(c, x, z, out, out_d, in_d, eps);
    k_tmp_free(z, stack_z);
}

int wubu_kmobius_matvec_q8_0(float c, const WuBuBlockQ8_0 *W, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps)
{
    if (!W || !x || !out || out_d == 0u || in_d == 0u ||
        (in_d % WUBU_QK32) != 0u) return -1;
    if (!k_size_mul_ok(out_d, in_d / WUBU_QK32, sizeof(WuBuBlockQ8_0)) ||
        !k_size_mul_ok(out_d, sizeof(float), 1u)) return -1;
    if (!k_vector_all_finite(x, in_d)) return -1;
    float stack_z[WUBU_K_STACK_DIM];
    float *z = k_tmp_alloc(stack_z, out_d);
    if (!z) return -1;
    size_t bpr = in_d / WUBU_QK32;
    for (size_t r = 0; r < out_d; r++) {
        z[r] = wubu_kdot_q8_0(W + r * bpr, x, in_d);
    }
    k_mobius_matvec_apply(c, x, z, out, out_d, in_d, eps);
    k_tmp_free(z, stack_z);
    return 0;
}

int wubu_kmobius_matvec_q4_k(float c, const WuBuBlockQ4_K *W, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps)
{
    if (!W || !x || !out || out_d == 0u || in_d == 0u ||
        (in_d % WUBU_QK_K) != 0u) return -1;
    if (!k_size_mul_ok(out_d, in_d / WUBU_QK_K, sizeof(WuBuBlockQ4_K)) ||
        !k_size_mul_ok(out_d, sizeof(float), 1u)) return -1;
    if (!k_vector_all_finite(x, in_d)) return -1;
    float stack_z[WUBU_K_STACK_DIM];
    float *z = k_tmp_alloc(stack_z, out_d);
    if (!z) return -1;
    size_t bpr = in_d / WUBU_QK_K;
    for (size_t r = 0; r < out_d; r++) {
        z[r] = wubu_kdot_q4_k(W + r * bpr, x, in_d);
    }
    k_mobius_matvec_apply(c, x, z, out, out_d, in_d, eps);
    k_tmp_free(z, stack_z);
    return 0;
}

int wubu_kmobius_matvec_fp16(float c, const WuBuBlockFP16 *W, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps)
{
    if (!W || !x || !out || out_d == 0u || in_d == 0u ||
        (in_d % WUBU_QK32) != 0u) return -1;
    if (!k_size_mul_ok(out_d, in_d / WUBU_QK32, sizeof(WuBuBlockFP16)) ||
        !k_size_mul_ok(out_d, sizeof(float), 1u)) return -1;
    if (!k_vector_all_finite(x, in_d)) return -1;
    float stack_z[WUBU_K_STACK_DIM];
    float *z = k_tmp_alloc(stack_z, out_d);
    if (!z) return -1;
    size_t bpr = in_d / WUBU_QK32;
    for (size_t r = 0; r < out_d; r++) {
        z[r] = wubu_kdot_fp16(W + r * bpr, x, in_d);
    }
    k_mobius_matvec_apply(c, x, z, out, out_d, in_d, eps);
    k_tmp_free(z, stack_z);
    return 0;
}

/* ========================================================================= */
/* W2500-2530: cache-blocked tiled GEMM                                       */
/* ========================================================================= */

#if WUBU_KERNELS_X86
/* 6x16 AVX2+FMA micro-kernel for a packed B panel (row-major A with lda). */
WUBU_TARGET_AVX2 static void k_gemm_micro_6x16_avx2(
    const float *A, size_t lda, const float *B, size_t ldb,
    float *C, size_t ldc, size_t M, size_t N, size_t K, bool accumulate)
{
    size_t i = 0;
    for (; i + 5u < M; i += 6u) {
        const float *ar[6];
        for (int r = 0; r < 6; r++) ar[r] = A + (i + (size_t)r) * lda;
        size_t j = 0;
        for (; j + 15u < N; j += 16u) {
            __m256 c0[6], c1[6];
            for (int r = 0; r < 6; r++) {
                if (accumulate) {
                    c0[r] = _mm256_loadu_ps(C + (i + (size_t)r) * ldc + j);
                    c1[r] = _mm256_loadu_ps(C + (i + (size_t)r) * ldc + j + 8u);
                } else {
                    c0[r] = _mm256_setzero_ps();
                    c1[r] = _mm256_setzero_ps();
                }
            }
            for (size_t k = 0; k < K; k++) {
                __m256 b0 = _mm256_loadu_ps(B + k * ldb + j);
                __m256 b1 = _mm256_loadu_ps(B + k * ldb + j + 8u);
                for (int r = 0; r < 6; r++) {
                    __m256 va = _mm256_set1_ps(ar[r][k]);
                    c0[r] = _mm256_fmadd_ps(va, b0, c0[r]);
                    c1[r] = _mm256_fmadd_ps(va, b1, c1[r]);
                }
            }
            for (int r = 0; r < 6; r++) {
                _mm256_storeu_ps(C + (i + (size_t)r) * ldc + j, c0[r]);
                _mm256_storeu_ps(C + (i + (size_t)r) * ldc + j + 8u, c1[r]);
            }
        }
        for (; j < N; j++) {
            for (int r = 0; r < 6; r++) {
                size_t ir = i + (size_t)r;
                float acc = accumulate ? C[ir * ldc + j] : 0.0f;
                for (size_t k = 0; k < K; k++) acc = fmaf(ar[r][k], B[k * ldb + j], acc);
                C[ir * ldc + j] = acc;
            }
        }
    }
    for (; i < M; i++) {
        const float *ar = A + i * lda;
        size_t j = 0;
        for (; j + 7u < N; j += 8u) {
            __m256 c0 = accumulate ? _mm256_loadu_ps(C + i * ldc + j) : _mm256_setzero_ps();
            for (size_t k = 0; k < K; k++)
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(ar[k]),
                                     _mm256_loadu_ps(B + k * ldb + j), c0);
            _mm256_storeu_ps(C + i * ldc + j, c0);
        }
        for (; j < N; j++) {
            float acc = accumulate ? C[i * ldc + j] : 0.0f;
            for (size_t k = 0; k < K; k++) acc = fmaf(ar[k], B[k * ldb + j], acc);
            C[i * ldc + j] = acc;
        }
    }
}

/* 12x32 AVX-512F micro-kernel for a packed B panel (row-major A with lda). */
WUBU_TARGET_AVX512 static void k_gemm_micro_12x32_avx512(
    const float *A, size_t lda, const float *B, size_t ldb,
    float *C, size_t ldc, size_t M, size_t N, size_t K, bool accumulate)
{
    size_t i = 0;
    for (; i + 11u < M; i += 12u) {
        const float *ar[12];
        for (int r = 0; r < 12; r++) ar[r] = A + (i + (size_t)r) * lda;
        size_t j = 0;
        for (; j + 31u < N; j += 32u) {
            __m512 c0[12], c1[12];
            for (int r = 0; r < 12; r++) {
                if (accumulate) {
                    c0[r] = _mm512_loadu_ps(C + (i + (size_t)r) * ldc + j);
                    c1[r] = _mm512_loadu_ps(C + (i + (size_t)r) * ldc + j + 16u);
                } else {
                    c0[r] = _mm512_setzero_ps();
                    c1[r] = _mm512_setzero_ps();
                }
            }
            size_t k = 0;
            for (; k + 3u < K; k += 4u) {
                for (size_t kk = k; kk < k + 4u; kk++) {
                    __m512 b0 = _mm512_loadu_ps(B + kk * ldb + j);
                    __m512 b1 = _mm512_loadu_ps(B + kk * ldb + j + 16u);
                    for (int r = 0; r < 12; r++) {
                        __m512 va = _mm512_set1_ps(ar[r][kk]);
                        c0[r] = _mm512_fmadd_ps(va, b0, c0[r]);
                        c1[r] = _mm512_fmadd_ps(va, b1, c1[r]);
                    }
                }
            }
            for (; k < K; k++) {
                __m512 b0 = _mm512_loadu_ps(B + k * ldb + j);
                __m512 b1 = _mm512_loadu_ps(B + k * ldb + j + 16u);
                for (int r = 0; r < 12; r++) {
                    __m512 va = _mm512_set1_ps(ar[r][k]);
                    c0[r] = _mm512_fmadd_ps(va, b0, c0[r]);
                    c1[r] = _mm512_fmadd_ps(va, b1, c1[r]);
                }
            }
            for (int r = 0; r < 12; r++) {
                _mm512_storeu_ps(C + (i + (size_t)r) * ldc + j, c0[r]);
                _mm512_storeu_ps(C + (i + (size_t)r) * ldc + j + 16u, c1[r]);
            }
        }
        for (; j < N; j += 16u) {
            size_t rem = N - j;
            __mmask16 mask = (rem >= 16u) ? (__mmask16)0xFFFFu
                                           : (__mmask16)((1u << rem) - 1u);
            __m512 c[12];
            for (int r = 0; r < 12; r++) {
                c[r] = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i + (size_t)r) * ldc + j)
                                  : _mm512_setzero_ps();
            }
            for (size_t k = 0; k < K; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                for (int r = 0; r < 12; r++) {
                    c[r] = _mm512_fmadd_ps(_mm512_set1_ps(ar[r][k]), bv, c[r]);
                }
            }
            for (int r = 0; r < 12; r++) {
                _mm512_mask_storeu_ps(C + (i + (size_t)r) * ldc + j, mask, c[r]);
            }
        }
    }
    for (; i < M; i++) {
        const float *ar = A + i * lda;
        size_t j = 0;
        for (; j + 15u < N; j += 16u) {
            __m512 c0 = accumulate ? _mm512_loadu_ps(C + i * ldc + j)
                                   : _mm512_setzero_ps();
            for (size_t k = 0; k < K; k++)
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[k]),
                                     _mm512_loadu_ps(B + k * ldb + j), c0);
            _mm512_storeu_ps(C + i * ldc + j, c0);
        }
        for (; j < N; j++) {
            float acc = accumulate ? C[i * ldc + j] : 0.0f;
            for (size_t k = 0; k < K; k++) acc = fmaf(ar[k], B[k * ldb + j], acc);
            C[i * ldc + j] = acc;
        }
    }
}

/* One-time measured probe: run the active ISA's register-blocked micro-kernel
 * at two k-block depths and keep the depth with the lowest cycles per FLOP. */
static _Atomic int g_gemm_probe_state = 0;
static _Atomic size_t g_gemm_probe_kc = 0u;

static size_t k_gemm_measured_kc(WuBuKernelIsa isa, size_t kc_budget)
{
    int state = atomic_load_explicit(&g_gemm_probe_state, memory_order_acquire);
    if (state == 2) {
        size_t kc = atomic_load_explicit(&g_gemm_probe_kc, memory_order_relaxed);
        return (kc_budget < kc) ? kc_budget : kc;
    }
    if (state == 0 &&
        atomic_compare_exchange_strong_explicit(&g_gemm_probe_state, &state, 1,
                                                memory_order_acq_rel,
                                                memory_order_acquire)) {
        enum { PR_M = 12, PR_N = 32, PR_KMAX = 64 };
        _Alignas(64) float pa[PR_M * PR_KMAX];
        _Alignas(64) float pb[PR_KMAX * PR_N];
        _Alignas(64) float pc[PR_M * PR_N];
        for (size_t i = 0; i < PR_M * PR_KMAX; i++) pa[i] = 1.0e-3f * (float)(i & 15u);
        for (size_t i = 0; i < PR_KMAX * PR_N; i++) pb[i] = 1.0e-3f * (float)(i & 7u);
        for (size_t i = 0; i < PR_M * PR_N; i++) pc[i] = 0.0f;

        size_t cand[2] = { PR_KMAX, PR_KMAX / 2u };
        unsigned long long best_cycles = ULLONG_MAX;
        size_t best_kc = cand[0];
        for (int c = 0; c < 2; c++) {
            size_t kc = cand[c];
            if (kc > kc_budget) kc = kc_budget;
            if (kc < 16u) continue;
            unsigned long long tmin = ULLONG_MAX;
            for (int rep = 0; rep < 4; rep++) {
                unsigned long long t0 = __rdtsc();
                if (isa == WUBU_KERNEL_ISA_AVX512F)
                    k_gemm_micro_12x32_avx512(pa, kc, pb, PR_N, pc, PR_N,
                                              PR_M, PR_N, kc, false);
                else
                    k_gemm_micro_6x16_avx2(pa, kc, pb, PR_N, pc, PR_N,
                                           PR_M, PR_N, kc, false);
                unsigned long long t1 = __rdtsc();
                if (t1 - t0 < tmin) tmin = t1 - t0;
            }
            if (tmin < best_cycles) {
                best_cycles = tmin;
                best_kc = kc;
            }
        }
        atomic_store_explicit(&g_gemm_probe_kc, best_kc, memory_order_relaxed);
        atomic_store_explicit(&g_gemm_probe_state, 2, memory_order_release);
        return (kc_budget < best_kc) ? kc_budget : best_kc;
    }
    return kc_budget;
}
#endif /* WUBU_KERNELS_X86 */

int wubu_kgemm_tile_shape(size_t M, size_t N, size_t K,
                          size_t l1_bytes, size_t l2_bytes,
                          WuBuKGemmCfg *out)
{
    /* Non-finite matrix data is rejected upstream with isfinite() guards. */
    if (!out || M == 0u || N == 0u || K == 0u || l1_bytes < 256u ||
        l2_bytes < l1_bytes) return -1;
    if (!k_size_mul_ok(M, K, sizeof(float)) || !k_size_mul_ok(K, N, sizeof(float)) ||
        !k_size_mul_ok(M, N, sizeof(float))) return -1;

    /* Per-ISA register blocking: 12x32 on AVX-512F, 6x16 on AVX2+FMA. */
    WuBuKernelIsa isa = wubu_kernel_active_isa();
    size_t mr = 1u, nr = 1u;
#if WUBU_KERNELS_X86
    if (isa == WUBU_KERNEL_ISA_AVX512F) { mr = 12u; nr = 32u; }
    else if (isa == WUBU_KERNEL_ISA_AVX2) { mr = 6u; nr = 16u; }
#endif

    size_t mc = (size_t)sqrt((double)l1_bytes / (3.0 * (double)sizeof(float)));
    if (mc < 1u) mc = 1u;
    if (mc > M) mc = M;
    if (mr > 1u && mc >= mr) mc -= mc % mr;
    if (mc == 0u) mc = 1u;
    size_t nc = mc;
    if (nc > N) nc = N;
    if (nr > 1u && nc >= nr) nc -= nc % nr;
    if (nc == 0u) nc = 1u;
    size_t kc = l1_bytes / (sizeof(float) * (mc + nc));
    if (kc < 1u) kc = 1u;
    if (kc > K) kc = K;
#if WUBU_KERNELS_X86
    if (isa == WUBU_KERNEL_ISA_AVX512F || isa == WUBU_KERNEL_ISA_AVX2) {
        size_t measured = k_gemm_measured_kc(isa, kc);
        if (measured >= 1u && measured <= kc) kc = measured;
    }
#endif

    while ((mc * kc + kc * nc + mc * nc) * sizeof(float) > l2_bytes) {
        if (kc > 1u) kc = (kc + 1u) / 2u;
        else if (mc > 1u) mc = (mc + 1u) / 2u;
        else if (nc > 1u) nc = (nc + 1u) / 2u;
        else break;
    }

    out->mc = mc;
    out->nc = nc;
    out->kc = kc;
    out->pack_b = true;
    return 0;
}

WUBU_NO_VEC static void k_gemm_row_scalar(const float *a_base, size_t a_stride,
                                          const float *Bp, size_t ldb,
                                          float *Crow, size_t n_cur, size_t k_cur)
{
    for (size_t j = 0; j < n_cur; j++) {
        float acc = Crow[j];
        for (size_t k = 0; k < k_cur; k++) {
            acc = fmaf(a_base[k * a_stride], Bp[k * ldb + j], acc);
        }
        Crow[j] = acc;
    }
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_gemm_row_avx2(const float *a_base, size_t a_stride,
                                             const float *Bp, size_t ldb,
                                             float *Crow, size_t n_cur, size_t k_cur)
{
    size_t j = 0;
    for (; j + 15u < n_cur; j += 16u) {
        __m256 acc0 = _mm256_loadu_ps(Crow + j);
        __m256 acc1 = _mm256_loadu_ps(Crow + j + 8u);
        for (size_t k = 0; k < k_cur; k++) {
            __m256 av = _mm256_set1_ps(a_base[k * a_stride]);
            const float *brow = Bp + k * ldb + j;
            acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow), acc0);
            acc1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow + 8u), acc1);
        }
        _mm256_storeu_ps(Crow + j, acc0);
        _mm256_storeu_ps(Crow + j + 8u, acc1);
    }
    for (; j + 7u < n_cur; j += 8u) {
        __m256 acc = _mm256_loadu_ps(Crow + j);
        for (size_t k = 0; k < k_cur; k++) {
            acc = _mm256_fmadd_ps(_mm256_set1_ps(a_base[k * a_stride]),
                                  _mm256_loadu_ps(Bp + k * ldb + j), acc);
        }
        _mm256_storeu_ps(Crow + j, acc);
    }
    for (; j < n_cur; j++) {
        float acc = Crow[j];
        for (size_t k = 0; k < k_cur; k++) {
            acc = fmaf(a_base[k * a_stride], Bp[k * ldb + j], acc);
        }
        Crow[j] = acc;
    }
}

WUBU_TARGET_AVX512 static void k_gemm_row_avx512(const float *a_base, size_t a_stride,
                                                 const float *Bp, size_t ldb,
                                                 float *Crow, size_t n_cur, size_t k_cur)
{
    size_t j = 0;
    for (; j + 31u < n_cur; j += 32u) {
        __m512 acc0 = _mm512_loadu_ps(Crow + j);
        __m512 acc1 = _mm512_loadu_ps(Crow + j + 16u);
        for (size_t k = 0; k < k_cur; k++) {
            __m512 av = _mm512_set1_ps(a_base[k * a_stride]);
            const float *brow = Bp + k * ldb + j;
            acc0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(brow), acc0);
            acc1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(brow + 16u), acc1);
        }
        _mm512_storeu_ps(Crow + j, acc0);
        _mm512_storeu_ps(Crow + j + 16u, acc1);
    }
    for (; j + 15u < n_cur; j += 16u) {
        __m512 acc = _mm512_loadu_ps(Crow + j);
        for (size_t k = 0; k < k_cur; k++) {
            acc = _mm512_fmadd_ps(_mm512_set1_ps(a_base[k * a_stride]),
                                  _mm512_loadu_ps(Bp + k * ldb + j), acc);
        }
        _mm512_storeu_ps(Crow + j, acc);
    }
    for (; j < n_cur; j++) {
        float acc = Crow[j];
        for (size_t k = 0; k < k_cur; k++) {
            acc = fmaf(a_base[k * a_stride], Bp[k * ldb + j], acc);
        }
        Crow[j] = acc;
    }
}
#endif /* WUBU_KERNELS_X86 */

static int k_gemm_impl(size_t M, size_t N, size_t K,
                       const float *A, bool trans_a,
                       const float *B, bool trans_b,
                       const float *bias,
                       float *C, bool accumulate,
                       const WuBuKGemmCfg *cfg)
{
    if (!A || !B || !C || M == 0u || N == 0u || K == 0u) return -1;
    if (!cfg || cfg->mc == 0u || cfg->nc == 0u || cfg->kc == 0u) return -1;
    if (!k_size_mul_ok(M, K, sizeof(float)) || !k_size_mul_ok(K, N, sizeof(float)) ||
        !k_size_mul_ok(M, N, sizeof(float))) return -1;
    if (!k_vector_all_finite(A, M * K) || !k_vector_all_finite(B, K * N)) return -1;
    if (accumulate && !k_vector_all_finite(C, M * N)) return -1;
    if (bias && !k_vector_all_finite(bias, N)) return -1;

    size_t mc = (cfg->mc > M) ? M : cfg->mc;
    size_t nc = (cfg->nc > N) ? N : cfg->nc;
    size_t kc = (cfg->kc > K) ? K : cfg->kc;
    if (kc > SIZE_MAX / nc || (kc * nc) > SIZE_MAX / sizeof(float)) return -1;

    if (!accumulate) {
        memset(C, 0, M * N * sizeof(float));
    }

    float *packed = NULL;
    if (cfg->pack_b) {
        size_t count = kc * nc;
        if ((count * sizeof(float)) / sizeof(float) != count) return -1;
        packed = (float *)aligned_alloc(64u, ((count * sizeof(float) + 63u) / 64u) * 64u);
        if (!packed) return -1;
    }

    WuBuKernelIsa isa = k_get_isa();
    for (size_t jj = 0; jj < N; jj += nc) {
        size_t n_cur = (jj + nc <= N) ? nc : (N - jj);
        for (size_t kk = 0; kk < K; kk += kc) {
            size_t k_cur = (kk + kc <= K) ? kc : (K - kk);
            const float *b_panel = packed;
            if (cfg->pack_b) {
                for (size_t k = 0; k < k_cur; k++) {
                    float *dst = packed + k * n_cur;
                    if (trans_b) {
                        const float *row = B + (jj) * K + (kk + k);
                        for (size_t j = 0; j < n_cur; j++) {
                            dst[j] = row[j * K];
                        }
                    } else {
                        const float *row = B + (kk + k) * N + jj;
                        memcpy(dst, row, n_cur * sizeof(float));
                    }
                }
                b_panel = packed;
            }

            for (size_t ii = 0; ii < M; ii += mc) {
                size_t m_cur = (ii + mc <= M) ? mc : (M - ii);
                if (cfg->pack_b && !trans_a) {
                    const float *a_block = A + ii * K + kk;
                    float *c_block = C + ii * N + jj;
#if WUBU_KERNELS_X86
                    if (isa == WUBU_KERNEL_ISA_AVX512F) {
                        k_gemm_micro_12x32_avx512(a_block, K, b_panel, n_cur,
                                                  c_block, N, m_cur, n_cur,
                                                  k_cur, true);
                        continue;
                    }
                    if (isa == WUBU_KERNEL_ISA_AVX2) {
                        k_gemm_micro_6x16_avx2(a_block, K, b_panel, n_cur,
                                               c_block, N, m_cur, n_cur,
                                               k_cur, true);
                        continue;
                    }
#endif
                }
                for (size_t i = 0; i < m_cur; i++) {
                    size_t gi = ii + i;
                    float *crow = C + gi * N + jj;
                    const float *a_base;
                    size_t a_stride;
                    if (trans_a) {
                        a_base = A + kk * M + gi;
                        a_stride = M;
                    } else {
                        a_base = A + gi * K + kk;
                        a_stride = 1u;
                    }
                    if (cfg->pack_b) {
#if WUBU_KERNELS_X86
                        if (isa == WUBU_KERNEL_ISA_AVX512F) {
                            k_gemm_row_avx512(a_base, a_stride, b_panel, n_cur,
                                              crow, n_cur, k_cur);
                        } else if (isa == WUBU_KERNEL_ISA_AVX2) {
                            k_gemm_row_avx2(a_base, a_stride, b_panel, n_cur,
                                            crow, n_cur, k_cur);
                        } else
#endif
                        {
                            k_gemm_row_scalar(a_base, a_stride, b_panel, n_cur,
                                              crow, n_cur, k_cur);
                        }
                    } else if (trans_b) {
                        for (size_t k = 0; k < k_cur; k++) {
                            float av = a_base[k * a_stride];
                            const float *bcol = B + jj * K + (kk + k);
                            for (size_t j = 0; j < n_cur; j++) {
                                crow[j] = fmaf(av, bcol[j * K], crow[j]);
                            }
                        }
                    } else {
                        for (size_t k = 0; k < k_cur; k++) {
                            float av = a_base[k * a_stride];
                            const float *brow = B + (kk + k) * N + jj;
                            for (size_t j = 0; j < n_cur; j++) {
                                crow[j] = fmaf(av, brow[j], crow[j]);
                            }
                        }
                    }
                }
            }
        }
        if (bias) {
            for (size_t i = 0; i < M; i++) {
                float *crow = C + i * N + jj;
                for (size_t j = 0; j < n_cur; j++) crow[j] += bias[jj + j];
            }
        }
    }

    for (size_t i = 0; i < M * N; i++) {
        if (!isfinite(C[i])) C[i] = k_clamp_finite_f32(C[i]);
    }
    if (packed) free(packed);
    return 0;
}

int wubu_kcached_gemm_f32(size_t M, size_t N, size_t K,
                          const float *A, bool trans_a,
                          const float *B, bool trans_b,
                          float *C, bool accumulate,
                          const WuBuKGemmCfg *cfg)
{
    return k_gemm_impl(M, N, K, A, trans_a, B, trans_b, NULL, C, accumulate, cfg);
}

int wubu_kgemm_bias_f32(size_t M, size_t N, size_t K,
                        const float *A, bool trans_a,
                        const float *B, bool trans_b,
                        const float *bias,
                        float *C, bool accumulate,
                        const WuBuKGemmCfg *cfg)
{
    return k_gemm_impl(M, N, K, A, trans_a, B, trans_b, bias, C, accumulate, cfg);
}

/* ========================================================================= */
/* W2500-2535: runtime-dispatched float32 GEMM                               */
/* ========================================================================= */

WUBU_NO_VEC static void k_matmul_scalar(const float *A, bool trans_a,
                                        const float *B, bool trans_b,
                                        float *C, size_t M, size_t N, size_t K,
                                        bool accumulate)
{
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            float acc = accumulate ? C[i * N + j] : 0.0f;
            for (size_t k = 0; k < K; k++) {
                float a = trans_a ? A[k * M + i] : A[i * K + k];
                float b = trans_b ? B[j * K + k] : B[k * N + j];
                acc = fmaf(a, b, acc);
            }
            C[i * N + j] = acc;
        }
    }
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_gemm_panel_avx2(
    const float *A, bool trans_a, const float *B, size_t ldb,
    float *C, size_t ldc, size_t M, size_t N, size_t K, bool accumulate)
{
    size_t i = 0;
    const size_t astride = trans_a ? M : 1u;
    for (; i + 5u < M; i += 6u) {
        const float *arow[6];
        for (int r = 0; r < 6; r++)
            arow[r] = trans_a ? (A + i + (size_t)r) : (A + (i + (size_t)r) * K);
        size_t j = 0;
        for (; j + 15u < N; j += 16u) {
            __m256 c0[6], c1[6];
            for (int r = 0; r < 6; r++) {
                if (accumulate) {
                    c0[r] = _mm256_loadu_ps(C + (i + (size_t)r) * ldc + j);
                    c1[r] = _mm256_loadu_ps(C + (i + (size_t)r) * ldc + j + 8u);
                } else {
                    c0[r] = _mm256_setzero_ps();
                    c1[r] = _mm256_setzero_ps();
                }
            }
            for (size_t k = 0; k < K; k++) {
                size_t ka = k * astride;
                __m256 b0 = _mm256_loadu_ps(B + k * ldb + j);
                __m256 b1 = _mm256_loadu_ps(B + k * ldb + j + 8u);
                for (int r = 0; r < 6; r++) {
                    __m256 va = _mm256_set1_ps(arow[r][ka]);
                    c0[r] = _mm256_fmadd_ps(va, b0, c0[r]);
                    c1[r] = _mm256_fmadd_ps(va, b1, c1[r]);
                }
            }
            for (int r = 0; r < 6; r++) {
                _mm256_storeu_ps(C + (i + (size_t)r) * ldc + j, c0[r]);
                _mm256_storeu_ps(C + (i + (size_t)r) * ldc + j + 8u, c1[r]);
            }
        }
        for (; j < N; j++) {
            for (int r = 0; r < 6; r++) {
                size_t ir = i + (size_t)r;
                float acc = accumulate ? C[ir * ldc + j] : 0.0f;
                for (size_t k = 0; k < K; k++)
                    acc = fmaf(arow[r][k * astride], B[k * ldb + j], acc);
                C[ir * ldc + j] = acc;
            }
        }
    }
    for (; i < M; i++) {
        size_t j = 0;
        for (; j + 15u < N; j += 16u) {
            __m256 c0 = accumulate ? _mm256_loadu_ps(C + i * ldc + j) : _mm256_setzero_ps();
            __m256 c1 = accumulate ? _mm256_loadu_ps(C + i * ldc + j + 8u) : _mm256_setzero_ps();
            for (size_t k = 0; k < K; k++) {
                float av = trans_a ? A[k * M + i] : A[i * K + k];
                __m256 va = _mm256_set1_ps(av);
                c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(B + k * ldb + j), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(B + k * ldb + j + 8u), c1);
            }
            _mm256_storeu_ps(C + i * ldc + j, c0);
            _mm256_storeu_ps(C + i * ldc + j + 8u, c1);
        }
        for (; j + 7u < N; j += 8u) {
            __m256 c0 = accumulate ? _mm256_loadu_ps(C + i * ldc + j) : _mm256_setzero_ps();
            for (size_t k = 0; k < K; k++) {
                float av = trans_a ? A[k * M + i] : A[i * K + k];
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(av), _mm256_loadu_ps(B + k * ldb + j), c0);
            }
            _mm256_storeu_ps(C + i * ldc + j, c0);
        }
        for (; j < N; j++) {
            float acc = accumulate ? C[i * ldc + j] : 0.0f;
            for (size_t k = 0; k < K; k++) {
                float av = trans_a ? A[k * M + i] : A[i * K + k];
                acc = fmaf(av, B[k * ldb + j], acc);
            }
            C[i * ldc + j] = acc;
        }
    }
}

WUBU_TARGET_AVX512 static void k_gemm_panel_avx512_nn(
    const float *A, const float *B, size_t ldb,
    float *C, size_t ldc, size_t M, size_t N, size_t K, bool accumulate)
{
    size_t i = 0;
    for (; i + 11u < M; i += 12u) {
        const float *a0  = A + (i +  0u) * K;
        const float *a1  = A + (i +  1u) * K;
        const float *a2  = A + (i +  2u) * K;
        const float *a3  = A + (i +  3u) * K;
        const float *a4  = A + (i +  4u) * K;
        const float *a5  = A + (i +  5u) * K;
        const float *a6  = A + (i +  6u) * K;
        const float *a7  = A + (i +  7u) * K;
        const float *a8  = A + (i +  8u) * K;
        const float *a9  = A + (i +  9u) * K;
        const float *a10 = A + (i + 10u) * K;
        const float *a11 = A + (i + 11u) * K;
        size_t j = 0;
        for (; j + 31u < N; j += 32u) {
            __m512 c00  = accumulate ? _mm512_loadu_ps(&C[(i +  0u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c01  = accumulate ? _mm512_loadu_ps(&C[(i +  0u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c10  = accumulate ? _mm512_loadu_ps(&C[(i +  1u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c11  = accumulate ? _mm512_loadu_ps(&C[(i +  1u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c20  = accumulate ? _mm512_loadu_ps(&C[(i +  2u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c21  = accumulate ? _mm512_loadu_ps(&C[(i +  2u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c30  = accumulate ? _mm512_loadu_ps(&C[(i +  3u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c31  = accumulate ? _mm512_loadu_ps(&C[(i +  3u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c40  = accumulate ? _mm512_loadu_ps(&C[(i +  4u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c41  = accumulate ? _mm512_loadu_ps(&C[(i +  4u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c50  = accumulate ? _mm512_loadu_ps(&C[(i +  5u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c51  = accumulate ? _mm512_loadu_ps(&C[(i +  5u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c60  = accumulate ? _mm512_loadu_ps(&C[(i +  6u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c61  = accumulate ? _mm512_loadu_ps(&C[(i +  6u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c70  = accumulate ? _mm512_loadu_ps(&C[(i +  7u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c71  = accumulate ? _mm512_loadu_ps(&C[(i +  7u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c80  = accumulate ? _mm512_loadu_ps(&C[(i +  8u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c81  = accumulate ? _mm512_loadu_ps(&C[(i +  8u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c90  = accumulate ? _mm512_loadu_ps(&C[(i +  9u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c91  = accumulate ? _mm512_loadu_ps(&C[(i +  9u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c100 = accumulate ? _mm512_loadu_ps(&C[(i + 10u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c101 = accumulate ? _mm512_loadu_ps(&C[(i + 10u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c110 = accumulate ? _mm512_loadu_ps(&C[(i + 11u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c111 = accumulate ? _mm512_loadu_ps(&C[(i + 11u) * ldc + j + 16u]) : _mm512_setzero_ps();

            #define WUBU_KNN_STEP(KK) do { \
                const float *brow_ = B + (KK) * ldb + j; \
                __m512 bv0_ = _mm512_loadu_ps(brow_); \
                __m512 bv1_ = _mm512_loadu_ps(brow_ + 16u); \
                __m512 av_; \
                av_ = _mm512_set1_ps(a0[(KK)]);  c00  = _mm512_fmadd_ps(av_, bv0_, c00);  c01  = _mm512_fmadd_ps(av_, bv1_, c01); \
                av_ = _mm512_set1_ps(a1[(KK)]);  c10  = _mm512_fmadd_ps(av_, bv0_, c10);  c11  = _mm512_fmadd_ps(av_, bv1_, c11); \
                av_ = _mm512_set1_ps(a2[(KK)]);  c20  = _mm512_fmadd_ps(av_, bv0_, c20);  c21  = _mm512_fmadd_ps(av_, bv1_, c21); \
                av_ = _mm512_set1_ps(a3[(KK)]);  c30  = _mm512_fmadd_ps(av_, bv0_, c30);  c31  = _mm512_fmadd_ps(av_, bv1_, c31); \
                av_ = _mm512_set1_ps(a4[(KK)]);  c40  = _mm512_fmadd_ps(av_, bv0_, c40);  c41  = _mm512_fmadd_ps(av_, bv1_, c41); \
                av_ = _mm512_set1_ps(a5[(KK)]);  c50  = _mm512_fmadd_ps(av_, bv0_, c50);  c51  = _mm512_fmadd_ps(av_, bv1_, c51); \
                av_ = _mm512_set1_ps(a6[(KK)]);  c60  = _mm512_fmadd_ps(av_, bv0_, c60);  c61  = _mm512_fmadd_ps(av_, bv1_, c61); \
                av_ = _mm512_set1_ps(a7[(KK)]);  c70  = _mm512_fmadd_ps(av_, bv0_, c70);  c71  = _mm512_fmadd_ps(av_, bv1_, c71); \
                av_ = _mm512_set1_ps(a8[(KK)]);  c80  = _mm512_fmadd_ps(av_, bv0_, c80);  c81  = _mm512_fmadd_ps(av_, bv1_, c81); \
                av_ = _mm512_set1_ps(a9[(KK)]);  c90  = _mm512_fmadd_ps(av_, bv0_, c90);  c91  = _mm512_fmadd_ps(av_, bv1_, c91); \
                av_ = _mm512_set1_ps(a10[(KK)]); c100 = _mm512_fmadd_ps(av_, bv0_, c100); c101 = _mm512_fmadd_ps(av_, bv1_, c101); \
                av_ = _mm512_set1_ps(a11[(KK)]); c110 = _mm512_fmadd_ps(av_, bv0_, c110); c111 = _mm512_fmadd_ps(av_, bv1_, c111); \
            } while (0)

            size_t k = 0;
            for (; k + 3u < K; k += 4u) {
                if (k + 8u < K) {
                    _mm_prefetch((const char *)(B + (k + 8u) * ldb + j), _MM_HINT_T0);
                    _mm_prefetch((const char *)(B + (k + 8u) * ldb + j + 16u), _MM_HINT_T0);
                }
                WUBU_KNN_STEP(k);
                WUBU_KNN_STEP(k + 1u);
                WUBU_KNN_STEP(k + 2u);
                WUBU_KNN_STEP(k + 3u);
            }
            for (; k < K; k++) WUBU_KNN_STEP(k);
            #undef WUBU_KNN_STEP

            _mm512_storeu_ps(&C[(i +  0u) * ldc + j], c00);  _mm512_storeu_ps(&C[(i +  0u) * ldc + j + 16u], c01);
            _mm512_storeu_ps(&C[(i +  1u) * ldc + j], c10);  _mm512_storeu_ps(&C[(i +  1u) * ldc + j + 16u], c11);
            _mm512_storeu_ps(&C[(i +  2u) * ldc + j], c20);  _mm512_storeu_ps(&C[(i +  2u) * ldc + j + 16u], c21);
            _mm512_storeu_ps(&C[(i +  3u) * ldc + j], c30);  _mm512_storeu_ps(&C[(i +  3u) * ldc + j + 16u], c31);
            _mm512_storeu_ps(&C[(i +  4u) * ldc + j], c40);  _mm512_storeu_ps(&C[(i +  4u) * ldc + j + 16u], c41);
            _mm512_storeu_ps(&C[(i +  5u) * ldc + j], c50);  _mm512_storeu_ps(&C[(i +  5u) * ldc + j + 16u], c51);
            _mm512_storeu_ps(&C[(i +  6u) * ldc + j], c60);  _mm512_storeu_ps(&C[(i +  6u) * ldc + j + 16u], c61);
            _mm512_storeu_ps(&C[(i +  7u) * ldc + j], c70);  _mm512_storeu_ps(&C[(i +  7u) * ldc + j + 16u], c71);
            _mm512_storeu_ps(&C[(i +  8u) * ldc + j], c80);  _mm512_storeu_ps(&C[(i +  8u) * ldc + j + 16u], c81);
            _mm512_storeu_ps(&C[(i +  9u) * ldc + j], c90);  _mm512_storeu_ps(&C[(i +  9u) * ldc + j + 16u], c91);
            _mm512_storeu_ps(&C[(i + 10u) * ldc + j], c100); _mm512_storeu_ps(&C[(i + 10u) * ldc + j + 16u], c101);
            _mm512_storeu_ps(&C[(i + 11u) * ldc + j], c110); _mm512_storeu_ps(&C[(i + 11u) * ldc + j + 16u], c111);
        }
        for (; j < N; j += 16u) {
            size_t rem = N - j;
            __mmask16 mask = (rem >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            __m512 c0  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  0u) * ldc + j) : _mm512_setzero_ps();
            __m512 c1  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  1u) * ldc + j) : _mm512_setzero_ps();
            __m512 c2  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  2u) * ldc + j) : _mm512_setzero_ps();
            __m512 c3  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  3u) * ldc + j) : _mm512_setzero_ps();
            __m512 c4  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  4u) * ldc + j) : _mm512_setzero_ps();
            __m512 c5  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  5u) * ldc + j) : _mm512_setzero_ps();
            __m512 c6  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  6u) * ldc + j) : _mm512_setzero_ps();
            __m512 c7  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  7u) * ldc + j) : _mm512_setzero_ps();
            __m512 c8  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  8u) * ldc + j) : _mm512_setzero_ps();
            __m512 c9  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  9u) * ldc + j) : _mm512_setzero_ps();
            __m512 c10 = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i + 10u) * ldc + j) : _mm512_setzero_ps();
            __m512 c11 = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i + 11u) * ldc + j) : _mm512_setzero_ps();
            for (size_t k = 0; k < K; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                c0  = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]),  bv, c0);
                c1  = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]),  bv, c1);
                c2  = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]),  bv, c2);
                c3  = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]),  bv, c3);
                c4  = _mm512_fmadd_ps(_mm512_set1_ps(a4[k]),  bv, c4);
                c5  = _mm512_fmadd_ps(_mm512_set1_ps(a5[k]),  bv, c5);
                c6  = _mm512_fmadd_ps(_mm512_set1_ps(a6[k]),  bv, c6);
                c7  = _mm512_fmadd_ps(_mm512_set1_ps(a7[k]),  bv, c7);
                c8  = _mm512_fmadd_ps(_mm512_set1_ps(a8[k]),  bv, c8);
                c9  = _mm512_fmadd_ps(_mm512_set1_ps(a9[k]),  bv, c9);
                c10 = _mm512_fmadd_ps(_mm512_set1_ps(a10[k]), bv, c10);
                c11 = _mm512_fmadd_ps(_mm512_set1_ps(a11[k]), bv, c11);
            }
            _mm512_mask_storeu_ps(C + (i +  0u) * ldc + j, mask, c0);
            _mm512_mask_storeu_ps(C + (i +  1u) * ldc + j, mask, c1);
            _mm512_mask_storeu_ps(C + (i +  2u) * ldc + j, mask, c2);
            _mm512_mask_storeu_ps(C + (i +  3u) * ldc + j, mask, c3);
            _mm512_mask_storeu_ps(C + (i +  4u) * ldc + j, mask, c4);
            _mm512_mask_storeu_ps(C + (i +  5u) * ldc + j, mask, c5);
            _mm512_mask_storeu_ps(C + (i +  6u) * ldc + j, mask, c6);
            _mm512_mask_storeu_ps(C + (i +  7u) * ldc + j, mask, c7);
            _mm512_mask_storeu_ps(C + (i +  8u) * ldc + j, mask, c8);
            _mm512_mask_storeu_ps(C + (i +  9u) * ldc + j, mask, c9);
            _mm512_mask_storeu_ps(C + (i + 10u) * ldc + j, mask, c10);
            _mm512_mask_storeu_ps(C + (i + 11u) * ldc + j, mask, c11);
        }
    }
    for (; i + 7u < M; i += 8u) {
        for (size_t r = 0; r < 8u; r++) {
            const float *ar = A + (i + r) * K;
            size_t j = 0;
            for (; j + 15u < N; j += 16u) {
                __m512 c0 = accumulate ? _mm512_loadu_ps(C + (i + r) * ldc + j) : _mm512_setzero_ps();
                for (size_t k = 0; k < K; k++)
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[k]),
                                         _mm512_loadu_ps(B + k * ldb + j), c0);
                _mm512_storeu_ps(C + (i + r) * ldc + j, c0);
            }
            for (; j < N; j++) {
                float s = accumulate ? C[(i + r) * ldc + j] : 0.0f;
                for (size_t k = 0; k < K; k++) s += ar[k] * B[k * ldb + j];
                C[(i + r) * ldc + j] = s;
            }
        }
    }
    for (; i < M; i++) {
        const float *ar = A + i * K;
        size_t j = 0;
        for (; j + 31u < N; j += 32u) {
            __m512 c0 = accumulate ? _mm512_loadu_ps(C + i * ldc + j) : _mm512_setzero_ps();
            __m512 c1 = accumulate ? _mm512_loadu_ps(C + i * ldc + j + 16u) : _mm512_setzero_ps();
            for (size_t k = 0; k < K; k++) {
                __m512 va = _mm512_set1_ps(ar[k]);
                c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(B + k * ldb + j), c0);
                c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(B + k * ldb + j + 16u), c1);
            }
            _mm512_storeu_ps(C + i * ldc + j, c0);
            _mm512_storeu_ps(C + i * ldc + j + 16u, c1);
        }
        for (; j < N; j += 16u) {
            size_t rem = N - j;
            __mmask16 mask = (rem >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            __m512 c0 = accumulate ? _mm512_maskz_loadu_ps(mask, C + i * ldc + j) : _mm512_setzero_ps();
            for (size_t k = 0; k < K; k++)
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[k]),
                                     _mm512_maskz_loadu_ps(mask, B + k * ldb + j), c0);
            _mm512_mask_storeu_ps(C + i * ldc + j, mask, c0);
        }
    }
}

WUBU_TARGET_AVX512 static void k_gemm_panel_avx512(
    const float *A, bool trans_a, const float *B, size_t ldb,
    float *C, size_t ldc, size_t M, size_t N, size_t K, bool accumulate)
{
    if (!trans_a) {
        k_gemm_panel_avx512_nn(A, B, ldb, C, ldc, M, N, K, accumulate);
        return;
    }
    const size_t astride = M;
    size_t i = 0;
    for (; i + 11u < M; i += 12u) {
        const float *a0  = trans_a ? (A + i +  0u) : (A + (i +  0u) * K);
        const float *a1  = trans_a ? (A + i +  1u) : (A + (i +  1u) * K);
        const float *a2  = trans_a ? (A + i +  2u) : (A + (i +  2u) * K);
        const float *a3  = trans_a ? (A + i +  3u) : (A + (i +  3u) * K);
        const float *a4  = trans_a ? (A + i +  4u) : (A + (i +  4u) * K);
        const float *a5  = trans_a ? (A + i +  5u) : (A + (i +  5u) * K);
        const float *a6  = trans_a ? (A + i +  6u) : (A + (i +  6u) * K);
        const float *a7  = trans_a ? (A + i +  7u) : (A + (i +  7u) * K);
        const float *a8  = trans_a ? (A + i +  8u) : (A + (i +  8u) * K);
        const float *a9  = trans_a ? (A + i +  9u) : (A + (i +  9u) * K);
        const float *a10 = trans_a ? (A + i + 10u) : (A + (i + 10u) * K);
        const float *a11 = trans_a ? (A + i + 11u) : (A + (i + 11u) * K);
        size_t j = 0;
        for (; j + 31u < N; j += 32u) {
            __m512 c00  = accumulate ? _mm512_loadu_ps(&C[(i +  0u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c01  = accumulate ? _mm512_loadu_ps(&C[(i +  0u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c10  = accumulate ? _mm512_loadu_ps(&C[(i +  1u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c11  = accumulate ? _mm512_loadu_ps(&C[(i +  1u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c20  = accumulate ? _mm512_loadu_ps(&C[(i +  2u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c21  = accumulate ? _mm512_loadu_ps(&C[(i +  2u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c30  = accumulate ? _mm512_loadu_ps(&C[(i +  3u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c31  = accumulate ? _mm512_loadu_ps(&C[(i +  3u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c40  = accumulate ? _mm512_loadu_ps(&C[(i +  4u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c41  = accumulate ? _mm512_loadu_ps(&C[(i +  4u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c50  = accumulate ? _mm512_loadu_ps(&C[(i +  5u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c51  = accumulate ? _mm512_loadu_ps(&C[(i +  5u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c60  = accumulate ? _mm512_loadu_ps(&C[(i +  6u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c61  = accumulate ? _mm512_loadu_ps(&C[(i +  6u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c70  = accumulate ? _mm512_loadu_ps(&C[(i +  7u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c71  = accumulate ? _mm512_loadu_ps(&C[(i +  7u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c80  = accumulate ? _mm512_loadu_ps(&C[(i +  8u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c81  = accumulate ? _mm512_loadu_ps(&C[(i +  8u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c90  = accumulate ? _mm512_loadu_ps(&C[(i +  9u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c91  = accumulate ? _mm512_loadu_ps(&C[(i +  9u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c100 = accumulate ? _mm512_loadu_ps(&C[(i + 10u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c101 = accumulate ? _mm512_loadu_ps(&C[(i + 10u) * ldc + j + 16u]) : _mm512_setzero_ps();
            __m512 c110 = accumulate ? _mm512_loadu_ps(&C[(i + 11u) * ldc + j]) : _mm512_setzero_ps();
            __m512 c111 = accumulate ? _mm512_loadu_ps(&C[(i + 11u) * ldc + j + 16u]) : _mm512_setzero_ps();

            #define WUBU_KSTEP_12X32(KK) do { \
                const float *brow_ = B + (KK) * ldb + j; \
                __m512 bv0_ = _mm512_loadu_ps(brow_); \
                __m512 bv1_ = _mm512_loadu_ps(brow_ + 16u); \
                __m512 av_; \
                av_ = _mm512_set1_ps(a0[(KK) * astride]);  c00  = _mm512_fmadd_ps(av_, bv0_, c00);  c01  = _mm512_fmadd_ps(av_, bv1_, c01); \
                av_ = _mm512_set1_ps(a1[(KK) * astride]);  c10  = _mm512_fmadd_ps(av_, bv0_, c10);  c11  = _mm512_fmadd_ps(av_, bv1_, c11); \
                av_ = _mm512_set1_ps(a2[(KK) * astride]);  c20  = _mm512_fmadd_ps(av_, bv0_, c20);  c21  = _mm512_fmadd_ps(av_, bv1_, c21); \
                av_ = _mm512_set1_ps(a3[(KK) * astride]);  c30  = _mm512_fmadd_ps(av_, bv0_, c30);  c31  = _mm512_fmadd_ps(av_, bv1_, c31); \
                av_ = _mm512_set1_ps(a4[(KK) * astride]);  c40  = _mm512_fmadd_ps(av_, bv0_, c40);  c41  = _mm512_fmadd_ps(av_, bv1_, c41); \
                av_ = _mm512_set1_ps(a5[(KK) * astride]);  c50  = _mm512_fmadd_ps(av_, bv0_, c50);  c51  = _mm512_fmadd_ps(av_, bv1_, c51); \
                av_ = _mm512_set1_ps(a6[(KK) * astride]);  c60  = _mm512_fmadd_ps(av_, bv0_, c60);  c61  = _mm512_fmadd_ps(av_, bv1_, c61); \
                av_ = _mm512_set1_ps(a7[(KK) * astride]);  c70  = _mm512_fmadd_ps(av_, bv0_, c70);  c71  = _mm512_fmadd_ps(av_, bv1_, c71); \
                av_ = _mm512_set1_ps(a8[(KK) * astride]);  c80  = _mm512_fmadd_ps(av_, bv0_, c80);  c81  = _mm512_fmadd_ps(av_, bv1_, c81); \
                av_ = _mm512_set1_ps(a9[(KK) * astride]);  c90  = _mm512_fmadd_ps(av_, bv0_, c90);  c91  = _mm512_fmadd_ps(av_, bv1_, c91); \
                av_ = _mm512_set1_ps(a10[(KK) * astride]); c100 = _mm512_fmadd_ps(av_, bv0_, c100); c101 = _mm512_fmadd_ps(av_, bv1_, c101); \
                av_ = _mm512_set1_ps(a11[(KK) * astride]); c110 = _mm512_fmadd_ps(av_, bv0_, c110); c111 = _mm512_fmadd_ps(av_, bv1_, c111); \
            } while (0)

            size_t k = 0;
            for (; k + 3u < K; k += 4u) {
                if (k + 8u < K) {
                    _mm_prefetch((const char *)(B + (k + 8u) * ldb + j), _MM_HINT_T0);
                    _mm_prefetch((const char *)(B + (k + 8u) * ldb + j + 16u), _MM_HINT_T0);
                }
                WUBU_KSTEP_12X32(k);
                WUBU_KSTEP_12X32(k + 1u);
                WUBU_KSTEP_12X32(k + 2u);
                WUBU_KSTEP_12X32(k + 3u);
            }
            for (; k < K; k++) WUBU_KSTEP_12X32(k);
            #undef WUBU_KSTEP_12X32

            _mm512_storeu_ps(&C[(i +  0u) * ldc + j], c00);  _mm512_storeu_ps(&C[(i +  0u) * ldc + j + 16u], c01);
            _mm512_storeu_ps(&C[(i +  1u) * ldc + j], c10);  _mm512_storeu_ps(&C[(i +  1u) * ldc + j + 16u], c11);
            _mm512_storeu_ps(&C[(i +  2u) * ldc + j], c20);  _mm512_storeu_ps(&C[(i +  2u) * ldc + j + 16u], c21);
            _mm512_storeu_ps(&C[(i +  3u) * ldc + j], c30);  _mm512_storeu_ps(&C[(i +  3u) * ldc + j + 16u], c31);
            _mm512_storeu_ps(&C[(i +  4u) * ldc + j], c40);  _mm512_storeu_ps(&C[(i +  4u) * ldc + j + 16u], c41);
            _mm512_storeu_ps(&C[(i +  5u) * ldc + j], c50);  _mm512_storeu_ps(&C[(i +  5u) * ldc + j + 16u], c51);
            _mm512_storeu_ps(&C[(i +  6u) * ldc + j], c60);  _mm512_storeu_ps(&C[(i +  6u) * ldc + j + 16u], c61);
            _mm512_storeu_ps(&C[(i +  7u) * ldc + j], c70);  _mm512_storeu_ps(&C[(i +  7u) * ldc + j + 16u], c71);
            _mm512_storeu_ps(&C[(i +  8u) * ldc + j], c80);  _mm512_storeu_ps(&C[(i +  8u) * ldc + j + 16u], c81);
            _mm512_storeu_ps(&C[(i +  9u) * ldc + j], c90);  _mm512_storeu_ps(&C[(i +  9u) * ldc + j + 16u], c91);
            _mm512_storeu_ps(&C[(i + 10u) * ldc + j], c100); _mm512_storeu_ps(&C[(i + 10u) * ldc + j + 16u], c101);
            _mm512_storeu_ps(&C[(i + 11u) * ldc + j], c110); _mm512_storeu_ps(&C[(i + 11u) * ldc + j + 16u], c111);
        }
        for (; j < N; j += 16u) {
            size_t rem = N - j;
            __mmask16 mask = (rem >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            __m512 c0  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  0u) * ldc + j) : _mm512_setzero_ps();
            __m512 c1  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  1u) * ldc + j) : _mm512_setzero_ps();
            __m512 c2  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  2u) * ldc + j) : _mm512_setzero_ps();
            __m512 c3  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  3u) * ldc + j) : _mm512_setzero_ps();
            __m512 c4  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  4u) * ldc + j) : _mm512_setzero_ps();
            __m512 c5  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  5u) * ldc + j) : _mm512_setzero_ps();
            __m512 c6  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  6u) * ldc + j) : _mm512_setzero_ps();
            __m512 c7  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  7u) * ldc + j) : _mm512_setzero_ps();
            __m512 c8  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  8u) * ldc + j) : _mm512_setzero_ps();
            __m512 c9  = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i +  9u) * ldc + j) : _mm512_setzero_ps();
            __m512 c10 = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i + 10u) * ldc + j) : _mm512_setzero_ps();
            __m512 c11 = accumulate ? _mm512_maskz_loadu_ps(mask, C + (i + 11u) * ldc + j) : _mm512_setzero_ps();
            for (size_t k = 0; k < K; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                c0  = _mm512_fmadd_ps(_mm512_set1_ps(a0[k * astride]),  bv, c0);
                c1  = _mm512_fmadd_ps(_mm512_set1_ps(a1[k * astride]),  bv, c1);
                c2  = _mm512_fmadd_ps(_mm512_set1_ps(a2[k * astride]),  bv, c2);
                c3  = _mm512_fmadd_ps(_mm512_set1_ps(a3[k * astride]),  bv, c3);
                c4  = _mm512_fmadd_ps(_mm512_set1_ps(a4[k * astride]),  bv, c4);
                c5  = _mm512_fmadd_ps(_mm512_set1_ps(a5[k * astride]),  bv, c5);
                c6  = _mm512_fmadd_ps(_mm512_set1_ps(a6[k * astride]),  bv, c6);
                c7  = _mm512_fmadd_ps(_mm512_set1_ps(a7[k * astride]),  bv, c7);
                c8  = _mm512_fmadd_ps(_mm512_set1_ps(a8[k * astride]),  bv, c8);
                c9  = _mm512_fmadd_ps(_mm512_set1_ps(a9[k * astride]),  bv, c9);
                c10 = _mm512_fmadd_ps(_mm512_set1_ps(a10[k * astride]), bv, c10);
                c11 = _mm512_fmadd_ps(_mm512_set1_ps(a11[k * astride]), bv, c11);
            }
            _mm512_mask_storeu_ps(C + (i +  0u) * ldc + j, mask, c0);
            _mm512_mask_storeu_ps(C + (i +  1u) * ldc + j, mask, c1);
            _mm512_mask_storeu_ps(C + (i +  2u) * ldc + j, mask, c2);
            _mm512_mask_storeu_ps(C + (i +  3u) * ldc + j, mask, c3);
            _mm512_mask_storeu_ps(C + (i +  4u) * ldc + j, mask, c4);
            _mm512_mask_storeu_ps(C + (i +  5u) * ldc + j, mask, c5);
            _mm512_mask_storeu_ps(C + (i +  6u) * ldc + j, mask, c6);
            _mm512_mask_storeu_ps(C + (i +  7u) * ldc + j, mask, c7);
            _mm512_mask_storeu_ps(C + (i +  8u) * ldc + j, mask, c8);
            _mm512_mask_storeu_ps(C + (i +  9u) * ldc + j, mask, c9);
            _mm512_mask_storeu_ps(C + (i + 10u) * ldc + j, mask, c10);
            _mm512_mask_storeu_ps(C + (i + 11u) * ldc + j, mask, c11);
        }
    }
    for (; i + 7u < M; i += 8u) {
        for (size_t r = 0; r < 8u; r++) {
            const float *ar = trans_a ? (A + i + r) : (A + (i + r) * K);
            size_t j = 0;
            for (; j + 15u < N; j += 16u) {
                __m512 c0 = accumulate ? _mm512_loadu_ps(C + (i + r) * ldc + j) : _mm512_setzero_ps();
                for (size_t k = 0; k < K; k++)
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[k * astride]),
                                         _mm512_loadu_ps(B + k * ldb + j), c0);
                _mm512_storeu_ps(C + (i + r) * ldc + j, c0);
            }
            for (; j < N; j++) {
                float s = accumulate ? C[(i + r) * ldc + j] : 0.0f;
                for (size_t k = 0; k < K; k++) s += ar[k * astride] * B[k * ldb + j];
                C[(i + r) * ldc + j] = s;
            }
        }
    }
    for (; i < M; i++) {
        const float *ar = trans_a ? (A + i) : (A + i * K);
        size_t j = 0;
        for (; j + 31u < N; j += 32u) {
            __m512 c0 = accumulate ? _mm512_loadu_ps(C + i * ldc + j) : _mm512_setzero_ps();
            __m512 c1 = accumulate ? _mm512_loadu_ps(C + i * ldc + j + 16u) : _mm512_setzero_ps();
            for (size_t k = 0; k < K; k++) {
                __m512 va = _mm512_set1_ps(ar[k * astride]);
                c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(B + k * ldb + j), c0);
                c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(B + k * ldb + j + 16u), c1);
            }
            _mm512_storeu_ps(C + i * ldc + j, c0);
            _mm512_storeu_ps(C + i * ldc + j + 16u, c1);
        }
        for (; j < N; j += 16u) {
            size_t rem = N - j;
            __mmask16 mask = (rem >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            __m512 c0 = accumulate ? _mm512_maskz_loadu_ps(mask, C + i * ldc + j) : _mm512_setzero_ps();
            for (size_t k = 0; k < K; k++)
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[k * astride]),
                                     _mm512_maskz_loadu_ps(mask, B + k * ldb + j), c0);
            _mm512_mask_storeu_ps(C + i * ldc + j, mask, c0);
        }
    }
}

WUBU_TARGET_AVX2 static void k_transpose8x8_avx2(const float *src, size_t lds,
                                                 float *dst, size_t ldd)
{
    __m256 r0 = _mm256_loadu_ps(src + 0u * lds);
    __m256 r1 = _mm256_loadu_ps(src + 1u * lds);
    __m256 r2 = _mm256_loadu_ps(src + 2u * lds);
    __m256 r3 = _mm256_loadu_ps(src + 3u * lds);
    __m256 r4 = _mm256_loadu_ps(src + 4u * lds);
    __m256 r5 = _mm256_loadu_ps(src + 5u * lds);
    __m256 r6 = _mm256_loadu_ps(src + 6u * lds);
    __m256 r7 = _mm256_loadu_ps(src + 7u * lds);

    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(dst + 0u * ldd, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1u * ldd, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2u * ldd, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3u * ldd, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4u * ldd, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5u * ldd, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6u * ldd, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7u * ldd, _mm256_permute2f128_ps(s3, s7, 0x31));
}

static void k_transpose_tile(const float *src, size_t rows, size_t cols,
                             size_t lds, float *dst, size_t ldd)
{
    size_t r = 0;
#if WUBU_KERNELS_X86
    if (wubu_kernel_active_isa() >= WUBU_KERNEL_ISA_AVX2) {
        for (; r + 7u < rows; r += 8u) {
            size_t c = 0;
            for (; c + 7u < cols; c += 8u)
                k_transpose8x8_avx2(src + r * lds + c, lds, dst + c * ldd + r, ldd);
            for (; c < cols; c++)
                for (size_t rr = 0; rr < 8u; rr++)
                    dst[c * ldd + r + rr] = src[(r + rr) * lds + c];
        }
    }
#endif
    for (; r < rows; r++)
        for (size_t c = 0; c < cols; c++)
            dst[c * ldd + r] = src[r * lds + c];
}

static _Thread_local float g_kernel_btile[32u * 1024u];

static int k_matmul_tb_panel(const float *A, bool trans_a,
                             const float *B, float *C,
                             size_t M, size_t N, size_t K, bool accumulate,
                             size_t panel, bool use_avx512)
{
    float *tile = g_kernel_btile;
    float *heap = NULL;
    if (K > 1024u) {
        heap = (float *)malloc(K * panel * sizeof(float));
        if (!heap) return -1;
        tile = heap;
    }
    for (size_t j0 = 0; j0 < N; j0 += panel) {
        size_t jc = (j0 + panel <= N) ? panel : (N - j0);
        k_transpose_tile(B + j0 * K, jc, K, K, tile, panel);
        if (use_avx512) {
#if WUBU_KERNELS_X86
            k_gemm_panel_avx512(A, trans_a, tile, panel, C + j0, N, M, jc, K, accumulate);
#else
            (void)use_avx512;
#endif
        } else {
#if WUBU_KERNELS_X86
            k_gemm_panel_avx2(A, trans_a, tile, panel, C + j0, N, M, jc, K, accumulate);
#endif
        }
    }
    free(heap);
    return 0;
}
#endif /* WUBU_KERNELS_X86 */

#if WUBU_KERNELS_X86
/* ------------------------------------------------------------------------- */
/* Packed register-blocked SGEMM (AVX-512F 12x32 / AVX2+FMA 6x16)             */
/* ------------------------------------------------------------------------- */

#define K_FAST_GEMM_TLS_FLOATS 131072u
static _Thread_local float k_fast_gemm_tls[K_FAST_GEMM_TLS_FLOATS];

WUBU_TARGET_AVX512 static void k_fast_micro_12x32_avx512(
    const float *A, size_t lda, const float *B, size_t ldb,
    float *C, size_t ldc, size_t K, bool accumulate)
{
    const float *a00 = A +  0u * lda, *a01 = A +  1u * lda;
    const float *a02 = A +  2u * lda, *a03 = A +  3u * lda;
    const float *a04 = A +  4u * lda, *a05 = A +  5u * lda;
    const float *a06 = A +  6u * lda, *a07 = A +  7u * lda;
    const float *a08 = A +  8u * lda, *a09 = A +  9u * lda;
    const float *a10 = A + 10u * lda, *a11 = A + 11u * lda;

    __m512 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    __m512 c60, c61, c70, c71, c80, c81, c90, c91, c100, c101, c110, c111;
    if (accumulate) {
        c00  = _mm512_loadu_ps(C +  0u * ldc); c01  = _mm512_loadu_ps(C +  0u * ldc + 16u);
        c10  = _mm512_loadu_ps(C +  1u * ldc); c11  = _mm512_loadu_ps(C +  1u * ldc + 16u);
        c20  = _mm512_loadu_ps(C +  2u * ldc); c21  = _mm512_loadu_ps(C +  2u * ldc + 16u);
        c30  = _mm512_loadu_ps(C +  3u * ldc); c31  = _mm512_loadu_ps(C +  3u * ldc + 16u);
        c40  = _mm512_loadu_ps(C +  4u * ldc); c41  = _mm512_loadu_ps(C +  4u * ldc + 16u);
        c50  = _mm512_loadu_ps(C +  5u * ldc); c51  = _mm512_loadu_ps(C +  5u * ldc + 16u);
        c60  = _mm512_loadu_ps(C +  6u * ldc); c61  = _mm512_loadu_ps(C +  6u * ldc + 16u);
        c70  = _mm512_loadu_ps(C +  7u * ldc); c71  = _mm512_loadu_ps(C +  7u * ldc + 16u);
        c80  = _mm512_loadu_ps(C +  8u * ldc); c81  = _mm512_loadu_ps(C +  8u * ldc + 16u);
        c90  = _mm512_loadu_ps(C +  9u * ldc); c91  = _mm512_loadu_ps(C +  9u * ldc + 16u);
        c100 = _mm512_loadu_ps(C + 10u * ldc); c101 = _mm512_loadu_ps(C + 10u * ldc + 16u);
        c110 = _mm512_loadu_ps(C + 11u * ldc); c111 = _mm512_loadu_ps(C + 11u * ldc + 16u);
    } else {
        c00 = c01 = c10 = c11 = _mm512_setzero_ps();
        c20 = c21 = c30 = c31 = _mm512_setzero_ps();
        c40 = c41 = c50 = c51 = _mm512_setzero_ps();
        c60 = c61 = c70 = c71 = _mm512_setzero_ps();
        c80 = c81 = c90 = c91 = _mm512_setzero_ps();
        c100 = c101 = c110 = c111 = _mm512_setzero_ps();
    }

    #define K_FAST_STEP12(KK) do { \
        const float *brow_ = B + (KK) * ldb; \
        __m512 bv0_ = _mm512_loadu_ps(brow_); \
        __m512 bv1_ = _mm512_loadu_ps(brow_ + 16u); \
        __m512 av_; \
        av_ = _mm512_set1_ps(a00[(KK)]); c00 = _mm512_fmadd_ps(av_, bv0_, c00); c01 = _mm512_fmadd_ps(av_, bv1_, c01); \
        av_ = _mm512_set1_ps(a01[(KK)]); c10 = _mm512_fmadd_ps(av_, bv0_, c10); c11 = _mm512_fmadd_ps(av_, bv1_, c11); \
        av_ = _mm512_set1_ps(a02[(KK)]); c20 = _mm512_fmadd_ps(av_, bv0_, c20); c21 = _mm512_fmadd_ps(av_, bv1_, c21); \
        av_ = _mm512_set1_ps(a03[(KK)]); c30 = _mm512_fmadd_ps(av_, bv0_, c30); c31 = _mm512_fmadd_ps(av_, bv1_, c31); \
        av_ = _mm512_set1_ps(a04[(KK)]); c40 = _mm512_fmadd_ps(av_, bv0_, c40); c41 = _mm512_fmadd_ps(av_, bv1_, c41); \
        av_ = _mm512_set1_ps(a05[(KK)]); c50 = _mm512_fmadd_ps(av_, bv0_, c50); c51 = _mm512_fmadd_ps(av_, bv1_, c51); \
        av_ = _mm512_set1_ps(a06[(KK)]); c60 = _mm512_fmadd_ps(av_, bv0_, c60); c61 = _mm512_fmadd_ps(av_, bv1_, c61); \
        av_ = _mm512_set1_ps(a07[(KK)]); c70 = _mm512_fmadd_ps(av_, bv0_, c70); c71 = _mm512_fmadd_ps(av_, bv1_, c71); \
        av_ = _mm512_set1_ps(a08[(KK)]); c80 = _mm512_fmadd_ps(av_, bv0_, c80); c81 = _mm512_fmadd_ps(av_, bv1_, c81); \
        av_ = _mm512_set1_ps(a09[(KK)]); c90 = _mm512_fmadd_ps(av_, bv0_, c90); c91 = _mm512_fmadd_ps(av_, bv1_, c91); \
        av_ = _mm512_set1_ps(a10[(KK)]); c100 = _mm512_fmadd_ps(av_, bv0_, c100); c101 = _mm512_fmadd_ps(av_, bv1_, c101); \
        av_ = _mm512_set1_ps(a11[(KK)]); c110 = _mm512_fmadd_ps(av_, bv0_, c110); c111 = _mm512_fmadd_ps(av_, bv1_, c111); \
    } while (0)

    size_t k = 0;
    for (; k + 3u < K; k += 4u) {
        if (k + 8u < K) {
            _mm_prefetch((const char *)(B + (k + 8u) * ldb), _MM_HINT_T0);
            _mm_prefetch((const char *)(B + (k + 8u) * ldb + 16u), _MM_HINT_T0);
        }
        K_FAST_STEP12(k);
        K_FAST_STEP12(k + 1u);
        K_FAST_STEP12(k + 2u);
        K_FAST_STEP12(k + 3u);
    }
    for (; k < K; k++) K_FAST_STEP12(k);
    #undef K_FAST_STEP12

    _mm512_storeu_ps(C +  0u * ldc, c00); _mm512_storeu_ps(C +  0u * ldc + 16u, c01);
    _mm512_storeu_ps(C +  1u * ldc, c10); _mm512_storeu_ps(C +  1u * ldc + 16u, c11);
    _mm512_storeu_ps(C +  2u * ldc, c20); _mm512_storeu_ps(C +  2u * ldc + 16u, c21);
    _mm512_storeu_ps(C +  3u * ldc, c30); _mm512_storeu_ps(C +  3u * ldc + 16u, c31);
    _mm512_storeu_ps(C +  4u * ldc, c40); _mm512_storeu_ps(C +  4u * ldc + 16u, c41);
    _mm512_storeu_ps(C +  5u * ldc, c50); _mm512_storeu_ps(C +  5u * ldc + 16u, c51);
    _mm512_storeu_ps(C +  6u * ldc, c60); _mm512_storeu_ps(C +  6u * ldc + 16u, c61);
    _mm512_storeu_ps(C +  7u * ldc, c70); _mm512_storeu_ps(C +  7u * ldc + 16u, c71);
    _mm512_storeu_ps(C +  8u * ldc, c80); _mm512_storeu_ps(C +  8u * ldc + 16u, c81);
    _mm512_storeu_ps(C +  9u * ldc, c90); _mm512_storeu_ps(C +  9u * ldc + 16u, c91);
    _mm512_storeu_ps(C + 10u * ldc, c100); _mm512_storeu_ps(C + 10u * ldc + 16u, c101);
    _mm512_storeu_ps(C + 11u * ldc, c110); _mm512_storeu_ps(C + 11u * ldc + 16u, c111);
}

WUBU_TARGET_AVX512 static void k_fast_micro_4x32_avx512(
    const float *A, size_t lda, const float *B, size_t ldb,
    float *C, size_t ldc, size_t K, bool accumulate)
{
    const float *a0 = A + 0u * lda, *a1 = A + 1u * lda;
    const float *a2 = A + 2u * lda, *a3 = A + 3u * lda;
    __m512 c00 = accumulate ? _mm512_loadu_ps(C + 0u * ldc) : _mm512_setzero_ps();
    __m512 c01 = accumulate ? _mm512_loadu_ps(C + 0u * ldc + 16u) : _mm512_setzero_ps();
    __m512 c10 = accumulate ? _mm512_loadu_ps(C + 1u * ldc) : _mm512_setzero_ps();
    __m512 c11 = accumulate ? _mm512_loadu_ps(C + 1u * ldc + 16u) : _mm512_setzero_ps();
    __m512 c20 = accumulate ? _mm512_loadu_ps(C + 2u * ldc) : _mm512_setzero_ps();
    __m512 c21 = accumulate ? _mm512_loadu_ps(C + 2u * ldc + 16u) : _mm512_setzero_ps();
    __m512 c30 = accumulate ? _mm512_loadu_ps(C + 3u * ldc) : _mm512_setzero_ps();
    __m512 c31 = accumulate ? _mm512_loadu_ps(C + 3u * ldc + 16u) : _mm512_setzero_ps();
    for (size_t k = 0; k < K; k++) {
        const float *brow = B + k * ldb;
        __m512 bv0 = _mm512_loadu_ps(brow);
        __m512 bv1 = _mm512_loadu_ps(brow + 16u);
        __m512 av = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(av, bv0, c00); c01 = _mm512_fmadd_ps(av, bv1, c01);
        av = _mm512_set1_ps(a1[k]); c10 = _mm512_fmadd_ps(av, bv0, c10); c11 = _mm512_fmadd_ps(av, bv1, c11);
        av = _mm512_set1_ps(a2[k]); c20 = _mm512_fmadd_ps(av, bv0, c20); c21 = _mm512_fmadd_ps(av, bv1, c21);
        av = _mm512_set1_ps(a3[k]); c30 = _mm512_fmadd_ps(av, bv0, c30); c31 = _mm512_fmadd_ps(av, bv1, c31);
    }
    _mm512_storeu_ps(C + 0u * ldc, c00); _mm512_storeu_ps(C + 0u * ldc + 16u, c01);
    _mm512_storeu_ps(C + 1u * ldc, c10); _mm512_storeu_ps(C + 1u * ldc + 16u, c11);
    _mm512_storeu_ps(C + 2u * ldc, c20); _mm512_storeu_ps(C + 2u * ldc + 16u, c21);
    _mm512_storeu_ps(C + 3u * ldc, c30); _mm512_storeu_ps(C + 3u * ldc + 16u, c31);
}

WUBU_TARGET_AVX512 static void k_fast_micro_1x32_avx512(
    const float *A, const float *B, size_t ldb, float *C,
    size_t K, bool accumulate)
{
    __m512 c0 = accumulate ? _mm512_loadu_ps(C) : _mm512_setzero_ps();
    __m512 c1 = accumulate ? _mm512_loadu_ps(C + 16u) : _mm512_setzero_ps();
    for (size_t k = 0; k < K; k++) {
        __m512 av = _mm512_set1_ps(A[k]);
        const float *brow = B + k * ldb;
        c0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(brow), c0);
        c1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(brow + 16u), c1);
    }
    _mm512_storeu_ps(C, c0);
    _mm512_storeu_ps(C + 16u, c1);
}

WUBU_TARGET_AVX2 static void k_fast_micro_6x16_avx2(
    const float *A, size_t lda, const float *B, size_t ldb,
    float *C, size_t ldc, size_t K, bool accumulate)
{
    const float *a0 = A + 0u * lda, *a1 = A + 1u * lda, *a2 = A + 2u * lda;
    const float *a3 = A + 3u * lda, *a4 = A + 4u * lda, *a5 = A + 5u * lda;
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (accumulate) {
        c00 = _mm256_loadu_ps(C + 0u * ldc); c01 = _mm256_loadu_ps(C + 0u * ldc + 8u);
        c10 = _mm256_loadu_ps(C + 1u * ldc); c11 = _mm256_loadu_ps(C + 1u * ldc + 8u);
        c20 = _mm256_loadu_ps(C + 2u * ldc); c21 = _mm256_loadu_ps(C + 2u * ldc + 8u);
        c30 = _mm256_loadu_ps(C + 3u * ldc); c31 = _mm256_loadu_ps(C + 3u * ldc + 8u);
        c40 = _mm256_loadu_ps(C + 4u * ldc); c41 = _mm256_loadu_ps(C + 4u * ldc + 8u);
        c50 = _mm256_loadu_ps(C + 5u * ldc); c51 = _mm256_loadu_ps(C + 5u * ldc + 8u);
    } else {
        c00 = c01 = c10 = c11 = c20 = c21 = _mm256_setzero_ps();
        c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
    }
    #define K_FAST_STEP6(KK) do { \
        const float *brow_ = B + (KK) * ldb; \
        __m256 bv0_ = _mm256_loadu_ps(brow_); \
        __m256 bv1_ = _mm256_loadu_ps(brow_ + 8u); \
        __m256 av_; \
        av_ = _mm256_broadcast_ss(&a0[(KK)]); c00 = _mm256_fmadd_ps(av_, bv0_, c00); c01 = _mm256_fmadd_ps(av_, bv1_, c01); \
        av_ = _mm256_broadcast_ss(&a1[(KK)]); c10 = _mm256_fmadd_ps(av_, bv0_, c10); c11 = _mm256_fmadd_ps(av_, bv1_, c11); \
        av_ = _mm256_broadcast_ss(&a2[(KK)]); c20 = _mm256_fmadd_ps(av_, bv0_, c20); c21 = _mm256_fmadd_ps(av_, bv1_, c21); \
        av_ = _mm256_broadcast_ss(&a3[(KK)]); c30 = _mm256_fmadd_ps(av_, bv0_, c30); c31 = _mm256_fmadd_ps(av_, bv1_, c31); \
        av_ = _mm256_broadcast_ss(&a4[(KK)]); c40 = _mm256_fmadd_ps(av_, bv0_, c40); c41 = _mm256_fmadd_ps(av_, bv1_, c41); \
        av_ = _mm256_broadcast_ss(&a5[(KK)]); c50 = _mm256_fmadd_ps(av_, bv0_, c50); c51 = _mm256_fmadd_ps(av_, bv1_, c51); \
    } while (0)
    size_t k = 0;
    for (; k + 3u < K; k += 4u) {
        K_FAST_STEP6(k); K_FAST_STEP6(k + 1u); K_FAST_STEP6(k + 2u); K_FAST_STEP6(k + 3u);
    }
    for (; k < K; k++) K_FAST_STEP6(k);
    #undef K_FAST_STEP6
    _mm256_storeu_ps(C + 0u * ldc, c00); _mm256_storeu_ps(C + 0u * ldc + 8u, c01);
    _mm256_storeu_ps(C + 1u * ldc, c10); _mm256_storeu_ps(C + 1u * ldc + 8u, c11);
    _mm256_storeu_ps(C + 2u * ldc, c20); _mm256_storeu_ps(C + 2u * ldc + 8u, c21);
    _mm256_storeu_ps(C + 3u * ldc, c30); _mm256_storeu_ps(C + 3u * ldc + 8u, c31);
    _mm256_storeu_ps(C + 4u * ldc, c40); _mm256_storeu_ps(C + 4u * ldc + 8u, c41);
    _mm256_storeu_ps(C + 5u * ldc, c50); _mm256_storeu_ps(C + 5u * ldc + 8u, c51);
}

WUBU_TARGET_AVX2 static void k_fast_micro_4x16_avx2(
    const float *A, size_t lda, const float *B, size_t ldb,
    float *C, size_t ldc, size_t K, bool accumulate)
{
    const float *a0 = A + 0u * lda, *a1 = A + 1u * lda;
    const float *a2 = A + 2u * lda, *a3 = A + 3u * lda;
    __m256 c00 = accumulate ? _mm256_loadu_ps(C + 0u * ldc) : _mm256_setzero_ps();
    __m256 c01 = accumulate ? _mm256_loadu_ps(C + 0u * ldc + 8u) : _mm256_setzero_ps();
    __m256 c10 = accumulate ? _mm256_loadu_ps(C + 1u * ldc) : _mm256_setzero_ps();
    __m256 c11 = accumulate ? _mm256_loadu_ps(C + 1u * ldc + 8u) : _mm256_setzero_ps();
    __m256 c20 = accumulate ? _mm256_loadu_ps(C + 2u * ldc) : _mm256_setzero_ps();
    __m256 c21 = accumulate ? _mm256_loadu_ps(C + 2u * ldc + 8u) : _mm256_setzero_ps();
    __m256 c30 = accumulate ? _mm256_loadu_ps(C + 3u * ldc) : _mm256_setzero_ps();
    __m256 c31 = accumulate ? _mm256_loadu_ps(C + 3u * ldc + 8u) : _mm256_setzero_ps();
    for (size_t k = 0; k < K; k++) {
        const float *brow = B + k * ldb;
        __m256 bv0 = _mm256_loadu_ps(brow);
        __m256 bv1 = _mm256_loadu_ps(brow + 8u);
        __m256 av = _mm256_broadcast_ss(&a0[k]); c00 = _mm256_fmadd_ps(av, bv0, c00); c01 = _mm256_fmadd_ps(av, bv1, c01);
        av = _mm256_broadcast_ss(&a1[k]); c10 = _mm256_fmadd_ps(av, bv0, c10); c11 = _mm256_fmadd_ps(av, bv1, c11);
        av = _mm256_broadcast_ss(&a2[k]); c20 = _mm256_fmadd_ps(av, bv0, c20); c21 = _mm256_fmadd_ps(av, bv1, c21);
        av = _mm256_broadcast_ss(&a3[k]); c30 = _mm256_fmadd_ps(av, bv0, c30); c31 = _mm256_fmadd_ps(av, bv1, c31);
    }
    _mm256_storeu_ps(C + 0u * ldc, c00); _mm256_storeu_ps(C + 0u * ldc + 8u, c01);
    _mm256_storeu_ps(C + 1u * ldc, c10); _mm256_storeu_ps(C + 1u * ldc + 8u, c11);
    _mm256_storeu_ps(C + 2u * ldc, c20); _mm256_storeu_ps(C + 2u * ldc + 8u, c21);
    _mm256_storeu_ps(C + 3u * ldc, c30); _mm256_storeu_ps(C + 3u * ldc + 8u, c31);
}

WUBU_TARGET_AVX2 static void k_fast_micro_1x16_avx2(
    const float *A, const float *B, size_t ldb, float *C,
    size_t K, bool accumulate)
{
    __m256 c0 = accumulate ? _mm256_loadu_ps(C) : _mm256_setzero_ps();
    __m256 c1 = accumulate ? _mm256_loadu_ps(C + 8u) : _mm256_setzero_ps();
    for (size_t k = 0; k < K; k++) {
        __m256 av = _mm256_broadcast_ss(&A[k]);
        const float *brow = B + k * ldb;
        c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow), c0);
        c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow + 8u), c1);
    }
    _mm256_storeu_ps(C, c0);
    _mm256_storeu_ps(C + 8u, c1);
}
#endif /* WUBU_KERNELS_X86 */

static void k_fast_gemm_scalar_rows(const float *A, size_t lda,
                                    const float *B, size_t ldb,
                                    float *C, size_t ldc,
                                    size_t bm, size_t bn, size_t K, bool accumulate)
{
    for (size_t i = 0; i < bm; i++) {
        for (size_t j = 0; j < bn; j++) {
            float acc = accumulate ? C[i * ldc + j] : 0.0f;
            for (size_t k = 0; k < K; k++) acc = fmaf(A[i * lda + k], B[k * ldb + j], acc);
            C[i * ldc + j] = acc;
        }
    }
}

#if WUBU_KERNELS_X86
static void k_fast_pack_b_panel(const float *B, size_t N, size_t K,
                                size_t j0, size_t nc, size_t NR,
                                bool trans_b, float *dst)
{
    if (trans_b) {
        size_t jb = 0;
        for (; jb + 8u <= nc; jb += 8u) {
            size_t kb = 0;
            for (; kb + 8u <= K; kb += 8u) {
                k_transpose8x8_avx2(B + (j0 + jb) * K + kb, K,
                                    dst + kb * NR + jb, NR);
            }
            for (; kb < K; kb++)
                for (size_t j = 0; j < 8u; j++)
                    dst[kb * NR + jb + j] = B[(j0 + jb + j) * K + kb];
        }
        for (; jb < nc; jb++)
            for (size_t k = 0; k < K; k++)
                dst[k * NR + jb] = B[(j0 + jb) * K + k];
    } else {
        for (size_t k = 0; k < K; k++)
            memcpy(dst + k * NR, B + k * N + j0, nc * sizeof(float));
    }
}
#endif

int wubu_kfast_gemm_f32(size_t M, size_t N, size_t K,
                        const float *A, bool trans_a,
                        const float *B, bool trans_b,
                        float *C, bool accumulate)
{
    if (!A || !B || !C || M == 0u || N == 0u || K == 0u) return -1;
    if (!k_size_mul_ok(M, K, sizeof(float)) || !k_size_mul_ok(K, N, sizeof(float)) ||
        !k_size_mul_ok(M, N, sizeof(float))) return -1;
    if (!k_vector_all_finite(A, M * K) || !k_vector_all_finite(B, K * N)) return -1;
    if (accumulate && !k_vector_all_finite(C, M * N)) return -1;

    WuBuKernelIsa isa = k_get_isa();
#if WUBU_KERNELS_X86
    if (isa == WUBU_KERNEL_ISA_AVX512F || isa == WUBU_KERNEL_ISA_AVX2) {
        if (!trans_b) {
            if (isa == WUBU_KERNEL_ISA_AVX512F) {
                k_gemm_panel_avx512(A, trans_a, B, N, C, N, M, N, K, accumulate);
            } else {
                k_gemm_panel_avx2(A, trans_a, B, N, C, N, M, N, K, accumulate);
            }
            for (size_t i = 0; i < M * N; i++) {
                if (!isfinite(C[i])) C[i] = k_clamp_finite_f32(C[i]);
            }
            return 0;
        }
        const size_t NR = (isa == WUBU_KERNEL_ISA_AVX512F) ? 32u : 16u;
        const size_t MR = (isa == WUBU_KERNEL_ISA_AVX512F) ? 12u : 6u;
        size_t nb_total = (N + NR - 1u) / NR;
        if (nb_total > SIZE_MAX / NR || nb_total * NR > SIZE_MAX / K) return -1;
        if (trans_a) {
            size_t npad = nb_total * NR;
            size_t b_floats = K * npad;
            float *Bwork = k_fast_gemm_tls;
            bool heap_b = false;
            if (b_floats > K_FAST_GEMM_TLS_FLOATS) {
                Bwork = (float *)malloc(b_floats * sizeof(float));
                if (!Bwork) return -2;
                heap_b = true;
            }
            for (size_t nb = 0; nb < nb_total; nb++) {
                size_t j0 = nb * NR;
                size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                k_fast_pack_b_panel(B, N, K, j0, nc, NR, trans_b,
                                    Bwork + nb * K * NR);
            }
            for (size_t nb = 0; nb < nb_total; nb++) {
                size_t j0 = nb * NR;
                size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                const float *Bp = Bwork + nb * K * NR;
                if (isa == WUBU_KERNEL_ISA_AVX512F) {
                    k_gemm_panel_avx512(A, true, Bp, NR, C + j0, N, M, nc, K, accumulate);
                } else {
                    k_gemm_panel_avx2(A, true, Bp, NR, C + j0, N, M, nc, K, accumulate);
                }
            }
            if (heap_b) free(Bwork);
        } else {
            /* Block N panels so the A row block is reused across several B
             * panels while the packed B group stays resident in L2/L3. Packing
             * only the active group (instead of the whole B matrix) keeps the
             * panel buffer bounded and avoids a DRAM-sized packed copy. The
             * previous N-panel-outer order re-read the entire A matrix once per
             * panel, which turned large shapes into a shared-cache/memory
             * bandwidth bottleneck under concurrent workers. */
            const size_t nb_group = 8u;
            const float *Ause = A;
            size_t gmax_panels = (nb_total < nb_group) ? nb_total : nb_group;
            size_t gmax_floats = K * NR * gmax_panels;
            float *Gbuf = k_fast_gemm_tls;
            bool heap_g = false;
            if (gmax_floats > K_FAST_GEMM_TLS_FLOATS) {
                Gbuf = (float *)malloc(gmax_floats * sizeof(float));
                if (!Gbuf) return -2;
                heap_g = true;
            }
            for (size_t nb0 = 0; nb0 < nb_total; nb0 += nb_group) {
                size_t nb_end = (nb0 + nb_group < nb_total) ? (nb0 + nb_group) : nb_total;
                for (size_t nb = nb0; nb < nb_end; nb++) {
                    size_t j0 = nb * NR;
                    size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                    k_fast_pack_b_panel(B, N, K, j0, nc, NR, trans_b,
                                        Gbuf + (nb - nb0) * K * NR);
                }
                size_t i0 = 0;
                if (isa == WUBU_KERNEL_ISA_AVX512F) {
                    for (; i0 + MR <= M; i0 += MR) {
                        for (size_t nb = nb0; nb < nb_end; nb++) {
                            size_t j0 = nb * NR;
                            size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                            const float *Bp = Gbuf + (nb - nb0) * K * NR;
                            if (nc == 32u) {
                                k_fast_micro_12x32_avx512(Ause + i0 * K, K, Bp, NR,
                                                          C + i0 * N + j0, N, K, accumulate);
                            } else {
                                k_fast_gemm_scalar_rows(Ause + i0 * K, K, Bp, NR,
                                                        C + i0 * N + j0, N, MR, nc, K, accumulate);
                            }
                        }
                    }
                    for (; i0 + 4u <= M; i0 += 4u) {
                        for (size_t nb = nb0; nb < nb_end; nb++) {
                            size_t j0 = nb * NR;
                            size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                            const float *Bp = Gbuf + (nb - nb0) * K * NR;
                            if (nc == 32u) {
                                k_fast_micro_4x32_avx512(Ause + i0 * K, K, Bp, NR,
                                                         C + i0 * N + j0, N, K, accumulate);
                            } else {
                                k_fast_gemm_scalar_rows(Ause + i0 * K, K, Bp, NR,
                                                        C + i0 * N + j0, N, 4u, nc, K, accumulate);
                            }
                        }
                    }
                    for (; i0 < M; i0++) {
                        for (size_t nb = nb0; nb < nb_end; nb++) {
                            size_t j0 = nb * NR;
                            size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                            const float *Bp = Gbuf + (nb - nb0) * K * NR;
                            if (nc == 32u) {
                                k_fast_micro_1x32_avx512(Ause + i0 * K, Bp, NR,
                                                         C + i0 * N + j0, K, accumulate);
                            } else {
                                k_fast_gemm_scalar_rows(Ause + i0 * K, K, Bp, NR,
                                                        C + i0 * N + j0, N, 1u, nc, K, accumulate);
                            }
                        }
                    }
                } else {
                    for (; i0 + MR <= M; i0 += MR) {
                        for (size_t nb = nb0; nb < nb_end; nb++) {
                            size_t j0 = nb * NR;
                            size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                            const float *Bp = Gbuf + (nb - nb0) * K * NR;
                            if (nc == 16u) {
                                k_fast_micro_6x16_avx2(Ause + i0 * K, K, Bp, NR,
                                                       C + i0 * N + j0, N, K, accumulate);
                            } else {
                                k_fast_gemm_scalar_rows(Ause + i0 * K, K, Bp, NR,
                                                        C + i0 * N + j0, N, MR, nc, K, accumulate);
                            }
                        }
                    }
                    for (; i0 + 4u <= M; i0 += 4u) {
                        for (size_t nb = nb0; nb < nb_end; nb++) {
                            size_t j0 = nb * NR;
                            size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                            const float *Bp = Gbuf + (nb - nb0) * K * NR;
                            if (nc == 16u) {
                                k_fast_micro_4x16_avx2(Ause + i0 * K, K, Bp, NR,
                                                       C + i0 * N + j0, N, K, accumulate);
                            } else {
                                k_fast_gemm_scalar_rows(Ause + i0 * K, K, Bp, NR,
                                                        C + i0 * N + j0, N, 4u, nc, K, accumulate);
                            }
                        }
                    }
                    for (; i0 < M; i0++) {
                        for (size_t nb = nb0; nb < nb_end; nb++) {
                            size_t j0 = nb * NR;
                            size_t nc = (j0 + NR <= N) ? NR : (N - j0);
                            const float *Bp = Gbuf + (nb - nb0) * K * NR;
                            if (nc == 16u) {
                                k_fast_micro_1x16_avx2(Ause + i0 * K, Bp, NR,
                                                       C + i0 * N + j0, K, accumulate);
                            } else {
                                k_fast_gemm_scalar_rows(Ause + i0 * K, K, Bp, NR,
                                                        C + i0 * N + j0, N, 1u, nc, K, accumulate);
                            }
                        }
                    }
                }
            }
            if (heap_g) free(Gbuf);
        }
        for (size_t i = 0; i < M * N; i++) {
            if (!isfinite(C[i])) C[i] = k_clamp_finite_f32(C[i]);
        }
        return 0;
    }
#endif
    (void)trans_a; (void)trans_b;
    k_matmul_scalar(A, trans_a, B, trans_b, C, M, N, K, accumulate);
    for (size_t i = 0; i < M * N; i++) {
        if (!isfinite(C[i])) C[i] = k_clamp_finite_f32(C[i]);
    }
    return 0;
}

/* ========================================================================= */
/* int8 GEMM micro-kernels: AVX-512 VNNI (VPDPBUSD), AVX2 exact widening,     */
/* and a scalar int32 reference. The int8 path never widens weights to f32.   */
/* ========================================================================= */

#if WUBU_KERNELS_X86
/* Blocked int8 GEMM. C[M][N] = A(M x K, uint8) * BT(N x K, int8)^T is blocked
 * over (MC, KC, NR) so each packed B panel is reused across MC/MR A rows and
 * every weight byte is loaded once per micro-tile instead of once per row.
 * The B panel is packed into the layout the micro-kernel consumes: pairs of k
 * for AVX2 (2 bytes per column) and 4-byte VNNI groups for AVX-512. */

enum {
    K_INT8_MR = 4,
    K_INT8_NR_AVX2 = 8,
    K_INT8_NR_VNNI = 16,
    K_INT8_KC = 256,
    K_INT8_MC = 64
};

WUBU_TARGET_AVX2 static void k_int8_pack_b_avx2(const int8_t *BT, size_t ldb,
                                               size_t j0, size_t nr,
                                               size_t k0, size_t kc,
                                               size_t kc_pad, int8_t *packed)
{
    size_t pairs = kc_pad / 2u;
    memset(packed, 0, pairs * 16u);
    for (size_t c = 0; c < nr; c++) {
        const int8_t *row = BT + (j0 + c) * ldb + k0;
        for (size_t k = 0; k < kc; k++)
            packed[(k / 2u) * 16u + c * 2u + (k & 1u)] = row[k];
    }
}

WUBU_TARGET_AVX2 static void k_int8_micro_avx2(size_t kc, size_t kc_pad,
                                               const uint8_t *A, size_t lda,
                                               const int8_t *packed, int32_t *C,
                                               size_t ldc, size_t nr,
                                               bool accumulate)
{
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    const uint8_t *r0 = A;
    const uint8_t *r1 = r0 + lda;
    const uint8_t *r2 = r1 + lda;
    const uint8_t *r3 = r2 + lda;
    size_t pairs = kc / 2u;
    for (size_t t = 0; t < pairs; t++) {
        __m256i b16 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128((const __m128i *)(packed + t * 16u)));
        const uint8_t *p0 = r0 + 2u * t;
        const uint8_t *p1 = r1 + 2u * t;
        const uint8_t *p2 = r2 + 2u * t;
        const uint8_t *p3 = r3 + 2u * t;
        __m256i a0 = _mm256_set1_epi32((int32_t)((uint32_t)p0[0] | ((uint32_t)p0[1] << 16)));
        __m256i a1 = _mm256_set1_epi32((int32_t)((uint32_t)p1[0] | ((uint32_t)p1[1] << 16)));
        __m256i a2 = _mm256_set1_epi32((int32_t)((uint32_t)p2[0] | ((uint32_t)p2[1] << 16)));
        __m256i a3 = _mm256_set1_epi32((int32_t)((uint32_t)p3[0] | ((uint32_t)p3[1] << 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b16));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(a2, b16));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(a3, b16));
    }
    if (kc_pad > 2u * pairs) {
        __m256i b16 = _mm256_cvtepi8_epi16(
            _mm_loadu_si128((const __m128i *)(packed + pairs * 16u)));
        __m256i a0 = _mm256_set1_epi32((int32_t)(uint32_t)r0[2u * pairs]);
        __m256i a1 = _mm256_set1_epi32((int32_t)(uint32_t)r1[2u * pairs]);
        __m256i a2 = _mm256_set1_epi32((int32_t)(uint32_t)r2[2u * pairs]);
        __m256i a3 = _mm256_set1_epi32((int32_t)(uint32_t)r3[2u * pairs]);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b16));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(a2, b16));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(a3, b16));
    }
    int32_t o0[8], o1[8], o2[8], o3[8];
    _mm256_storeu_si256((__m256i *)o0, acc0);
    _mm256_storeu_si256((__m256i *)o1, acc1);
    _mm256_storeu_si256((__m256i *)o2, acc2);
    _mm256_storeu_si256((__m256i *)o3, acc3);
    int32_t *c0 = C;
    int32_t *c1 = C + ldc;
    int32_t *c2 = c1 + ldc;
    int32_t *c3 = c2 + ldc;
    for (size_t c = 0; c < nr; c++) {
        if (accumulate) {
            c0[c] += o0[c];
            c1[c] += o1[c];
            c2[c] += o2[c];
            c3[c] += o3[c];
        } else {
            c0[c] = o0[c];
            c1[c] = o1[c];
            c2[c] = o2[c];
            c3[c] = o3[c];
        }
    }
}

WUBU_TARGET_AVX2 static void k_int8_gemm_avx2(size_t M, size_t N, size_t K,
                                              const uint8_t *A, size_t lda,
                                              const int8_t *BT, size_t ldb,
                                              int32_t *C, bool accumulate)
{
    enum { MR = K_INT8_MR, NR = K_INT8_NR_AVX2, KC = K_INT8_KC, MC = K_INT8_MC };
    _Alignas(64) int8_t packed[KC * NR];
    for (size_t i0 = 0; i0 < M; i0 += MC) {
        size_t iend = (M - i0 < MC) ? M : i0 + MC;
        for (size_t k0 = 0; k0 < K; k0 += KC) {
            size_t kc = (K - k0 < KC) ? (K - k0) : KC;
            size_t kc_pad = (kc + 1u) & ~(size_t)1u;
            bool acc_k = accumulate || (k0 > 0u);
            for (size_t j0 = 0; j0 < N; j0 += NR) {
                size_t nr = (N - j0 < NR) ? (N - j0) : NR;
                k_int8_pack_b_avx2(BT, ldb, j0, nr, k0, kc, kc_pad, packed);
                size_t i = i0;
                for (; i + MR <= iend; i += MR) {
                    k_int8_micro_avx2(kc, kc_pad, A + i * lda + k0, lda, packed,
                                      C + i * N + j0, N, nr, acc_k);
                }
                for (; i < iend; i++) {
                    for (size_t c = 0; c < nr; c++) {
                        int32_t s = 0;
                        for (size_t k = 0; k < kc; k++)
                            s += (int32_t)A[i * lda + k0 + k] *
                                 (int32_t)BT[(j0 + c) * ldb + k0 + k];
                        int32_t *dst = &C[i * N + j0 + c];
                        *dst = acc_k ? (*dst + s) : s;
                    }
                }
            }
        }
    }
}

WUBU_TARGET_AVX512VNNI static void k_int8_pack_b_vnni(const int8_t *BT, size_t ldb,
                                                       size_t j0, size_t nr,
                                                       size_t k0, size_t kc,
                                                       size_t kc_pad, int8_t *packed)
{
    size_t groups = kc_pad / 4u;
    memset(packed, 0, groups * 64u);
    for (size_t c = 0; c < nr; c++) {
        const int8_t *row = BT + (j0 + c) * ldb + k0;
        for (size_t k = 0; k < kc; k++)
            packed[(k / 4u) * 64u + c * 4u + (k & 3u)] = row[k];
    }
}

WUBU_TARGET_AVX512VNNI static void k_int8_micro_vnni(
    size_t kc, size_t kc_pad, const uint8_t *A, size_t lda,
    const int8_t *packed, int32_t *C, size_t ldc, size_t nr, bool accumulate)
{
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();
    const uint8_t *r0 = A;
    const uint8_t *r1 = r0 + lda;
    const uint8_t *r2 = r1 + lda;
    const uint8_t *r3 = r2 + lda;
    size_t groups = kc / 4u;
    for (size_t g = 0; g < groups; g++) {
        __m512i b = _mm512_loadu_si512((const void *)(packed + g * 64u));
        uint32_t a0v, a1v, a2v, a3v;
        memcpy(&a0v, r0 + 4u * g, sizeof(a0v));
        memcpy(&a1v, r1 + 4u * g, sizeof(a1v));
        memcpy(&a2v, r2 + 4u * g, sizeof(a2v));
        memcpy(&a3v, r3 + 4u * g, sizeof(a3v));
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32((int32_t)a0v), b);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_set1_epi32((int32_t)a1v), b);
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_set1_epi32((int32_t)a2v), b);
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_set1_epi32((int32_t)a3v), b);
    }
    if (kc_pad > 4u * groups) {
        __m512i b = _mm512_loadu_si512((const void *)(packed + groups * 64u));
        uint32_t a0v = 0u, a1v = 0u, a2v = 0u, a3v = 0u;
        for (size_t k = 0; k < 4u; k++) {
            if (4u * groups + k >= kc) break;
            size_t pos = 4u * groups + k;
            a0v |= (uint32_t)r0[pos] << (8u * k);
            a1v |= (uint32_t)r1[pos] << (8u * k);
            a2v |= (uint32_t)r2[pos] << (8u * k);
            a3v |= (uint32_t)r3[pos] << (8u * k);
        }
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32((int32_t)a0v), b);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_set1_epi32((int32_t)a1v), b);
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_set1_epi32((int32_t)a2v), b);
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_set1_epi32((int32_t)a3v), b);
    }
    _Alignas(64) int32_t o0[16], o1[16], o2[16], o3[16];
    _mm512_store_si512((void *)o0, acc0);
    _mm512_store_si512((void *)o1, acc1);
    _mm512_store_si512((void *)o2, acc2);
    _mm512_store_si512((void *)o3, acc3);
    int32_t *c0 = C;
    int32_t *c1 = C + ldc;
    int32_t *c2 = c1 + ldc;
    int32_t *c3 = c2 + ldc;
    for (size_t c = 0; c < nr; c++) {
        if (accumulate) {
            c0[c] += o0[c];
            c1[c] += o1[c];
            c2[c] += o2[c];
            c3[c] += o3[c];
        } else {
            c0[c] = o0[c];
            c1[c] = o1[c];
            c2[c] = o2[c];
            c3[c] = o3[c];
        }
    }
}

WUBU_TARGET_AVX512VNNI static void k_int8_gemm_vnni_avx512(
    size_t M, size_t N, size_t K, const uint8_t *A, size_t lda,
    const int8_t *BT, size_t ldb, int32_t *C, bool accumulate)
{
    enum { MR = K_INT8_MR, NR = K_INT8_NR_VNNI, KC = K_INT8_KC, MC = K_INT8_MC };
    _Alignas(64) int8_t packed[KC * NR];
    for (size_t i0 = 0; i0 < M; i0 += MC) {
        size_t iend = (M - i0 < MC) ? M : i0 + MC;
        for (size_t k0 = 0; k0 < K; k0 += KC) {
            size_t kc = (K - k0 < KC) ? (K - k0) : KC;
            size_t kc_pad = (kc + 3u) & ~(size_t)3u;
            bool acc_k = accumulate || (k0 > 0u);
            for (size_t j0 = 0; j0 < N; j0 += NR) {
                size_t nr = (N - j0 < NR) ? (N - j0) : NR;
                k_int8_pack_b_vnni(BT, ldb, j0, nr, k0, kc, kc_pad, packed);
                size_t i = i0;
                for (; i + MR <= iend; i += MR) {
                    k_int8_micro_vnni(kc, kc_pad, A + i * lda + k0, lda, packed,
                                      C + i * N + j0, N, nr, acc_k);
                }
                for (; i < iend; i++) {
                    for (size_t c = 0; c < nr; c++) {
                        int32_t s = 0;
                        for (size_t k = 0; k < kc; k++)
                            s += (int32_t)A[i * lda + k0 + k] *
                                 (int32_t)BT[(j0 + c) * ldb + k0 + k];
                        int32_t *dst = &C[i * N + j0 + c];
                        *dst = acc_k ? (*dst + s) : s;
                    }
                }
            }
        }
    }
}
#endif

int wubu_kint8_gemm_f32(size_t M, size_t N, size_t K,
                        const uint8_t *A, size_t lda,
                        const int8_t *BT, size_t ldb,
                        int32_t *C, bool accumulate)
{
    if (!A || !BT || !C || M == 0u || N == 0u || K == 0u) return -1;
    if (lda < K || ldb < K) return -1;
    if (!k_size_mul_ok(M, lda, 1u) || !k_size_mul_ok(N, ldb, 1u) ||
        !k_size_mul_ok(M, N, sizeof(int32_t))) return -1;
#if WUBU_KERNELS_X86
    if (wubu_kernel_detect_caps().avx512_vnni) {
        k_int8_gemm_vnni_avx512(M, N, K, A, lda, BT, ldb, C, accumulate);
        return 0;
    }
    if (k_get_isa() == WUBU_KERNEL_ISA_AVX2) {
        k_int8_gemm_avx2(M, N, K, A, lda, BT, ldb, C, accumulate);
        return 0;
    }
#endif
    for (size_t i = 0; i < M; i++) {
        const uint8_t *ar = A + i * lda;
        for (size_t j = 0; j < N; j++) {
            const int8_t *br = BT + j * ldb;
            int32_t acc = accumulate ? C[i * N + j] : 0;
            for (size_t k = 0; k < K; k++) acc += (int32_t)ar[k] * (int32_t)br[k];
            C[i * N + j] = acc;
        }
    }
    return 0;
}

int wubu_kmatmul_f32(size_t M, size_t N, size_t K,
                     const float *A, bool trans_a,
                     const float *B, bool trans_b,
                     float *C, bool accumulate)
{
    if (!A || !B || !C || M == 0u || N == 0u || K == 0u) return -1;
    if (!k_size_mul_ok(M, K, sizeof(float)) || !k_size_mul_ok(K, N, sizeof(float)) ||
        !k_size_mul_ok(M, N, sizeof(float))) return -1;
    if (!k_vector_all_finite(A, M * K) || !k_vector_all_finite(B, K * N)) return -1;
    if (accumulate && !k_vector_all_finite(C, M * N)) return -1;
    WuBuKernelIsa isa = k_get_isa();
#if WUBU_KERNELS_X86
    if (isa == WUBU_KERNEL_ISA_AVX512F) {
        if (trans_b) {
            int rc = k_matmul_tb_panel(A, trans_a, B, C, M, N, K, accumulate, 32u, true);
            if (rc != 0) return rc;
            goto clamp_out;
        }
        k_gemm_panel_avx512(A, trans_a, B, N, C, N, M, N, K, accumulate);
        goto clamp_out;
    }
    if (isa == WUBU_KERNEL_ISA_AVX2) {
        if (trans_b) {
            int rc = k_matmul_tb_panel(A, trans_a, B, C, M, N, K, accumulate, 16u, false);
            if (rc != 0) return rc;
            goto clamp_out;
        }
        k_gemm_panel_avx2(A, trans_a, B, N, C, N, M, N, K, accumulate);
        goto clamp_out;
    }
#endif
    k_matmul_scalar(A, trans_a, B, trans_b, C, M, N, K, accumulate);
clamp_out:
    for (size_t i = 0; i < M * N; i++) {
        if (!isfinite(C[i])) C[i] = k_clamp_finite_f32(C[i]);
    }
    return 0;
}

/* ========================================================================= */
/* W2500-2531: fused RMSNorm + SwiGLU / GeGLU                                 */
/* ========================================================================= */

WUBU_NO_VEC static double k_sumsq_scalar_f64(const float *x, size_t n)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    for (; i + 3u < n; i += 4u) {
        double a0 = (double)x[i + 0u];
        double a1 = (double)x[i + 1u];
        double a2 = (double)x[i + 2u];
        double a3 = (double)x[i + 3u];
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) {
        double v = (double)x[i];
        s += v * v;
    }
    return s;
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static double k_hsum256d(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    s = _mm_hadd_pd(s, s);
    return _mm_cvtsd_f64(s);
}

WUBU_TARGET_AVX512 static double k_hsum512d(__m512d v)
{
    return _mm512_reduce_add_pd(v);
}

WUBU_TARGET_AVX2 static double k_sumsq_avx2_f64(const float *x, size_t n)
{
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4u));
        __m256d a2 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8u));
        __m256d a3 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12u));
        acc0 = _mm256_fmadd_pd(a0, a0, acc0);
        acc1 = _mm256_fmadd_pd(a1, a1, acc1);
        acc2 = _mm256_fmadd_pd(a2, a2, acc2);
        acc3 = _mm256_fmadd_pd(a3, a3, acc3);
    }
    for (; i + 7u < n; i += 8u) {
        __m256d a = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        __m256d b = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4u));
        acc0 = _mm256_fmadd_pd(a, a, acc0);
        acc1 = _mm256_fmadd_pd(b, b, acc1);
    }
    double s = k_hsum256d(_mm256_add_pd(_mm256_add_pd(acc0, acc1),
                                        _mm256_add_pd(acc2, acc3)));
    for (; i < n; i++) {
        double v = (double)x[i];
        s += v * v;
    }
    return s;
}

WUBU_TARGET_AVX512 static double k_sumsq_avx512_f64(const float *x, size_t n)
{
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    __m512d acc2 = _mm512_setzero_pd();
    __m512d acc3 = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        __m512d a0 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        __m512d a1 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8u));
        __m512d a2 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 16u));
        __m512d a3 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 24u));
        acc0 = _mm512_fmadd_pd(a0, a0, acc0);
        acc1 = _mm512_fmadd_pd(a1, a1, acc1);
        acc2 = _mm512_fmadd_pd(a2, a2, acc2);
        acc3 = _mm512_fmadd_pd(a3, a3, acc3);
    }
    for (; i + 15u < n; i += 16u) {
        __m512d a = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        __m512d b = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8u));
        acc0 = _mm512_fmadd_pd(a, a, acc0);
        acc1 = _mm512_fmadd_pd(b, b, acc1);
    }
    double s = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(acc0, acc1),
                                                  _mm512_add_pd(acc2, acc3)));
    for (; i < n; i++) {
        double v = (double)x[i];
        s += v * v;
    }
    return s;
}
#endif

static double k_sumsq_f64(const float *x, size_t n)
{
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_sumsq_avx512_f64(x, n);
    case WUBU_KERNEL_ISA_AVX2:    return k_sumsq_avx2_f64(x, n);
    default: break;
    }
#endif
    return k_sumsq_scalar_f64(x, n);
}

WUBU_NO_VEC static void k_mul_scaled_scalar(float alpha, const float *x, const float *w,
                                float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) out[i] = k_clamp_finite_f32((alpha * x[i]) * w[i]);
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_mul_scaled_avx2(float alpha, const float *x,
                                               const float *w, float *out, size_t n)
{
    __m256 va = _mm256_set1_ps(alpha);
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 r = _mm256_mul_ps(_mm256_mul_ps(va, _mm256_loadu_ps(x + i)),
                                 _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(out + i, k_finite_avx2(r));
    }
    for (; i < n; i++) out[i] = k_clamp_finite_f32((alpha * x[i]) * w[i]);
}

WUBU_TARGET_AVX512 static void k_mul_scaled_avx512(float alpha, const float *x,
                                                   const float *w, float *out, size_t n)
{
    __m512 va = _mm512_set1_ps(alpha);
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 r = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_loadu_ps(x + i)),
                                 _mm512_loadu_ps(w + i));
        _mm512_storeu_ps(out + i, k_finite_avx512(r));
    }
    for (; i < n; i++) out[i] = k_clamp_finite_f32((alpha * x[i]) * w[i]);
}
#endif

float wubu_krmsnorm_f32_rrms(const float *x, const float *weight, float *out,
                             size_t n, float eps)
{
    if (!x || !weight || !out || n == 0u) return 0.0f;
    eps = k_eps_floor_f32(eps);
    double sumsq = k_sumsq_f64(x, n);
    if (!isfinite(sumsq) || sumsq < 0.0) sumsq = 0.0;
    double mean = sumsq / (double)n + (double)eps;
    if (!(mean > 0.0) || !isfinite(mean)) mean = (double)FLT_MIN;
    float inv_rms = (float)(1.0 / sqrt(mean));
    if (!isfinite(inv_rms)) inv_rms = 0.0f;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_mul_scaled_avx512(inv_rms, x, weight, out, n); break;
    case WUBU_KERNEL_ISA_AVX2:    k_mul_scaled_avx2(inv_rms, x, weight, out, n); break;
    default: k_mul_scaled_scalar(inv_rms, x, weight, out, n); break;
    }
#else
    k_mul_scaled_scalar(inv_rms, x, weight, out, n);
#endif
    return inv_rms;
}

void wubu_krmsnorm_f32(const float *x, const float *weight, float *out,
                       size_t n, float eps)
{
    (void)wubu_krmsnorm_f32_rrms(x, weight, out, n, eps);
}

/* --- vectorized fast approximations (used by SwiGLU/GeGLU and public API) --- */

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static __m256 k_exp_avx2(__m256 x)
{
    const __m256 lo = _mm256_set1_ps(-87.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(WUBU_INV_LN2_F));
    __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(WUBU_LN2_F), x);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(e, 23));
    return _mm256_mul_ps(p, scale);
}

WUBU_TARGET_AVX2 static __m256 k_tanh_avx2(__m256 x)
{
    __m256 absx = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 num = _mm256_mul_ps(x, _mm256_add_ps(_mm256_set1_ps(135135.0f),
              _mm256_mul_ps(x2, _mm256_add_ps(_mm256_set1_ps(17325.0f),
              _mm256_mul_ps(x2, _mm256_add_ps(_mm256_set1_ps(378.0f),
              _mm256_mul_ps(x2, _mm256_set1_ps(1.0f))))))));
    __m256 den = _mm256_add_ps(_mm256_set1_ps(135135.0f),
              _mm256_mul_ps(x2, _mm256_add_ps(_mm256_set1_ps(62370.0f),
              _mm256_mul_ps(x2, _mm256_add_ps(_mm256_set1_ps(3150.0f),
              _mm256_mul_ps(x2, _mm256_set1_ps(28.0f)))))));
    __m256 pade = _mm256_div_ps(num, den);

    __m256 clamped = _mm256_min_ps(absx, _mm256_set1_ps(9.0f));
    __m256 e = k_exp_avx2(_mm256_mul_ps(_mm256_set1_ps(2.0f), clamped));
    __m256 ident = _mm256_div_ps(_mm256_sub_ps(e, _mm256_set1_ps(1.0f)),
                                 _mm256_add_ps(e, _mm256_set1_ps(1.0f)));
    __m256 ge9 = _mm256_cmp_ps(absx, _mm256_set1_ps(9.0f), _CMP_GE_OQ);
    ident = _mm256_blendv_ps(ident, _mm256_set1_ps(1.0f), ge9);
    __m256 use_pade = _mm256_cmp_ps(absx, _mm256_set1_ps(2.0f), _CMP_LT_OQ);
    __m256 r = _mm256_blendv_ps(ident, pade, use_pade);
    return _mm256_or_ps(_mm256_and_ps(x, _mm256_set1_ps(-0.0f)), r);
}

WUBU_TARGET_AVX2 static __m256 k_log_avx2(__m256 x)
{
    __m256i bits = _mm256_castps_si256(x);
    __m256i exp_i = _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(bits, 23),
                                                      _mm256_set1_epi32(0xFF)),
                                     _mm256_set1_epi32(127));
    __m256i mant_i = _mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFF)),
                                     _mm256_set1_epi32(0x3F800000));
    __m256 m = _mm256_castsi256_ps(mant_i);
    __m256 gt = _mm256_cmp_ps(m, _mm256_set1_ps(WUBU_SQRT2_F), _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), gt);
    __m256i e_add = _mm256_and_si256(_mm256_castps_si256(gt), _mm256_set1_epi32(1));
    exp_i = _mm256_add_epi32(exp_i, e_add);

    __m256 y = _mm256_div_ps(_mm256_sub_ps(m, _mm256_set1_ps(1.0f)),
                             _mm256_add_ps(m, _mm256_set1_ps(1.0f)));
    __m256 y2 = _mm256_mul_ps(y, y);
    __m256 poly = _mm256_set1_ps(2.0f / 9.0f);
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(2.0f / 7.0f));
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(2.0f / 5.0f));
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(2.0f / 3.0f));
    poly = _mm256_fmadd_ps(poly, y2, _mm256_set1_ps(2.0f));
    poly = _mm256_mul_ps(poly, y);
    __m256 ef = _mm256_cvtepi32_ps(exp_i);
    return _mm256_fmadd_ps(ef, _mm256_set1_ps(WUBU_LN2_F), poly);
}

WUBU_TARGET_AVX2 static __m256 k_atanh_avx2(__m256 x)
{
    __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(1.0f / 19.0f);
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 17.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 15.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 13.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 11.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 9.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 7.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 5.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f / 3.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.0f));
    __m256 series = _mm256_mul_ps(x, p);

    __m256 ac = _mm256_min_ps(a, _mm256_set1_ps(1.0f - 1e-7f));
    __m256 ratio = _mm256_div_ps(_mm256_add_ps(_mm256_set1_ps(1.0f), ac),
                                 _mm256_sub_ps(_mm256_set1_ps(1.0f), ac));
    __m256 logb = _mm256_mul_ps(_mm256_set1_ps(0.5f), k_log_avx2(ratio));
    __m256 use_series = _mm256_cmp_ps(a, _mm256_set1_ps(0.5f), _CMP_LT_OQ);
    __m256 r = _mm256_blendv_ps(logb, series, use_series);
    return _mm256_or_ps(sign, r);
}

WUBU_TARGET_AVX2 static __m256 k_acosh_avx2(__m256 x)
{
    __m256 xc = _mm256_max_ps(x, _mm256_set1_ps(1.0f));
    __m256 d = _mm256_sub_ps(xc, _mm256_set1_ps(1.0f));
    __m256 s = _mm256_sqrt_ps(_mm256_mul_ps(d, _mm256_add_ps(xc, _mm256_set1_ps(1.0f))));
    __m256 u = _mm256_add_ps(d, s);

    __m256 y = _mm256_div_ps(u, _mm256_add_ps(_mm256_set1_ps(2.0f), u));
    __m256 y2 = _mm256_mul_ps(y, y);
    __m256 p = _mm256_set1_ps(2.0f / 19.0f);
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 17.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 15.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 13.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 11.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 9.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 7.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 5.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 3.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f));
    __m256 l1 = _mm256_mul_ps(y, p);
    __m256 l2 = k_log_avx2(_mm256_add_ps(_mm256_set1_ps(1.0f), u));
    __m256 lt2 = _mm256_cmp_ps(u, _mm256_set1_ps(2.0f), _CMP_LT_OQ);
    __m256 r = _mm256_blendv_ps(l2, l1, lt2);
    __m256 big = _mm256_cmp_ps(xc, _mm256_set1_ps(1.0e19f), _CMP_GT_OQ);
    __m256 rb = _mm256_add_ps(k_log_avx2(xc), _mm256_set1_ps(WUBU_LN2_F));
    return _mm256_blendv_ps(r, rb, big);
}

WUBU_TARGET_AVX512 static __m512 k_exp_avx512(__m512 x)
{
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(88.0f));
    __m512 z = _mm512_mul_ps(x, _mm512_set1_ps(WUBU_INV_LN2_F));
    __m512 n = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(WUBU_LN2_F), x);
    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i e = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
    __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(e, 23));
    return _mm512_mul_ps(p, scale);
}

WUBU_TARGET_AVX512 static __m512 k_abs_avx512(__m512 x)
{
    __m512i bits = _mm512_castps_si512(x);
    return _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(0x7FFFFFFF)));
}

WUBU_TARGET_AVX512 static __m512 k_copysign_avx512(__m512 x, __m512 mag)
{
    __m512i bits = _mm512_castps_si512(x);
    __m512i sign = _mm512_and_si512(bits, _mm512_set1_epi32((int)0x80000000u));
    __m512i out = _mm512_or_si512(sign, _mm512_castps_si512(mag));
    return _mm512_castsi512_ps(out);
}

WUBU_TARGET_AVX512 static __m512 k_tanh_avx512(__m512 x)
{
    __m512 absx = k_abs_avx512(x);
    __m512 x2 = _mm512_mul_ps(x, x);
    __m512 num = _mm512_mul_ps(x, _mm512_add_ps(_mm512_set1_ps(135135.0f),
              _mm512_mul_ps(x2, _mm512_add_ps(_mm512_set1_ps(17325.0f),
              _mm512_mul_ps(x2, _mm512_add_ps(_mm512_set1_ps(378.0f),
              _mm512_mul_ps(x2, _mm512_set1_ps(1.0f))))))));
    __m512 den = _mm512_add_ps(_mm512_set1_ps(135135.0f),
              _mm512_mul_ps(x2, _mm512_add_ps(_mm512_set1_ps(62370.0f),
              _mm512_mul_ps(x2, _mm512_add_ps(_mm512_set1_ps(3150.0f),
              _mm512_mul_ps(x2, _mm512_set1_ps(28.0f)))))));
    __m512 pade = _mm512_div_ps(num, den);

    __m512 clamped = _mm512_min_ps(absx, _mm512_set1_ps(9.0f));
    __m512 e = k_exp_avx512(_mm512_mul_ps(_mm512_set1_ps(2.0f), clamped));
    __m512 ident = _mm512_div_ps(_mm512_sub_ps(e, _mm512_set1_ps(1.0f)),
                                 _mm512_add_ps(e, _mm512_set1_ps(1.0f)));
    __mmask16 ge9 = _mm512_cmp_ps_mask(absx, _mm512_set1_ps(9.0f), _CMP_GE_OQ);
    ident = _mm512_mask_blend_ps(ge9, ident, _mm512_set1_ps(1.0f));
    __mmask16 use_pade = _mm512_cmp_ps_mask(absx, _mm512_set1_ps(2.0f), _CMP_LT_OQ);
    __m512 r = _mm512_mask_blend_ps(use_pade, ident, pade);
    return k_copysign_avx512(x, r);
}

WUBU_TARGET_AVX512 static __m512 k_log_avx512(__m512 x)
{
    __m512i bits = _mm512_castps_si512(x);
    __m512i exp_i = _mm512_sub_epi32(_mm512_and_si512(_mm512_srli_epi32(bits, 23),
                                                      _mm512_set1_epi32(0xFF)),
                                     _mm512_set1_epi32(127));
    __m512i mant_i = _mm512_or_si512(_mm512_and_si512(bits, _mm512_set1_epi32(0x7FFFFF)),
                                     _mm512_set1_epi32(0x3F800000));
    __m512 m = _mm512_castsi512_ps(mant_i);
    __mmask16 gt = _mm512_cmp_ps_mask(m, _mm512_set1_ps(WUBU_SQRT2_F), _CMP_GT_OQ);
    m = _mm512_mask_mul_ps(m, gt, m, _mm512_set1_ps(0.5f));
    exp_i = _mm512_mask_add_epi32(exp_i, gt, exp_i, _mm512_set1_epi32(1));

    __m512 y = _mm512_div_ps(_mm512_sub_ps(m, _mm512_set1_ps(1.0f)),
                             _mm512_add_ps(m, _mm512_set1_ps(1.0f)));
    __m512 y2 = _mm512_mul_ps(y, y);
    __m512 poly = _mm512_set1_ps(2.0f / 9.0f);
    poly = _mm512_fmadd_ps(poly, y2, _mm512_set1_ps(2.0f / 7.0f));
    poly = _mm512_fmadd_ps(poly, y2, _mm512_set1_ps(2.0f / 5.0f));
    poly = _mm512_fmadd_ps(poly, y2, _mm512_set1_ps(2.0f / 3.0f));
    poly = _mm512_fmadd_ps(poly, y2, _mm512_set1_ps(2.0f));
    poly = _mm512_mul_ps(poly, y);
    __m512 ef = _mm512_cvtepi32_ps(exp_i);
    return _mm512_fmadd_ps(ef, _mm512_set1_ps(WUBU_LN2_F), poly);
}

WUBU_TARGET_AVX512 static __m512 k_atanh_avx512(__m512 x)
{
    __m512 a = k_abs_avx512(x);
    __m512 x2 = _mm512_mul_ps(x, x);
    __m512 p = _mm512_set1_ps(1.0f / 19.0f);
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 17.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 15.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 13.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 11.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 9.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 7.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 5.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f / 3.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.0f));
    __m512 series = _mm512_mul_ps(x, p);

    __m512 ac = _mm512_min_ps(a, _mm512_set1_ps(1.0f - 1e-7f));
    __m512 ratio = _mm512_div_ps(_mm512_add_ps(_mm512_set1_ps(1.0f), ac),
                                 _mm512_sub_ps(_mm512_set1_ps(1.0f), ac));
    __m512 logb = _mm512_mul_ps(_mm512_set1_ps(0.5f), k_log_avx512(ratio));
    __mmask16 use_series = _mm512_cmp_ps_mask(a, _mm512_set1_ps(0.5f), _CMP_LT_OQ);
    __m512 r = _mm512_mask_blend_ps(use_series, logb, series);
    return k_copysign_avx512(x, r);
}

WUBU_TARGET_AVX512 static __m512 k_acosh_avx512(__m512 x)
{
    __m512 xc = _mm512_max_ps(x, _mm512_set1_ps(1.0f));
    __m512 d = _mm512_sub_ps(xc, _mm512_set1_ps(1.0f));
    __m512 s = _mm512_sqrt_ps(_mm512_mul_ps(d, _mm512_add_ps(xc, _mm512_set1_ps(1.0f))));
    __m512 u = _mm512_add_ps(d, s);

    __m512 y = _mm512_div_ps(u, _mm512_add_ps(_mm512_set1_ps(2.0f), u));
    __m512 y2 = _mm512_mul_ps(y, y);
    __m512 p = _mm512_set1_ps(2.0f / 19.0f);
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 17.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 15.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 13.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 11.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 9.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 7.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 5.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f / 3.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(2.0f));
    __m512 l1 = _mm512_mul_ps(y, p);
    __m512 l2 = k_log_avx512(_mm512_add_ps(_mm512_set1_ps(1.0f), u));
    __mmask16 lt2 = _mm512_cmp_ps_mask(u, _mm512_set1_ps(2.0f), _CMP_LT_OQ);
    __m512 r = _mm512_mask_blend_ps(lt2, l2, l1);
    __mmask16 big = _mm512_cmp_ps_mask(xc, _mm512_set1_ps(1.0e19f), _CMP_GT_OQ);
    __m512 rb = _mm512_add_ps(k_log_avx512(xc), _mm512_set1_ps(WUBU_LN2_F));
    return _mm512_mask_blend_ps(big, r, rb);
}

WUBU_TARGET_AVX2 static void k_tanh_vec_avx2_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        _mm256_storeu_ps(out + i, k_tanh_avx2(_mm256_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = wubu_kfast_tanh_f32(x[i]);
}

WUBU_TARGET_AVX512 static void k_tanh_vec_avx512_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        _mm512_storeu_ps(out + i, k_tanh_avx512(_mm512_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = wubu_kfast_tanh_f32(x[i]);
}

WUBU_TARGET_AVX2 static void k_atanh_vec_avx2_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        _mm256_storeu_ps(out + i, k_atanh_avx2(_mm256_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = wubu_kfast_atanh_f32(x[i]);
}

WUBU_TARGET_AVX512 static void k_atanh_vec_avx512_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        _mm512_storeu_ps(out + i, k_atanh_avx512(_mm512_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = wubu_kfast_atanh_f32(x[i]);
}

WUBU_TARGET_AVX2 static void k_acosh_vec_avx2_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        _mm256_storeu_ps(out + i, k_acosh_avx2(_mm256_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = wubu_kfast_acosh_f32(x[i]);
}

WUBU_TARGET_AVX512 static void k_acosh_vec_avx512_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        _mm512_storeu_ps(out + i, k_acosh_avx512(_mm512_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = wubu_kfast_acosh_f32(x[i]);
}

WUBU_TARGET_AVX2 static void k_rms_swiglu_avx2_fn(float inv_rms, const float *x,
                                                 const float *weight,
                                                 const float *gate, const float *up,
                                                 float *out, size_t n)
{
    size_t i = 0;
    size_t main = n & ~(size_t)7u;
    for (; i < main; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 e = k_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g));
        __m256 silu = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
        __m256 norm = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(inv_rms),
                                                  _mm256_loadu_ps(x + i)),
                                    _mm256_loadu_ps(weight + i));
        _mm256_storeu_ps(out + i, k_finite_avx2(_mm256_mul_ps(norm,
                               _mm256_mul_ps(silu, _mm256_loadu_ps(up + i)))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        out[i] = k_clamp_finite_f32(norm * (silu * up[i]));
    }
}

WUBU_TARGET_AVX512 static void k_rms_swiglu_avx512_fn(float inv_rms, const float *x,
                                                     const float *weight,
                                                     const float *gate, const float *up,
                                                     float *out, size_t n)
{
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 e = k_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), g));
        __m512 silu = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
        __m512 norm = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(inv_rms),
                                                  _mm512_loadu_ps(x + i)),
                                    _mm512_loadu_ps(weight + i));
        _mm512_storeu_ps(out + i, k_finite_avx512(_mm512_mul_ps(norm,
                               _mm512_mul_ps(silu, _mm512_loadu_ps(up + i)))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        out[i] = k_clamp_finite_f32(norm * (silu * up[i]));
    }
}

WUBU_TARGET_AVX2 static void k_rms_geglu_avx2_fn(float inv_rms, const float *x,
                                                const float *weight,
                                                const float *gate, const float *up,
                                                float *out, size_t n)
{
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 g3 = _mm256_mul_ps(_mm256_mul_ps(g, g), g);
        __m256 in = _mm256_mul_ps(_mm256_set1_ps(WUBU_SQRT_2_OVER_PI_F),
                                  _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), g3, g));
        __m256 t = k_tanh_avx2(in);
        __m256 gelu = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), g),
                                    _mm256_add_ps(_mm256_set1_ps(1.0f), t));
        __m256 norm = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(inv_rms),
                                                  _mm256_loadu_ps(x + i)),
                                    _mm256_loadu_ps(weight + i));
        _mm256_storeu_ps(out + i, k_finite_avx2(_mm256_mul_ps(norm,
                               _mm256_mul_ps(gelu, _mm256_loadu_ps(up + i)))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float in = WUBU_SQRT_2_OVER_PI_F * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + wubu_kfast_tanh_f32(in));
        out[i] = k_clamp_finite_f32(norm * (gelu * up[i]));
    }
}

WUBU_TARGET_AVX512 static void k_rms_geglu_avx512_fn(float inv_rms, const float *x,
                                                     const float *weight,
                                                     const float *gate, const float *up,
                                                     float *out, size_t n)
{
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 g3 = _mm512_mul_ps(_mm512_mul_ps(g, g), g);
        __m512 in = _mm512_mul_ps(_mm512_set1_ps(WUBU_SQRT_2_OVER_PI_F),
                                  _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), g3, g));
        __m512 t = k_tanh_avx512(in);
        __m512 gelu = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), g),
                                    _mm512_add_ps(_mm512_set1_ps(1.0f), t));
        __m512 norm = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(inv_rms),
                                                  _mm512_loadu_ps(x + i)),
                                    _mm512_loadu_ps(weight + i));
        _mm512_storeu_ps(out + i, k_finite_avx512(_mm512_mul_ps(norm,
                               _mm512_mul_ps(gelu, _mm512_loadu_ps(up + i)))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float in = WUBU_SQRT_2_OVER_PI_F * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + wubu_kfast_tanh_f32(in));
        out[i] = k_clamp_finite_f32(norm * (gelu * up[i]));
    }
}
#endif /* WUBU_KERNELS_X86 */

void wubu_kfast_tanh_vec_f32(const float *x, float *out, size_t n)
{
    if (!x || !out || n == 0u) return;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_tanh_vec_avx512_fn(x, out, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_tanh_vec_avx2_fn(x, out, n); return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) out[i] = wubu_kfast_tanh_f32(x[i]);
}

void wubu_kfast_atanh_vec_f32(const float *x, float *out, size_t n)
{
    if (!x || !out || n == 0u) return;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_atanh_vec_avx512_fn(x, out, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_atanh_vec_avx2_fn(x, out, n); return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) out[i] = wubu_kfast_atanh_f32(x[i]);
}

void wubu_kfast_acosh_vec_f32(const float *x, float *out, size_t n)
{
    if (!x || !out || n == 0u) return;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_acosh_vec_avx512_fn(x, out, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_acosh_vec_avx2_fn(x, out, n); return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) out[i] = wubu_kfast_acosh_f32(x[i]);
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_swiglu_avx2_fn(const float *gate, const float *up,
                                              float *out, size_t n)
{
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 e = k_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g));
        __m256 silu = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
        _mm256_storeu_ps(out + i,
            k_finite_avx2(_mm256_mul_ps(silu, _mm256_loadu_ps(up + i))));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] = k_clamp_finite_f32(up[i] * (g / (1.0f + wubu_kfast_exp_f32(-g))));
    }
}

WUBU_TARGET_AVX512 static void k_swiglu_avx512_fn(const float *gate, const float *up,
                                                  float *out, size_t n)
{
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 e = k_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), g));
        __m512 silu = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
        _mm512_storeu_ps(out + i,
            k_finite_avx512(_mm512_mul_ps(silu, _mm512_loadu_ps(up + i))));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] = k_clamp_finite_f32(up[i] * (g / (1.0f + wubu_kfast_exp_f32(-g))));
    }
}

WUBU_TARGET_AVX2 static void k_sigmoid_avx2_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 e = k_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), v));
        _mm256_storeu_ps(out + i, k_finite_avx2(
                         _mm256_div_ps(_mm256_set1_ps(1.0f),
                                       _mm256_add_ps(_mm256_set1_ps(1.0f), e))));
    }
    for (; i < n; i++)
        out[i] = k_clamp_finite_f32(1.0f / (1.0f + wubu_kfast_exp_f32(-x[i])));
}

WUBU_TARGET_AVX512 static void k_sigmoid_avx512_fn(const float *x, float *out, size_t n)
{
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 e = k_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), v));
        _mm512_storeu_ps(out + i, k_finite_avx512(
                         _mm512_div_ps(_mm512_set1_ps(1.0f),
                                       _mm512_add_ps(_mm512_set1_ps(1.0f), e))));
    }
    for (; i < n; i++)
        out[i] = k_clamp_finite_f32(1.0f / (1.0f + wubu_kfast_exp_f32(-x[i])));
}
#endif /* WUBU_KERNELS_X86 */

void wubu_kswiglu_f32(const float *gate, const float *up, float *out, size_t n)
{
    if (!gate || !up || !out || n == 0u) return;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_swiglu_avx512_fn(gate, up, out, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_swiglu_avx2_fn(gate, up, out, n); return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        wubu_kernel_scalar_transcendental_note();
        out[i] = k_clamp_finite_f32(up[i] * silu);
    }
}

void wubu_ksigmoid_f32(const float *x, float *out, size_t n)
{
    if (!x || !out || n == 0u) return;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_sigmoid_avx512_fn(x, out, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_sigmoid_avx2_fn(x, out, n); return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        wubu_kernel_scalar_transcendental_note();
        out[i] = k_clamp_finite_f32(1.0f / (1.0f + wubu_kfast_exp_f32(-x[i])));
    }
}

#if WUBU_KERNELS_X86
WUBU_TARGET_AVX2 static void k_swiglu_bwd_avx2_fn(const float *gate, const float *up,
                                                  const float *dm, float *dgate,
                                                  float *dup, size_t n)
{
    const __m256 ones = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 e = k_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g));
        __m256 sg = _mm256_div_ps(ones, _mm256_add_ps(ones, e));
        __m256 sl = _mm256_mul_ps(g, sg);
        __m256 dsl = _mm256_fmadd_ps(sl, _mm256_sub_ps(ones, sg), sg);
        __m256 m = _mm256_loadu_ps(dm + i);
        __m256 u = _mm256_loadu_ps(up + i);
        _mm256_storeu_ps(dup + i, k_finite_avx2(_mm256_mul_ps(m, sl)));
        _mm256_storeu_ps(dgate + i,
                         k_finite_avx2(_mm256_mul_ps(_mm256_mul_ps(m, u), dsl)));
    }
    for (; i < n; i++) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + wubu_kfast_exp_f32(-g));
        float sl = g * sg;
        float dsl = sg + sl * (1.0f - sg);
        float m = dm[i];
        dup[i] = k_clamp_finite_f32(m * sl);
        dgate[i] = k_clamp_finite_f32(m * up[i] * dsl);
    }
}

WUBU_TARGET_AVX512 static void k_swiglu_bwd_avx512_fn(const float *gate, const float *up,
                                                      const float *dm, float *dgate,
                                                      float *dup, size_t n)
{
    const __m512 ones = _mm512_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 e = k_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), g));
        __m512 sg = _mm512_div_ps(ones, _mm512_add_ps(ones, e));
        __m512 sl = _mm512_mul_ps(g, sg);
        __m512 dsl = _mm512_fmadd_ps(sl, _mm512_sub_ps(ones, sg), sg);
        __m512 m = _mm512_loadu_ps(dm + i);
        __m512 u = _mm512_loadu_ps(up + i);
        _mm512_storeu_ps(dup + i, k_finite_avx512(_mm512_mul_ps(m, sl)));
        _mm512_storeu_ps(dgate + i,
                         k_finite_avx512(_mm512_mul_ps(_mm512_mul_ps(m, u), dsl)));
    }
    for (; i < n; i++) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + wubu_kfast_exp_f32(-g));
        float sl = g * sg;
        float dsl = sg + sl * (1.0f - sg);
        float m = dm[i];
        dup[i] = k_clamp_finite_f32(m * sl);
        dgate[i] = k_clamp_finite_f32(m * up[i] * dsl);
    }
}

/* Fused RMSNorm-SwiGLU backward element pass. Reads x, weight, gate, up and dm
 * exactly once, evaluates sigmoid with the vectorized fast exp, accumulates the
 * dL/d(inv_rms) multiplier in double lanes, emits the gate/up/dx/dweight
 * partials, and then applies the rank-one inv_rms Jacobian correction to dx in
 * a second vectorized sweep that only touches x. */
WUBU_TARGET_AVX2 static void k_rms_swiglu_bwd_avx2_fn(
    float rrms, const float *x, const float *weight, const float *gate,
    const float *up, const float *dm, float *dgate, float *dup, float *dx,
    float *dweight, size_t n)
{
    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 vrrms = _mm256_set1_ps(rrms);
    __m256d acc_lo = _mm256_setzero_pd();
    __m256d acc_hi = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 e = k_exp_avx2(_mm256_sub_ps(zero, g));
        __m256 sg = _mm256_div_ps(ones, _mm256_add_ps(ones, e));
        __m256 sl = _mm256_mul_ps(g, sg);
        __m256 dsl = _mm256_fmadd_ps(sl, _mm256_sub_ps(ones, sg), sg);
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(weight + i);
        __m256 uv = _mm256_loadu_ps(up + i);
        __m256 m = _mm256_loadu_ps(dm + i);
        __m256 xw = _mm256_mul_ps(xv, wv);
        __m256 norm = _mm256_mul_ps(vrrms, xw);
        __m256 dnorm = _mm256_mul_ps(m, _mm256_mul_ps(sl, uv));
        __m256 dact = _mm256_mul_ps(m, norm);
        if (dgate)
            _mm256_storeu_ps(dgate + i,
                k_finite_avx2(_mm256_mul_ps(_mm256_mul_ps(dact, uv), dsl)));
        if (dup)
            _mm256_storeu_ps(dup + i, k_finite_avx2(_mm256_mul_ps(dact, sl)));
        if (dx)
            _mm256_storeu_ps(dx + i,
                k_finite_avx2(_mm256_mul_ps(_mm256_mul_ps(dnorm, vrrms), wv)));
        if (dweight)
            _mm256_storeu_ps(dweight + i,
                k_finite_avx2(_mm256_mul_ps(_mm256_mul_ps(dnorm, vrrms), xv)));
        __m256 prod = _mm256_mul_ps(dnorm, xw);
        acc_lo = _mm256_add_pd(acc_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(prod)));
        acc_hi = _mm256_add_pd(acc_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(prod, 1)));
    }
    double rrms_grad = k_hsum256d(_mm256_add_pd(acc_lo, acc_hi));
    for (; i < n; i++) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + wubu_kfast_exp_f32(-g));
        float sl = g * sg;
        float dsl = sg + sl * (1.0f - sg);
        float xi = x[i], wi = weight[i], ui = up[i], m = dm[i];
        float norm = (rrms * xi) * wi;
        float dnorm = m * (sl * ui);
        float dact = m * norm;
        if (dgate) dgate[i] = k_clamp_finite_f32((dact * ui) * dsl);
        if (dup) dup[i] = k_clamp_finite_f32(dact * sl);
        if (dx) dx[i] = k_clamp_finite_f32((dnorm * rrms) * wi);
        if (dweight) dweight[i] = k_clamp_finite_f32((dnorm * rrms) * xi);
        rrms_grad += (double)dnorm * (double)xi * (double)wi;
    }
    if (!isfinite(rrms_grad)) rrms_grad = 0.0;
    if (dx && rrms_grad != 0.0) {
        float corr = (float)(rrms_grad * (double)rrms * (double)rrms *
                             (double)rrms / (double)n);
        __m256 vcorr = _mm256_set1_ps(corr);
        size_t j = 0;
        for (; j + 7u < n; j += 8u) {
            __m256 d = _mm256_loadu_ps(dx + j);
            __m256 xv = _mm256_loadu_ps(x + j);
            _mm256_storeu_ps(dx + j,
                k_finite_avx2(_mm256_fnmadd_ps(vcorr, xv, d)));
        }
        for (; j < n; j++) dx[j] = k_clamp_finite_f32(dx[j] - corr * x[j]);
    }
}

WUBU_TARGET_AVX512 static void k_rms_swiglu_bwd_avx512_fn(
    float rrms, const float *x, const float *weight, const float *gate,
    const float *up, const float *dm, float *dgate, float *dup, float *dx,
    float *dweight, size_t n)
{
    const __m512 ones = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 vrrms = _mm512_set1_ps(rrms);
    __m512d acc_lo = _mm512_setzero_pd();
    __m512d acc_hi = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 e = k_exp_avx512(_mm512_sub_ps(zero, g));
        __m512 sg = _mm512_div_ps(ones, _mm512_add_ps(ones, e));
        __m512 sl = _mm512_mul_ps(g, sg);
        __m512 dsl = _mm512_fmadd_ps(sl, _mm512_sub_ps(ones, sg), sg);
        __m512 xv = _mm512_loadu_ps(x + i);
        __m512 wv = _mm512_loadu_ps(weight + i);
        __m512 uv = _mm512_loadu_ps(up + i);
        __m512 m = _mm512_loadu_ps(dm + i);
        __m512 xw = _mm512_mul_ps(xv, wv);
        __m512 norm = _mm512_mul_ps(vrrms, xw);
        __m512 dnorm = _mm512_mul_ps(m, _mm512_mul_ps(sl, uv));
        __m512 dact = _mm512_mul_ps(m, norm);
        if (dgate)
            _mm512_storeu_ps(dgate + i,
                k_finite_avx512(_mm512_mul_ps(_mm512_mul_ps(dact, uv), dsl)));
        if (dup)
            _mm512_storeu_ps(dup + i, k_finite_avx512(_mm512_mul_ps(dact, sl)));
        if (dx)
            _mm512_storeu_ps(dx + i,
                k_finite_avx512(_mm512_mul_ps(_mm512_mul_ps(dnorm, vrrms), wv)));
        if (dweight)
            _mm512_storeu_ps(dweight + i,
                k_finite_avx512(_mm512_mul_ps(_mm512_mul_ps(dnorm, vrrms), xv)));
        __m512 prod = _mm512_mul_ps(dnorm, xw);
        acc_lo = _mm512_add_pd(acc_lo,
            _mm512_cvtps_pd(_mm512_castps512_ps256(prod)));
        acc_hi = _mm512_add_pd(acc_hi,
            _mm512_cvtps_pd(_mm256_castpd_ps(
                _mm512_extractf64x4_pd(_mm512_castps_pd(prod), 1))));
    }
    double rrms_grad = k_hsum512d(_mm512_add_pd(acc_lo, acc_hi));
    for (; i < n; i++) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + wubu_kfast_exp_f32(-g));
        float sl = g * sg;
        float dsl = sg + sl * (1.0f - sg);
        float xi = x[i], wi = weight[i], ui = up[i], m = dm[i];
        float norm = (rrms * xi) * wi;
        float dnorm = m * (sl * ui);
        float dact = m * norm;
        if (dgate) dgate[i] = k_clamp_finite_f32((dact * ui) * dsl);
        if (dup) dup[i] = k_clamp_finite_f32(dact * sl);
        if (dx) dx[i] = k_clamp_finite_f32((dnorm * rrms) * wi);
        if (dweight) dweight[i] = k_clamp_finite_f32((dnorm * rrms) * xi);
        rrms_grad += (double)dnorm * (double)xi * (double)wi;
    }
    if (!isfinite(rrms_grad)) rrms_grad = 0.0;
    if (dx && rrms_grad != 0.0) {
        float corr = (float)(rrms_grad * (double)rrms * (double)rrms *
                             (double)rrms / (double)n);
        __m512 vcorr = _mm512_set1_ps(corr);
        size_t j = 0;
        for (; j + 15u < n; j += 16u) {
            __m512 d = _mm512_loadu_ps(dx + j);
            __m512 xv = _mm512_loadu_ps(x + j);
            _mm512_storeu_ps(dx + j,
                k_finite_avx512(_mm512_fnmadd_ps(vcorr, xv, d)));
        }
        for (; j < n; j++) dx[j] = k_clamp_finite_f32(dx[j] - corr * x[j]);
    }
}
#endif

void wubu_kswiglu_bwd_f32(const float *gate, const float *up, const float *dm,
                          float *dgate, float *dup, size_t n)
{
    if (!gate || !up || !dm || !dgate || !dup || n == 0u) return;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_swiglu_bwd_avx512_fn(gate, up, dm, dgate, dup, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_swiglu_bwd_avx2_fn(gate, up, dm, dgate, dup, n); return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + wubu_kfast_exp_f32(-g));
        float sl = g * sg;
        float dsl = sg + sl * (1.0f - sg);
        float m = dm[i];
        dup[i] = k_clamp_finite_f32(m * sl);
        dgate[i] = k_clamp_finite_f32(m * up[i] * dsl);
    }
}

void wubu_kgeglu_f32(const float *gate, const float *up, float *out, size_t n)
{
    if (!gate || !up || !out || n == 0u) return;
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float u = WUBU_SQRT_2_OVER_PI_F * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + wubu_kfast_tanh_f32(u));
        out[i] = k_clamp_finite_f32(up[i] * gelu);
    }
}

/* ========================================================================= */
/* W2500-2535: fused SIMD exp-sum + row softmax                              */
/* ========================================================================= */

WUBU_NO_VEC static float k_max_scalar_f32(const float *x, size_t n)
{
    float m = -FLT_MAX;
    for (size_t i = 0; i < n; i++) if (x[i] > m) m = x[i];
    return m;
}

WUBU_NO_VEC static double k_exp_sum_scalar(const float *x, float *out, size_t n)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        float e = (float)exp((double)x[i]);
        wubu_kernel_scalar_transcendental_note();
        out[i] = e;
        sum += (double)e;
    }
    return sum;
}

#if WUBU_KERNELS_X86
/* Double-precision exp evaluated with validated range reduction + degree-11
 * Taylor polynomial. Using double lanes here keeps softmax probabilities and
 * their analytic gradients numerically consistent with the scalar oracle. */
WUBU_TARGET_AVX2 static __m256d k_exp256_pd(__m256d x)
{
    const __m256d lo = _mm256_set1_pd(-700.0);
    const __m256d hi = _mm256_set1_pd(700.0);
    x = _mm256_min_pd(_mm256_max_pd(x, lo), hi);
    __m256d n = _mm256_round_pd(
        _mm256_mul_pd(x, _mm256_set1_pd(1.44269504088896340736)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(n, _mm256_set1_pd(0.69314718055994530942), x);
    __m256d p = _mm256_set1_pd(1.0 / 39916800.0);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    __m256i ni = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n));
    __m256i ex = _mm256_slli_epi64(_mm256_add_epi64(ni, _mm256_set1_epi64x(1023)), 52);
    return _mm256_mul_pd(p, _mm256_castsi256_pd(ex));
}

WUBU_TARGET_AVX512 static __m512d k_exp512_pd(__m512d x)
{
    x = _mm512_min_pd(_mm512_max_pd(x, _mm512_set1_pd(-700.0)),
                      _mm512_set1_pd(700.0));
    __m512d n = _mm512_roundscale_pd(
        _mm512_mul_pd(x, _mm512_set1_pd(1.44269504088896340736)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(n, _mm512_set1_pd(0.69314718055994530942), x);
    __m512d p = _mm512_set1_pd(1.0 / 39916800.0);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 3628800.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 362880.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    return _mm512_scalef_pd(p, n);
}

WUBU_TARGET_AVX2 static float k_max_avx2_f32(const float *x, size_t n)
{
    __m256 vmax = _mm256_set1_ps(-FLT_MAX);
    size_t i = 0;
    for (; i + 7u < n; i += 8u)
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
    float tmp[8];
    _mm256_storeu_ps(tmp, vmax);
    float m = -FLT_MAX;
    for (int k = 0; k < 8; k++) if (tmp[k] > m) m = tmp[k];
    for (; i < n; i++) if (x[i] > m) m = x[i];
    return m;
}

WUBU_TARGET_AVX512 static float k_max_avx512_f32(const float *x, size_t n)
{
    __m512 vmax = _mm512_set1_ps(-FLT_MAX);
    size_t i = 0;
    for (; i + 15u < n; i += 16u)
        vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(x + i));
    float m = _mm512_reduce_max_ps(vmax);
    for (; i < n; i++) if (x[i] > m) m = x[i];
    return m;
}

WUBU_TARGET_AVX2 static double k_exp_sum_avx2(const float *x, float *out, size_t n)
{
    double sum = 0.0;
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256d a = k_exp256_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i)));
        __m256d b = k_exp256_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i + 4u)));
        _mm_storeu_ps(out + i, _mm256_cvtpd_ps(a));
        _mm_storeu_ps(out + i + 4u, _mm256_cvtpd_ps(b));
        sum += k_hsum256d(a) + k_hsum256d(b);
    }
    for (; i < n; i++) {
        float e = (float)exp((double)x[i]);
        wubu_kernel_scalar_transcendental_note();
        out[i] = e;
        sum += (double)e;
    }
    return sum;
}

WUBU_TARGET_AVX512 static double k_exp_sum_avx512(const float *x, float *out, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512d a = k_exp512_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i)));
        __m512d b = k_exp512_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8u)));
        _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(a));
        _mm256_storeu_ps(out + i + 8u, _mm512_cvtpd_ps(b));
        acc = _mm512_add_pd(acc, _mm512_add_pd(a, b));
    }
    double sum = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) {
        float e = (float)exp((double)x[i]);
        wubu_kernel_scalar_transcendental_note();
        out[i] = e;
        sum += (double)e;
    }
    return sum;
}
#endif

static float k_max_f32(const float *x, size_t n)
{
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_max_avx512_f32(x, n);
    case WUBU_KERNEL_ISA_AVX2:    return k_max_avx2_f32(x, n);
    default: break;
    }
#endif
    return k_max_scalar_f32(x, n);
}

float wubu_kmax_f32(const float *x, size_t n)
{
    if (!x || n == 0u) return 0.0f;
    return k_max_f32(x, n);
}

double wubu_kexp_sum_f32(const float *x, float *out, size_t n)
{
    if (!x || !out || n == 0u) return 0.0;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_exp_sum_avx512(x, out, n);
    case WUBU_KERNEL_ISA_AVX2:    return k_exp_sum_avx2(x, out, n);
    default: break;
    }
#endif
    return k_exp_sum_scalar(x, out, n);
}

double wubu_kfused_exp_sum_f32(const float *x, float *out, size_t n,
                               float *out_max)
{
    if (out_max) *out_max = 0.0f;
    if (!x || !out || n == 0u) return 0.0;
    float mx = k_max_f32(x, n);
    if (out_max) *out_max = mx;
    if (!isfinite(mx)) {
        for (size_t i = 0; i < n; i++) out[i] = 0.0f;
        return 0.0;
    }
    for (size_t i = 0; i < n; i++) out[i] = x[i] - mx;
    return wubu_kexp_sum_f32(out, out, n);
}

double wubu_kfused_softmax_f32(const float *x, float *out, size_t n)
{
    if (!x || !out || n == 0u) return 0.0;
    float mx = 0.0f;
    double sum = wubu_kfused_exp_sum_f32(x, out, n, &mx);
    if (!isfinite(mx)) {
        float inv = 1.0f / (float)n;
        for (size_t i = 0; i < n; i++) out[i] = inv;
        return 0.0;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        float inv = 1.0f / (float)n;
        for (size_t i = 0; i < n; i++) out[i] = inv;
        return (double)mx;
    }
    float inv = (float)(1.0 / sum);
    for (size_t i = 0; i < n; i++) out[i] *= inv;
    wubu_kernel_scalar_transcendental_note();
    return (double)mx + log(sum);
}

static float k_rms_inv_from_x(const float *x, size_t n, float eps)
{
    eps = k_eps_floor_f32(eps);
    double sumsq = k_sumsq_f64(x, n);
    if (!isfinite(sumsq) || sumsq < 0.0) sumsq = 0.0;
    double mean = sumsq / (double)n + (double)eps;
    if (!(mean > 0.0) || !isfinite(mean)) mean = (double)FLT_MIN;
    float inv_rms = (float)(1.0 / sqrt(mean));
    return isfinite(inv_rms) ? inv_rms : 0.0f;
}

float wubu_kfused_rmsnorm_swiglu_f32_rrms(const float *x, const float *weight,
                                          const float *gate, const float *up,
                                          float *out, size_t n, float eps)
{
    if (!x || !weight || !gate || !up || !out || n == 0u) return 0.0f;
    uint64_t t0 = k_cycle_stamp();
    float inv_rms = k_rms_inv_from_x(x, n, eps);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_rms_swiglu_avx512_fn(inv_rms, x, weight, gate, up, out, n);
        goto done;
    case WUBU_KERNEL_ISA_AVX2:
        k_rms_swiglu_avx2_fn(inv_rms, x, weight, gate, up, out, n);
        goto done;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        out[i] = k_clamp_finite_f32(norm * (silu * up[i]));
    }
done:
    k_op_record(WUBU_KOP_RMSNORM_SWIGLU, n, t0, !isfinite(inv_rms));
    return inv_rms;
}

void wubu_kfused_rmsnorm_swiglu_f32(const float *x, const float *weight,
                                    const float *gate, const float *up,
                                    float *out, size_t n, float eps)
{
    (void)wubu_kfused_rmsnorm_swiglu_f32_rrms(x, weight, gate, up, out, n, eps);
}

void wubu_kfused_rmsnorm_geglu_f32(const float *x, const float *weight,
                                   const float *gate, const float *up,
                                   float *out, size_t n, float eps)
{
    if (!x || !weight || !gate || !up || !out || n == 0u) return;
    float inv_rms = k_rms_inv_from_x(x, n, eps);
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_rms_geglu_avx512_fn(inv_rms, x, weight, gate, up, out, n);
        return;
    case WUBU_KERNEL_ISA_AVX2:
        k_rms_geglu_avx2_fn(inv_rms, x, weight, gate, up, out, n);
        return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float in = WUBU_SQRT_2_OVER_PI_F * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + wubu_kfast_tanh_f32(in));
        out[i] = k_clamp_finite_f32(norm * (gelu * up[i]));
    }
}

/* Fused RMSNorm-SwiGLU backward reusing the saved reciprocal RMS from the
 * forward pass: gate/up/dm/x/weight are each read once per element (the
 * sigmoid is evaluated with the vectorized fast exp), the RMSNorm Jacobian is
 * folded in analytically, and dx gets its rank-one inv_rms correction in a
 * cache-hot second sweep over x alone. Any output pointer may be NULL. */
void wubu_kfused_rmsnorm_swiglu_bwd_f32(const float *x, const float *weight,
                                        const float *gate, const float *up,
                                        const float *dm, float rrms,
                                        float *dgate, float *dup,
                                        float *dx, float *dweight, size_t n)
{
    if (!x || !weight || !gate || !up || !dm || n == 0u) return;
    uint64_t t0 = k_cycle_stamp();
    if (!isfinite(rrms)) rrms = 0.0f;
#if WUBU_KERNELS_X86
    switch (k_get_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_rms_swiglu_bwd_avx512_fn(rrms, x, weight, gate, up, dm,
                                   dgate, dup, dx, dweight, n);
        k_op_record(WUBU_KOP_RMSNORM_SWIGLU_BWD, n, t0, false);
        return;
    case WUBU_KERNEL_ISA_AVX2:
        k_rms_swiglu_bwd_avx2_fn(rrms, x, weight, gate, up, dm,
                                 dgate, dup, dx, dweight, n);
        k_op_record(WUBU_KOP_RMSNORM_SWIGLU_BWD, n, t0, false);
        return;
    default: break;
    }
#endif
    double rrms_grad = 0.0;
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + wubu_kfast_exp_f32(-g));
        float sl = g * sg;
        float dsl = sg + sl * (1.0f - sg);
        float xi = x[i], wi = weight[i], ui = up[i], m = dm[i];
        float norm = (rrms * xi) * wi;
        float dnorm = m * (sl * ui);
        float dact = m * norm;
        if (dgate) dgate[i] = k_clamp_finite_f32((dact * ui) * dsl);
        if (dup) dup[i] = k_clamp_finite_f32(dact * sl);
        if (dx) dx[i] = k_clamp_finite_f32((dnorm * rrms) * wi);
        if (dweight) dweight[i] = k_clamp_finite_f32((dnorm * rrms) * xi);
        rrms_grad += (double)dnorm * (double)xi * (double)wi;
    }
    if (!isfinite(rrms_grad)) rrms_grad = 0.0;
    if (dx && rrms_grad != 0.0) {
        float corr = (float)(rrms_grad * (double)rrms * (double)rrms *
                             (double)rrms / (double)n);
        for (size_t i = 0; i < n; i++)
            dx[i] = k_clamp_finite_f32(dx[i] - corr * x[i]);
    }
    k_op_record(WUBU_KOP_RMSNORM_SWIGLU_BWD, n, t0, false);
}

/* ========================================================================= */
/* Built-in kernel self-check: brute-force differential oracles + malformed-  */
/* input fuzz corpus. Executed once per process from the dispatch prologue so */
/* every gate that touches the kernels exercises the checks. Each family is   */
/* compared against an independent double-precision reference over several    */
/* deterministic seeds.                                                       */
/* ========================================================================= */

enum { KSC_N = 512, KSC_SEEDS = 4, KSC_FD_SAMPLES = 4 };

static uint64_t ksc_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float ksc_uniform(uint64_t *s, float lo, float hi)
{
    double u = (double)(ksc_next(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

/* Independent half-precision decode used by the quantization oracles. */
static double ksc_f16_double(uint16_t h)
{
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    int mant = h & 0x3FF;
    double v;
    if (exp == 0) v = ldexp((double)mant, -24);
    else if (exp == 31) v = mant ? 0.0 : HUGE_VAL;
    else v = ldexp((double)(mant + 1024), exp - 25);
    return sign ? -v : v;
}

/* Independent Q4_K sub-block scale/min decode. */
static void ksc_q4_scale_min(int j, const uint8_t *q, int *d, int *m)
{
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/* Relative tolerance with a small absolute floor so cancellation to near-zero
 * gradients does not turn into a spurious relative-error failure. */
static bool ksc_ok(float got, double ref, double rtol)
{
    return fabs((double)got - ref) <= rtol * fabs(ref) + 1e-7;
}

static bool ksc_all_finite(const float *v, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) return false;
    }
    return true;
}

static double ksc_fused_loss(const float *x, const float *w, const float *g,
                             const float *u, const float *dm, float eps)
{
    float tmp[KSC_N];
    wubu_kfused_rmsnorm_swiglu_f32(x, w, g, u, tmp, KSC_N, eps);
    double s = 0.0;
    for (size_t i = 0; i < KSC_N; i++) s += (double)dm[i] * (double)tmp[i];
    return s;
}

int wubu_kernels_self_check(uint64_t seed, size_t *out_failures)
{
    size_t fails = 0;
    float x[KSC_N], w[KSC_N], gate[KSC_N], up[KSC_N], dm[KSC_N];
    float out[KSC_N], dgate[KSC_N], dup[KSC_N], dx[KSC_N], dw[KSC_N];
    float deq[KSC_N];
    WuBuBlockQ8_0 q8[KSC_N / WUBU_QK32];
    WuBuBlockQ4_K q4[KSC_N / WUBU_QK_K];
    const float eps = 1e-5f;

    for (int r = 0; r < KSC_SEEDS; r++) {
        uint64_t s = seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(r + 1));
        if (s == 0u) s = 0x243f6a8885a308d3ull;
        for (size_t i = 0; i < KSC_N; i++) {
            x[i] = ksc_uniform(&s, -2.0f, 2.0f);
            w[i] = ksc_uniform(&s, 0.5f, 1.5f);
            gate[i] = ksc_uniform(&s, -4.0f, 4.0f);
            up[i] = ksc_uniform(&s, -1.0f, 1.0f);
            dm[i] = ksc_uniform(&s, -0.5f, 0.5f);
        }

        /* --- RMSNorm forward: reciprocal RMS + output brute-force oracle --- */
        double ss = 0.0;
        for (size_t i = 0; i < KSC_N; i++) ss += (double)x[i] * (double)x[i];
        double inv = 1.0 / sqrt(ss / (double)KSC_N + (double)eps);
        float rrms = wubu_krmsnorm_f32_rrms(x, w, out, KSC_N, eps);
        if (!ksc_ok(rrms, inv, 1e-4)) fails++;
        wubu_krmsnorm_f32(x, w, out, KSC_N, eps);
        for (size_t i = 0; i < KSC_N; i++) {
            double ref = inv * (double)x[i] * (double)w[i];
            if (!ksc_ok(out[i], ref, 1e-4)) fails++;
        }

        /* --- fused RMSNorm+SwiGLU forward oracle --- */
        wubu_kfused_rmsnorm_swiglu_f32(x, w, gate, up, out, KSC_N, eps);
        for (size_t i = 0; i < KSC_N; i++) {
            double g = gate[i];
            double silu = g / (1.0 + exp(-g));
            double ref = inv * (double)x[i] * (double)w[i] * silu * (double)up[i];
            if (!ksc_ok(out[i], ref, 1e-4)) fails++;
        }

        /* --- SwiGLU backward oracle (double analytic + finite difference) --- */
        wubu_kswiglu_bwd_f32(gate, up, dm, dgate, dup, KSC_N);
        for (size_t i = 0; i < KSC_N; i++) {
            double g = gate[i];
            double sg = 1.0 / (1.0 + exp(-g));
            double sl = g * sg;
            double dsl = sg + sl * (1.0 - sg);
            double rdg = (double)dm[i] * (double)up[i] * dsl;
            double rdu = (double)dm[i] * sl;
            if (!ksc_ok(dgate[i], rdg, 1e-4)) fails++;
            if (!ksc_ok(dup[i], rdu, 1e-4)) fails++;
        }
        for (int t = 0; t < KSC_FD_SAMPLES; t++) {
            size_t j = (size_t)(t + 1) * (KSC_N / (KSC_FD_SAMPLES + 1u));
            double h = 1e-2 * (0.1 + fabs((double)gate[j]));
            float keep = gate[j];
            gate[j] = (float)((double)keep + h);
            wubu_kswiglu_f32(gate, up, out, KSC_N);
            double lp = 0.0;
            for (size_t i = 0; i < KSC_N; i++) lp += (double)dm[i] * (double)out[i];
            gate[j] = (float)((double)keep - h);
            wubu_kswiglu_f32(gate, up, out, KSC_N);
            double lm = 0.0;
            for (size_t i = 0; i < KSC_N; i++) lm += (double)dm[i] * (double)out[i];
            gate[j] = keep;
            double fd = (lp - lm) / (2.0 * h);
            if (fabs(fd - (double)dgate[j]) > 1e-2 * (1.0 + fabs(fd))) fails++;
        }

        /* --- fused RMSNorm+SwiGLU backward oracle ------------------------- */
        wubu_kfused_rmsnorm_swiglu_bwd_f32(x, w, gate, up, dm, rrms,
                                           dgate, dup, dx, dw, KSC_N);
        double rg = 0.0;
        for (size_t i = 0; i < KSC_N; i++) {
            double g = gate[i];
            double sg = 1.0 / (1.0 + exp(-g));
            double sl = g * sg;
            double dnorm = (double)dm[i] * sl * (double)up[i];
            rg += dnorm * (double)x[i] * (double)w[i];
        }
        double corr = rg * inv * inv * inv / (double)KSC_N;
        for (size_t i = 0; i < KSC_N; i++) {
            double g = gate[i];
            double sg = 1.0 / (1.0 + exp(-g));
            double sl = g * sg;
            double dsl = sg + sl * (1.0 - sg);
            double norm = inv * (double)x[i] * (double)w[i];
            double dnorm = (double)dm[i] * sl * (double)up[i];
            double dact = (double)dm[i] * norm;
            double rdg = dact * (double)up[i] * dsl;
            double rdu = dact * sl;
            double rdx = dnorm * inv * (double)w[i] - corr * (double)x[i];
            double rdw = dnorm * inv * (double)x[i];
            if (!ksc_ok(dgate[i], rdg, 1e-4)) fails++;
            if (!ksc_ok(dup[i], rdu, 1e-4)) fails++;
            if (!ksc_ok(dx[i], rdx, 1e-4)) fails++;
            if (!ksc_ok(dw[i], rdw, 1e-4)) fails++;
        }
        for (int t = 0; t < KSC_FD_SAMPLES; t++) {
            size_t j = (size_t)(t + 1) * (KSC_N / (KSC_FD_SAMPLES + 1u));
            double h = 1e-2 * (0.1 + fabs((double)x[j]));
            float keep = x[j];
            x[j] = (float)((double)keep + h);
            double lp = ksc_fused_loss(x, w, gate, up, dm, eps);
            x[j] = (float)((double)keep - h);
            double lm = ksc_fused_loss(x, w, gate, up, dm, eps);
            x[j] = keep;
            double fd = (lp - lm) / (2.0 * h);
            if (fabs(fd - (double)dx[j]) > 1e-2 * (1.0 + fabs(fd))) fails++;

            h = 1e-2 * (0.1 + fabs((double)w[j]));
            keep = w[j];
            w[j] = (float)((double)keep + h);
            lp = ksc_fused_loss(x, w, gate, up, dm, eps);
            w[j] = (float)((double)keep - h);
            lm = ksc_fused_loss(x, w, gate, up, dm, eps);
            w[j] = keep;
            fd = (lp - lm) / (2.0 * h);
            if (fabs(fd - (double)dw[j]) > 1e-2 * (1.0 + fabs(fd))) fails++;
        }

        /* --- Q8_0 quantization + dequantization + dot oracle -------------- */
        if (wubu_kquantize_q8_0(x, q8, KSC_N) != WUBU_KQ_OK) fails++;
        if (wubu_kdequantize_q8_0(q8, deq, KSC_N) != WUBU_KQ_OK) fails++;
        for (size_t b = 0; b < KSC_N / WUBU_QK32; b++) {
            double d = ksc_f16_double(q8[b].d);
            for (size_t i = 0; i < WUBU_QK32; i++) {
                double ref = (double)q8[b].qs[i] * d;
                if (!ksc_ok(deq[b * WUBU_QK32 + i], ref, 1e-5)) fails++;
            }
        }
        double dotq = 0.0;
        for (size_t i = 0; i < KSC_N; i++) dotq += (double)deq[i] * (double)x[i];
        if (!ksc_ok(wubu_kdot_q8_0(q8, x, KSC_N), dotq, 1e-4)) fails++;

        /* --- Q4_K quantization + dequantization + dot oracle -------------- */
        if (wubu_kquantize_q4_k(x, q4, KSC_N) != WUBU_KQ_OK) fails++;
        if (wubu_kdequantize_q4_k(q4, deq, KSC_N) != WUBU_KQ_OK) fails++;
        for (size_t b = 0; b < KSC_N / WUBU_QK_K; b++) {
            double d = ksc_f16_double(q4[b].d);
            double dmin = ksc_f16_double(q4[b].dmin);
            for (int j = 0; j < 8; j++) {
                int sc = 0, mn = 0;
                ksc_q4_scale_min(j, q4[b].scales, &sc, &mn);
                double ds = d * (double)sc;
                double dmn = dmin * (double)mn;
                int chunk = j / 2;
                int high = j & 1;
                for (int i = 0; i < 32; i++) {
                    int byte = q4[b].qs[chunk * 32 + i];
                    int qv = high ? (byte >> 4) : (byte & 0x0F);
                    double ref = ds * (double)qv - dmn;
                    size_t idx = b * WUBU_QK_K + (size_t)j * 32u + (size_t)i;
                    if (!ksc_ok(deq[idx], ref, 1e-5)) fails++;
                }
            }
        }
        double dot4 = 0.0;
        for (size_t i = 0; i < KSC_N; i++) dot4 += (double)deq[i] * (double)x[i];
        if (!ksc_ok(wubu_kdot_q4_k(q4, x, KSC_N), dot4, 1e-4)) fails++;

        /* --- fused dot-axpy-norm oracle ----------------------------------- */
        {
            float yin[KSC_N], yv[KSC_N];
            for (size_t i = 0; i < KSC_N; i++) {
                yin[i] = ksc_uniform(&s, -1.0f, 1.0f);
                yv[i] = yin[i];
            }
            float dot_out = 0.0f, norm_out = 0.0f;
            wubu_kdot_axpy_norm_f32(0.5f, x, gate, up, yv, KSC_N,
                                    &dot_out, &norm_out);
            double dref = 0.0, nref = 0.0;
            for (size_t i = 0; i < KSC_N; i++) {
                dref += (double)x[i] * (double)gate[i];
                double yr = (double)yin[i] + 0.5 * (double)up[i];
                nref += yr * yr;
                if (!ksc_ok(yv[i], yr, 1e-4)) fails++;
            }
            if (!ksc_ok(dot_out, dref, 1e-4)) fails++;
            if (!ksc_ok(norm_out, nref, 1e-4)) fails++;
        }

        /* --- f32 primitive brute-force oracles ---------------------------- */
        {
            double dref = 0.0, nref = 0.0, vref = 0.0;
            for (size_t i = 0; i < KSC_N; i++) {
                dref += (double)x[i] * (double)gate[i];
                nref += (double)x[i] * (double)x[i];
                vref += (double)gate[i] * (double)gate[i];
            }
            if (!ksc_ok(wubu_kdot_f32(x, gate, KSC_N), dref, 1e-4)) fails++;
            if (!ksc_ok(wubu_knorm2_f32(x, KSC_N), nref, 1e-4)) fails++;
            float uu = 0.0f, vv = 0.0f, uv = 0.0f;
            wubu_kdot3_f32(x, gate, KSC_N, &uu, &vv, &uv);
            if (!ksc_ok(uu, nref, 1e-4) || !ksc_ok(vv, vref, 1e-4) ||
                !ksc_ok(uv, dref, 1e-4)) fails++;
            float axin[KSC_N], axout[KSC_N];
            for (size_t i = 0; i < KSC_N; i++) {
                axin[i] = ksc_uniform(&s, -1.0f, 1.0f);
                axout[i] = axin[i];
            }
            wubu_kaxpy_f32(0.75f, x, axout, KSC_N);
            for (size_t i = 0; i < KSC_N; i++) {
                if (!ksc_ok(axout[i], (double)axin[i] + 0.75 * (double)x[i], 1e-4))
                    fails++;
            }
            if (wubu_kdot_f32(x, gate, 0u) != 0.0f) fails++;
            if (wubu_knorm2_f32(x, 0u) != 0.0f) fails++;
        }

        /* --- GEMM single-block + cache-blocked brute-force oracle -------- */
        {
            enum { GM = 13, GN = 19, GK = 37 };
            float ga[GM * GK], gb[GK * GN], gc[GM * GN], gd[GM * GN];
            double gref[GM * GN];
            for (size_t i = 0; i < GM * GK; i++) ga[i] = ksc_uniform(&s, -1.0f, 1.0f);
            for (size_t i = 0; i < GK * GN; i++) gb[i] = ksc_uniform(&s, -1.0f, 1.0f);
            for (size_t i = 0; i < GM * GN; i++) gc[i] = gd[i] = 0.0f;
            for (size_t i = 0; i < GM; i++) {
                for (size_t j = 0; j < GN; j++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < GK; k++)
                        acc += (double)ga[i * GK + k] * (double)gb[k * GN + j];
                    gref[i * GN + j] = acc;
                }
            }
            if (wubu_kmatmul_f32(GM, GN, GK, ga, false, gb, false, gc, false) != 0)
                fails++;
            for (size_t i = 0; i < GM * GN; i++)
                if (!ksc_ok(gc[i], gref[i], 1e-4)) fails++;
            WuBuKGemmCfg gcfg;
            if (wubu_kgemm_tile_shape(GM, GN, GK, 4096u, 65536u, &gcfg) != 0) fails++;
            if (wubu_kcached_gemm_f32(GM, GN, GK, ga, false, gb, false, gd,
                                      false, &gcfg) != 0) fails++;
            for (size_t i = 0; i < GM * GN; i++)
                if (!ksc_ok(gd[i], gref[i], 1e-4)) fails++;
        }

        /* --- quantized matvec brute-force oracle ------------------------- */
        {
            enum { VM = 7, VK = 256 };
            float vm_w[VM * VK], vm_x[VK], vm_y[VM];
            float vm_deq[VM * VK];
            double vm_ref[VM];
            WuBuBlockQ8_0 vm_q8[VM * (VK / WUBU_QK32)];
            WuBuBlockQ4_K vm_q4[VM * (VK / WUBU_QK_K)];
            WuBuBlockFP16 vm_fp[VM * (VK / WUBU_QK32)];
            WuBuBlockQ8Vnni4 vm_vn[VM * (VK / WUBU_QK32)];
            for (size_t i = 0; i < VM * VK; i++) vm_w[i] = ksc_uniform(&s, -1.0f, 1.0f);
            for (size_t i = 0; i < VK; i++) vm_x[i] = ksc_uniform(&s, -1.0f, 1.0f);
            if (wubu_kquantize_q8_0(vm_w, vm_q8, VM * VK) != WUBU_KQ_OK) fails++;
            if (wubu_kquantize_q4_k(vm_w, vm_q4, VM * VK) != WUBU_KQ_OK) fails++;
            if (wubu_kquantize_fp16(vm_w, vm_fp, VM * VK) != WUBU_KQ_OK) fails++;
            if (wubu_kpack_q8_0_vnni4(vm_q8, vm_vn, VM * VK) != WUBU_KQ_OK) fails++;
            for (int pass = 0; pass < 4; pass++) {
                if (pass == 0 && wubu_kdequantize_q8_0(vm_q8, vm_deq, VM * VK) != WUBU_KQ_OK)
                    fails++;
                if (pass == 1 && wubu_kdequantize_q4_k(vm_q4, vm_deq, VM * VK) != WUBU_KQ_OK)
                    fails++;
                if (pass == 2 && wubu_kdequantize_fp16(vm_fp, vm_deq, VM * VK) != WUBU_KQ_OK)
                    fails++;
                if (pass == 3 && wubu_kdequantize_q8_0(vm_q8, vm_deq, VM * VK) != WUBU_KQ_OK)
                    fails++;
                for (size_t r = 0; r < VM; r++) {
                    if (pass == 3) {
                        /* VNNI4 path quantizes each 32-element activation
                         * block to 8-bit unsigned codes; mirror that
                         * reference in double precision. */
                        double acc = 0.0;
                        for (size_t blk = 0; blk < VK / WUBU_QK32; blk++) {
                            const float *xp = vm_x + blk * WUBU_QK32;
                            float amax = 0.0f;
                            for (size_t i = 0; i < WUBU_QK32; i++)
                                if (fabsf(xp[i]) > amax) amax = fabsf(xp[i]);
                            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                            double dx = (amax > 0.0f)
                                ? (double)(amax / 127.0f) : 0.0;
                            for (size_t i = 0; i < WUBU_QK32; i++) {
                                long q = (amax > 0.0f) ? lrintf(xp[i] * inv) : 0;
                                if (q > 127) q = 127;
                                if (q < -127) q = -127;
                                acc += (double)vm_deq[r * VK + blk * WUBU_QK32 + i] *
                                       ((double)q * dx);
                            }
                        }
                        vm_ref[r] = acc;
                    } else {
                        double acc = 0.0;
                        for (size_t i = 0; i < VK; i++)
                            acc += (double)vm_deq[r * VK + i] * (double)vm_x[i];
                        vm_ref[r] = acc;
                    }
                }
                int rc;
                if (pass == 0)
                    rc = wubu_kmatvec_q8_0(vm_q8, vm_x, vm_y, VM, VK, false);
                else if (pass == 1)
                    rc = wubu_kmatvec_q4_k(vm_q4, vm_x, vm_y, VM, VK, false);
                else if (pass == 2)
                    rc = wubu_kmatvec_fp16(vm_fp, vm_x, vm_y, VM, VK, false);
                else
                    rc = wubu_kmatvec_q8_0_vnni4(vm_vn, vm_x, vm_y, VM, VK, false);
                if (rc != 0) fails++;
                for (size_t r = 0; r < VM; r++)
                    if (!ksc_ok(vm_y[r], vm_ref[r], 1e-4)) fails++;
            }
        }

        /* --- hyperbolic Mobius / transport / exp-map oracles ------------- */
        {
            enum { HD = 64 };
            float hu[HD], hv[HD], hx[HD], hy[HD], ho[HD], ho2[HD];
            for (size_t i = 0; i < HD; i++) {
                hu[i] = ksc_uniform(&s, -0.02f, 0.02f);
                hv[i] = ksc_uniform(&s, -0.02f, 0.02f);
                hx[i] = ksc_uniform(&s, -0.02f, 0.02f);
                hy[i] = ksc_uniform(&s, -0.02f, 0.02f);
            }
            const double hc = 0.7;
            double uu = 0.0, vv = 0.0, uv = 0.0;
            for (size_t i = 0; i < HD; i++) {
                uu += (double)hu[i] * (double)hu[i];
                vv += (double)hv[i] * (double)hv[i];
                uv += (double)hu[i] * (double)hv[i];
            }
            double den = 1.0 + 2.0 * hc * uv + hc * hc * uu * vv;
            double ma = (1.0 + 2.0 * hc * uv + hc * vv) / den;
            double mb = (1.0 - hc * uu) / den;
            double mn2 = 0.0;
            wubu_kmobius_add_f32((float)hc, hu, hv, ho, HD);
            for (size_t i = 0; i < HD; i++) {
                double ref = ma * (double)hu[i] + mb * (double)hv[i];
                if (!ksc_ok(ho[i], ref, 1e-4)) fails++;
                mn2 += ref * ref;
            }
            float got_n2 = wubu_kmobius_add_norm2_f32((float)hc, hu, hv, ho2, HD);
            if (!ksc_ok(got_n2, mn2, 1e-4)) fails++;
            for (size_t i = 0; i < HD; i++)
                if (!ksc_ok(ho2[i], (double)ho[i], 1e-4)) fails++;

            /* Fused Mobius add + norm2 + exp_0: max abs error <= 1e-5. */
            float got_ne = wubu_kmobius_add_norm2_exp_f32((float)hc, hu, hv,
                                                          ho2, HD);
            double hsc = sqrt(hc);
            double hrn = sqrt(mn2);
            double expf = (hsc * hrn < 1e-12) ? 1.0 : tanh(hsc * hrn) / (hsc * hrn);
            double ne_n2 = 0.0;
            for (size_t i = 0; i < HD; i++) {
                double ref = expf * (ma * (double)hu[i] + mb * (double)hv[i]);
                ne_n2 += ref * ref;
                if (fabs((double)ho2[i] - ref) > 1e-5f) fails++;
            }
            if (fabs((double)got_ne - ne_n2) > 1e-5) fails++;

            double vn = sqrt(uu);
            double sc = sqrt(hc);
            double ef = (sc * vn < 1e-12) ? 1.0 : tanh(sc * vn) / (sc * vn);
            wubu_kexp_map_zero_f32((float)hc, hu, ho, HD);
            for (size_t i = 0; i < HD; i++)
                if (!ksc_ok(ho[i], ef * (double)hu[i], 1e-4)) fails++;

            double xx = 0.0, yy = 0.0, xy = 0.0, xv = 0.0, yv = 0.0;
            for (size_t i = 0; i < HD; i++) {
                xx += (double)hx[i] * (double)hx[i];
                yy += (double)hy[i] * (double)hy[i];
                xy += (double)hx[i] * (double)hy[i];
                xv += (double)hx[i] * (double)hu[i];
                yv += (double)hy[i] * (double)hu[i];
            }
            double c2 = hc * hc;
            double tuv = -xy, tuw = yv, tvw = -xv;
            double tA = -c2 * tuw * xx + hc * tvw + 2.0 * c2 * tuv * tvw;
            double tB = -c2 * tvw * yy - hc * tuw;
            double tD = 1.0 + 2.0 * hc * tuv + c2 * xx * yy;
            double ratio = (2.0 / (1.0 - hc * xx)) / (2.0 / (1.0 - hc * yy));
            double pa = ratio;
            double pb = ratio * (2.0 * tA / tD);
            double pg = ratio * (-2.0 * tB / tD);
            wubu_kparallel_transport_f32((float)hc, hx, hy, hu, ho, HD);
            for (size_t i = 0; i < HD; i++) {
                double ref = pa * (double)hu[i] + pb * (double)hy[i] +
                             pg * (double)hx[i];
                if (!ksc_ok(ho[i], ref, 1e-4)) fails++;
            }
        }

        /* --- blocked int8 GEMM oracle (non-multiple M/N/K tails) ---------- */
        {
            enum { IM = 13, IN = 19, IK = 37 };
            uint8_t ia[IM * IK];
            int8_t ib[IN * IK];
            int32_t ic[IM * IN];
            for (size_t i = 0; i < IM * IK; i++)
                ia[i] = (uint8_t)((i * 37u + 11u) % 251u);
            for (size_t i = 0; i < IN * IK; i++)
                ib[i] = (int8_t)((int)((i * 53u + 7u) % 251u) - 125);
            if (wubu_kint8_gemm_f32(IM, IN, IK, ia, IK, ib, IK, ic, false) != 0)
                fails++;
            for (size_t i = 0; i < IM; i++) {
                for (size_t j = 0; j < IN; j++) {
                    int64_t ref = 0;
                    for (size_t k = 0; k < IK; k++)
                        ref += (int64_t)ia[i * IK + k] * (int64_t)ib[j * IK + k];
                    if ((int64_t)ic[i * IN + j] != ref) fails++;
                }
            }
            /* Second shape spans multiple KC blocks and a partial epilogue. */
            enum { JM = 7, JN = 10, JK = 300 };
            uint8_t ja[JM * JK];
            int8_t jb[JN * JK];
            int32_t jc[JM * JN];
            for (size_t i = 0; i < JM * JK; i++)
                ja[i] = (uint8_t)((i * 29u + 3u) % 256u);
            for (size_t i = 0; i < JN * JK; i++)
                jb[i] = (int8_t)((int)((i * 41u + 5u) % 255u) - 127);
            if (wubu_kint8_gemm_f32(JM, JN, JK, ja, JK, jb, JK, jc, false) != 0)
                fails++;
            for (size_t i = 0; i < JM; i++) {
                for (size_t j = 0; j < JN; j++) {
                    int64_t ref = 0;
                    for (size_t k = 0; k < JK; k++)
                        ref += (int64_t)ja[i * JK + k] * (int64_t)jb[j * JK + k];
                    if ((int64_t)jc[i * JN + j] != ref) fails++;
                }
            }
        }
    }

    /* --- deterministic malformed-input fuzz corpus ----------------------- */
    {
        float nan_buf[KSC_N], inf_buf[KSC_N], big_buf[KSC_N];
        memcpy(nan_buf, x, sizeof(x));
        memcpy(inf_buf, x, sizeof(x));
        memcpy(big_buf, x, sizeof(x));
        nan_buf[3] = NAN;
        inf_buf[7] = INFINITY;
        big_buf[5] = 1e30f;

        /* NULL / empty / misaligned lengths return structured errors. */
        if (wubu_kquantize_q8_0(NULL, q8, KSC_N) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kquantize_q8_0(x, NULL, KSC_N) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kquantize_q8_0(x, q8, 0u) != WUBU_KQ_OK) fails++;
        if (wubu_kquantize_q8_0(x, q8, 17u) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kquantize_q4_k(NULL, q4, KSC_N) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kquantize_q4_k(x, q4, 17u) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kdequantize_q4_k(NULL, deq, KSC_N) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kdequantize_q4_k(q4, deq, 17u) != WUBU_KQ_ERR_INVALID) fails++;

        /* NaN / Inf sources are rejected with the non-finite code and leave
         * no non-finite block metadata behind. */
        if (wubu_kquantize_q8_0(nan_buf, q8, KSC_N) != WUBU_KQ_ERR_NONFINITE) fails++;
        if (wubu_kquantize_q4_k(nan_buf, q4, KSC_N) != WUBU_KQ_ERR_NONFINITE) fails++;
        if (wubu_kquantize_q4_k(inf_buf, q4, KSC_N) != WUBU_KQ_ERR_NONFINITE) fails++;
        for (size_t b = 0; b < KSC_N / WUBU_QK32; b++) {
            if (!isfinite(ksc_f16_double(q8[b].d))) fails++;
        }
        for (size_t b = 0; b < KSC_N / WUBU_QK_K; b++) {
            if (!isfinite(ksc_f16_double(q4[b].d))) fails++;
            if (!isfinite(ksc_f16_double(q4[b].dmin))) fails++;
        }

        /* Non-finite activations never propagate through the numeric paths. */
        if (!isfinite(wubu_kdot_q8_0(q8, nan_buf, KSC_N))) fails++;
        if (!isfinite(wubu_kdot_q4_k(q4, nan_buf, KSC_N))) fails++;
        if (!isfinite(wubu_kdot_q4_k(q4, inf_buf, KSC_N))) fails++;
        if (wubu_kdot_q4_k(q4, nan_buf, 17u) != 0.0f) fails++;

        wubu_krmsnorm_f32(nan_buf, w, out, KSC_N, eps);
        if (!ksc_all_finite(out, KSC_N)) fails++;
        wubu_kfused_rmsnorm_swiglu_f32(nan_buf, w, gate, up, out, KSC_N, eps);
        if (!ksc_all_finite(out, KSC_N)) fails++;
        wubu_kfused_rmsnorm_swiglu_bwd_f32(nan_buf, w, nan_buf, up, dm, 1.0f,
                                           dgate, dup, dx, dw, KSC_N);
        if (!ksc_all_finite(dgate, KSC_N) || !ksc_all_finite(dup, KSC_N) ||
            !ksc_all_finite(dx, KSC_N) || !ksc_all_finite(dw, KSC_N)) fails++;
        wubu_kswiglu_bwd_f32(nan_buf, up, dm, dgate, dup, KSC_N);
        if (!ksc_all_finite(dgate, KSC_N) || !ksc_all_finite(dup, KSC_N)) fails++;
        wubu_kdot_axpy_norm_f32(0.5f, nan_buf, gate, up, out, KSC_N, NULL, NULL);
        if (!ksc_all_finite(out, KSC_N)) fails++;

        /* Extreme finite magnitudes saturate instead of emitting Inf/NaN. */
        if (wubu_kquantize_q8_0(big_buf, q8, KSC_N) != WUBU_KQ_OK) fails++;
        if (wubu_kdequantize_q8_0(q8, deq, KSC_N) != WUBU_KQ_OK) fails++;
        if (!ksc_all_finite(deq, KSC_N)) fails++;
        if (wubu_kquantize_q4_k(big_buf, q4, KSC_N) != WUBU_KQ_OK) fails++;
        if (wubu_kdequantize_q4_k(q4, deq, KSC_N) != WUBU_KQ_OK) fails++;
        if (!ksc_all_finite(deq, KSC_N)) fails++;

        /* Randomised malformed corpus: deterministic lengths plus poisoned
         * lanes, every output must stay finite. */
        const float poisons[5] = {NAN, INFINITY, -INFINITY, 1e30f, -1e30f};
        for (int r = 0; r < KSC_SEEDS; r++) {
            uint64_t s = seed ^ (0x517cc1b727220a95ull * (uint64_t)(r + 1));
            if (s == 0u) s = 0x13198a2e03707344ull;
            size_t len = (size_t)(32 * (1 + r));
            for (size_t i = 0; i < len; i++) x[i] = ksc_uniform(&s, -1.0f, 1.0f);
            size_t pos = (size_t)(ksc_next(&s) % len);
            x[pos] = poisons[(size_t)(ksc_next(&s) % 5u)];
            int want = isfinite(x[pos]) ? WUBU_KQ_OK : WUBU_KQ_ERR_NONFINITE;
            int rc = wubu_kquantize_q8_0(x, q8, len);
            if (rc != want) fails++;
            for (size_t b = 0; b < len / WUBU_QK32; b++) {
                if (!isfinite(ksc_f16_double(q8[b].d))) fails++;
            }
            rc = wubu_kquantize_q4_k(x, q4, KSC_N);
            if (rc != want) fails++;
            wubu_krmsnorm_f32(x, w, out, len, eps);
            if (!ksc_all_finite(out, len)) fails++;
            wubu_kfused_rmsnorm_swiglu_f32(x, w, gate, up, out, len, eps);
            if (!ksc_all_finite(out, len)) fails++;
        }
    }

    /* --- 1,000+ length boundary sweep for the quantized block kernels ----- */
    {
        enum { SWEEP_N = 1024 };
        static float swx[SWEEP_N + 4];
        static WuBuBlockQ8_0 swq8[SWEEP_N / WUBU_QK32];
        static WuBuBlockQ4_K swq4[SWEEP_N / WUBU_QK_K];
        static float swdeq[SWEEP_N];
        uint64_t s = seed ^ 0x6a5b4c3d2e1f0918ull;
        if (s == 0u) s = 0x243f6a8885a308d3ull;
        for (size_t i = 0; i < SWEEP_N + 4u; i++) swx[i] = ksc_uniform(&s, -1.0f, 1.0f);
        for (size_t len = 0; len <= SWEEP_N; len++) {
            int want_q8 = (len % WUBU_QK32 == 0u) ? WUBU_KQ_OK : WUBU_KQ_ERR_INVALID;
            int want_q4 = (len % WUBU_QK_K == 0u) ? WUBU_KQ_OK : WUBU_KQ_ERR_INVALID;
            if (wubu_kquantize_q8_0(swx, swq8, len) != want_q8) fails++;
            if (wubu_kquantize_q4_k(swx, swq4, len) != want_q4) fails++;
            if (wubu_kdequantize_q4_k(swq4, swdeq, len) != want_q4) fails++;
            if (len > 0u) {
                float dotv = wubu_kdot_q4_k(swq4, swx, len);
                if (want_q4 == WUBU_KQ_OK) {
                    if (!isfinite(dotv)) fails++;
                } else if (dotv != 0.0f) {
                    fails++;
                }
            }
        }
        /* Unaligned vector base, then a poisoned lane inside a full block. */
        if (wubu_kquantize_q8_0(swx + 1, swq8, SWEEP_N) != WUBU_KQ_OK) fails++;
        if (wubu_kquantize_q4_k(swx + 1, swq4, SWEEP_N) != WUBU_KQ_OK) fails++;
        swx[SWEEP_N - 1u] = NAN;
        if (wubu_kquantize_q8_0(swx, swq8, SWEEP_N) != WUBU_KQ_ERR_NONFINITE) fails++;
        if (wubu_kquantize_q4_k(swx, swq4, SWEEP_N) != WUBU_KQ_ERR_NONFINITE) fails++;
    }

    /* --- VNNI4 pre-packed Q4_K oracle, telemetry + CRC state roundtrip --- */
    {
        enum { QV_M = 5, QV_K = 256 };
        static float qv_w[QV_M * QV_K], qv_x[QV_K], qv_y[QV_M], qv_acc[QV_K];
        static float qv_deq[QV_M * QV_K];
        static WuBuBlockQ4_K qv_q4[QV_M * (QV_K / WUBU_QK_K)];
        static WuBuBlockQ4KVnni4 qv_vn[QV_M * (QV_K / WUBU_QK_K)];
        uint64_t s = seed ^ 0x243f6a8885a308d3ull;
        if (s == 0u) s = 0x13198a2e03707344ull;
        for (size_t i = 0; i < QV_M * QV_K; i++) qv_w[i] = ksc_uniform(&s, -1.0f, 1.0f);
        for (size_t i = 0; i < QV_K; i++) qv_x[i] = ksc_uniform(&s, -1.0f, 1.0f);
        if (wubu_kquantize_q4_k(qv_w, qv_q4, QV_M * QV_K) != WUBU_KQ_OK) fails++;
        if (wubu_kpack_q4_k_vnni4(qv_q4, qv_vn, QV_M * QV_K) != WUBU_KQ_OK) fails++;
        if (wubu_kpack_q4_k_vnni4(qv_q4, qv_vn, 17u) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kpack_q4_k_vnni4(NULL, qv_vn, QV_K) != WUBU_KQ_ERR_INVALID) fails++;
        if (wubu_kdequantize_q4_k(qv_q4, qv_deq, QV_M * QV_K) != WUBU_KQ_OK) fails++;
        double qv_mirror[QV_M];
        for (size_t r = 0; r < QV_M; r++) {
            /* Exact mirror of the 8-bit per-32-block activation quantizer. */
            double macc = 0.0;
            for (size_t blk = 0; blk < QV_K / WUBU_QK32; blk++) {
                const float *xp = qv_x + blk * WUBU_QK32;
                float amax = 0.0f;
                for (size_t i = 0; i < WUBU_QK32; i++)
                    if (fabsf(xp[i]) > amax) amax = fabsf(xp[i]);
                double dx = (amax > 0.0f) ? (double)(amax / 127.0f) : 0.0;
                for (size_t i = 0; i < WUBU_QK32; i++) {
                    long q = (amax > 0.0f) ? lrintf(xp[i] * (127.0f / amax)) : 0;
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    macc += (double)qv_deq[r * QV_K + blk * WUBU_QK32 + i] *
                            ((double)q * dx);
                }
            }
            qv_mirror[r] = macc;
        }
        if (wubu_kmatvec_q4_k_vnni4(qv_vn, qv_x, qv_y, QV_M, QV_K, false) != 0)
            fails++;
        for (size_t r = 0; r < QV_M; r++) {
            if (!ksc_ok(qv_y[r], qv_mirror[r], 1e-4)) fails++;
        }
        /* Non-negative inputs avoid dot-product cancellation, so the 8-bit
         * activation quantization must stay within the 2% error budget. */
        for (size_t i = 0; i < QV_M * QV_K; i++) qv_w[i] = ksc_uniform(&s, 0.5f, 1.5f);
        for (size_t i = 0; i < QV_K; i++) qv_x[i] = ksc_uniform(&s, 0.5f, 1.5f);
        if (wubu_kquantize_q4_k(qv_w, qv_q4, QV_M * QV_K) != WUBU_KQ_OK) fails++;
        if (wubu_kpack_q4_k_vnni4(qv_q4, qv_vn, QV_M * QV_K) != WUBU_KQ_OK) fails++;
        if (wubu_kdequantize_q4_k(qv_q4, qv_deq, QV_M * QV_K) != WUBU_KQ_OK) fails++;
        if (wubu_kmatvec_q4_k_vnni4(qv_vn, qv_x, qv_y, QV_M, QV_K, false) != 0)
            fails++;
        for (size_t r = 0; r < QV_M; r++) {
            double acc = 0.0;
            for (size_t i = 0; i < QV_K; i++)
                acc += (double)qv_deq[r * QV_K + i] * (double)qv_x[i];
            if (fabs((double)qv_y[r] - acc) > 2e-2 * fabs(acc) + 1e-4) fails++;
        }
        WuBuBlockQ4KVnni4 qv_nan = qv_vn[0];
        memset(&qv_nan, 0, sizeof(qv_nan));
        qv_nan.sd[0] = NAN;
        (void)qv_nan;
        float qv_nanx[QV_K];
        for (size_t i = 0; i < QV_K; i++) qv_nanx[i] = qv_x[i];
        qv_nanx[3] = NAN;
        if (!isfinite(wubu_kdot_q4_k_vnni4(qv_vn, qv_nanx, QV_K))) fails++;

        /* Structured counters: every recorded call increments the slot. */
        WuBuKernelOpCounters snap[WUBU_KOP_COUNT];
        wubu_kernel_counters_reset();
        (void)wubu_kdot_f32(qv_x, qv_x, QV_K);
        for (size_t i = 0; i < QV_K; i++) qv_acc[i] = qv_x[i];
        (void)wubu_kaxpy_f32(0.5f, qv_x, qv_acc, QV_K);
        (void)wubu_knorm2_f32(qv_x, QV_K);
        (void)wubu_kdot_axpy_norm_f32(0.5f, qv_x, qv_x, qv_x, qv_acc, QV_K,
                                      NULL, NULL);
        (void)wubu_kernel_counters_snapshot(snap, WUBU_KOP_COUNT);
        if (snap[WUBU_KOP_DOT].calls == 0u || snap[WUBU_KOP_AXPY].calls == 0u ||
            snap[WUBU_KOP_NORM2].calls == 0u ||
            snap[WUBU_KOP_DOT_AXPY_NORM].calls == 0u) fails++;

        /* CRC-protected self-describing state roundtrip + corruption reject. */
        uint8_t state_a[1024], state_b[1024], state_bad[1024];
        size_t state_sz = wubu_kernel_state_size();
        if (state_sz == 0u || state_sz > sizeof(state_a)) fails++;
        float replay_a = wubu_kdot_f32(qv_x, qv_x, QV_K);
        if (wubu_kernel_state_serialize(state_a, state_sz) != state_sz) fails++;
        memcpy(state_bad, state_a, state_sz);
        state_bad[state_sz - 1u] ^= 0x01u;
        if (wubu_kernel_state_deserialize(state_bad, state_sz) != -2) fails++;
        if (wubu_kernel_state_deserialize(state_a, state_sz - 1u) != -1) fails++;
        wubu_kernel_counters_reset();
        if (wubu_kernel_state_deserialize(state_a, state_sz) != 0) fails++;
        if (wubu_kernel_state_serialize(state_b, state_sz) != state_sz) fails++;
        if (memcmp(state_a, state_b, state_sz) != 0) fails++;
        /* Replay the identical input after reload: bit-exact result. */
        float replay_b = wubu_kdot_f32(qv_x, qv_x, QV_K);
        if (memcmp(&replay_a, &replay_b, sizeof(float)) != 0) fails++;

        /* Threshold config: validation, CLI override, fingerprint roundtrip. */
        WuBuKernelConfig cfg, bad_cfg;
        wubu_kernel_config_get(&cfg);
        uint64_t fp0 = wubu_kernel_config_fingerprint();
        bad_cfg = cfg;
        bad_cfg.eps_floor = 0.0f;
        if (wubu_kernel_config_validate(&bad_cfg, NULL, 0) == 0) fails++;
        if (wubu_kernel_config_set(&bad_cfg) == 0) fails++;
        if (wubu_kernel_config_parse_cli("--kernel-eps-floor=1e-4") != 0) fails++;
        if (wubu_kernel_config_fingerprint() == fp0) fails++;
        if (wubu_kernel_config_parse_cli("--kernel-eps-floor=2.0") == 0) fails++;
        if (wubu_kernel_config_parse_cli("--kernel-bogus=1") == 0) fails++;
        if (wubu_kernel_config_set(&cfg) != 0) fails++;
        if (wubu_kernel_config_fingerprint() != fp0) fails++;
        if (wubu_kernel_config_validate(&cfg, NULL, 0) != 0) fails++;
    }

    /* --- 10,000 extreme-scale randomized quantization rounds -------------- */
    {
        enum { EX_N = 256, EX_ITERS = 10000 };
        static float ex_buf[EX_N];
        static float ex_deq[EX_N];
        static WuBuBlockQ8_0 ex_q8[EX_N / WUBU_QK32];
        static WuBuBlockQ4_K ex_q4[EX_N / WUBU_QK_K];
        uint64_t s = seed ^ 0x3c4d5e6f708192a3ull;
        if (s == 0u) s = 0x13198a2e03707344ull;
        const float ex_scales[6] = {1e-30f, 1e-10f, 1.0f, 1e10f, 1e30f, FLT_MAX};
        for (int it = 0; it < EX_ITERS; it++) {
            float sc = ex_scales[(size_t)it % 6u];
            for (size_t i = 0; i < EX_N; i++)
                ex_buf[i] = ksc_uniform(&s, -1.0f, 1.0f) * sc;
            if (wubu_kquantize_q8_0(ex_buf, ex_q8, EX_N) != WUBU_KQ_OK) fails++;
            if (wubu_kdequantize_q8_0(ex_q8, ex_deq, EX_N) != WUBU_KQ_OK) fails++;
            if (!ksc_all_finite(ex_deq, EX_N)) fails++;
            if (wubu_kquantize_q4_k(ex_buf, ex_q4, EX_N) != WUBU_KQ_OK) fails++;
            if (wubu_kdequantize_q4_k(ex_q4, ex_deq, EX_N) != WUBU_KQ_OK) fails++;
            if (!ksc_all_finite(ex_deq, EX_N)) fails++;
            if (!isfinite(wubu_kdot_q4_k(ex_q4, ex_buf, EX_N))) fails++;
        }
    }

    if (out_failures) *out_failures = fails;
    return (fails == 0u) ? 0 : 1;
}

/* Run the differential/fuzz self-check exactly once, from the dispatch
 * prologue that every process reaches before touching a kernel. */
static void k_maybe_run_self_check(void)
{
    int expected = 0;
    if (!atomic_compare_exchange_strong_explicit(&g_selfcheck_state, &expected, 1,
                                                 memory_order_acq_rel,
                                                 memory_order_acquire)) {
        return;
    }
    size_t fails = 0;
    (void)wubu_kernels_self_check(0xa5a5f0f05a5a0f0full, &fails);
    atomic_store_explicit(&g_selfcheck_failures, fails, memory_order_release);
    atomic_store_explicit(&g_selfcheck_state, 2, memory_order_release);
    if (fails != 0u) {
        fprintf(stderr, "[wubu-kernels] built-in self-check reported %zu failure(s)\n",
                fails);
    }
}

size_t wubu_kernel_self_check_failures(void)
{
    return atomic_load_explicit(&g_selfcheck_failures, memory_order_acquire);
}
