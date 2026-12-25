/*
 * wubu_kernels.c -- WuBu Wave 8C SIMD / quantization / tiled GEMM / Mobius kernels.
 *
 * Pure C11. The scalar implementation is always available; AVX2+FMA and
 * AVX-512F kernels are compiled as target-attributed functions and selected at
 * run time from CPUID + XGETBV state, independent of build flags.
 */
#include "wubu_kernels.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define WUBU_KERNELS_X86 1
#include <cpuid.h>
#include <immintrin.h>
#define WUBU_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WUBU_TARGET_F16C   __attribute__((target("avx2,fma,f16c")))
#define WUBU_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#else
#define WUBU_KERNELS_X86 0
#define WUBU_TARGET_AVX2
#define WUBU_TARGET_F16C
#define WUBU_TARGET_AVX512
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
/* W2500-2500 / W2500-2501: CPUID + XGETBV dispatch                           */
/* ========================================================================= */

static _Atomic int g_forced_isa = WUBU_KERNEL_ISA_AUTO;
static _Atomic int g_caps_ready = 0;
static _Atomic int g_caps_bits = 0;
static _Atomic int g_best_isa = WUBU_KERNEL_ISA_SCALAR;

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
    }
    return k_bits_to_caps((unsigned)atomic_load_explicit(&g_caps_bits, memory_order_relaxed));
}

void wubu_kernel_set_forced_isa(WuBuKernelIsa isa)
{
    atomic_store(&g_forced_isa, (int)isa);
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
    WuBuKernelIsa best = k_best_supported_isa();
    WuBuKernelIsa forced = (WuBuKernelIsa)atomic_load(&g_forced_isa);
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
    for (size_t i = 0; i < n; i++) y[i] = fmaf(alpha, x[i], y[i]);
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

#if WUBU_KERNELS_X86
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
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), vy));
    }
    for (; i < n; i++) y[i] = fmaf(alpha, x[i], y[i]);
}

WUBU_TARGET_AVX2 static float k_norm2_avx2(const float *x, size_t n)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m256 a = _mm256_loadu_ps(x + i);
        __m256 b = _mm256_loadu_ps(x + i + 8u);
        acc0 = _mm256_fmadd_ps(a, a, acc0);
        acc1 = _mm256_fmadd_ps(b, b, acc1);
    }
    for (; i + 7u < n; i += 8u) {
        __m256 a = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(a, a, acc0);
    }
    float s = k_hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
}

WUBU_TARGET_AVX2 static void k_dot3_avx2(const float *u, const float *v, size_t n,
                                         float *uu, float *vv, float *uv)
{
    __m256 a = _mm256_setzero_ps();
    __m256 b = _mm256_setzero_ps();
    __m256 c = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 uu8 = _mm256_loadu_ps(u + i);
        __m256 vv8 = _mm256_loadu_ps(v + i);
        a = _mm256_fmadd_ps(uu8, uu8, a);
        b = _mm256_fmadd_ps(vv8, vv8, b);
        c = _mm256_fmadd_ps(uu8, vv8, c);
    }
    float sa = k_hsum256(a), sb = k_hsum256(b), sc = k_hsum256(c);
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
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), vy));
    }
    for (; i < n; i++) y[i] = fmaf(alpha, x[i], y[i]);
}

WUBU_TARGET_AVX512 static float k_norm2_avx512(const float *x, size_t n)
{
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        __m512 a = _mm512_loadu_ps(x + i);
        __m512 b = _mm512_loadu_ps(x + i + 16u);
        acc0 = _mm512_fmadd_ps(a, a, acc0);
        acc1 = _mm512_fmadd_ps(b, b, acc1);
    }
    for (; i + 15u < n; i += 16u) {
        __m512 a = _mm512_loadu_ps(x + i);
        acc0 = _mm512_fmadd_ps(a, a, acc0);
    }
    float s = k_hsum512(_mm512_add_ps(acc0, acc1));
    for (; i < n; i++) s = fmaf(x[i], x[i], s);
    return s;
}

WUBU_TARGET_AVX512 static void k_dot3_avx512(const float *u, const float *v, size_t n,
                                             float *uu, float *vv, float *uv)
{
    __m512 a = _mm512_setzero_ps();
    __m512 b = _mm512_setzero_ps();
    __m512 c = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 u16 = _mm512_loadu_ps(u + i);
        __m512 v16 = _mm512_loadu_ps(v + i);
        a = _mm512_fmadd_ps(u16, u16, a);
        b = _mm512_fmadd_ps(v16, v16, b);
        c = _mm512_fmadd_ps(u16, v16, c);
    }
    float sa = k_hsum512(a), sb = k_hsum512(b), sc = k_hsum512(c);
    for (; i < n; i++) {
        sa = fmaf(u[i], u[i], sa);
        sb = fmaf(v[i], v[i], sb);
        sc = fmaf(u[i], v[i], sc);
    }
    if (uu) *uu = sa;
    if (vv) *vv = sb;
    if (uv) *uv = sc;
}
#endif /* WUBU_KERNELS_X86 */

float wubu_kdot_f32(const float *a, const float *b, size_t n)
{
    if (n == 0u || !a || !b) return 0.0f;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_dot_avx512(a, b, n);
    case WUBU_KERNEL_ISA_AVX2:    return k_dot_avx2(a, b, n);
    default: break;
    }
#endif
    return k_dot_scalar(a, b, n);
}

void wubu_kaxpy_f32(float alpha, const float *x, float *y, size_t n)
{
    if (n == 0u || !x || !y) return;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_axpy_avx512(alpha, x, y, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_axpy_avx2(alpha, x, y, n); return;
    default: break;
    }
#endif
    k_axpy_scalar(alpha, x, y, n);
}

float wubu_knorm2_f32(const float *x, size_t n)
{
    if (n == 0u || !x) return 0.0f;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_norm2_avx512(x, n);
    case WUBU_KERNEL_ISA_AVX2:    return k_norm2_avx2(x, n);
    default: break;
    }
#endif
    return k_norm2_scalar(x, n);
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
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_dot3_avx512(u, v, n, uu, vv, uv); return;
    case WUBU_KERNEL_ISA_AVX2:    k_dot3_avx2(u, v, n, uu, vv, uv); return;
    default: break;
    }
#endif
    k_dot3_scalar(u, v, n, uu, vv, uv);
}

/* ========================================================================= */
/* Elementwise helpers shared by hyperbolic kernels                           */
/* ========================================================================= */

WUBU_NO_VEC static void k_lincomb_scalar(float a, const float *u, float b, const float *v,
                             float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) out[i] = fmaf(a, u[i], b * v[i]);
}

WUBU_NO_VEC static void k_lincomb3_scalar(float a, const float *u, float b, const float *v,
                              float c, const float *w, float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        out[i] = fmaf(a, u[i], fmaf(b, v[i], c * w[i]));
    }
}

WUBU_NO_VEC static float k_lincomb_norm2_scalar(float a, const float *u, float b,
                                    const float *v, float *out, size_t n)
{
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float o = fmaf(a, u[i], b * v[i]);
        out[i] = o;
        s = fmaf(o, o, s);
    }
    return s;
}

WUBU_NO_VEC static void k_scale_scalar(float f, const float *x, float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) out[i] = f * x[i];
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
        _mm256_storeu_ps(out + i, r);
    }
    for (; i < n; i++) out[i] = fmaf(a, u[i], b * v[i]);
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
        _mm256_storeu_ps(out + i, r);
    }
    for (; i < n; i++) out[i] = fmaf(a, u[i], fmaf(b, v[i], c * w[i]));
}

WUBU_TARGET_AVX2 static float k_lincomb_norm2_avx2(float a, const float *u, float b,
                                                   const float *v, float *out, size_t n)
{
    __m256 va = _mm256_set1_ps(a);
    __m256 vb = _mm256_set1_ps(b);
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 r = _mm256_fmadd_ps(va, _mm256_loadu_ps(u + i),
                                   _mm256_mul_ps(vb, _mm256_loadu_ps(v + i)));
        _mm256_storeu_ps(out + i, r);
        acc = _mm256_fmadd_ps(r, r, acc);
    }
    float s = k_hsum256(acc);
    for (; i < n; i++) {
        float o = fmaf(a, u[i], b * v[i]);
        out[i] = o;
        s = fmaf(o, o, s);
    }
    return s;
}

WUBU_TARGET_AVX2 static void k_scale_avx2(float f, const float *x, float *out, size_t n)
{
    __m256 vf = _mm256_set1_ps(f);
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(vf, _mm256_loadu_ps(x + i)));
    }
    for (; i < n; i++) out[i] = f * x[i];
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
        _mm512_storeu_ps(out + i, r);
    }
    for (; i < n; i++) out[i] = fmaf(a, u[i], b * v[i]);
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
        _mm512_storeu_ps(out + i, r);
    }
    for (; i < n; i++) out[i] = fmaf(a, u[i], fmaf(b, v[i], c * w[i]));
}

WUBU_TARGET_AVX512 static float k_lincomb_norm2_avx512(float a, const float *u, float b,
                                                       const float *v, float *out, size_t n)
{
    __m512 va = _mm512_set1_ps(a);
    __m512 vb = _mm512_set1_ps(b);
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 r = _mm512_fmadd_ps(va, _mm512_loadu_ps(u + i),
                                   _mm512_mul_ps(vb, _mm512_loadu_ps(v + i)));
        _mm512_storeu_ps(out + i, r);
        acc = _mm512_fmadd_ps(r, r, acc);
    }
    float s = k_hsum512(acc);
    for (; i < n; i++) {
        float o = fmaf(a, u[i], b * v[i]);
        out[i] = o;
        s = fmaf(o, o, s);
    }
    return s;
}

WUBU_TARGET_AVX512 static void k_scale_avx512(float f, const float *x, float *out, size_t n)
{
    __m512 vf = _mm512_set1_ps(f);
    size_t i = 0;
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
    float A = 1.0f + 2.0f * c * uv + c * vv;
    float B = 1.0f - c * uu;
    float D = 1.0f + 2.0f * c * uv + c * c * uu * vv;
    if (fabsf(D) < 1e-15f) D = 1e-15f;
    float invD = 1.0f / D;
    *a = A * invD;
    *b = B * invD;
    if (denom) *denom = D;
}

void wubu_kmobius_add_f32(float c, const float *u, const float *v, float *out, size_t d)
{
    if (d == 0u || !u || !v || !out) return;
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float a = 0.0f, b = 0.0f;
    k_mobius_coeffs(c, uu, vv, uv, &a, &b, NULL);
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(a, u, b, v, out, d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(a, u, b, v, out, d); return;
    default: break;
    }
#endif
    k_lincomb_scalar(a, u, b, v, out, d);
}

float wubu_kmobius_add_norm2_f32(float c, const float *u, const float *v,
                                 float *out, size_t d)
{
    if (d == 0u || !u || !v || !out) return 0.0f;
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float a = 0.0f, b = 0.0f;
    k_mobius_coeffs(c, uu, vv, uv, &a, &b, NULL);
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_lincomb_norm2_avx512(a, u, b, v, out, d);
    case WUBU_KERNEL_ISA_AVX2:    return k_lincomb_norm2_avx2(a, u, b, v, out, d);
    default: break;
    }
#endif
    return k_lincomb_norm2_scalar(a, u, b, v, out, d);
}

static float k_exp_map_factor(float c, float n2, bool *identity)
{
    float n = sqrtf(n2 > 0.0f ? n2 : 0.0f);
    if (n < 1e-12f) {
        *identity = true;
        return 1.0f;
    }
    *identity = false;
    float sc = sqrtf(c);
    float u = sc * n;
    return wubu_kfast_tanh_f32(u) / u;
}

static float k_log_map_factor(float c, float n2)
{
    float n = sqrtf(n2 > 0.0f ? n2 : 0.0f);
    if (n < 1e-12f) return 1.0f;
    float sc = sqrtf(c);
    float u = sc * n;
    if (u >= 1.0f - 1e-7f) u = 1.0f - 1e-7f;
    return wubu_kfast_atanh_f32(u) / (sc * n);
}

void wubu_kexp_map_zero_f32(float c, const float *v, float *out, size_t d)
{
    if (d == 0u || !v || !out) return;
    float n2 = wubu_knorm2_f32(v, d);
    bool identity = false;
    float f = k_exp_map_factor(c, n2, &identity);
    if (identity) {
        memcpy(out, v, d * sizeof(float));
        return;
    }
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_scale_avx512(f, v, out, d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_scale_avx2(f, v, out, d); return;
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
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_scale_avx512(f, y, out, d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_scale_avx2(f, y, out, d); return;
    default: break;
    }
#endif
    k_scale_scalar(f, y, out, d);
}

/* Compute P_{x->y}(v) coefficients: out = alpha*v + beta*y + gamma*x. */
static void k_transport_coeffs(float c, const float *x, const float *y,
                               const float *v, size_t d,
                               float *alpha, float *beta, float *gamma)
{
    float xx = wubu_knorm2_f32(x, d);
    float yy = wubu_knorm2_f32(y, d);
    float yv = wubu_kdot_f32(y, v, d);
    float xv = wubu_kdot_f32(x, v, d);
    float c2 = c * c;
    float uv = -wubu_kdot_f32(y, x, d);
    float uw = yv;
    float vw = -xv;
    float A = -c2 * uw * xx + c * vw + 2.0f * c2 * uv * vw;
    float B = -c2 * vw * yy - c * uw;
    float D = 1.0f + 2.0f * c * uv + c2 * xx * yy;
    if (fabsf(D) < 1e-15f) D = 1e-15f;

    float lam_x = 2.0f / fmaxf(1.0f - c * xx, 1e-12f);
    float lam_y = 2.0f / fmaxf(1.0f - c * yy, 1e-12f);
    float ratio = lam_x / lam_y;

    *alpha = ratio;
    *beta  = ratio * (2.0f * A / D);
    *gamma = ratio * (-2.0f * B / D);
}

void wubu_kparallel_transport_f32(float c, const float *x, const float *y,
                                  const float *v, float *out, size_t d)
{
    if (d == 0u || !x || !y || !v || !out) return;
    float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
    k_transport_coeffs(c, x, y, v, d, &alpha, &beta, &gamma);
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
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
        a *= f;
        b *= f;
    }
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(a, u, b, v, out, d); return;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(a, u, b, v, out, d); return;
    default: break;
    }
#endif
    k_lincomb_scalar(a, u, b, v, out, d);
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
    a *= f;
    b *= f;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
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
    alpha *= f;
    beta *= f;
    gamma *= f;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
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
        alpha *= f;
        beta *= f;
        gamma *= f;
    }
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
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
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    wubu_kdot3_f32(u, v, d, &uu, &vv, &uv);
    float A = 1.0f + 2.0f * c * uv + c * vv;
    float B = 1.0f - c * uu;
    float D = 1.0f + 2.0f * c * uv + c * c * uu * vv;
    if (fabsf(D) < 1e-15f) D = 1e-15f;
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
    switch (wubu_kernel_active_isa()) {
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
    if (dc) {
        *dc = (2.0f * uv + vv) * dA - uu * dB +
              (2.0f * uv + 2.0f * c * uu * vv) * dD;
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
    float r = sqrtf(fmaxf(wubu_knorm2_f32(v, d), 0.0f));
    if (r < 1e-8f) {
        memcpy(dv, dy, d * sizeof(float));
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
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(g, dy, coef, v, dv, d); break;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(g, dy, coef, v, dv, d); break;
    default: k_lincomb_scalar(g, dy, coef, v, dv, d); break;
    }
#else
    k_lincomb_scalar(g, dy, coef, v, dv, d);
#endif
    if (dc) *dc = gp * (r / (2.0f * sc)) * dot;
}

/* W2500-2518: analytical log_map_zero backward. */
void wubu_klog_map_zero_bwd_f32(float c, const float *y, const float *dy,
                                float *dy_out, float *dc, size_t d)
{
    if (d == 0u || !y || !dy || !dy_out) {
        if (dc) *dc = 0.0f;
        return;
    }
    float r = sqrtf(fmaxf(wubu_knorm2_f32(y, d), 0.0f));
    if (r < 1e-8f) {
        memcpy(dy_out, dy, d * sizeof(float));
        if (dc) *dc = 0.0f;
        return;
    }
    float sc = sqrtf(c);
    float u = sc * r;
    if (u >= 1.0f - 1e-7f) u = 1.0f - 1e-7f;
    float ath = atanhf(u);
    float h = ath / u;
    float hp = (u / (1.0f - u * u) - ath) / (u * u);
    float dot = wubu_kdot_f32(dy, y, d);
    float coef = hp * (sc / r) * dot;

#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_lincomb_avx512(h, dy, coef, y, dy_out, d); break;
    case WUBU_KERNEL_ISA_AVX2:    k_lincomb_avx2(h, dy, coef, y, dy_out, d); break;
    default: k_lincomb_scalar(h, dy, coef, y, dy_out, d); break;
    }
#else
    k_lincomb_scalar(h, dy, coef, y, dy_out, d);
#endif
    if (dc) *dc = hp * (r / (2.0f * sc)) * dot;
}

/* ========================================================================= */
/* W2500-2519 .. W2500-2529: quantization & hyperbolic quantized matvec       */
/* ========================================================================= */

static int k_q8_0_round(float v)
{
    int q = (int)lrintf(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

int wubu_kquantize_q8_0(const float *src, WuBuBlockQ8_0 *dst, size_t n)
{
    if (!src || !dst || (n % WUBU_QK32) != 0u) return -1;
    size_t nb = n / WUBU_QK32;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = src + b * WUBU_QK32;
        float amax = 0.0f;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            float a = fabsf(xp[i]);
            if (a > amax) amax = a;
        }
        uint16_t dh = k_f32_to_f16_bits(amax / 127.0f);
        float d = k_f16_bits_to_f32(dh);
        dst[b].d = dh;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            int q = (d > 0.0f) ? k_q8_0_round(xp[i] / d) : 0;
            dst[b].qs[i] = (int8_t)q;
        }
    }
    return 0;
}

int wubu_kdequantize_q8_0(const WuBuBlockQ8_0 *src, float *dst, size_t n)
{
    if (!src || !dst || (n % WUBU_QK32) != 0u) return -1;
    size_t nb = n / WUBU_QK32;
    for (size_t b = 0; b < nb; b++) {
        float d = k_f16_bits_to_f32(src[b].d);
        float *yp = dst + b * WUBU_QK32;
        for (size_t i = 0; i < WUBU_QK32; i++) yp[i] = d * (float)src[b].qs[i];
    }
    return 0;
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
WUBU_TARGET_AVX2 static float k_dot_q8_0_avx2(const WuBuBlockQ8_0 *W,
                                             const float *x, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        const int8_t *qp = W[b].qs;
        __m256 acc = _mm256_setzero_ps();
        for (size_t i = 0; i < WUBU_QK32; i += 8u) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(qp + i));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            acc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xp + i), acc);
        }
        sum = fmaf(k_f16_bits_to_f32(W[b].d), k_hsum256(acc), sum);
    }
    return sum;
}

WUBU_TARGET_AVX512 static float k_dot_q8_0_avx512(const WuBuBlockQ8_0 *W,
                                                 const float *x, size_t nb)
{
    float sum = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * WUBU_QK32;
        const int8_t *qp = W[b].qs;
        __m128i qlo = _mm_loadu_si128((const __m128i *)qp);
        __m128i qhi = _mm_loadu_si128((const __m128i *)(qp + 16));
        __m512 qf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qlo));
        __m512 qf1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qhi));
        __m512 acc = _mm512_mul_ps(qf0, _mm512_loadu_ps(xp));
        acc = _mm512_fmadd_ps(qf1, _mm512_loadu_ps(xp + 16), acc);
        sum = fmaf(k_f16_bits_to_f32(W[b].d), k_hsum512(acc), sum);
    }
    return sum;
}
#endif

float wubu_kdot_q8_0(const WuBuBlockQ8_0 *W, const float *x, size_t n)
{
    if (!W || !x || (n % WUBU_QK32) != 0u || n == 0u) return 0.0f;
    size_t nb = n / WUBU_QK32;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_dot_q8_0_avx512(W, x, nb);
    case WUBU_KERNEL_ISA_AVX2:    return k_dot_q8_0_avx2(W, x, nb);
    default: break;
    }
#endif
    return k_dot_q8_0_scalar(W, x, nb);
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

static uint8_t k_clamp_u8(long v, long lo, long hi)
{
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return (uint8_t)v;
}

int wubu_kquantize_q4_k(const float *src, WuBuBlockQ4_K *dst, size_t n)
{
    if (!src || !dst || (n % WUBU_QK_K) != 0u) return -1;
    size_t nb = n / WUBU_QK_K;
    uint8_t L[WUBU_QK_K];
    for (size_t b = 0; b < nb; b++) {
        const float *xp = src + b * WUBU_QK_K;
        float step[8];
        float lo[8];
        float max_step = 0.0f;
        float max_neg_lo = 0.0f;

        for (int j = 0; j < 8; j++) {
            const float *sp = xp + j * 32;
            float vmin = 0.0f;
            float vmax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float v = sp[i];
                if (v < vmin) vmin = v;
                if (v > vmax) vmax = v;
            }
            float span = vmax - vmin;
            step[j] = (span > 0.0f) ? (span / 15.0f) : 0.0f;
            lo[j] = vmin;
            if (step[j] > max_step) max_step = step[j];
            if (-vmin > max_neg_lo) max_neg_lo = -vmin;
        }

        float d_target = (max_step > 0.0f) ? (max_step / 63.0f) : 0.0f;
        float dmin_target = (max_neg_lo > 0.0f) ? (max_neg_lo / 63.0f) : 0.0f;
        dst[b].d = k_f32_to_f16_bits(d_target);
        dst[b].dmin = k_f32_to_f16_bits(dmin_target);
        float d = k_f16_bits_to_f32(dst[b].d);
        float dmin = k_f16_bits_to_f32(dst[b].dmin);

        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) {
            long s_q = (d > 0.0f) ? lrintf(step[j] / d) : 0;
            long m_q = (dmin > 0.0f) ? lrintf(-lo[j] / dmin) : 0;
            sc[j] = k_clamp_u8(s_q, 0, 63);
            mn[j] = k_clamp_u8(m_q, 0, 63);
            float eff_step = d * (float)sc[j];
            float eff_min = -dmin * (float)mn[j];
            const float *sp = xp + j * 32;
            uint8_t *lp = L + j * 32;
            for (int i = 0; i < 32; i++) {
                long q = 0;
                if (eff_step > 0.0f) {
                    q = lrintf((sp[i] - eff_min) / eff_step);
                }
                lp[i] = k_clamp_u8(q, 0, 15);
            }
        }

        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < 32; i++) {
                uint8_t qlo = (uint8_t)(L[(2 * k) * 32 + i] & 0x0Fu);
                uint8_t qhi = (uint8_t)(L[(2 * k + 1) * 32 + i] & 0x0Fu);
                dst[b].qs[k * 32 + i] = (uint8_t)(qlo | (qhi << 4));
            }
        }
        k_q4_k_pack_scales(dst[b].scales, sc, mn);
    }
    return 0;
}

int wubu_kdequantize_q4_k(const WuBuBlockQ4_K *src, float *dst, size_t n)
{
    if (!src || !dst || (n % WUBU_QK_K) != 0u) return -1;
    size_t nb = n / WUBU_QK_K;
    for (size_t b = 0; b < nb; b++) {
        float d = k_f16_bits_to_f32(src[b].d);
        float dmin = k_f16_bits_to_f32(src[b].dmin);
        float *yp = dst + b * WUBU_QK_K;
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
                yp[j * 32 + i] = fmaf(ds, (float)q, -dm);
            }
        }
    }
    return 0;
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
WUBU_TARGET_AVX2 static float k_dot_q4_k_avx2(const WuBuBlockQ4_K *W,
                                              const float *x, size_t nb)
{
    float sum = 0.0f;
    const __m256i nib_mask = _mm256_set1_epi8(0x0F);
    for (size_t b = 0; b < nb; b++) {
        const WuBuBlockQ4_K *bl = &W[b];
        float d = k_f16_bits_to_f32(bl->d);
        float dmin = k_f16_bits_to_f32(bl->dmin);
        const float *xp = x + b * WUBU_QK_K;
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
                __m256 acc = _mm256_setzero_ps();
                __m256 vds = _mm256_set1_ps(ds);
                __m256 vdm = _mm256_set1_ps(dm);
                for (int h = 0; h < 4; h++) {
                    __m128i q8 = _mm_loadl_epi64(
                        (const __m128i *)(nib[half] + h * 8));
                    __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q8));
                    __m256 wv = _mm256_fmadd_ps(vds, qf, vdm);
                    acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp + h * 8), acc);
                }
                sum += k_hsum256(acc);
            }
        }
    }
    return sum;
}

WUBU_TARGET_AVX512 static float k_dot_q4_k_avx512(const WuBuBlockQ4_K *W,
                                                  const float *x, size_t nb)
{
    float sum = 0.0f;
    const __m256i nib_mask = _mm256_set1_epi8(0x0F);
    for (size_t b = 0; b < nb; b++) {
        const WuBuBlockQ4_K *bl = &W[b];
        float d = k_f16_bits_to_f32(bl->d);
        float dmin = k_f16_bits_to_f32(bl->dmin);
        const float *xp = x + b * WUBU_QK_K;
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
                __m512 acc = _mm512_setzero_ps();
                __m512 vds = _mm512_set1_ps(ds);
                __m512 vdm = _mm512_set1_ps(dm);
                for (int h = 0; h < 2; h++) {
                    __m128i q8 = _mm_loadu_si128(
                        (const __m128i *)(nib[half] + h * 16));
                    __m512 qf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q8));
                    __m512 wv = _mm512_fmadd_ps(vds, qf, vdm);
                    acc = _mm512_fmadd_ps(wv, _mm512_loadu_ps(sp + h * 16), acc);
                }
                sum += k_hsum512(acc);
            }
        }
    }
    return sum;
}
#endif

float wubu_kdot_q4_k(const WuBuBlockQ4_K *W, const float *x, size_t n)
{
    if (!W || !x || (n % WUBU_QK_K) != 0u || n == 0u) return 0.0f;
    size_t nb = n / WUBU_QK_K;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_dot_q4_k_avx512(W, x, nb);
    case WUBU_KERNEL_ISA_AVX2:    return k_dot_q4_k_avx2(W, x, nb);
    default: break;
    }
#endif
    return k_dot_q4_k_scalar(W, x, nb);
}

/* --- FP16 block helpers -------------------------------------------------- */

int wubu_kquantize_fp16(const float *src, WuBuBlockFP16 *dst, size_t n)
{
    if (!src || !dst || (n % WUBU_QK32) != 0u) return -1;
    size_t nb = n / WUBU_QK32;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = src + b * WUBU_QK32;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            dst[b].v[i] = k_f32_to_f16_bits(xp[i]);
        }
    }
    return 0;
}

int wubu_kdequantize_fp16(const WuBuBlockFP16 *src, float *dst, size_t n)
{
    if (!src || !dst || (n % WUBU_QK32) != 0u) return -1;
    size_t nb = n / WUBU_QK32;
    for (size_t b = 0; b < nb; b++) {
        float *yp = dst + b * WUBU_QK32;
        for (size_t i = 0; i < WUBU_QK32; i++) {
            yp[i] = k_f16_bits_to_f32(src[b].v[i]);
        }
    }
    return 0;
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
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: return k_dot_fp16_avx512(W, x, nb);
    case WUBU_KERNEL_ISA_AVX2:
        if (wubu_kernel_detect_caps().f16c) return k_dot_fp16_f16c(W, x, nb);
        break;
    default: break;
    }
#endif
    return k_dot_fp16_scalar(W, x, nb);
}

/* --- quantized matvecs --------------------------------------------------- */

int wubu_kmatvec_q8_0(const WuBuBlockQ8_0 *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK32) != 0u)
        return -1;
    size_t bpr = cols / WUBU_QK32;
    for (size_t r = 0; r < rows; r++) {
        float s = wubu_kdot_q8_0(W + r * bpr, x, cols);
        y[r] = accumulate ? (y[r] + s) : s;
    }
    return 0;
}

int wubu_kmatvec_q4_k(const WuBuBlockQ4_K *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK_K) != 0u)
        return -1;
    size_t bpr = cols / WUBU_QK_K;
    for (size_t r = 0; r < rows; r++) {
        float s = wubu_kdot_q4_k(W + r * bpr, x, cols);
        y[r] = accumulate ? (y[r] + s) : s;
    }
    return 0;
}

int wubu_kmatvec_fp16(const WuBuBlockFP16 *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u || (cols % WUBU_QK32) != 0u)
        return -1;
    size_t bpr = cols / WUBU_QK32;
    for (size_t r = 0; r < rows; r++) {
        float s = wubu_kdot_fp16(W + r * bpr, x, cols);
        y[r] = accumulate ? (y[r] + s) : s;
    }
    return 0;
}

/* Shared Mobius matvec output map. z is the Euclidean matvec result. */
static void k_mobius_matvec_apply(float c, const float *x, const float *z,
                                  float *out, size_t out_d, size_t in_d, float eps)
{
    if (eps <= 0.0f) eps = 1e-6f;
    float nx = sqrtf(fmaxf(wubu_knorm2_f32(x, in_d), 0.0f));
    float nz = sqrtf(fmaxf(wubu_knorm2_f32(z, out_d), 0.0f));
    if (nx < eps || nz < eps) {
        memcpy(out, z, out_d * sizeof(float));
        return;
    }
    float sc = sqrtf(c);
    float ux = sc * nx;
    float cap = 1.0f - eps;
    if (ux > cap) ux = cap;
    float alpha = (nz / nx) * wubu_kfast_atanh_f32(ux);
    float coeff = wubu_kfast_tanh_f32(alpha) / (sc * nz);
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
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

int wubu_kgemm_tile_shape(size_t M, size_t N, size_t K,
                          size_t l1_bytes, size_t l2_bytes,
                          WuBuKGemmCfg *out)
{
    if (!out || M == 0u || N == 0u || K == 0u || l1_bytes < 256u ||
        l2_bytes < l1_bytes) return -1;

    size_t mc = (size_t)sqrt((double)l1_bytes / (3.0 * (double)sizeof(float)));
    if (mc < 1u) mc = 1u;
    if (mc > M) mc = M;
    size_t nc = mc;
    if (nc > N) nc = N;
    size_t kc = l1_bytes / (sizeof(float) * (mc + nc));
    if (kc < 1u) kc = 1u;
    if (kc > K) kc = K;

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

    WuBuKernelIsa isa = wubu_kernel_active_isa();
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

WUBU_TARGET_AVX2 static double k_sumsq_avx2_f64(const float *x, size_t n)
{
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256d a = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        __m256d b = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4u));
        acc0 = _mm256_fmadd_pd(a, a, acc0);
        acc1 = _mm256_fmadd_pd(b, b, acc1);
    }
    double s = k_hsum256d(_mm256_add_pd(acc0, acc1));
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
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512d a = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        __m512d b = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8u));
        acc0 = _mm512_fmadd_pd(a, a, acc0);
        acc1 = _mm512_fmadd_pd(b, b, acc1);
    }
    double s = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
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
    switch (wubu_kernel_active_isa()) {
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
    for (size_t i = 0; i < n; i++) out[i] = (alpha * x[i]) * w[i];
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
        _mm256_storeu_ps(out + i, r);
    }
    for (; i < n; i++) out[i] = (alpha * x[i]) * w[i];
}

WUBU_TARGET_AVX512 static void k_mul_scaled_avx512(float alpha, const float *x,
                                                   const float *w, float *out, size_t n)
{
    __m512 va = _mm512_set1_ps(alpha);
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m512 r = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_loadu_ps(x + i)),
                                 _mm512_loadu_ps(w + i));
        _mm512_storeu_ps(out + i, r);
    }
    for (; i < n; i++) out[i] = (alpha * x[i]) * w[i];
}
#endif

void wubu_krmsnorm_f32(const float *x, const float *weight, float *out,
                       size_t n, float eps)
{
    if (!x || !weight || !out || n == 0u) return;
    float inv_rms = (float)(1.0 / sqrt(k_sumsq_f64(x, n) / (double)n +
                                  (double)eps));
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_mul_scaled_avx512(inv_rms, x, weight, out, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_mul_scaled_avx2(inv_rms, x, weight, out, n); return;
    default: break;
    }
#endif
    k_mul_scaled_scalar(inv_rms, x, weight, out, n);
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
    for (; i + 7u < n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 e = k_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g));
        __m256 silu = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
        __m256 norm = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(inv_rms),
                                                  _mm256_loadu_ps(x + i)),
                                    _mm256_loadu_ps(weight + i));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(norm,
                               _mm256_mul_ps(silu, _mm256_loadu_ps(up + i))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        out[i] = norm * (silu * up[i]);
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
        _mm512_storeu_ps(out + i, _mm512_mul_ps(norm,
                               _mm512_mul_ps(silu, _mm512_loadu_ps(up + i))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        out[i] = norm * (silu * up[i]);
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
        _mm256_storeu_ps(out + i, _mm256_mul_ps(norm,
                               _mm256_mul_ps(gelu, _mm256_loadu_ps(up + i))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float in = WUBU_SQRT_2_OVER_PI_F * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + wubu_kfast_tanh_f32(in));
        out[i] = norm * (gelu * up[i]);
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
        _mm512_storeu_ps(out + i, _mm512_mul_ps(norm,
                               _mm512_mul_ps(gelu, _mm512_loadu_ps(up + i))));
    }
    for (; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float in = WUBU_SQRT_2_OVER_PI_F * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + wubu_kfast_tanh_f32(in));
        out[i] = norm * (gelu * up[i]);
    }
}
#endif /* WUBU_KERNELS_X86 */

void wubu_kfast_tanh_vec_f32(const float *x, float *out, size_t n)
{
    if (!x || !out || n == 0u) return;
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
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
    switch (wubu_kernel_active_isa()) {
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
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F: k_acosh_vec_avx512_fn(x, out, n); return;
    case WUBU_KERNEL_ISA_AVX2:    k_acosh_vec_avx2_fn(x, out, n); return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) out[i] = wubu_kfast_acosh_f32(x[i]);
}

void wubu_kswiglu_f32(const float *gate, const float *up, float *out, size_t n)
{
    if (!gate || !up || !out || n == 0u) return;
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        out[i] = up[i] * silu;
    }
}

void wubu_kgeglu_f32(const float *gate, const float *up, float *out, size_t n)
{
    if (!gate || !up || !out || n == 0u) return;
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float u = WUBU_SQRT_2_OVER_PI_F * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + wubu_kfast_tanh_f32(u));
        out[i] = up[i] * gelu;
    }
}

void wubu_kfused_rmsnorm_swiglu_f32(const float *x, const float *weight,
                                    const float *gate, const float *up,
                                    float *out, size_t n, float eps)
{
    if (!x || !weight || !gate || !up || !out || n == 0u) return;
    float inv_rms = (float)(1.0 / sqrt(k_sumsq_f64(x, n) / (double)n +
                                  (double)eps));
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
    case WUBU_KERNEL_ISA_AVX512F:
        k_rms_swiglu_avx512_fn(inv_rms, x, weight, gate, up, out, n);
        return;
    case WUBU_KERNEL_ISA_AVX2:
        k_rms_swiglu_avx2_fn(inv_rms, x, weight, gate, up, out, n);
        return;
    default: break;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        float norm = (inv_rms * x[i]) * weight[i];
        float g = gate[i];
        float silu = g / (1.0f + wubu_kfast_exp_f32(-g));
        out[i] = norm * (silu * up[i]);
    }
}

void wubu_kfused_rmsnorm_geglu_f32(const float *x, const float *weight,
                                   const float *gate, const float *up,
                                   float *out, size_t n, float eps)
{
    if (!x || !weight || !gate || !up || !out || n == 0u) return;
    float inv_rms = (float)(1.0 / sqrt(k_sumsq_f64(x, n) / (double)n +
                                  (double)eps));
#if WUBU_KERNELS_X86
    switch (wubu_kernel_active_isa()) {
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
        out[i] = norm * (gelu * up[i]);
    }
}
