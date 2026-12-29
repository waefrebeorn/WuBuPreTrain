/*
 * wubu_register.c -- Level 0 register packing, quantized matvec kernels and
 * cross-ISA differential dispatch.
 *
 * The legacy packed layouts each carried their own width, rounding and stride
 * conventions.  All of them are now described by WuBuRegDescriptor, share one
 * round-to-nearest-even rule, and run behind a scalar oracle with runtime
 * AVX2 / AVX-512 dispatch (target-attributed so they are independent of the
 * build's -march flag).
 */
#include "wubu_register.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define WUBU_REG_X86 1
#include <immintrin.h>
#define WUBU_REG_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#define WUBU_REG_TARGET_AVX512F __attribute__((target("avx512f,fma,f16c")))
#define WUBU_REG_TARGET_VNNI __attribute__((target("avx512f,avx512bw,avx512vnni,fma,f16c")))
#define WUBU_REG_TARGET_AVX512_BMI2 __attribute__((target("avx512f,avx512bw,fma,f16c,bmi2")))
#else
#define WUBU_REG_X86 0
#define WUBU_REG_TARGET_AVX2
#define WUBU_REG_TARGET_AVX512F
#define WUBU_REG_TARGET_VNNI
#define WUBU_REG_TARGET_AVX512_BMI2
#endif

/* ------------------------------------------------------------------------- */
/* Structured status codes (deterministic error signalling for every path)    */
/* ------------------------------------------------------------------------- */

typedef enum {
    WUBU_REG_OK = 0,
    WUBU_REG_ERR_NULL = -1,
    WUBU_REG_ERR_SHAPE = -2,
    WUBU_REG_ERR_CAPACITY = -3,
    WUBU_REG_ERR_NONFINITE = -4,
    WUBU_REG_ERR_OVERFLOW = -5
} WuBuRegStatus;

/* ------------------------------------------------------------------------- */
/* Shared descriptor, rounding and finite-guard helpers                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    size_t rows;
    size_t cols;
    size_t lanes_per_reg;
    size_t regs_per_row;
    size_t bytes_per_row;
} WuBuRegDescriptor;

static bool reg_mul_ok(size_t a, size_t b, size_t elem)
{
    if (a != 0u && b > SIZE_MAX / a) return false;
    size_t total = a * b;
    if (elem != 0u && total > SIZE_MAX / elem) return false;
    return true;
}

static int reg_desc_init(WuBuRegDescriptor *d,
                         size_t rows, size_t cols,
                         size_t lanes_per_reg, size_t bytes_per_reg)
{
    if (!d) return WUBU_REG_ERR_NULL;
    if (rows == 0u || cols == 0u) return WUBU_REG_ERR_SHAPE;
    if (lanes_per_reg == 0u || bytes_per_reg == 0u) return WUBU_REG_ERR_SHAPE;
    size_t regs = cols / lanes_per_reg + ((cols % lanes_per_reg) != 0u ? 1u : 0u);
    if (regs == 0u || regs > SIZE_MAX / bytes_per_reg) return WUBU_REG_ERR_CAPACITY;
    size_t row_bytes = regs * bytes_per_reg;
    if (!reg_mul_ok(rows, row_bytes, 1u)) return WUBU_REG_ERR_CAPACITY;
    d->rows = rows;
    d->cols = cols;
    d->lanes_per_reg = lanes_per_reg;
    d->regs_per_row = regs;
    d->bytes_per_row = row_bytes;
    return WUBU_REG_OK;
}

static float reg_clamp_finite(float v)
{
    if (isnan(v)) return 0.0f;
    if (v > FLT_MAX) return FLT_MAX;
    if (v < -FLT_MAX) return -FLT_MAX;
    return v;
}

static float reg_clamp_finite_d(double v)
{
    if (isnan(v)) return 0.0f;
    if (v > (double)FLT_MAX) return FLT_MAX;
    if (v < -(double)FLT_MAX) return -FLT_MAX;
    return (float)v;
}

static bool reg_all_finite(const float *p, size_t n)
{
    if (!p) return false;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(p[i])) return false;
    }
    return true;
}

static void reg_zero_floats(float *p, size_t n)
{
    if (!p) return;
    for (size_t i = 0; i < n; i++) p[i] = 0.0f;
}

/* Unified rounding rule: round-to-nearest, ties-to-even (matches F16C and
 * the manual f16 bit path). */
static float reg_round_even(float v)
{
    return nearbyintf(v);
}

/* f16 representation ceiling derived from the bit format itself. */
static float reg_f16_max(void)
{
    return wubu_f16_to_f32(0x7BFFu);
}

static float reg_f16_sanitize(float v)
{
    const float lim = reg_f16_max();
    if (isnan(v)) return 0.0f;
    if (v > lim) return lim;
    if (v < -lim) return -lim;
    return v;
}

static bool reg_cpu_avx2_f16c(void)
{
#if WUBU_REG_X86
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

static bool reg_cpu_avx2(void)
{
#if WUBU_REG_X86
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

static bool reg_cpu_avx512_vnni(void)
{
#if WUBU_REG_X86
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
#else
    return false;
#endif
}

static bool reg_cpu_avx512f(void)
{
#if WUBU_REG_X86
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

static bool reg_cpu_bmi2(void)
{
#if WUBU_REG_X86
    return __builtin_cpu_supports("bmi2");
#else
    return false;
#endif
}

/* ------------------------------------------------------------------------- */
/* IEEE-754 binary16 <-> binary32 bit conversions                            */
/* ------------------------------------------------------------------------- */

uint32_t wubu_f32_bits_from_f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) return sign;
        int shift = __builtin_clz(mant) - 21;
        uint32_t f32_exp  = (uint32_t)(113 - shift);
        uint32_t f32_mant = ((mant << shift) & 0x3FFu) << 13;
        return sign | (f32_exp << 23) | f32_mant;
    }
    if (exp == 31) {
        return sign | 0x7F800000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

uint16_t wubu_f16_from_f32_bits(uint32_t f)
{
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t exp  = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        uint32_t payload = mant >> 13;
        if (payload == 0) payload = 1u;
        return (uint16_t)(sign | 0x7C00u | payload);
    }

    int32_t unbiased = (int32_t)exp - 127;
    if (unbiased > 15) return (uint16_t)(sign | 0x7C00u);
    if (unbiased < -25) return (uint16_t)sign;
    if (unbiased < -14) {
        uint32_t sig = mant | 0x800000u;
        uint32_t shift = (uint32_t)(-14 - unbiased) + 13u;
        uint32_t half_ulp = 1u << (shift - 1u);
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = sig & rem_mask;
        uint32_t res = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }

    uint32_t h_exp  = (uint32_t)(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp++;
            if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_mant);
}

float wubu_f16_to_f32(uint16_t h)
{
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t bits = wubu_f32_bits_from_f16(h);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

uint16_t wubu_f32_to_f16(float x)
{
#if defined(__F16C__)
    return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return wubu_f16_from_f32_bits(bits);
#endif
}

/* ------------------------------------------------------------------------- */
/* 4-lane f16 register helpers                                               */
/* ------------------------------------------------------------------------- */

uint64_t wubu_reg_pack4_f16(const float in[4])
{
    if (!in) return 0;
    uint64_t r = 0;
    for (int i = 0; i < 4; i++) {
        float v = reg_f16_sanitize(in[i]);
        r |= ((uint64_t)wubu_f32_to_f16(v) << (i * 16));
    }
    return r;
}

void wubu_reg_unpack4_f16(uint64_t reg, float out[4])
{
    if (!out) return;
    for (int i = 0; i < 4; i++) {
        float v = wubu_f16_to_f32((uint16_t)((reg >> (i * 16)) & 0xFFFFu));
        out[i] = isfinite(v) ? v : 0.0f;
    }
}

size_t wubu_reg_pack_array_f16(const float *src, size_t n, uint64_t *dst_regs)
{
    if (!src || !dst_regs || n == 0u) return 0u;
    size_t n_regs = n / 4u + ((n % 4u) != 0u ? 1u : 0u);
    for (size_t r = 0; r < n_regs; r++) {
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        size_t base = r * 4u;
        for (size_t k = 0; k < 4u && (base + k) < n; k++) tmp[k] = src[base + k];
        dst_regs[r] = wubu_reg_pack4_f16(tmp);
    }
    return n_regs;
}

void wubu_reg_unpack_array_f16(const uint64_t *src_regs, size_t n, float *dst)
{
    if (!src_regs || !dst || n == 0u) return;
    size_t n_regs = n / 4u + ((n % 4u) != 0u ? 1u : 0u);
    for (size_t r = 0; r < n_regs; r++) {
        float tmp[4];
        wubu_reg_unpack4_f16(src_regs[r], tmp);
        size_t base = r * 4u;
        for (size_t k = 0; k < 4u && (base + k) < n; k++) dst[base + k] = tmp[k];
    }
}

float wubu_reg_dot_f16(const uint64_t *a_regs, const uint64_t *b_regs, size_t n)
{
    if (!a_regs || !b_regs || n == 0u) return 0.0f;
    size_t n_regs = n / 4u + ((n % 4u) != 0u ? 1u : 0u);
    double acc = 0.0;
    for (size_t r = 0; r < n_regs; r++) {
        uint64_t ra = a_regs[r];
        uint64_t rb = b_regs[r];
        size_t base = r * 4u;
        size_t lanes = (n - base < 4u) ? (n - base) : 4u;
        for (size_t k = 0; k < lanes; k++) {
            uint16_t ha = (uint16_t)((ra >> (k * 16u)) & 0xFFFFu);
            uint16_t hb = (uint16_t)((rb >> (k * 16u)) & 0xFFFFu);
            float fa = wubu_f16_to_f32(ha);
            float fb = wubu_f16_to_f32(hb);
            if (!isfinite(fa) || !isfinite(fb)) return 0.0f;
            acc += (double)fa * (double)fb;
        }
    }
    return reg_clamp_finite_d(acc);
}

/* ------------------------------------------------------------------------- */
/* 8-lane symmetric int8 register helpers                                    */
/* ------------------------------------------------------------------------- */

uint64_t wubu_reg_pack8_i8(const float in[8], float *out_scale)
{
    if (!in) {
        if (out_scale) *out_scale = 0.0f;
        return 0;
    }
    float amax = 0.0f;
    for (int i = 0; i < 8; i++) {
        if (!isfinite(in[i])) {
            if (out_scale) *out_scale = 0.0f;
            return 0;
        }
        float a = fabsf(in[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    if (!isfinite(scale) || scale <= 0.0f) scale = 1.0f;
    if (out_scale) *out_scale = scale;
    double inv = 1.0 / (double)scale;

    uint64_t reg = 0;
    for (int i = 0; i < 8; i++) {
        double qd = (double)in[i] * inv;
        double qr = (double)reg_round_even((float)qd);
        if (qr > 127.0) qr = 127.0;
        if (qr < -127.0) qr = -127.0;
        int8_t qi = (int8_t)qr;
        reg |= ((uint64_t)(uint8_t)qi << (i * 8));
    }
    return reg;
}

void wubu_reg_unpack8_i8(uint64_t reg, float scale, float out[8])
{
    if (!out) return;
    if (!isfinite(scale)) {
        reg_zero_floats(out, 8u);
        return;
    }
    for (int i = 0; i < 8; i++) {
        int8_t qi = (int8_t)(uint8_t)((reg >> (i * 8)) & 0xFFu);
        out[i] = reg_clamp_finite((float)qi * scale);
    }
}

#if WUBU_REG_X86
WUBU_REG_TARGET_AVX2
static int32_t reg_dot8_i8_avx2(uint64_t a_reg, uint64_t b_reg)
{
    __m128i va = _mm_cvtsi64_si128((long long)a_reg);
    __m128i vb = _mm_cvtsi64_si128((long long)b_reg);
    __m128i va16 = _mm_cvtepi8_epi16(va);
    __m128i vb16 = _mm_cvtepi8_epi16(vb);
    __m128i prod = _mm_madd_epi16(va16, vb16);
    __m128i hi   = _mm_unpackhi_epi64(prod, prod);
    __m128i sum2 = _mm_add_epi32(prod, hi);
    __m128i sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 1));
    return _mm_cvtsi128_si32(sum1);
}
#endif

float wubu_reg_dot8_i8(uint64_t a_reg, float a_scale, uint64_t b_reg, float b_scale)
{
    if (!isfinite(a_scale) || !isfinite(b_scale)) return 0.0f;
    int32_t idot = 0;
#if WUBU_REG_X86
    if (reg_cpu_avx2()) {
        idot = reg_dot8_i8_avx2(a_reg, b_reg);
    } else
#endif
    {
        for (int i = 0; i < 8; i++) {
            int8_t qa = (int8_t)(uint8_t)((a_reg >> (i * 8)) & 0xFFu);
            int8_t qb = (int8_t)(uint8_t)((b_reg >> (i * 8)) & 0xFFu);
            idot += (int32_t)qa * (int32_t)qb;
        }
    }
    return reg_clamp_finite_d((double)idot * (double)a_scale * (double)b_scale);
}

/* ------------------------------------------------------------------------- */
/* 8-lane asymmetric uint8 register helpers                                  */
/* ------------------------------------------------------------------------- */

uint64_t wubu_reg_pack8_u8_asym(const float in[8], float *out_scale, float *out_min)
{
    if (!in) {
        if (out_scale) *out_scale = 0.0f;
        if (out_min)   *out_min   = 0.0f;
        return 0;
    }
    float mn = in[0], mx = in[0];
    for (int i = 0; i < 8; i++) {
        if (!isfinite(in[i])) {
            if (out_scale) *out_scale = 0.0f;
            if (out_min)   *out_min   = 0.0f;
            return 0;
        }
        if (in[i] < mn) mn = in[i];
        if (in[i] > mx) mx = in[i];
    }
    double span = (double)mx - (double)mn;
    float scale = (span > 0.0) ? (float)(span / 255.0) : 1.0f;
    if (!isfinite(scale) || scale <= 0.0f) scale = 1.0f;
    if (out_scale) *out_scale = scale;
    if (out_min)   *out_min   = mn;
    double inv = 1.0 / (double)scale;

    uint64_t reg = 0;
    for (int i = 0; i < 8; i++) {
        double qd = ((double)in[i] - (double)mn) * inv;
        double qr = (double)reg_round_even((float)qd);
        if (qr < 0.0) qr = 0.0;
        if (qr > 255.0) qr = 255.0;
        uint8_t qu = (uint8_t)qr;
        reg |= ((uint64_t)qu << (i * 8));
    }
    return reg;
}

void wubu_reg_unpack8_u8_asym(uint64_t reg, float scale, float min_val, float out[8])
{
    if (!out) return;
    if (!isfinite(scale) || !isfinite(min_val)) {
        reg_zero_floats(out, 8u);
        return;
    }
    for (int i = 0; i < 8; i++) {
        uint8_t qu = (uint8_t)((reg >> (i * 8)) & 0xFFu);
        out[i] = reg_clamp_finite(min_val + (float)qu * scale);
    }
}

/* ------------------------------------------------------------------------- */
/* Stacked packed f16 matrix (4x f16 / uint64_t)                             */
/* ------------------------------------------------------------------------- */

int wubu_packed_f16_init(WuBuPackedMatrixF16 *pm, const float *src, size_t rows, size_t cols)
{
    if (!pm || !src) return WUBU_REG_ERR_NULL;
    if (rows == 0u || cols == 0u) return WUBU_REG_ERR_SHAPE;

    WuBuRegDescriptor d;
    int st = reg_desc_init(&d, rows, cols, 4u, sizeof(uint64_t));
    if (st != WUBU_REG_OK) return st;
    if (!reg_mul_ok(rows, cols, sizeof(float))) return WUBU_REG_ERR_CAPACITY;
    size_t count = rows * cols;
    if (!reg_all_finite(src, count)) return WUBU_REG_ERR_NONFINITE;

    memset(pm, 0, sizeof(*pm));
    pm->rows         = rows;
    pm->cols         = cols;
    pm->regs_per_row = d.regs_per_row;
    pm->f32_bytes    = count * sizeof(float);
    pm->packed_bytes = d.rows * d.bytes_per_row;
    pm->regs         = (uint64_t *)malloc(pm->packed_bytes);
    if (!pm->regs) return WUBU_REG_ERR_CAPACITY;

    for (size_t r = 0; r < rows; r++) {
        wubu_reg_pack_array_f16(&src[r * cols], cols, &pm->regs[r * pm->regs_per_row]);
    }
    return WUBU_REG_OK;
}

void wubu_packed_f16_destroy(WuBuPackedMatrixF16 *pm)
{
    if (!pm) return;
    free(pm->regs);
    memset(pm, 0, sizeof(*pm));
}

static int packed_f16_matvec_scalar(const WuBuPackedMatrixF16 *pm, const float *x, float *y)
{
    const size_t cols = pm->cols;
    for (size_t r = 0; r < pm->rows; r++) {
        const uint64_t *wrow = pm->regs + r * pm->regs_per_row;
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) {
            size_t reg  = c >> 2;
            size_t lane = c & 3u;
            uint16_t hw = (uint16_t)((wrow[reg] >> (lane * 16u)) & 0xFFFFu);
            float fw = wubu_f16_to_f32(hw);
            if (!isfinite(fw)) return WUBU_REG_ERR_NONFINITE;
            acc += (double)fw * (double)x[c];
        }
        y[r] = reg_clamp_finite_d(acc);
    }
    return WUBU_REG_OK;
}

#if WUBU_REG_X86
WUBU_REG_TARGET_AVX2
static int packed_f16_matvec_avx2(const WuBuPackedMatrixF16 *pm, const float *x, float *y)
{
    const size_t cols = pm->cols;
    for (size_t r = 0; r < pm->rows; r++) {
        const uint16_t *w16 = (const uint16_t *)(pm->regs + r * pm->regs_per_row);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t c = 0;
        for (; c + 15u < cols; c += 16u) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(w16 + c));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(w16 + c + 8u));
            __m256 f0 = _mm256_cvtph_ps(h0);
            __m256 f1 = _mm256_cvtph_ps(h1);
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + c), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + c + 8u), acc1);
        }
        for (; c + 7u < cols; c += 8u) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(w16 + c));
            acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(x + c), acc0);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        double sum = (double)_mm_cvtss_f32(s1);
        for (; c < cols; c++) {
            sum += (double)_cvtsh_ss(w16[c]) * (double)x[c];
        }
        if (!isfinite(sum)) return WUBU_REG_ERR_NONFINITE;
        y[r] = reg_clamp_finite_d(sum);
    }
    return WUBU_REG_OK;
}

WUBU_REG_TARGET_VNNI
static int packed_f16_matvec_avx512(const WuBuPackedMatrixF16 *pm, const float *x, float *y)
{
    const size_t cols = pm->cols;
    for (size_t r = 0; r < pm->rows; r++) {
        const uint16_t *w16 = (const uint16_t *)(pm->regs + r * pm->regs_per_row);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        size_t c = 0;
        for (; c + 31u < cols; c += 32u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i *)(w16 + c));
            __m256i h1 = _mm256_loadu_si256((const __m256i *)(w16 + c + 16u));
            acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(h0), _mm512_loadu_ps(x + c), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtph_ps(h1), _mm512_loadu_ps(x + c + 16u), acc1);
        }
        for (; c + 15u < cols; c += 16u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i *)(w16 + c));
            acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(h0), _mm512_loadu_ps(x + c), acc0);
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        double sum = (double)_mm512_reduce_add_ps(acc0);
        for (; c < cols; c++) {
            sum += (double)_cvtsh_ss(w16[c]) * (double)x[c];
        }
        if (!isfinite(sum)) return WUBU_REG_ERR_NONFINITE;
        y[r] = reg_clamp_finite_d(sum);
    }
    return WUBU_REG_OK;
}
#endif

static int packed_f16_matvec_dispatch(const WuBuPackedMatrixF16 *pm, const float *x, float *y)
{
#if WUBU_REG_X86
    if (reg_cpu_avx512f()) return packed_f16_matvec_avx512(pm, x, y);
    if (reg_cpu_avx2_f16c()) return packed_f16_matvec_avx2(pm, x, y);
#endif
    return packed_f16_matvec_scalar(pm, x, y);
}

void wubu_packed_f16_matvec(const WuBuPackedMatrixF16 *pm, const float *x, float *y)
{
    if (!pm || !y) return;
    if (pm->rows == 0u) return;
    if (pm->cols == 0u || !pm->regs || !x) {
        reg_zero_floats(y, pm->rows);
        return;
    }
    WuBuRegDescriptor d;
    if (reg_desc_init(&d, pm->rows, pm->cols, 4u, sizeof(uint64_t)) != WUBU_REG_OK ||
        pm->regs_per_row != d.regs_per_row ||
        pm->packed_bytes < d.rows * d.bytes_per_row ||
        !reg_all_finite(x, pm->cols)) {
        reg_zero_floats(y, pm->rows);
        return;
    }
    if (packed_f16_matvec_dispatch(pm, x, y) != WUBU_REG_OK) {
        reg_zero_floats(y, pm->rows);
    }
}

/* ------------------------------------------------------------------------- */
/* int8 x int8 SIMD matvec                                                   */
/* ------------------------------------------------------------------------- */

static int int8_matvec_scalar(const int8_t *W, const float *w_scales,
                              const int8_t *x, float x_scale,
                              float *y, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wrow = W + r * cols;
        int64_t idot = 0;
        for (size_t k = 0; k < cols; k++) {
            idot += (int64_t)wrow[k] * (int64_t)x[k];
        }
        double ws = w_scales ? (double)w_scales[r] : 1.0;
        y[r] = reg_clamp_finite_d((double)idot * ws * (double)x_scale);
    }
    return WUBU_REG_OK;
}

#if WUBU_REG_X86
/*
 * Exact AVX2 signed int8 dot.  maddubs saturates when one operand spans the
 * full [0,255] u8 range, so the unsigned x is split as x = (x & 0x7F) + 128*hi;
 * each partial pair sum then fits in int16 without saturation.
 */
WUBU_REG_TARGET_AVX2
static int int8_matvec_avx2(const int8_t *W, const float *w_scales,
                            const int8_t *x, float x_scale,
                            float *y, size_t rows, size_t cols)
{
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vones = _mm256_set1_epi8(1);
    const __m256i v7f   = _mm256_set1_epi8(0x7F);
    const __m256i v1_16 = _mm256_set1_epi16(1);
    const __m256i v80   = _mm256_set1_epi8((char)0x80);

    for (size_t r = 0; r < rows; r++) {
        const int8_t *wrow = W + r * cols;
        __m256i acc_dot  = vzero;
        __m256i acc_wsum = vzero;
        int64_t dot = 0, wsum = 0;
        size_t k = 0, chunks = 0;
        for (; k + 31u < cols; k += 32u) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)(x + k));
            __m256i vw = _mm256_loadu_si256((const __m256i *)(wrow + k));
            __m256i ux = _mm256_xor_si256(vx, v80); /* x + 128 as unsigned */
            __m256i xlo = _mm256_and_si256(ux, v7f);
            __m256i p16 = _mm256_maddubs_epi16(xlo, vw);
            __m256i dlo = _mm256_madd_epi16(p16, v1_16);
            __m256i xhi_mask = _mm256_cmpgt_epi8(vzero, ux);
            __m256i vwhi = _mm256_and_si256(vw, xhi_mask);
            __m256i w16hi = _mm256_maddubs_epi16(vones, vwhi);
            __m256i dhi = _mm256_slli_epi32(_mm256_madd_epi16(w16hi, v1_16), 7);
            acc_dot = _mm256_add_epi32(acc_dot, _mm256_add_epi32(dlo, dhi));
            __m256i w16 = _mm256_maddubs_epi16(vones, vw);
            acc_wsum = _mm256_add_epi32(acc_wsum, _mm256_madd_epi16(w16, v1_16));
            if (++chunks == 256u) {
                int32_t dt[8], wt[8];
                _mm256_storeu_si256((__m256i *)dt, acc_dot);
                _mm256_storeu_si256((__m256i *)wt, acc_wsum);
                for (int i = 0; i < 8; i++) { dot += dt[i]; wsum += wt[i]; }
                acc_dot = vzero;
                acc_wsum = vzero;
                chunks = 0;
            }
        }
        if (chunks) {
            int32_t dt[8], wt[8];
            _mm256_storeu_si256((__m256i *)dt, acc_dot);
            _mm256_storeu_si256((__m256i *)wt, acc_wsum);
            for (int i = 0; i < 8; i++) { dot += dt[i]; wsum += wt[i]; }
        }
        int64_t idot = dot - 128LL * wsum;
        for (; k < cols; k++) {
            idot += (int64_t)wrow[k] * (int64_t)x[k];
        }
        double ws = w_scales ? (double)w_scales[r] : 1.0;
        y[r] = reg_clamp_finite_d((double)idot * ws * (double)x_scale);
    }
    return WUBU_REG_OK;
}

WUBU_REG_TARGET_VNNI
static int int8_matvec_avx512(const int8_t *W, const float *w_scales,
                              const int8_t *x, float x_scale,
                              float *y, size_t rows, size_t cols)
{
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vones = _mm512_set1_epi8(1);
    const __m512i v80   = _mm512_set1_epi8((char)0x80);

    for (size_t r = 0; r < rows; r++) {
        const int8_t *wrow = W + r * cols;
        __m512i acc_dot  = vzero;
        __m512i acc_wsum = vzero;
        int64_t idot = 0;
        size_t k = 0, chunks = 0;
        for (; k + 63u < cols; k += 64u) {
            __m512i vx = _mm512_loadu_si512((const void *)(x + k));
            __m512i vw = _mm512_loadu_si512((const void *)(wrow + k));
            __m512i ux = _mm512_xor_si512(vx, v80);
            acc_dot  = _mm512_dpbusd_epi32(acc_dot, ux, vw);
            acc_wsum = _mm512_dpbusd_epi32(acc_wsum, vones, vw);
            if (++chunks == 256u) {
                idot += (int64_t)_mm512_reduce_add_epi32(acc_dot)
                      - 128LL * (int64_t)_mm512_reduce_add_epi32(acc_wsum);
                acc_dot = vzero;
                acc_wsum = vzero;
                chunks = 0;
            }
        }
        if (chunks) {
            idot += (int64_t)_mm512_reduce_add_epi32(acc_dot)
                  - 128LL * (int64_t)_mm512_reduce_add_epi32(acc_wsum);
        }
        for (; k < cols; k++) {
            idot += (int64_t)wrow[k] * (int64_t)x[k];
        }
        double ws = w_scales ? (double)w_scales[r] : 1.0;
        y[r] = reg_clamp_finite_d((double)idot * ws * (double)x_scale);
    }
    return WUBU_REG_OK;
}
#endif

void wubu_int8_matvec_simd(const int8_t *W, const float *w_scales,
                           const int8_t *x, float x_scale,
                           float *y, size_t rows, size_t cols)
{
    if (!y || rows == 0u) return;
    if (!W || !x || cols == 0u) {
        reg_zero_floats(y, rows);
        return;
    }
    WuBuRegDescriptor d;
    if (reg_desc_init(&d, rows, cols, 1u, sizeof(int8_t)) != WUBU_REG_OK ||
        !isfinite(x_scale) ||
        (w_scales && !reg_all_finite(w_scales, rows))) {
        reg_zero_floats(y, rows);
        return;
    }
    (void)d;
#if WUBU_REG_X86
    if (reg_cpu_avx512_vnni()) {
        (void)int8_matvec_avx512(W, w_scales, x, x_scale, y, rows, cols);
        return;
    }
    if (reg_cpu_avx2()) {
        (void)int8_matvec_avx2(W, w_scales, x, x_scale, y, rows, cols);
        return;
    }
#endif
    (void)int8_matvec_scalar(W, w_scales, x, x_scale, y, rows, cols);
}

/* ------------------------------------------------------------------------- */
/* Ternary (2-bit packed) quantization and matvec                            */
/* ------------------------------------------------------------------------- */

float wubu_ternary_quantize_row(const float *w, size_t cols, int8_t *out_trits)
{
    if (!w || !out_trits || cols == 0u) return 0.0f;
    double abs_sum = 0.0;
    for (size_t c = 0; c < cols; c++) {
        if (!isfinite(w[c])) {
            memset(out_trits, 0, cols * sizeof(int8_t));
            return 0.0f;
        }
        abs_sum += fabs((double)w[c]);
    }
    double mean = abs_sum / (double)cols;
    float gamma = (float)mean;
    if (!(gamma > FLT_MIN) || !isfinite(gamma)) {
        memset(out_trits, 0, cols * sizeof(int8_t));
        return 0.0f;
    }
    double inv_g = 1.0 / mean;
    for (size_t c = 0; c < cols; c++) {
        double q = (double)w[c] * inv_g;
        if (q > 0.5) out_trits[c] = 1;
        else if (q < -0.5) out_trits[c] = -1;
        else out_trits[c] = 0;
    }
    return gamma;
}

void wubu_ternary_pack_2bit(const int8_t *trits, size_t cols, uint8_t *out_packed)
{
    if (!trits || !out_packed || cols == 0u) return;
    size_t n_bytes = cols / 4u + ((cols % 4u) != 0u ? 1u : 0u);
    for (size_t b = 0; b < n_bytes; b++) {
        uint8_t byte = 0u;
        for (size_t lane = 0; lane < 4u; lane++) {
            size_t idx = b * 4u + lane;
            int8_t t = (idx < cols) ? trits[idx] : 0;
            uint8_t code = (t > 0) ? 1u : ((t < 0) ? 3u : 0u);
            byte |= (uint8_t)(code << (2u * lane));
        }
        out_packed[b] = byte;
    }
}

static int ternary_matvec_scalar(const uint8_t *packed_W, const float *row_scales,
                                 const float *x, float *y, size_t rows, size_t cols)
{
    const size_t row_bytes = cols / 4u + ((cols % 4u) != 0u ? 1u : 0u);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *pr = packed_W + r * row_bytes;
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) {
            uint8_t code = (uint8_t)((pr[c >> 2] >> (2u * (c & 3u))) & 3u);
            if (code == 1u) acc += (double)x[c];
            else if (code == 3u) acc -= (double)x[c];
        }
        y[r] = reg_clamp_finite_d(acc * (double)row_scales[r]);
    }
    return WUBU_REG_OK;
}

#if WUBU_REG_X86
/* Spread the four 2-bit codes of one byte into four code bytes: the low two
 * bits of bytes 0..3 hold codes 0..3 respectively. */
static inline uint32_t reg_trit_codes_4(uint8_t b)
{
    uint32_t u = (uint32_t)b;
    return (u & 0x03u) | ((u & 0x0Cu) << 6) | ((u & 0x30u) << 12) | ((u & 0xC0u) << 18);
}

WUBU_REG_TARGET_AVX2
static int ternary_matvec_avx2_impl(const uint8_t *packed_W, const float *row_scales,
                                    const float *x, float *y, size_t rows, size_t cols)
{
    const size_t row_bytes = cols / 4u + ((cols % 4u) != 0u ? 1u : 0u);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i three = _mm256_set1_epi32(3);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *pr = packed_W + r * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        size_t c = 0;
        for (; c + 7u < cols; c += 8u) {
            size_t byte_idx = c >> 2;
            uint64_t codes = (uint64_t)reg_trit_codes_4(pr[byte_idx]) |
                             ((uint64_t)reg_trit_codes_4(pr[byte_idx + 1u]) << 32);
            __m128i bytes = _mm_cvtsi64_si128((long long)codes);
            __m256i vcodes = _mm256_cvtepu8_epi32(bytes);
            __m256i is_plus = _mm256_cmpeq_epi32(vcodes, one);
            __m256i is_minus = _mm256_cmpeq_epi32(vcodes, three);
            __m256i trits = _mm256_or_si256(_mm256_and_si256(is_plus, one), is_minus);
            __m256 w = _mm256_cvtepi32_ps(trits);
            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + c), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        double sum = (double)_mm_cvtss_f32(s1);
        for (; c < cols; c++) {
            uint8_t code = (uint8_t)((pr[c >> 2] >> (2u * (c & 3u))) & 3u);
            if (code == 1u) sum += (double)x[c];
            else if (code == 3u) sum -= (double)x[c];
        }
        y[r] = reg_clamp_finite_d(sum * (double)row_scales[r]);
    }
    return WUBU_REG_OK;
}

/* AVX-512 ternary matvec: extract the +/- bitplanes from each 16-trit word
 * with BMI2 PEXT, then run the multiply-free masked add/sub inner loop
 * (state-of-the-art bitplane ternary kernel; see docs/REGISTER_KERNELS.md). */
WUBU_REG_TARGET_AVX512_BMI2
static int ternary_matvec_avx512_impl(const uint8_t *packed_W, const float *row_scales,
                                      const float *x, float *y, size_t rows, size_t cols)
{
    const size_t row_bytes = cols / 4u + ((cols % 4u) != 0u ? 1u : 0u);
    const __m512 zero = _mm512_setzero_ps();
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *pr = packed_W + r * row_bytes;
        __m512 acc_pos = zero;
        __m512 acc_neg = zero;
        size_t c = 0;
        for (; c + 15u < cols; c += 16u) {
            uint32_t word;
            memcpy(&word, pr + (c >> 2), sizeof(word));
            uint32_t bit0 = _pext_u32(word, 0x55555555u);
            uint32_t bit1 = _pext_u32(word, 0xAAAAAAAAu);
            __mmask16 plus_mask  = (__mmask16)(bit0 & ~bit1);
            __mmask16 minus_mask = (__mmask16)(bit0 & bit1);
            __m512 xv = _mm512_loadu_ps(x + c);
            acc_pos = _mm512_mask_add_ps(acc_pos, plus_mask, acc_pos, xv);
            acc_neg = _mm512_mask_add_ps(acc_neg, minus_mask, acc_neg, xv);
        }
        double sum = (double)_mm512_reduce_add_ps(_mm512_sub_ps(acc_pos, acc_neg));
        for (; c < cols; c++) {
            uint8_t code = (uint8_t)((pr[c >> 2] >> (2u * (c & 3u))) & 3u);
            if (code == 1u) sum += (double)x[c];
            else if (code == 3u) sum -= (double)x[c];
        }
        y[r] = reg_clamp_finite_d(sum * (double)row_scales[r]);
    }
    return WUBU_REG_OK;
}
#endif

void wubu_ternary_matvec_avx2(const uint8_t *packed_W, const float *row_scales,
                              const float *x, float *y, size_t rows, size_t cols)
{
    if (!y || rows == 0u) return;
    if (!packed_W || !row_scales || !x || cols == 0u) {
        reg_zero_floats(y, rows);
        return;
    }
    WuBuRegDescriptor d;
    if (reg_desc_init(&d, rows, cols, 4u, sizeof(uint8_t)) != WUBU_REG_OK ||
        !reg_all_finite(row_scales, rows) ||
        !reg_all_finite(x, cols)) {
        reg_zero_floats(y, rows);
        return;
    }
    (void)d;
#if WUBU_REG_X86
    if (reg_cpu_avx512f() && reg_cpu_bmi2()) {
        (void)ternary_matvec_avx512_impl(packed_W, row_scales, x, y, rows, cols);
        return;
    }
    if (reg_cpu_avx2()) {
        (void)ternary_matvec_avx2_impl(packed_W, row_scales, x, y, rows, cols);
        return;
    }
#endif
    (void)ternary_matvec_scalar(packed_W, row_scales, x, y, rows, cols);
}

/* ------------------------------------------------------------------------- */
/* Asymmetric u8 activation x symmetric int8 weight matvec                   */
/* ------------------------------------------------------------------------- */

static int u8_i8_matvec_scalar(const int8_t *W, const float *w_scales,
                               const uint8_t *x_u8, float x_scale, int32_t x_zp,
                               float *y, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wr = W + r * cols;
        int64_t dot = 0, wsum = 0;
        for (size_t c = 0; c < cols; c++) {
            dot  += (int64_t)x_u8[c] * (int64_t)wr[c];
            wsum += (int64_t)wr[c];
        }
        int64_t corrected = dot - (int64_t)x_zp * wsum;
        y[r] = reg_clamp_finite_d((double)corrected *
                                  (double)w_scales[r] * (double)x_scale);
    }
    return WUBU_REG_OK;
}

#if WUBU_REG_X86
WUBU_REG_TARGET_AVX2
static int u8_i8_matvec_avx2(const int8_t *W, const float *w_scales,
                             const uint8_t *x_u8, float x_scale, int32_t x_zp,
                             float *y, size_t rows, size_t cols)
{
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vones = _mm256_set1_epi8(1);
    const __m256i v7f   = _mm256_set1_epi8(0x7F);
    const __m256i v1_16 = _mm256_set1_epi16(1);
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wr = W + r * cols;
        __m256i acc_dot  = vzero;
        __m256i acc_wsum = vzero;
        int64_t dot = 0, wsum = 0;
        size_t c = 0, chunks = 0;
        for (; c + 31u < cols; c += 32u) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)(x_u8 + c));
            __m256i vw = _mm256_loadu_si256((const __m256i *)(wr + c));
            __m256i xlo = _mm256_and_si256(vx, v7f);
            __m256i p16 = _mm256_maddubs_epi16(xlo, vw);
            __m256i dlo = _mm256_madd_epi16(p16, v1_16);
            __m256i xhi_mask = _mm256_cmpgt_epi8(vzero, vx);
            __m256i vwhi = _mm256_and_si256(vw, xhi_mask);
            __m256i w16hi = _mm256_maddubs_epi16(vones, vwhi);
            __m256i dhi = _mm256_slli_epi32(_mm256_madd_epi16(w16hi, v1_16), 7);
            acc_dot = _mm256_add_epi32(acc_dot, _mm256_add_epi32(dlo, dhi));
            __m256i w16 = _mm256_maddubs_epi16(vones, vw);
            acc_wsum = _mm256_add_epi32(acc_wsum, _mm256_madd_epi16(w16, v1_16));
            if (++chunks == 256u) {
                int32_t dt[8], wt[8];
                _mm256_storeu_si256((__m256i *)dt, acc_dot);
                _mm256_storeu_si256((__m256i *)wt, acc_wsum);
                for (int i = 0; i < 8; i++) { dot += dt[i]; wsum += wt[i]; }
                acc_dot = vzero;
                acc_wsum = vzero;
                chunks = 0;
            }
        }
        if (chunks) {
            int32_t dt[8], wt[8];
            _mm256_storeu_si256((__m256i *)dt, acc_dot);
            _mm256_storeu_si256((__m256i *)wt, acc_wsum);
            for (int i = 0; i < 8; i++) { dot += dt[i]; wsum += wt[i]; }
        }
        for (; c < cols; c++) {
            dot  += (int64_t)x_u8[c] * (int64_t)wr[c];
            wsum += (int64_t)wr[c];
        }
        int64_t corrected = dot - (int64_t)x_zp * wsum;
        y[r] = reg_clamp_finite_d((double)corrected *
                                  (double)w_scales[r] * (double)x_scale);
    }
    return WUBU_REG_OK;
}

WUBU_REG_TARGET_VNNI
static int u8_i8_matvec_avx512(const int8_t *W, const float *w_scales,
                               const uint8_t *x_u8, float x_scale, int32_t x_zp,
                               float *y, size_t rows, size_t cols)
{
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vones = _mm512_set1_epi8(1);
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wr = W + r * cols;
        __m512i acc_dot  = vzero;
        __m512i acc_wsum = vzero;
        int64_t dot = 0, wsum = 0;
        size_t c = 0, chunks = 0;
        for (; c + 63u < cols; c += 64u) {
            __m512i vx = _mm512_loadu_si512((const void *)(x_u8 + c));
            __m512i vw = _mm512_loadu_si512((const void *)(wr + c));
            acc_dot  = _mm512_dpbusd_epi32(acc_dot, vx, vw);
            acc_wsum = _mm512_dpbusd_epi32(acc_wsum, vones, vw);
            if (++chunks == 256u) {
                dot  += (int64_t)_mm512_reduce_add_epi32(acc_dot);
                wsum += (int64_t)_mm512_reduce_add_epi32(acc_wsum);
                acc_dot = vzero;
                acc_wsum = vzero;
                chunks = 0;
            }
        }
        if (chunks) {
            dot  += (int64_t)_mm512_reduce_add_epi32(acc_dot);
            wsum += (int64_t)_mm512_reduce_add_epi32(acc_wsum);
        }
        for (; c < cols; c++) {
            dot  += (int64_t)x_u8[c] * (int64_t)wr[c];
            wsum += (int64_t)wr[c];
        }
        int64_t corrected = dot - (int64_t)x_zp * wsum;
        y[r] = reg_clamp_finite_d((double)corrected *
                                  (double)w_scales[r] * (double)x_scale);
    }
    return WUBU_REG_OK;
}
#endif

void wubu_u8_i8_matvec_simd(const int8_t *W, const float *w_scales,
                            const uint8_t *x_u8, float x_scale, int32_t x_zp,
                            float *y, size_t rows, size_t cols)
{
    if (!y || rows == 0u) return;
    if (!W || !w_scales || !x_u8 || cols == 0u ||
        !isfinite(x_scale) ||
        !reg_all_finite(w_scales, rows)) {
        reg_zero_floats(y, rows);
        return;
    }
    WuBuRegDescriptor d;
    if (reg_desc_init(&d, rows, cols, 1u, sizeof(int8_t)) != WUBU_REG_OK) {
        reg_zero_floats(y, rows);
        return;
    }
    (void)d;
#if WUBU_REG_X86
    if (reg_cpu_avx512_vnni()) {
        (void)u8_i8_matvec_avx512(W, w_scales, x_u8, x_scale, x_zp, y, rows, cols);
        return;
    }
    if (reg_cpu_avx2()) {
        (void)u8_i8_matvec_avx2(W, w_scales, x_u8, x_scale, x_zp, y, rows, cols);
        return;
    }
#endif
    (void)u8_i8_matvec_scalar(W, w_scales, x_u8, x_scale, x_zp, y, rows, cols);
}

/* ------------------------------------------------------------------------- */
/* Q4_0 block-32 quantization and matvec                                     */
/* ------------------------------------------------------------------------- */

void wubu_q4_0_quantize_row(const float *w, size_t cols, WuBuQ4_0Block *out_blocks)
{
    if (!w || !out_blocks || cols == 0u) return;
    size_t n_blocks = cols / 32u + ((cols % 32u) != 0u ? 1u : 0u);
    for (size_t b = 0; b < n_blocks; b++) {
        size_t base = b * 32u;
        size_t len = (base + 32u <= cols) ? 32u : (cols - base);
        float amax = 0.0f;
        bool finite = true;
        for (size_t i = 0; i < len; i++) {
            if (!isfinite(w[base + i])) {
                finite = false;
                break;
            }
            float a = fabsf(w[base + i]);
            if (a > amax) amax = a;
        }
        if (!finite) {
            out_blocks[b].scale = 0.0f;
            memset(out_blocks[b].qs, 0x88, sizeof(out_blocks[b].qs));
            continue;
        }
        float scale = amax / 7.0f;
        if (!isfinite(scale) || scale <= 0.0f) scale = 0.0f;
        double inv_s = (scale > 0.0f) ? (1.0 / (double)scale) : 0.0;
        out_blocks[b].scale = scale;
        for (size_t i = 0; i < 16u; i++) {
            size_t i0 = 2u * i;
            size_t i1 = 2u * i + 1u;
            int q0 = 0, q1 = 0;
            if (i0 < len) {
                double v = (double)w[base + i0] * inv_s;
                q0 = (int)reg_round_even((float)v);
            }
            if (i1 < len) {
                double v = (double)w[base + i1] * inv_s;
                q1 = (int)reg_round_even((float)v);
            }
            if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
            out_blocks[b].qs[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

static int q4_0_matvec_scalar(const WuBuQ4_0Block *W_blocks, const float *x,
                              float *y, size_t rows, size_t cols)
{
    const size_t n_blocks = cols / 32u + ((cols % 32u) != 0u ? 1u : 0u);
    for (size_t r = 0; r < rows; r++) {
        const WuBuQ4_0Block *rb = W_blocks + r * n_blocks;
        double row_sum = 0.0;
        for (size_t b = 0; b < n_blocks; b++) {
            if (!isfinite(rb[b].scale)) return WUBU_REG_ERR_NONFINITE;
            size_t base = b * 32u;
            size_t len = (base + 32u <= cols) ? 32u : (cols - base);
            double blk_acc = 0.0;
            for (size_t i = 0; i < 16u; i++) {
                size_t i0 = 2u * i;
                size_t i1 = 2u * i + 1u;
                uint8_t q = rb[b].qs[i];
                if (i0 < len) blk_acc += (double)((int)(q & 0x0Fu) - 8) * (double)x[base + i0];
                if (i1 < len) blk_acc += (double)((int)(q >> 4) - 8) * (double)x[base + i1];
            }
            row_sum += blk_acc * (double)rb[b].scale;
        }
        y[r] = reg_clamp_finite_d(row_sum);
    }
    return WUBU_REG_OK;
}

#if WUBU_REG_X86
/* One full 32-weight Q4_0 block scaled into the accumulator.  Kept inline so
 * the row loop holds two/four independent vector accumulators in registers
 * and performs a single horizontal reduction per row instead of one per
 * block (matching the state-of-the-art block-scaled AVX-512 GEMV structure). */
WUBU_REG_TARGET_AVX512F
static inline __m512 q4_0_block_dot_avx512(const WuBuQ4_0Block *blk, const float *xp)
{
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const __m512i v8 = _mm512_set1_epi32(8);
    __m128i bytes = _mm_loadu_si128((const __m128i *)blk->qs);
    __m128i lo = _mm_and_si128(bytes, vmask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), vmask);
    __m128i qlo = _mm_unpacklo_epi8(lo, hi);
    __m128i qhi = _mm_unpackhi_epi8(lo, hi);
    __m512i v0 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(qlo), v8);
    __m512i v1 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(qhi), v8);
    __m512 s = _mm512_set1_ps(blk->scale);
    __m512 x0 = _mm512_mul_ps(_mm512_loadu_ps(xp), s);
    __m512 x1 = _mm512_mul_ps(_mm512_loadu_ps(xp + 16), s);
    __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(v0), x0);
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(v1), x1, acc);
}

WUBU_REG_TARGET_AVX2
static int q4_0_matvec_avx2(const WuBuQ4_0Block *W_blocks, const float *x,
                            float *y, size_t rows, size_t cols)
{
    const size_t n_blocks = cols / 32u + ((cols % 32u) != 0u ? 1u : 0u);
    const size_t full_blocks = cols / 32u;
    for (size_t r = 0; r < rows; r++) {
        const WuBuQ4_0Block *rb = W_blocks + r * n_blocks;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        double row_sum = 0.0;
        size_t b = 0;
        for (; b < full_blocks; b++) {
            if (!isfinite(rb[b].scale)) return WUBU_REG_ERR_NONFINITE;
            size_t base = b * 32u;
            float w32[32];
            for (int i = 0; i < 16; i++) {
                w32[2 * i]     = (float)((int)(rb[b].qs[i] & 0x0Fu) - 8);
                w32[2 * i + 1] = (float)((int)(rb[b].qs[i] >> 4) - 8);
            }
            __m256 sc = _mm256_set1_ps(rb[b].scale);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w32 + 0),
                                   _mm256_mul_ps(_mm256_loadu_ps(x + base + 0), sc), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w32 + 8),
                                   _mm256_mul_ps(_mm256_loadu_ps(x + base + 8), sc), acc1);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w32 + 16),
                                   _mm256_mul_ps(_mm256_loadu_ps(x + base + 16), sc), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w32 + 24),
                                   _mm256_mul_ps(_mm256_loadu_ps(x + base + 24), sc), acc1);
        }
        if (b < n_blocks) {
            size_t base = b * 32u;
            size_t len = cols - base;
            if (!isfinite(rb[b].scale)) return WUBU_REG_ERR_NONFINITE;
            double blk_acc = 0.0;
            for (size_t i = 0; i < 16u; i++) {
                size_t i0 = 2u * i;
                size_t i1 = 2u * i + 1u;
                uint8_t q = rb[b].qs[i];
                if (i0 < len) blk_acc += (double)((int)(q & 0x0Fu) - 8) * (double)x[base + i0];
                if (i1 < len) blk_acc += (double)((int)(q >> 4) - 8) * (double)x[base + i1];
            }
            row_sum += blk_acc * (double)rb[b].scale;
        }
        __m256 sum8 = _mm256_add_ps(acc0, acc1);
        __m128 lo4 = _mm256_castps256_ps128(sum8);
        __m128 hi4 = _mm256_extractf128_ps(sum8, 1);
        __m128 t4 = _mm_add_ps(lo4, hi4);
        __m128 t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));
        __m128 t1 = _mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1));
        row_sum += (double)_mm_cvtss_f32(t1);
        y[r] = reg_clamp_finite_d(row_sum);
    }
    return WUBU_REG_OK;
}

WUBU_REG_TARGET_AVX512F
static int q4_0_matvec_avx512(const WuBuQ4_0Block *W_blocks, const float *x,
                              float *y, size_t rows, size_t cols)
{
    const size_t n_blocks = cols / 32u + ((cols % 32u) != 0u ? 1u : 0u);
    const size_t full_blocks = cols / 32u;
    const __m512 zero = _mm512_setzero_ps();
    for (size_t r = 0; r < rows; r++) {
        const WuBuQ4_0Block *rb = W_blocks + r * n_blocks;
        __m512 acc[4] = { zero, zero, zero, zero };
        double row_sum = 0.0;
        size_t b = 0;
        for (; b + 3u < full_blocks; b += 4u) {
            for (size_t k = 0; k < 4u; k++) {
                size_t bi = b + k;
                if (!isfinite(rb[bi].scale)) return WUBU_REG_ERR_NONFINITE;
                acc[k] = _mm512_add_ps(acc[k],
                    q4_0_block_dot_avx512(&rb[bi], x + bi * 32u));
            }
        }
        for (; b < full_blocks; b++) {
            if (!isfinite(rb[b].scale)) return WUBU_REG_ERR_NONFINITE;
            acc[b & 3u] = _mm512_add_ps(acc[b & 3u],
                q4_0_block_dot_avx512(&rb[b], x + b * 32u));
        }
        if (b < n_blocks) {
            size_t base = b * 32u;
            size_t len = cols - base;
            if (!isfinite(rb[b].scale)) return WUBU_REG_ERR_NONFINITE;
            double blk_acc = 0.0;
            for (size_t i = 0; i < 16u; i++) {
                size_t i0 = 2u * i;
                size_t i1 = 2u * i + 1u;
                uint8_t q = rb[b].qs[i];
                if (i0 < len) blk_acc += (double)((int)(q & 0x0Fu) - 8) * (double)x[base + i0];
                if (i1 < len) blk_acc += (double)((int)(q >> 4) - 8) * (double)x[base + i1];
            }
            row_sum += blk_acc * (double)rb[b].scale;
        }
        __m512 tot = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]),
                                   _mm512_add_ps(acc[2], acc[3]));
        row_sum += (double)_mm512_reduce_add_ps(tot);
        y[r] = reg_clamp_finite_d(row_sum);
    }
    return WUBU_REG_OK;
}
#endif

void wubu_q4_0_matvec_simd(const WuBuQ4_0Block *W_blocks, const float *x,
                           float *y, size_t rows, size_t cols)
{
    if (!y || rows == 0u) return;
    if (!W_blocks || !x || cols == 0u || !reg_all_finite(x, cols)) {
        reg_zero_floats(y, rows);
        return;
    }
    WuBuRegDescriptor d;
    if (reg_desc_init(&d, rows, cols, 32u, sizeof(WuBuQ4_0Block)) != WUBU_REG_OK) {
        reg_zero_floats(y, rows);
        return;
    }
    (void)d;
#if WUBU_REG_X86
    if (reg_cpu_avx512f()) {
        if (q4_0_matvec_avx512(W_blocks, x, y, rows, cols) != WUBU_REG_OK) {
            reg_zero_floats(y, rows);
        }
        return;
    }
    if (reg_cpu_avx2()) {
        if (q4_0_matvec_avx2(W_blocks, x, y, rows, cols) != WUBU_REG_OK) {
            reg_zero_floats(y, rows);
        }
        return;
    }
#endif
    if (q4_0_matvec_scalar(W_blocks, x, y, rows, cols) != WUBU_REG_OK) {
        reg_zero_floats(y, rows);
    }
}

/* ------------------------------------------------------------------------- */
/* Memory-budget accounting and nest level                                  */
/* ------------------------------------------------------------------------- */

WuBuRegisterStacking wubu_register_stacking_cost(size_t n_elems)
{
    WuBuRegisterStacking s;
    s.n_elems            = n_elems;
    s.f32_bytes          = n_elems * sizeof(float);
    s.reg4x16_bytes      = (n_elems / 4u + ((n_elems % 4u) != 0u ? 1u : 0u)) * sizeof(uint64_t);
    size_t groups8       = n_elems / 8u + ((n_elems % 8u) != 0u ? 1u : 0u);
    s.reg8x8_sym_bytes   = groups8 * (sizeof(uint64_t) + sizeof(float));
    s.reg8x8_asym_bytes  = groups8 * (sizeof(uint64_t) + 2u * sizeof(float));
    s.divides_16cell_reg = (n_elems % 16u == 0u);
    return s;
}

static int reg_pack_fn(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap)
{
    (void)ctx;
    if (!outer_in || !inner_buf || inner_cap < sizeof(uint64_t)) return WUBU_REG_ERR_CAPACITY;
    uint64_t packed = wubu_reg_pack4_f16((const float *)outer_in);
    memcpy(inner_buf, &packed, sizeof(uint64_t));
    return WUBU_REG_OK;
}

static int reg_step_fn(void *ctx, void *inner_buf)
{
    WuBuRegisterCtx *rctx = (WuBuRegisterCtx *)ctx;
    if (!rctx || !inner_buf) return WUBU_REG_ERR_NULL;
    uint64_t reg;
    memcpy(&reg, inner_buf, sizeof(uint64_t));
    float lanes[4];
    wubu_reg_unpack4_f16(reg, lanes);
    if (!isfinite(rctx->scale)) {
        memset(inner_buf, 0, sizeof(uint64_t));
        return WUBU_REG_ERR_NONFINITE;
    }
    for (int i = 0; i < 4; i++) lanes[i] *= rctx->scale;
    reg = wubu_reg_pack4_f16(lanes);
    memcpy(inner_buf, &reg, sizeof(uint64_t));
    return WUBU_REG_OK;
}

static int reg_unpack_fn(void *ctx, const void *inner_buf, void *outer_out)
{
    (void)ctx;
    if (!inner_buf || !outer_out) return WUBU_REG_ERR_NULL;
    uint64_t reg;
    memcpy(&reg, inner_buf, sizeof(uint64_t));
    wubu_reg_unpack4_f16(reg, (float *)outer_out);
    return WUBU_REG_OK;
}

WuBuNestLevel wubu_register_nest_level(WuBuRegisterCtx *ctx)
{
    WuBuNestLevel lvl;
    memset(&lvl, 0, sizeof(lvl));
    lvl.name   = "WuBuRegister (4x f16 / 8x int8 in uint64_t)";
    lvl.scale  = WUBU_SCALE_REGISTER;
    lvl.inv    = wubu_invariant_make(0, sizeof(uint64_t), sizeof(uint64_t), 4, 1);
    lvl.ctx    = ctx;
    lvl.pack   = reg_pack_fn;
    lvl.step   = reg_step_fn;
    lvl.unpack = reg_unpack_fn;
    return lvl;
}
