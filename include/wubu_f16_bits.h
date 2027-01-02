/*
 * wubu_f16_bits.h -- binary16 <-> binary32 as one integer bit ladder.
 *
 * Consolidated from wubu-register-stacking/src/wubu_f16_bits.h.  One owner for:
 *   - f16 -> f32 and f32 -> f16 (careful + branchless fast encoder)
 *   - the f16 <-> f64 / f128 ladder (no softfloat, all integer bit work)
 *   - explicit byte-order helpers for on-disk f16 cells
 *   - 8-lane F16C widen/pack helpers with scalar fallbacks
 *
 * The value is assembled as a bit pattern from sign / exponent / mantissa and
 * memcpy'd into a float so a disagreement is diagnosable to the bit instead of
 * hiding inside a cast.  The fast encoder is proved bit-identical to the
 * careful encoder over every 32-bit pattern by tests/test_register.c.
 */
#ifndef WUBU_F16_BITS_H
#define WUBU_F16_BITS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define WUBU_F16_X86 1
#include <immintrin.h>
#define WUBU_F16_TARGET_F16C __attribute__((target("avx2,f16c")))
#else
#define WUBU_F16_X86 0
#define WUBU_F16_TARGET_F16C
#endif

/* ------------------------------------------------------------------------- */
/* f16 bits -> f32 bits (integer only)                                       */
/* ------------------------------------------------------------------------- */

static inline uint32_t wubu_f32_bits_from_f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;

    if (exp == 0u) {
        if (mant == 0u) return sign;
        const int shift = __builtin_clz(mant) - 21;
        const uint32_t m = (mant << shift) & 0x3FFu;
        return sign | ((113u - (uint32_t)shift) << 23) | (m << 13);
    }
    if (exp == 31u) {
        return sign | 0x7F800000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

static inline float wubu_f16_to_f32(uint16_t h)
{
    uint32_t bits = wubu_f32_bits_from_f16(h);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* Explicit byte order for f16 cells on the wire.  big_endian selects which
 * byte carries the sign bit. */
static inline uint16_t wubu_f16_from_bytes(const uint8_t *p, int big_endian)
{
    if (!p) return 0u;
    return big_endian ? (uint16_t)(((uint16_t)p[0] << 8) | p[1])
                      : (uint16_t)(((uint16_t)p[1] << 8) | p[0]);
}

static inline void wubu_f16_to_bytes(uint16_t h, uint8_t *p, int big_endian)
{
    if (!p) return;
    if (big_endian) { p[0] = (uint8_t)(h >> 8); p[1] = (uint8_t)(h & 0xFFu); }
    else            { p[0] = (uint8_t)(h & 0xFFu); p[1] = (uint8_t)(h >> 8); }
}

/* ------------------------------------------------------------------------- */
/* f32 bits -> f16 bits (careful: NaN keeps payload, RNE, overflow saturates) */
/* ------------------------------------------------------------------------- */

static inline uint16_t wubu_f16_from_f32_bits(uint32_t f)
{
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t mag  = f & 0x7FFFFFFFu;

    if (mag >= 0x7F800000u) {
        if (mag == 0x7F800000u) return (uint16_t)(sign | 0x7C00u);
        uint32_t payload = (mag >> 13) & 0x3FFu;
        if (payload == 0u) payload = 1u;
        return (uint16_t)(sign | 0x7C00u | payload);
    }

    const int32_t e = (int32_t)((mag >> 23) & 0xFFu);
    const uint32_t m = mag & 0x7FFFFFu;

    if (e == 0) return (uint16_t)sign;               /* f32 subnormal < f16 range */

    const int32_t he = e - 127 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);

    if (he <= 0) {                                   /* f16 subnormal */
        const int sh = 13 + (1 - he);
        if (sh >= 25) return (uint16_t)sign;
        const uint32_t mm   = m | 0x800000u;
        const uint32_t q    = mm >> sh;
        const uint32_t rem  = mm & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        uint32_t r = q;
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }

    const uint32_t q   = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    uint16_t out = (uint16_t)(sign | ((uint32_t)he << 10) | q);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) out++;
    return out;
}

/* Reference name used by the register-stacking ladder. */
static inline uint16_t wubu_f16_bits_from_f32(uint32_t f)
{
    return wubu_f16_from_f32_bits(f);
}

/* Branchless encoder for the f16 normal range.  Ties-to-even written as an
 * integer add whose carry propagates out of the 10-bit mantissa field into the
 * exponent.  Rare cases (NaN/inf, f32 subnormals, f16 subnormals, overflow)
 * delegate to the careful encoder, so the result is bit-identical over all
 * 2^32 inputs. */
static inline uint16_t wubu_f16_bits_from_f32_fast(uint32_t f)
{
    const uint32_t mag = f & 0x7FFFFFFFu;
    const uint32_t he  = (mag >> 23) - 112u;          /* e - 127 + 15 */
    const uint32_t m   = mag & 0x7FFFFFu;
    if (he - 1u < 30u) {                              /* he in [1,30] */
        const uint32_t r = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
        return (uint16_t)(((f >> 16) & 0x8000u) | ((he << 10) + r));
    }
    return wubu_f16_from_f32_bits(f);
}

static inline uint16_t wubu_f32_to_f16(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return wubu_f16_from_f32_bits(bits);
}

static inline uint16_t wubu_f16_from_f32(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return wubu_f16_bits_from_f32_fast(bits);
}

/* ------------------------------------------------------------------------- */
/* The ladder: f16 <-> f64 <-> f128, all integer bit work                     */
/* ------------------------------------------------------------------------- */

static inline uint64_t wubu_f64_bits_from_f16(uint16_t h)
{
    const uint64_t sign = (uint64_t)(h >> 15) << 63;
    const int exp  = (int)((h >> 10) & 0x1Fu);
    const uint64_t mant = (uint64_t)(h & 0x3FFu);

    if (exp == 0) {
        if (mant == 0) return sign;
        const int p = 31 - __builtin_clz((uint32_t)mant);
        const uint64_t rest = mant - (1u << p);
        return sign | ((uint64_t)(999 + p) << 52) | (rest << (52 - p));
    }
    if (exp == 31) return sign | (0x7FFull << 52) | (mant << 42);
    return sign | ((uint64_t)(exp - 15 + 1023) << 52) | (mant << 42);
}

static inline uint16_t wubu_f16_bits_from_f64(uint64_t d)
{
    const uint16_t sign = (uint16_t)((d >> 48) & 0x8000u);
    const uint64_t mag  = d & 0x7FFFFFFFFFFFFFFFull;

    if (mag >= 0x7FF0000000000000ull) {
        if (mag == 0x7FF0000000000000ull) return (uint16_t)(sign | 0x7C00u);
        uint16_t pay = (uint16_t)((mag >> 42) & 0x3FFu);
        if (pay == 0u) pay = 1u;
        return (uint16_t)(sign | 0x7C00u | pay);
    }

    const int e = (int)((mag >> 52) & 0x7FFull);
    const uint64_t m = mag & 0xFFFFFFFFFFFFFull;

    if (e == 0) return sign;

    const int he = e - 1023 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);

    if (he <= 0) {
        const int sh = 42 + (1 - he);
        if (sh >= 54) return sign;
        const uint64_t mm   = m | (1ull << 52);
        const uint64_t q    = mm >> sh;
        const uint64_t rem  = mm & ((1ull << sh) - 1ull);
        const uint64_t half = 1ull << (sh - 1);
        uint64_t r = q;
        if (rem > half || (rem == half && (r & 1ull))) r++;
        return (uint16_t)(sign | r);
    }

    const uint64_t q   = m >> 42;
    const uint64_t rem = m & ((1ull << 42) - 1ull);
    const uint64_t half = 1ull << 41;
    uint16_t out = (uint16_t)(sign | ((uint32_t)he << 10) | (uint32_t)q);
    if (rem > half || (rem == half && (q & 1ull))) out++;
    return out;
}

static inline double wubu_f16_to_f64(uint16_t h)
{
    uint64_t b = wubu_f64_bits_from_f16(h);
    double d;
    memcpy(&d, &b, sizeof(d));
    return d;
}

static inline uint16_t wubu_f64_to_f16(double d)
{
    uint64_t b;
    memcpy(&b, &d, sizeof(b));
    return wubu_f16_bits_from_f64(b);
}

#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 wubu_u128;

#define WUBU_F128_FRAC_MASK ((((wubu_u128)1) << 112) - 1)

static inline wubu_u128 wubu_f128_bits_from_f16(uint16_t h)
{
    const wubu_u128 sign = ((wubu_u128)(h >> 15)) << 127;
    const int exp = (int)((h >> 10) & 0x1Fu);
    const uint32_t mant = (uint32_t)(h & 0x3FFu);

    if (exp == 0) {
        if (mant == 0) return sign;
        const int p = 31 - __builtin_clz(mant);
        const uint32_t rest = mant - (1u << p);
        return sign | ((wubu_u128)(16359 + p) << 112) |
               ((wubu_u128)rest << (112 - p));
    }
    if (exp == 31) {
        return sign | ((wubu_u128)0x7FFF << 112) | ((wubu_u128)mant << 102);
    }
    return sign | ((wubu_u128)(exp - 15 + 16383) << 112) |
           ((wubu_u128)mant << 102);
}

static inline uint16_t wubu_f16_bits_from_f128(wubu_u128 v)
{
    const uint16_t sign = (uint16_t)(((v >> 127) & 1u) << 15);
    const int ex = (int)((v >> 112) & 0x7FFFu);
    const wubu_u128 frac = v & WUBU_F128_FRAC_MASK;

    if (ex == 0x7FFF) {
        if (frac == 0) return (uint16_t)(sign | 0x7C00u);
        uint16_t pay = (uint16_t)((frac >> 102) & 0x3FFu);
        if (pay == 0u) pay = 1u;
        return (uint16_t)(sign | 0x7C00u | pay);
    }
    if (ex == 0) return sign;

    const int he = ex - 16383 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);

    if (he <= 0) {
        const int sh = 102 + (1 - he);
        if (sh >= 114) return sign;
        const wubu_u128 mm   = frac | ((wubu_u128)1 << 112);
        const wubu_u128 q    = mm >> sh;
        const wubu_u128 rem  = mm & ((((wubu_u128)1) << sh) - 1);
        const wubu_u128 half = ((wubu_u128)1) << (sh - 1);
        uint16_t r = (uint16_t)q;
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }

    const wubu_u128 q    = frac >> 102;
    const wubu_u128 rem  = frac & ((((wubu_u128)1) << 102) - 1);
    const wubu_u128 half = ((wubu_u128)1) << 101;
    uint16_t out = (uint16_t)(sign | ((uint16_t)he << 10) | (uint16_t)q);
    if (rem > half || (rem == half && (q & 1u))) out++;
    return out;
}

static inline __float128 wubu_f16_to_f128(uint16_t h)
{
    wubu_u128 b = wubu_f128_bits_from_f16(h);
    __float128 q;
    memcpy(&q, &b, sizeof(q));
    return q;
}

/* Container mode: the same 16-bit cell used as a transport word rather than a
 * number (a binary64 takes four cells, a binary128 takes eight, little-endian
 * by significance). */
static inline void wubu_slot_put_u64(uint16_t slot[4], uint64_t v)
{
    slot[0] = (uint16_t)(v & 0xFFFFu);
    slot[1] = (uint16_t)((v >> 16) & 0xFFFFu);
    slot[2] = (uint16_t)((v >> 32) & 0xFFFFu);
    slot[3] = (uint16_t)((v >> 48) & 0xFFFFu);
}

static inline uint64_t wubu_slot_get_u64(const uint16_t slot[4])
{
    return (uint64_t)slot[0] | ((uint64_t)slot[1] << 16) |
           ((uint64_t)slot[2] << 32) | ((uint64_t)slot[3] << 48);
}

static inline void wubu_slot_put_u128(uint16_t slot[8], wubu_u128 v)
{
    for (int i = 0; i < 8; ++i) slot[i] = (uint16_t)((v >> (16 * i)) & 0xFFFFu);
}

static inline wubu_u128 wubu_slot_get_u128(const uint16_t slot[8])
{
    wubu_u128 v = 0;
    for (int i = 0; i < 8; ++i) v |= (wubu_u128)slot[i] << (16 * i);
    return v;
}

static inline void wubu_slot_put_u64_order(uint16_t slot[4], uint64_t v,
                                           int hi_word_first)
{
    if (!hi_word_first) { wubu_slot_put_u64(slot, v); return; }
    slot[0] = (uint16_t)((v >> 48) & 0xFFFFu);
    slot[1] = (uint16_t)((v >> 32) & 0xFFFFu);
    slot[2] = (uint16_t)((v >> 16) & 0xFFFFu);
    slot[3] = (uint16_t)(v & 0xFFFFu);
}

static inline uint64_t wubu_slot_get_u64_order(const uint16_t slot[4],
                                               int hi_word_first)
{
    if (!hi_word_first) return wubu_slot_get_u64(slot);
    return ((uint64_t)slot[0] << 48) | ((uint64_t)slot[1] << 32) |
           ((uint64_t)slot[2] << 16) | (uint64_t)slot[3];
}
#endif /* __SIZEOF_INT128__ */

/* ------------------------------------------------------------------------- */
/* 8-lane widen/pack helpers (F16C when the CPU supports it)                 */
/* ------------------------------------------------------------------------- */

static inline void wubu_f16_widen8_scalar(const uint16_t in[8], float out[8])
{
    for (int i = 0; i < 8; ++i) out[i] = wubu_f16_to_f32(in[i]);
}

static inline void wubu_f16_pack8_scalar(const float in[8], uint16_t out[8])
{
    for (int i = 0; i < 8; ++i) out[i] = wubu_f16_from_f32(in[i]);
}

#if WUBU_F16_X86
WUBU_F16_TARGET_F16C
static inline void wubu_f16_widen8_f16c(const uint16_t in[8], float out[8])
{
    __m128i h = _mm_loadu_si128((const __m128i *)(const void *)in);
    _mm256_storeu_ps(out, _mm256_cvtph_ps(h));
}

WUBU_F16_TARGET_F16C
static inline void wubu_f16_pack8_f16c(const float in[8], uint16_t out[8])
{
    __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(in),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128((__m128i *)(void *)out, h);
}
#endif

/* Runtime CPU check for the AVX2+F16C helpers.  Never inline AVX2/F16C
 * instructions without this: on pre-Haswell x86_64 they raise SIGILL. */
static inline int wubu_f16_x86_has_f16c(void)
{
#if WUBU_F16_X86 && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#else
    return 0;
#endif
}

static inline void wubu_f16_widen8(const uint16_t in[8], float out[8])
{
    if (!in || !out) return;
#if WUBU_F16_X86
    if (wubu_f16_x86_has_f16c()) {
        wubu_f16_widen8_f16c(in, out);
        return;
    }
#endif
    wubu_f16_widen8_scalar(in, out);
}

static inline void wubu_f16_pack8(const float in[8], uint16_t out[8])
{
    if (!in || !out) return;
#if WUBU_F16_X86
    if (wubu_f16_x86_has_f16c()) {
        wubu_f16_pack8_f16c(in, out);
        return;
    }
#endif
    wubu_f16_pack8_scalar(in, out);
}

static inline void wubu_f16_widen_array(const uint16_t *in, float *out, size_t n)
{
    if (!in || !out) return;
    size_t i = 0;
    for (; n - i >= 8; i += 8) wubu_f16_widen8(in + i, out + i);
    for (; i < n; ++i) out[i] = wubu_f16_to_f32(in[i]);
}

static inline void wubu_f16_pack_array(const float *in, uint16_t *out, size_t n)
{
    if (!in || !out) return;
    size_t i = 0;
    for (; n - i >= 8; i += 8) wubu_f16_pack8(in + i, out + i);
    for (; i < n; ++i) out[i] = wubu_f16_from_f32(in[i]);
}

#endif /* WUBU_F16_BITS_H */
