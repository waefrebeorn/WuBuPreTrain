#include "wubu_register.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__F16C__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__AVX512VNNI__)
#include <immintrin.h>
#endif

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

uint64_t wubu_reg_pack4_f16(const float in[4])
{
    uint64_t r = 0;
    for (int i = 0; i < 4; i++) {
        r |= ((uint64_t)wubu_f32_to_f16(in[i]) << (i * 16));
    }
    return r;
}

void wubu_reg_unpack4_f16(uint64_t reg, float out[4])
{
    for (int i = 0; i < 4; i++) {
        out[i] = wubu_f16_to_f32((uint16_t)((reg >> (i * 16)) & 0xFFFFu));
    }
}

size_t wubu_reg_pack_array_f16(const float *src, size_t n, uint64_t *dst_regs)
{
    size_t n_regs = (n + 3u) / 4u;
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
    size_t n_regs = (n + 3u) / 4u;
    for (size_t r = 0; r < n_regs; r++) {
        float tmp[4];
        wubu_reg_unpack4_f16(src_regs[r], tmp);
        size_t base = r * 4u;
        for (size_t k = 0; k < 4u && (base + k) < n; k++) dst[base + k] = tmp[k];
    }
}

float wubu_reg_dot_f16(const uint64_t *a_regs, const uint64_t *b_regs, size_t n)
{
    size_t n_regs = (n + 3u) / 4u;
    float acc = 0.0f;
    for (size_t r = 0; r < n_regs; r++) {
        uint64_t ra = a_regs[r];
        uint64_t rb = b_regs[r];
        size_t base = r * 4u;
        size_t lanes = (n - base < 4u) ? (n - base) : 4u;
        for (size_t k = 0; k < lanes; k++) {
            uint16_t ha = (uint16_t)((ra >> (k * 16u)) & 0xFFFFu);
            uint16_t hb = (uint16_t)((rb >> (k * 16u)) & 0xFFFFu);
            acc += wubu_f16_to_f32(ha) * wubu_f16_to_f32(hb);
        }
    }
    return acc;
}

uint64_t wubu_reg_pack8_i8(const float in[8], float *out_scale)
{
    float amax = 0.0f;
    for (int i = 0; i < 8; i++) {
        float a = fabsf(in[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    if (out_scale) *out_scale = scale;
    float inv = 1.0f / scale;

    uint64_t reg = 0;
    for (int i = 0; i < 8; i++) {
        float qf = roundf(in[i] * inv);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        int8_t qi = (int8_t)qf;
        reg |= ((uint64_t)(uint8_t)qi << (i * 8));
    }
    return reg;
}

void wubu_reg_unpack8_i8(uint64_t reg, float scale, float out[8])
{
    for (int i = 0; i < 8; i++) {
        int8_t qi = (int8_t)(uint8_t)((reg >> (i * 8)) & 0xFFu);
        out[i] = (float)qi * scale;
    }
}

float wubu_reg_dot8_i8(uint64_t a_reg, float a_scale, uint64_t b_reg, float b_scale)
{
#if defined(__AVX2__)
    __m128i va = _mm_cvtsi64_si128((long long)a_reg);
    __m128i vb = _mm_cvtsi64_si128((long long)b_reg);
    __m128i va16 = _mm_cvtepi8_epi16(va);
    __m128i vb16 = _mm_cvtepi8_epi16(vb);
    __m128i prod = _mm_madd_epi16(va16, vb16);
    __m128i hi   = _mm_unpackhi_epi64(prod, prod);
    __m128i sum2 = _mm_add_epi32(prod, hi);
    __m128i sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 1));
    int32_t idot = _mm_cvtsi128_si32(sum1);
    return (float)idot * (a_scale * b_scale);
#else
    int32_t idot = 0;
    for (int i = 0; i < 8; i++) {
        int8_t qa = (int8_t)(uint8_t)((a_reg >> (i * 8)) & 0xFFu);
        int8_t qb = (int8_t)(uint8_t)((b_reg >> (i * 8)) & 0xFFu);
        idot += (int32_t)qa * (int32_t)qb;
    }
    return (float)idot * (a_scale * b_scale);
#endif
}

uint64_t wubu_reg_pack8_u8_asym(const float in[8], float *out_scale, float *out_min)
{
    float mn = in[0], mx = in[0];
    for (int i = 1; i < 8; i++) {
        if (in[i] < mn) mn = in[i];
        if (in[i] > mx) mx = in[i];
    }
    float span = mx - mn;
    float scale = (span > 1e-12f) ? (span / 255.0f) : 1.0f;
    if (out_scale) *out_scale = scale;
    if (out_min)   *out_min   = mn;
    float inv = 1.0f / scale;

    uint64_t reg = 0;
    for (int i = 0; i < 8; i++) {
        float qf = roundf((in[i] - mn) * inv);
        if (qf < 0.0f) qf = 0.0f;
        if (qf > 255.0f) qf = 255.0f;
        uint8_t qu = (uint8_t)qf;
        reg |= ((uint64_t)qu << (i * 8));
    }
    return reg;
}

void wubu_reg_unpack8_u8_asym(uint64_t reg, float scale, float min_val, float out[8])
{
    for (int i = 0; i < 8; i++) {
        uint8_t qu = (uint8_t)((reg >> (i * 8)) & 0xFFu);
        out[i] = min_val + (float)qu * scale;
    }
}

int wubu_packed_f16_init(WuBuPackedMatrixF16 *pm, const float *src, size_t rows, size_t cols)
{
    if (!pm || !src || rows == 0 || cols == 0) return -1;
    pm->rows         = rows;
    pm->cols         = cols;
    pm->regs_per_row = (cols + 3u) / 4u;
    pm->f32_bytes    = rows * cols * sizeof(float);
    pm->packed_bytes = rows * pm->regs_per_row * sizeof(uint64_t);
    pm->regs         = (uint64_t *)malloc(pm->packed_bytes);
    if (!pm->regs) return -2;
    for (size_t r = 0; r < rows; r++) {
        wubu_reg_pack_array_f16(&src[r * cols], cols, &pm->regs[r * pm->regs_per_row]);
    }
    return 0;
}

void wubu_packed_f16_destroy(WuBuPackedMatrixF16 *pm)
{
    if (!pm) return;
    free(pm->regs);
    memset(pm, 0, sizeof(*pm));
}

void wubu_packed_f16_matvec(const WuBuPackedMatrixF16 *pm, const float *x, float *y)
{
    if (!pm || !pm->regs || !x || !y) return;
#if defined(__F16C__) && defined(__AVX2__) && defined(__FMA__)
    const size_t cols = pm->cols;
    for (size_t r = 0; r < pm->rows; r++) {
        const uint16_t *w16 = (const uint16_t *)&pm->regs[r * pm->regs_per_row];
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t c = 0;
        for (; c + 15u < cols; c += 16u) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(w16 + c));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(w16 + c + 8u));
            __m256  f0 = _mm256_cvtph_ps(h0);
            __m256  f1 = _mm256_cvtph_ps(h1);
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
        float sum = _mm_cvtss_f32(s1);
        for (; c < cols; c++) {
            sum += _cvtsh_ss(w16[c]) * x[c];
        }
        y[r] = sum;
    }
#else
    uint64_t stack_x[128];
    uint64_t *x_regs = (pm->regs_per_row <= 128u)
        ? stack_x
        : (uint64_t *)malloc(pm->regs_per_row * sizeof(uint64_t));
    if (!x_regs) return;
    wubu_reg_pack_array_f16(x, pm->cols, x_regs);
    for (size_t r = 0; r < pm->rows; r++) {
        y[r] = wubu_reg_dot_f16(&pm->regs[r * pm->regs_per_row], x_regs, pm->cols);
    }
    if (x_regs != stack_x) free(x_regs);
#endif
}

void wubu_int8_matvec_simd(const int8_t *W, const float *w_scales,
                           const int8_t *x, float x_scale,
                           float *y, size_t rows, size_t cols)
{
    if (!W || !x || !y || rows == 0u || cols == 0u) return;
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
    /* Pre-shift x to unsigned u = x + 128 so vpdpbusd(u, w) = sum((x+128)*w) = sum(x*w) + 128*sum(w). */
    const __m512i v128  = _mm512_set1_epi8((char)128);
    const __m512i vones = _mm512_set1_epi8(1);
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wrow = W + r * cols;
        __m512i acc_dot  = _mm512_setzero_si512();
        __m512i acc_wsum = _mm512_setzero_si512();
        size_t k = 0;
        for (; k + 63u < cols; k += 64u) {
            __m512i vx = _mm512_loadu_si512((const void *)(x + k));
            __m512i vw = _mm512_loadu_si512((const void *)(wrow + k));
            __m512i ux = _mm512_xor_si512(vx, v128); /* x + 128 mod 256 -> uint8 in [0,255] */
            acc_dot  = _mm512_dpbusd_epi32(acc_dot, ux, vw);
            acc_wsum = _mm512_dpbusd_epi32(acc_wsum, vones, vw);
        }
        int32_t idot = _mm512_reduce_add_epi32(acc_dot) - 128 * _mm512_reduce_add_epi32(acc_wsum);
        for (; k < cols; k++) {
            idot += (int32_t)wrow[k] * (int32_t)x[k];
        }
        float ws = w_scales ? w_scales[r] : 1.0f;
        y[r] = (float)idot * (ws * x_scale);
    }
#elif defined(__AVX2__)
    const __m256i vones = _mm256_set1_epi16(1);
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wrow = W + r * cols;
        __m256i acc = _mm256_setzero_si256();
        size_t k = 0;
        for (; k + 31u < cols; k += 32u) {
            __m256i vx  = _mm256_loadu_si256((const __m256i *)(x + k));
            __m256i vw  = _mm256_loadu_si256((const __m256i *)(wrow + k));
            __m256i ax  = _mm256_sign_epi8(vx, vx); /* |x| as uint8 (note -128 saturates if present; safe for [-127,127]) */
            __m256i sw  = _mm256_sign_epi8(vw, vx);
            __m256i p16 = _mm256_maddubs_epi16(ax, sw);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, vones));
        }
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s4 = _mm_add_epi32(lo, hi);
        __m128i s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
        __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 1));
        int32_t idot = _mm_cvtsi128_si32(s1);
        for (; k < cols; k++) {
            idot += (int32_t)wrow[k] * (int32_t)x[k];
        }
        float ws = w_scales ? w_scales[r] : 1.0f;
        y[r] = (float)idot * (ws * x_scale);
    }
#else
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wrow = W + r * cols;
        int32_t idot = 0;
        for (size_t k = 0; k < cols; k++) {
            idot += (int32_t)wrow[k] * (int32_t)x[k];
        }
        float ws = w_scales ? w_scales[r] : 1.0f;
        y[r] = (float)idot * (ws * x_scale);
    }
#endif
}

/* ---------------- Wave 4B Ternary, u8xi8, and Q4_0 SIMD Kernels ---------------- */

float wubu_ternary_quantize_row(const float *w, size_t cols, int8_t *out_trits)
{
    if (!w || !out_trits || cols == 0u) return 0.0f;
    double abs_sum = 0.0;
    for (size_t c = 0; c < cols; c++) abs_sum += fabs((double)w[c]);
    float gamma = (float)(abs_sum / (double)cols);
    if (gamma < 1e-8f) {
        memset(out_trits, 0, cols * sizeof(int8_t));
        return 0.0f;
    }
    float inv_g = 1.0f / gamma;
    for (size_t c = 0; c < cols; c++) {
        float q = w[c] * inv_g;
        if (q > 0.5f) out_trits[c] = 1;
        else if (q < -0.5f) out_trits[c] = -1;
        else out_trits[c] = 0;
    }
    return gamma;
}

void wubu_ternary_pack_2bit(const int8_t *trits, size_t cols, uint8_t *out_packed)
{
    if (!trits || !out_packed || cols == 0u) return;
    size_t n_bytes = (cols + 3u) / 4u;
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

void wubu_ternary_matvec_avx2(const uint8_t *packed_W, const float *row_scales,
                              const float *x, float *y, size_t rows, size_t cols)
{
    if (!packed_W || !row_scales || !x || !y || rows == 0u || cols == 0u) return;
    const size_t row_bytes = (cols + 3u) / 4u;
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *pr = packed_W + r * row_bytes;
        float acc = 0.0f;
        size_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 vsum = _mm256_setzero_ps();
        for (; c + 7u < cols; c += 8u) {
            uint8_t b0 = pr[c >> 2];
            uint8_t b1 = pr[(c >> 2) + 1u];
            float w8[8];
            for (int k = 0; k < 4; k++) {
                uint8_t c0 = (uint8_t)((b0 >> (2 * k)) & 3u);
                uint8_t c1 = (uint8_t)((b1 >> (2 * k)) & 3u);
                w8[k]     = (c0 == 1u) ? 1.0f : ((c0 == 3u) ? -1.0f : 0.0f);
                w8[k + 4] = (c1 == 1u) ? 1.0f : ((c1 == 3u) ? -1.0f : 0.0f);
            }
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(w8), _mm256_loadu_ps(x + c), vsum);
        }
        __m128 lo = _mm256_castps256_ps128(vsum);
        __m128 hi = _mm256_extractf128_ps(vsum, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        acc += _mm_cvtss_f32(s1);
#endif
        for (; c < cols; c++) {
            uint8_t code = (uint8_t)((pr[c >> 2] >> (2u * (c & 3u))) & 3u);
            if (code == 1u) acc += x[c];
            else if (code == 3u) acc -= x[c];
        }
        y[r] = acc * row_scales[r];
    }
}

void wubu_u8_i8_matvec_simd(const int8_t *W, const float *w_scales,
                            const uint8_t *x_u8, float x_scale, int32_t x_zp,
                            float *y, size_t rows, size_t cols)
{
    if (!W || !w_scales || !x_u8 || !y || rows == 0u || cols == 0u) return;
    for (size_t r = 0; r < rows; r++) {
        const int8_t *wr = W + r * cols;
        int64_t dot = 0;
        int64_t wsum = 0;
        size_t c = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
        __m512i vdot = _mm512_setzero_si512();
        __m512i vones = _mm512_set1_epi8(1);
        __m512i vwsum = _mm512_setzero_si512();
        for (; c + 63u < cols; c += 64u) {
            __m512i vx = _mm512_loadu_si512((const void *)(x_u8 + c));
            __m512i vw = _mm512_loadu_si512((const void *)(wr + c));
            vdot  = _mm512_dpbusd_epi32(vdot, vx, vw);
            vwsum = _mm512_dpbusd_epi32(vwsum, vones, vw);
        }
        dot  += (int64_t)_mm512_reduce_add_epi32(vdot);
        wsum += (int64_t)_mm512_reduce_add_epi32(vwsum);
#elif defined(__AVX2__)
        __m256i vdot  = _mm256_setzero_si256();
        __m256i vwsum = _mm256_setzero_si256();
        __m256i v1_16 = _mm256_set1_epi16(1);
        __m256i v1_8  = _mm256_set1_epi8(1);
        for (; c + 31u < cols; c += 32u) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)(x_u8 + c));
            __m256i vw = _mm256_loadu_si256((const __m256i *)(wr + c));
            __m256i p16 = _mm256_maddubs_epi16(vx, vw);
            __m256i w16 = _mm256_maddubs_epi16(v1_8, vw);
            vdot  = _mm256_add_epi32(vdot,  _mm256_madd_epi16(p16, v1_16));
            vwsum = _mm256_add_epi32(vwsum, _mm256_madd_epi16(w16, v1_16));
        }
        int32_t d_tmp[8], w_tmp[8];
        _mm256_storeu_si256((__m256i *)d_tmp, vdot);
        _mm256_storeu_si256((__m256i *)w_tmp, vwsum);
        for (int k = 0; k < 8; k++) { dot += d_tmp[k]; wsum += w_tmp[k]; }
#endif
        for (; c < cols; c++) {
            dot  += (int64_t)x_u8[c] * (int64_t)wr[c];
            wsum += (int64_t)wr[c];
        }
        int64_t corrected = dot - (int64_t)x_zp * wsum;
        y[r] = (float)((double)corrected * (double)w_scales[r] * (double)x_scale);
    }
}

void wubu_q4_0_quantize_row(const float *w, size_t cols, WuBuQ4_0Block *out_blocks)
{
    if (!w || !out_blocks || cols == 0u) return;
    size_t n_blocks = (cols + 31u) / 32u;
    for (size_t b = 0; b < n_blocks; b++) {
        size_t base = b * 32u;
        size_t len = (base + 32u <= cols) ? 32u : (cols - base);
        float amax = 0.0f;
        for (size_t i = 0; i < len; i++) {
            float a = fabsf(w[base + i]);
            if (a > amax) amax = a;
        }
        float scale = amax / 7.0f;
        float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
        out_blocks[b].scale = scale;
        for (size_t i = 0; i < 16u; i++) {
            size_t i0 = 2u * i;
            size_t i1 = 2u * i + 1u;
            int q0 = (i0 < len) ? (int)lrintf(w[base + i0] * inv_s) : 0;
            int q1 = (i1 < len) ? (int)lrintf(w[base + i1] * inv_s) : 0;
            if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
            out_blocks[b].qs[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

void wubu_q4_0_matvec_simd(const WuBuQ4_0Block *W_blocks, const float *x,
                           float *y, size_t rows, size_t cols)
{
    if (!W_blocks || !x || !y || rows == 0u || cols == 0u) return;
    const size_t n_blocks = (cols + 31u) / 32u;
    for (size_t r = 0; r < rows; r++) {
        const WuBuQ4_0Block *rb = W_blocks + r * n_blocks;
        float row_sum = 0.0f;
        for (size_t b = 0; b < n_blocks; b++) {
            size_t base = b * 32u;
            size_t len = (base + 32u <= cols) ? 32u : (cols - base);
            float blk_acc = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
            if (len == 32u) {
                float w32[32];
                for (size_t i = 0; i < 16u; i++) {
                    uint8_t q = rb[b].qs[i];
                    w32[2u * i]      = (float)((int)(q & 0x0Fu) - 8);
                    w32[2u * i + 1u] = (float)((int)(q >> 4) - 8);
                }
                __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(w32 + 0),  _mm256_loadu_ps(x + base + 0));
                __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(w32 + 8),  _mm256_loadu_ps(x + base + 8));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w32 + 16), _mm256_loadu_ps(x + base + 16), s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w32 + 24), _mm256_loadu_ps(x + base + 24), s1);
                s0 = _mm256_add_ps(s0, s1);
                __m128 lo = _mm256_castps256_ps128(s0);
                __m128 hi = _mm256_extractf128_ps(s0, 1);
                __m128 t4 = _mm_add_ps(lo, hi);
                __m128 t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));
                __m128 t1 = _mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1));
                blk_acc = _mm_cvtss_f32(t1);
            } else
#endif
            {
                for (size_t i = 0; i < 16u; i++) {
                    size_t i0 = 2u * i;
                    size_t i1 = 2u * i + 1u;
                    uint8_t q = rb[b].qs[i];
                    if (i0 < len) blk_acc += (float)((int)(q & 0x0Fu) - 8) * x[base + i0];
                    if (i1 < len) blk_acc += (float)((int)(q >> 4) - 8) * x[base + i1];
                }
            }
            row_sum += blk_acc * rb[b].scale;
        }
        y[r] = row_sum;
    }
}

WuBuRegisterStacking wubu_register_stacking_cost(size_t n_elems)
{
    WuBuRegisterStacking s;
    s.n_elems            = n_elems;
    s.f32_bytes          = n_elems * sizeof(float);
    s.reg4x16_bytes      = ((n_elems + 3u) / 4u) * sizeof(uint64_t);
    size_t groups8       = (n_elems + 7u) / 8u;
    s.reg8x8_sym_bytes   = groups8 * (sizeof(uint64_t) + sizeof(float));
    s.reg8x8_asym_bytes  = groups8 * (sizeof(uint64_t) + 2u * sizeof(float));
    s.divides_16cell_reg = (n_elems % 16u == 0u);
    return s;
}

static int reg_pack_fn(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap)
{
    (void)ctx;
    if (!outer_in || !inner_buf || inner_cap < sizeof(uint64_t)) return -1;
    uint64_t packed = wubu_reg_pack4_f16((const float *)outer_in);
    memcpy(inner_buf, &packed, sizeof(uint64_t));
    return 0;
}

static int reg_step_fn(void *ctx, void *inner_buf)
{
    WuBuRegisterCtx *rctx = (WuBuRegisterCtx *)ctx;
    if (!rctx || !inner_buf) return -1;
    uint64_t reg;
    memcpy(&reg, inner_buf, sizeof(uint64_t));
    float lanes[4];
    wubu_reg_unpack4_f16(reg, lanes);
    for (int i = 0; i < 4; i++) lanes[i] *= rctx->scale;
    reg = wubu_reg_pack4_f16(lanes);
    memcpy(inner_buf, &reg, sizeof(uint64_t));
    return 0;
}

static int reg_unpack_fn(void *ctx, const void *inner_buf, void *outer_out)
{
    (void)ctx;
    if (!inner_buf || !outer_out) return -1;
    uint64_t reg;
    memcpy(&reg, inner_buf, sizeof(uint64_t));
    wubu_reg_unpack4_f16(reg, (float *)outer_out);
    return 0;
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
