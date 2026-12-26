#define _POSIX_C_SOURCE 200809L

#include "wubu_bitball.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

static int bitball_encoding_valid(WuBuBitBallEncoding encoding)
{
    return encoding == WUBU_BITBALL_PACK_TWO_BIT ||
           encoding == WUBU_BITBALL_PACK_BASE3;
}

static double bitball_clamp(double value, double low, double high)
{
    if (isnan(value)) return low;
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

/* Overflow-safe sum of |values| scaled by 1/count. Non-finite entries
 * contribute zero so extreme-scale tensors yield a finite, deterministic
 * scale instead of silently propagating NaN/Inf. */
static double bitball_clamped_absmean(const double *values, size_t count,
                                      double clip_bound)
{
    if (!values || count == 0u) return 0.0;
    double inv = 1.0 / (double)count;
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double value = values[index];
        if (!isfinite(value)) continue;
        if (value > clip_bound) value = clip_bound;
        if (value < -clip_bound) value = -clip_bound;
        sum += fabs(value) * inv;
    }
    return isfinite(sum) ? sum : 0.0;
}

static int bitball_finite_array(const double *values, size_t count)
{
    if (!values) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static int bitball_finite_bounded(const double *values, size_t count)
{
    if (!values) return 0;
    double limit = DBL_MAX / 64.0;
    for (size_t index = 0; index < count; index++) {
        double value = values[index];
        if (!isfinite(value) || fabs(value) > limit) return 0;
    }
    return 1;
}

static int bitball_sanitize_output(double *values, size_t count)
{
    int status = 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) {
            values[index] = 0.0;
            status = -1;
        }
    }
    return status;
}

static double bitball_clock_seconds(clock_t start)
{
    return (double)(clock() - start) / (double)CLOCKS_PER_SEC;
}

static int8_t bitball_trit_from_value(double value, double threshold)
{
    if (value > threshold) return 1;
    if (value < -threshold) return -1;
    return 0;
}

static uint8_t bitball_two_bit_code(int8_t trit)
{
    return (uint8_t)((int)trit + 1);
}

static int bitball_trit_from_two_bit_code(uint8_t code, int8_t *out)
{
    if (code > 2u) return -1;
    *out = (int8_t)((int)code - 1);
    return 0;
}

static uint8_t bitball_packed_byte(const WuBuBitBallMatrix *matrix,
                                   size_t row, size_t byte_col)
{
    return matrix->packed[byte_col * (size_t)matrix->rows + row];
}

static void bitball_gather_row_bytes(const WuBuBitBallMatrix *matrix,
                                     size_t row, uint8_t *out)
{
    size_t rows = (size_t)matrix->rows;
    for (size_t byte_col = 0; byte_col < matrix->packed_row_bytes;
         byte_col++) {
        out[byte_col] = matrix->packed[byte_col * rows + row];
    }
}

static void bitball_scatter_row_bytes(WuBuBitBallMatrix *matrix, size_t row,
                                      const uint8_t *in)
{
    size_t rows = (size_t)matrix->rows;
    for (size_t byte_col = 0; byte_col < matrix->packed_row_bytes;
         byte_col++) {
        matrix->packed[byte_col * rows + row] = in[byte_col];
    }
}

static int bitball_row_trit(const WuBuBitBallMatrix *matrix, size_t row,
                            size_t col, int8_t *out)
{
    if (!matrix || !out || row >= matrix->rows || col >= matrix->cols) {
        return -1;
    }
    if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
        uint8_t byte = bitball_packed_byte(matrix, row, col / 4u);
        uint8_t code = (uint8_t)((byte >> (2u * (col % 4u))) & 3u);
        return bitball_trit_from_two_bit_code(code, out);
    }
    uint8_t byte = bitball_packed_byte(matrix, row, col / 5u);
    static const uint32_t powers[5] = {1u, 3u, 9u, 27u, 81u};
    uint32_t digit = ((uint32_t)byte / powers[col % 5u]) % 3u;
    *out = (int8_t)((int)digit - 1);
    return 0;
}

void wubu_bitball_default_cfg(WuBuBitBallCfg *cfg, uint32_t rows,
                              uint32_t cols)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->rows = rows;
    cfg->cols = cols;
    cfg->group_size = cols > 0u ? cols : 1u;
    cfg->encoding = WUBU_BITBALL_PACK_BASE3;
    cfg->lut_trits = 5u;
    cfg->act_bits = 8u;
    cfg->act_shell_size = cols > 0u ? cols : 1u;
    cfg->warmup_steps = 0u;
    cfg->threshold_ratio = 0.7;
    cfg->weight_clip = 1.0;
    cfg->scale_min = 1e-6;
    cfg->scale_max = 1e6;
    cfg->shadow_lr = 0.01;
    cfg->scale_lr_mult = 1.0;
    cfg->curvature = 1.0;
    cfg->max_norm_ratio = 0.85;
    cfg->rie_eps = 1e-9;
    cfg->protect_curvature = 2.0;
    cfg->protect_sensitivity = 4.0;
    cfg->weight_decay = 0.0;
}

int wubu_bitball_cfg_validate(const WuBuBitBallCfg *cfg)
{
    if (!cfg || cfg->rows == 0u || cfg->cols == 0u) return -1;
    if (cfg->group_size == 0u) return -1;
    if (!bitball_encoding_valid(cfg->encoding)) return -1;
    if (cfg->lut_trits == 0u || cfg->lut_trits > 5u) return -1;
    if (cfg->act_bits != 4u && cfg->act_bits != 8u) return -1;
    if (cfg->act_shell_size == 0u) return -1;
    if (!(cfg->threshold_ratio >= 0.0) || !isfinite(cfg->threshold_ratio)) {
        return -1;
    }
    if (!(cfg->weight_clip > 0.0) || !isfinite(cfg->weight_clip)) return -1;
    if (!(cfg->scale_min > 0.0) || !(cfg->scale_max >= cfg->scale_min)) {
        return -1;
    }
    if (!(cfg->shadow_lr >= 0.0) || !(cfg->scale_lr_mult >= 0.0)) return -1;
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) return -1;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0)) return -1;
    if (!(cfg->rie_eps > 0.0) || !isfinite(cfg->rie_eps)) return -1;
    if (!(cfg->protect_curvature > 0.0) ||
        !(cfg->protect_sensitivity > 0.0)) return -1;
    if (!(cfg->weight_decay >= 0.0) || !isfinite(cfg->weight_decay)) {
        return -1;
    }
    return 0;
}

size_t wubu_bitball_packed_bytes(WuBuBitBallEncoding encoding, size_t count)
{
    if (count == 0u) return 0u;
    if (encoding == WUBU_BITBALL_PACK_TWO_BIT) return (count + 3u) / 4u;
    if (encoding == WUBU_BITBALL_PACK_BASE3) return (count + 4u) / 5u;
    return 0u;
}

double wubu_bitball_absmean(const double *values, size_t count)
{
    if (!values || count == 0u) return 0.0;
    return bitball_clamped_absmean(values, count, INFINITY);
}

/* Fraction of exact zeros in a tensor; used to pick the cheaper packing mode. */
double wubu_bitball_zero_density(const double *values, size_t count)
{
    if (!values || count == 0u) return 0.0;
    size_t zeros = 0u;
    for (size_t index = 0; index < count; index++) {
        if (values[index] == 0.0) zeros++;
    }
    return (double)zeros / (double)count;
}

/* Encode-mode selection driven purely by measured zero density. When zeros
 * are sparse (density below the caller-supplied threshold) the two-bit stream
 * wins because it unpacks faster; dense zero sparsity favours base-3
 * five-trits-per-byte packing, which stays below 2.0 bits/weight. */
WuBuBitBallEncoding wubu_bitball_select_encoding(const double *values,
                                                 size_t count,
                                                 double zero_density_threshold)
{
    if (!values || count == 0u || !isfinite(zero_density_threshold) ||
        zero_density_threshold < 0.0 || zero_density_threshold > 1.0) {
        return WUBU_BITBALL_PACK_BASE3;
    }
    double density = wubu_bitball_zero_density(values, count);
    return density >= zero_density_threshold ? WUBU_BITBALL_PACK_BASE3
                                             : WUBU_BITBALL_PACK_TWO_BIT;
}

int wubu_bitball_ternarize(const double *values, size_t count,
                           double threshold_ratio, double clip_bound,
                           int8_t *trits, double *scale_out)
{
    if (!values || !trits || count == 0u) return -1;
    if (!(threshold_ratio >= 0.0) || !isfinite(threshold_ratio)) return -1;
    if (!(clip_bound > 0.0) || !isfinite(clip_bound)) return -1;
    if (!bitball_finite_array(values, count)) return -1;

    double scale = bitball_clamped_absmean(values, count, clip_bound);
    if (!isfinite(scale)) return -1;
    if (scale_out) *scale_out = scale;

    double threshold = threshold_ratio * scale;
    if (!isfinite(threshold)) threshold = DBL_MAX;
    for (size_t index = 0; index < count; index++) {
        double clipped = bitball_clamp(values[index], -clip_bound, clip_bound);
        trits[index] = bitball_trit_from_value(clipped, threshold);
    }
    return 0;
}

int wubu_bitball_pack_two_bit(const int8_t *trits, size_t count,
                              uint8_t *out, size_t out_capacity,
                              size_t *bytes_written)
{
    if (!trits || !out || count == 0u) return -1;
    if (count > SIZE_MAX - 3u) return -1;
    size_t needed = wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_TWO_BIT, count);
    if (out_capacity < needed) return -1;
    for (size_t index = 0; index < count; index++) {
        if (trits[index] < -1 || trits[index] > 1) return -1;
    }
    memset(out, 0, needed);
    for (size_t index = 0; index < count; index++) {
        uint8_t code = bitball_two_bit_code(trits[index]);
        out[index / 4u] |= (uint8_t)(code << (2u * (index % 4u)));
    }
    if (bytes_written) *bytes_written = needed;
    return 0;
}

#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
static const uint8_t bitball_two_bit_vbmi_perm[64] = {
    0u, 16u, 32u, 48u, 1u, 17u, 33u, 49u, 2u, 18u, 34u, 50u, 3u, 19u, 35u, 51u,
    4u, 20u, 36u, 52u, 5u, 21u, 37u, 53u, 6u, 22u, 38u, 54u, 7u, 23u, 39u, 55u,
    8u, 24u, 40u, 56u, 9u, 25u, 41u, 57u, 10u, 26u, 42u, 58u, 11u, 27u, 43u, 59u,
    12u, 28u, 44u, 60u, 13u, 29u, 45u, 61u, 14u, 30u, 46u, 62u, 15u, 31u, 47u, 63u
};

static size_t bitball_unpack_two_bit_vbmi(const uint8_t *packed, size_t count,
                                          int8_t *trits)
{
    size_t index = 0u;
    const __m512i two_bit_mask = _mm512_set1_epi32(3);
    const __m512i perm =
        _mm512_loadu_si512((const void *)bitball_two_bit_vbmi_perm);
    const __m512i reserved = _mm512_set1_epi8(3);
    const __m512i one = _mm512_set1_epi8(1);
    for (; index + 64u <= count; index += 64u) {
        const uint8_t *src = packed + index / 4u;
        __m128i bytes = _mm_loadu_si128((const __m128i *)(const void *)src);
        __m512i expanded = _mm512_cvtepu8_epi32(bytes);
        __m128i c0 = _mm512_cvtepi32_epi8(
            _mm512_and_si512(expanded, two_bit_mask));
        __m128i c1 = _mm512_cvtepi32_epi8(
            _mm512_and_si512(_mm512_srli_epi32(expanded, 2), two_bit_mask));
        __m128i c2 = _mm512_cvtepi32_epi8(
            _mm512_and_si512(_mm512_srli_epi32(expanded, 4), two_bit_mask));
        __m128i c3 = _mm512_cvtepi32_epi8(
            _mm512_and_si512(_mm512_srli_epi32(expanded, 6), two_bit_mask));
        __m512i codes = _mm512_castsi128_si512(c0);
        codes = _mm512_inserti32x4(codes, c1, 1);
        codes = _mm512_inserti32x4(codes, c2, 2);
        codes = _mm512_inserti32x4(codes, c3, 3);
        __m512i ordered = _mm512_permutexvar_epi8(perm, codes);
        if (_mm512_cmpeq_epi8_mask(ordered, reserved) != 0) break;
        __m512i out = _mm512_sub_epi8(ordered, one);
        _mm512_storeu_si512((void *)(trits + index), out);
    }
    return index;
}

static size_t bitball_unpack_base3_vbmi(const uint8_t *packed, size_t count,
                                        int8_t *trits)
{
    size_t index = 0u;
    uint8_t digits[5][256];
    for (size_t code = 0u; code < 256u; code++) {
        uint32_t value = (uint32_t)code;
        for (size_t digit = 0u; digit < 5u; digit++) {
            digits[digit][code] = (uint8_t)(value % 3u);
            value /= 3u;
        }
    }
    uint8_t perm_index[5][64];
    __mmask64 perm_mask[5][5];
    memset(perm_mask, 0, sizeof(perm_mask));
    for (size_t chunk = 0u; chunk < 5u; chunk++) {
        for (size_t lane = 0u; lane < 64u; lane++) {
            size_t pos = chunk * 64u + lane;
            perm_index[chunk][lane] = (uint8_t)(pos / 5u);
            perm_mask[chunk][pos % 5u] |= (__mmask64)1u << lane;
        }
    }
    const __m512i low63 = _mm512_set1_epi8(63);
    const __m512i bit64 = _mm512_set1_epi8(64);
    const __m512i bit128 = _mm512_set1_epi8((char)128);
    const __m512i one = _mm512_set1_epi8(1);
    for (; index + 320u <= count; index += 320u) {
        __m512i bytes =
            _mm512_loadu_si512((const void *)(packed + index / 5u));
        __m512i idx = _mm512_and_si512(bytes, low63);
        __mmask64 hi1 = _mm512_test_epi8_mask(bytes, bit64);
        __mmask64 hi2 = _mm512_test_epi8_mask(bytes, bit128);
        __mmask64 hi3 = hi1 & hi2;
        __m512i decoded[5];
        for (size_t digit = 0u; digit < 5u; digit++) {
            __m512i t0 =
                _mm512_loadu_si512((const void *)(digits[digit] + 0u));
            __m512i t1 =
                _mm512_loadu_si512((const void *)(digits[digit] + 64u));
            __m512i t2 =
                _mm512_loadu_si512((const void *)(digits[digit] + 128u));
            __m512i t3 =
                _mm512_loadu_si512((const void *)(digits[digit] + 192u));
            __m512i value = _mm512_permutexvar_epi8(idx, t0);
            value = _mm512_mask_permutexvar_epi8(value, hi1, idx, t1);
            value = _mm512_mask_permutexvar_epi8(value, hi2, idx, t2);
            value = _mm512_mask_permutexvar_epi8(value, hi3, idx, t3);
            decoded[digit] = _mm512_sub_epi8(value, one);
        }
        for (size_t chunk = 0u; chunk < 5u; chunk++) {
            __m512i lane_index = _mm512_loadu_si512(
                (const void *)perm_index[chunk]);
            __m512i out = _mm512_maskz_permutexvar_epi8(
                perm_mask[chunk][0], lane_index, decoded[0]);
            out = _mm512_mask_permutexvar_epi8(
                out, perm_mask[chunk][1], lane_index, decoded[1]);
            out = _mm512_mask_permutexvar_epi8(
                out, perm_mask[chunk][2], lane_index, decoded[2]);
            out = _mm512_mask_permutexvar_epi8(
                out, perm_mask[chunk][3], lane_index, decoded[3]);
            out = _mm512_mask_permutexvar_epi8(
                out, perm_mask[chunk][4], lane_index, decoded[4]);
            _mm512_storeu_si512((void *)(trits + index + chunk * 64u), out);
        }
    }
    return index;
}
#endif

int wubu_bitball_unpack_two_bit(const uint8_t *packed, size_t count,
                                int8_t *trits)
{
    if (!packed || !trits || count == 0u) return -1;
    size_t index = 0u;
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    index = bitball_unpack_two_bit_vbmi(packed, count, trits);
#endif
    for (; index < count; index++) {
        uint8_t byte = packed[index / 4u];
        uint8_t code = (uint8_t)((byte >> (2u * (index % 4u))) & 3u);
        if (bitball_trit_from_two_bit_code(code, &trits[index]) != 0) {
            return -1;
        }
    }
    return 0;
}

int wubu_bitball_pack_base3(const int8_t *trits, size_t count,
                            uint8_t *out, size_t out_capacity,
                            size_t *bytes_written)
{
    if (!trits || !out || count == 0u) return -1;
    if (count > SIZE_MAX - 4u) return -1;
    size_t needed = wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_BASE3, count);
    if (out_capacity < needed) return -1;
    for (size_t index = 0; index < count; index++) {
        if (trits[index] < -1 || trits[index] > 1) return -1;
    }
    memset(out, 0, needed);
    for (size_t byte_index = 0; byte_index < needed; byte_index++) {
        size_t start = byte_index * 5u;
        uint32_t code = 0u;
        uint32_t power = 1u;
        for (size_t offset = 0; offset < 5u && start + offset < count;
             offset++) {
            int8_t trit = trits[start + offset];
            code += (uint32_t)((int)trit + 1) * power;
            power *= 3u;
        }
        out[byte_index] = (uint8_t)code;
    }
    if (bytes_written) *bytes_written = needed;
    return 0;
}

int wubu_bitball_unpack_base3(const uint8_t *packed, size_t count,
                              int8_t *trits)
{
    if (!packed || !trits || count == 0u) return -1;
    size_t index = 0u;
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    index = bitball_unpack_base3_vbmi(packed, count, trits);
#endif
    while (index < count) {
        uint32_t code = (uint32_t)packed[index / 5u];
        size_t group_end = (index / 5u + 1u) * 5u;
        if (group_end > count) group_end = count;
        while (index < group_end) {
            trits[index] = (int8_t)((int)(code % 3u) - 1);
            code /= 3u;
            index++;
        }
    }
    return 0;
}

int wubu_bitball_verify_roundtrip(const int8_t *trits, size_t count,
                                  WuBuBitBallEncoding encoding,
                                  size_t *mismatches)
{
    if (!trits || !mismatches || count == 0u) return -1;
    if (!bitball_encoding_valid(encoding)) return -1;
    size_t bytes = wubu_bitball_packed_bytes(encoding, count);
    uint8_t *packed = (uint8_t *)malloc(bytes);
    int8_t *decoded = (int8_t *)malloc(count * sizeof(int8_t));
    if (!packed || !decoded) {
        free(packed);
        free(decoded);
        return -1;
    }
    int status = -1;
    size_t written = 0u;
    if (encoding == WUBU_BITBALL_PACK_TWO_BIT) {
        status = wubu_bitball_pack_two_bit(trits, count, packed, bytes,
                                           &written);
        if (status == 0) {
            status = wubu_bitball_unpack_two_bit(packed, count, decoded);
        }
    } else {
        status = wubu_bitball_pack_base3(trits, count, packed, bytes,
                                         &written);
        if (status == 0) {
            status = wubu_bitball_unpack_base3(packed, count, decoded);
        }
    }
    if (status == 0 && written != bytes) status = -1;
    size_t count_mismatches = 0u;
    if (status == 0) {
        for (size_t index = 0; index < count; index++) {
            if (decoded[index] != trits[index]) count_mismatches++;
        }
    }
    *mismatches = count_mismatches;
    free(packed);
    free(decoded);
    return status;
}

static int bitball_matrix_valid(const WuBuBitBallMatrix *matrix)
{
    if (!matrix || !matrix->packed || !matrix->scales ||
        !matrix->shadow) return 0;
    if (matrix->rows == 0u || matrix->cols == 0u ||
        matrix->group_size == 0u || matrix->groups == 0u ||
        matrix->packed_row_bytes == 0u) return 0;
    if (wubu_bitball_cfg_validate(&matrix->cfg) != 0) return 0;
    if (matrix->cfg.rows != matrix->rows ||
        matrix->cfg.cols != matrix->cols) return 0;
    if (matrix->cfg.group_size != matrix->group_size ||
        matrix->cfg.encoding != matrix->encoding) return 0;
    return 1;
}

int wubu_bitball_matrix_init(WuBuBitBallMatrix *matrix,
                             const WuBuBitBallCfg *cfg)
{
    if (!matrix || wubu_bitball_cfg_validate(cfg) != 0) return -1;
    memset(matrix, 0, sizeof(*matrix));
    matrix->cfg = *cfg;
    matrix->rows = cfg->rows;
    matrix->cols = cfg->cols;
    matrix->group_size = cfg->group_size;
    matrix->groups = (cfg->cols - 1u) / cfg->group_size + 1u;
    matrix->encoding = cfg->encoding;
    matrix->packed_row_bytes = (uint32_t)wubu_bitball_packed_bytes(
        cfg->encoding, (size_t)cfg->cols);

    size_t cells = (size_t)cfg->rows * (size_t)cfg->cols;
    size_t scale_count = (size_t)cfg->rows * (size_t)matrix->groups;
    size_t packed_count = (size_t)cfg->rows *
                          (size_t)matrix->packed_row_bytes;
    if (cells == 0u || packed_count == 0u || scale_count == 0u) return -1;

    matrix->packed = (uint8_t *)calloc(packed_count, sizeof(uint8_t));
    matrix->scales = (double *)calloc(scale_count, sizeof(double));
    matrix->shadow = (double *)calloc(cells, sizeof(double));
    if (!matrix->packed || !matrix->scales || !matrix->shadow) {
        wubu_bitball_matrix_free(matrix);
        return -1;
    }
    return 0;
}

void wubu_bitball_matrix_free(WuBuBitBallMatrix *matrix)
{
    if (!matrix) return;
    free(matrix->packed);
    free(matrix->scales);
    free(matrix->shadow);
    memset(matrix, 0, sizeof(*matrix));
}

int wubu_bitball_matrix_quantize(WuBuBitBallMatrix *matrix,
                                 const double *weights)
{
    if (!bitball_matrix_valid(matrix) || !weights) return -1;
    size_t cells = (size_t)matrix->rows * (size_t)matrix->cols;
    if (!bitball_finite_array(weights, cells)) return -1;

    int8_t *trits = (int8_t *)malloc((size_t)matrix->cols * sizeof(int8_t));
    uint8_t *row_packed = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!trits || !row_packed) {
        free(trits);
        free(row_packed);
        return -1;
    }

    const WuBuBitBallCfg *cfg = &matrix->cfg;
    size_t factor = (size_t)matrix->group_size;
    for (size_t row = 0; row < matrix->rows; row++) {
        size_t row_offset = row * (size_t)matrix->cols;
        for (size_t col = 0; col < matrix->cols; col++) {
            matrix->shadow[row_offset + col] =
                bitball_clamp(weights[row_offset + col],
                              -cfg->weight_clip, cfg->weight_clip);
        }
        for (size_t group = 0; group < matrix->groups; group++) {
            size_t start = group * factor;
            size_t end = start + factor;
            if (end > matrix->cols) end = matrix->cols;
            size_t width = end - start;
            if (width == 0u) {
                free(trits);
                free(row_packed);
                return -1;
            }
            double inv = 1.0 / (double)width;
            double sum = 0.0;
            for (size_t col = start; col < end; col++) {
                sum += fabs(matrix->shadow[row_offset + col]) * inv;
            }
            if (!isfinite(sum)) {
                free(trits);
                free(row_packed);
                return -1;
            }
            double scale = bitball_clamp(sum, cfg->scale_min, cfg->scale_max);
            matrix->scales[row * matrix->groups + group] = scale;
            double threshold = cfg->threshold_ratio * scale;
            if (!isfinite(threshold)) threshold = DBL_MAX;
            for (size_t col = start; col < end; col++) {
                trits[col] = bitball_trit_from_value(
                    matrix->shadow[row_offset + col], threshold);
            }
        }
        size_t written = 0u;
        int status = 0;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_pack_two_bit(trits, matrix->cols,
                                               row_packed,
                                               matrix->packed_row_bytes,
                                               &written);
        } else {
            status = wubu_bitball_pack_base3(trits, matrix->cols,
                                             row_packed,
                                             matrix->packed_row_bytes,
                                             &written);
        }
        if (status != 0 || written != matrix->packed_row_bytes) {
            free(trits);
            free(row_packed);
            return -1;
        }
        bitball_scatter_row_bytes(matrix, row, row_packed);
    }
    free(trits);
    free(row_packed);
    return 0;
}

int wubu_bitball_matrix_dequantize(const WuBuBitBallMatrix *matrix,
                                   double *out)
{
    if (!bitball_matrix_valid(matrix) || !out) return -1;
    int8_t *trits = (int8_t *)malloc((size_t)matrix->cols * sizeof(int8_t));
    uint8_t *row_bytes = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!trits || !row_bytes) {
        free(trits);
        free(row_bytes);
        return -1;
    }
    for (size_t row = 0; row < matrix->rows; row++) {
        bitball_gather_row_bytes(matrix, row, row_bytes);
        int status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_unpack_two_bit(row_bytes, matrix->cols,
                                                 trits);
        } else {
            status = wubu_bitball_unpack_base3(row_bytes, matrix->cols,
                                               trits);
        }
        if (status != 0) {
            free(trits);
            free(row_bytes);
            return -1;
        }
        for (size_t col = 0; col < matrix->cols; col++) {
            size_t group = col / matrix->group_size;
            double scale = matrix->scales[row * matrix->groups + group];
            if (!isfinite(scale)) {
                free(trits);
                free(row_bytes);
                return -1;
            }
            out[row * (size_t)matrix->cols + col] =
                (double)trits[col] * scale;
        }
    }
    free(trits);
    free(row_bytes);
    return 0;
}

int wubu_bitball_matrix_verify(const WuBuBitBallMatrix *matrix,
                               size_t *mismatches)
{
    if (!bitball_matrix_valid(matrix) || !mismatches) return -1;
    *mismatches = 0u;
    int8_t *trits = (int8_t *)malloc((size_t)matrix->cols * sizeof(int8_t));
    uint8_t *row_bytes = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!trits || !row_bytes) {
        free(trits);
        free(row_bytes);
        return -1;
    }

    const WuBuBitBallCfg *cfg = &matrix->cfg;
    for (size_t row = 0; row < matrix->rows; row++) {
        size_t row_offset = row * (size_t)matrix->cols;
        bitball_gather_row_bytes(matrix, row, row_bytes);
        int status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_unpack_two_bit(row_bytes, matrix->cols,
                                                 trits);
        } else {
            status = wubu_bitball_unpack_base3(row_bytes, matrix->cols,
                                               trits);
        }
        if (status != 0) {
            free(trits);
            free(row_bytes);
            return -1;
        }
        for (size_t group = 0; group < matrix->groups; group++) {
            double scale = matrix->scales[row * matrix->groups + group];
            if (!isfinite(scale) || scale < cfg->scale_min ||
                scale > cfg->scale_max) {
                (*mismatches)++;
                continue;
            }
            size_t start = group * (size_t)matrix->group_size;
            size_t end = start + matrix->group_size;
            if (end > matrix->cols) end = matrix->cols;
            double threshold = cfg->threshold_ratio * scale;
            if (!isfinite(threshold)) threshold = DBL_MAX;
            for (size_t col = start; col < end; col++) {
                int8_t expected = bitball_trit_from_value(
                    matrix->shadow[row_offset + col], threshold);
                if (trits[col] != expected) (*mismatches)++;
            }
        }
    }
    free(trits);
    free(row_bytes);
    return 0;
}

double wubu_bitball_matrix_relative_error(const WuBuBitBallMatrix *matrix,
                                          const double *weights)
{
    if (!bitball_matrix_valid(matrix) || !weights) return -1.0;
    size_t cells = (size_t)matrix->rows * (size_t)matrix->cols;
    if (!bitball_finite_array(weights, cells)) return -1.0;
    double max_abs = 0.0;
    for (size_t index = 0; index < cells; index++) {
        double magnitude = fabs(weights[index]);
        if (magnitude > max_abs) max_abs = magnitude;
    }
    double inv_reference = max_abs > 0.0 ? 1.0 / max_abs : 0.0;
    int8_t *trits = (int8_t *)malloc((size_t)matrix->cols * sizeof(int8_t));
    uint8_t *row_bytes = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!trits || !row_bytes) {
        free(trits);
        free(row_bytes);
        return -1.0;
    }
    double error = 0.0;
    double reference = 0.0;
    for (size_t row = 0; row < matrix->rows; row++) {
        bitball_gather_row_bytes(matrix, row, row_bytes);
        int status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_unpack_two_bit(row_bytes, matrix->cols,
                                                 trits);
        } else {
            status = wubu_bitball_unpack_base3(row_bytes, matrix->cols,
                                               trits);
        }
        if (status != 0) {
            free(trits);
            free(row_bytes);
            return -1.0;
        }
        for (size_t col = 0; col < matrix->cols; col++) {
            double scale = matrix->scales[row * matrix->groups +
                                          col / matrix->group_size];
            double reconstructed =
                (double)trits[col] * scale * inv_reference;
            double original =
                weights[row * (size_t)matrix->cols + col] * inv_reference;
            double diff = reconstructed - original;
            error += diff * diff;
            reference += original * original;
        }
    }
    free(trits);
    free(row_bytes);
    if (!isfinite(error) || !isfinite(reference)) return -1.0;
    if (reference <= 0.0) return error > 0.0 ? 1.0 : 0.0;
    return sqrt(error / reference);
}

double wubu_bitball_matrix_snr_db(const WuBuBitBallMatrix *matrix,
                                  const double *weights)
{
    double relative = wubu_bitball_matrix_relative_error(matrix, weights);
    if (relative < 0.0) return -1.0;
    if (relative == 0.0) return INFINITY;
    return -20.0 * log10(relative);
}

double wubu_bitball_matrix_zero_ratio(const WuBuBitBallMatrix *matrix)
{
    if (!bitball_matrix_valid(matrix)) return -1.0;
    int8_t *trits = (int8_t *)malloc((size_t)matrix->cols * sizeof(int8_t));
    uint8_t *row_bytes = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!trits || !row_bytes) {
        free(trits);
        free(row_bytes);
        return -1.0;
    }
    size_t zeros = 0u;
    size_t total = (size_t)matrix->rows * (size_t)matrix->cols;
    for (size_t row = 0; row < matrix->rows; row++) {
        bitball_gather_row_bytes(matrix, row, row_bytes);
        int status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_unpack_two_bit(row_bytes, matrix->cols,
                                                 trits);
        } else {
            status = wubu_bitball_unpack_base3(row_bytes, matrix->cols,
                                               trits);
        }
        if (status != 0) {
            free(trits);
            free(row_bytes);
            return -1.0;
        }
        for (size_t col = 0; col < matrix->cols; col++) {
            if (trits[col] == 0) zeros++;
        }
    }
    free(trits);
    free(row_bytes);
    return (double)zeros / (double)total;
}

int wubu_bitball_matrix_scale_stats(const WuBuBitBallMatrix *matrix,
                                    double *min_out, double *max_out,
                                    double *mean_out)
{
    if (!bitball_matrix_valid(matrix)) return -1;
    size_t count = (size_t)matrix->rows * (size_t)matrix->groups;
    double minimum = matrix->scales[0];
    double maximum = matrix->scales[0];
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double scale = matrix->scales[index];
        if (!isfinite(scale)) return -1;
        if (scale < minimum) minimum = scale;
        if (scale > maximum) maximum = scale;
        sum += scale;
    }
    if (min_out) *min_out = minimum;
    if (max_out) *max_out = maximum;
    if (mean_out) *mean_out = sum / (double)count;
    return 0;
}

/* Measured per-group relative error against a caller-supplied budget. Each
 * row/group is scored independently so a single outlier column group cannot
 * hide behind a global L2 average. Returns 0 with *violations populated. */
int wubu_bitball_matrix_group_error_budget(const WuBuBitBallMatrix *matrix,
                                           const double *weights,
                                           double budget,
                                           size_t *violations,
                                           double *max_relative_error)
{
    if (!bitball_matrix_valid(matrix) || !weights || !violations) return -1;
    if (!isfinite(budget) || budget < 0.0) return -1;
    size_t cells = (size_t)matrix->rows * (size_t)matrix->cols;
    if (!bitball_finite_array(weights, cells)) return -1;
    int8_t *trits = (int8_t *)malloc((size_t)matrix->cols * sizeof(int8_t));
    uint8_t *row_bytes = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!trits || !row_bytes) {
        free(trits);
        free(row_bytes);
        return -1;
    }
    size_t count = 0u;
    double worst = 0.0;
    int status = 0;
    for (size_t row = 0; row < matrix->rows && status == 0; row++) {
        bitball_gather_row_bytes(matrix, row, row_bytes);
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_unpack_two_bit(row_bytes, matrix->cols,
                                                 trits);
        } else {
            status = wubu_bitball_unpack_base3(row_bytes, matrix->cols,
                                               trits);
        }
        if (status != 0) break;
        size_t row_offset = row * (size_t)matrix->cols;
        for (size_t group = 0; group < matrix->groups; group++) {
            double scale = matrix->scales[row * matrix->groups + group];
            if (!isfinite(scale)) {
                status = -1;
                break;
            }
            size_t start = group * (size_t)matrix->group_size;
            size_t end = start + matrix->group_size;
            if (end > matrix->cols) end = matrix->cols;
            double error = 0.0;
            double reference = 0.0;
            for (size_t col = start; col < end; col++) {
                double reconstructed = (double)trits[col] * scale;
                double original = weights[row_offset + col];
                double diff = reconstructed - original;
                error += diff * diff;
                reference += original * original;
            }
            if (!isfinite(error) || !isfinite(reference)) {
                status = -1;
                break;
            }
            double relative = 0.0;
            if (reference > 0.0) {
                relative = sqrt(error / reference);
            } else if (error > 0.0) {
                relative = 1.0;
            }
            if (relative > worst) worst = relative;
            if (relative > budget) count++;
        }
    }
    free(trits);
    free(row_bytes);
    if (status == 0) {
        *violations = count;
        if (max_relative_error) *max_relative_error = worst;
    }
    return status;
}

/* Calibrate per-group scales from a caller-owned calibration set
 * (calib_rows x cols, row-major) instead of each row's local absmean, then
 * re-encode every shadow row so matrix_verify stays consistent. */
int wubu_bitball_matrix_calibrate(WuBuBitBallMatrix *matrix,
                                  const double *calibration,
                                  uint32_t calib_rows)
{
    if (!bitball_matrix_valid(matrix) || !calibration ||
        calib_rows == 0u) {
        return -1;
    }
    size_t cols = (size_t)matrix->cols;
    if (!bitball_finite_array(calibration, (size_t)calib_rows * cols)) {
        return -1;
    }
    const WuBuBitBallCfg *cfg = &matrix->cfg;
    double *group_scales =
        (double *)malloc((size_t)matrix->groups * sizeof(double));
    int8_t *trits = (int8_t *)malloc(cols * sizeof(int8_t));
    uint8_t *row_packed = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!group_scales || !trits || !row_packed) {
        free(group_scales);
        free(trits);
        free(row_packed);
        return -1;
    }
    for (size_t group = 0; group < matrix->groups; group++) {
        size_t start = group * (size_t)matrix->group_size;
        size_t end = start + matrix->group_size;
        if (end > cols) end = cols;
        size_t width = end - start;
        if (width == 0u) {
            free(group_scales);
            free(trits);
            free(row_packed);
            return -1;
        }
        double total = 0.0;
        for (uint32_t row = 0; row < calib_rows; row++) {
            const double *sample = calibration + (size_t)row * cols;
            double sum = 0.0;
            for (size_t col = start; col < end; col++) {
                double value = bitball_clamp(sample[col], -cfg->weight_clip,
                                             cfg->weight_clip);
                sum += fabs(value) / (double)width;
            }
            total += sum;
        }
        double scale = total / (double)calib_rows;
        if (!isfinite(scale)) {
            free(group_scales);
            free(trits);
            free(row_packed);
            return -1;
        }
        group_scales[group] =
            bitball_clamp(scale, cfg->scale_min, cfg->scale_max);
    }
    for (size_t row = 0; row < matrix->rows; row++) {
        size_t row_offset = row * cols;
        for (size_t group = 0; group < matrix->groups; group++) {
            matrix->scales[row * matrix->groups + group] =
                group_scales[group];
        }
        for (size_t col = 0; col < cols; col++) {
            matrix->shadow[row_offset + col] =
                bitball_clamp(matrix->shadow[row_offset + col],
                              -cfg->weight_clip, cfg->weight_clip);
        }
        for (size_t group = 0; group < matrix->groups; group++) {
            double scale = group_scales[group];
            double threshold = cfg->threshold_ratio * scale;
            if (!isfinite(threshold)) threshold = DBL_MAX;
            size_t start = group * (size_t)matrix->group_size;
            size_t end = start + matrix->group_size;
            if (end > cols) end = cols;
            for (size_t col = start; col < end; col++) {
                trits[col] = bitball_trit_from_value(
                    matrix->shadow[row_offset + col], threshold);
            }
        }
        size_t written = 0u;
        int status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_pack_two_bit(trits, cols, row_packed,
                                               matrix->packed_row_bytes,
                                               &written);
        } else {
            status = wubu_bitball_pack_base3(trits, cols, row_packed,
                                             matrix->packed_row_bytes,
                                             &written);
        }
        if (status != 0 || written != matrix->packed_row_bytes) {
            free(group_scales);
            free(trits);
            free(row_packed);
            return -1;
        }
        bitball_scatter_row_bytes(matrix, row, row_packed);
    }
    free(group_scales);
    free(trits);
    free(row_packed);
    return 0;
}

int wubu_bitball_gemv_dense(const double *weights, uint32_t rows,
                            uint32_t cols, const double *x, double *y)
{
    if (!weights || !x || !y || rows == 0u || cols == 0u) return -1;
    for (size_t row = 0; row < rows; row++) {
        double sum = 0.0;
        const double *row_weights = weights + row * (size_t)cols;
        for (size_t col = 0; col < cols; col++) {
            sum += row_weights[col] * x[col];
        }
        y[row] = sum;
    }
    return 0;
}

#define BITBALL_LUT_TILE_BLOCKS 12u
#define BITBALL_LUT_TABLE_STRIDE 256u

typedef struct {
    size_t byte_col;
    size_t offset;
    size_t width;
    size_t col_start;
} BitBallLutBlock;

static size_t bitball_byte_width(WuBuBitBallEncoding encoding)
{
    return encoding == WUBU_BITBALL_PACK_TWO_BIT ? 4u : 5u;
}

#if defined(__AVX512F__)
static void bitball_lut_fill_table_avx512(double *table, const double *digits,
                                          WuBuBitBallEncoding encoding)
{
    table[0] = -digits[0];
    table[1] = 0.0;
    table[2] = digits[0];
    if (encoding == WUBU_BITBALL_PACK_TWO_BIT) {
        table[3] = 0.0;
        size_t power = 4u;
        for (size_t digit = 1u; digit < 4u; digit++) {
            __m512d dv = _mm512_set1_pd(digits[digit]);
            size_t base = 0u;
            for (; base + 8u <= power; base += 8u) {
                __m512d v = _mm512_loadu_pd(table + base);
                _mm512_storeu_pd(table + base, _mm512_sub_pd(v, dv));
                _mm512_storeu_pd(table + base + power, v);
                _mm512_storeu_pd(table + base + 2u * power,
                                 _mm512_add_pd(v, dv));
                _mm512_storeu_pd(table + base + 3u * power,
                                 _mm512_setzero_pd());
            }
            for (; base < power; base++) {
                double value = table[base];
                table[base] = value - digits[digit];
                table[base + power] = value;
                table[base + 2u * power] = value + digits[digit];
                table[base + 3u * power] = 0.0;
            }
            power *= 4u;
        }
        return;
    }
    size_t power = 3u;
    for (size_t digit = 1u; digit < 5u; digit++) {
        __m512d dv = _mm512_set1_pd(digits[digit]);
        size_t base = 0u;
        for (; base + 8u <= power; base += 8u) {
            __m512d v = _mm512_loadu_pd(table + base);
            _mm512_storeu_pd(table + base, _mm512_sub_pd(v, dv));
            _mm512_storeu_pd(table + base + power, v);
            _mm512_storeu_pd(table + base + 2u * power,
                             _mm512_add_pd(v, dv));
        }
        for (; base < power; base++) {
            double value = table[base];
            table[base] = value - digits[digit];
            table[base + power] = value;
            table[base + 2u * power] = value + digits[digit];
        }
        power *= 3u;
    }
}
#else
static void bitball_lut_fill_table_scalar(double *table, const double *digits,
                                          WuBuBitBallEncoding encoding)
{
    table[0] = -digits[0];
    table[1] = 0.0;
    table[2] = digits[0];
    size_t power = 1u;
    if (encoding == WUBU_BITBALL_PACK_TWO_BIT) {
        table[3] = 0.0;
        power = 4u;
        for (size_t digit = 1u; digit < 4u; digit++) {
            for (size_t base = 0; base < power; base++) {
                double value = table[base];
                table[base] = value - digits[digit];
                table[base + power] = value;
                table[base + 2u * power] = value + digits[digit];
                table[base + 3u * power] = 0.0;
            }
            power *= 4u;
        }
        return;
    }
    power = 3u;
    for (size_t digit = 1u; digit < 5u; digit++) {
        for (size_t base = 0; base < power; base++) {
            double value = table[base];
            table[base] = value - digits[digit];
            table[base + power] = value;
            table[base + 2u * power] = value + digits[digit];
        }
        power *= 3u;
    }
}
#endif

static void bitball_lut_fill_table(double *table, const double *digits,
                                   WuBuBitBallEncoding encoding)
{
#if defined(__AVX512F__)
    bitball_lut_fill_table_avx512(table, digits, encoding);
#else
    bitball_lut_fill_table_scalar(table, digits, encoding);
#endif
}

static size_t bitball_group_blocks(const WuBuBitBallMatrix *matrix,
                                   size_t group, BitBallLutBlock *blocks,
                                   size_t capacity)
{
    size_t byte_width = bitball_byte_width(matrix->encoding);
    size_t width_max = matrix->cfg.lut_trits;
    if (width_max > byte_width) width_max = byte_width;
    if (width_max == 0u) return 0u;
    size_t start = group * (size_t)matrix->group_size;
    size_t end = start + (size_t)matrix->group_size;
    if (end > matrix->cols) end = matrix->cols;
    size_t count = 0u;
    size_t pos = start;
    while (pos < end && count < capacity) {
        size_t offset = pos % byte_width;
        size_t width = byte_width - offset;
        if (width > width_max) width = width_max;
        if (width > end - pos) width = end - pos;
        blocks[count].byte_col = pos / byte_width;
        blocks[count].offset = offset;
        blocks[count].width = width;
        blocks[count].col_start = pos;
        count++;
        pos += width;
    }
    return count;
}

static void bitball_gemv_tile(const WuBuBitBallMatrix *matrix,
                              const double *x, const BitBallLutBlock *tile,
                              size_t len, double *acc)
{
    const size_t rows = (size_t)matrix->rows;
    double tables[BITBALL_LUT_TILE_BLOCKS][BITBALL_LUT_TABLE_STRIDE];
    for (size_t i = 0; i < BITBALL_LUT_TILE_BLOCKS; i++) {
        if (i < len) {
            const BitBallLutBlock *block = &tile[i];
            double digits[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            for (size_t d = 0; d < block->width; d++) {
                digits[block->offset + d] = x[block->col_start + d];
            }
            bitball_lut_fill_table(tables[i], digits, matrix->encoding);
        } else {
            memset(tables[i], 0,
                   BITBALL_LUT_TABLE_STRIDE * sizeof(double));
        }
    }
    const uint8_t *q[BITBALL_LUT_TILE_BLOCKS];
    for (size_t i = 0; i < BITBALL_LUT_TILE_BLOCKS; i++) {
        size_t byte_col = (i < len) ? tile[i].byte_col : 0u;
        q[i] = matrix->packed + byte_col * rows;
    }
    size_t row = 0u;
#if defined(__AVX512F__)
    for (; row + 8u <= rows; row += 8u) {
        __m512d vacc = _mm512_loadu_pd(acc + row);
        for (size_t i = 0; i < len; i++) {
            uint64_t raw;
            memcpy(&raw, q[i] + row, sizeof raw);
            __m128i bytes = _mm_cvtsi64_si128((long long)raw);
            __m512i idx = _mm512_cvtepu8_epi64(bytes);
            __m512d vals = _mm512_i64gather_pd(idx, tables[i], 8);
            vacc = _mm512_add_pd(vacc, vals);
        }
        _mm512_storeu_pd(acc + row, vacc);
    }
#endif
    for (; row + 8u <= rows; row += 8u) {
        double a0 = acc[row];
        double a1 = acc[row + 1u];
        double a2 = acc[row + 2u];
        double a3 = acc[row + 3u];
        double a4 = acc[row + 4u];
        double a5 = acc[row + 5u];
        double a6 = acc[row + 6u];
        double a7 = acc[row + 7u];
        for (size_t i = 0; i < len; i++) {
            const double *table = tables[i];
            const uint8_t *qi = q[i];
            a0 += table[qi[row]];
            a1 += table[qi[row + 1u]];
            a2 += table[qi[row + 2u]];
            a3 += table[qi[row + 3u]];
            a4 += table[qi[row + 4u]];
            a5 += table[qi[row + 5u]];
            a6 += table[qi[row + 6u]];
            a7 += table[qi[row + 7u]];
        }
        acc[row] = a0;
        acc[row + 1u] = a1;
        acc[row + 2u] = a2;
        acc[row + 3u] = a3;
        acc[row + 4u] = a4;
        acc[row + 5u] = a5;
        acc[row + 6u] = a6;
        acc[row + 7u] = a7;
    }
    for (; row + 4u <= rows; row += 4u) {
        double a0 = acc[row];
        double a1 = acc[row + 1u];
        double a2 = acc[row + 2u];
        double a3 = acc[row + 3u];
        for (size_t i = 0; i < len; i++) {
            const double *table = tables[i];
            const uint8_t *qi = q[i];
            a0 += table[qi[row]];
            a1 += table[qi[row + 1u]];
            a2 += table[qi[row + 2u]];
            a3 += table[qi[row + 3u]];
        }
        acc[row] = a0;
        acc[row + 1u] = a1;
        acc[row + 2u] = a2;
        acc[row + 3u] = a3;
    }
    for (; row < rows; row++) {
        double value = acc[row];
        for (size_t i = 0; i < len; i++) {
            value += tables[i][q[i][row]];
        }
        acc[row] = value;
    }
}

int wubu_bitball_gemv_lut(const WuBuBitBallMatrix *matrix,
                          const double *x, double *y)
{
    if (!bitball_matrix_valid(matrix) || !x || !y) return -1;
    if (!bitball_finite_bounded(x, matrix->cols)) return -1;

    const size_t rows = (size_t)matrix->rows;
    BitBallLutBlock tile[BITBALL_LUT_TILE_BLOCKS];

    if (matrix->groups == 1u) {
        size_t byte_width = bitball_byte_width(matrix->encoding);
        size_t width_max = matrix->cfg.lut_trits;
        if (width_max > byte_width) width_max = byte_width;
        if (width_max == 0u) return -1;
        memset(y, 0, rows * sizeof(double));
        size_t pos = 0u;
        while (pos < matrix->cols) {
            size_t len = 0u;
            while (len < BITBALL_LUT_TILE_BLOCKS && pos < matrix->cols) {
                size_t offset = pos % byte_width;
                size_t width = byte_width - offset;
                if (width > width_max) width = width_max;
                if (width > matrix->cols - pos) width = matrix->cols - pos;
                tile[len].byte_col = pos / byte_width;
                tile[len].offset = offset;
                tile[len].width = width;
                tile[len].col_start = pos;
                pos += width;
                len++;
            }
            bitball_gemv_tile(matrix, x, tile, len, y);
        }
        for (size_t row = 0; row < rows; row++) {
            y[row] *= matrix->scales[row];
        }
        return bitball_sanitize_output(y, rows);
    }

    const size_t capacity = (size_t)matrix->cols + 2u;
    BitBallLutBlock *blocks =
        (BitBallLutBlock *)malloc(capacity * sizeof(*blocks));
    double *acc = (double *)malloc(rows * sizeof(double));
    if (!blocks || !acc) {
        free(blocks);
        free(acc);
        return -1;
    }
    memset(y, 0, rows * sizeof(double));
    for (size_t group = 0; group < matrix->groups; group++) {
        size_t block_count =
            bitball_group_blocks(matrix, group, blocks, capacity);
        if (block_count == 0u) {
            free(blocks);
            free(acc);
            return -1;
        }
        memset(acc, 0, rows * sizeof(double));
        for (size_t tile_start = 0; tile_start < block_count;
             tile_start += BITBALL_LUT_TILE_BLOCKS) {
            size_t len = block_count - tile_start;
            if (len > BITBALL_LUT_TILE_BLOCKS) {
                len = BITBALL_LUT_TILE_BLOCKS;
            }
            bitball_gemv_tile(matrix, x, blocks + tile_start, len, acc);
        }
        for (size_t row = 0; row < rows; row++) {
            y[row] += acc[row] * matrix->scales[row * matrix->groups + group];
        }
    }
    free(blocks);
    free(acc);
    return bitball_sanitize_output(y, rows);
}

int wubu_bitball_gemm_lut(const WuBuBitBallMatrix *matrix,
                          const double *x_batch, uint32_t batch,
                          double *y_batch)
{
    if (!bitball_matrix_valid(matrix) || !x_batch || !y_batch ||
        batch == 0u) return -1;
    for (uint32_t token = 0; token < batch; token++) {
        const double *x = x_batch + (size_t)token * matrix->cols;
        double *y = y_batch + (size_t)token * matrix->rows;
        if (!bitball_finite_bounded(x, matrix->cols)) return -1;
        if (wubu_bitball_gemv_lut(matrix, x, y) != 0) return -1;
    }
    return 0;
}

static int bitball_activation_roundtrip(const double *x, uint32_t count,
                                        uint32_t bits, uint32_t shell_size,
                                        double *out)
{
    if (!x || !out || count == 0u || shell_size == 0u) return -1;
    if (bits != 4u && bits != 8u) return -1;
    if (!bitball_finite_bounded(x, count)) return -1;
    double qmax = (double)((1u << (bits - 1u)) - 1u);
    for (uint32_t start = 0u; start < count; start += shell_size) {
        uint32_t end = start + shell_size;
        if (end > count) end = count;
        double absmax = 0.0;
        for (uint32_t index = start; index < end; index++) {
            double magnitude = fabs(x[index]);
            if (magnitude > absmax) absmax = magnitude;
        }
        double scale = absmax > 0.0 ? absmax / qmax : 0.0;
        if (!isfinite(scale)) return -1;
        for (uint32_t index = start; index < end; index++) {
            double code = 0.0;
            if (scale > 0.0) {
                code = round(x[index] / scale);
                if (!isfinite(code)) {
                    code = x[index] > 0.0 ? qmax : -qmax;
                }
                code = bitball_clamp(code, -qmax, qmax);
            }
            out[index] = code * scale;
        }
    }
    return 0;
}

int wubu_bitball_gemv_lut_act(const WuBuBitBallMatrix *matrix,
                              const double *x, uint32_t act_bits,
                              uint32_t act_shell_size, double *y)
{
    if (!bitball_matrix_valid(matrix) || !x || !y) return -1;
    double *x_quant = (double *)malloc((size_t)matrix->cols * sizeof(double));
    if (!x_quant) return -1;
    int status = bitball_activation_roundtrip(x, matrix->cols, act_bits,
                                              act_shell_size, x_quant);
    if (status == 0) status = wubu_bitball_gemv_lut(matrix, x_quant, y);
    free(x_quant);
    return status;
}

int wubu_bitball_ste_grad(const WuBuBitBallMatrix *matrix,
                          const double *x, const double *grad_y,
                          double *grad_shadow, double *grad_scales)
{
    if (!bitball_matrix_valid(matrix) || !x || !grad_y ||
        !grad_shadow || !grad_scales) return -1;
    if (!bitball_finite_array(x, matrix->cols) ||
        !bitball_finite_array(grad_y, matrix->rows)) return -1;
    double grad_bound = DBL_MAX;
    if (matrix->cfg.shadow_lr > 0.0) {
        grad_bound = matrix->cfg.weight_clip / matrix->cfg.shadow_lr;
        if (!isfinite(grad_bound)) grad_bound = DBL_MAX;
    }
    for (size_t row = 0; row < matrix->rows; row++) {
        size_t row_offset = row * (size_t)matrix->cols;
        for (size_t group = 0; group < matrix->groups; group++) {
            size_t start = group * (size_t)matrix->group_size;
            size_t end = start + matrix->group_size;
            if (end > matrix->cols) end = matrix->cols;
            double scale_grad = 0.0;
            for (size_t col = start; col < end; col++) {
                int8_t trit = 0;
                if (bitball_row_trit(matrix, row, col, &trit) != 0) return -1;
                double shadow_grad = grad_y[row] * x[col];
                double scale_term = grad_y[row] * (double)trit * x[col];
                if (!isfinite(shadow_grad) || !isfinite(scale_term)) {
                    return -1;
                }
                shadow_grad = bitball_clamp(shadow_grad, -grad_bound,
                                            grad_bound);
                scale_term = bitball_clamp(scale_term, -grad_bound,
                                           grad_bound);
                grad_shadow[row_offset + col] = shadow_grad;
                scale_grad += scale_term;
                if (!isfinite(scale_grad)) return -1;
            }
            grad_scales[row * matrix->groups + group] = scale_grad;
        }
    }
    return 0;
}

int wubu_bitball_ste_enabled(const WuBuBitBallCfg *cfg, uint64_t step)
{
    if (!cfg) return 0;
    return step >= (uint64_t)cfg->warmup_steps;
}

static double bitball_scaled_norm(const double *values, size_t count)
{
    double max_abs = 0.0;
    for (size_t index = 0; index < count; index++) {
        double magnitude = fabs(values[index]);
        if (magnitude > max_abs) max_abs = magnitude;
    }
    if (max_abs == 0.0) return 0.0;
    double inv = 1.0 / max_abs;
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double scaled = values[index] * inv;
        sum += scaled * scaled;
    }
    double norm = max_abs * sqrt(sum);
    return isfinite(norm) ? norm : INFINITY;
}

int wubu_bitball_riemannian_retract(double *weights, size_t count,
                                    const double *gradient, double lr,
                                    double curvature, double max_norm_ratio,
                                    double eps)
{
    if (!weights || !gradient || count == 0u) return -1;
    if (!(lr >= 0.0) || !isfinite(lr) || !(curvature > 0.0) ||
        !isfinite(curvature) ||
        !(max_norm_ratio > 0.0 && max_norm_ratio < 1.0) ||
        !isfinite(max_norm_ratio) || !(eps > 0.0) || !isfinite(eps)) {
        return -1;
    }
    if (!bitball_finite_array(weights, count) ||
        !bitball_finite_array(gradient, count)) return -1;

    double sqrt_c = sqrt(curvature);
    double radius_max = max_norm_ratio / sqrt_c;
    double norm = bitball_scaled_norm(weights, count);
    if (norm > radius_max) {
        double shrink = radius_max / norm;
        for (size_t index = 0; index < count; index++) {
            weights[index] *= shrink;
        }
        norm = radius_max;
    }
    double norm2 = norm * norm;

    double log_factor = 0.0;
    if (norm > eps) {
        double scaled = sqrt_c * norm;
        if (!isfinite(scaled) || scaled >= 1.0) scaled = 1.0 - eps;
        log_factor = atanh(scaled) / (sqrt_c * norm);
        if (!isfinite(log_factor)) log_factor = 0.0;
    }
    double denom = 1.0 - curvature * norm2;
    if (!(denom >= eps)) denom = eps;
    double lambda = 2.0 / denom;
    double gradient_scale = 1.0 / (lambda * lambda);

    for (size_t index = 0; index < count; index++) {
        double tangent = log_factor * weights[index];
        if (!isfinite(tangent)) tangent = 0.0;
        double step_grad = lr * gradient_scale * gradient[index];
        if (!isfinite(step_grad)) {
            step_grad = (gradient[index] >= 0.0 ? radius_max : -radius_max);
        }
        double step = tangent - step_grad;
        if (!isfinite(step)) step = tangent;
        weights[index] = step;
    }
    double tangent_norm = bitball_scaled_norm(weights, count);
    double exp_factor = 1.0;
    if (tangent_norm > eps) {
        double scaled_norm = sqrt_c * tangent_norm;
        if (!isfinite(scaled_norm)) {
            exp_factor = 0.0;
        } else {
            exp_factor = tanh(scaled_norm) / scaled_norm;
        }
    }
    if (!isfinite(exp_factor)) exp_factor = 0.0;
    for (size_t index = 0; index < count; index++) {
        weights[index] *= exp_factor;
    }
    double output_norm = bitball_scaled_norm(weights, count);
    if (output_norm > radius_max) {
        double shrink = radius_max / output_norm;
        for (size_t index = 0; index < count; index++) {
            weights[index] *= shrink;
        }
    }
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(weights[index])) return -1;
    }
    return 0;
}

int wubu_bitball_qat_step(WuBuBitBallMatrix *matrix, const double *x,
                          const double *grad_y, uint64_t step)
{
    if (!bitball_matrix_valid(matrix) || !x || !grad_y) return -1;
    const WuBuBitBallCfg *cfg = &matrix->cfg;
    if (!wubu_bitball_ste_enabled(cfg, step)) return 0;

    size_t cells = (size_t)matrix->rows * (size_t)matrix->cols;
    size_t scale_count = (size_t)matrix->rows * (size_t)matrix->groups;
    double *grad_shadow = (double *)malloc(cells * sizeof(double));
    double *grad_scales = (double *)malloc(scale_count * sizeof(double));
    double *row = (double *)calloc((size_t)matrix->cols, sizeof(double));
    double *row_grad = (double *)calloc((size_t)matrix->cols, sizeof(double));
    int8_t *trits = (int8_t *)malloc((size_t)matrix->cols * sizeof(int8_t));
    if (!grad_shadow || !grad_scales || !row || !row_grad || !trits) {
        free(grad_shadow);
        free(grad_scales);
        free(row);
        free(row_grad);
        free(trits);
        return -1;
    }
    if (wubu_bitball_ste_grad(matrix, x, grad_y, grad_shadow,
                              grad_scales) != 0) {
        free(grad_shadow);
        free(grad_scales);
        free(row);
        free(row_grad);
        free(trits);
        return -1;
    }

    for (size_t row_index = 0; row_index < matrix->rows; row_index++) {
        size_t row_offset = row_index * (size_t)matrix->cols;
        for (size_t col = 0; col < matrix->cols; col++) {
            int8_t trit = 0;
            if (bitball_row_trit(matrix, row_index, col, &trit) != 0) {
                free(grad_shadow);
                free(grad_scales);
                free(row);
                free(row_grad);
                free(trits);
                return -1;
            }
            size_t group = col / matrix->group_size;
            double scale = matrix->scales[row_index * matrix->groups + group];
            double target = (double)trit * scale;
            row[col] = matrix->shadow[row_offset + col];
            row_grad[col] = grad_shadow[row_offset + col] +
                            cfg->weight_decay * (row[col] - target);
        }
        if (wubu_bitball_riemannian_retract(row, matrix->cols, row_grad,
                                            cfg->shadow_lr, cfg->curvature,
                                            cfg->max_norm_ratio,
                                            cfg->rie_eps) != 0) {
            free(grad_shadow);
            free(grad_scales);
            free(row);
            free(row_grad);
            free(trits);
            return -1;
        }
        for (size_t col = 0; col < matrix->cols; col++) {
            matrix->shadow[row_offset + col] = row[col];
        }
    }

    for (size_t index = 0; index < scale_count; index++) {
        double delta = cfg->shadow_lr * cfg->scale_lr_mult *
                       grad_scales[index];
        double scale;
        if (isfinite(delta)) {
            scale = matrix->scales[index] - delta;
        } else {
            scale = grad_scales[index] > 0.0 ? cfg->scale_min
                                             : cfg->scale_max;
        }
        matrix->scales[index] = bitball_clamp(scale, cfg->scale_min,
                                              cfg->scale_max);
    }

    uint8_t *row_packed = (uint8_t *)malloc(matrix->packed_row_bytes);
    if (!row_packed) {
        free(grad_shadow);
        free(grad_scales);
        free(row);
        free(row_grad);
        free(trits);
        return -1;
    }
    for (size_t row_index = 0; row_index < matrix->rows; row_index++) {
        size_t row_offset = row_index * (size_t)matrix->cols;
        for (size_t col = 0; col < matrix->cols; col++) {
            size_t group = col / matrix->group_size;
            double scale = matrix->scales[row_index * matrix->groups + group];
            double threshold = cfg->threshold_ratio * scale;
            if (!isfinite(threshold)) threshold = DBL_MAX;
            trits[col] = bitball_trit_from_value(
                matrix->shadow[row_offset + col], threshold);
        }
        size_t written = 0u;
        int status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            status = wubu_bitball_pack_two_bit(trits, matrix->cols,
                                               row_packed,
                                               matrix->packed_row_bytes,
                                               &written);
        } else {
            status = wubu_bitball_pack_base3(trits, matrix->cols,
                                             row_packed,
                                             matrix->packed_row_bytes,
                                             &written);
        }
        if (status != 0 || written != matrix->packed_row_bytes) {
            free(row_packed);
            free(grad_shadow);
            free(grad_scales);
            free(row);
            free(row_grad);
            free(trits);
            return -1;
        }
        bitball_scatter_row_bytes(matrix, row_index, row_packed);
    }
    free(row_packed);

    free(grad_shadow);
    free(grad_scales);
    free(row);
    free(row_grad);
    free(trits);
    return 0;
}

double wubu_bitball_conformal_factor(double curvature, double norm_sq)
{
    if (!(curvature > 0.0) || !(norm_sq >= 0.0)) return -1.0;
    if (!isfinite(curvature) || !isfinite(norm_sq)) return -1.0;
    double denom = 1.0 - curvature * norm_sq;
    if (!(denom > 0.0)) return -1.0;
    return 2.0 / denom;
}

WuBuBitBallPrecision wubu_bitball_layer_precision(const WuBuBitBallCfg *cfg,
                                                  double curvature,
                                                  double sensitivity)
{
    if (!cfg || !bitball_encoding_valid(cfg->encoding)) {
        return WUBU_BITBALL_PRECISION_FP32;
    }
    if (!(curvature > 0.0) || !(sensitivity >= 0.0) ||
        !isfinite(curvature) || !isfinite(sensitivity)) {
        return WUBU_BITBALL_PRECISION_FP32;
    }
    if (curvature >= cfg->protect_curvature ||
        sensitivity >= cfg->protect_sensitivity) {
        return WUBU_BITBALL_PRECISION_FP32;
    }
    if (cfg->encoding == WUBU_BITBALL_PACK_BASE3) {
        return WUBU_BITBALL_PRECISION_TERNARY_BASE3;
    }
    return WUBU_BITBALL_PRECISION_TERNARY_TWO_BIT;
}

int wubu_bitball_precision_plan(const WuBuBitBallCfg *cfg,
                                const double *curvatures,
                                const double *sensitivities,
                                uint32_t layers,
                                WuBuBitBallPrecision *plan)
{
    if (!cfg || !curvatures || !sensitivities || !plan || layers == 0u) {
        return -1;
    }
    if (wubu_bitball_cfg_validate(cfg) != 0) return -1;
    for (uint32_t layer = 0; layer < layers; layer++) {
        if (!(curvatures[layer] > 0.0) || !(sensitivities[layer] >= 0.0) ||
            !isfinite(curvatures[layer]) ||
            !isfinite(sensitivities[layer])) {
            return -1;
        }
        plan[layer] = wubu_bitball_layer_precision(cfg, curvatures[layer],
                                                   sensitivities[layer]);
    }
    return 0;
}

int wubu_bitball_act_init(WuBuBitBallActSet *set, uint32_t count,
                          uint32_t shell_size, uint32_t bits)
{
    if (!set || count == 0u || shell_size == 0u) return -1;
    if (bits != 4u && bits != 8u) return -1;
    memset(set, 0, sizeof(*set));
    set->count = count;
    set->shell_size = shell_size;
    set->shells = (count - 1u) / shell_size + 1u;
    set->bits = bits;
    set->scales = (double *)calloc((size_t)set->shells, sizeof(double));
    set->codes = (int8_t *)calloc((size_t)count, sizeof(int8_t));
    if (!set->scales || !set->codes) {
        wubu_bitball_act_free(set);
        return -1;
    }
    return 0;
}

void wubu_bitball_act_free(WuBuBitBallActSet *set)
{
    if (!set) return;
    free(set->scales);
    free(set->codes);
    memset(set, 0, sizeof(*set));
}

int wubu_bitball_act_quantize(WuBuBitBallActSet *set, const double *values)
{
    if (!set || !set->scales || !set->codes || !values) return -1;
    if (!bitball_finite_array(values, set->count)) return -1;
    if (set->bits != 4u && set->bits != 8u) return -1;
    double qmax = (double)((1u << (set->bits - 1u)) - 1u);
    for (uint32_t shell = 0; shell < set->shells; shell++) {
        uint32_t start = shell * set->shell_size;
        uint32_t end = start + set->shell_size;
        if (end > set->count) end = set->count;
        double absmax = 0.0;
        for (uint32_t index = start; index < end; index++) {
            double magnitude = fabs(values[index]);
            if (magnitude > absmax) absmax = magnitude;
        }
        double scale = absmax > 0.0 ? absmax / qmax : 0.0;
        if (!isfinite(scale)) return -1;
        set->scales[shell] = scale;
        for (uint32_t index = start; index < end; index++) {
            double code = 0.0;
            if (scale > 0.0) {
                code = round(values[index] / scale);
                if (!isfinite(code)) {
                    code = values[index] > 0.0 ? qmax : -qmax;
                }
                code = bitball_clamp(code, -qmax, qmax);
            }
            set->codes[index] = (int8_t)code;
        }
    }
    return 0;
}

int wubu_bitball_act_dequantize(const WuBuBitBallActSet *set, double *values)
{
    if (!set || !set->scales || !set->codes || !values) return -1;
    for (uint32_t index = 0; index < set->count; index++) {
        uint32_t shell = index / set->shell_size;
        double scale = set->scales[shell];
        if (!isfinite(scale)) return -1;
        values[index] = (double)set->codes[index] * scale;
    }
    return 0;
}

size_t wubu_bitball_act_packed_bytes(uint32_t count, uint32_t bits)
{
    if (count == 0u) return 0u;
    if (bits == 8u) return (size_t)count;
    if (bits == 4u) return ((size_t)count + 1u) / 2u;
    return 0u;
}

int wubu_bitball_act_pack_codes(const int8_t *codes, uint32_t count,
                                uint32_t bits, uint8_t *packed,
                                size_t capacity, size_t *bytes_written)
{
    if (!codes || !packed || count == 0u) return -1;
    size_t needed = wubu_bitball_act_packed_bytes(count, bits);
    if (needed == 0u || capacity < needed) return -1;
    memset(packed, 0, needed);
    if (bits == 8u) {
        for (uint32_t index = 0; index < count; index++) {
            if (codes[index] < -127) return -1;
            packed[index] = (uint8_t)codes[index];
        }
    } else if (bits == 4u) {
        for (uint32_t index = 0; index < count; index++) {
            if (codes[index] < -7 || codes[index] > 7) return -1;
            uint8_t nibble = (uint8_t)((int)codes[index] + 7);
            size_t byte_index = index / 2u;
            if ((index % 2u) == 0u) {
                packed[byte_index] |= nibble;
            } else {
                packed[byte_index] |= (uint8_t)(nibble << 4u);
            }
        }
    } else {
        return -1;
    }
    if (bytes_written) *bytes_written = needed;
    return 0;
}

int wubu_bitball_act_unpack_codes(const uint8_t *packed, uint32_t count,
                                  uint32_t bits, int8_t *codes)
{
    if (!packed || !codes || count == 0u) return -1;
    if (bits == 8u) {
        for (uint32_t index = 0; index < count; index++) {
            int value = packed[index] <= 127u
                            ? (int)packed[index]
                            : (int)packed[index] - 256;
            codes[index] = (int8_t)value;
        }
        return 0;
    }
    if (bits == 4u) {
        for (uint32_t index = 0; index < count; index++) {
            uint8_t byte = packed[index / 2u];
            uint8_t nibble = (index % 2u) == 0u
                                 ? (uint8_t)(byte & 0x0Fu)
                                 : (uint8_t)((byte >> 4u) & 0x0Fu);
            if (nibble > 14u) return -1;
            codes[index] = (int8_t)((int)nibble - 7);
        }
        return 0;
    }
    return -1;
}

static void bitball_gemv_f32(const float *weights, size_t rows, size_t cols,
                             const float *x, float *y)
{
    const size_t block = 128u;
    for (size_t row = 0; row < rows; row++) {
        const float *w = weights + row * cols;
        float total = 0.0f;
        for (size_t start = 0; start < cols; start += block) {
            size_t end = start + block;
            if (end > cols) end = cols;
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            float s4 = 0.0f;
            float s5 = 0.0f;
            float s6 = 0.0f;
            float s7 = 0.0f;
            size_t col = start;
            for (; col + 8u <= end; col += 8u) {
                s0 += w[col + 0u] * x[col + 0u];
                s1 += w[col + 1u] * x[col + 1u];
                s2 += w[col + 2u] * x[col + 2u];
                s3 += w[col + 3u] * x[col + 3u];
                s4 += w[col + 4u] * x[col + 4u];
                s5 += w[col + 5u] * x[col + 5u];
                s6 += w[col + 6u] * x[col + 6u];
                s7 += w[col + 7u] * x[col + 7u];
            }
            for (; col < end; col++) {
                s0 += w[col] * x[col];
            }
            total += ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        }
        y[row] = total;
    }
}

int wubu_bitball_benchmark(const WuBuBitBallMatrix *matrix,
                           const double *x_batch, uint32_t batch,
                           uint32_t repeats, WuBuBitBallBenchReport *report)
{
    if (!bitball_matrix_valid(matrix) || !x_batch || !report ||
        batch == 0u || repeats == 0u) return -1;
    if (!bitball_finite_bounded(x_batch,
                                (size_t)batch * (size_t)matrix->cols)) {
        return -1;
    }

    size_t cells = (size_t)matrix->rows * (size_t)matrix->cols;
    double *dequant = (double *)malloc(cells * sizeof(double));
    float *w_f32 = (float *)malloc(cells * sizeof(float));
    float *x_f32 = (float *)malloc((size_t)batch * matrix->cols *
                                   sizeof(float));
    float *y_f32 = (float *)malloc((size_t)batch * matrix->rows *
                                   sizeof(float));
    double *y_lut = (double *)malloc((size_t)batch * matrix->rows *
                                     sizeof(double));
    double *y_ref = (double *)malloc((size_t)batch * matrix->rows *
                                     sizeof(double));
    if (!dequant || !w_f32 || !x_f32 || !y_f32 || !y_lut || !y_ref) {
        free(dequant);
        free(w_f32);
        free(x_f32);
        free(y_f32);
        free(y_lut);
        free(y_ref);
        return -1;
    }
    int status = wubu_bitball_matrix_dequantize(matrix, dequant);
    if (status != 0) {
        free(dequant);
        free(w_f32);
        free(x_f32);
        free(y_f32);
        free(y_lut);
        free(y_ref);
        return -1;
    }
    for (size_t index = 0; index < cells; index++) {
        w_f32[index] = (float)dequant[index];
    }
    for (size_t index = 0; index < (size_t)batch * matrix->cols; index++) {
        x_f32[index] = (float)x_batch[index];
    }

    double parity_max = 0.0;
    for (uint32_t token = 0; token < batch; token++) {
        const double *x = x_batch + (size_t)token * matrix->cols;
        double *ref_out = y_ref + (size_t)token * matrix->rows;
        double *lut_out = y_lut + (size_t)token * matrix->rows;
        if (wubu_bitball_gemv_dense(dequant, matrix->rows, matrix->cols,
                                    x, ref_out) != 0 ||
            wubu_bitball_gemv_lut(matrix, x, lut_out) != 0) {
            status = -1;
            break;
        }
        for (size_t row = 0; row < matrix->rows; row++) {
            double diff = fabs(lut_out[row] - ref_out[row]);
            if (diff > parity_max) parity_max = diff;
        }
    }
    if (status != 0) {
        free(dequant);
        free(w_f32);
        free(x_f32);
        free(y_f32);
        free(y_lut);
        free(y_ref);
        return -1;
    }

    double checksum = 0.0;
    clock_t start = clock();
    for (uint32_t repeat = 0; repeat < repeats; repeat++) {
        for (uint32_t token = 0; token < batch; token++) {
            const float *x = x_f32 + (size_t)token * matrix->cols;
            float *out = y_f32 + (size_t)token * matrix->rows;
            bitball_gemv_f32(w_f32, matrix->rows, matrix->cols, x, out);
            checksum += (double)out[0];
        }
    }
    double fp32_seconds = bitball_clock_seconds(start);

    double lut_checksum = 0.0;
    clock_t lut_start = clock();
    for (uint32_t repeat = 0; repeat < repeats; repeat++) {
        for (uint32_t token = 0; token < batch; token++) {
            const double *x = x_batch + (size_t)token * matrix->cols;
            double *out = y_lut + (size_t)token * matrix->rows;
            if (wubu_bitball_gemv_lut(matrix, x, out) != 0) {
                status = -1;
                break;
            }
            lut_checksum += out[0];
        }
        if (status != 0) break;
    }
    double lut_seconds = bitball_clock_seconds(lut_start);

    double shadow_max = 0.0;
    if (status == 0) {
        for (uint32_t token = 0; token < batch; token++) {
            const double *x = x_batch + (size_t)token * matrix->cols;
            const float *x_f = x_f32 + (size_t)token * matrix->cols;
            float *fp32_out = y_f32 + (size_t)token * matrix->rows;
            double *lut_out = y_lut + (size_t)token * matrix->rows;
            bitball_gemv_f32(w_f32, matrix->rows, matrix->cols,
                             x_f, fp32_out);
            if (wubu_bitball_gemv_lut(matrix, x, lut_out) != 0) {
                status = -1;
                break;
            }
            for (size_t row = 0; row < matrix->rows; row++) {
                double diff = fabs(lut_out[row] - (double)fp32_out[row]);
                if (diff > shadow_max) shadow_max = diff;
            }
        }
    }

    size_t fp32_bytes = cells * sizeof(float);
    size_t two_bit_bytes = (size_t)matrix->rows *
                           wubu_bitball_packed_bytes(
                               WUBU_BITBALL_PACK_TWO_BIT,
                               (size_t)matrix->cols);
    size_t base3_bytes = (size_t)matrix->rows *
                         wubu_bitball_packed_bytes(
                             WUBU_BITBALL_PACK_BASE3,
                             (size_t)matrix->cols);
    size_t packed_bytes = (size_t)matrix->rows *
                          (size_t)matrix->packed_row_bytes;
    size_t scale_bytes = (size_t)matrix->rows * (size_t)matrix->groups *
                         sizeof(double);
    size_t weight_count = cells;

    memset(report, 0, sizeof(*report));
    report->rows = matrix->rows;
    report->cols = matrix->cols;
    report->batch = batch;
    report->repeats = repeats;
    report->fp32_bytes = fp32_bytes;
    report->packed_bytes = packed_bytes;
    report->scale_bytes = scale_bytes;
    report->two_bit_bytes = two_bit_bytes;
    report->base3_bytes = base3_bytes;
    report->bits_per_weight = 8.0 * (double)packed_bytes /
                              (double)weight_count;
    report->two_bit_bits_per_weight = 8.0 * (double)two_bit_bytes /
                                      (double)weight_count;
    report->base3_bits_per_weight = 8.0 * (double)base3_bytes /
                                    (double)weight_count;
    report->compression_ratio = (double)fp32_bytes /
                                (double)(packed_bytes + scale_bytes);
    report->two_bit_compression_ratio =
        (double)fp32_bytes / (double)(two_bit_bytes + scale_bytes);
    report->base3_compression_ratio =
        (double)fp32_bytes / (double)(base3_bytes + scale_bytes);
    report->fp32_seconds = fp32_seconds;
    report->lut_seconds = lut_seconds;
    report->speedup = lut_seconds > 0.0 ? fp32_seconds / lut_seconds : 0.0;
    report->parity_max_abs = parity_max;
    report->shadow_max_abs = shadow_max;
    report->vectors = (size_t)batch * (size_t)repeats;
    report->vectors_per_second = lut_seconds > 0.0
                                     ? (double)report->vectors / lut_seconds
                                     : 0.0;
    report->checksum = checksum + lut_checksum;

    free(dequant);
    free(w_f32);
    free(x_f32);
    free(y_f32);
    free(y_lut);
    free(y_ref);
    return status;
}

/* -------------------------------------------------------------------------
 * Independent brute-force reference oracles + deterministic fuzz corpus.
 *
 * These routines exist to catch silent drift between the optimized pack /
 * quantize / LUT paths and the mathematical definition. They use a separate
 * xorshift stream and hand-written reference math so a shared bug cannot hide
 * behind a shared helper.
 * ---------------------------------------------------------------------- */

static uint64_t bitball_fuzz_next(uint64_t *state)
{
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * 2685821657736338717ULL;
}

static double bitball_fuzz_signed(uint64_t *state)
{
    uint64_t bits = bitball_fuzz_next(state) >> 11;
    double unit = (double)bits * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static double bitball_ref_clamped_absmean(const double *values, size_t count,
                                          double clip_bound)
{
    if (!values || count == 0u) return 0.0;
    double total = 0.0;
    for (size_t index = 0; index < count; index++) {
        double value = values[index];
        if (value > clip_bound) value = clip_bound;
        if (value < -clip_bound) value = -clip_bound;
        total += fabs(value);
    }
    return total / (double)count;
}

static int8_t bitball_ref_trit(double value, double threshold)
{
    if (value > threshold) return 1;
    if (value < -threshold) return -1;
    return 0;
}

static void bitball_ref_pack(const int8_t *trits, size_t count,
                             WuBuBitBallEncoding encoding, uint8_t *out)
{
    size_t bytes = (encoding == WUBU_BITBALL_PACK_TWO_BIT)
                       ? (count + 3u) / 4u
                       : (count + 4u) / 5u;
    memset(out, 0, bytes);
    if (encoding == WUBU_BITBALL_PACK_TWO_BIT) {
        for (size_t index = 0; index < count; index++) {
            uint8_t code = (uint8_t)((int)trits[index] + 1);
            out[index / 4u] |= (uint8_t)(code << (2u * (index % 4u)));
        }
        return;
    }
    for (size_t index = 0; index < count; index++) {
        uint32_t digit = (uint32_t)((int)trits[index] + 1);
        uint32_t place = 1u;
        for (size_t offset = 0; offset < index % 5u; offset++) place *= 3u;
        out[index / 5u] =
            (uint8_t)((uint32_t)out[index / 5u] + digit * place);
    }
}

static int bitball_ref_matrix_trit(const WuBuBitBallMatrix *matrix,
                                   size_t row, size_t col, int8_t *out)
{
    size_t width = (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) ? 4u : 5u;
    size_t byte_col = col / width;
    if (byte_col >= (size_t)matrix->packed_row_bytes) return -1;
    uint8_t byte = matrix->packed[byte_col * (size_t)matrix->rows + row];
    if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
        uint8_t code = (uint8_t)((byte >> (2u * (col % 4u))) & 3u);
        if (code > 2u) return -1;
        *out = (int8_t)((int)code - 1);
        return 0;
    }
    uint32_t value = (uint32_t)byte;
    for (size_t offset = 0; offset < col % 5u; offset++) value /= 3u;
    *out = (int8_t)((int)(value % 3u) - 1);
    return 0;
}

static int bitball_oracle_pack_fuzz(void)
{
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    int8_t trits[37];
    uint8_t packed[12];
    uint8_t expected[12];
    int8_t decoded[37];
    for (int seed = 0; seed < 4; seed++) {
        for (size_t length = 1u; length <= 37u; length++) {
            for (size_t index = 0; index < length; index++) {
                trits[index] = (int8_t)((int)(bitball_fuzz_next(&state) % 3u) - 1);
            }
            for (int which = 0; which < 2; which++) {
                WuBuBitBallEncoding encoding =
                    which == 0 ? WUBU_BITBALL_PACK_TWO_BIT
                               : WUBU_BITBALL_PACK_BASE3;
                size_t bytes = wubu_bitball_packed_bytes(encoding, length);
                size_t written = 0u;
                memset(packed, 0, sizeof(packed));
                bitball_ref_pack(trits, length, encoding, expected);
                int status = encoding == WUBU_BITBALL_PACK_TWO_BIT
                                 ? wubu_bitball_pack_two_bit(trits, length,
                                                             packed, sizeof(packed),
                                                             &written)
                                 : wubu_bitball_pack_base3(trits, length,
                                                           packed, sizeof(packed),
                                                           &written);
                if (status != 0 || written != bytes) return -1;
                if (memcmp(packed, expected, bytes) != 0) return -1;
                memset(decoded, 0, sizeof(decoded));
                status = encoding == WUBU_BITBALL_PACK_TWO_BIT
                             ? wubu_bitball_unpack_two_bit(packed, length,
                                                           decoded)
                             : wubu_bitball_unpack_base3(packed, length,
                                                         decoded);
                if (status != 0 || memcmp(trits, decoded, length) != 0) {
                    return -1;
                }
            }
        }
    }
    return 0;
}

static int bitball_oracle_numeric_fuzz(void)
{
    uint64_t state = 0x123456789abcdef0ULL;
    double values[29];
    double shadow[29];
    int8_t trits[29];
    int8_t expected_trits[29];
    for (int seed = 0; seed < 6; seed++) {
        for (size_t length = 1u; length <= 29u; length++) {
            for (size_t index = 0; index < length; index++) {
                values[index] = bitball_fuzz_signed(&state) * 3.5;
            }
            for (size_t index = 0; index < length; index++) {
                double clipped = values[index];
                if (clipped > 1.25) clipped = 1.25;
                if (clipped < -1.25) clipped = -1.25;
                shadow[index] = clipped;
            }
            double scale = 0.0;
            if (wubu_bitball_ternarize(values, length, 0.65, 1.25, trits,
                                       &scale) != 0) {
                return -1;
            }
            double ref_scale = bitball_ref_clamped_absmean(values, length, 1.25);
            double tolerance = 1e-12 * (1.0 + fabs(ref_scale));
            if (fabs(scale - ref_scale) > tolerance) return -1;
            double ref_absmean = wubu_bitball_absmean(values, length);
            if (fabs(ref_absmean - bitball_ref_clamped_absmean(
                                         values, length, INFINITY)) > tolerance) {
                return -1;
            }
            double threshold = 0.65 * ref_scale;
            for (size_t index = 0; index < length; index++) {
                expected_trits[index] = bitball_ref_trit(shadow[index],
                                                         threshold);
                if (trits[index] != expected_trits[index]) return -1;
            }
            double density = wubu_bitball_zero_density(shadow, length);
            size_t zeros = 0u;
            for (size_t index = 0; index < length; index++) {
                if (shadow[index] == 0.0) zeros++;
            }
            if (fabs(density - (double)zeros / (double)length) > 1e-15) {
                return -1;
            }
            WuBuBitBallEncoding selected =
                wubu_bitball_select_encoding(shadow, length, 0.5);
            WuBuBitBallEncoding expected_encoding =
                density >= 0.5 ? WUBU_BITBALL_PACK_BASE3
                               : WUBU_BITBALL_PACK_TWO_BIT;
            if (selected != expected_encoding) return -1;
        }
    }
    return 0;
}

static int bitball_oracle_matrix_fuzz(void)
{
    uint64_t state = 0xfeedfacecafebeefULL;
    const uint32_t shapes[3][3] = {
        {1u, 1u, 1u},
        {3u, 11u, 4u},
        {5u, 14u, 5u},
    };
    for (int shape_index = 0; shape_index < 3; shape_index++) {
        uint32_t rows = shapes[shape_index][0];
        uint32_t cols = shapes[shape_index][1];
        uint32_t group_size = shapes[shape_index][2];
        for (int which = 0; which < 2; which++) {
            WuBuBitBallEncoding encoding =
                which == 0 ? WUBU_BITBALL_PACK_TWO_BIT
                           : WUBU_BITBALL_PACK_BASE3;
            WuBuBitBallCfg cfg;
            wubu_bitball_default_cfg(&cfg, rows, cols);
            cfg.encoding = encoding;
            cfg.group_size = group_size;
            cfg.lut_trits = encoding == WUBU_BITBALL_PACK_TWO_BIT ? 4u : 5u;
            cfg.threshold_ratio = 0.7;
            cfg.weight_clip = 1.0;
            cfg.scale_min = 1e-6;
            cfg.scale_max = 1e6;
            cfg.act_bits = 8u;
            cfg.act_shell_size = cols;
            WuBuBitBallMatrix matrix;
            if (wubu_bitball_matrix_init(&matrix, &cfg) != 0) return -1;
            double weights[70];
            double x[14];
            for (int seed = 0; seed < 4; seed++) {
                size_t cells = (size_t)rows * (size_t)cols;
                for (size_t index = 0; index < cells; index++) {
                    weights[index] = bitball_fuzz_signed(&state) * 0.95;
                }
                if (wubu_bitball_matrix_quantize(&matrix, weights) != 0) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
                for (size_t row = 0; row < rows; row++) {
                    size_t row_offset = row * cols;
                    for (size_t group = 0; group < matrix.groups; group++) {
                        size_t start = group * group_size;
                        size_t end = start + group_size;
                        if (end > cols) end = cols;
                        double sum = 0.0;
                        size_t width = end - start;
                        for (size_t col = start; col < end; col++) {
                            double value = weights[row_offset + col];
                            if (value > cfg.weight_clip) value = cfg.weight_clip;
                            if (value < -cfg.weight_clip) value = -cfg.weight_clip;
                            sum += fabs(value);
                        }
                        double ref_scale = sum / (double)width;
                        if (ref_scale < cfg.scale_min) ref_scale = cfg.scale_min;
                        if (ref_scale > cfg.scale_max) ref_scale = cfg.scale_max;
                        double got_scale =
                            matrix.scales[row * matrix.groups + group];
                        double tol = 1e-12 * (1.0 + fabs(ref_scale));
                        if (fabs(got_scale - ref_scale) > tol) {
                            wubu_bitball_matrix_free(&matrix);
                            return -1;
                        }
                        double threshold = cfg.threshold_ratio * ref_scale;
                        for (size_t col = start; col < end; col++) {
                            int8_t trit = 0;
                            if (bitball_ref_matrix_trit(&matrix, row, col,
                                                        &trit) != 0) {
                                wubu_bitball_matrix_free(&matrix);
                                return -1;
                            }
                            double clipped = weights[row_offset + col];
                            if (clipped > cfg.weight_clip) clipped = cfg.weight_clip;
                            if (clipped < -cfg.weight_clip) clipped = -cfg.weight_clip;
                            if (trit != bitball_ref_trit(clipped, threshold)) {
                                wubu_bitball_matrix_free(&matrix);
                                return -1;
                            }
                        }
                    }
                }
                size_t mismatches = 99u;
                if (wubu_bitball_matrix_verify(&matrix, &mismatches) != 0 ||
                    mismatches != 0u) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
                double dequant[70];
                if (wubu_bitball_matrix_dequantize(&matrix, dequant) != 0) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
                for (uint32_t col = 0; col < cols; col++) {
                    x[col] = bitball_fuzz_signed(&state);
                }
                double ref_y[5] = {0, 0, 0, 0, 0};
                for (uint32_t row = 0; row < rows; row++) {
                    double total = 0.0;
                    for (uint32_t col = 0; col < cols; col++) {
                        total += dequant[(size_t)row * cols + col] * x[col];
                    }
                    ref_y[row] = total;
                }
                double lut_y[5];
                if (wubu_bitball_gemv_lut(&matrix, x, lut_y) != 0) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
                for (uint32_t row = 0; row < rows; row++) {
                    double diff = fabs(lut_y[row] - ref_y[row]);
                    double scale_ref = fabs(ref_y[row]) + 1.0;
                    if (diff > 1e-9 * scale_ref) {
                        wubu_bitball_matrix_free(&matrix);
                        return -1;
                    }
                }
                uint32_t batch = 3u;
                double x_batch[42];
                for (uint32_t token = 0; token < batch; token++) {
                    for (uint32_t col = 0; col < cols; col++) {
                        x_batch[(size_t)token * cols + col] =
                            bitball_fuzz_signed(&state);
                    }
                }
                double gemm_y[15];
                if (wubu_bitball_gemm_lut(&matrix, x_batch, batch,
                                          gemm_y) != 0) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
                for (uint32_t token = 0; token < batch; token++) {
                    for (uint32_t row = 0; row < rows; row++) {
                        double total = 0.0;
                        for (uint32_t col = 0; col < cols; col++) {
                            total += dequant[(size_t)row * cols + col] *
                                     x_batch[(size_t)token * cols + col];
                        }
                        double diff = fabs(gemm_y[(size_t)token * rows + row] -
                                           total);
                        double scale_ref = fabs(total) + 1.0;
                        if (diff > 1e-9 * scale_ref) {
                            wubu_bitball_matrix_free(&matrix);
                            return -1;
                        }
                    }
                }
                double act_y[5];
                if (wubu_bitball_gemv_lut_act(&matrix, x, 8u, cols,
                                              act_y) != 0) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
                double x_q[14];
                for (uint32_t col = 0; col < cols; col++) {
                    double absmax = 0.0;
                    for (uint32_t c2 = 0; c2 < cols; c2++) {
                        double mag = fabs(x[c2]);
                        if (mag > absmax) absmax = mag;
                    }
                    double scale = absmax > 0.0 ? absmax / 127.0 : 0.0;
                    double code = 0.0;
                    if (scale > 0.0) {
                        code = round(x[col] / scale);
                        if (code > 127.0) code = 127.0;
                        if (code < -127.0) code = -127.0;
                    }
                    x_q[col] = code * scale;
                }
                for (uint32_t row = 0; row < rows; row++) {
                    double total = 0.0;
                    for (uint32_t col = 0; col < cols; col++) {
                        total += dequant[(size_t)row * cols + col] * x_q[col];
                    }
                    double diff = fabs(act_y[row] - total);
                    double scale_ref = fabs(total) + 1.0;
                    if (diff > 1e-9 * scale_ref) {
                        wubu_bitball_matrix_free(&matrix);
                        return -1;
                    }
                }
                size_t violations = 99u;
                double worst = 0.0;
                if (wubu_bitball_matrix_group_error_budget(
                        &matrix, weights, 2.0, &violations, &worst) != 0 ||
                    violations != 0u || worst < 0.0 || worst > 2.0) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
            }
            wubu_bitball_matrix_free(&matrix);
        }
    }
    return 0;
}

static int bitball_oracle_calibration_and_malformed(void)
{
    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, 2u, 6u);
    cfg.group_size = 3u;
    cfg.encoding = WUBU_BITBALL_PACK_BASE3;
    WuBuBitBallMatrix matrix;
    if (wubu_bitball_matrix_init(&matrix, &cfg) != 0) return -1;
    double weights[12] = {0.1, -0.2, 0.3, 0.4, -0.5, 0.6,
                          0.7, -0.8, 0.2, 0.3, 0.4, -0.5};
    double calibration[12] = {1.0, -1.0, 1.0, 2.0, -2.0, 2.0,
                              0.5, 0.5, 0.5, 1.0, 1.0, 1.0};
    if (wubu_bitball_matrix_quantize(&matrix, weights) != 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    if (wubu_bitball_matrix_calibrate(&matrix, calibration, 2u) != 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    size_t mismatches = 99u;
    if (wubu_bitball_matrix_verify(&matrix, &mismatches) != 0 ||
        mismatches != 0u) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    double expected_scale = (1.0 + 0.5) / 2.0;
    double tolerance = 1e-12 * (1.0 + fabs(expected_scale));
    if (fabs(matrix.scales[0] - expected_scale) > tolerance) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    wubu_bitball_matrix_free(&matrix);

    int8_t trits[4] = {1, 0, -1, 1};
    uint8_t packed[1] = {0};
    uint8_t reserved[1] = {0xFFu};
    int8_t decoded[4] = {0};
    size_t written = 0u;
    size_t mismatches_rt = 0u;
    double bad_values[2] = {0.5, NAN};
    double ok_values[2] = {0.5, -0.5};
    int8_t trit_out[2] = {0, 0};
    double scale_out = 0.0;
    double budget_weights[12] = {0};
    double zero_vec[2] = {0.0, 0.0};

    if (wubu_bitball_packed_bytes((WuBuBitBallEncoding)7, 4u) != 0u) {
        return -1;
    }
    if (wubu_bitball_pack_two_bit(trits, 4u, packed, 0u, &written) == 0) {
        return -1;
    }
    if (wubu_bitball_pack_two_bit(trits, 4u, NULL, 1u, &written) == 0) {
        return -1;
    }
    if (wubu_bitball_unpack_two_bit(reserved, 4u, decoded) == 0) {
        return -1;
    }
    if (wubu_bitball_unpack_two_bit(NULL, 4u, decoded) == 0) {
        return -1;
    }
    if (wubu_bitball_unpack_base3(NULL, 4u, decoded) == 0) {
        return -1;
    }
    if (wubu_bitball_verify_roundtrip(NULL, 4u, WUBU_BITBALL_PACK_BASE3,
                                      &mismatches_rt) == 0) {
        return -1;
    }
    if (wubu_bitball_ternarize(bad_values, 2u, 0.7, 1.0, trit_out,
                               &scale_out) == 0) {
        return -1;
    }
    if (wubu_bitball_ternarize(ok_values, 0u, 0.7, 1.0, trit_out,
                               &scale_out) == 0) {
        return -1;
    }
    if (wubu_bitball_absmean(NULL, 4u) != 0.0) return -1;
    if (wubu_bitball_absmean(ok_values, 0u) != 0.0) return -1;
    if (wubu_bitball_zero_density(NULL, 4u) != 0.0) return -1;
    if (wubu_bitball_select_encoding(NULL, 4u, 0.5) !=
        WUBU_BITBALL_PACK_BASE3) {
        return -1;
    }
    if (wubu_bitball_select_encoding(zero_vec, 2u, 2.0) !=
        WUBU_BITBALL_PACK_BASE3) {
        return -1;
    }
    WuBuBitBallCfg bad_cfg = cfg;
    bad_cfg.cols = 0u;
    if (wubu_bitball_matrix_init(&matrix, &bad_cfg) == 0) return -1;
    double weights2[12] = {0};
    if (wubu_bitball_matrix_quantize(NULL, weights2) == 0) return -1;
    double x[6] = {0};
    double y[2] = {0};
    if (wubu_bitball_gemv_lut(NULL, x, y) == 0) return -1;
    if (wubu_bitball_gemm_lut(NULL, x, 1u, y) == 0) return -1;
    if (wubu_bitball_matrix_calibrate(NULL, weights2, 1u) == 0) return -1;
    if (wubu_bitball_matrix_group_error_budget(NULL, budget_weights, 0.5,
                                               &mismatches_rt, NULL) == 0) {
        return -1;
    }
    return 0;
}

int wubu_bitball_self_test(void)
{
    if (bitball_oracle_pack_fuzz() != 0) return -1;
    if (bitball_oracle_numeric_fuzz() != 0) return -1;
    if (bitball_oracle_matrix_fuzz() != 0) return -1;
    if (bitball_oracle_calibration_and_malformed() != 0) return -1;
    return 0;
}