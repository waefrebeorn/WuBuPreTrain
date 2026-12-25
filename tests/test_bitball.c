/*
 * test_bitball.c -- Deterministic regression suite for the self-contained
 * ternary hyperbolic ball quantization (BitBall) module.
 */
#include "wubu_bitball.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(condition, fmt, ...) do { \
    if (condition) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define CHECK_CLOSE(actual, expected, tolerance, label) do { \
    double check_actual = (actual); \
    double check_expected = (expected); \
    double check_error = fabs(check_actual - check_expected); \
    CHECK(check_error <= (tolerance), \
          "%s actual=%.12g expected=%.12g err=%.3e tol=%.3e", \
          (label), check_actual, check_expected, check_error, \
          (double)(tolerance)); \
} while (0)

static uint64_t rng_next(uint64_t *state)
{
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * 2685821657736338717ULL;
}

static double rng_signed(uint64_t *state)
{
    uint64_t bits = rng_next(state) >> 11;
    double unit = (double)bits * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static void fill_weights(double *weights, size_t count, uint64_t seed)
{
    uint64_t state = seed;
    for (size_t index = 0; index < count; index++) {
        weights[index] = rng_signed(&state) * 0.9;
    }
}

static void fill_x_batch(double *x, size_t count, uint64_t seed)
{
    uint64_t state = seed;
    for (size_t index = 0; index < count; index++) {
        x[index] = rng_signed(&state);
    }
}

static double max_abs_difference(const double *left, const double *right,
                                 size_t count)
{
    double maximum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double diff = fabs(left[index] - right[index]);
        if (diff > maximum) maximum = diff;
    }
    return maximum;
}

static double vector_norm(const double *values, size_t count)
{
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

static WuBuBitBallCfg make_cfg(uint32_t rows, uint32_t cols,
                               WuBuBitBallEncoding encoding)
{
    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, rows, cols);
    cfg.encoding = encoding;
    cfg.group_size = cols;
    cfg.lut_trits = 5u;
    cfg.threshold_ratio = 0.7;
    cfg.weight_clip = 1.0;
    cfg.scale_min = 1e-6;
    cfg.scale_max = 1e6;
    cfg.shadow_lr = 0.05;
    cfg.scale_lr_mult = 1.0;
    cfg.curvature = 1.0;
    cfg.max_norm_ratio = 0.85;
    cfg.rie_eps = 1e-9;
    cfg.warmup_steps = 0u;
    cfg.weight_decay = 0.0;
    cfg.protect_curvature = 1.5;
    cfg.protect_sensitivity = 2.5;
    return cfg;
}

static int build_matrix(WuBuBitBallMatrix *matrix, const WuBuBitBallCfg *cfg,
                        const double *weights)
{
    if (wubu_bitball_matrix_init(matrix, cfg) != 0) return -1;
    if (wubu_bitball_matrix_quantize(matrix, weights) != 0) {
        wubu_bitball_matrix_free(matrix);
        return -1;
    }
    return 0;
}

static void test_config_defaults_and_validation(void)
{
    printf("[Test 1] Config defaults and validation\n");
    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, 8u, 16u);
    CHECK(cfg.rows == 8u && cfg.cols == 16u, "default shape");
    CHECK(cfg.group_size == 16u, "default group size matches columns");
    CHECK(cfg.encoding == WUBU_BITBALL_PACK_BASE3, "default base3 encoding");
    CHECK(cfg.lut_trits >= 1u && cfg.lut_trits <= 5u, "default lut width");
    CHECK(wubu_bitball_cfg_validate(&cfg) == 0, "default cfg valid");
    CHECK(wubu_bitball_cfg_validate(NULL) != 0, "null cfg rejected");

    WuBuBitBallCfg bad = cfg;
    bad.rows = 0u;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "rows zero rejected");
    bad = cfg;
    bad.cols = 0u;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "cols zero rejected");
    bad = cfg;
    bad.group_size = 0u;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "group zero rejected");
    bad = cfg;
    bad.lut_trits = 6u;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "lut width too wide rejected");
    bad = cfg;
    bad.act_bits = 3u;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "act bits rejected");
    bad = cfg;
    bad.threshold_ratio = -0.1;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "negative threshold rejected");
    bad = cfg;
    bad.weight_clip = 0.0;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "zero weight clip rejected");
    bad = cfg;
    bad.scale_min = 0.0;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "zero scale floor rejected");
    bad = cfg;
    bad.scale_max = bad.scale_min * 0.5;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "inverted scale caps rejected");
    bad = cfg;
    bad.curvature = 0.0;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "zero curvature rejected");
    bad = cfg;
    bad.max_norm_ratio = 1.0;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "boundary norm ratio rejected");
    bad = cfg;
    bad.rie_eps = 0.0;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "zero epsilon rejected");
    bad = cfg;
    bad.protect_curvature = 0.0;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "zero protect curvature rejected");
    bad = cfg;
    bad.weight_decay = -1.0;
    CHECK(wubu_bitball_cfg_validate(&bad) != 0, "negative weight decay rejected");
}

static void test_absmean_and_clip(void)
{
    printf("[Test 2] Group absmean and outlier clipping\n");
    double values[3] = {1.0, -2.0, 3.0};
    CHECK_CLOSE(wubu_bitball_absmean(values, 3u), 2.0, 1e-12,
                "absmean of three values");
    CHECK(wubu_bitball_absmean(NULL, 3u) == 0.0, "absmean null safe");
    CHECK(wubu_bitball_absmean(values, 0u) == 0.0, "absmean empty safe");

    double clipped[4] = {4.0, 0.1, -0.1, -0.5};
    int8_t trits[4] = {0};
    double scale = 0.0;
    CHECK(wubu_bitball_ternarize(clipped, 4u, 0.7, 1.0, trits, &scale) == 0,
          "clipped ternarize succeeds");
    CHECK_CLOSE(scale, 0.425, 1e-12, "clipped absmean scale");
    CHECK(trits[0] == 1, "clipped outlier becomes +1");
    CHECK(trits[1] == 0, "small absolute value becomes 0");
    CHECK(trits[2] == 0, "small negative value becomes 0");
    CHECK(trits[3] == -1, "clipped negative becomes -1");
}

static void test_ternarize_threshold(void)
{
    printf("[Test 3] Absmean threshold deadzone behavior\n");
    double values[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
    int8_t trits[5] = {0};
    double scale = 0.0;

    CHECK(wubu_bitball_ternarize(values, 5u, 0.0, 1.0, trits, &scale) == 0,
          "zero threshold ternarize");
    CHECK_CLOSE(scale, 0.6, 1e-12, "scale of symmetric set");
    CHECK(trits[0] == -1 && trits[1] == -1 && trits[2] == 0 &&
          trits[3] == 1 && trits[4] == 1,
          "zero threshold keeps all nonzero signs");

    CHECK(wubu_bitball_ternarize(values, 5u, 1.0, 1.0, trits, &scale) == 0,
          "unit threshold ternarize");
    CHECK(trits[0] == -1 && trits[1] == 0 && trits[2] == 0 &&
          trits[3] == 0 && trits[4] == 1,
          "unit threshold prunes half-magnitude entries");

    CHECK(wubu_bitball_ternarize(values, 5u, 0.5, 1.0, trits, &scale) == 0,
          "half threshold ternarize");
    CHECK(trits[1] == -1 && trits[3] == 1,
          "half threshold keeps half-magnitude entries");

    double zeros[3] = {0.0, 0.0, 0.0};
    CHECK(wubu_bitball_ternarize(zeros, 3u, 0.7, 1.0, trits, &scale) == 0,
          "zero tensor ternarizes");
    CHECK(scale == 0.0 && trits[0] == 0 && trits[1] == 0 && trits[2] == 0,
          "zero tensor produces zero scale and trits");

    double nonfinite[2] = {1.0, NAN};
    CHECK(wubu_bitball_ternarize(nonfinite, 2u, 0.7, 1.0, trits, NULL) != 0,
          "non-finite input rejected");
}

static void test_two_bit_pack_unpack(void)
{
    printf("[Test 4] Two-bit packed storage roundtrip\n");
    int8_t trits[10] = {1, 0, -1, 1, -1, -1, 0, 0, 1, 1};
    uint8_t packed[3] = {0, 0, 0};
    size_t written = 0;
    CHECK(wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_TWO_BIT, 10u) == 3u,
          "two-bit byte count");
    CHECK(wubu_bitball_pack_two_bit(trits, 10u, packed, sizeof(packed),
                                    &written) == 0,
          "two-bit pack succeeds");
    CHECK(written == 3u, "two-bit bytes written");
    CHECK(packed[0] == 134u, "two-bit packed byte layout code=%u",
          (unsigned)packed[0]);

    int8_t decoded[10] = {0};
    CHECK(wubu_bitball_unpack_two_bit(packed, 10u, decoded) == 0,
          "two-bit unpack succeeds");
    CHECK(memcmp(trits, decoded, sizeof(trits)) == 0,
          "two-bit lossless roundtrip");
}

static void test_two_bit_edge_lengths(void)
{
    printf("[Test 5] Two-bit edge lengths and reserved code checks\n");
    uint64_t state = 0x1234ULL;
    int8_t trits[9] = {0};
    uint8_t packed[3] = {0};
    int8_t decoded[9] = {0};
    for (size_t length = 1u; length <= 9u; length++) {
        for (size_t index = 0; index < length; index++) {
            trits[index] = (int8_t)((int)(rng_next(&state) % 3u) - 1);
        }
        size_t written = 0;
        size_t needed = wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_TWO_BIT,
                                                  length);
        CHECK(wubu_bitball_pack_two_bit(trits, length, packed, sizeof(packed),
                                        &written) == 0,
              "pack length %zu", length);
        CHECK(written == needed, "byte count length %zu", length);
        CHECK(wubu_bitball_unpack_two_bit(packed, length, decoded) == 0,
              "unpack length %zu", length);
        for (size_t index = 0; index < length; index++) {
            CHECK(decoded[index] == trits[index],
                  "trit %zu length %zu", index, length);
        }
    }
    uint8_t reserved[1] = {0xFFu};
    CHECK(wubu_bitball_unpack_two_bit(reserved, 4u, decoded) != 0,
          "reserved two-bit code rejected");
    int8_t invalid[1] = {2};
    CHECK(wubu_bitball_pack_two_bit(invalid, 1u, packed, sizeof(packed),
                                    NULL) != 0,
          "out-of-range trit rejected");
}

static void test_base3_pack_unpack(void)
{
    printf("[Test 6] Base-3 five-trits-per-byte packing\n");
    int8_t trits[5] = {1, -1, 0, 1, 1};
    uint8_t packed[1] = {0};
    size_t written = 0;
    CHECK(wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_BASE3, 5u) == 1u,
          "base3 byte count");
    CHECK(wubu_bitball_pack_base3(trits, 5u, packed, sizeof(packed),
                                  &written) == 0,
          "base3 pack succeeds");
    CHECK(written == 1u, "base3 bytes written");
    CHECK(packed[0] == 227u, "base3 code matches trit digits code=%u",
          (unsigned)packed[0]);

    int8_t decoded[5] = {0};
    CHECK(wubu_bitball_unpack_base3(packed, 5u, decoded) == 0,
          "base3 unpack succeeds");
    CHECK(memcmp(trits, decoded, sizeof(trits)) == 0,
          "base3 lossless roundtrip");
}

static void test_base3_exhaustive_codes(void)
{
    printf("[Test 7] Base-3 exhaustive 243-codeword verification\n");
    int8_t trits[5] = {0};
    uint8_t packed[1] = {0};
    int8_t decoded[5] = {0};
    int valid_codes = 0;
    for (uint32_t code = 0u; code < 243u; code++) {
        uint32_t value = code;
        for (size_t index = 0; index < 5u; index++) {
            trits[index] = (int8_t)((int)(value % 3u) - 1);
            value /= 3u;
        }
        size_t written = 0;
        int pack_status = wubu_bitball_pack_base3(trits, 5u, packed, 1u,
                                                  &written);
        int unpack_status = pack_status == 0
                                ? wubu_bitball_unpack_base3(packed, 5u, decoded)
                                : -1;
        if (pack_status == 0 && unpack_status == 0 &&
            written == 1u && packed[0] == (uint8_t)code &&
            memcmp(trits, decoded, 5u) == 0) {
            valid_codes++;
        }
    }
    CHECK(valid_codes == 243, "all base-3 codewords valid count=%d",
          valid_codes);
}

static void test_base3_edge_lengths(void)
{
    printf("[Test 8] Base-3 non-aligned edge lengths\n");
    uint64_t state = 0x5678ULL;
    int8_t trits[12] = {0};
    for (size_t length = 1u; length <= 12u; length++) {
        for (size_t index = 0; index < length; index++) {
            trits[index] = (int8_t)((int)(rng_next(&state) % 3u) - 1);
        }
        size_t mismatches = 99u;
        CHECK(wubu_bitball_verify_roundtrip(trits, length,
                                            WUBU_BITBALL_PACK_BASE3,
                                            &mismatches) == 0,
              "base3 verify length %zu", length);
        CHECK(mismatches == 0u, "base3 mismatches length %zu", length);
        CHECK(wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_BASE3, length) ==
                  (length + 4u) / 5u,
              "base3 bytes length %zu", length);
    }
}

static void test_roundtrip_verify(void)
{
    printf("[Test 9] Lossless pack/unpack verification API\n");
    uint64_t state = 0x9abcULL;
    int8_t trits[100] = {0};
    for (size_t index = 0; index < 100u; index++) {
        trits[index] = (int8_t)((int)(rng_next(&state) % 3u) - 1);
    }
    size_t mismatches = 99u;
    CHECK(wubu_bitball_verify_roundtrip(trits, 100u,
                                        WUBU_BITBALL_PACK_TWO_BIT,
                                        &mismatches) == 0,
          "two-bit verify succeeds");
    CHECK(mismatches == 0u, "two-bit verify mismatches zero");
    mismatches = 99u;
    CHECK(wubu_bitball_verify_roundtrip(trits, 100u,
                                        WUBU_BITBALL_PACK_BASE3,
                                        &mismatches) == 0,
          "base3 verify succeeds");
    CHECK(mismatches == 0u, "base3 verify mismatches zero");
    CHECK(wubu_bitball_verify_roundtrip(trits, 100u,
                                        (WuBuBitBallEncoding)9,
                                        &mismatches) != 0,
          "invalid encoding rejected");
    CHECK(wubu_bitball_verify_roundtrip(NULL, 100u,
                                        WUBU_BITBALL_PACK_BASE3,
                                        &mismatches) != 0,
          "null trits rejected");
}

static void test_matrix_init_and_quantize(void)
{
    printf("[Test 10] Matrix initialization and quantization\n");
    WuBuBitBallCfg cfg = make_cfg(4u, 10u, WUBU_BITBALL_PACK_BASE3);
    cfg.group_size = 5u;
    double weights[40];
    fill_weights(weights, 40u, 0x101ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "matrix quantized");
    CHECK(matrix.groups == 2u, "group count");
    CHECK(matrix.packed_row_bytes == 2u, "packed row bytes");
    size_t mismatches = 99u;
    CHECK(wubu_bitball_matrix_verify(&matrix, &mismatches) == 0,
          "matrix verify succeeds");
    CHECK(mismatches == 0u, "matrix verify consistent");
    for (size_t index = 0; index < 40u; index++) {
        CHECK(isfinite(matrix.shadow[index]), "shadow finite %zu", index);
    }
    wubu_bitball_matrix_free(&matrix);
}

static void test_matrix_shared_group_scales(void)
{
    printf("[Test 11] Shared per-group absmean scales\n");
    WuBuBitBallCfg cfg = make_cfg(2u, 10u, WUBU_BITBALL_PACK_TWO_BIT);
    cfg.group_size = 5u;
    double weights[20] = {0};
    for (size_t col = 5u; col < 10u; col++) weights[col] = 1.0;
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "group matrix quantized");
    CHECK(matrix.groups == 2u, "two shared groups");
    CHECK_CLOSE(matrix.scales[0], cfg.scale_min, 1e-15,
                "all-zero group clamps to scale floor");
    CHECK_CLOSE(matrix.scales[1], 1.0, 1e-12,
                "active group absmean scale");
    CHECK_CLOSE(wubu_bitball_matrix_zero_ratio(&matrix), 0.75, 1e-12,
                "zero ratio reflects shared groups");
    wubu_bitball_matrix_free(&matrix);
}

static void test_matrix_dequantize(void)
{
    printf("[Test 12] Dense dequantization\n");
    WuBuBitBallCfg cfg = make_cfg(1u, 4u, WUBU_BITBALL_PACK_BASE3);
    cfg.group_size = 4u;
    double weights[4] = {0.5, -0.5, 0.0, 0.25};
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "known matrix quantized");
    double dequant[4] = {0};
    CHECK(wubu_bitball_matrix_dequantize(&matrix, dequant) == 0,
          "dequantize succeeds");
    CHECK_CLOSE(dequant[0], 0.3125, 1e-12, "dequant +trit");
    CHECK_CLOSE(dequant[1], -0.3125, 1e-12, "dequant -trit");
    CHECK_CLOSE(dequant[2], 0.0, 1e-12, "dequant zero trit");
    CHECK_CLOSE(dequant[3], 0.3125, 1e-12, "dequant +trit second");
    wubu_bitball_matrix_free(&matrix);
}

static void test_matrix_error_telemetry(void)
{
    printf("[Test 13] Quantization error and SNR telemetry\n");
    WuBuBitBallCfg cfg = make_cfg(4u, 20u, WUBU_BITBALL_PACK_BASE3);
    double weights[80];
    fill_weights(weights, 80u, 0x202ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "telemetry matrix");
    double relative = wubu_bitball_matrix_relative_error(&matrix, weights);
    double snr = wubu_bitball_matrix_snr_db(&matrix, weights);
    CHECK(relative > 0.0 && relative < 0.9, "relative error bounded %.6f",
          relative);
    CHECK(snr > 0.0 && isfinite(snr), "SNR positive %.6f dB", snr);
    double zeros = wubu_bitball_matrix_zero_ratio(&matrix);
    CHECK(zeros >= 0.0 && zeros <= 1.0, "zero ratio in range %.6f", zeros);

    double exact[4] = {0.5, -0.5, 0.5, -0.5};
    WuBuBitBallCfg exact_cfg = make_cfg(1u, 4u, WUBU_BITBALL_PACK_BASE3);
    WuBuBitBallMatrix exact_matrix;
    CHECK(build_matrix(&exact_matrix, &exact_cfg, exact) == 0,
          "ternary-aligned matrix");
    CHECK(wubu_bitball_matrix_relative_error(&exact_matrix, exact) < 1e-15,
          "aligned weights reconstruct losslessly");
    CHECK(isinf(wubu_bitball_matrix_snr_db(&exact_matrix, exact)),
          "infinite SNR for exact reconstruction");
    wubu_bitball_matrix_free(&matrix);
    wubu_bitball_matrix_free(&exact_matrix);
}

static void test_scale_stats(void)
{
    printf("[Test 14] Scale telemetry min/max/mean\n");
    WuBuBitBallCfg cfg = make_cfg(2u, 5u, WUBU_BITBALL_PACK_BASE3);
    cfg.weight_clip = 4.0;
    double weights[10] = {1, 1, 1, 1, 1, 2, 2, 2, 2, 2};
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "scale stats matrix");
    double minimum = 0.0, maximum = 0.0, mean = 0.0;
    CHECK(wubu_bitball_matrix_scale_stats(&matrix, &minimum, &maximum,
                                          &mean) == 0,
          "scale stats succeed");
    CHECK_CLOSE(minimum, 1.0, 1e-12, "minimum scale");
    CHECK_CLOSE(maximum, 2.0, 1e-12, "maximum scale");
    CHECK_CLOSE(mean, 1.5, 1e-12, "mean scale");
    wubu_bitball_matrix_free(&matrix);
}

static void test_lut_gemv_base3_exact(void)
{
    printf("[Test 15] Base-3 LUT GEMV exact parity\n");
    WuBuBitBallCfg cfg = make_cfg(3u, 10u, WUBU_BITBALL_PACK_BASE3);
    double weights[30];
    fill_weights(weights, 30u, 0x303ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "base3 lut matrix");
    double x[10];
    fill_x_batch(x, 10u, 0x304ULL);
    double dequant[30];
    CHECK(wubu_bitball_matrix_dequantize(&matrix, dequant) == 0,
          "dequantize reference");
    double expected[3] = {0};
    double actual[3] = {0};
    CHECK(wubu_bitball_gemv_dense(dequant, 3u, 10u, x, expected) == 0,
          "dense dequant reference");
    CHECK(wubu_bitball_gemv_lut(&matrix, x, actual) == 0, "lut gemv succeeds");
    double error = max_abs_difference(expected, actual, 3u);
    CHECK(error < 1e-10, "base3 LUT GEMV parity error=%.3e", error);
    wubu_bitball_matrix_free(&matrix);
}

static void test_lut_gemv_two_bit_exact(void)
{
    printf("[Test 16] Two-bit LUT GEMV exact parity\n");
    WuBuBitBallCfg cfg = make_cfg(3u, 12u, WUBU_BITBALL_PACK_TWO_BIT);
    cfg.lut_trits = 4u;
    double weights[36];
    fill_weights(weights, 36u, 0x404ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "two-bit lut matrix");
    double x[12];
    fill_x_batch(x, 12u, 0x405ULL);
    double dequant[36];
    CHECK(wubu_bitball_matrix_dequantize(&matrix, dequant) == 0,
          "dequantize reference");
    double expected[3] = {0};
    double actual[3] = {0};
    CHECK(wubu_bitball_gemv_dense(dequant, 3u, 12u, x, expected) == 0,
          "dense reference");
    CHECK(wubu_bitball_gemv_lut(&matrix, x, actual) == 0, "lut gemv");
    double error = max_abs_difference(expected, actual, 3u);
    CHECK(error < 1e-10, "two-bit LUT GEMV parity error=%.3e", error);
    wubu_bitball_matrix_free(&matrix);
}

static void test_lut_gemv_group_boundaries(void)
{
    printf("[Test 17] LUT GEMV across group boundaries and widths\n");
    double weights[60];
    fill_weights(weights, 60u, 0x505ULL);
    double x[20];
    fill_x_batch(x, 20u, 0x506ULL);
    for (uint32_t width = 1u; width <= 5u; width++) {
        WuBuBitBallCfg cfg = make_cfg(3u, 20u, WUBU_BITBALL_PACK_BASE3);
        cfg.group_size = 7u;
        cfg.lut_trits = width;
        WuBuBitBallMatrix matrix;
        CHECK(build_matrix(&matrix, &cfg, weights) == 0,
              "matrix width %u", width);
        double dequant[60];
        CHECK(wubu_bitball_matrix_dequantize(&matrix, dequant) == 0,
              "dequant width %u", width);
        double expected[3] = {0};
        double actual[3] = {0};
        CHECK(wubu_bitball_gemv_dense(dequant, 3u, 20u, x, expected) == 0,
              "dense width %u", width);
        CHECK(wubu_bitball_gemv_lut(&matrix, x, actual) == 0,
              "lut width %u", width);
        double error = max_abs_difference(expected, actual, 3u);
        CHECK(error < 1e-10, "width %u parity error=%.3e", width, error);
        wubu_bitball_matrix_free(&matrix);
    }
}

static void test_gemm_lut_parity(void)
{
    printf("[Test 18] Batched LUT GEMM parity\n");
    WuBuBitBallCfg cfg = make_cfg(4u, 15u, WUBU_BITBALL_PACK_BASE3);
    double weights[60];
    fill_weights(weights, 60u, 0x606ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "gemm matrix");
    uint32_t batch = 5u;
    double x_batch[75];
    fill_x_batch(x_batch, 75u, 0x607ULL);
    double y_lut[20] = {0};
    double y_ref[20] = {0};
    double dequant[60];
    CHECK(wubu_bitball_matrix_dequantize(&matrix, dequant) == 0,
          "gemm dequant");
    CHECK(wubu_bitball_gemm_lut(&matrix, x_batch, batch, y_lut) == 0,
          "gemm lut succeeds");
    for (uint32_t token = 0; token < batch; token++) {
        CHECK(wubu_bitball_gemv_dense(dequant, 4u, 15u,
                                      x_batch + token * 15u,
                                      y_ref + token * 4u) == 0,
              "gemm dense token %u", token);
    }
    double error = max_abs_difference(y_ref, y_lut, 20u);
    CHECK(error < 1e-10, "GEMM parity error=%.3e", error);
    wubu_bitball_matrix_free(&matrix);
}

static void test_gemv_lut_vs_shadow_error(void)
{
    printf("[Test 19] Quantized GEMV error versus fp32 shadow\n");
    WuBuBitBallCfg cfg = make_cfg(8u, 32u, WUBU_BITBALL_PACK_BASE3);
    double weights[256];
    fill_weights(weights, 256u, 0x707ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "error matrix");
    double x[32];
    fill_x_batch(x, 32u, 0x708ULL);
    double y_fp32[8] = {0};
    double y_lut[8] = {0};
    CHECK(wubu_bitball_gemv_dense(matrix.shadow, 8u, 32u, x, y_fp32) == 0,
          "shadow gemv");
    CHECK(wubu_bitball_gemv_lut(&matrix, x, y_lut) == 0, "lut gemv");
    double numerator = 0.0, denominator = 0.0;
    for (size_t index = 0; index < 8u; index++) {
        double diff = y_lut[index] - y_fp32[index];
        numerator += diff * diff;
        denominator += y_fp32[index] * y_fp32[index];
    }
    double relative = denominator > 0.0 ? sqrt(numerator / denominator) : 0.0;
    CHECK(relative < 0.9, "gemv quantized relative error=%.6f", relative);
    CHECK(isfinite(y_lut[0]), "lut output finite");
    wubu_bitball_matrix_free(&matrix);
}

static void test_ste_shadow_gradient_exact(void)
{
    printf("[Test 20] Exact STE shadow gradient\n");
    WuBuBitBallCfg cfg = make_cfg(2u, 4u, WUBU_BITBALL_PACK_BASE3);
    cfg.group_size = 2u;
    double weights[8] = {0.5, -0.5, 0.25, -0.25, 0.1, 0.2, -0.3, 0.4};
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "ste matrix");
    double x[4] = {1.0, -2.0, 0.5, 4.0};
    double grad_y[2] = {0.5, -1.0};
    double grad_shadow[8] = {0};
    double grad_scales[4] = {0};
    CHECK(wubu_bitball_ste_grad(&matrix, x, grad_y, grad_shadow,
                                grad_scales) == 0,
          "ste grad succeeds");
    double expected_shadow[8] = {0.5, -1.0, 0.25, 2.0,
                                 -1.0, 2.0, -0.5, -4.0};
    double expected_scales[4] = {1.5, -1.75, 2.0, -3.5};
    CHECK(max_abs_difference(grad_shadow, expected_shadow, 8u) < 1e-12,
          "STE shadow gradient exact");
    CHECK(max_abs_difference(grad_scales, expected_scales, 4u) < 1e-12,
          "STE scale gradient exact");
    wubu_bitball_matrix_free(&matrix);
}

static void test_ste_scale_gradient_fd(void)
{
    printf("[Test 21] Exact STE scale gradient versus central finite difference\n");
    WuBuBitBallCfg cfg = make_cfg(2u, 4u, WUBU_BITBALL_PACK_BASE3);
    cfg.group_size = 2u;
    double weights[8] = {0.5, -0.5, 0.25, -0.25, 0.1, 0.2, -0.3, 0.4};
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "ste fd matrix");
    double x[4] = {1.0, -2.0, 0.5, 4.0};
    double grad_y[2] = {0.5, -1.0};
    double grad_shadow[8] = {0};
    double grad_scales[4] = {0};
    CHECK(wubu_bitball_ste_grad(&matrix, x, grad_y, grad_shadow,
                                grad_scales) == 0,
          "ste grad succeeds");
    double dequant[8] = {0};
    double y[2] = {0};
    const double eps = 1e-6;
    for (size_t index = 0; index < 4u; index++) {
        double base = matrix.scales[index];
        matrix.scales[index] = base + eps;
        double plus = 0.0;
        CHECK(wubu_bitball_matrix_dequantize(&matrix, dequant) == 0,
              "dequant plus %zu", index);
        CHECK(wubu_bitball_gemv_dense(dequant, 2u, 4u, x, y) == 0,
              "gemv plus %zu", index);
        for (size_t row = 0; row < 2u; row++) plus += grad_y[row] * y[row];
        matrix.scales[index] = base - eps;
        double minus = 0.0;
        CHECK(wubu_bitball_matrix_dequantize(&matrix, dequant) == 0,
              "dequant minus %zu", index);
        CHECK(wubu_bitball_gemv_dense(dequant, 2u, 4u, x, y) == 0,
              "gemv minus %zu", index);
        for (size_t row = 0; row < 2u; row++) minus += grad_y[row] * y[row];
        matrix.scales[index] = base;
        double fd = (plus - minus) / (2.0 * eps);
        CHECK_CLOSE(grad_scales[index], fd, 1e-7, "scale FD match");
    }
    wubu_bitball_matrix_free(&matrix);
}

static void test_ste_warmup_schedule(void)
{
    printf("[Test 22] STE warmup schedule gating\n");
    WuBuBitBallCfg cfg = make_cfg(2u, 4u, WUBU_BITBALL_PACK_BASE3);
    cfg.warmup_steps = 3u;
    double weights[8] = {0.3, -0.2, 0.1, 0.4, -0.5, 0.2, -0.1, 0.3};
    double x[4] = {0.5, -0.5, 1.0, 0.25};
    double grad_y[2] = {1.0, -1.0};
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "warmup matrix");
    CHECK(!wubu_bitball_ste_enabled(&cfg, 0u), "step zero disabled");
    CHECK(!wubu_bitball_ste_enabled(&cfg, 2u), "step two disabled");
    CHECK(wubu_bitball_ste_enabled(&cfg, 3u), "step three enabled");
    CHECK(wubu_bitball_ste_enabled(&cfg, 99u), "later step enabled");

    double shadow_before[8];
    double scales_before[2];
    memcpy(shadow_before, matrix.shadow, sizeof(shadow_before));
    memcpy(scales_before, matrix.scales, sizeof(scales_before));
    CHECK(wubu_bitball_qat_step(&matrix, x, grad_y, 1u) == 0,
          "warmup qat step returns cleanly");
    CHECK(memcmp(shadow_before, matrix.shadow, sizeof(shadow_before)) == 0,
          "shadow untouched during warmup");
    CHECK(memcmp(scales_before, matrix.scales, sizeof(scales_before)) == 0,
          "scales untouched during warmup");
    CHECK(wubu_bitball_qat_step(&matrix, x, grad_y, 3u) == 0,
          "active qat step succeeds");
    CHECK(memcmp(shadow_before, matrix.shadow, sizeof(shadow_before)) != 0,
          "shadow updates after warmup");
    wubu_bitball_matrix_free(&matrix);
}

static void test_qat_step_shadow_ball(void)
{
    printf("[Test 23] QAT shadow updates stay inside the ball\n");
    WuBuBitBallCfg cfg = make_cfg(2u, 5u, WUBU_BITBALL_PACK_BASE3);
    cfg.max_norm_ratio = 0.8;
    cfg.shadow_lr = 0.1;
    cfg.weight_decay = 0.01;
    double weights[10] = {0.5, -0.4, 0.3, -0.6, 0.2,
                          -0.5, 0.6, -0.3, 0.4, -0.2};
    double x[5] = {0.5, -1.0, 0.25, 0.75, -0.5};
    double grad_y[2] = {0.75, -0.5};
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "qat matrix");
    double shadow_before[10];
    memcpy(shadow_before, matrix.shadow, sizeof(shadow_before));
    CHECK(wubu_bitball_qat_step(&matrix, x, grad_y, 1u) == 0,
          "qat step succeeds");
    double radius_max = cfg.max_norm_ratio / sqrt(cfg.curvature);
    for (size_t row = 0; row < 2u; row++) {
        double norm = vector_norm(matrix.shadow + row * 5u, 5u);
        CHECK(norm <= radius_max + 1e-9, "row %zu norm %.9f <= %.9f",
              row, norm, radius_max);
        for (size_t col = 0; col < 5u; col++) {
            CHECK(isfinite(matrix.shadow[row * 5u + col]),
                  "qat shadow finite");
            CHECK(matrix.scales[row] >= cfg.scale_min &&
                      matrix.scales[row] <= cfg.scale_max,
                  "qat scale bounded");
        }
    }
    CHECK(memcmp(shadow_before, matrix.shadow, sizeof(shadow_before)) != 0,
          "qat changed shadow");
    size_t mismatches = 99u;
    CHECK(wubu_bitball_matrix_verify(&matrix, &mismatches) == 0 &&
              mismatches == 0u,
          "qat matrix remains internally consistent");
    wubu_bitball_matrix_free(&matrix);
}

static void test_qat_scale_update_and_clamp(void)
{
    printf("[Test 24] QAT scale gradient and collapse caps\n");
    double weights[5] = {0.5, 0.5, 0.5, 0.5, 0.5};
    double x[5] = {1.0, 1.0, 1.0, 1.0, 1.0};

    WuBuBitBallCfg cfg = make_cfg(1u, 5u, WUBU_BITBALL_PACK_BASE3);
    cfg.scale_min = 0.1;
    cfg.scale_max = 0.3;
    cfg.shadow_lr = 1.0;
    cfg.scale_lr_mult = 10.0;
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "downscale matrix");
    double grad_y_down[1] = {1.0};
    CHECK(wubu_bitball_qat_step(&matrix, x, grad_y_down, 1u) == 0,
          "downscale qat");
    CHECK_CLOSE(matrix.scales[0], cfg.scale_min, 1e-12,
                "scale gradient clamps at floor");
    wubu_bitball_matrix_free(&matrix);

    double small_weights[5] = {0.2, 0.2, 0.2, 0.2, 0.2};
    CHECK(build_matrix(&matrix, &cfg, small_weights) == 0,
          "upscale matrix");
    double grad_y_up[1] = {-1.0};
    CHECK(wubu_bitball_qat_step(&matrix, x, grad_y_up, 1u) == 0,
          "upscale qat");
    CHECK_CLOSE(matrix.scales[0], cfg.scale_max, 1e-12,
                "scale gradient clamps at ceiling");
    wubu_bitball_matrix_free(&matrix);
}

static void test_qat_weight_decay(void)
{
    printf("[Test 25] QAT weight decay toward nearest trit\n");
    WuBuBitBallCfg cfg = make_cfg(1u, 5u, WUBU_BITBALL_PACK_BASE3);
    cfg.weight_decay = 0.5;
    cfg.shadow_lr = 0.1;
    cfg.max_norm_ratio = 0.9;
    double weights[5] = {0.2, -0.2, 0.0, 0.1, 0.05};
    double zeros_x[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double zeros_grad[1] = {0.0};
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "decay matrix");
    double scale = matrix.scales[0];
    double distance_before = 0.0;
    double targets[5] = {scale, -scale, 0.0, scale, 0.0};
    for (size_t col = 0; col < 5u; col++) {
        distance_before += fabs(matrix.shadow[col] - targets[col]);
    }
    CHECK(wubu_bitball_qat_step(&matrix, zeros_x, zeros_grad, 1u) == 0,
          "decay qat");
    double distance_after = 0.0;
    for (size_t col = 0; col < 5u; col++) {
        distance_after += fabs(matrix.shadow[col] - targets[col]);
    }
    CHECK(distance_after < distance_before,
          "weight decay reduced distance %.9f -> %.9f",
          distance_before, distance_after);
    wubu_bitball_matrix_free(&matrix);
}

static void test_riemannian_retraction(void)
{
    printf("[Test 26] Riemannian Poincare ball shadow retraction\n");
    double project[3] = {4.0, 0.0, 0.0};
    double zero_grad[3] = {0.0, 0.0, 0.0};
    CHECK(wubu_bitball_riemannian_retract(project, 3u, zero_grad, 0.0,
                                          1.0, 0.5, 1e-9) == 0,
          "projection retract succeeds");
    CHECK_CLOSE(vector_norm(project, 3u), 0.5, 1e-12,
                "out-of-ball weight projected to interior radius");

    double weights[3] = {0.2, 0.1, -0.1};
    double norm_before = vector_norm(weights, 3u);
    double gradient[3] = {0.2, 0.1, -0.1};
    CHECK(wubu_bitball_riemannian_retract(weights, 3u, gradient, 0.1,
                                          1.0, 0.9, 1e-9) == 0,
          "gradient retract succeeds");
    double norm_after = vector_norm(weights, 3u);
    CHECK(norm_after < norm_before, "gradient descent reduced norm %.9f -> %.9f",
          norm_before, norm_after);

    double fixed[3] = {0.1, -0.05, 0.02};
    double fixed_before[3] = {0.1, -0.05, 0.02};
    CHECK(wubu_bitball_riemannian_retract(fixed, 3u, zero_grad, 0.0,
                                          1.0, 0.9, 1e-9) == 0,
          "zero gradient retract");
    CHECK(max_abs_difference(fixed, fixed_before, 3u) < 1e-12,
          "zero gradient leaves interior weights unchanged");

    double bad_weights[2] = {0.1, 0.1};
    double bad_grad[2] = {0.0, 0.0};
    CHECK(wubu_bitball_riemannian_retract(NULL, 2u, bad_grad, 0.1,
                                          1.0, 0.9, 1e-9) != 0,
          "null weights rejected");
    CHECK(wubu_bitball_riemannian_retract(bad_weights, 2u, bad_grad, -0.1,
                                          1.0, 0.9, 1e-9) != 0,
          "negative lr rejected");
    CHECK(wubu_bitball_riemannian_retract(bad_weights, 2u, bad_grad, 0.1,
                                          0.0, 0.9, 1e-9) != 0,
          "zero curvature rejected");
    CHECK(wubu_bitball_riemannian_retract(bad_weights, 2u, bad_grad, 0.1,
                                          1.0, 1.0, 1e-9) != 0,
          "boundary norm ratio rejected");
}

static void test_conformal_factor(void)
{
    printf("[Test 27] Conformal factor boundary checks\n");
    CHECK_CLOSE(wubu_bitball_conformal_factor(1.0, 0.0), 2.0, 1e-12,
                "origin conformal factor");
    CHECK_CLOSE(wubu_bitball_conformal_factor(1.0, 0.25), 2.0 / 0.75, 1e-12,
                "interior conformal factor");
    CHECK_CLOSE(wubu_bitball_conformal_factor(4.0, 0.1), 2.0 / 0.6, 1e-12,
                "high curvature conformal factor");
    CHECK(wubu_bitball_conformal_factor(0.0, 0.1) < 0.0,
          "zero curvature returns invalid");
    CHECK(wubu_bitball_conformal_factor(1.0, -0.1) < 0.0,
          "negative norm square invalid");
    CHECK(wubu_bitball_conformal_factor(1.0, 1.0) < 0.0,
          "boundary singular point invalid");
}

static void test_mixed_precision_plan(void)
{
    printf("[Test 28] Curvature-sensitive mixed precision plan\n");
    WuBuBitBallCfg cfg = make_cfg(1u, 16u, WUBU_BITBALL_PACK_BASE3);
    cfg.protect_curvature = 1.5;
    cfg.protect_sensitivity = 2.5;
    double curvature[4] = {0.5, 1.0, 1.5, 0.8};
    double sensitivity[4] = {0.1, 0.2, 0.1, 2.5};
    WuBuBitBallPrecision plan[4] = {WUBU_BITBALL_PRECISION_FP32,
                                    WUBU_BITBALL_PRECISION_FP32,
                                    WUBU_BITBALL_PRECISION_FP32,
                                    WUBU_BITBALL_PRECISION_FP32};
    CHECK(wubu_bitball_precision_plan(&cfg, curvature, sensitivity, 4u,
                                      plan) == 0,
          "precision plan succeeds");
    CHECK(plan[0] == WUBU_BITBALL_PRECISION_TERNARY_BASE3,
          "low curvature layer ternary");
    CHECK(plan[1] == WUBU_BITBALL_PRECISION_TERNARY_BASE3,
          "mid curvature layer ternary");
    CHECK(plan[2] == WUBU_BITBALL_PRECISION_FP32,
          "high curvature layer protected");
    CHECK(plan[3] == WUBU_BITBALL_PRECISION_FP32,
          "high sensitivity layer protected");
    cfg.encoding = WUBU_BITBALL_PACK_TWO_BIT;
    CHECK(wubu_bitball_layer_precision(&cfg, 0.5, 0.1) ==
              WUBU_BITBALL_PRECISION_TERNARY_TWO_BIT,
          "two-bit layer precision");
    CHECK(wubu_bitball_precision_plan(&cfg, curvature, sensitivity, 0u,
                                      plan) != 0,
          "empty plan rejected");
    CHECK(wubu_bitball_precision_plan(&cfg, NULL, sensitivity, 4u,
                                      plan) != 0,
          "null curvatures rejected");
}

static void test_activation_int8(void)
{
    printf("[Test 29] Per-shell activation absmax INT8\n");
    double values[8] = {-1.0, 0.5, 0.25, 0.0, 2.0, -2.0, 1.0, 0.5};
    WuBuBitBallActSet set;
    CHECK(wubu_bitball_act_init(&set, 8u, 4u, 8u) == 0, "int8 act init");
    CHECK(set.shells == 2u, "int8 shell count");
    CHECK(wubu_bitball_act_quantize(&set, values) == 0, "int8 act quantize");
    CHECK_CLOSE(set.scales[0], 1.0 / 127.0, 1e-15, "int8 shell zero scale");
    CHECK_CLOSE(set.scales[1], 2.0 / 127.0, 1e-15, "int8 shell one scale");
    double recovered[8] = {0};
    CHECK(wubu_bitball_act_dequantize(&set, recovered) == 0,
          "int8 act dequantize");
    double max_error = 0.0;
    for (size_t index = 0; index < 8u; index++) {
        uint32_t shell = (uint32_t)(index / 4u);
        double error = fabs(recovered[index] - values[index]);
        if (error > max_error) max_error = error;
        CHECK(error <= 0.5 * set.scales[shell] + 1e-12,
              "int8 error bound index %zu", index);
    }
    uint8_t packed[8] = {0};
    size_t written = 0;
    CHECK(wubu_bitball_act_pack_codes(set.codes, 8u, 8u, packed,
                                      sizeof(packed), &written) == 0,
          "int8 pack");
    CHECK(written == 8u, "int8 packed bytes");
    int8_t codes[8] = {0};
    CHECK(wubu_bitball_act_unpack_codes(packed, 8u, 8u, codes) == 0,
          "int8 unpack");
    CHECK(memcmp(codes, set.codes, 8u) == 0, "int8 code roundtrip");
    wubu_bitball_act_free(&set);
}

static void test_activation_int4(void)
{
    printf("[Test 30] Per-shell activation absmax INT4 with nibble packing\n");
    double values[7] = {1.0, -0.5, 0.25, 2.0, -1.5, 0.0, 0.75};
    WuBuBitBallActSet set;
    CHECK(wubu_bitball_act_init(&set, 7u, 3u, 4u) == 0, "int4 act init");
    CHECK(set.shells == 3u, "int4 shell count");
    CHECK(wubu_bitball_act_quantize(&set, values) == 0, "int4 act quantize");
    double recovered[7] = {0};
    CHECK(wubu_bitball_act_dequantize(&set, recovered) == 0,
          "int4 act dequantize");
    for (size_t index = 0; index < 7u; index++) {
        uint32_t shell = (uint32_t)(index / 3u);
        double error = fabs(recovered[index] - values[index]);
        CHECK(error <= 0.5 * set.scales[shell] + 1e-12,
              "int4 error bound index %zu", index);
    }
    CHECK(wubu_bitball_act_packed_bytes(7u, 4u) == 4u,
          "int4 packed byte count");
    uint8_t packed[4] = {0};
    size_t written = 0;
    CHECK(wubu_bitball_act_pack_codes(set.codes, 7u, 4u, packed,
                                      sizeof(packed), &written) == 0,
          "int4 nibble pack");
    CHECK(written == 4u, "int4 bytes written");
    int8_t codes[7] = {0};
    CHECK(wubu_bitball_act_unpack_codes(packed, 7u, 4u, codes) == 0,
          "int4 nibble unpack");
    CHECK(memcmp(codes, set.codes, 7u) == 0, "int4 code roundtrip");
    wubu_bitball_act_free(&set);
}

static void test_activation_shell_boundaries(void)
{
    printf("[Test 31] Activation shell boundary handling\n");
    double values[10] = {0.5, -0.5, 0.25, 0.0,
                         1.0, -2.0, 0.5, 0.25,
                         -4.0, 2.0};
    WuBuBitBallActSet set;
    CHECK(wubu_bitball_act_init(&set, 10u, 4u, 8u) == 0, "boundary init");
    CHECK(set.shells == 3u, "boundary shell count");
    CHECK(wubu_bitball_act_quantize(&set, values) == 0, "boundary quantize");
    CHECK_CLOSE(set.scales[0], 0.5 / 127.0, 1e-15, "shell zero absmax");
    CHECK_CLOSE(set.scales[1], 2.0 / 127.0, 1e-15, "shell one absmax");
    CHECK_CLOSE(set.scales[2], 4.0 / 127.0, 1e-15, "shell two absmax");
    double recovered[10] = {0};
    CHECK(wubu_bitball_act_dequantize(&set, recovered) == 0,
          "boundary dequantize");
    CHECK_CLOSE(recovered[9], 2.0, 0.5 * set.scales[2] + 1e-12,
                "last shell dequant within rounding bound");
    wubu_bitball_act_free(&set);
    CHECK(wubu_bitball_act_init(&set, 10u, 4u, 3u) != 0,
          "unsupported act bits rejected");
    CHECK(wubu_bitball_act_init(&set, 0u, 4u, 8u) != 0,
          "zero activation count rejected");
}

static void test_gemv_with_quantized_activations(void)
{
    printf("[Test 32] Ternary LUT GEMV with per-shell quantized activations\n");
    WuBuBitBallCfg cfg = make_cfg(4u, 8u, WUBU_BITBALL_PACK_BASE3);
    double weights[32];
    fill_weights(weights, 32u, 0x808ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "act gemv matrix");
    double x[8];
    fill_x_batch(x, 8u, 0x809ULL);
    double y_exact[4] = {0};
    double y_int8[4] = {0};
    double y_int4[4] = {0};
    CHECK(wubu_bitball_gemv_lut(&matrix, x, y_exact) == 0, "exact gemv");
    CHECK(wubu_bitball_gemv_lut_act(&matrix, x, 8u, 8u, y_int8) == 0,
          "int8 act gemv");
    CHECK(wubu_bitball_gemv_lut_act(&matrix, x, 4u, 8u, y_int4) == 0,
          "int4 act gemv");
    double error_int8 = max_abs_difference(y_exact, y_int8, 4u);
    double error_int4 = max_abs_difference(y_exact, y_int4, 4u);
    CHECK(error_int8 < 0.05, "int8 act gemv error=%.6f", error_int8);
    CHECK(error_int4 < 0.75, "int4 act gemv error=%.6f", error_int4);
    CHECK(error_int8 <= error_int4 + 1e-12, "int8 tighter than int4");
    wubu_bitball_matrix_free(&matrix);
}

static void print_bench_metrics(const char *label,
                                const WuBuBitBallBenchReport *report)
{
    printf("METRIC %s_bits_per_weight=%.6f\n", label,
           report->bits_per_weight);
    printf("METRIC %s_packed_bytes=%zu\n", label, report->packed_bytes);
    printf("METRIC %s_scale_bytes=%zu\n", label, report->scale_bytes);
    printf("METRIC %s_compression_ratio=%.6f\n", label,
           report->compression_ratio);
    printf("METRIC %s_parity_max_abs=%.3e\n", label,
           report->parity_max_abs);
    printf("METRIC %s_shadow_max_abs=%.3e\n", label,
           report->shadow_max_abs);
    printf("METRIC %s_fp32_seconds=%.6f\n", label, report->fp32_seconds);
    printf("METRIC %s_lut_seconds=%.6f\n", label, report->lut_seconds);
    printf("METRIC %s_speedup=%.6f\n", label, report->speedup);
    printf("METRIC %s_vectors_per_second=%.6f\n", label,
           report->vectors_per_second);
}

static void test_compression_benchmark(void)
{
    printf("[Test 33] Base-3 compression and LUT speed benchmark\n");
    WuBuBitBallCfg cfg = make_cfg(24u, 60u, WUBU_BITBALL_PACK_BASE3);
    double weights[24u * 60u];
    fill_weights(weights, 24u * 60u, 0x909ULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "benchmark matrix");
    double x_batch[4u * 60u];
    fill_x_batch(x_batch, 4u * 60u, 0x90aULL);
    WuBuBitBallBenchReport report;
    CHECK(wubu_bitball_benchmark(&matrix, x_batch, 4u, 20u, &report) == 0,
          "benchmark succeeds");
    CHECK(report.fp32_bytes == 24u * 60u * sizeof(float), "fp32 byte count");
    CHECK(report.packed_bytes == 24u * 12u, "base3 packed byte count");
    CHECK(report.scale_bytes == 24u * sizeof(double), "base3 scale bytes");
    CHECK(report.two_bit_bytes == 24u * 15u, "two-bit reference bytes");
    CHECK_CLOSE(report.bits_per_weight, 1.6, 1e-12, "base3 bits per weight");
    CHECK_CLOSE(report.two_bit_bits_per_weight, 2.0, 1e-12,
                "two-bit bits per weight");
    CHECK_CLOSE(report.base3_bits_per_weight, 1.6, 1e-12,
                "base3 reference bits per weight");
    CHECK(report.compression_ratio > 10.0, "base3 compression ratio %.3f",
          report.compression_ratio);
    CHECK(report.two_bit_compression_ratio > 10.0,
          "two-bit compression ratio %.3f", report.two_bit_compression_ratio);
    CHECK(report.base3_compression_ratio > 10.0,
          "base3 computed compression ratio %.3f",
          report.base3_compression_ratio);
    CHECK(report.parity_max_abs < 1e-9, "benchmark parity %.3e",
          report.parity_max_abs);
    CHECK(report.shadow_max_abs >= 0.0 && isfinite(report.shadow_max_abs),
          "shadow error finite");
    CHECK(report.vectors == 4u * 20u, "benchmark vector count");
    CHECK(isfinite(report.fp32_seconds) && isfinite(report.lut_seconds),
          "benchmark timings finite");
    CHECK(report.vectors_per_second >= 0.0, "vectors/sec finite");
    print_bench_metrics("base3", &report);
    wubu_bitball_matrix_free(&matrix);
}

static void test_two_bit_benchmark(void)
{
    printf("[Test 34] Two-bit compression and LUT speed benchmark\n");
    WuBuBitBallCfg cfg = make_cfg(24u, 60u, WUBU_BITBALL_PACK_TWO_BIT);
    double weights[24u * 60u];
    fill_weights(weights, 24u * 60u, 0xa0aULL);
    WuBuBitBallMatrix matrix;
    CHECK(build_matrix(&matrix, &cfg, weights) == 0, "two-bit benchmark matrix");
    double x_batch[4u * 60u];
    fill_x_batch(x_batch, 4u * 60u, 0xa0bULL);
    WuBuBitBallBenchReport report;
    CHECK(wubu_bitball_benchmark(&matrix, x_batch, 4u, 20u, &report) == 0,
          "two-bit benchmark succeeds");
    CHECK(report.packed_bytes == 24u * 15u, "two-bit packed bytes");
    CHECK(report.two_bit_bits_per_weight == 2.0, "two-bit bits per weight");
    CHECK(report.compression_ratio > 10.0, "two-bit compression ratio %.3f",
          report.compression_ratio);
    CHECK(report.parity_max_abs < 1e-9, "two-bit benchmark parity %.3e",
          report.parity_max_abs);
    CHECK(report.vectors == 80u, "two-bit vector count");
    CHECK(report.vectors_per_second >= 0.0, "two-bit vectors/sec");
    print_bench_metrics("two_bit", &report);
    wubu_bitball_matrix_free(&matrix);
}

static void test_llm_layer_gemv_benchmark(void)
{
    printf("[Test 36] Realistic LLM layer ternary GEMV vs FP32 speed\n");
    const uint32_t dims[2] = {1024u, 2048u};
    const char *dim_labels[2] = {"1024", "2048"};
    const WuBuBitBallEncoding encodings[2] = {
        WUBU_BITBALL_PACK_BASE3,
        WUBU_BITBALL_PACK_TWO_BIT
    };
    const char *labels[2] = {"base3", "two_bit"};
    for (size_t shape = 0; shape < 2u; shape++) {
        const uint32_t rows = dims[shape];
        const uint32_t cols = dims[shape];
        size_t cells = (size_t)rows * (size_t)cols;
        double *weights = (double *)malloc(cells * sizeof(double));
        double *x_batch = (double *)malloc(4u * (size_t)cols *
                                           sizeof(double));
        CHECK(weights != NULL && x_batch != NULL,
              "llm %s benchmark allocation", dim_labels[shape]);
        if (!weights || !x_batch) {
            free(weights);
            free(x_batch);
            continue;
        }
        fill_weights(weights, cells, 0xc0cULL + shape);
        fill_x_batch(x_batch, 4u * (size_t)cols, 0xc0dULL + shape);
        for (size_t which = 0; which < 2u; which++) {
            WuBuBitBallCfg cfg = make_cfg(rows, cols, encodings[which]);
            WuBuBitBallMatrix matrix;
            CHECK(wubu_bitball_matrix_init(&matrix, &cfg) == 0,
                  "llm %s %s matrix init", dim_labels[shape], labels[which]);
            CHECK(wubu_bitball_matrix_quantize(&matrix, weights) == 0,
                  "llm %s %s matrix quantize", dim_labels[shape],
                  labels[which]);
            WuBuBitBallBenchReport report;
            uint32_t repeats = 12u;
#ifdef __SANITIZE_ADDRESS__
            repeats = 2u;
#endif
            CHECK(wubu_bitball_benchmark(&matrix, x_batch, 4u, repeats,
                                         &report) == 0,
                  "llm %s %s benchmark succeeds", dim_labels[shape],
                  labels[which]);
            double fp32_footprint = (double)cells * (double)sizeof(float);
            double packed_footprint = (double)report.packed_bytes +
                                      (double)report.scale_bytes;
            double fp32_compression = fp32_footprint / packed_footprint;
            printf("METRIC llm_%s_%s_speedup=%.6f\n", dim_labels[shape],
                   labels[which], report.speedup);
            printf("METRIC llm_%s_%s_fp32_seconds=%.6f\n", dim_labels[shape],
                   labels[which], report.fp32_seconds);
            printf("METRIC llm_%s_%s_lut_seconds=%.6f\n", dim_labels[shape],
                   labels[which], report.lut_seconds);
            printf("METRIC llm_%s_%s_parity_max_abs=%.3e\n",
                   dim_labels[shape], labels[which], report.parity_max_abs);
            printf("METRIC llm_%s_%s_fp32_parity_max_abs=%.3e\n",
                   dim_labels[shape], labels[which], report.shadow_max_abs);
            printf("METRIC llm_%s_%s_fp32_compression_ratio=%.6f\n",
                   dim_labels[shape], labels[which], fp32_compression);
            CHECK(report.parity_max_abs < 1e-12,
                  "llm %s %s double parity %.3e < 1e-12",
                  dim_labels[shape], labels[which], report.parity_max_abs);
            CHECK(report.shadow_max_abs < 1e-5,
                  "llm %s %s fp32 parity %.3e < 1e-5",
                  dim_labels[shape], labels[which], report.shadow_max_abs);
            CHECK(fp32_compression >= 15.0,
                  "llm %s %s fp32 compression %.3fx >= 15.0x",
                  dim_labels[shape], labels[which], fp32_compression);
            CHECK(report.vectors == 4u * repeats,
                  "llm %s %s vector count", dim_labels[shape],
                  labels[which]);
#ifndef __SANITIZE_ADDRESS__
            double required = rows >= 2048u ? 2.0 : 1.5;
            CHECK(report.speedup >= required,
                  "llm %s %s speedup %.3fx >= %.1fx", dim_labels[shape],
                  labels[which], report.speedup, required);
#endif
            wubu_bitball_matrix_free(&matrix);
        }
        free(weights);
        free(x_batch);
    }
}

static void test_invalid_inputs_and_determinism(void)
{
    printf("[Test 35] Invalid input rejection and deterministic quantization\n");
    WuBuBitBallCfg cfg = make_cfg(3u, 10u, WUBU_BITBALL_PACK_BASE3);
    double weights[30];
    fill_weights(weights, 30u, 0xb0bULL);
    WuBuBitBallMatrix first;
    WuBuBitBallMatrix second;
    CHECK(build_matrix(&first, &cfg, weights) == 0, "first matrix");
    CHECK(build_matrix(&second, &cfg, weights) == 0, "second matrix");
    CHECK(memcmp(first.packed, second.packed,
                 (size_t)first.rows * first.packed_row_bytes) == 0,
          "packed representation deterministic");
    CHECK(memcmp(first.scales, second.scales,
                 (size_t)first.rows * first.groups * sizeof(double)) == 0,
          "scale representation deterministic");

    CHECK(wubu_bitball_matrix_init(NULL, &cfg) != 0, "null matrix init");
    CHECK(wubu_bitball_matrix_init(&first, NULL) != 0, "null cfg init");
    WuBuBitBallCfg bad = cfg;
    bad.lut_trits = 0u;
    CHECK(wubu_bitball_matrix_init(&first, &bad) != 0, "bad lut init");
    CHECK(wubu_bitball_matrix_quantize(NULL, weights) != 0,
          "null quantize");
    double nonfinite[30];
    memcpy(nonfinite, weights, sizeof(nonfinite));
    nonfinite[7] = INFINITY;
    CHECK(wubu_bitball_matrix_quantize(&second, nonfinite) != 0,
          "non-finite weights rejected");
    CHECK(wubu_bitball_matrix_dequantize(&second, NULL) != 0,
          "null dequantize rejected");
    double x[10];
    fill_x_batch(x, 10u, 0xb0cULL);
    double y[3] = {0};
    CHECK(wubu_bitball_gemv_lut(NULL, x, y) != 0, "null matrix gemv rejected");
    CHECK(wubu_bitball_gemv_lut(&second, NULL, y) != 0,
          "null vector gemv rejected");
    double bad_x[10];
    memcpy(bad_x, x, sizeof(bad_x));
    bad_x[3] = NAN;
    CHECK(wubu_bitball_gemv_lut(&second, bad_x, y) != 0,
          "non-finite vector rejected");
    CHECK(wubu_bitball_gemm_lut(&second, x, 0u, y) != 0,
          "zero batch rejected");
    CHECK(wubu_bitball_ste_grad(NULL, x, y, weights, weights) != 0,
          "null ste grad rejected");

    uint8_t one[1] = {0};
    int8_t trits[4] = {1, 0, -1, 1};
    size_t written = 0;
    CHECK(wubu_bitball_pack_two_bit(trits, 4u, one, 0u, &written) != 0,
          "undersized pack buffer rejected");
    CHECK(wubu_bitball_pack_base3(trits, 4u, NULL, 1u, &written) != 0,
          "null pack buffer rejected");
    CHECK(wubu_bitball_unpack_two_bit(NULL, 4u, trits) != 0,
          "null unpack buffer rejected");

    wubu_bitball_matrix_free(&first);
    wubu_bitball_matrix_free(&second);
}

int main(void)
{
    printf("=== WuBu BitBall ternary hyperbolic quantization tests ===\n");
    test_config_defaults_and_validation();
    test_absmean_and_clip();
    test_ternarize_threshold();
    test_two_bit_pack_unpack();
    test_two_bit_edge_lengths();
    test_base3_pack_unpack();
    test_base3_exhaustive_codes();
    test_base3_edge_lengths();
    test_roundtrip_verify();
    test_matrix_init_and_quantize();
    test_matrix_shared_group_scales();
    test_matrix_dequantize();
    test_matrix_error_telemetry();
    test_scale_stats();
    test_lut_gemv_base3_exact();
    test_lut_gemv_two_bit_exact();
    test_lut_gemv_group_boundaries();
    test_gemm_lut_parity();
    test_gemv_lut_vs_shadow_error();
    test_ste_shadow_gradient_exact();
    test_ste_scale_gradient_fd();
    test_ste_warmup_schedule();
    test_qat_step_shadow_ball();
    test_qat_scale_update_and_clamp();
    test_qat_weight_decay();
    test_riemannian_retraction();
    test_conformal_factor();
    test_mixed_precision_plan();
    test_activation_int8();
    test_activation_int4();
    test_activation_shell_boundaries();
    test_gemv_with_quantized_activations();
    test_compression_benchmark();
    test_two_bit_benchmark();
    test_llm_layer_gemv_benchmark();
    test_invalid_inputs_and_determinism();
    printf("=== BitBall tests complete: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}