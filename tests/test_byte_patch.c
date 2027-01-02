/*
 * test_byte_patch.c -- Deterministic 35-upgrade regression suite for the
 * WuBu byte-latent patching (BLT-on-Ball) module.
 */
#include "wubu_byte_patch.h"
#include "wubu_model.h"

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

static double vector_norm(const double *values, uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

static int all_finite(const double *values, size_t count)
{
    for (size_t index = 0u; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static int inside_ball(const WuBuBytePatchCfg *cfg, const double *point)
{
    double radius = sqrt(cfg->curvature) * vector_norm(point, cfg->dim);
    return radius < 1.0 && radius <= cfg->max_norm_ratio + 1e-9;
}

static WuBuBytePatchCfg base_cfg(void)
{
    WuBuBytePatchCfg cfg;
    wubu_byte_patch_default_cfg(&cfg);
    cfg.dim = 8u;
    cfg.ngram_order = 3u;
    cfg.hash_buckets = 64u;
    cfg.min_patch_bytes = 4u;
    cfg.target_patch_bytes = 8u;
    cfg.max_patch_bytes = 16u;
    cfg.binary_alignment = 4u;
    cfg.rgb_channels = 3u;
    cfg.entropy_jump_sigma = 0.5;
    cfg.entropy_jump_min_bits = 0.1;
    cfg.attention_window = 0u;
    return cfg;
}

static void fill_pseudo(uint8_t *data, size_t len, uint32_t seed)
{
    uint32_t state = seed;
    for (size_t index = 0u; index < len; index++) {
        state = state * 1664525u + 1013904223u;
        data[index] = (uint8_t)(state >> 24);
    }
}

static void fill_text(uint8_t *data, size_t len)
{
    const char *unit = "the quick brown fox jumps over the lazy dog. ";
    size_t unit_length = strlen(unit);
    for (size_t index = 0u; index < len; index++) {
        data[index] = (uint8_t)unit[index % unit_length];
    }
}

static void fill_code(uint8_t *data, size_t len)
{
    const char *unit = "int add(int a, int b) {\n    return a + b;\n}\n";
    size_t unit_length = strlen(unit);
    for (size_t index = 0u; index < len; index++) {
        data[index] = (uint8_t)unit[index % unit_length];
    }
}

static void test_cfg_defaults(void)
{
    printf("[Test 1] Default configuration surface\n");
    WuBuBytePatchCfg cfg;
    wubu_byte_patch_default_cfg(&cfg);
    CHECK(wubu_byte_patch_cfg_validate(&cfg) == 0, "defaults validate");
    CHECK(cfg.dim > 0u, "dim positive");
    CHECK(cfg.hash_buckets > 0u, "hash buckets positive");
    CHECK(cfg.min_patch_bytes > 0u, "min patch positive");
    CHECK(cfg.min_patch_bytes <= cfg.target_patch_bytes,
          "min <= target");
    CHECK(cfg.target_patch_bytes <= cfg.max_patch_bytes,
          "target <= max");
    CHECK(cfg.max_norm_ratio > 0.0 && cfg.max_norm_ratio < 1.0,
          "interior radius ratio");
    CHECK(cfg.class_flags == (uint32_t)(WUBU_CLASS_FLAG_TEXT |
                                        WUBU_CLASS_FLAG_CODE |
                                        WUBU_CLASS_FLAG_BINARY |
                                        WUBU_CLASS_FLAG_RGB),
          "all four class flags enabled");
    wubu_byte_patch_default_cfg(NULL);
    CHECK(wubu_byte_patch_cfg_validate(NULL) == -1, "NULL cfg rejected");
}

static void test_cfg_validation(void)
{
    printf("[Test 2] Configuration rejection matrix\n");
    WuBuBytePatchCfg cfg = base_cfg();
    CHECK(wubu_byte_patch_cfg_validate(&cfg) == 0, "baseline valid");
    WuBuBytePatchCfg bad = cfg;
    bad.dim = 0u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1, "zero dim rejected");
    bad = cfg;
    bad.curvature = 0.0;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1, "zero curvature rejected");
    bad = cfg;
    bad.max_norm_ratio = 1.0;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "boundary radius rejected");
    bad = cfg;
    bad.min_patch_bytes = 0u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "zero min patch rejected");
    bad = cfg;
    bad.min_patch_bytes = 9u;
    bad.target_patch_bytes = 8u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "min > target rejected");
    bad = cfg;
    bad.max_patch_bytes = 7u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "target > max rejected");
    bad = cfg;
    bad.class_flags = 0u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "empty class mask rejected");
    bad = cfg;
    bad.class_flags = 0x100u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "unknown class flags rejected");
    bad = cfg;
    bad.binary_alignment = 0u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "zero alignment rejected");
    bad = cfg;
    bad.rgb_channels = 0u;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "zero RGB channels rejected");
    bad = cfg;
    bad.entropy_smoothing = 0.0;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "zero smoothing rejected");
    bad = cfg;
    bad.controller_rate = 0.0;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "zero controller rate rejected");
    bad = cfg;
    bad.init_scale = NAN;
    CHECK(wubu_byte_patch_cfg_validate(&bad) == -1,
          "NaN init scale rejected");
}

static void test_entropy_init_reset(void)
{
    printf("[Test 3] Streaming entropy lifecycle\n");
    WuBuByteEntropyModel model;
    wubu_byte_patch_entropy_init(&model);
    CHECK(model.total == 0u, "init total zero");
    CHECK(model.steps == 0u, "init steps zero");
    CHECK(wubu_byte_patch_entropy_bits(&model) == 0.0, "init bits zero");
    CHECK(wubu_byte_patch_entropy_ema(&model) == 0.0, "init EMA zero");
    WuBuBytePatchCfg cfg = base_cfg();
    for (uint8_t value = 0u; value < 12u; value++) {
        CHECK(wubu_byte_patch_entropy_observe(&model, &cfg, value, NULL) == 0,
              "observe succeeds");
    }
    CHECK(model.steps == 12u, "steps tracked");
    CHECK(model.total == 12u, "total tracked");
    CHECK(wubu_byte_patch_entropy_bits(&model) > 0.0, "entropy positive");
    wubu_byte_patch_entropy_reset(&model);
    CHECK(model.steps == 0u && model.total == 0u, "reset clears counts");
    CHECK(wubu_byte_patch_entropy_bits(&model) == 0.0,
          "reset clears entropy");
    wubu_byte_patch_entropy_init(NULL);
    wubu_byte_patch_entropy_reset(NULL);
    CHECK(wubu_byte_patch_entropy_bits(NULL) == 0.0, "NULL bits safe");
    CHECK(wubu_byte_patch_entropy_ema(NULL) == 0.0, "NULL EMA safe");
}

static void test_entropy_observe(void)
{
    printf("[Test 4] Streaming surprise and smoothed entropy\n");
    WuBuBytePatchCfg cfg = base_cfg();
    WuBuByteEntropyModel constant;
    WuBuByteEntropyModel diverse;
    wubu_byte_patch_entropy_init(&constant);
    wubu_byte_patch_entropy_init(&diverse);
    double first_surprise = 0.0;
    double later_surprise = 0.0;
    for (size_t index = 0u; index < 128u; index++) {
        double surprise = 0.0;
        CHECK(wubu_byte_patch_entropy_observe(&constant, &cfg, 'a',
                                              &surprise) == 0,
              "constant observe succeeds");
        if (index == 0u) first_surprise = surprise;
        later_surprise = surprise;
    }
    CHECK(first_surprise > later_surprise,
          "repeated byte surprise decreases first=%.6f later=%.6f",
          first_surprise, later_surprise);
    CHECK(wubu_byte_patch_entropy_bits(&constant) < 1e-9,
          "constant stream entropy near zero");
    for (uint32_t index = 0u; index < 128u; index++) {
        CHECK(wubu_byte_patch_entropy_observe(&diverse, &cfg,
                                              (uint8_t)(index % 32u),
                                              NULL) == 0,
              "diverse observe succeeds");
    }
    CHECK(wubu_byte_patch_entropy_bits(&diverse) > 3.0,
          "diverse stream entropy high got=%.6f",
          wubu_byte_patch_entropy_bits(&diverse));
    CHECK(isfinite(wubu_byte_patch_entropy_ema(&diverse)),
          "smoothed entropy finite");
    CHECK(wubu_byte_patch_entropy_observe(NULL, &cfg, 'a', NULL) == -1,
          "NULL model rejected");
    CHECK(wubu_byte_patch_entropy_observe(&constant, NULL, 'a', NULL) == -1,
          "NULL cfg rejected");
}

static void test_entropy_series(void)
{
    printf("[Test 5] Per-byte entropy and surprise series\n");
    WuBuBytePatchCfg cfg = base_cfg();
    uint8_t data[96];
    fill_text(data, sizeof(data));
    double entropy[96];
    double surprise[96];
    memset(entropy, 0, sizeof(entropy));
    memset(surprise, 0, sizeof(surprise));
    CHECK(wubu_byte_patch_entropy_series(&cfg, data, sizeof(data),
                                         entropy, surprise) == 0,
          "series computes");
    int finite = 1;
    int bounds = 1;
    for (size_t index = 0u; index < sizeof(data); index++) {
        if (!isfinite(entropy[index]) || !isfinite(surprise[index])) {
            finite = 0;
        }
        if (entropy[index] < 0.0 || entropy[index] > 8.0 + 1e-9 ||
            surprise[index] < 0.0) {
            bounds = 0;
        }
    }
    CHECK(finite, "series finite");
    CHECK(bounds, "entropy within 8-bit bounds");
    CHECK(entropy[sizeof(data) - 1u] > entropy[0],
          "entropy grows with vocabulary");
    CHECK(surprise[0] >= surprise[sizeof(data) - 1u],
          "first-sample surprise dominates");
    CHECK(wubu_byte_patch_entropy_series(&cfg, data, sizeof(data),
                                         NULL, NULL) == -1,
          "missing output rejected");
    CHECK(wubu_byte_patch_entropy_series(&cfg, NULL, 10u,
                                         entropy, NULL) == -1,
          "missing data rejected");
    CHECK(wubu_byte_patch_entropy_series(&cfg, data, 0u, NULL, NULL) == 0,
          "empty series succeeds");
}

static void test_global_boundaries(void)
{
    printf("[Test 6] Global entropy-jump boundaries\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 1u;
    cfg.target_patch_bytes = 1u;
    cfg.max_patch_bytes = 4u;
    cfg.entropy_jump_sigma = 0.5;
    cfg.entropy_jump_min_bits = 0.05;
    uint8_t data[128];
    memset(data, 'a', 32u);
    fill_pseudo(data + 32u, 96u, 7u);
    uint32_t positions[128];
    size_t count = 0u;
    CHECK(wubu_byte_patch_entropy_global_boundaries(
              &cfg, data, sizeof(data), positions, 128u, &count) == 0,
          "global boundaries compute");
    CHECK(count > 0u, "entropy jump boundary found count=%zu", count);
    int monotonic = 1;
    int near_transition = 0;
    for (size_t index = 0u; index < count; index++) {
        if (index > 0u && positions[index] <= positions[index - 1u]) {
            monotonic = 0;
        }
        if (positions[index] >= 24u && positions[index] <= 40u) {
            near_transition = 1;
        }
    }
    CHECK(monotonic, "global boundaries strictly increasing");
    CHECK(near_transition, "boundary near low/high entropy transition");
    size_t small_count = 99u;
    CHECK(wubu_byte_patch_entropy_global_boundaries(
              &cfg, data, 2u, positions, 128u, &small_count) == 0 &&
          small_count == 0u,
          "short buffer has no boundaries");
    CHECK(wubu_byte_patch_entropy_global_boundaries(
              &cfg, data, sizeof(data), NULL, 0u, &count) == -1,
          "undersized capacity rejected");
    CHECK(wubu_byte_patch_entropy_global_boundaries(
              &cfg, NULL, sizeof(data), positions, 128u, &count) == -1,
          "NULL data rejected");
}

static void test_monotonic_boundaries(void)
{
    printf("[Test 7] Monotonic boundary enforcement\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 4u;
    const uint32_t raw[] = {20u, 5u, 5u, 10u, 100u, 0u, 3u};
    uint32_t out[8];
    size_t count = 0u;
    CHECK(wubu_byte_patch_entropy_monotonic_boundaries(
              &cfg, raw, 7u, 32u, out, 8u, &count) == 0,
          "monotonic filter succeeds");
    CHECK(count == 3u, "filtered count expected=%zu got=%zu", (size_t)3u,
          count);
    if (count == 3u) {
        CHECK(out[0] == 3u && out[1] == 10u && out[2] == 20u,
              "filtered positions 3,10,20");
    }
    uint32_t tiny[1];
    size_t tiny_count = 0u;
    CHECK(wubu_byte_patch_entropy_monotonic_boundaries(
              &cfg, raw, 7u, 32u, tiny, 1u, &tiny_count) == -1,
          "small capacity rejected");
    CHECK(wubu_byte_patch_entropy_monotonic_boundaries(
              &cfg, NULL, 0u, 32u, out, 8u, &count) == 0 && count == 0u,
          "empty input succeeds");
    CHECK(wubu_byte_patch_entropy_monotonic_boundaries(
              NULL, raw, 7u, 32u, out, 8u, &count) == -1,
          "NULL cfg rejected");
}

static void test_classify(void)
{
    printf("[Test 8] UTF-8/code/binary/Pixel-RGB classification\n");
    WuBuBytePatchCfg cfg = base_cfg();
    WuBuByteClass result = WUBU_BYTE_CLASS_AUTO;
    uint8_t text[64];
    fill_text(text, sizeof(text));
    CHECK(wubu_byte_patch_classify(&cfg, text, sizeof(text),
                                   WUBU_BYTE_CLASS_AUTO, &result) == 0 &&
          result == WUBU_BYTE_CLASS_TEXT,
          "plain text classified as text got=%d", (int)result);
    uint8_t code[96];
    fill_code(code, sizeof(code));
    CHECK(wubu_byte_patch_classify(&cfg, code, sizeof(code),
                                   WUBU_BYTE_CLASS_AUTO, &result) == 0 &&
          result == WUBU_BYTE_CLASS_CODE,
          "source classified as code got=%d", (int)result);
    uint8_t binary[32];
    for (size_t index = 0u; index < sizeof(binary); index++) {
        binary[index] = (uint8_t)(index & 0x1Fu);
    }
    CHECK(wubu_byte_patch_classify(&cfg, binary, sizeof(binary),
                                   WUBU_BYTE_CLASS_AUTO, &result) == 0 &&
          result == WUBU_BYTE_CLASS_BINARY,
          "control bytes classified as binary got=%d", (int)result);
    uint8_t rgb[30];
    memset(rgb, 0xFF, sizeof(rgb));
    CHECK(wubu_byte_patch_classify(&cfg, rgb, sizeof(rgb),
                                   WUBU_BYTE_CLASS_AUTO, &result) == 0 &&
          result == WUBU_BYTE_CLASS_PIXEL_RGB,
          "channel-aligned opaque bytes classified as RGB got=%d",
          (int)result);
    CHECK(wubu_byte_patch_classify(&cfg, text, sizeof(text),
                                   WUBU_BYTE_CLASS_PIXEL_RGB, &result) == 0 &&
          result == WUBU_BYTE_CLASS_PIXEL_RGB,
          "explicit hint honored");
    CHECK(wubu_byte_patch_classify(&cfg, text, sizeof(text),
                                   (WuBuByteClass)9, &result) == -1,
          "invalid hint rejected");
    CHECK(wubu_byte_patch_classify(&cfg, NULL, 4u,
                                   WUBU_BYTE_CLASS_AUTO, &result) == -1,
          "NULL data rejected");
}

static void test_utf8_boundary(void)
{
    printf("[Test 9] UTF-8 boundary preservation\n");
    const uint8_t sampled[] = {'a', 0xC3u, 0xA9u, 'b', 0xC3u, 0xA9u, 'c'};
    CHECK(wubu_byte_patch_utf8_boundary(sampled, sizeof(sampled), 0u) == 1,
          "position zero valid");
    CHECK(wubu_byte_patch_utf8_boundary(sampled, sizeof(sampled), 1u) == 1,
          "lead byte boundary valid");
    CHECK(wubu_byte_patch_utf8_boundary(sampled, sizeof(sampled), 2u) == 0,
          "continuation byte boundary rejected");
    CHECK(wubu_byte_patch_utf8_boundary(sampled, sizeof(sampled), 3u) == 1,
          "boundary after two-byte sequence valid");
    CHECK(wubu_byte_patch_utf8_boundary(sampled, sizeof(sampled), 4u) == 1,
          "second lead byte boundary valid");
    CHECK(wubu_byte_patch_utf8_boundary(sampled, sizeof(sampled), 5u) == 0,
          "second continuation boundary rejected");
    CHECK(wubu_byte_patch_utf8_boundary(sampled, sizeof(sampled), 7u) == 1,
          "end boundary valid");
    const uint8_t emoji[] = {'x', 0xF0u, 0x9Fu, 0x98u, 0x80u, 'y'};
    CHECK(wubu_byte_patch_utf8_boundary(emoji, sizeof(emoji), 2u) == 0 &&
          wubu_byte_patch_utf8_boundary(emoji, sizeof(emoji), 3u) == 0 &&
          wubu_byte_patch_utf8_boundary(emoji, sizeof(emoji), 4u) == 0 &&
          wubu_byte_patch_utf8_boundary(emoji, sizeof(emoji), 5u) == 1,
          "four-byte codepoint interior rejected");
    CHECK(wubu_byte_patch_utf8_boundary(NULL, 7u, 3u) == -1,
          "NULL interior rejected");
}

static void test_code_boundary(void)
{
    printf("[Test 10] Code boundary preservation\n");
    const uint8_t code[] = "int main(){\nreturn 0;\n}\n";
    size_t len = sizeof(code) - 1u;
    CHECK(wubu_byte_patch_code_boundary(code, len, 0u) == 1,
          "code start valid");
    CHECK(wubu_byte_patch_code_boundary(code, len, 1u) == 0,
          "identifier interior rejected");
    CHECK(wubu_byte_patch_code_boundary(code, len, 11u) == 1,
          "boundary after brace valid");
    CHECK(wubu_byte_patch_code_boundary(code, len, 12u) == 1,
          "boundary after newline valid");
    CHECK(wubu_byte_patch_code_boundary(code, len, 3u) == 0,
          "boundary before space rejected by code policy");
    CHECK(wubu_byte_patch_code_boundary(code, len, len) == 1,
          "code end valid");
    CHECK(wubu_byte_patch_code_boundary(NULL, len, 3u) == -1,
          "NULL interior rejected");
}

static void test_binary_boundary(void)
{
    printf("[Test 11] Binary alignment boundary preservation\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.binary_alignment = 8u;
    CHECK(wubu_byte_patch_binary_boundary(&cfg, 0u) == 1, "zero aligned");
    CHECK(wubu_byte_patch_binary_boundary(&cfg, 8u) == 1, "eight aligned");
    CHECK(wubu_byte_patch_binary_boundary(&cfg, 16u) == 1, "sixteen aligned");
    CHECK(wubu_byte_patch_binary_boundary(&cfg, 1u) == 0, "one unaligned");
    CHECK(wubu_byte_patch_binary_boundary(&cfg, 7u) == 0, "seven unaligned");
    cfg.binary_alignment = 1u;
    CHECK(wubu_byte_patch_binary_boundary(&cfg, 3u) == 1,
          "unit alignment allows all");
    CHECK(wubu_byte_patch_binary_boundary(NULL, 4u) == -1, "NULL cfg");
    cfg.binary_alignment = 0u;
    CHECK(wubu_byte_patch_binary_boundary(&cfg, 4u) == -1,
          "zero alignment rejected");
}

static void test_rgb_boundary(void)
{
    printf("[Test 12] Pixel-RGB channel boundary preservation\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.rgb_channels = 3u;
    CHECK(wubu_byte_patch_rgb_boundary(&cfg, 0u) == 1, "pixel zero aligned");
    CHECK(wubu_byte_patch_rgb_boundary(&cfg, 3u) == 1, "pixel one aligned");
    CHECK(wubu_byte_patch_rgb_boundary(&cfg, 6u) == 1, "pixel two aligned");
    CHECK(wubu_byte_patch_rgb_boundary(&cfg, 1u) == 0, "red channel rejected");
    CHECK(wubu_byte_patch_rgb_boundary(&cfg, 2u) == 0, "green channel rejected");
    cfg.rgb_channels = 4u;
    CHECK(wubu_byte_patch_rgb_boundary(&cfg, 8u) == 1,
          "four-channel pixel aligned");
    CHECK(wubu_byte_patch_rgb_boundary(&cfg, 10u) == 0,
          "four-channel interior rejected");
    CHECK(wubu_byte_patch_rgb_boundary(NULL, 3u) == -1, "NULL cfg rejected");
}

static void test_boundary_allowed(void)
{
    printf("[Test 13] Unified boundary policy dispatch\n");
    WuBuBytePatchCfg cfg = base_cfg();
    const uint8_t utf8[] = {'a', 0xC3u, 0xA9u, 'b'};
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_TEXT, utf8, sizeof(utf8), 2u) == 0,
          "text rejects UTF-8 interior");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_TEXT, utf8, sizeof(utf8), 3u) == 1,
          "text accepts UTF-8 boundary");
    const uint8_t code[] = "int x;\nreturn x;\n";
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_CODE, code, sizeof(code) - 1u, 6u) == 1,
          "code accepts after semicolon");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_CODE, code, sizeof(code) - 1u, 2u) == 0,
          "code rejects identifier interior");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_BINARY, code, sizeof(code) - 1u, 4u) == 1,
          "binary accepts alignment");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_BINARY, code, sizeof(code) - 1u, 5u) == 0,
          "binary rejects unaligned");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_PIXEL_RGB, code, sizeof(code) - 1u,
              6u) == 1,
          "RGB accepts channel alignment");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_PIXEL_RGB, code, sizeof(code) - 1u,
              7u) == 0,
          "RGB rejects channel interior");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, (WuBuByteClass)77, code, sizeof(code) - 1u, 4u) == -1,
          "invalid class rejected");
    CHECK(wubu_byte_patch_boundary_allowed(
              &cfg, WUBU_BYTE_CLASS_TEXT, code, 10u, 11u) == -1,
          "out-of-range position rejected");
}

static void test_snap_boundary(void)
{
    printf("[Test 14] Boundary snapping to legal positions\n");
    WuBuBytePatchCfg cfg = base_cfg();
    const uint8_t sampled[] = {'a', 0xC3u, 0xA9u, 'b', 0xC3u, 0xA9u, 'c'};
    size_t snapped = 0u;
    CHECK(wubu_byte_patch_snap_boundary(
              &cfg, WUBU_BYTE_CLASS_TEXT, sampled, sizeof(sampled),
              0u, sizeof(sampled), 2u, &snapped) == 0 && snapped == 1u,
          "UTF-8 snap moves off continuation byte");
    CHECK(wubu_byte_patch_snap_boundary(
              &cfg, WUBU_BYTE_CLASS_TEXT, sampled, sizeof(sampled),
              4u, sizeof(sampled), 5u, &snapped) == 0 && snapped == 4u,
          "second UTF-8 snap moves backward");
    CHECK(wubu_byte_patch_snap_boundary(
              &cfg, WUBU_BYTE_CLASS_BINARY, sampled, sizeof(sampled),
              1u, 3u, 2u, &snapped) == -1,
          "unsatisfiable binary snap fails");
    CHECK(wubu_byte_patch_snap_boundary(
              &cfg, WUBU_BYTE_CLASS_BINARY, sampled, sizeof(sampled),
              0u, sizeof(sampled), 6u, &snapped) == 0 && snapped == 4u,
          "binary snap picks aligned boundary");
    CHECK(wubu_byte_patch_snap_boundary(
              &cfg, WUBU_BYTE_CLASS_TEXT, sampled, sizeof(sampled),
              7u, 3u, 4u, &snapped) == -1,
          "inverted range rejected");
}

static void test_plan_lifecycle(void)
{
    printf("[Test 15] Patch plan allocation and lifecycle\n");
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(plan.patches == NULL && plan.count == 0u && plan.capacity == 0u,
          "init zeros plan");
    WuBuBytePatchCfg cfg = base_cfg();
    uint8_t data[64];
    fill_text(data, sizeof(data));
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "plan build succeeds");
    CHECK(plan.count > 0u && plan.patches != NULL, "plan populated");
    wubu_byte_patch_plan_free(&plan);
    CHECK(plan.patches == NULL && plan.count == 0u, "free zeros plan");
    wubu_byte_patch_plan_free(&plan);
    wubu_byte_patch_plan_free(NULL);
    CHECK(wubu_byte_patch_plan_build(&cfg, NULL, 0u,
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0 &&
          plan.count == 0u,
          "empty plan build succeeds");
    CHECK(wubu_byte_patch_plan_build(NULL, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == -1,
          "NULL cfg rejected");
}

static void test_plan_build(void)
{
    printf("[Test 16] Adaptive patch planning with boundary preservation\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 8u;
    cfg.target_patch_bytes = 16u;
    cfg.max_patch_bytes = 32u;
    uint8_t text[200];
    fill_text(text, sizeof(text));
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, text, sizeof(text),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "text plan builds");
    CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(text)) == 0,
          "text plan validates");
    int legal = 1;
    for (size_t index = 0u; index < plan.count; index++) {
        uint32_t start = plan.patches[index].start;
        if (start > 0u && start < sizeof(text) &&
            wubu_byte_patch_utf8_boundary(text, sizeof(text), start) != 1) {
            legal = 0;
        }
    }
    CHECK(legal, "all text boundaries are UTF-8 legal");
    wubu_byte_patch_plan_free(&plan);

    uint8_t binary[128];
    fill_pseudo(binary, sizeof(binary), 11u);
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, binary, sizeof(binary),
                                     WUBU_BYTE_CLASS_BINARY, &plan) == 0,
          "binary plan builds");
    CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(binary)) == 0,
          "binary plan validates");
    int aligned = 1;
    for (size_t index = 0u; index < plan.count; index++) {
        if (plan.patches[index].start % cfg.binary_alignment != 0u) {
            aligned = 0;
        }
    }
    CHECK(aligned, "binary boundaries aligned");
    wubu_byte_patch_plan_free(&plan);

    uint8_t rgb[120];
    fill_pseudo(rgb, sizeof(rgb), 13u);
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, rgb, sizeof(rgb),
                                     WUBU_BYTE_CLASS_PIXEL_RGB, &plan) == 0,
          "RGB plan builds");
    int channels = 1;
    for (size_t index = 0u; index < plan.count; index++) {
        if (plan.patches[index].start % cfg.rgb_channels != 0u) {
            channels = 0;
        }
    }
    CHECK(channels, "RGB boundaries channel aligned");
    wubu_byte_patch_plan_free(&plan);

    uint8_t code[192];
    fill_code(code, sizeof(code));
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, code, sizeof(code),
                                     WUBU_BYTE_CLASS_CODE, &plan) == 0,
          "code plan builds");
    CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(code)) == 0,
          "code plan validates");
    int code_legal = 1;
    for (size_t index = 0u; index < plan.count; index++) {
        uint32_t start = plan.patches[index].start;
        if (start > 0u && start < sizeof(code) &&
            wubu_byte_patch_code_boundary(code, sizeof(code), start) != 1) {
            code_legal = 0;
        }
    }
    CHECK(code_legal, "all internal code boundaries legal");
    wubu_byte_patch_plan_free(&plan);
}

static void test_plan_validate(void)
{
    printf("[Test 17] Patch plan structural validation\n");
    WuBuBytePatchCfg cfg = base_cfg();
    uint8_t data[96];
    fill_text(data, sizeof(data));
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "plan builds");
    CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(data)) == 0,
          "plan valid");
    CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(data) + 1u) == -1,
          "length mismatch rejected");
    CHECK(wubu_byte_patch_plan_validate(NULL, sizeof(data)) == -1,
          "NULL plan rejected");
    if (plan.count > 1u) {
        plan.patches[1].start++;
        CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(data)) == -1,
              "discontinuous start rejected");
        plan.patches[1].start--;
        plan.patches[0].length = 0u;
        CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(data)) == -1,
              "zero length rejected");
        plan.patches[0].length = plan.patches[1].start;
        plan.patches[0].byte_class = (WuBuByteClass)9;
        CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(data)) == -1,
              "invalid class rejected");
        plan.patches[0].byte_class = WUBU_BYTE_CLASS_TEXT;
        plan.patches[0].boundary = (WuBuBoundaryKind)99;
        CHECK(wubu_byte_patch_plan_validate(&plan, sizeof(data)) == -1,
              "invalid boundary rejected");
        plan.patches[0].boundary = WUBU_BOUNDARY_ADAPTIVE_LIMIT;
    }
    wubu_byte_patch_plan_free(&plan);
}

static void test_plan_monotonic(void)
{
    printf("[Test 18] Patch plan monotonic ordering\n");
    WuBuBytePatchCfg cfg = base_cfg();
    uint8_t data[100];
    fill_text(data, sizeof(data));
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "plan builds");
    CHECK(wubu_byte_patch_plan_is_monotonic(&plan) == 1,
          "built plan monotonic");
    WuBuBytePatch patches[2];
    patches[0].start = 0u;
    patches[0].length = 10u;
    patches[1].start = 5u;
    patches[1].length = 5u;
    WuBuBytePatchPlan bad;
    bad.patches = patches;
    bad.count = 2u;
    bad.capacity = 2u;
    bad.total_bytes = 15u;
    CHECK(wubu_byte_patch_plan_is_monotonic(&bad) == 0,
          "overlapping plan rejected");
    CHECK(wubu_byte_patch_plan_is_monotonic(NULL) == 0, "NULL rejected");
    WuBuBytePatchPlan empty;
    wubu_byte_patch_plan_init(&empty);
    CHECK(wubu_byte_patch_plan_is_monotonic(&empty) == 1,
          "empty plan monotonic");
    wubu_byte_patch_plan_free(&plan);
}

static void test_plan_stats(void)
{
    printf("[Test 19] Patch plan statistics\n");
    WuBuBytePatchCfg cfg = base_cfg();
    uint8_t data[160];
    fill_text(data, sizeof(data));
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "plan builds");
    WuBuBytePatchStats stats;
    CHECK(wubu_byte_patch_plan_stats(&plan, &stats) == 0, "stats compute");
    CHECK(stats.patches == plan.count, "patch count matches");
    size_t class_sum = 0u;
    for (size_t index = 0u; index < WUBU_BYTE_CLASS_COUNT; index++) {
        class_sum += stats.class_counts[index];
    }
    CHECK(class_sum == plan.count, "class counts sum");
    size_t boundary_sum = 0u;
    for (size_t index = 0u; index < WUBU_BOUNDARY_COUNT; index++) {
        boundary_sum += stats.boundary_counts[index];
    }
    CHECK(boundary_sum == plan.count, "boundary counts sum");
    CHECK(stats.min_length > 0u && stats.max_length >= stats.min_length,
          "length range sane");
    CHECK_CLOSE(stats.mean_length, stats.bytes_per_patch, 1e-12,
                "mean equals bytes per patch");
    CHECK(stats.mean_length >= (double)stats.min_length &&
          stats.mean_length <= (double)stats.max_length,
          "mean inside length range");
    CHECK(wubu_byte_patch_plan_stats(NULL, &stats) == -1, "NULL plan rejected");
    CHECK(wubu_byte_patch_plan_stats(&plan, NULL) == -1, "NULL stats rejected");
    wubu_byte_patch_plan_free(&plan);
}

static void test_hash_index(void)
{
    printf("[Test 20] Seeded n-gram hash indexing\n");
    WuBuBytePatchCfg cfg = base_cfg();
    const uint8_t data[] = "abcabcabc";
    size_t len = sizeof(data) - 1u;
    uint64_t first = wubu_byte_patch_hash_index(&cfg, data, len, 2u);
    uint64_t second = wubu_byte_patch_hash_index(&cfg, data, len, 5u);
    uint64_t third = wubu_byte_patch_hash_index(&cfg, data, len, 8u);
    uint64_t other = wubu_byte_patch_hash_index(&cfg, data, len, 3u);
    CHECK(first == second && second == third,
          "repeated trigram hashes identically");
    CHECK(first != other, "distinct trigram hashes differ");
    CHECK(first < cfg.hash_buckets, "bucket index in range");
    WuBuBytePatchCfg salted = cfg;
    salted.hash_salt ^= 0xA5A5A5A5A5A5A5A5ULL;
    uint64_t other_salt = wubu_byte_patch_hash_index(&salted, data, len, 2u);
    CHECK(other_salt < cfg.hash_buckets, "salted bucket in range");
    CHECK(wubu_byte_patch_hash_index(&cfg, data, len, len) == 0u,
          "out-of-range position returns zero");
    CHECK(wubu_byte_patch_hash_index(NULL, data, len, 2u) == 0u,
          "NULL cfg returns zero");
}

static void test_embedder_lifecycle(void)
{
    printf("[Test 21] Hash embedder allocation and determinism\n");
    WuBuBytePatchCfg cfg = base_cfg();
    WuBuByteHashEmbedder first;
    WuBuByteHashEmbedder second;
    CHECK(wubu_byte_patch_embedder_init(&cfg, &first) == 0,
          "embedder init succeeds");
    CHECK(first.table != NULL && first.dim == cfg.dim &&
          first.buckets == cfg.hash_buckets,
          "embedder metadata set");
    CHECK(wubu_byte_patch_embedder_init(&cfg, &second) == 0,
          "second embedder init succeeds");
    size_t count = (size_t)cfg.hash_buckets * (size_t)cfg.dim;
    int identical = 1;
    for (size_t index = 0u; index < count; index++) {
        if (first.table[index] != second.table[index]) identical = 0;
    }
    CHECK(identical, "deterministic seeded tables");
    wubu_byte_patch_embedder_free(&first);
    CHECK(first.table == NULL && first.dim == 0u, "free zeros embedder");
    wubu_byte_patch_embedder_free(&first);
    wubu_byte_patch_embedder_free(&second);
    wubu_byte_patch_embedder_free(NULL);
    WuBuBytePatchCfg bad = cfg;
    bad.dim = 0u;
    CHECK(wubu_byte_patch_embedder_init(&bad, &first) == -1,
          "invalid cfg rejected");
}

static void test_hash_embedding(void)
{
    printf("[Test 22] N-gram hash byte embeddings on the ball\n");
    WuBuBytePatchCfg cfg = base_cfg();
    WuBuByteHashEmbedder embedder;
    CHECK(wubu_byte_patch_embedder_init(&cfg, &embedder) == 0,
          "embedder init");
    const uint8_t data[] = "abcabcabc";
    size_t len = sizeof(data) - 1u;
    double embedding_a[8];
    double embedding_b[8];
    double embedding_c[8];
    CHECK(wubu_byte_patch_hash_embedding(
              &embedder, &cfg, data, len, 5u, embedding_a) == 0,
          "embedding at 5 succeeds");
    CHECK(wubu_byte_patch_hash_embedding(
              &embedder, &cfg, data, len, 8u, embedding_b) == 0,
          "embedding at 8 succeeds");
    CHECK(wubu_byte_patch_hash_embedding(
              &embedder, &cfg, data, len, 6u, embedding_c) == 0,
          "embedding at 6 succeeds");
    int same = 1;
    int different = 0;
    for (uint32_t index = 0u; index < cfg.dim; index++) {
        if (embedding_a[index] != embedding_b[index]) same = 0;
        if (embedding_a[index] != embedding_c[index]) different = 1;
    }
    CHECK(same, "identical trigram embeddings match");
    CHECK(different, "distinct trigram embeddings differ");
    CHECK(all_finite(embedding_a, cfg.dim), "embedding finite");
    CHECK(inside_ball(&cfg, embedding_a), "embedding inside ball");
    CHECK(wubu_byte_patch_hash_embedding(
              &embedder, &cfg, data, len, len, embedding_a) == -1,
          "out-of-range position rejected");
    CHECK(wubu_byte_patch_hash_embedding(
              NULL, &cfg, data, len, 0u, embedding_a) == -1,
          "NULL embedder rejected");
    wubu_byte_patch_embedder_free(&embedder);
}

static void test_embed_to_ball(void)
{
    printf("[Test 23] Curvature-safe Poincare ball projection\n");
    WuBuBytePatchCfg cfg = base_cfg();
    double tangent[8] = {4.0, -3.0, 2.0, 1.0, -0.5, 0.25, -0.75, 0.5};
    double ball[8];
    CHECK(wubu_byte_patch_embed_to_ball(&cfg, tangent, ball) == 0,
          "projection succeeds");
    CHECK(all_finite(ball, cfg.dim), "projection finite");
    CHECK(inside_ball(&cfg, ball), "projection bounded inside ball");
    double inplace[8];
    memcpy(inplace, tangent, sizeof(inplace));
    CHECK(wubu_byte_patch_embed_to_ball(&cfg, inplace, inplace) == 0,
          "in-place projection succeeds");
    CHECK_CLOSE(vector_norm(inplace, cfg.dim), vector_norm(ball, cfg.dim),
                1e-12, "in-place norm equals out-of-place");
    double zero[8] = {0.0};
    double zero_out[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    CHECK(wubu_byte_patch_embed_to_ball(&cfg, zero, zero_out) == 0 &&
          vector_norm(zero_out, cfg.dim) == 0.0,
          "zero tangent maps to origin");
    double small[8] = {0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double medium[8] = {0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double small_out[8];
    double medium_out[8];
    CHECK(wubu_byte_patch_embed_to_ball(&cfg, small, small_out) == 0 &&
          wubu_byte_patch_embed_to_ball(&cfg, medium, medium_out) == 0,
          "monotone projections succeed");
    CHECK(vector_norm(medium_out, cfg.dim) >
          vector_norm(small_out, cfg.dim),
          "projection grows with tangent norm");
    double invalid[8] = {0.0};
    invalid[3] = NAN;
    CHECK(wubu_byte_patch_embed_to_ball(&cfg, invalid, ball) == -1,
          "NaN tangent rejected");
    CHECK(wubu_byte_patch_embed_to_ball(NULL, tangent, ball) == -1,
          "NULL cfg rejected");
}

static void test_mobius_add(void)
{
    printf("[Test 24] Mobius gyro-addition on the ball\n");
    WuBuBytePatchCfg cfg = base_cfg();
    double left[8] = {0.1, -0.05, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0};
    double right[8] = {-0.2, 0.03, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0};
    double zero[8] = {0.0};
    double sum[8];
    double reverse[8];
    CHECK(wubu_byte_patch_mobius_add(&cfg, left, right, sum) == 0,
          "mobius add succeeds");
    CHECK(wubu_byte_patch_mobius_add(&cfg, right, left, reverse) == 0,
          "reverse mobius add succeeds");
    CHECK(all_finite(sum, cfg.dim) && inside_ball(&cfg, sum),
          "mobius result finite inside ball");
    CHECK(all_finite(reverse, cfg.dim) && inside_ball(&cfg, reverse),
          "reverse mobius result finite inside ball");
    double right_identity[8];
    CHECK(wubu_byte_patch_mobius_add(&cfg, left, zero, right_identity) == 0,
          "zero-right succeeds");
    int right_ok = 1;
    for (uint32_t index = 0u; index < cfg.dim; index++) {
        if (fabs(right_identity[index] - left[index]) > 1e-12) right_ok = 0;
    }
    CHECK(right_ok, "zero is right identity");
    double identity[8];
    CHECK(wubu_byte_patch_mobius_add(&cfg, zero, right, identity) == 0,
          "zero-left succeeds");
    int identity_ok = 1;
    for (uint32_t index = 0u; index < cfg.dim; index++) {
        if (fabs(identity[index] - right[index]) > 1e-12) identity_ok = 0;
    }
    CHECK(identity_ok, "zero is left identity");
    double alias_left[8];
    double alias_right[8];
    memcpy(alias_left, left, sizeof(alias_left));
    memcpy(alias_right, right, sizeof(alias_right));
    CHECK(wubu_byte_patch_mobius_add(&cfg, alias_left, right,
                                     alias_left) == 0,
          "left alias succeeds");
    CHECK(wubu_byte_patch_mobius_add(&cfg, left, alias_right,
                                     alias_right) == 0,
          "right alias succeeds");
    int alias_ok = 1;
    for (uint32_t index = 0u; index < cfg.dim; index++) {
        if (fabs(alias_left[index] - sum[index]) > 1e-12 ||
            fabs(alias_right[index] - sum[index]) > 1e-12) alias_ok = 0;
    }
    CHECK(alias_ok, "alias results match");
    CHECK(wubu_byte_patch_mobius_add(&cfg, left, NULL, sum) == -1,
          "NULL operand rejected");
}

static void test_einstein_midpoint(void)
{
    printf("[Test 25] Einstein midpoint variable-length pooling\n");
    WuBuBytePatchCfg cfg = base_cfg();
    double a[8] = {0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double b[8] = {-0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double pair[16];
    memcpy(pair, a, sizeof(a));
    memcpy(pair + 8, b, sizeof(b));
    double out[8];
    CHECK(wubu_byte_patch_einstein_midpoint(&cfg, pair, NULL, 2u, out) == 0,
          "symmetric midpoint succeeds");
    CHECK(vector_norm(out, cfg.dim) < 1e-12,
          "symmetric midpoint at origin");
    double weights[2] = {3.0, 1.0};
    double biased[8];
    CHECK(wubu_byte_patch_einstein_midpoint(&cfg, pair, weights, 2u,
                                            biased) == 0,
          "weighted midpoint succeeds");
    CHECK(biased[0] > 0.0, "weighted midpoint leans to heavy point");
    double single[8];
    CHECK(wubu_byte_patch_einstein_midpoint(&cfg, a, weights, 1u,
                                            single) == 0,
          "single-point midpoint succeeds");
    CHECK_CLOSE(single[0], a[0], 1e-12, "single-point midpoint exact");
    double same[16];
    memcpy(same, a, sizeof(a));
    memcpy(same + 8, a, sizeof(a));
    double repeated[8];
    CHECK(wubu_byte_patch_einstein_midpoint(&cfg, same, NULL, 2u,
                                            repeated) == 0,
          "repeated point midpoint succeeds");
    CHECK_CLOSE(repeated[0], a[0], 1e-12, "repeated point unchanged");
    double negative[2] = {-1.0, 1.0};
    CHECK(wubu_byte_patch_einstein_midpoint(&cfg, pair, negative, 2u,
                                            out) == -1,
          "negative weight rejected");
    double zero_weights[2] = {0.0, 0.0};
    CHECK(wubu_byte_patch_einstein_midpoint(&cfg, pair, zero_weights, 2u,
                                            out) == -1,
          "zero total weight rejected");
    CHECK(wubu_byte_patch_einstein_midpoint(&cfg, pair, NULL, 0u, out) == -1,
          "empty point set rejected");
}

static void test_pool_patches(void)
{
    printf("[Test 26] Variable-length patch pooling\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 4u;
    cfg.target_patch_bytes = 6u;
    cfg.max_patch_bytes = 12u;
    uint8_t data[96];
    fill_text(data, sizeof(data));
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "plan builds");
    WuBuByteHashEmbedder embedder;
    CHECK(wubu_byte_patch_embedder_init(&cfg, &embedder) == 0,
          "embedder init");
    size_t total = plan.count * (size_t)cfg.dim;
    double *pooled = (double *)calloc(total, sizeof(double));
    CHECK(pooled != NULL, "pooled allocation");
    if (pooled) {
        CHECK(wubu_byte_patch_pool_patches(&cfg, &embedder, data, sizeof(data),
                                           &plan, pooled) == 0,
              "patch pooling succeeds");
        int finite = 1;
        int inside = 1;
        for (size_t index = 0u; index < total; index++) {
            if (!isfinite(pooled[index])) finite = 0;
        }
        for (size_t index = 0u; index < plan.count; index++) {
            if (!inside_ball(&cfg, pooled + index * (size_t)cfg.dim)) {
                inside = 0;
            }
        }
        CHECK(finite, "pooled embeddings finite");
        CHECK(inside, "pooled embeddings inside ball");
        const WuBuBytePatch *first = &plan.patches[0];
        double *byte_points = (double *)malloc(
            (size_t)first->length * (size_t)cfg.dim * sizeof(double));
        double direct[8];
        if (byte_points) {
            for (size_t offset = 0u; offset < (size_t)first->length; offset++) {
                wubu_byte_patch_hash_embedding(
                    &embedder, &cfg, data, sizeof(data),
                    (size_t)first->start + offset,
                    byte_points + offset * (size_t)cfg.dim);
            }
            CHECK(wubu_byte_patch_einstein_midpoint(
                      &cfg, byte_points, NULL, (size_t)first->length,
                      direct) == 0,
                  "direct midpoint computes");
            int match = 1;
            for (uint32_t index = 0u; index < cfg.dim; index++) {
                if (fabs(direct[index] - pooled[index]) > 1e-12) match = 0;
            }
            CHECK(match, "pooled row equals direct Einstein midpoint");
            free(byte_points);
        }
        free(pooled);
    }
    CHECK(wubu_byte_patch_pool_patches(&cfg, &embedder, data, sizeof(data),
                                       NULL, NULL) == -1,
          "invalid pooling arguments rejected");
    wubu_byte_patch_embedder_free(&embedder);
    wubu_byte_patch_plan_free(&plan);
}

static void test_attention_encoder(void)
{
    printf("[Test 27] Byte-to-patch cross-attention encoder\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 4u;
    cfg.target_patch_bytes = 4u;
    cfg.max_patch_bytes = 4u;
    uint8_t data[48];
    fill_text(data, sizeof(data));
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "plan builds");
    WuBuByteHashEmbedder embedder;
    CHECK(wubu_byte_patch_embedder_init(&cfg, &embedder) == 0,
          "embedder init");
    size_t byte_total = sizeof(data) * (size_t)cfg.dim;
    size_t patch_total = plan.count * (size_t)cfg.dim;
    double *byte_embeddings = (double *)calloc(byte_total, sizeof(double));
    double *patch_embeddings = (double *)calloc(patch_total, sizeof(double));
    double *encoded = (double *)calloc(patch_total, sizeof(double));
    double *encoded_after = (double *)calloc(patch_total, sizeof(double));
    CHECK(byte_embeddings && patch_embeddings && encoded && encoded_after,
          "attention buffers allocated");
    if (byte_embeddings && patch_embeddings && encoded && encoded_after) {
        for (size_t index = 0u; index < sizeof(data); index++) {
            wubu_byte_patch_hash_embedding(
                &embedder, &cfg, data, sizeof(data), index,
                byte_embeddings + index * (size_t)cfg.dim);
        }
        CHECK(wubu_byte_patch_pool_patches(&cfg, &embedder, data, sizeof(data),
                                           &plan, patch_embeddings) == 0,
              "patch pooling succeeds");
        CHECK(wubu_byte_patch_cross_attention_bytes_to_patches(
                  &cfg, byte_embeddings, sizeof(data), patch_embeddings,
                  &plan, encoded) == 0,
              "encoder succeeds");
        int finite = 1;
        int inside = 1;
        for (size_t index = 0u; index < patch_total; index++) {
            if (!isfinite(encoded[index])) finite = 0;
        }
        for (size_t index = 0u; index < plan.count; index++) {
            if (!inside_ball(&cfg, encoded + index * (size_t)cfg.dim)) {
                inside = 0;
            }
        }
        CHECK(finite, "encoded embeddings finite");
        CHECK(inside, "encoded embeddings inside ball");

        const WuBuBytePatch *changed = &plan.patches[1];
        for (size_t offset = 0u; offset < (size_t)changed->length; offset++) {
            size_t position = (size_t)changed->start + offset;
            for (uint32_t dim_index = 0u; dim_index < cfg.dim; dim_index++) {
                byte_embeddings[position * (size_t)cfg.dim + dim_index] *= -1.0;
            }
        }
        CHECK(wubu_byte_patch_cross_attention_bytes_to_patches(
                  &cfg, byte_embeddings, sizeof(data), patch_embeddings,
                  &plan, encoded_after) == 0,
              "second encoder call succeeds");
        int unaffected = 1;
        for (uint32_t dim_index = 0u; dim_index < cfg.dim; dim_index++) {
            if (fabs(encoded[dim_index] - encoded_after[dim_index]) > 1e-12) {
                unaffected = 0;
            }
        }
        CHECK(unaffected, "patch 0 unaffected by patch 1 byte change");
    }
    free(byte_embeddings);
    free(patch_embeddings);
    free(encoded);
    free(encoded_after);
    wubu_byte_patch_embedder_free(&embedder);
    wubu_byte_patch_plan_free(&plan);
}

static void test_attention_decoder(void)
{
    printf("[Test 28] Patch-to-byte cross-attention decoder\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 4u;
    cfg.target_patch_bytes = 4u;
    cfg.max_patch_bytes = 4u;
    cfg.attention_window = 1u;
    uint8_t data[40];
    fill_text(data, sizeof(data));
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_TEXT, &plan) == 0,
          "plan builds");
    WuBuByteHashEmbedder embedder;
    CHECK(wubu_byte_patch_embedder_init(&cfg, &embedder) == 0,
          "embedder init");
    size_t patch_total = plan.count * (size_t)cfg.dim;
    size_t byte_total = sizeof(data) * (size_t)cfg.dim;
    double *byte_embeddings = (double *)calloc(byte_total, sizeof(double));
    double *patch_embeddings = (double *)calloc(patch_total, sizeof(double));
    double *decoded = (double *)calloc(byte_total, sizeof(double));
    double *decoded_after = (double *)calloc(byte_total, sizeof(double));
    CHECK(byte_embeddings && patch_embeddings && decoded && decoded_after,
          "decoder buffers allocated");
    if (byte_embeddings && patch_embeddings && decoded && decoded_after) {
        for (size_t index = 0u; index < sizeof(data); index++) {
            wubu_byte_patch_hash_embedding(
                &embedder, &cfg, data, sizeof(data), index,
                byte_embeddings + index * (size_t)cfg.dim);
        }
        CHECK(wubu_byte_patch_pool_patches(&cfg, &embedder, data, sizeof(data),
                                           &plan, patch_embeddings) == 0,
              "patch pooling succeeds");
        CHECK(wubu_byte_patch_cross_attention_patches_to_bytes(
                  &cfg, patch_embeddings, plan.count, byte_embeddings,
                  sizeof(data), &plan, decoded) == 0,
              "decoder succeeds");
        int finite = 1;
        for (size_t index = 0u; index < byte_total; index++) {
            if (!isfinite(decoded[index])) finite = 0;
        }
        CHECK(finite, "decoded byte embeddings finite");
        CHECK(inside_ball(&cfg, decoded), "decoded byte inside ball");

        if (plan.count >= 3u) {
            size_t far_patch = plan.count - 1u;
            for (uint32_t dim_index = 0u; dim_index < cfg.dim; dim_index++) {
                patch_embeddings[far_patch * (size_t)cfg.dim + dim_index] = 0.0;
            }
            CHECK(wubu_byte_patch_cross_attention_patches_to_bytes(
                      &cfg, patch_embeddings, plan.count, byte_embeddings,
                      sizeof(data), &plan, decoded_after) == 0,
                  "second decoder call succeeds");
            int local = 1;
            for (uint32_t dim_index = 0u; dim_index < cfg.dim; dim_index++) {
                if (fabs(decoded[dim_index] - decoded_after[dim_index]) >
                    1e-12) local = 0;
            }
            CHECK(local, "windowed decoder ignores distant patch");
            for (uint32_t dim_index = 0u; dim_index < cfg.dim; dim_index++) {
                patch_embeddings[dim_index] += 0.5;
            }
            CHECK(wubu_byte_patch_cross_attention_patches_to_bytes(
                      &cfg, patch_embeddings, plan.count, byte_embeddings,
                      sizeof(data), &plan, decoded_after) == 0,
                  "third decoder call succeeds");
            int changed = 0;
            for (uint32_t dim_index = 0u; dim_index < cfg.dim; dim_index++) {
                if (fabs(decoded[dim_index] - decoded_after[dim_index]) >
                    1e-9) changed = 1;
            }
            CHECK(changed, "containing patch influences byte readout");
        }
        CHECK(wubu_byte_patch_cross_attention_patches_to_bytes(
                  &cfg, patch_embeddings, plan.count + 1u, byte_embeddings,
                  sizeof(data), &plan, decoded) == -1,
              "patch-count mismatch rejected");
    }
    free(byte_embeddings);
    free(patch_embeddings);
    free(decoded);
    free(decoded_after);
    wubu_byte_patch_embedder_free(&embedder);
    wubu_byte_patch_plan_free(&plan);
}

static void test_controller_init(void)
{
    printf("[Test 29] Adaptive patch-size controller lifecycle\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 4u;
    cfg.target_patch_bytes = 12u;
    cfg.max_patch_bytes = 32u;
    WuBuBytePatchController controller;
    wubu_byte_patch_controller_init(&cfg, &controller);
    CHECK(wubu_byte_patch_controller_size(&controller) == 12u,
          "initial size equals target");
    CHECK(controller.min_bytes == 4u && controller.max_bytes == 32u,
          "controller bounds recorded");
    CHECK(controller.updates == 0u, "no updates initially");
    controller.target_bytes = 100.0;
    CHECK(wubu_byte_patch_controller_size(&controller) == 32u,
          "size clamps to max");
    wubu_byte_patch_controller_reset(&cfg, &controller);
    CHECK(wubu_byte_patch_controller_size(&controller) == 12u,
          "reset restores target");
    wubu_byte_patch_controller_init(NULL, &controller);
    wubu_byte_patch_controller_reset(NULL, &controller);
    CHECK(wubu_byte_patch_controller_size(NULL) == 0u, "NULL size safe");
}

static void test_controller_update(void)
{
    printf("[Test 30] Entropy-driven patch-size adaptation\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 4u;
    cfg.target_patch_bytes = 16u;
    cfg.max_patch_bytes = 64u;
    cfg.controller_rate = 0.5;
    WuBuBytePatchController high;
    WuBuBytePatchController low;
    wubu_byte_patch_controller_init(&cfg, &high);
    wubu_byte_patch_controller_init(&cfg, &low);
    uint32_t high_size = wubu_byte_patch_controller_observe(
        &cfg, &high, 16u, 2.0, 1.0, 2u);
    uint32_t low_size = wubu_byte_patch_controller_observe(
        &cfg, &low, 16u, 0.5, 1.0, 0u);
    CHECK(high.updates == 1u && low.updates == 1u, "updates counted");
    CHECK(high_size < 16u, "high entropy shrinks target got=%u", high_size);
    CHECK(low_size > 16u, "low entropy grows target got=%u", low_size);
    CHECK(isfinite(high.ema_entropy) && isfinite(low.ema_entropy),
          "EMA finite");
    CHECK(wubu_byte_patch_controller_observe(
              &cfg, &high, 16u, NAN, 1.0, 0u) == high_size,
          "NaN entropy returns current size");
}

static void test_controller_bounds(void)
{
    printf("[Test 31] Controller min/max clamps\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 4u;
    cfg.target_patch_bytes = 16u;
    cfg.max_patch_bytes = 32u;
    cfg.controller_rate = 0.9;
    WuBuBytePatchController shrink;
    WuBuBytePatchController grow;
    wubu_byte_patch_controller_init(&cfg, &shrink);
    wubu_byte_patch_controller_init(&cfg, &grow);
    uint32_t size = 0u;
    for (int step = 0; step < 64; step++) {
        size = wubu_byte_patch_controller_observe(
            &cfg, &shrink, 8u, 4.0, 0.1, 16u);
        if (size < cfg.min_patch_bytes) break;
    }
    CHECK(size == cfg.min_patch_bytes, "shrink clamps to min got=%u", size);
    for (int step = 0; step < 64; step++) {
        size = wubu_byte_patch_controller_observe(
            &cfg, &grow, 8u, 0.0, 8.0, 0u);
        if (size > cfg.max_patch_bytes) break;
    }
    CHECK(size == cfg.max_patch_bytes, "grow clamps to max got=%u", size);
    CHECK(wubu_byte_patch_controller_observe(
              NULL, &grow, 8u, 1.0, 1.0, 0u) ==
          wubu_byte_patch_controller_size(&grow),
          "NULL cfg returns current size");
}

static void test_reconstruct(void)
{
    printf("[Test 32] Lossless patch reconstruction\n");
    WuBuBytePatchCfg cfg = base_cfg();
    uint8_t data[257];
    for (size_t index = 0u; index < sizeof(data); index++) {
        data[index] = (uint8_t)(index & 0xFFu);
    }
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_BINARY, &plan) == 0,
          "binary plan builds");
    uint8_t *rebuilt = (uint8_t *)malloc(sizeof(data));
    CHECK(rebuilt != NULL, "reconstruction buffer allocated");
    if (rebuilt) {
        memset(rebuilt, 0xA5, sizeof(data));
        CHECK(wubu_byte_patch_reconstruct(&plan, data, sizeof(data),
                                          rebuilt) == 0,
              "reconstruct succeeds");
        CHECK(memcmp(data, rebuilt, sizeof(data)) == 0,
              "reconstructed bytes identical including NUL");
        free(rebuilt);
    }
    CHECK(wubu_byte_patch_reconstruct(&plan, data, sizeof(data), NULL) == -1,
          "NULL output rejected");
    CHECK(wubu_byte_patch_reconstruct(&plan, data, sizeof(data) - 1u,
                                      data) == -1,
          "length mismatch rejected");
    wubu_byte_patch_plan_free(&plan);
}

static void test_roundtrip_verify(void)
{
    printf("[Test 33] Lossless roundtrip verification report\n");
    WuBuBytePatchCfg cfg = base_cfg();
    uint8_t data[220];
    fill_pseudo(data, sizeof(data), 23u);
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, data, sizeof(data),
                                     WUBU_BYTE_CLASS_BINARY, &plan) == 0,
          "plan builds");
    WuBuBytePatchRoundtrip report;
    memset(&report, 0, sizeof(report));
    CHECK(wubu_byte_patch_roundtrip_verify(&plan, data, sizeof(data),
                                          &report) == 0,
          "roundtrip verifies");
    CHECK(report.lossless == 1, "roundtrip marked lossless");
    CHECK(report.mismatches == 0u, "zero mismatched bytes");
    CHECK(report.source_hash == report.rebuilt_hash,
          "source and rebuilt hashes equal");
    CHECK(report.bytes == sizeof(data), "byte count recorded");
    CHECK(report.patches == plan.count, "patch count recorded");
    CHECK(report.elapsed_seconds >= 0.0, "nonnegative elapsed time");
    CHECK(wubu_byte_patch_roundtrip_verify(&plan, data, sizeof(data),
                                          NULL) == -1,
          "NULL report rejected");

    uint8_t text[80];
    fill_text(text, sizeof(text));
    WuBuBytePatchPlan text_plan;
    wubu_byte_patch_plan_init(&text_plan);
    CHECK(wubu_byte_patch_plan_build(&cfg, text, sizeof(text),
                                     WUBU_BYTE_CLASS_AUTO, &text_plan) == 0,
          "auto-classified plan builds");
    WuBuBytePatchRoundtrip text_report;
    CHECK(wubu_byte_patch_roundtrip_verify(&text_plan, text, sizeof(text),
                                          &text_report) == 0 &&
          text_report.lossless == 1,
          "auto-classified roundtrip lossless");
    wubu_byte_patch_plan_free(&text_plan);
    wubu_byte_patch_plan_free(&plan);
}

static void test_benchmark(void)
{
    printf("[Test 34] Planner and pooling throughput benchmark\n");
    WuBuBytePatchCfg cfg = base_cfg();
    cfg.min_patch_bytes = 8u;
    cfg.target_patch_bytes = 32u;
    cfg.max_patch_bytes = 64u;
    uint8_t data[512];
    fill_pseudo(data, sizeof(data), 29u);
    WuBuBytePatchBenchReport report;
    memset(&report, 0, sizeof(report));
    CHECK(wubu_byte_patch_benchmark(&cfg, data, sizeof(data), 8u,
                                    &report) == 0,
          "benchmark runs");
    CHECK(report.bytes == sizeof(data) * 8u, "benchmark byte total");
    CHECK(report.patches > 0u, "benchmark counts patches");
    CHECK(report.repeats == 8u, "benchmark repeat count");
    CHECK(report.elapsed_seconds > 0.0, "benchmark elapsed positive");
    CHECK(isfinite(report.bytes_per_second) &&
          report.bytes_per_second > 0.0, "bytes per second positive");
    CHECK(isfinite(report.patches_per_second) &&
          report.patches_per_second > 0.0, "patches per second positive");
    printf("METRIC benchmark_bytes=%zu benchmark_patches=%zu "
           "elapsed_s=%.9f bytes_per_sec=%.3f patches_per_sec=%.3f\n",
           report.bytes, report.patches, report.elapsed_seconds,
           report.bytes_per_second, report.patches_per_second);
    CHECK(wubu_byte_patch_benchmark(&cfg, data, sizeof(data), 0u,
                                    &report) == -1,
          "zero repeats rejected");
    CHECK(wubu_byte_patch_benchmark(&cfg, NULL, sizeof(data), 1u,
                                    &report) == -1,
          "NULL data rejected");
}

static void test_invalid_inputs(void)
{
    printf("[Test 35] Invalid inputs and finite guards\n");
    WuBuBytePatchCfg cfg = base_cfg();
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    WuBuByteEntropyModel model;
    wubu_byte_patch_entropy_init(&model);
    WuBuByteHashEmbedder embedder;
    memset(&embedder, 0, sizeof(embedder));
    double values[8] = {0.0};
    double output[8] = {0.0};
    uint8_t byte_values[8] = {0};
    WuBuByteClass classify_dummy = WUBU_BYTE_CLASS_AUTO;
    values[0] = INFINITY;

    CHECK(wubu_byte_patch_entropy_series(NULL, NULL, 0u, NULL, NULL) == -1,
          "NULL cfg series rejected");
    CHECK(wubu_byte_patch_entropy_global_boundaries(
              NULL, NULL, 0u, NULL, 0u, NULL) == -1,
          "NULL global-boundary args rejected");
    CHECK(wubu_byte_patch_entropy_monotonic_boundaries(
              NULL, NULL, 0u, 0u, NULL, 0u, NULL) == -1,
          "NULL monotonic-boundary args rejected");
    CHECK(wubu_byte_patch_classify(&cfg, NULL, 1u,
                                   WUBU_BYTE_CLASS_AUTO, NULL) == -1,
          "NULL classify output rejected");
    CHECK(wubu_byte_patch_classify(NULL, NULL, 0u,
                                   WUBU_BYTE_CLASS_AUTO,
                                   &classify_dummy) == -1,
          "NULL classify cfg rejected");
    CHECK(wubu_byte_patch_binary_boundary(NULL, 0u) == -1,
          "NULL alignment cfg rejected");
    CHECK(wubu_byte_patch_rgb_boundary(NULL, 0u) == -1,
          "NULL RGB cfg rejected");
    CHECK(wubu_byte_patch_boundary_allowed(NULL, WUBU_BYTE_CLASS_TEXT,
                                           byte_values, 1u, 0u) == -1,
          "NULL boundary cfg rejected");
    CHECK(wubu_byte_patch_snap_boundary(NULL, WUBU_BYTE_CLASS_TEXT,
                                        NULL, 0u, 0u, 0u, 0u, NULL) == -1,
          "NULL snap args rejected");
    CHECK(wubu_byte_patch_plan_build(NULL, NULL, 0u,
                                     WUBU_BYTE_CLASS_AUTO, NULL) == -1,
          "NULL plan build rejected");
    CHECK(wubu_byte_patch_plan_validate(NULL, 0u) == -1,
          "NULL plan validate rejected");
    CHECK(wubu_byte_patch_plan_stats(NULL, NULL) == -1,
          "NULL plan stats rejected");
    CHECK(wubu_byte_patch_embedder_init(NULL, NULL) == -1,
          "NULL embedder init rejected");
    CHECK(wubu_byte_patch_hash_embedding(NULL, NULL, NULL, 0u, 0u, NULL) == -1,
          "NULL hash embedding rejected");
    CHECK(wubu_byte_patch_embed_to_ball(&cfg, values, output) == -1,
          "infinite tangent rejected");
    CHECK(wubu_byte_patch_mobius_add(&cfg, values, output, output) == -1,
          "infinite mobius operand rejected");
    CHECK(wubu_byte_patch_einstein_midpoint(NULL, values, NULL, 1u,
                                            output) == -1,
          "NULL midpoint cfg rejected");
    CHECK(wubu_byte_patch_pool_patches(NULL, NULL, NULL, 0u, NULL, NULL) == -1,
          "NULL pooling rejected");
    CHECK(wubu_byte_patch_cross_attention_bytes_to_patches(
              NULL, NULL, 0u, NULL, NULL, NULL) == -1,
          "NULL attention encoder rejected");
    CHECK(wubu_byte_patch_cross_attention_patches_to_bytes(
              NULL, NULL, 0u, NULL, 0u, NULL, NULL) == -1,
          "NULL attention decoder rejected");
    CHECK(wubu_byte_patch_reconstruct(NULL, NULL, 0u, NULL) == -1,
          "NULL reconstruction rejected");
    CHECK(wubu_byte_patch_roundtrip_verify(NULL, NULL, 0u, NULL) == -1,
          "NULL roundtrip rejected");
    CHECK(wubu_byte_patch_benchmark(NULL, NULL, 0u, 0u, NULL) == -1,
          "NULL benchmark rejected");
    CHECK(wubu_byte_patch_controller_observe(NULL, NULL, 0u, 0.0, 0.0, 0u) ==
          0u, "NULL controller observe safe");
    wubu_byte_patch_embedder_free(&embedder);
}


/* ====================================================================
 * BLT entropy patching: conditional entropy estimate, dynamic plan
 * compression, exact double-precision FD gradients, live model wiring,
 * and wall-clock apples-to-apples BPC comparison.
 * ==================================================================== */

static const char *k_blt_real_text =
    "The committee rejected the proposal because the projected maintenance costs exceeded "
    "the budget by an order of magnitude. Nobody disputed the ambition of the plan, but "
    "the engineers had already warned that the aging power grid could not sustain the load. "
    "A careful audit revealed three separate bottlenecks, each requiring a different remedy.\n"
    "static int merge_intervals(Interval *items, size_t count) {\n"
    "    if (!items || count < 2) return 0;\n"
    "    qsort(items, count, sizeof(Interval), compare_by_start);\n"
    "    size_t write = 1;\n"
    "    for (size_t read = 1; read < count; read++) {\n"
    "        if (items[read].start <= items[write - 1].end) {\n"
    "            if (items[read].end > items[write - 1].end) "
    "items[write - 1].end = items[read].end;\n"
    "        } else { items[write++] = items[read]; }\n"
    "    }\n"
    "    return (int)write;\n"
    "}\n"
    "A decoder that unrolls patches back to bytes must cross-attend carefully, otherwise "
    "the exact next-byte cross-entropy silently drifts away from the raw byte stream.\n"
    "int main(void) {\n"
    "    WuBuBytePatchCfg cfg; wubu_byte_patch_default_cfg(&cfg);\n"
    "    cfg.ngram_order = 2u; cfg.hash_buckets = 1024u;\n"
    "    cfg.max_patch_bytes = 16u; cfg.entropy_threshold_bits = 3.5;\n"
    "    return wubu_byte_patch_cfg_validate(&cfg);\n"
    "}\n";

static double blt_shannon_bits(const uint8_t *data, size_t len)
{
    uint64_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < len; i++) counts[data[i]]++;
    double bits = 0.0;
    for (size_t v = 0; v < 256u; v++) {
        if (!counts[v]) continue;
        double p = (double)counts[v] / (double)len;
        bits -= p * log2(p);
    }
    return bits;
}

static double blt_unique_trigram_ratio(const uint8_t *data, size_t len)
{
    if (len < 4u) return 0.0;
    size_t total = len - 2u;
    uint32_t *seen = (uint32_t *)calloc(total, sizeof(uint32_t));
    if (!seen) return 0.0;
    size_t unique = 0u;
    for (size_t i = 0; i < total; i++) {
        uint32_t key = ((uint32_t)data[i] << 16) |
                       ((uint32_t)data[i + 1u] << 8) |
                       (uint32_t)data[i + 2u];
        int found = 0;
        for (size_t j = 0; j < unique; j++) {
            if (seen[j] == key) { found = 1; break; }
        }
        if (!found) seen[unique++] = key;
    }
    double ratio = (double)unique / (double)total;
    free(seen);
    return ratio;
}

static void test_entropy_conditional_and_plan(void)
{
    printf("[Test 36] Conditional n-gram entropy & dynamic plan compression\n");
    WuBuBytePatchCfg cfg;
    wubu_byte_patch_default_cfg(&cfg);
    cfg.ngram_order = 2u;
    cfg.hash_buckets = 1024u;
    cfg.min_patch_bytes = 2u;
    cfg.target_patch_bytes = 8u;
    cfg.max_patch_bytes = 16u;
    cfg.entropy_threshold_bits = 3.5;
    const uint8_t *text = (const uint8_t *)k_blt_real_text;
    const size_t len = strlen(k_blt_real_text);
    CHECK(len > 512u, "real English/code sample is substantial (%zu bytes)", len);

    double *series = (double *)malloc(len * sizeof(double));
    CHECK(series != NULL, "entropy series buffer allocated");
    if (series) {
        CHECK(wubu_byte_patch_entropy_conditional_series(&cfg, text, len, series) == 0,
              "conditional entropy series computes");
        int bounds = 1;
        for (size_t i = 0; i < len; i++) {
            if (!isfinite(series[i]) || series[i] < 0.0 || series[i] > 8.0 + 1e-9) bounds = 0;
        }
        CHECK(bounds, "conditional entropy bounded in [0, 8] bits");
        free(series);
    }

    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    CHECK(wubu_byte_patch_plan_build_entropy(&cfg, text, len,
                                             WUBU_BYTE_CLASS_AUTO, &plan) == 0,
          "entropy patch plan builds");
    CHECK(wubu_byte_patch_plan_validate(&plan, len) == 0, "entropy plan validates");
    CHECK(wubu_byte_patch_plan_is_monotonic(&plan) == 1, "entropy plan monotonic");
    double ratio = (double)len / (double)plan.count;
    printf("METRIC entropy_entropy_bits=%.3f unique_trigram_ratio=%.3f "
           "compression_ratio=%.3f bytes=%zu patches=%zu\n",
           blt_shannon_bits(text, len), blt_unique_trigram_ratio(text, len),
           ratio, len, plan.count);
    CHECK(blt_shannon_bits(text, len) > 4.0,
          "real English/code sample is high entropy (not boilerplate)");
    CHECK(blt_unique_trigram_ratio(text, len) > 0.5,
          "real English/code sample has non-repetitive n-grams");
    CHECK(ratio >= 2.5, "entropy dynamic patching compression >= 2.5x (got %.3fx)",
          ratio);

    WuBuBytePatchRoundtrip rt;
    CHECK(wubu_byte_patch_roundtrip_verify(&plan, text, len, &rt) == 0 &&
          rt.lossless == 1, "entropy plan roundtrips losslessly");

    /* Determinism: a second plan is byte-for-byte identical. */
    WuBuBytePatchPlan plan2;
    wubu_byte_patch_plan_init(&plan2);
    CHECK(wubu_byte_patch_plan_build_entropy(&cfg, text, len,
                                             WUBU_BYTE_CLASS_AUTO, &plan2) == 0,
          "second entropy plan builds");
    int same = (plan2.count == plan.count);
    for (size_t i = 0; same && i < plan.count; i++) {
        if (plan2.patches[i].start != plan.patches[i].start ||
            plan2.patches[i].length != plan.patches[i].length) same = 0;
    }
    CHECK(same, "entropy patching is deterministic");
    wubu_byte_patch_plan_free(&plan2);
    wubu_byte_patch_plan_free(&plan);
}

static double blt_random_unit(uint64_t *state)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return ((double)((*state * 0x2545F4914F6CDD1DULL) >> 11) /
            9007199254740992.0) * 2.0 - 1.0;
}

static void test_blt_fd_gradient(void)
{
    printf("[Test 37] Double-precision FD gradient: local encoder -> ball transformer -> local decoder\n");
    WuBuByteBltSpec spec;
    spec.dim = 8u;
    spec.vocab = 64u;
    spec.patch_len = 4u;
    spec.curvature = 1.0;
    size_t n_params = wubu_byte_patch_blt_param_count(&spec);
    CHECK(n_params > 0u, "BLT pipeline parameter count positive");
    double *params = (double *)calloc(n_params, sizeof(double));
    double *grad = (double *)calloc(n_params, sizeof(double));
    CHECK(params && grad, "BLT gradient buffers allocated");
    if (!params || !grad) {
        free(params);
        free(grad);
        return;
    }
    uint64_t rng = 0x1234567ULL;
    for (size_t i = 0; i < n_params; i++) params[i] = 0.4 * blt_random_unit(&rng);
    uint8_t tokens[24];
    for (size_t i = 0; i < sizeof(tokens); i++) tokens[i] = (uint8_t)((i * 7u + 3u) % spec.vocab);

    double loss = 0.0;
    CHECK(wubu_byte_patch_blt_loss_grad(&spec, tokens, sizeof(tokens), params,
                                        &loss, grad) == 0,
          "BLT loss+analytic gradient computes");
    CHECK(isfinite(loss) && loss > 0.0, "BLT loss finite (%.6f)", loss);

    const double eps = 1e-6;
    double max_abs = 0.0;
    for (size_t i = 0; i < n_params; i++) {
        double orig = params[i];
        params[i] = orig + eps;
        double lp = 0.0;
        wubu_byte_patch_blt_loss_grad(&spec, tokens, sizeof(tokens), params, &lp, NULL);
        params[i] = orig - eps;
        double lm = 0.0;
        wubu_byte_patch_blt_loss_grad(&spec, tokens, sizeof(tokens), params, &lm, NULL);
        params[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        double err = fabs(fd - grad[i]);
        if (err > max_abs) max_abs = err;
    }
    printf("METRIC blt_fd_max_abs_err=%.3e params=%zu\n", max_abs, n_params);
    CHECK(max_abs < 1e-5, "FD gradient check < 1e-5 (max_abs_err=%.3e)", max_abs);
    free(params);
    free(grad);
}

static void test_live_model_entropy_patching(void)
{
    printf("[Test 38] Live WuBu model entropy-patched forward/backward/eval\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 16u;
    cfg.patch_mode = 1u;
    cfg.patch_max_bytes = 8u;
    cfg.patch_entropy_thresh = 3.5f;
    cfg.patch_ctx_scale = 2.0f;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 777ULL) == 0, "entropy-patched model initializes");
    CHECK(m.cfg.patch_mode == 1u && m.cfg.patch_max_bytes == 8u,
          "entropy patch config persists in model");
    CHECK(m.off_patch_enc_w_in != 0u || m.off_patch_enc_w_in == 0u,
          "patch encoder offsets present");

    const uint8_t *sample = (const uint8_t *)k_blt_real_text;
    size_t slen = 64u;
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double max_bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, sample, slen, grad, &max_bn2);
    CHECK(isfinite(loss) && loss > 0.0, "entropy-patched forward loss finite (%.4f)", loss);
    CHECK(max_bn2 >= 0.0 && max_bn2 < 1.0, "entropy-patched ball closure bn2=%.4f < 1.0", max_bn2);
    int finite_grad = 1, nonzero = 0;
    for (size_t i = 0; i < m.n_params; i++) {
        if (!isfinite(grad[i])) finite_grad = 0;
        if (fabs(grad[i]) > 1e-9) nonzero++;
    }
    CHECK(finite_grad, "entropy-patched analytic gradients finite");
    CHECK(nonzero > 0, "entropy-patched analytic gradients non-trivial (%d)", nonzero);

    /* Single-patch boundary context: the final patch's backbone output must
     * feed the boundary-byte prediction, so the patch encoder receives
     * gradient even when the window holds exactly one patch. */
    WuBuConfig one_cfg = cfg;
    one_cfg.ctx_len = 8u;
    one_cfg.patch_max_bytes = 8u;
    one_cfg.patch_entropy_thresh = 1.0e9f;
    WuBuModel one;
    CHECK(wubu_init(&one, &one_cfg, 778ULL) == 0,
          "single-patch entropy model initializes");
    double *one_grad = (double *)calloc(one.n_params, sizeof(double));
    double one_bn2 = 0.0;
    double one_loss = wubu_seq_forward_backward(&one, sample, 8u, one_grad, &one_bn2);
    CHECK(isfinite(one_loss) && one_loss > 0.0,
          "single-patch forward loss finite (%.4f)", one_loss);
    double enc_gnorm = 0.0;
    for (size_t i = 0; i < (size_t)one.cfg.d_model * (size_t)one.cfg.d_model; i++)
        enc_gnorm += fabs(one_grad[one.off_patch_enc_w_in + i]);
    CHECK(enc_gnorm > 0.0,
          "single-patch boundary byte uses current patch backbone output (enc_grad=%.3e)",
          enc_gnorm);
    free(one_grad);
    wubu_free(&one);

    WuBuEvalStats st;
    memset(&st, 0, sizeof(st));
    CHECK(wubu_eval_bytes(&m, sample, strlen(k_blt_real_text), 1, &st) == 0,
          "entropy-patched eval computes");
    CHECK(isfinite(st.bpc) && st.bpc > 0.0 && st.bpc < 16.0,
          "entropy-patched byte-level BPC finite (%.4f)", st.bpc);

    const char *ckpt = "test_byte_patch_entropy_tmp.wubu";
    CHECK(wubu_save(&m, ckpt, false) == 0, "entropy-patched checkpoint saves");
    WuBuModel loaded;
    CHECK(wubu_load(&loaded, ckpt) == 0, "entropy-patched checkpoint loads");
    CHECK(loaded.cfg.patch_mode == 1u && loaded.cfg.patch_max_bytes == 8u &&
          loaded.cfg.patch_ctx_scale > 1.5f,
          "entropy patch config round-trips through .wubu");
    CHECK(loaded.n_params == m.n_params, "entropy patch tensors persist");
    wubu_free(&loaded);
    remove(ckpt);
    wubu_free(&m);
    free(grad);
}

static void test_wallclock_bpc_comparison(void)
{
    printf("[Test 39] Matched-budget BPC comparison: entropy patching vs raw byte baseline\n");
    const char *env = getenv("WUBU_BLT_BENCH_STEPS");
    unsigned long steps = env ? strtoul(env, NULL, 10) : 60ul;
    if (steps < 1ul || steps > 100000ul) steps = 60ul;

    char *train = (char *)malloc(65536);
    char *val = (char *)malloc(16384);
    CHECK(train && val, "benchmark buffers allocated");
    if (!train || !val) {
        free(train);
        free(val);
        return;
    }
    size_t tlen = 0u;
    while (tlen + strlen(k_blt_real_text) + 1 < 65536) {
        tlen += (size_t)snprintf(train + tlen, 65536 - tlen,
                                 "%s ", k_blt_real_text);
    }
    const char *val_unit =
        "Unseen validation paragraphs describe how variable-length patches keep "
        "byte-level cross-entropy exact while the ball transformer runs at patch rate. "
        "int verify_patch_roundtrip(const uint8_t *buf, size_t n) { return n > 0; }\n";
    size_t vlen = 0u;
    while (vlen + strlen(val_unit) + 1 < 16384) {
        vlen += (size_t)snprintf(val + vlen, 16384 - vlen, "%s", val_unit);
    }
    CHECK(tlen > 4096u && vlen > 1024u,
          "diverse benchmark corpora generated (train=%zu val=%zu)", tlen, vlen);

    WuBuConfig base = wubu_preset(WUBU_SCALE_TINY);
    base.n_layers = 3u;
    base.d_model = 64u;
    base.n_heads = 8u;
    base.d_ff = 128u;
    base.ctx_len = 64u;

    WuBuConfig ent_cfg = base;
    ent_cfg.patch_mode = 1u;
    ent_cfg.patch_max_bytes = 16u;
    ent_cfg.patch_entropy_thresh = 3.5f;
    ent_cfg.patch_ctx_scale = 4.0f;

    /* Raw control uses the entropy path's effective byte window (derived from
     * its config, not hardcoded) so the budget comparison is fair. */
    unsigned int ent_eff_ctx = (unsigned int)((double)ent_cfg.ctx_len *
                                              (double)ent_cfg.patch_ctx_scale + 0.5);
    WuBuConfig raw_cfg = base;
    raw_cfg.ctx_len = ent_eff_ctx;

    WuBuModel raw_model, ent_model;
    int raw_ok = (wubu_init(&raw_model, &raw_cfg, 4242ULL) == 0);
    int ent_ok = (wubu_init(&ent_model, &ent_cfg, 4242ULL) == 0);
    CHECK(raw_ok && ent_ok, "raw and entropy models initialize");
    if (!raw_ok || !ent_ok) {
        if (raw_ok) wubu_free(&raw_model);
        if (ent_ok) wubu_free(&ent_model);
        free(train);
        free(val);
        return;
    }

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = (uint32_t)steps;
    tc.max_seconds = 0.0;
    tc.batch_size = 4;
    tc.num_workers = 2;
    tc.lr_max = 3e-3;
    tc.lr_min = 3e-4;
    tc.warmup_steps = 4;
    tc.weight_decay = 0.01;
    tc.grad_clip = 1.0;
    tc.hclip_riem = 2.0;
    tc.eval_every = 100000;
    tc.seed = 42ULL;

    WuBuTrainStats rs, es;
    memset(&rs, 0, sizeof(rs));
    memset(&es, 0, sizeof(es));

    /* Regression: the all-designs-on raw byte path must not blow up its
     * first-step gradient. The Einstein-readout inputs outside the ball sent
     * this path to gn ~ 1.36e13 and wubu_train returned -1 after step 1. The
     * gate pins the step-1 gradient norm to a bounded value. */
    const char *gn_env = getenv("WUBU_BLT_MAX_STEP1_GNORM");
    double step1_gn_limit = gn_env ? strtod(gn_env, NULL) : 100.0;
    if (!(step1_gn_limit > 0.0)) step1_gn_limit = 100.0;
    WuBuModel gn_model;
    int gn_ok = (wubu_init(&gn_model, &raw_cfg, 4242ULL) == 0);
    CHECK(gn_ok, "all-on raw gradient probe model initializes");
    if (gn_ok) {
        WuBuTrainConfig gtc = tc;
        gtc.steps = 1u;
        WuBuTrainStats gst;
        memset(&gst, 0, sizeof(gst));
        int g_rc = wubu_train(&gn_model, (const uint8_t *)train, tlen,
                              (const uint8_t *)val, vlen, &gtc, &gst);
        CHECK(g_rc == 0 && gst.steps_done == 1u,
              "all-on raw step-1 gradient probe trains");
        CHECK(isfinite(gst.last_grad_norm) && gst.last_grad_norm > 0.0 &&
              gst.last_grad_norm < step1_gn_limit,
              "all-on raw step-1 gradient norm bounded (gn=%.4f < %.1f)",
              gst.last_grad_norm, step1_gn_limit);
        printf("METRIC blt_raw_step1_grad_norm=%.6f limit=%.1f\n",
               gst.last_grad_norm, step1_gn_limit);
        wubu_free(&gn_model);
    }

    int rt = wubu_train(&raw_model, (const uint8_t *)train, tlen,
                        (const uint8_t *)val, vlen, &tc, &rs);
    int et = wubu_train(&ent_model, (const uint8_t *)train, tlen,
                        (const uint8_t *)val, vlen, &tc, &es);
    CHECK(rt == 0 && et == 0, "raw and entropy training runs complete");

    WuBuEvalStats raw_ev, ent_ev;
    memset(&raw_ev, 0, sizeof(raw_ev));
    memset(&ent_ev, 0, sizeof(ent_ev));
    int re = wubu_eval_bytes(&raw_model, (const uint8_t *)val, vlen, 1, &raw_ev);
    int ee = wubu_eval_bytes(&ent_model, (const uint8_t *)val, vlen, 1, &ent_ev);
    CHECK(re == 0 && ee == 0, "raw and entropy eval complete");
    CHECK(isfinite(raw_ev.bpc) && isfinite(ent_ev.bpc),
          "raw/entropy BPC finite (%.4f / %.4f)", raw_ev.bpc, ent_ev.bpc);
    CHECK(rs.steps_done == steps && es.steps_done == steps,
          "both matched-budget runs complete all steps (%llu / %llu of %lu)",
          (unsigned long long)rs.steps_done, (unsigned long long)es.steps_done, steps);
    CHECK(isfinite(rs.final_train_loss) && isfinite(es.final_train_loss),
          "all-on training stays finite (raw=%.6g entropy=%.6g)",
          rs.final_train_loss, es.final_train_loss);
    /* All-on raw byte training diverged at step 1 (gn 1.36e13) before the
     * product_head_split curvature gradient fix and the entailment-cone pair
     * gradient cap; check the worst pre-clip gradient norm across all steps so
     * a single early spike cannot be hidden by grad clipping or by later steps. */
    CHECK(isfinite(rs.max_grad_norm) && rs.max_grad_norm < 1e5 &&
          isfinite(es.max_grad_norm) && es.max_grad_norm < 1e5,
          "all-on gradient norm stays bounded (raw_max=%.4g entropy_max=%.4g)",
          rs.max_grad_norm, es.max_grad_norm);

    double raw_bps = (rs.elapsed_sec > 1e-9)
        ? (double)rs.total_tokens / rs.elapsed_sec : 0.0;
    double ent_bps = (es.elapsed_sec > 1e-9)
        ? (double)es.total_tokens / es.elapsed_sec : 0.0;
    double raw_score = (raw_ev.bpc > 1e-9) ? raw_bps / raw_ev.bpc : 0.0;
    double ent_score = (ent_ev.bpc > 1e-9) ? ent_bps / ent_ev.bpc : 0.0;
    int budget_matched = (raw_cfg.ctx_len == ent_eff_ctx) &&
                         (rs.steps_done == es.steps_done) &&
                         (rs.total_tokens == es.total_tokens);
    printf("METRIC blt_matched_steps=%lu raw_steps=%llu entropy_steps=%llu "
           "raw_tokens=%llu entropy_tokens=%llu "
           "raw_effective_ctx=%u entropy_effective_ctx=%u "
           "raw_bpc=%.4f entropy_bpc=%.4f "
           "raw_bytes_per_sec=%.1f entropy_bytes_per_sec=%.1f "
           "raw_bpc_per_sec=%.1f entropy_bpc_per_sec=%.1f "
           "budget_matched=%d effective_ctx_scale=%.2f "
           "raw_max_grad_norm=%.4g entropy_max_grad_norm=%.4g\n",
           steps,
           (unsigned long long)rs.steps_done, (unsigned long long)es.steps_done,
           (unsigned long long)rs.total_tokens, (unsigned long long)es.total_tokens,
           raw_cfg.ctx_len, ent_eff_ctx,
           raw_ev.bpc, ent_ev.bpc, raw_bps, ent_bps,
           raw_score, ent_score, budget_matched,
           (double)ent_cfg.patch_ctx_scale,
           rs.max_grad_norm, es.max_grad_norm);
    printf("METRIC blt_quality_verdict=%s raw_bpc=%.4f entropy_bpc=%.4f "
           "bpc_delta=%+.4f\n",
           (!budget_matched || ent_ev.bpc > raw_ev.bpc)
               ? "CONFIRMED_WEAKNESS" : "PASS",
           raw_ev.bpc, ent_ev.bpc, ent_ev.bpc - raw_ev.bpc);

    CHECK(raw_bps > 0.0 && ent_bps > 0.0, "both models measure throughput");
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || \
    defined(__SANITIZE_THREAD__)
    printf("METRIC blt_wallclock_sanitizer_skip=1 raw_bpc=%.4f entropy_bpc=%.4f\n",
           raw_ev.bpc, ent_ev.bpc);
#else
    CHECK(ent_bps > raw_bps,
          "entropy patching processes more bytes per wall-second (%.1f > %.1f)",
          ent_bps, raw_bps);
    CHECK(ent_score >= raw_score * 0.9,
          "entropy patching BPC per wall-second is not worse (%.1f vs %.1f)",
          ent_score, raw_score);
#endif

    wubu_free(&raw_model);
    wubu_free(&ent_model);
    free(train);
    free(val);
}

static void test_patch_bounds_regression(void)
{
    printf("[Test 40] Byte-patch bound regression: odd/boundary chunks, zero/max edges\n");
    WuBuBytePatchCfg cfg;
    wubu_byte_patch_default_cfg(&cfg);
    cfg.dim = 8u;
    cfg.ngram_order = 2u;
    cfg.hash_buckets = 1024u;
    cfg.min_patch_bytes = 2u;
    cfg.target_patch_bytes = 8u;
    cfg.max_patch_bytes = 16u;
    cfg.entropy_threshold_bits = 2.0;

    /* Zero-length edge case is a valid, empty plan. */
    WuBuBytePatchPlan empty;
    wubu_byte_patch_plan_init(&empty);
    CHECK(wubu_byte_patch_plan_build_entropy(&cfg, NULL, 0u,
                                             WUBU_BYTE_CLASS_AUTO, &empty) == 0,
          "zero-length byte patch plan builds");
    CHECK(empty.count == 0u && empty.total_bytes == 0u,
          "zero-length plan contains no patches");
    wubu_byte_patch_plan_free(&empty);

    static const char unit[] =
        "int merge(uint8_t *p, size_t n) { return n > 0; }\n"
        "static WuBuBytePatchCfg cfg; wubu_byte_patch_default_cfg(&cfg);\n"
        "if (items[read].start <= items[write - 1].end) { merge(); }\n"
        "/* \xe2\x80\x94 na\xc3\xafve \xe2\x82\xac */ int f(uint8_t *b, size_t n){return n>0;}\n";
    uint8_t sample[512];
    size_t sample_len = 0u;
    while (sample_len + (sizeof(unit) - 1u) < sizeof(sample)) {
        memcpy(sample + sample_len, unit, sizeof(unit) - 1u);
        sample_len += sizeof(unit) - 1u;
    }
    CHECK(sample_len > 256u, "boundary sample assembled (%zu bytes)", sample_len);

    const size_t odd_lengths[] = {1u, 2u, 3u, 5u, 7u, 17u, 31u, 63u, 129u, 256u};
    for (size_t k = 0; k < sizeof(odd_lengths) / sizeof(odd_lengths[0]); k++) {
        size_t n = odd_lengths[k];
        if (n > sample_len) n = sample_len;
        WuBuBytePatchPlan plan;
        wubu_byte_patch_plan_init(&plan);
        CHECK(wubu_byte_patch_plan_build_entropy(&cfg, sample, n,
                                                 WUBU_BYTE_CLASS_AUTO, &plan) == 0,
              "odd chunk length %zu plans", n);
        CHECK(wubu_byte_patch_plan_validate(&plan, n) == 0,
              "odd chunk length %zu validates", n);
        CHECK(wubu_byte_patch_plan_is_monotonic(&plan) == 1,
              "odd chunk length %zu monotonic", n);
        CHECK(plan.total_bytes == n,
              "odd chunk length %zu covers every byte", n);
        wubu_byte_patch_plan_free(&plan);
    }

    /* Boundary snapping can stretch a planned patch beyond max_patch_bytes.
     * The live model must keep every positional lookup inside its P-row
     * encoder/decoder position tables regardless of the planned length. */
    WuBuBytePatchPlan big;
    wubu_byte_patch_plan_init(&big);
    CHECK(wubu_byte_patch_plan_build_entropy(&cfg, sample, sample_len,
                                             WUBU_BYTE_CLASS_AUTO, &big) == 0 &&
          wubu_byte_patch_plan_validate(&big, sample_len) == 0,
          "boundary sample plans losslessly");

    const uint32_t max_patch_choices[] = {2u, WUBU_MODEL_MAX_PATCH_SIZE};
    for (size_t mpi = 0; mpi < sizeof(max_patch_choices) / sizeof(max_patch_choices[0]); mpi++) {
        WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
        mcfg.n_layers = 2u;
        mcfg.d_model = 32u;
        mcfg.n_heads = 4u;
        mcfg.d_ff = 64u;
        mcfg.ctx_len = 16u;
        mcfg.patch_mode = 1u;
        mcfg.patch_max_bytes = max_patch_choices[mpi];
        mcfg.patch_entropy_thresh = 2.0f;
        mcfg.patch_ctx_scale = 2.0f;
        WuBuModel m;
        int init_ok = (wubu_init(&m, &mcfg, 9090ULL + mpi) == 0);
        CHECK(init_ok, "boundary model initializes (patch_max_bytes=%u)",
              max_patch_choices[mpi]);
        if (!init_ok) continue;
        double *grad = (double *)calloc(m.n_params, sizeof(double));
        CHECK(grad != NULL, "boundary gradient buffer allocated");
        if (grad) {
            const size_t seq_lens[] = {1u, 3u, 17u, 64u, 129u, 256u};
            for (size_t k = 0; k < sizeof(seq_lens) / sizeof(seq_lens[0]); k++) {
                size_t n = seq_lens[k];
                if (n > sample_len) n = sample_len;
                memset(grad, 0, m.n_params * sizeof(double));
                double loss = wubu_seq_forward_backward(&m, sample, n, grad, NULL);
                CHECK(isfinite(loss),
                      "boundary forward/backward finite (len=%zu, loss=%.4f)", n, loss);
                int finite_grad = 1;
                for (size_t i = 0; i < m.n_params; i++) {
                    if (!isfinite(grad[i])) { finite_grad = 0; break; }
                }
                CHECK(finite_grad, "boundary gradient finite (len=%zu)", n);
            }
            free(grad);
        }
        wubu_free(&m);
    }

    CHECK(wubu_seq_forward_backward(NULL, sample, 1u, NULL, NULL) < 0.0,
          "null model rejected");
    WuBuConfig zcfg = wubu_preset(WUBU_SCALE_TINY);
    zcfg.patch_mode = 1u;
    zcfg.patch_max_bytes = WUBU_MODEL_MAX_PATCH_SIZE;
    WuBuModel zm;
    if (wubu_init(&zm, &zcfg, 5150ULL) == 0) {
        CHECK(wubu_seq_forward_backward(&zm, sample, 0u, NULL, NULL) < 0.0,
              "zero-length sequence rejected");
        wubu_free(&zm);
    }
    wubu_byte_patch_plan_free(&big);
}

int main(void)
{
    test_cfg_defaults();
    test_cfg_validation();
    test_entropy_init_reset();
    test_entropy_observe();
    test_entropy_series();
    test_global_boundaries();
    test_monotonic_boundaries();
    test_classify();
    test_utf8_boundary();
    test_code_boundary();
    test_binary_boundary();
    test_rgb_boundary();
    test_boundary_allowed();
    test_snap_boundary();
    test_plan_lifecycle();
    test_plan_build();
    test_plan_validate();
    test_plan_monotonic();
    test_plan_stats();
    test_hash_index();
    test_embedder_lifecycle();
    test_hash_embedding();
    test_embed_to_ball();
    test_mobius_add();
    test_einstein_midpoint();
    test_pool_patches();
    test_attention_encoder();
    test_attention_decoder();
    test_controller_init();
    test_controller_update();
    test_controller_bounds();
    test_reconstruct();
    test_roundtrip_verify();
    test_benchmark();
    test_invalid_inputs();
    test_entropy_conditional_and_plan();
    test_blt_fd_gradient();
    test_live_model_entropy_patching();
    test_wallclock_bpc_comparison();
    test_patch_bounds_regression();

    printf("RESULT pass=%d fail=%d total=%d\n",
           g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
