#include "wubu_byte_patch.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define BP_X86_DISPATCH 1
#include <immintrin.h>
#else
#define BP_X86_DISPATCH 0
#endif

static int bp_isa_level(void)
{
#if BP_X86_DISPATCH
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq")) {
        return 2;
    }
    if (__builtin_cpu_supports("avx2")) return 1;
#endif
    return 0;
}

static int bp_finite_array(const double *values, size_t count)
{
    if (!values) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static inline double bp_fast_log2(double value)
{
    if (!(value > 0.0)) return value == 0.0 ? -INFINITY : NAN;
    if (!isfinite(value)) return value;
    union {
        double d;
        uint64_t u;
    } bits;
    bits.d = value;
    int exponent = (int)((bits.u >> 52) & 0x7FFu) - 1023;
    bits.u = (bits.u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double t = bits.d - 1.0;
    double poly = -0.025123260075040833;
    poly = poly * t + 0.11929850258347684;
    poly = poly * t + -0.2746236891052708;
    poly = poly * t + 0.45552740718882556;
    poly = poly * t + -0.71755798306958807;
    poly = poly * t + 1.4424753308490672;
    poly = poly * t + 2.1230900669901733e-06;
    return (double)exponent + poly;
}

static inline double bp_log2_one_plus(double x)
{
    double polynomial = x * (1.4426950408889634 +
                        x * (-0.7213475204444817 +
                        x * 0.4808983469629878));
    return polynomial;
}

static double bp_norm(const double *values, uint32_t dim)
{
    double maximum = 0.0;
    for (uint32_t index = 0; index < dim; index++) {
        double magnitude = fabs(values[index]);
        if (!isfinite(magnitude)) return magnitude;
        if (magnitude > maximum) maximum = magnitude;
    }
    if (maximum == 0.0) return 0.0;
    double inverse = 1.0 / maximum;
    double sum = 0.0;
    for (uint32_t index = 0; index < dim; index++) {
        double scaled = values[index] * inverse;
        sum += scaled * scaled;
    }
    return maximum * sqrt(sum);
}

static double bp_dot(const double *left, const double *right, uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t index = 0; index < dim; index++) {
        sum += left[index] * right[index];
    }
    return sum;
}

static double bp_reduce_sum_scalar(const double *values, size_t count)
{
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) sum += values[index];
    return sum;
}

#if BP_X86_DISPATCH
__attribute__((target("avx2")))
static double bp_reduce_sum_avx2(const double *values, size_t count)
{
    __m256d accumulator = _mm256_setzero_pd();
    size_t index = 0u;
    for (; index + 4u <= count; index += 4u) {
        accumulator = _mm256_add_pd(accumulator,
                                    _mm256_loadu_pd(values + index));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, accumulator);
    double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; index < count; index++) sum += values[index];
    return sum;
}

__attribute__((target("avx512f")))
static double bp_reduce_sum_avx512(const double *values, size_t count)
{
    __m512d accumulator = _mm512_setzero_pd();
    size_t index = 0u;
    for (; index + 8u <= count; index += 8u) {
        accumulator = _mm512_add_pd(accumulator,
                                    _mm512_loadu_pd(values + index));
    }
    double sum = _mm512_reduce_add_pd(accumulator);
    for (; index < count; index++) sum += values[index];
    return sum;
}

__attribute__((target("avx2")))
static double bp_reduce_sumsq_avx2(const double *values, size_t count)
{
    __m256d accumulator = _mm256_setzero_pd();
    size_t index = 0u;
    for (; index + 4u <= count; index += 4u) {
        __m256d lane = _mm256_loadu_pd(values + index);
        accumulator = _mm256_add_pd(accumulator,
                                    _mm256_mul_pd(lane, lane));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, accumulator);
    double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; index < count; index++) sum += values[index] * values[index];
    return sum;
}

__attribute__((target("avx512f")))
static double bp_reduce_sumsq_avx512(const double *values, size_t count)
{
    __m512d accumulator = _mm512_setzero_pd();
    size_t index = 0u;
    for (; index + 8u <= count; index += 8u) {
        __m512d lane = _mm512_loadu_pd(values + index);
        accumulator = _mm512_add_pd(accumulator,
                                    _mm512_mul_pd(lane, lane));
    }
    double sum = _mm512_reduce_add_pd(accumulator);
    for (; index < count; index++) sum += values[index] * values[index];
    return sum;
}

__attribute__((target("avx512f,avx512dq")))
static inline __m512d bp_log2_pd_avx512(__m512d value)
{
    __m512i bits = _mm512_castpd_si512(value);
    __m512i exponent_bits = _mm512_and_si512(_mm512_srli_epi64(bits, 52),
                                             _mm512_set1_epi64(0x7FF));
    __m512d exponent = _mm512_cvtepi64_pd(
        _mm512_sub_epi64(exponent_bits, _mm512_set1_epi64(1023)));
    __m512i mantissa_bits = _mm512_or_si512(
        _mm512_and_si512(bits, _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL)),
        _mm512_set1_epi64(0x3FF0000000000000LL));
    __m512d t = _mm512_sub_pd(_mm512_castsi512_pd(mantissa_bits),
                              _mm512_set1_pd(1.0));
    __m512d poly = _mm512_set1_pd(-0.025123260075040833);
    poly = _mm512_fmadd_pd(poly, t, _mm512_set1_pd(0.11929850258347684));
    poly = _mm512_fmadd_pd(poly, t, _mm512_set1_pd(-0.2746236891052708));
    poly = _mm512_fmadd_pd(poly, t, _mm512_set1_pd(0.45552740718882556));
    poly = _mm512_fmadd_pd(poly, t, _mm512_set1_pd(-0.71755798306958807));
    poly = _mm512_fmadd_pd(poly, t, _mm512_set1_pd(1.4424753308490672));
    poly = _mm512_fmadd_pd(poly, t, _mm512_set1_pd(2.1230900669901733e-06));
    return _mm512_add_pd(exponent, poly);
}

__attribute__((target("avx512f,avx512dq")))
static double bp_conditional_row_entropy_avx512(const uint32_t *row,
                                                const double *unigram,
                                                double base_scale,
                                                double inverse_denom)
{
    __m512d accumulator = _mm512_setzero_pd();
    __m512d scale = _mm512_set1_pd(base_scale);
    __m512d inverse = _mm512_set1_pd(inverse_denom);
    __m512d cutoff = _mm512_set1_pd(1e-15);
    for (size_t index = 0u; index < 256u; index += 8u) {
        __m256i counts32 =
            _mm256_loadu_si256((const __m256i *)(row + index));
        __m512d counts = _mm512_cvtepi32_pd(counts32);
        __m512d unigram_lane = _mm512_loadu_pd(unigram + index);
        __m512d weight = _mm512_fmadd_pd(scale, unigram_lane, counts);
        __m512d probability = _mm512_mul_pd(weight, inverse);
        __mmask8 positive = _mm512_cmp_pd_mask(probability, cutoff,
                                               _CMP_GT_OQ);
        __m512d log_lane = bp_log2_pd_avx512(probability);
        __m512d term = _mm512_mul_pd(probability, log_lane);
        accumulator = _mm512_mask_sub_pd(accumulator, positive,
                                         accumulator, term);
    }
    return _mm512_reduce_add_pd(accumulator);
}

__attribute__((target("avx2")))
static inline __m256d bp_log2_pd_avx2(__m256d value)
{
    __m256i bits = _mm256_castpd_si256(value);
    __m256i exponent_bits = _mm256_and_si256(_mm256_srli_epi64(bits, 52),
                                             _mm256_set1_epi64x(0x7FF));
    __m256i packed = _mm256_permutevar8x32_epi32(
        exponent_bits, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));
    __m256d exponent = _mm256_sub_pd(
        _mm256_cvtepi32_pd(_mm256_castsi256_si128(packed)),
        _mm256_set1_pd(1023.0));
    __m256i mantissa_bits = _mm256_or_si256(
        _mm256_and_si256(bits,
                         _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
        _mm256_set1_epi64x(0x3FF0000000000000LL));
    __m256d t = _mm256_sub_pd(_mm256_castsi256_pd(mantissa_bits),
                              _mm256_set1_pd(1.0));
    __m256d poly = _mm256_set1_pd(-0.025123260075040833);
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t),
                         _mm256_set1_pd(0.11929850258347684));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t),
                         _mm256_set1_pd(-0.2746236891052708));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t),
                         _mm256_set1_pd(0.45552740718882556));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t),
                         _mm256_set1_pd(-0.71755798306958807));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t),
                         _mm256_set1_pd(1.4424753308490672));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t),
                         _mm256_set1_pd(2.1230900669901733e-06));
    return _mm256_add_pd(exponent, poly);
}

__attribute__((target("avx2")))
static double bp_conditional_row_entropy_avx2(const uint32_t *row,
                                              const double *unigram,
                                              double base_scale,
                                              double inverse_denom)
{
    __m256d accumulator = _mm256_setzero_pd();
    __m256d scale = _mm256_set1_pd(base_scale);
    __m256d inverse = _mm256_set1_pd(inverse_denom);
    __m256d cutoff = _mm256_set1_pd(1e-15);
    for (size_t index = 0u; index < 256u; index += 4u) {
        __m128i counts32 = _mm_loadu_si128((const __m128i *)(row + index));
        __m256d counts = _mm256_cvtepi32_pd(counts32);
        __m256d unigram_lane = _mm256_loadu_pd(unigram + index);
        __m256d weight = _mm256_add_pd(counts,
                                       _mm256_mul_pd(scale, unigram_lane));
        __m256d probability = _mm256_mul_pd(weight, inverse);
        __m256d positive = _mm256_cmp_pd(probability, cutoff, _CMP_GT_OQ);
        __m256d log_lane = bp_log2_pd_avx2(probability);
        __m256d term = _mm256_and_pd(_mm256_mul_pd(probability, log_lane),
                                     positive);
        accumulator = _mm256_sub_pd(accumulator, term);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, accumulator);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}
#endif

static double bp_reduce_sum(const double *values, size_t count)
{
#if BP_X86_DISPATCH
    int level = bp_isa_level();
    if (level == 2) return bp_reduce_sum_avx512(values, count);
    if (level == 1) return bp_reduce_sum_avx2(values, count);
#endif
    return bp_reduce_sum_scalar(values, count);
}

static double bp_reduce_sumsq(const double *values, size_t count)
{
#if BP_X86_DISPATCH
    int level = bp_isa_level();
    if (level == 2) return bp_reduce_sumsq_avx512(values, count);
    if (level == 1) return bp_reduce_sumsq_avx2(values, count);
#endif
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        sum += values[index] * values[index];
    }
    return sum;
}

static void bp_jump_stats_scalar(const double *entropy, size_t len,
                                 double *out_sum, double *out_sumsq)
{
    double sum = 0.0;
    double sumsq = 0.0;
    for (size_t index = 1u; index < len; index++) {
        double delta = entropy[index] - entropy[index - 1u];
        if (delta < 0.0) delta = 0.0;
        sum += delta;
        sumsq += delta * delta;
    }
    *out_sum = sum;
    *out_sumsq = sumsq;
}

#if BP_X86_DISPATCH
__attribute__((target("avx2")))
static void bp_jump_stats_avx2(const double *entropy, size_t len,
                               double *out_sum, double *out_sumsq)
{
    __m256d sum_lane = _mm256_setzero_pd();
    __m256d sumsq_lane = _mm256_setzero_pd();
    __m256d zero = _mm256_setzero_pd();
    size_t index = 1u;
    for (; index + 4u <= len; index += 4u) {
        __m256d current = _mm256_loadu_pd(entropy + index);
        __m256d previous = _mm256_loadu_pd(entropy + index - 1u);
        __m256d delta = _mm256_max_pd(_mm256_sub_pd(current, previous), zero);
        sum_lane = _mm256_add_pd(sum_lane, delta);
        sumsq_lane = _mm256_add_pd(sumsq_lane, _mm256_mul_pd(delta, delta));
    }
    double sums[4];
    double sumsqs[4];
    _mm256_storeu_pd(sums, sum_lane);
    _mm256_storeu_pd(sumsqs, sumsq_lane);
    double sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    double sumsq = (sumsqs[0] + sumsqs[1]) + (sumsqs[2] + sumsqs[3]);
    for (; index < len; index++) {
        double delta = entropy[index] - entropy[index - 1u];
        if (delta < 0.0) delta = 0.0;
        sum += delta;
        sumsq += delta * delta;
    }
    *out_sum = sum;
    *out_sumsq = sumsq;
}

__attribute__((target("avx512f")))
static void bp_jump_stats_avx512(const double *entropy, size_t len,
                                 double *out_sum, double *out_sumsq)
{
    __m512d sum_lane = _mm512_setzero_pd();
    __m512d sumsq_lane = _mm512_setzero_pd();
    __m512d zero = _mm512_setzero_pd();
    size_t index = 1u;
    for (; index + 8u <= len; index += 8u) {
        __m512d current = _mm512_loadu_pd(entropy + index);
        __m512d previous = _mm512_loadu_pd(entropy + index - 1u);
        __m512d delta = _mm512_max_pd(_mm512_sub_pd(current, previous), zero);
        sum_lane = _mm512_add_pd(sum_lane, delta);
        sumsq_lane = _mm512_fmadd_pd(delta, delta, sumsq_lane);
    }
    double sum = _mm512_reduce_add_pd(sum_lane);
    double sumsq = _mm512_reduce_add_pd(sumsq_lane);
    for (; index < len; index++) {
        double delta = entropy[index] - entropy[index - 1u];
        if (delta < 0.0) delta = 0.0;
        sum += delta;
        sumsq += delta * delta;
    }
    *out_sum = sum;
    *out_sumsq = sumsq;
}
#endif

static void bp_jump_stats(const double *entropy, size_t len,
                          double *out_sum, double *out_sumsq)
{
    if (len < 2u) {
        *out_sum = 0.0;
        *out_sumsq = 0.0;
        return;
    }
#if BP_X86_DISPATCH
    int level = bp_isa_level();
    if (level == 2) {
        bp_jump_stats_avx512(entropy, len, out_sum, out_sumsq);
        return;
    }
    if (level == 1) {
        bp_jump_stats_avx2(entropy, len, out_sum, out_sumsq);
        return;
    }
#endif
    bp_jump_stats_scalar(entropy, len, out_sum, out_sumsq);
}

static size_t bp_block_bytes(const WuBuBytePatchCfg *cfg)
{
    size_t block = 64u * (size_t)cfg->target_patch_bytes;
    if (block < 64u) block = 64u;
    return block;
}

static void bp_byte_histogram(const WuBuBytePatchCfg *cfg,
                              const uint8_t *data, size_t len,
                              uint64_t out_counts[256])
{
    memset(out_counts, 0, 256u * sizeof(uint64_t));
    if (!data || len == 0u) return;
    uint64_t banks[4][256];
    memset(banks, 0, sizeof(banks));
    size_t block = bp_block_bytes(cfg);
    size_t index = 0u;
    while (index < len) {
        size_t end = index + block;
        if (end > len) end = len;
        for (; index + 4u <= end; index += 4u) {
            banks[0][data[index]]++;
            banks[1][data[index + 1u]]++;
            banks[2][data[index + 2u]]++;
            banks[3][data[index + 3u]]++;
        }
        for (; index < end; index++) banks[0][data[index]]++;
    }
    for (size_t bank = 0u; bank < 4u; bank++) {
        for (size_t value = 0u; value < 256u; value++) {
            out_counts[value] += banks[bank][value];
        }
    }
}

static void bp_clamp_ball(const WuBuBytePatchCfg *cfg, double *point)
{
    if (!cfg || !point) return;
    double sqrt_curvature = sqrt(cfg->curvature);
    if (!isfinite(sqrt_curvature) || sqrt_curvature <= 0.0) return;
    double radius = bp_norm(point, cfg->dim);
    if (!isfinite(radius)) {
        for (uint32_t index = 0; index < cfg->dim; index++) point[index] = 0.0;
        return;
    }
    double limit = cfg->max_norm_ratio / sqrt_curvature;
    if (!isfinite(limit) || !(limit > cfg->eps)) limit = cfg->eps;
    if (radius > limit && radius > cfg->eps) {
        double scale = limit / radius;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            point[index] *= scale;
            if (!isfinite(point[index])) point[index] = 0.0;
        }
    }
}

static uint64_t bp_mix64(uint64_t value)
{
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

static uint64_t bp_random_next(uint64_t *state)
{
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * 0x2545F4914F6CDD1DULL;
}

static double bp_random_signed(uint64_t *state)
{
    uint64_t bits = bp_random_next(state) >> 11;
    double unit = (double)bits * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static int bp_is_code_symbol(uint8_t value)
{
    switch (value) {
    case ';': case '{': case '}': case '(': case ')':
    case '[': case ']': case '=': case '<': case '>':
    case '#': case '/': case '*': case '+': case '-':
    case '_': case ',': case ':':
        return 1;
    default:
        return 0;
    }
}

static int bp_utf8_sequence_length(uint8_t lead)
{
    if (lead < 0x80u) return 1;
    if (lead >= 0xC2u && lead <= 0xDFu) return 2;
    if (lead >= 0xE0u && lead <= 0xEFu) return 3;
    if (lead >= 0xF0u && lead <= 0xF4u) return 4;
    return 0;
}

static int bp_valid_utf8(const uint8_t *data, size_t len)
{
    size_t index = 0;
    while (index < len) {
        uint8_t lead = data[index];
        if (lead < 0x80u) {
            index++;
            continue;
        }
        int need = bp_utf8_sequence_length(lead);
        if (need < 2 || (size_t)need > len - index) return 0;
        uint32_t codepoint;
        if (need == 2) codepoint = (uint32_t)(lead & 0x1Fu);
        else if (need == 3) codepoint = (uint32_t)(lead & 0x0Fu);
        else codepoint = (uint32_t)(lead & 0x07u);
        for (int offset = 1; offset < need; offset++) {
            uint8_t continuation = data[index + (size_t)offset];
            if ((continuation & 0xC0u) != 0x80u) return 0;
            codepoint = (codepoint << 6) | (uint32_t)(continuation & 0x3Fu);
        }
        if (need == 2 && codepoint < 0x80u) return 0;
        if (need == 3 && codepoint < 0x800u) return 0;
        if (need == 4 && codepoint < 0x10000u) return 0;
        if (codepoint > 0x10FFFFu) return 0;
        if (codepoint >= 0xD800u && codepoint <= 0xDFFFu) return 0;
        index += (size_t)need;
    }
    return 1;
}

static uint64_t bp_hash_bytes(const uint8_t *data, size_t len)
{
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (size_t index = 0; index < len; index++) {
        hash ^= (uint64_t)data[index];
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

void wubu_byte_patch_default_cfg(WuBuBytePatchCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = 16u;
    cfg->ngram_order = 3u;
    cfg->hash_buckets = 256u;
    cfg->hash_salt = 0x9E3779B97F4A7C15ULL;
    cfg->hash_weight = 1.0;

    cfg->min_patch_bytes = 4u;
    cfg->target_patch_bytes = 16u;
    cfg->max_patch_bytes = 64u;

    cfg->curvature = 1.0;
    cfg->max_norm_ratio = 0.85;
    cfg->eps = 1e-12;

    cfg->entropy_smoothing = 0.25;
    cfg->entropy_jump_sigma = 1.0;
    cfg->entropy_jump_min_bits = 0.25;
    cfg->entropy_threshold_bits = 3.5;
    cfg->entropy_prior_weight = 8.0;

    cfg->code_symbol_ratio = 0.05;
    cfg->utf8_printable_ratio = 0.85;
    cfg->binary_control_ratio = 0.10;

    cfg->attention_temperature = 1.0;
    cfg->attention_window = 0u;
    cfg->pooling_temperature = 1.0;

    cfg->controller_rate = 0.25;

    cfg->class_flags = (uint32_t)(WUBU_CLASS_FLAG_TEXT |
                                  WUBU_CLASS_FLAG_CODE |
                                  WUBU_CLASS_FLAG_BINARY |
                                  WUBU_CLASS_FLAG_RGB);
    cfg->binary_alignment = 4u;
    cfg->rgb_channels = 3u;

    cfg->init_scale = 0.5;
    cfg->seed = 0x123456789ABCDEFULL;
}

int wubu_byte_patch_cfg_validate(const WuBuBytePatchCfg *cfg)
{
    if (!cfg) return -1;
    if (cfg->dim == 0u || cfg->ngram_order == 0u) return -1;
    if (cfg->hash_buckets == 0u) return -1;
    if (cfg->min_patch_bytes == 0u) return -1;
    if (cfg->min_patch_bytes > cfg->target_patch_bytes) return -1;
    if (cfg->target_patch_bytes > cfg->max_patch_bytes) return -1;
    if (!isfinite(cfg->hash_weight) || cfg->hash_weight < 0.0) return -1;
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) return -1;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0) ||
        !isfinite(cfg->max_norm_ratio)) return -1;
    if (!(cfg->eps > 0.0) || !isfinite(cfg->eps)) return -1;
    if (!(cfg->entropy_smoothing > 0.0 &&
          cfg->entropy_smoothing <= 1.0) ||
        !isfinite(cfg->entropy_smoothing)) return -1;
    if (!(cfg->entropy_jump_sigma >= 0.0) ||
        !isfinite(cfg->entropy_jump_sigma)) return -1;
    if (!(cfg->entropy_jump_min_bits >= 0.0) ||
        !isfinite(cfg->entropy_jump_min_bits)) return -1;
    if (!(cfg->entropy_threshold_bits >= 0.0) ||
        !isfinite(cfg->entropy_threshold_bits)) return -1;
    if (!(cfg->entropy_prior_weight > 0.0) ||
        !isfinite(cfg->entropy_prior_weight)) return -1;
    if (!(cfg->code_symbol_ratio >= 0.0 &&
          cfg->code_symbol_ratio <= 1.0)) return -1;
    if (!(cfg->utf8_printable_ratio >= 0.0 &&
          cfg->utf8_printable_ratio <= 1.0)) return -1;
    if (!(cfg->binary_control_ratio >= 0.0 &&
          cfg->binary_control_ratio <= 1.0)) return -1;
    if (!(cfg->attention_temperature > 0.0) ||
        !isfinite(cfg->attention_temperature)) return -1;
    if (!(cfg->pooling_temperature > 0.0) ||
        !isfinite(cfg->pooling_temperature)) return -1;
    if (!(cfg->controller_rate > 0.0) ||
        !isfinite(cfg->controller_rate)) return -1;
    if (cfg->class_flags == 0u ||
        (cfg->class_flags & ~(uint32_t)0xFu) != 0u) return -1;
    if (cfg->binary_alignment == 0u || cfg->rgb_channels == 0u) return -1;
    if (!(cfg->init_scale > 0.0) || !isfinite(cfg->init_scale)) return -1;
    return 0;
}

void wubu_byte_patch_entropy_init(WuBuByteEntropyModel *model)
{
    if (!model) return;
    memset(model, 0, sizeof(*model));
}

void wubu_byte_patch_entropy_reset(WuBuByteEntropyModel *model)
{
    wubu_byte_patch_entropy_init(model);
}

int wubu_byte_patch_entropy_observe(WuBuByteEntropyModel *model,
                                    const WuBuBytePatchCfg *cfg,
                                    uint8_t byte, double *surprise_out)
{
    if (!model || !cfg) return -1;
    if (!(cfg->eps > 0.0) || !isfinite(cfg->eps)) return -1;
    if (!isfinite(model->bits) || !isfinite(model->ema_bits)) return -1;
    double denominator = (double)model->total + 256.0 * cfg->eps;
    if (!(denominator > 0.0) || !isfinite(denominator)) return -1;
    double probability = ((double)model->counts[byte] + cfg->eps) /
                         denominator;
    double surprise = -bp_fast_log2(probability);
    if (!isfinite(surprise) || surprise < 0.0) surprise = 0.0;
    if (surprise_out) *surprise_out = surprise;

    double old_total = (double)model->total;
    double sum_clogc = 0.0;
    if (model->total > 0u) {
        sum_clogc = old_total * (bp_fast_log2(old_total) - model->bits);
        if (!isfinite(sum_clogc)) sum_clogc = 0.0;
    }
    uint64_t old_count = model->counts[byte];
    uint64_t new_count = old_count + 1u;
    double old_term = old_count > 0u
        ? (double)old_count * bp_fast_log2((double)old_count) : 0.0;
    double new_term = (double)new_count * bp_fast_log2((double)new_count);
    sum_clogc += new_term - old_term;
    model->counts[byte] = new_count;
    model->total += 1u;
    double total = (double)model->total;
    double entropy = bp_fast_log2(total) - sum_clogc / total;
    if (!isfinite(entropy) || entropy < 0.0) entropy = 0.0;
    if (entropy > 8.0) entropy = 8.0;
    model->previous_bits = model->bits;
    model->bits = entropy;
    if (model->steps == 0u) {
        model->ema_bits = entropy;
    } else {
        model->ema_bits += cfg->entropy_smoothing *
                           (entropy - model->ema_bits);
        if (!isfinite(model->ema_bits)) model->ema_bits = entropy;
    }
    model->last_jump = entropy - model->previous_bits;
    model->steps++;
    return 0;
}

double wubu_byte_patch_entropy_bits(const WuBuByteEntropyModel *model)
{
    return model ? model->bits : 0.0;
}

double wubu_byte_patch_entropy_ema(const WuBuByteEntropyModel *model)
{
    return model ? model->ema_bits : 0.0;
}

int wubu_byte_patch_entropy_series(const WuBuBytePatchCfg *cfg,
                                   const uint8_t *data, size_t len,
                                   double *out_entropy, double *out_surprise)
{
    if (!cfg || (len > 0u && !data)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (len > 0u && !out_entropy) return -1;
    if (len == 0u) return 0;

    double log2_int[257];
    log2_int[0] = 0.0;
    for (uint32_t value = 1u; value <= 256u; value++) {
        log2_int[value] = log2((double)value);
    }
    uint64_t counts[256];
    double terms[256];
    double log2_counts[256];
    memset(counts, 0, sizeof(counts));
    memset(terms, 0, sizeof(terms));
    memset(log2_counts, 0, sizeof(log2_counts));
    uint64_t total = 0u;
    double log2_total = 0.0;
    double sum_clogc = 0.0;
    const double eps = cfg->eps;

    for (size_t index = 0; index < len; index++) {
        uint8_t byte = data[index];
        if (out_surprise) {
            double denominator = (double)total + 256.0 * eps;
            double probability = ((double)counts[byte] + eps) / denominator;
            double surprise = -bp_fast_log2(probability);
            if (!isfinite(surprise) || surprise < 0.0) surprise = 0.0;
            out_surprise[index] = surprise;
        }
        uint64_t old_count = counts[byte];
        uint64_t next_count = old_count + 1u;
        double next_log2_count;
        if (old_count == 0u) {
            next_log2_count = 0.0;
        } else if (old_count < 256u) {
            next_log2_count = log2_int[next_count];
        } else {
            next_log2_count = log2_counts[byte] +
                              bp_log2_one_plus(1.0 / (double)old_count);
        }
        double next_term = (double)next_count * next_log2_count;
        sum_clogc += next_term - terms[byte];
        terms[byte] = next_term;
        log2_counts[byte] = next_log2_count;
        counts[byte] = next_count;

        uint64_t old_total = total;
        uint64_t next_total = old_total + 1u;
        double next_log2_total;
        if (old_total == 0u) {
            next_log2_total = 0.0;
        } else if (old_total < 256u) {
            next_log2_total = log2_int[next_total];
        } else {
            next_log2_total = log2_total +
                              bp_log2_one_plus(1.0 / (double)old_total);
        }
        total = next_total;
        log2_total = next_log2_total;

        double entropy = next_log2_total - sum_clogc / (double)next_total;
        if (!isfinite(entropy) || entropy < 0.0) entropy = 0.0;
        if (entropy > 8.0) entropy = 8.0;
        out_entropy[index] = entropy;
    }
    return 0;
}

static double bp_jump_value(const double *entropy, size_t index)
{
    double delta = entropy[index] - entropy[index - 1u];
    return delta > 0.0 ? delta : 0.0;
}

static double bp_jump_threshold(const WuBuBytePatchCfg *cfg,
                                const double *entropy, size_t len)
{
    if (!cfg || !entropy || len < 3u) return cfg ? cfg->entropy_jump_min_bits : 0.0;
    double sum = 0.0;
    double sumsq = 0.0;
    bp_jump_stats(entropy, len, &sum, &sumsq);
    double count = (double)(len - 1u);
    double mean = sum / count;
    double variance = sumsq / count - mean * mean;
    if (!(variance >= 0.0) || !isfinite(variance)) variance = 0.0;
    double stddev = sqrt(variance);
    double threshold = mean + cfg->entropy_jump_sigma * stddev;
    if (!isfinite(threshold) || threshold < cfg->entropy_jump_min_bits) {
        threshold = cfg->entropy_jump_min_bits;
    }
    return threshold;
}

static int bp_global_boundaries_from_entropy(const WuBuBytePatchCfg *cfg,
                                             const double *entropy, size_t len,
                                             uint32_t *out_positions,
                                             size_t capacity,
                                             size_t *out_count)
{
    if (!cfg || !entropy || !out_count) return -1;
    if (capacity > 0u && !out_positions) return -1;
    *out_count = 0u;
    if (len < 3u) return 0;

    double threshold = bp_jump_threshold(cfg, entropy, len);
    size_t found = 0u;
    for (size_t index = 1u; index + 1u < len; index++) {
        double jump = bp_jump_value(entropy, index);
        if (jump >= threshold && jump >= cfg->entropy_jump_min_bits) {
            if (found < capacity) {
                out_positions[found] = (uint32_t)(index + 1u);
            }
            found++;
        }
    }
    *out_count = found;
    if (found > capacity) return -1;
    return 0;
}

static int bp_monotonic_filter_stream(const WuBuBytePatchCfg *cfg,
                                      const double *entropy, size_t len,
                                      double threshold,
                                      uint32_t *out_positions,
                                      size_t capacity, size_t *out_count)
{
    if (!cfg || !entropy || !out_count) return -1;
    if (capacity > 0u && !out_positions) return -1;
    *out_count = 0u;
    if (len < 3u) return 0;
    if (threshold < cfg->entropy_jump_min_bits) {
        threshold = cfg->entropy_jump_min_bits;
    }
    size_t accepted = 0u;
    uint32_t last = 0u;
    size_t min_length = (size_t)cfg->min_patch_bytes;
    for (size_t index = 1u; index + 1u < len; index++) {
        double jump = bp_jump_value(entropy, index);
        if (jump < threshold) continue;
        uint32_t position = (uint32_t)(index + 1u);
        if (position == 0u || (size_t)position >= len) continue;
        if (accepted > 0u && position - last < cfg->min_patch_bytes) continue;
        if (len - (size_t)position < min_length) continue;
        if (accepted < capacity) out_positions[accepted] = position;
        last = position;
        accepted++;
    }
    *out_count = accepted;
    if (accepted > capacity) return -1;
    return 0;
}

int wubu_byte_patch_entropy_global_boundaries(
    const WuBuBytePatchCfg *cfg, const uint8_t *data, size_t len,
    uint32_t *out_positions, size_t capacity, size_t *out_count)
{
    if (!cfg || !out_count || (len > 0u && !data)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (len > (size_t)UINT32_MAX) return -1;
    if (capacity > 0u && !out_positions) return -1;
    *out_count = 0u;
    if (len < 3u) return 0;

    if (len > SIZE_MAX / sizeof(double)) return -1;
    double *entropy = (double *)malloc(len * sizeof(double));
    if (!entropy) return -1;
    if (wubu_byte_patch_entropy_series(cfg, data, len, entropy, NULL) != 0 ||
        !bp_finite_array(entropy, len)) {
        free(entropy);
        return -1;
    }
    int status = bp_global_boundaries_from_entropy(cfg, entropy, len,
                                                   out_positions, capacity,
                                                   out_count);
    free(entropy);
    return status;
}

static int bp_u32_compare(const void *left, const void *right)
{
    uint32_t a = *(const uint32_t *)left;
    uint32_t b = *(const uint32_t *)right;
    return (a > b) - (a < b);
}

int wubu_byte_patch_entropy_monotonic_boundaries(
    const WuBuBytePatchCfg *cfg, const uint32_t *positions, size_t count,
    size_t len, uint32_t *out_positions, size_t capacity, size_t *out_count)
{
    if (!cfg || !out_count || (count > 0u && !positions)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (capacity > 0u && !out_positions) return -1;
    *out_count = 0u;
    if (count == 0u || len == 0u || len > (size_t)UINT32_MAX) return 0;
    uint32_t *sorted = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (!sorted) return -1;
    memcpy(sorted, positions, count * sizeof(uint32_t));
    qsort(sorted, count, sizeof(uint32_t), bp_u32_compare);

    size_t accepted = 0u;
    uint32_t last = 0u;
    for (size_t index = 0u; index < count; index++) {
        uint32_t position = sorted[index];
        if (position == 0u || (size_t)position >= len) continue;
        if (accepted > 0u &&
            position - last < cfg->min_patch_bytes) continue;
        if (len - (size_t)position < (size_t)cfg->min_patch_bytes) continue;
        if (accepted < capacity) out_positions[accepted] = position;
        last = position;
        accepted++;
    }
    free(sorted);
    *out_count = accepted;
    if (accepted > capacity) return -1;
    return 0;
}

static int bp_plan_push(WuBuBytePatchPlan *plan, uint32_t start,
                        uint32_t length, WuBuByteClass byte_class,
                        WuBuBoundaryKind boundary, double entropy_bits,
                        double boundary_score);

static uint64_t bp_context_hash(const uint8_t *data, size_t pos,
                                uint32_t order, uint64_t salt)
{
    uint64_t hash = 0xCBF29CE484222325ULL ^ salt;
    size_t start = (pos > (size_t)order) ? (pos - (size_t)order) : 0u;
    for (size_t index = start; index < pos; index++) {
        hash ^= (uint64_t)data[index];
        hash *= 0x100000001B3ULL;
    }
    return bp_mix64(hash);
}

int wubu_byte_patch_entropy_conditional_series(
    const WuBuBytePatchCfg *cfg, const uint8_t *data, size_t len,
    double *out_entropy)
{
    if (!cfg || (len > 0u && (!data || !out_entropy))) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (len == 0u) return 0;

    uint32_t order = cfg->ngram_order ? cfg->ngram_order : 1u;
    uint32_t buckets = cfg->hash_buckets ? cfg->hash_buckets : 256u;
    if (len > SIZE_MAX / (size_t)buckets) return -1;
    if ((size_t)buckets * 256u > SIZE_MAX / sizeof(uint32_t)) return -1;
    uint32_t *counts = (uint32_t *)calloc((size_t)buckets * 256u,
                                          sizeof(uint32_t));
    uint64_t *totals = (uint64_t *)calloc((size_t)buckets, sizeof(uint64_t));
    double unigram[256];
    for (size_t v = 0; v < 256u; v++) unigram[v] = 0.0;
    uint8_t active[256];
    size_t active_count = 0u;
    double unigram_total = 0.0;
    if (!counts || !totals) {
        free(counts);
        free(totals);
        return -1;
    }

    const double prior = cfg->entropy_prior_weight;
#if BP_X86_DISPATCH
    __builtin_cpu_init();
    int use_avx512 = __builtin_cpu_supports("avx512f") &&
                     __builtin_cpu_supports("avx512dq");
    int use_avx2 = __builtin_cpu_supports("avx2");
#else
    int use_avx512 = 0;
    int use_avx2 = 0;
#endif
    for (size_t t = 0; t < len; t++) {
        uint32_t bucket = (uint32_t)(bp_context_hash(data, t, order,
                                                      cfg->hash_salt) %
                                     (uint64_t)buckets);
        const uint32_t *row = counts + (size_t)bucket * 256u;
        double total = (double)totals[bucket];
        double denom = total + prior;
        double entropy = 0.0;
        if (unigram_total > 0.0) {
            double base_scale = prior / unigram_total;
            double inverse_denom = 1.0 / denom;
#if BP_X86_DISPATCH
            if (use_avx512) {
                entropy = bp_conditional_row_entropy_avx512(
                    row, unigram, base_scale, inverse_denom);
            } else if (use_avx2) {
                entropy = bp_conditional_row_entropy_avx2(
                    row, unigram, base_scale, inverse_denom);
            } else
#endif
            {
                (void)use_avx512;
                (void)use_avx2;
                for (size_t slot = 0u; slot < active_count; slot++) {
                    size_t v = active[slot];
                    double weight = (double)row[v] + base_scale * unigram[v];
                    double probability = weight * inverse_denom;
                    if (probability > 1e-15) {
                        entropy -= probability * bp_fast_log2(probability);
                    }
                }
            }
        } else {
            entropy = 8.0;
        }
        if (!isfinite(entropy) || entropy < 0.0) entropy = 0.0;
        if (entropy > 8.0) entropy = 8.0;
        out_entropy[t] = entropy;
        uint8_t symbol = data[t];
        counts[(size_t)bucket * 256u + (size_t)symbol]++;
        totals[bucket]++;
        if (unigram[symbol] == 0.0) active[active_count++] = symbol;
        unigram[symbol] += 1.0;
        unigram_total += 1.0;
    }
    free(counts);
    free(totals);
    return 0;
}

typedef struct {
    double *entropy;
    uint32_t *monotonic;
    size_t len;
} BpPlanWorkspace;

static int bp_workspace_init(BpPlanWorkspace *workspace, size_t len,
                             size_t index_arrays)
{
    memset(workspace, 0, sizeof(*workspace));
    if (len == 0u) return 0;
    if (len > SIZE_MAX / sizeof(double)) return -1;
    if (len > SIZE_MAX / sizeof(uint32_t)) return -1;
    if (index_arrays > 2u) return -1;
    size_t entropy_bytes = len * sizeof(double);
    size_t index_bytes = len * sizeof(uint32_t);
    if (index_arrays > 0u && index_bytes > SIZE_MAX / index_arrays) return -1;
    size_t extra_bytes = index_arrays * index_bytes;
    if (entropy_bytes > SIZE_MAX - extra_bytes) return -1;
    unsigned char *raw = (unsigned char *)malloc(entropy_bytes + extra_bytes);
    if (!raw) return -1;
    workspace->entropy = (double *)raw;
    workspace->monotonic = index_arrays > 0u
        ? (uint32_t *)(raw + entropy_bytes) : NULL;
    workspace->len = len;
    return 0;
}

static void bp_workspace_free(BpPlanWorkspace *workspace)
{
    if (!workspace) return;
    free(workspace->entropy);
    memset(workspace, 0, sizeof(*workspace));
}

typedef struct {
    double entropy_weight;
    double class_weight[WUBU_BYTE_CLASS_COUNT];
} BpBoundaryPolicy;

static void bp_policy_init(const WuBuBytePatchCfg *cfg, BpBoundaryPolicy *policy)
{
    memset(policy, 0, sizeof(*policy));
    double denominator = 1.0 + cfg->entropy_jump_sigma +
                         cfg->entropy_threshold_bits;
    if (!(denominator > 0.0) || !isfinite(denominator)) denominator = 1.0;
    policy->entropy_weight = 1.0 / denominator;
    policy->class_weight[WUBU_BYTE_CLASS_TEXT] = cfg->utf8_printable_ratio;
    policy->class_weight[WUBU_BYTE_CLASS_CODE] =
        0.5 * (cfg->code_symbol_ratio + cfg->utf8_printable_ratio);
    policy->class_weight[WUBU_BYTE_CLASS_BINARY] =
        1.0 / (double)cfg->binary_alignment;
    policy->class_weight[WUBU_BYTE_CLASS_PIXEL_RGB] =
        1.0 / (double)cfg->rgb_channels;
}

static void bp_policy_observe(const WuBuBytePatchCfg *cfg,
                              BpBoundaryPolicy *policy,
                              WuBuByteClass byte_class,
                              int snapped, int limit_hit)
{
    if (!cfg || !policy) return;
    if ((int)byte_class < 0 || (int)byte_class >= (int)WUBU_BYTE_CLASS_COUNT) {
        return;
    }
    double rate = cfg->controller_rate;
    if (!(rate > 0.0) || !isfinite(rate)) return;
    double ceiling = cfg->max_norm_ratio;
    if (!(ceiling > 0.0) || !isfinite(ceiling)) ceiling = 1.0;
    double delta = rate * policy->entropy_weight;
    double updated = policy->class_weight[byte_class] +
                     (snapped ? -delta : delta);
    if (!(updated >= 0.0) || !isfinite(updated)) updated = 0.0;
    if (updated > ceiling) updated = ceiling;
    policy->class_weight[byte_class] = updated;
    if (limit_hit) {
        double decayed = policy->entropy_weight * (1.0 - rate);
        if (!(decayed > cfg->eps) || !isfinite(decayed)) decayed = cfg->eps;
        policy->entropy_weight = decayed;
    }
}

static size_t bp_legal_boundary_near(const WuBuBytePatchCfg *cfg,
                                     WuBuByteClass byte_class,
                                     const uint8_t *data, size_t len,
                                     size_t low, size_t high,
                                     size_t candidate)
{
    if (candidate >= len) return len;
    if (low > len) low = len;
    if (high > len) high = len;
    if (high < low) high = low;
    size_t snapped = 0u;
    if (wubu_byte_patch_snap_boundary(cfg, byte_class, data, len, low, high,
                                      candidate, &snapped) == 0 &&
        snapped > 0u && snapped < len &&
        wubu_byte_patch_boundary_allowed(cfg, byte_class, data, len,
                                         snapped) == 1) {
        return snapped;
    }
    if (high < len &&
        wubu_byte_patch_snap_boundary(cfg, byte_class, data, len, low, len,
                                      candidate, &snapped) == 0 &&
        snapped > 0u && snapped < len &&
        wubu_byte_patch_boundary_allowed(cfg, byte_class, data, len,
                                         snapped) == 1) {
        return snapped;
    }
    return len;
}

int wubu_byte_patch_plan_build_entropy(const WuBuBytePatchCfg *cfg,
                                       const uint8_t *data, size_t len,
                                       WuBuByteClass hint,
                                       WuBuBytePatchPlan *plan)
{
    if (!cfg || !plan || (len > 0u && !data)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (len > (size_t)UINT32_MAX) return -1;
    wubu_byte_patch_plan_free(plan);
    if (len == 0u) return 0;

    WuBuByteClass byte_class = WUBU_BYTE_CLASS_TEXT;
    if (wubu_byte_patch_classify(cfg, data, len, hint, &byte_class) != 0) {
        return -1;
    }
    BpPlanWorkspace workspace;
    if (bp_workspace_init(&workspace, len, 0u) != 0) return -1;
    WuBuBytePatchPlan pending;
    wubu_byte_patch_plan_init(&pending);
    int status = -1;

    if (wubu_byte_patch_entropy_conditional_series(cfg, data, len,
                                                   workspace.entropy) != 0) {
        goto done;
    }
    if (!bp_finite_array(workspace.entropy, len)) goto done;

    size_t min_len = (size_t)cfg->min_patch_bytes;
    if (min_len == 0u) min_len = 1u;
    size_t max_len = (size_t)cfg->max_patch_bytes;
    if (max_len < min_len) max_len = min_len;
    double base_threshold = cfg->entropy_threshold_bits;
    if (!isfinite(base_threshold) || base_threshold < 0.0) base_threshold = 0.0;

    BpBoundaryPolicy policy;
    bp_policy_init(cfg, &policy);

    size_t cursor = 0u;
    while (cursor < len) {
        size_t remaining = len - cursor;
        size_t end;
        WuBuBoundaryKind kind = WUBU_BOUNDARY_ADAPTIVE_LIMIT;
        double boundary_score = 0.0;
        size_t proposed_end = len;

        if (remaining <= min_len) {
            end = len;
            kind = WUBU_BOUNDARY_END;
        } else {
            size_t limit = cursor + max_len;
            if (limit > len) limit = len;
            size_t low = cursor + min_len;
            if (low > limit) low = limit;
            double threshold = base_threshold;
            double scale = 1.0 + policy.entropy_weight *
                                 policy.class_weight[byte_class] *
                                 cfg->controller_rate;
            if (isfinite(scale) && scale > 0.0 && scale <= 2.0) {
                threshold *= scale;
            }
            if (!isfinite(threshold) || threshold < 0.0) threshold = 0.0;
            end = 0u;
            for (size_t probe = low; probe < limit; probe++) {
                if (workspace.entropy[probe] >= threshold) {
                    end = probe;
                    boundary_score = workspace.entropy[probe];
                    kind = WUBU_BOUNDARY_ENTROPY_JUMP;
                    break;
                }
            }
            if (end == 0u) {
                end = limit;
                kind = (end == len) ? WUBU_BOUNDARY_END
                                    : WUBU_BOUNDARY_ADAPTIVE_LIMIT;
            }
            proposed_end = end;
            end = bp_legal_boundary_near(cfg, byte_class, data, len,
                                         low, limit, end);
            if (end <= cursor) end = limit > cursor ? limit : len;
            if (end == len) kind = WUBU_BOUNDARY_END;
        }

        double patch_entropy = 0.0;
        for (size_t index = cursor; index < end; index++) {
            patch_entropy += workspace.entropy[index];
        }
        patch_entropy /= (double)(end - cursor);
        if (!isfinite(patch_entropy)) goto done;
        if (bp_plan_push(&pending, (uint32_t)cursor,
                         (uint32_t)(end - cursor), byte_class, kind,
                         patch_entropy, boundary_score) != 0) {
            goto done;
        }
        bp_policy_observe(cfg, &policy, byte_class,
                          end != proposed_end,
                          kind == WUBU_BOUNDARY_ADAPTIVE_LIMIT);
        cursor = end;
    }

    pending.total_bytes = len;
    if (wubu_byte_patch_plan_validate(&pending, len) != 0 ||
        !wubu_byte_patch_plan_is_monotonic(&pending)) {
        goto done;
    }
    plan->patches = pending.patches;
    plan->count = pending.count;
    plan->capacity = pending.capacity;
    plan->total_bytes = pending.total_bytes;
    pending.patches = NULL;
    pending.count = 0u;
    pending.capacity = 0u;
    pending.total_bytes = 0u;
    status = 0;

done:
    if (status != 0) wubu_byte_patch_plan_free(&pending);
    bp_workspace_free(&workspace);
    if (status != 0) wubu_byte_patch_plan_free(plan);
    return status;
}

int wubu_byte_patch_classify(const WuBuBytePatchCfg *cfg,
                             const uint8_t *data, size_t len,
                             WuBuByteClass hint, WuBuByteClass *out_class)
{
    if (!cfg || !out_class || (len > 0u && !data)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (hint != WUBU_BYTE_CLASS_AUTO) {
        if ((int)hint < 0 || (int)hint >= (int)WUBU_BYTE_CLASS_COUNT) return -1;
        *out_class = hint;
        return 0;
    }
    if (len == 0u) {
        *out_class = WUBU_BYTE_CLASS_TEXT;
        return 0;
    }

    uint64_t histogram[256];
    bp_byte_histogram(cfg, data, len, histogram);
    uint64_t printable = 0u;
    uint64_t control = 0u;
    uint64_t code_symbols = 0u;
    for (size_t value = 0u; value < 256u; value++) {
        uint64_t count = histogram[value];
        if (count == 0u) continue;
        if (value >= 0x20u && value <= 0x7Eu) {
            printable += count;
            if (bp_is_code_symbol((uint8_t)value)) code_symbols += count;
        } else if (value == '\n' || value == '\r' || value == '\t') {
            printable += count;
        } else if (value < 0x20u || value == 0x7Fu) {
            control += count;
        }
    }
    double printable_ratio = (double)printable / (double)len;
    double code_ratio = (double)code_symbols / (double)len;
    double control_ratio = (double)control / (double)len;
    int utf8 = bp_valid_utf8(data, len);
    int flags = (int)cfg->class_flags;

    if (utf8 && printable_ratio >= cfg->utf8_printable_ratio) {
        if (code_ratio >= cfg->code_symbol_ratio &&
            (flags & WUBU_CLASS_FLAG_CODE) != 0) {
            *out_class = WUBU_BYTE_CLASS_CODE;
        } else if ((flags & WUBU_CLASS_FLAG_TEXT) != 0) {
            *out_class = WUBU_BYTE_CLASS_TEXT;
        } else {
            *out_class = WUBU_BYTE_CLASS_BINARY;
        }
        return 0;
    }
    if ((flags & WUBU_CLASS_FLAG_RGB) != 0 &&
        len % (size_t)cfg->rgb_channels == 0u) {
        *out_class = WUBU_BYTE_CLASS_PIXEL_RGB;
        return 0;
    }
    if ((flags & WUBU_CLASS_FLAG_BINARY) != 0) {
        *out_class = WUBU_BYTE_CLASS_BINARY;
        return 0;
    }
    if (control_ratio < cfg->binary_control_ratio &&
        (flags & WUBU_CLASS_FLAG_TEXT) != 0) {
        *out_class = WUBU_BYTE_CLASS_TEXT;
        return 0;
    }
    *out_class = WUBU_BYTE_CLASS_BINARY;
    return 0;
}

int wubu_byte_patch_utf8_boundary(const uint8_t *data, size_t len, size_t pos)
{
    if (pos == 0u || pos >= len) return 1;
    if (!data) return -1;
    if ((data[pos] & 0xC0u) == 0x80u) return 0;
    size_t back = 1u;
    while (back <= 3u && pos >= back &&
           (data[pos - back] & 0xC0u) == 0x80u) {
        back++;
    }
    if (pos >= back) {
        uint8_t lead = data[pos - back];
        int need = bp_utf8_sequence_length(lead);
        if (need > 1 && (size_t)need > back) return 0;
    }
    return 1;
}

int wubu_byte_patch_code_boundary(const uint8_t *data, size_t len, size_t pos)
{
    if (pos == 0u || pos >= len) return 1;
    if (!data) return -1;
    if (!wubu_byte_patch_utf8_boundary(data, len, pos)) return 0;
    uint8_t previous = data[pos - 1u];
    uint8_t next = data[pos];
    if (previous == '\n' || previous == '\r' ||
        previous == ' ' || previous == '\t') return 1;
    if (next == '\n' || next == '\r') return 1;
    if (bp_is_code_symbol(previous)) return 1;
    return 0;
}

int wubu_byte_patch_binary_boundary(const WuBuBytePatchCfg *cfg, size_t pos)
{
    if (!cfg || cfg->binary_alignment == 0u) return -1;
    if (cfg->binary_alignment == 1u) return 1;
    return pos % (size_t)cfg->binary_alignment == 0u;
}

int wubu_byte_patch_rgb_boundary(const WuBuBytePatchCfg *cfg, size_t pos)
{
    if (!cfg || cfg->rgb_channels == 0u) return -1;
    if (cfg->rgb_channels == 1u) return 1;
    return pos % (size_t)cfg->rgb_channels == 0u;
}

int wubu_byte_patch_boundary_allowed(const WuBuBytePatchCfg *cfg,
                                     WuBuByteClass byte_class,
                                     const uint8_t *data, size_t len,
                                     size_t pos)
{
    if (!cfg || pos > len) return -1;
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) return -1;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0) ||
        !isfinite(cfg->max_norm_ratio)) return -1;
    if (!(cfg->eps > 0.0) || !isfinite(cfg->eps)) return -1;
    if (cfg->binary_alignment == 0u || cfg->rgb_channels == 0u) return -1;
    if (pos == 0u || pos == len) return 1;
    if (!data) return -1;
    switch (byte_class) {
    case WUBU_BYTE_CLASS_TEXT:
        return wubu_byte_patch_utf8_boundary(data, len, pos);
    case WUBU_BYTE_CLASS_CODE:
        return wubu_byte_patch_utf8_boundary(data, len, pos) &&
               wubu_byte_patch_code_boundary(data, len, pos);
    case WUBU_BYTE_CLASS_BINARY:
        return wubu_byte_patch_binary_boundary(cfg, pos);
    case WUBU_BYTE_CLASS_PIXEL_RGB:
        return wubu_byte_patch_rgb_boundary(cfg, pos);
    default:
        return -1;
    }
}

int wubu_byte_patch_snap_boundary(const WuBuBytePatchCfg *cfg,
                                  WuBuByteClass byte_class,
                                  const uint8_t *data, size_t len,
                                  size_t low, size_t high, size_t pos,
                                  size_t *out_pos)
{
    if (!cfg || !out_pos || low > high || high > len) return -1;
    if (len > 0u && !data) return -1;
    if (pos < low) pos = low;
    if (pos > high) pos = high;
    if (wubu_byte_patch_boundary_allowed(cfg, byte_class, data, len, pos) > 0) {
        *out_pos = pos;
        return 0;
    }
    size_t span = high - low;
    for (size_t delta = 1u; delta <= span && pos >= low + delta; delta++) {
        size_t candidate = pos - delta;
        if (wubu_byte_patch_boundary_allowed(cfg, byte_class, data, len,
                                             candidate) > 0) {
            *out_pos = candidate;
            return 0;
        }
    }
    for (size_t delta = 1u; delta <= span && pos + delta <= high; delta++) {
        size_t candidate = pos + delta;
        if (wubu_byte_patch_boundary_allowed(cfg, byte_class, data, len,
                                             candidate) > 0) {
            *out_pos = candidate;
            return 0;
        }
    }
    return -1;
}

void wubu_byte_patch_plan_init(WuBuBytePatchPlan *plan)
{
    if (!plan) return;
    memset(plan, 0, sizeof(*plan));
}

void wubu_byte_patch_plan_free(WuBuBytePatchPlan *plan)
{
    if (!plan) return;
    free(plan->patches);
    memset(plan, 0, sizeof(*plan));
}

static int bp_plan_push(WuBuBytePatchPlan *plan, uint32_t start,
                        uint32_t length, WuBuByteClass byte_class,
                        WuBuBoundaryKind boundary, double entropy_bits,
                        double boundary_score)
{
    if (plan->count == plan->capacity) {
        size_t next = plan->capacity ? plan->capacity * 2u : 8u;
        if (next < plan->capacity) return -1;
        if (next > SIZE_MAX / sizeof(WuBuBytePatch)) return -1;
        WuBuBytePatch *grown = (WuBuBytePatch *)realloc(
            plan->patches, next * sizeof(WuBuBytePatch));
        if (!grown) return -1;
        plan->patches = grown;
        plan->capacity = next;
    }
    WuBuBytePatch *patch = &plan->patches[plan->count];
    patch->start = start;
    patch->length = length;
    patch->byte_class = byte_class;
    patch->boundary = boundary;
    patch->entropy_bits = entropy_bits;
    patch->boundary_score = boundary_score;
    plan->count++;
    return 0;
}

static WuBuBoundaryKind bp_class_boundary_kind(WuBuByteClass byte_class)
{
    switch (byte_class) {
    case WUBU_BYTE_CLASS_TEXT: return WUBU_BOUNDARY_UTF8;
    case WUBU_BYTE_CLASS_CODE: return WUBU_BOUNDARY_CODE;
    case WUBU_BYTE_CLASS_BINARY: return WUBU_BOUNDARY_BINARY;
    case WUBU_BYTE_CLASS_PIXEL_RGB: return WUBU_BOUNDARY_RGB;
    default: return WUBU_BOUNDARY_ADAPTIVE_LIMIT;
    }
}

int wubu_byte_patch_plan_build(const WuBuBytePatchCfg *cfg,
                               const uint8_t *data, size_t len,
                               WuBuByteClass hint,
                               WuBuBytePatchPlan *plan)
{
    if (!cfg || !plan || (len > 0u && !data)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (len > (size_t)UINT32_MAX) return -1;
    wubu_byte_patch_plan_free(plan);
    if (len == 0u) return 0;

    WuBuByteClass byte_class = WUBU_BYTE_CLASS_TEXT;
    if (wubu_byte_patch_classify(cfg, data, len, hint, &byte_class) != 0) {
        return -1;
    }

    BpPlanWorkspace workspace;
    if (bp_workspace_init(&workspace, len, 1u) != 0) return -1;
    WuBuBytePatchPlan pending;
    wubu_byte_patch_plan_init(&pending);
    int status = -1;

    if (wubu_byte_patch_entropy_series(cfg, data, len, workspace.entropy,
                                       NULL) != 0 ||
        !bp_finite_array(workspace.entropy, len)) {
        goto done;
    }
    double jump_threshold = bp_jump_threshold(cfg, workspace.entropy, len);
    size_t monotonic_count = 0u;
    if (bp_monotonic_filter_stream(cfg, workspace.entropy, len,
                                   jump_threshold, workspace.monotonic, len,
                                   &monotonic_count) != 0) {
        goto done;
    }

    double global_entropy = bp_reduce_sum(workspace.entropy, len) / (double)len;
    if (!isfinite(global_entropy)) goto done;

    WuBuBytePatchController controller;
    wubu_byte_patch_controller_init(cfg, &controller);
    WuBuBoundaryKind class_kind = bp_class_boundary_kind(byte_class);

    size_t cursor = 0u;
    size_t candidate_cursor = 0u;
    size_t jump_cursor = 0u;
    while (cursor < len) {
        size_t remaining = len - cursor;
        uint32_t desired = wubu_byte_patch_controller_size(&controller);
        if (desired < cfg->min_patch_bytes) desired = cfg->min_patch_bytes;
        if (desired > cfg->max_patch_bytes) desired = cfg->max_patch_bytes;

        size_t raw_end;
        if (remaining <= (size_t)desired) {
            raw_end = len;
        } else {
            raw_end = cursor + (size_t)desired;
            if (len - raw_end < (size_t)cfg->min_patch_bytes) {
                if (remaining <= (size_t)cfg->max_patch_bytes) {
                    raw_end = len;
                } else {
                    raw_end = len - (size_t)cfg->min_patch_bytes;
                    if (raw_end > cursor + (size_t)cfg->max_patch_bytes) {
                        raw_end = cursor + (size_t)cfg->max_patch_bytes;
                    }
                }
            }
        }
        if (raw_end <= cursor) raw_end = len;

        size_t low = cursor + (remaining > (size_t)cfg->min_patch_bytes
                                   ? (size_t)cfg->min_patch_bytes
                                   : 1u);
        if (low > raw_end) low = raw_end;

        size_t end = raw_end;
        WuBuBoundaryKind kind = WUBU_BOUNDARY_ADAPTIVE_LIMIT;
        if (raw_end == len) kind = WUBU_BOUNDARY_END;

        while (candidate_cursor < monotonic_count &&
               (size_t)workspace.monotonic[candidate_cursor] < low) {
            candidate_cursor++;
        }
        size_t best_candidate = 0u;
        double best_score = -1.0;
        for (size_t index = candidate_cursor; index < monotonic_count;
             index++) {
            size_t candidate = (size_t)workspace.monotonic[index];
            if (candidate > raw_end) break;
            double score = workspace.entropy[candidate] -
                           workspace.entropy[candidate - 1u];
            if (score > best_score) {
                best_score = score;
                best_candidate = candidate;
            }
        }
        while (jump_cursor < monotonic_count &&
               (size_t)workspace.monotonic[jump_cursor] < cursor) {
            jump_cursor++;
        }
        if (best_candidate > 0u && best_candidate < len &&
            best_score >= cfg->entropy_jump_min_bits) {
            end = best_candidate;
            kind = WUBU_BOUNDARY_ENTROPY_JUMP;
        }

        if (end < len) {
            size_t allowance = (size_t)cfg->binary_alignment;
            if ((size_t)cfg->rgb_channels > allowance) {
                allowance = (size_t)cfg->rgb_channels;
            }
            if (allowance < 4u) allowance = 4u;
            size_t high = cursor + (size_t)cfg->max_patch_bytes + allowance;
            if (high > len) high = len;
            if (high < end) high = end;
            size_t resolved = bp_legal_boundary_near(cfg, byte_class, data,
                                                     len, low, high, end);
            if (resolved != end && kind == WUBU_BOUNDARY_ADAPTIVE_LIMIT) {
                kind = class_kind;
            }
            end = resolved;
        }
        if (end <= cursor) end = raw_end > cursor ? raw_end : len;
        if (end == len) kind = WUBU_BOUNDARY_END;

        uint32_t jumps = 0u;
        for (size_t index = jump_cursor; index < monotonic_count; index++) {
            if ((size_t)workspace.monotonic[index] >= end) break;
            jumps++;
        }

        double patch_entropy = 0.0;
        for (size_t index = cursor; index < end; index++) {
            patch_entropy += workspace.entropy[index];
        }
        patch_entropy /= (double)(end - cursor);
        if (!isfinite(patch_entropy)) goto done;

        if (bp_plan_push(&pending, (uint32_t)cursor,
                         (uint32_t)(end - cursor), byte_class, kind,
                         patch_entropy,
                         best_score > 0.0 ? best_score : 0.0) != 0) {
            goto done;
        }
        wubu_byte_patch_controller_observe(cfg, &controller,
                                           (uint32_t)(end - cursor),
                                           patch_entropy, global_entropy,
                                           jumps);
        cursor = end;
    }

    pending.total_bytes = len;
    if (wubu_byte_patch_plan_validate(&pending, len) != 0 ||
        !wubu_byte_patch_plan_is_monotonic(&pending)) {
        goto done;
    }
    plan->patches = pending.patches;
    plan->count = pending.count;
    plan->capacity = pending.capacity;
    plan->total_bytes = pending.total_bytes;
    pending.patches = NULL;
    pending.count = 0u;
    pending.capacity = 0u;
    pending.total_bytes = 0u;
    status = 0;

done:
    if (status != 0) wubu_byte_patch_plan_free(&pending);
    bp_workspace_free(&workspace);
    if (status != 0) wubu_byte_patch_plan_free(plan);
    return status;
}

int wubu_byte_patch_plan_validate(const WuBuBytePatchPlan *plan, size_t len)
{
    if (!plan) return -1;
    if (len > (size_t)UINT32_MAX) return -1;
    if (len == 0u) {
        return (plan->count == 0u && plan->total_bytes == 0u) ? 0 : -1;
    }
    if (plan->count == 0u || !plan->patches) return -1;
    if (plan->capacity < plan->count) return -1;
    if (plan->total_bytes != len) return -1;
    size_t cursor = 0u;
    for (size_t index = 0u; index < plan->count; index++) {
        const WuBuBytePatch *patch = &plan->patches[index];
        if (patch->start != cursor) return -1;
        if (patch->length == 0u) return -1;
        if ((size_t)patch->length > len - cursor) return -1;
        if ((int)patch->byte_class < 0 ||
            (int)patch->byte_class >= (int)WUBU_BYTE_CLASS_COUNT) return -1;
        if ((int)patch->boundary < 0 ||
            (int)patch->boundary >= (int)WUBU_BOUNDARY_COUNT) return -1;
        if (!isfinite(patch->entropy_bits) ||
            !isfinite(patch->boundary_score)) return -1;
        cursor += (size_t)patch->length;
    }
    return cursor == len ? 0 : -1;
}

int wubu_byte_patch_plan_is_monotonic(const WuBuBytePatchPlan *plan)
{
    if (!plan) return 0;
    if (plan->count == 0u) return 1;
    if (!plan->patches) return 0;
    uint64_t previous_end = 0u;
    for (size_t index = 0u; index < plan->count; index++) {
        const WuBuBytePatch *patch = &plan->patches[index];
        if (patch->length == 0u) return 0;
        if ((uint64_t)patch->start < previous_end) return 0;
        previous_end = (uint64_t)patch->start + (uint64_t)patch->length;
    }
    return 1;
}

int wubu_byte_patch_plan_stats(const WuBuBytePatchPlan *plan,
                               WuBuBytePatchStats *stats)
{
    if (!plan || !stats) return -1;
    memset(stats, 0, sizeof(*stats));
    stats->patches = plan->count;
    if (plan->count == 0u) return 0;
    stats->min_length = UINT32_MAX;
    double total = 0.0;
    for (size_t index = 0u; index < plan->count; index++) {
        const WuBuBytePatch *patch = &plan->patches[index];
        if (patch->length < stats->min_length) {
            stats->min_length = patch->length;
        }
        if (patch->length > stats->max_length) {
            stats->max_length = patch->length;
        }
        if ((int)patch->byte_class >= 0 &&
            (int)patch->byte_class < (int)WUBU_BYTE_CLASS_COUNT) {
            stats->class_counts[(int)patch->byte_class]++;
        }
        if ((int)patch->boundary >= 0 &&
            (int)patch->boundary < (int)WUBU_BOUNDARY_COUNT) {
            stats->boundary_counts[(int)patch->boundary]++;
        }
        total += (double)patch->length;
    }
    stats->mean_length = total / (double)plan->count;
    stats->bytes_per_patch = stats->mean_length;
    return 0;
}

int wubu_byte_patch_embedder_init(const WuBuBytePatchCfg *cfg,
                                  WuBuByteHashEmbedder *embedder)
{
    if (!cfg || !embedder) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    memset(embedder, 0, sizeof(*embedder));
    size_t count = (size_t)cfg->hash_buckets * (size_t)cfg->dim;
    if (count == 0u || count > SIZE_MAX / sizeof(double)) return -1;
    embedder->table = (double *)calloc(count, sizeof(double));
    if (!embedder->table) return -1;
    embedder->dim = cfg->dim;
    embedder->buckets = cfg->hash_buckets;
    embedder->salt = cfg->hash_salt;
    uint64_t state = cfg->seed ^ bp_mix64(cfg->hash_salt);
    if (state == 0u) state = 1u;
    for (size_t index = 0u; index < count; index++) {
        embedder->table[index] = bp_random_signed(&state) * cfg->init_scale;
    }
    return 0;
}

void wubu_byte_patch_embedder_free(WuBuByteHashEmbedder *embedder)
{
    if (!embedder) return;
    free(embedder->table);
    memset(embedder, 0, sizeof(*embedder));
}

uint64_t wubu_byte_patch_hash_index(const WuBuBytePatchCfg *cfg,
                                    const uint8_t *data, size_t len,
                                    size_t pos)
{
    if (!cfg || !data || cfg->ngram_order == 0u ||
        cfg->hash_buckets == 0u || pos >= len) {
        return 0u;
    }
    size_t start = 0u;
    if ((size_t)cfg->ngram_order <= pos + 1u) {
        start = pos + 1u - (size_t)cfg->ngram_order;
    }
    uint64_t hash = 0xCBF29CE484222325ULL ^ cfg->hash_salt;
    for (size_t index = start; index <= pos; index++) {
        hash ^= (uint64_t)data[index];
        hash *= 0x100000001B3ULL;
    }
    return bp_mix64(hash) % (uint64_t)cfg->hash_buckets;
}

static int bp_geometry_valid(const WuBuBytePatchCfg *cfg)
{
    if (!cfg || cfg->dim == 0u) return 0;
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) return 0;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0) ||
        !isfinite(cfg->max_norm_ratio)) return 0;
    if (!(cfg->eps > 0.0) || !isfinite(cfg->eps)) return 0;
    return 1;
}

int wubu_byte_patch_hash_embedding(const WuBuByteHashEmbedder *embedder,
                                   const WuBuBytePatchCfg *cfg,
                                   const uint8_t *data, size_t len,
                                   size_t pos, double *out)
{
    if (!embedder || !cfg || !data || !out || pos >= len) return -1;
    if (!bp_geometry_valid(cfg)) return -1;
    if (embedder->dim != cfg->dim || embedder->buckets != cfg->hash_buckets ||
        !embedder->table) return -1;
    if (!isfinite(cfg->hash_weight)) return -1;
    uint64_t bucket = wubu_byte_patch_hash_index(cfg, data, len, pos);
    const double *row = embedder->table + (size_t)bucket * (size_t)cfg->dim;
    double weight = cfg->hash_weight;
    double maximum = 0.0;
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        double value = row[index] * weight;
        if (!isfinite(value)) return -1;
        double magnitude = fabs(value);
        if (magnitude > maximum) maximum = magnitude;
    }
    if (maximum == 0.0) {
        for (uint32_t index = 0u; index < cfg->dim; index++) out[index] = 0.0;
        return 0;
    }
    double inverse = 1.0 / maximum;
    double scaled_weight = weight * inverse;
    double sum = bp_reduce_sumsq(row, cfg->dim) * scaled_weight * scaled_weight;
    double norm = maximum * sqrt(sum);
    if (!isfinite(norm)) return -1;
    if (norm <= cfg->eps) {
        for (uint32_t index = 0u; index < cfg->dim; index++) out[index] = 0.0;
        return 0;
    }
    double sqrt_curvature = sqrt(cfg->curvature);
    if (!isfinite(sqrt_curvature) || !(sqrt_curvature > 0.0)) return -1;
    double radius = tanh(sqrt_curvature * norm * 0.5) / sqrt_curvature;
    double limit = cfg->max_norm_ratio / sqrt_curvature;
    if (!isfinite(radius) || radius < 0.0) radius = 0.0;
    if (!isfinite(limit) || limit < 0.0) limit = 0.0;
    if (radius > limit) radius = limit;
    double scale = radius / norm;
    if (!isfinite(scale)) return -1;
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        double value = row[index] * weight * scale;
        if (!isfinite(value)) return -1;
        out[index] = value;
    }
    return 0;
}

int wubu_byte_patch_embed_to_ball(const WuBuBytePatchCfg *cfg,
                                  const double *tangent, double *out_ball)
{
    if (!cfg || !tangent || !out_ball) return -1;
    if (!bp_geometry_valid(cfg)) return -1;
    if (!bp_finite_array(tangent, cfg->dim)) return -1;
    double norm = bp_norm(tangent, cfg->dim);
    if (!isfinite(norm)) return -1;
    if (norm <= cfg->eps) {
        for (uint32_t index = 0u; index < cfg->dim; index++) {
            out_ball[index] = 0.0;
        }
        return 0;
    }
    double sqrt_curvature = sqrt(cfg->curvature);
    if (!isfinite(sqrt_curvature) || !(sqrt_curvature > 0.0)) return -1;
    double radius = tanh(sqrt_curvature * norm * 0.5) / sqrt_curvature;
    double limit = cfg->max_norm_ratio / sqrt_curvature;
    if (!isfinite(radius) || radius < 0.0) radius = 0.0;
    if (!isfinite(limit) || limit < 0.0) limit = 0.0;
    if (radius > limit) radius = limit;
    double scale = radius / norm;
    if (!isfinite(scale)) return -1;
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        double value = tangent[index] * scale;
        if (!isfinite(value)) return -1;
        out_ball[index] = value;
    }
    return 0;
}

int wubu_byte_patch_mobius_add(const WuBuBytePatchCfg *cfg,
                               const double *left, const double *right,
                               double *out)
{
    if (!cfg || !left || !right || !out) return -1;
    if (!bp_geometry_valid(cfg)) return -1;
    if (!bp_finite_array(left, cfg->dim) ||
        !bp_finite_array(right, cfg->dim)) return -1;
    double curvature = cfg->curvature;
    double cross = bp_dot(left, right, cfg->dim);
    double left_norm = bp_norm(left, cfg->dim);
    double right_norm = bp_norm(right, cfg->dim);
    double left_sq = left_norm * left_norm;
    double right_sq = right_norm * right_norm;
    double coefficient_left = 1.0 + 2.0 * curvature * cross +
                              curvature * right_sq;
    double coefficient_right = 1.0 - curvature * left_sq;
    double denominator = 1.0 + 2.0 * curvature * cross +
                         curvature * curvature * left_sq * right_sq;
    if (fabs(denominator) < cfg->eps || !isfinite(denominator)) return -1;
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        double value = (coefficient_left * left[index] +
                        coefficient_right * right[index]) / denominator;
        if (!isfinite(value)) return -1;
        out[index] = value;
    }
    bp_clamp_ball(cfg, out);
    return 0;
}

int wubu_byte_patch_einstein_midpoint(const WuBuBytePatchCfg *cfg,
                                      const double *points,
                                      const double *weights,
                                      size_t count, double *out)
{
    if (!cfg || !points || !out || count == 0u) return -1;
    if (!bp_geometry_valid(cfg) || !(cfg->pooling_temperature > 0.0) ||
        !isfinite(cfg->pooling_temperature)) return -1;
    double stack_accumulator[64];
    double *accumulator = stack_accumulator;
    if (cfg->dim > 64u) {
        accumulator = (double *)calloc((size_t)cfg->dim, sizeof(double));
        if (!accumulator) return -1;
    } else {
        memset(accumulator, 0, (size_t)cfg->dim * sizeof(double));
    }
    double total_weight = 0.0;
    for (size_t item = 0u; item < count; item++) {
        double weight = weights ? weights[item] : 1.0;
        if (!isfinite(weight) || weight < 0.0) {
            if (accumulator != stack_accumulator) free(accumulator);
            return -1;
        }
        const double *point = points + item * (size_t)cfg->dim;
        if (!bp_finite_array(point, cfg->dim)) {
            if (accumulator != stack_accumulator) free(accumulator);
            return -1;
        }
        double norm = bp_norm(point, cfg->dim);
        double radicand = 1.0 - cfg->curvature * norm * norm;
        if (!isfinite(radicand)) radicand = cfg->eps;
        if (radicand < cfg->eps) radicand = cfg->eps;
        double gamma = 1.0 / sqrt(radicand);
        double scaled = weight *
            (cfg->pooling_temperature == 1.0
                 ? gamma
                 : pow(gamma, cfg->pooling_temperature));
        if (!isfinite(scaled) || !isfinite(gamma)) {
            if (accumulator != stack_accumulator) free(accumulator);
            return -1;
        }
        total_weight += scaled;
        for (uint32_t index = 0u; index < cfg->dim; index++) {
            accumulator[index] += scaled * point[index];
        }
    }
    if (!isfinite(total_weight) || total_weight <= cfg->eps) {
        if (accumulator != stack_accumulator) free(accumulator);
        return -1;
    }
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        double value = accumulator[index] / total_weight;
        if (!isfinite(value)) {
            if (accumulator != stack_accumulator) free(accumulator);
            return -1;
        }
        out[index] = value;
    }
    if (accumulator != stack_accumulator) free(accumulator);
    bp_clamp_ball(cfg, out);
    return 0;
}

int wubu_byte_patch_pool_patches(const WuBuBytePatchCfg *cfg,
                                 const WuBuByteHashEmbedder *embedder,
                                 const uint8_t *data, size_t len,
                                 const WuBuBytePatchPlan *plan,
                                 double *out_embeddings)
{
    if (!cfg || !embedder || !data || !plan || !out_embeddings) return -1;
    if (wubu_byte_patch_plan_validate(plan, len) != 0) return -1;
    if (plan->count == 0u) return 0;
    size_t max_length = 0u;
    for (size_t index = 0u; index < plan->count; index++) {
        if ((size_t)plan->patches[index].length > max_length) {
            max_length = (size_t)plan->patches[index].length;
        }
    }
    if (max_length > SIZE_MAX / ((size_t)cfg->dim * sizeof(double))) return -1;
    double *byte_points = (double *)malloc(
        max_length * (size_t)cfg->dim * sizeof(double));
    if (!byte_points) return -1;
    int status = 0;
    for (size_t index = 0u; index < plan->count && status == 0; index++) {
        const WuBuBytePatch *patch = &plan->patches[index];
        for (size_t offset = 0u; offset < (size_t)patch->length; offset++) {
            size_t position = (size_t)patch->start + offset;
            if (wubu_byte_patch_hash_embedding(
                    embedder, cfg, data, len, position,
                    byte_points + offset * (size_t)cfg->dim) != 0) {
                status = -1;
                break;
            }
        }
        if (status == 0) {
            status = wubu_byte_patch_einstein_midpoint(
                cfg, byte_points, NULL, (size_t)patch->length,
                out_embeddings + index * (size_t)cfg->dim);
        }
    }
    free(byte_points);
    return status;
}

int wubu_byte_patch_cross_attention_bytes_to_patches(
    const WuBuBytePatchCfg *cfg,
    const double *byte_embeddings, size_t len,
    const double *patch_embeddings,
    const WuBuBytePatchPlan *plan,
    double *out_patch_embeddings)
{
    if (!cfg || !byte_embeddings || !patch_embeddings || !plan ||
        !out_patch_embeddings) return -1;
    if (wubu_byte_patch_plan_validate(plan, len) != 0) return -1;
    if (plan->count == 0u) return 0;
    if (!(cfg->attention_temperature > 0.0)) return -1;
    size_t max_length = 0u;
    for (size_t index = 0u; index < plan->count; index++) {
        if ((size_t)plan->patches[index].length > max_length) {
            max_length = (size_t)plan->patches[index].length;
        }
    }
    double *scores = (double *)malloc(max_length * sizeof(double));
    if (!scores) return -1;
    double scale = 1.0 / (sqrt((double)cfg->dim) *
                          cfg->attention_temperature);
    int status = 0;
    for (size_t patch_index = 0u; patch_index < plan->count && status == 0;
         patch_index++) {
        const WuBuBytePatch *patch = &plan->patches[patch_index];
        const double *query = patch_embeddings + patch_index * (size_t)cfg->dim;
        double maximum = -INFINITY;
        for (size_t offset = 0u; offset < (size_t)patch->length; offset++) {
            size_t position = (size_t)patch->start + offset;
            double score = bp_dot(query,
                                  byte_embeddings + position * (size_t)cfg->dim,
                                  cfg->dim) * scale;
            scores[offset] = score;
            if (score > maximum) maximum = score;
        }
        double denominator = 0.0;
        for (size_t offset = 0u; offset < (size_t)patch->length; offset++) {
            scores[offset] = exp(scores[offset] - maximum);
            denominator += scores[offset];
        }
        if (!(denominator > 0.0) || !isfinite(denominator)) {
            status = -1;
            break;
        }
        double *target = out_patch_embeddings +
                         patch_index * (size_t)cfg->dim;
        for (uint32_t dim_index = 0u; dim_index < cfg->dim; dim_index++) {
            double accumulator = 0.0;
            for (size_t offset = 0u; offset < (size_t)patch->length; offset++) {
                size_t position = (size_t)patch->start + offset;
                accumulator += scores[offset] / denominator *
                    byte_embeddings[position * (size_t)cfg->dim + dim_index];
            }
            target[dim_index] = accumulator;
        }
        bp_clamp_ball(cfg, target);
    }
    free(scores);
    return status;
}

int wubu_byte_patch_cross_attention_patches_to_bytes(
    const WuBuBytePatchCfg *cfg,
    const double *patch_embeddings, size_t patch_count,
    const double *byte_embeddings, size_t len,
    const WuBuBytePatchPlan *plan,
    double *out_byte_embeddings)
{
    if (!cfg || !patch_embeddings || !byte_embeddings || !plan ||
        !out_byte_embeddings) return -1;
    if (wubu_byte_patch_plan_validate(plan, len) != 0) return -1;
    if (plan->count != patch_count) return -1;
    if (plan->count == 0u) return 0;
    if (!(cfg->attention_temperature > 0.0)) return -1;
    double *scores = (double *)malloc(patch_count * sizeof(double));
    if (!scores) return -1;
    double scale = 1.0 / (sqrt((double)cfg->dim) *
                          cfg->attention_temperature);
    int status = 0;
    for (size_t patch_index = 0u; patch_index < plan->count && status == 0;
         patch_index++) {
        const WuBuBytePatch *patch = &plan->patches[patch_index];
        size_t first = 0u;
        size_t last = patch_count;
        if (cfg->attention_window > 0u) {
            first = patch_index > (size_t)cfg->attention_window
                        ? patch_index - (size_t)cfg->attention_window
                        : 0u;
            last = patch_index + (size_t)cfg->attention_window + 1u;
            if (last > patch_count) last = patch_count;
        }
        for (size_t offset = 0u; offset < (size_t)patch->length; offset++) {
            size_t position = (size_t)patch->start + offset;
            const double *query = byte_embeddings +
                                  position * (size_t)cfg->dim;
            double maximum = -INFINITY;
            for (size_t other = first; other < last; other++) {
                double score = bp_dot(
                    query, patch_embeddings + other * (size_t)cfg->dim,
                    cfg->dim) * scale;
                scores[other] = score;
                if (score > maximum) maximum = score;
            }
            double denominator = 0.0;
            for (size_t other = first; other < last; other++) {
                scores[other] = exp(scores[other] - maximum);
                denominator += scores[other];
            }
            if (!(denominator > 0.0) || !isfinite(denominator)) {
                status = -1;
                break;
            }
            double *target = out_byte_embeddings +
                             position * (size_t)cfg->dim;
            for (uint32_t dim_index = 0u; dim_index < cfg->dim; dim_index++) {
                double accumulator = 0.0;
                for (size_t other = first; other < last; other++) {
                    accumulator += scores[other] / denominator *
                        patch_embeddings[
                            other * (size_t)cfg->dim + dim_index];
                }
                target[dim_index] = accumulator;
            }
            bp_clamp_ball(cfg, target);
        }
    }
    free(scores);
    return status;
}

void wubu_byte_patch_controller_init(const WuBuBytePatchCfg *cfg,
                                     WuBuBytePatchController *controller)
{
    if (!controller) return;
    memset(controller, 0, sizeof(*controller));
    if (!cfg) return;
    controller->min_bytes = cfg->min_patch_bytes;
    controller->max_bytes = cfg->max_patch_bytes;
    controller->target_bytes = (double)cfg->target_patch_bytes;
    if (controller->target_bytes < (double)controller->min_bytes) {
        controller->target_bytes = (double)controller->min_bytes;
    }
    if (controller->target_bytes > (double)controller->max_bytes) {
        controller->target_bytes = (double)controller->max_bytes;
    }
}

void wubu_byte_patch_controller_reset(const WuBuBytePatchCfg *cfg,
                                      WuBuBytePatchController *controller)
{
    wubu_byte_patch_controller_init(cfg, controller);
}

uint32_t wubu_byte_patch_controller_size(
    const WuBuBytePatchController *controller)
{
    if (!controller) return 0u;
    double rounded = floor(controller->target_bytes + 0.5);
    if (rounded < (double)controller->min_bytes) {
        rounded = (double)controller->min_bytes;
    }
    if (rounded > (double)controller->max_bytes) {
        rounded = (double)controller->max_bytes;
    }
    return (uint32_t)rounded;
}

uint32_t wubu_byte_patch_controller_observe(
    const WuBuBytePatchCfg *cfg, WuBuBytePatchController *controller,
    uint32_t patch_bytes, double patch_entropy, double global_entropy,
    uint32_t patch_jumps)
{
    if (!cfg || !controller || wubu_byte_patch_cfg_validate(cfg) != 0 ||
        !isfinite(patch_entropy) || !isfinite(global_entropy)) {
        return controller ? wubu_byte_patch_controller_size(controller) : 0u;
    }
    double rate = cfg->controller_rate;
    if (controller->updates == 0u) {
        controller->ema_entropy = patch_entropy;
    } else {
        controller->ema_entropy += rate * (patch_entropy -
                                           controller->ema_entropy);
    }
    double baseline = fabs(global_entropy);
    if (baseline < cfg->eps) baseline = cfg->eps;
    double jump_term = (double)patch_jumps /
                       (double)(patch_bytes ? patch_bytes : 1u);
    double pressure = tanh((patch_entropy - global_entropy) / baseline +
                           jump_term);
    double next = controller->target_bytes * exp(-rate * pressure);
    if (next < (double)controller->min_bytes) {
        next = (double)controller->min_bytes;
    }
    if (next > (double)controller->max_bytes) {
        next = (double)controller->max_bytes;
    }
    if (!isfinite(next)) next = controller->target_bytes;
    controller->target_bytes = next;
    controller->last_patch_bytes = patch_bytes;
    controller->updates++;
    return wubu_byte_patch_controller_size(controller);
}

int wubu_byte_patch_reconstruct(const WuBuBytePatchPlan *plan,
                                const uint8_t *data, size_t len,
                                uint8_t *out)
{
    if (!plan || (len > 0u && (!data || !out))) return -1;
    if (wubu_byte_patch_plan_validate(plan, len) != 0) return -1;
    size_t cursor = 0u;
    for (size_t index = 0u; index < plan->count; index++) {
        const WuBuBytePatch *patch = &plan->patches[index];
        if ((size_t)patch->start != cursor) return -1;
        if (patch->length > 0u) {
            memcpy(out + cursor, data + cursor, (size_t)patch->length);
        }
        cursor += (size_t)patch->length;
    }
    return cursor == len ? 0 : -1;
}

int wubu_byte_patch_roundtrip_verify(const WuBuBytePatchPlan *plan,
                                     const uint8_t *data, size_t len,
                                     WuBuBytePatchRoundtrip *report)
{
    if (!plan || !report || (len > 0u && !data)) return -1;
    if (wubu_byte_patch_plan_validate(plan, len) != 0) return -1;
    uint8_t *rebuilt = NULL;
    if (len > 0u) {
        rebuilt = (uint8_t *)malloc(len);
        if (!rebuilt) return -1;
    }
    clock_t start = clock();
    int status = wubu_byte_patch_reconstruct(plan, data, len, rebuilt);
    clock_t end = clock();
    if (status != 0) {
        free(rebuilt);
        return -1;
    }

    uint64_t mismatches = 0u;
    for (size_t index = 0u; index < len; index++) {
        if (data[index] != rebuilt[index]) mismatches++;
    }
    report->bytes = len;
    report->patches = plan->count;
    report->source_hash = bp_hash_bytes(data, len);
    report->rebuilt_hash = bp_hash_bytes(rebuilt, len);
    report->mismatches = mismatches;
    report->elapsed_seconds = (double)(end - start) / (double)CLOCKS_PER_SEC;
    if (report->elapsed_seconds < 0.0) report->elapsed_seconds = 0.0;
    report->lossless = (mismatches == 0u &&
                        report->source_hash == report->rebuilt_hash) ? 1 : 0;
    free(rebuilt);
    return 0;
}

int wubu_byte_patch_benchmark(const WuBuBytePatchCfg *cfg,
                              const uint8_t *data, size_t len,
                              uint32_t repeats,
                              WuBuBytePatchBenchReport *report)
{
    if (!cfg || !data || !report || repeats == 0u || len == 0u) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    WuBuByteHashEmbedder embedder;
    if (wubu_byte_patch_embedder_init(cfg, &embedder) != 0) return -1;

    size_t total_patches = 0u;
    int status = 0;
    clock_t start = clock();
    for (uint32_t repeat = 0u; repeat < repeats && status == 0; repeat++) {
        WuBuBytePatchPlan plan;
        wubu_byte_patch_plan_init(&plan);
        if (wubu_byte_patch_plan_build(cfg, data, len,
                                       WUBU_BYTE_CLASS_AUTO, &plan) != 0) {
            status = -1;
            break;
        }
        size_t count = plan.count;
        double *pooled = NULL;
        if (count > 0u) {
            pooled = (double *)malloc(
                count * (size_t)cfg->dim * sizeof(double));
            if (!pooled) {
                wubu_byte_patch_plan_free(&plan);
                status = -1;
                break;
            }
            if (wubu_byte_patch_pool_patches(cfg, &embedder, data, len,
                                             &plan, pooled) != 0) {
                status = -1;
            }
            free(pooled);
        }
        total_patches += count;
        wubu_byte_patch_plan_free(&plan);
    }
    clock_t end = clock();
    wubu_byte_patch_embedder_free(&embedder);
    if (status != 0) return -1;

    double elapsed = (double)(end - start) / (double)CLOCKS_PER_SEC;
    if (elapsed <= 0.0) elapsed = 1.0 / (double)CLOCKS_PER_SEC;
    report->elapsed_seconds = elapsed;
    report->bytes = len * (size_t)repeats;
    report->patches = total_patches;
    report->repeats = repeats;
    report->bytes_per_second = (double)report->bytes / elapsed;
    report->patches_per_second = (double)report->patches / elapsed;
    return 0;
}

/* ====================================================================
 * Double-precision differentiable BLT pipeline (local encoder ->
 * Poincare ball transformer -> local byte decoder) for exact
 * finite-difference gradient verification.
 * ==================================================================== */

static void bp_ball_exp_map(double c, const double *t, size_t dim,
                            double *y, double *out_scale,
                            double *out_dot_scale)
{
    double radius = bp_norm(t, dim);
    double a = sqrt(c);
    if (radius < 1e-12) {
        for (size_t i = 0; i < dim; i++) y[i] = t[i];
        if (out_scale) *out_scale = 1.0;
        if (out_dot_scale) *out_dot_scale = -(2.0 / 3.0) * c;
        return;
    }
    double u = a * radius;
    double th = tanh(u);
    double g = th / u;
    for (size_t i = 0; i < dim; i++) y[i] = g * t[i];
    if (out_scale) *out_scale = g;
    if (out_dot_scale) {
        double sech2 = 1.0 - th * th;
        *out_dot_scale = (sech2 - g) / (radius * radius);
    }
}

static void bp_ball_log_map(double c, const double *x, size_t dim,
                            double *t, double *out_scale,
                            double *out_dot_scale)
{
    double radius = bp_norm(x, dim);
    double a = sqrt(c);
    if (radius < 1e-12) {
        for (size_t i = 0; i < dim; i++) t[i] = 0.0;
        if (out_scale) *out_scale = 1.0;
        if (out_dot_scale) *out_dot_scale = (2.0 / 3.0) * c;
        return;
    }
    double u = a * radius;
    if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
    double f = atanh(u) / u;
    for (size_t i = 0; i < dim; i++) t[i] = f * x[i];
    if (out_scale) *out_scale = f;
    if (out_dot_scale) {
        *out_dot_scale = (1.0 / (1.0 - u * u) - f) / (radius * radius);
    }
}

static void bp_ball_jac_transpose(double scale, double dot_scale,
                                  const double *point, size_t dim,
                                  const double *dir, double *out)
{
    double dot = bp_dot(point, dir, dim);
    for (size_t i = 0; i < dim; i++) {
        out[i] = scale * dir[i] + dot_scale * dot * point[i];
    }
}

size_t wubu_byte_patch_blt_param_count(const WuBuByteBltSpec *spec)
{
    if (!spec || spec->dim == 0u || spec->vocab == 0u) return 0u;
    size_t dim = (size_t)spec->dim;
    size_t vocab = (size_t)spec->vocab;
    return vocab * dim + dim * dim + dim * dim + dim + vocab * dim + vocab;
}

int wubu_byte_patch_blt_loss_grad(const WuBuByteBltSpec *spec,
                                  const uint8_t *tokens, size_t len,
                                  const double *params,
                                  double *out_loss, double *out_grad)
{
    if (!spec || !tokens || !params || len == 0u) return -1;
    if (spec->dim == 0u || spec->vocab == 0u || spec->patch_len == 0u) return -1;
    if (!(spec->curvature > 0.0) || !isfinite(spec->curvature)) return -1;
    size_t D = (size_t)spec->dim;
    size_t V = (size_t)spec->vocab;
    size_t PL = (size_t)spec->patch_len;
    if (V > 256u || D > 512u) return -1;
    size_t n_params = wubu_byte_patch_blt_param_count(spec);
    if (n_params == 0u) return -1;
    size_t off_emb = 0u;
    size_t off_enc = off_emb + V * D;
    size_t off_bw  = off_enc + D * D;
    size_t off_bb  = off_bw + D * D;
    size_t off_dw  = off_bb + D;
    size_t off_db  = off_dw + V * D;
    const double *byte_emb = params + off_emb;
    const double *enc_w = params + off_enc;
    const double *ball_w = params + off_bw;
    const double *ball_b = params + off_bb;
    const double *dec_w = params + off_dw;
    const double *dec_b = params + off_db;

    size_t n_patches = (len + PL - 1u) / PL;
    double *cache = (double *)calloc(n_patches * 6u * D, sizeof(double));
    double *scratch = (double *)calloc(8u * D, sizeof(double));
    double *logits_p = (double *)calloc(V, sizeof(double));
    double *probs_p = (double *)calloc(V, sizeof(double));
    double *dy_patch = out_grad
        ? (double *)calloc(n_patches * D, sizeof(double)) : NULL;
    if (!cache || !scratch || !logits_p || !probs_p ||
        (out_grad && !dy_patch)) {
        free(cache); free(scratch); free(logits_p); free(probs_p);
        free(dy_patch);
        return -1;
    }
    double *p_m    = cache;
    double *p_xlin = p_m + n_patches * D;
    double *p_x    = p_xlin + n_patches * D;
    double *p_t    = p_x + n_patches * D;
    double *p_u    = p_t + n_patches * D;
    double *p_y    = p_u + n_patches * D;
    double *s_dq   = scratch;
    double *s_dctx = scratch + D;
    double *s_ctx  = scratch + 2u * D;
    double *s_yprev = scratch + 3u * D;
    double *s_du   = scratch + 4u * D;
    double *s_dt   = scratch + 5u * D;
    double *s_dx   = scratch + 6u * D;
    double *s_dm   = scratch + 7u * D;

    for (size_t p = 0; p < n_patches; p++) {
        size_t start = p * PL;
        size_t count = (len - start < PL) ? (len - start) : PL;
        double *m = p_m + p * D;
        for (size_t j = 0; j < D; j++) m[j] = 0.0;
        for (size_t i = 0; i < count; i++) {
            uint8_t tok = tokens[start + i];
            if ((size_t)tok >= V) tok = 0u;
            const double *e = byte_emb + (size_t)tok * D;
            for (size_t j = 0; j < D; j++) m[j] += e[j];
        }
        double inv_n = 1.0 / (double)count;
        for (size_t j = 0; j < D; j++) m[j] *= inv_n;
        double *xlin = p_xlin + p * D;
        for (size_t r = 0; r < D; r++) {
            double s = 0.0;
            const double *wr = enc_w + r * D;
            for (size_t c = 0; c < D; c++) s += wr[c] * m[c];
            xlin[r] = s;
        }
        bp_ball_exp_map(spec->curvature, xlin, D, p_x + p * D, NULL, NULL);
        bp_ball_log_map(spec->curvature, p_x + p * D, D, p_t + p * D,
                        NULL, NULL);
        for (size_t r = 0; r < D; r++) {
            double s = ball_b[r];
            const double *wr = ball_w + r * D;
            for (size_t c = 0; c < D; c++) s += wr[c] * p_t[p * D + c];
            p_u[p * D + r] = s;
        }
        bp_ball_exp_map(spec->curvature, p_u + p * D, D, p_y + p * D,
                        NULL, NULL);
    }

    double loss = 0.0;
    double scale = 1.0 / sqrt((double)D);
    for (size_t i = 0; i < len; i++) {
        size_t p = i / PL;
        uint8_t tok = tokens[i];
        if ((size_t)tok >= V) tok = 0u;
        const double *q = byte_emb + (size_t)tok * D;
        const double *ycur = p_y + p * D;
        if (p > 0u) {
            memcpy(s_yprev, p_y + (p - 1u) * D, D * sizeof(double));
        } else {
            memset(s_yprev, 0, D * sizeof(double));
        }
        double s_prev = bp_dot(q, s_yprev, D) * scale;
        double s_cur = bp_dot(q, ycur, D) * scale;
        double mx = (s_prev > s_cur) ? s_prev : s_cur;
        double e_prev = exp(s_prev - mx);
        double e_cur = exp(s_cur - mx);
        double sum = e_prev + e_cur;
        double w_prev = e_prev / sum;
        double w_cur = e_cur / sum;
        for (size_t j = 0; j < D; j++) {
            s_ctx[j] = w_prev * s_yprev[j] + w_cur * ycur[j];
        }
        for (size_t v = 0; v < V; v++) {
            double s = dec_b[v];
            const double *wr = dec_w + v * D;
            for (size_t j = 0; j < D; j++) s += wr[j] * s_ctx[j];
            logits_p[v] = s;
        }
        double mxv = logits_p[0];
        for (size_t v = 1; v < V; v++) if (logits_p[v] > mxv) mxv = logits_p[v];
        double zsum = 0.0;
        for (size_t v = 0; v < V; v++) {
            probs_p[v] = exp(logits_p[v] - mxv);
            zsum += probs_p[v];
        }
        for (size_t v = 0; v < V; v++) probs_p[v] /= zsum;
        uint8_t tgt = tokens[(i + 1u) % len];
        if ((size_t)tgt >= V) tgt = 0u;
        double pt = probs_p[tgt];
        loss -= log(pt > 1e-300 ? pt : 1e-300);

        if (out_grad) {
            for (size_t v = 0; v < V; v++) {
                probs_p[v] -= (v == (size_t)tgt) ? 1.0 : 0.0;
            }
            for (size_t j = 0; j < D; j++) {
                s_dq[j] = 0.0;
                s_dctx[j] = 0.0;
            }
            for (size_t v = 0; v < V; v++) {
                double dl = probs_p[v];
                out_grad[off_db + v] += dl;
                double *gw = out_grad + off_dw + v * D;
                for (size_t j = 0; j < D; j++) {
                    gw[j] += dl * s_ctx[j];
                    s_dctx[j] += dl * dec_w[v * D + j];
                }
            }
            double dw_prev = bp_dot(s_dctx, s_yprev, D);
            double dw_cur = bp_dot(s_dctx, ycur, D);
            double dot_w = w_prev * dw_prev + w_cur * dw_cur;
            double ds_prev = w_prev * (dw_prev - dot_w);
            double ds_cur = w_cur * (dw_cur - dot_w);
            for (size_t j = 0; j < D; j++) {
                s_dq[j] = (ds_prev * s_yprev[j] + ds_cur * ycur[j]) * scale;
                dy_patch[p * D + j] += w_cur * s_dctx[j] +
                                       ds_cur * q[j] * scale;
                if (p > 0u) {
                    dy_patch[(p - 1u) * D + j] += w_prev * s_dctx[j] +
                                                  ds_prev * q[j] * scale;
                }
            }
            double *ge = out_grad + off_emb + (size_t)tok * D;
            for (size_t j = 0; j < D; j++) ge[j] += s_dq[j];
        }
    }
    loss /= (double)len;
    if (out_loss) *out_loss = loss;

    if (out_grad) {
        for (size_t p = 0; p < n_patches; p++) {
            const double *dy = dy_patch + p * D;
            double escale = 0.0, edot = 0.0;
            bp_ball_exp_map(spec->curvature, p_u + p * D, D, s_du,
                            &escale, &edot);
            bp_ball_jac_transpose(escale, edot, p_u + p * D, D, dy, s_du);
            for (size_t r = 0; r < D; r++) {
                out_grad[off_bb + r] += s_du[r];
                double *gw = out_grad + off_bw + r * D;
                const double *tr = p_t + p * D;
                for (size_t c = 0; c < D; c++) gw[c] += s_du[r] * tr[c];
            }
            for (size_t c = 0; c < D; c++) {
                double s = 0.0;
                for (size_t r = 0; r < D; r++) s += ball_w[r * D + c] * s_du[r];
                s_dt[c] = s;
            }
            double lscale = 0.0, ldot = 0.0;
            bp_ball_log_map(spec->curvature, p_x + p * D, D, s_dm,
                            &lscale, &ldot);
            bp_ball_jac_transpose(lscale, ldot, p_x + p * D, D, s_dt, s_dx);
            double xscale = 0.0, xdot = 0.0;
            bp_ball_exp_map(spec->curvature, p_xlin + p * D, D, s_dm,
                            &xscale, &xdot);
            bp_ball_jac_transpose(xscale, xdot, p_xlin + p * D, D, s_dx, s_dx);
            for (size_t r = 0; r < D; r++) {
                double *gw = out_grad + off_enc + r * D;
                const double *mr = p_m + p * D;
                for (size_t c = 0; c < D; c++) gw[c] += s_dx[r] * mr[c];
            }
            size_t start = p * PL;
            size_t count = (len - start < PL) ? (len - start) : PL;
            for (size_t c = 0; c < D; c++) {
                double s = 0.0;
                for (size_t r = 0; r < D; r++) s += enc_w[r * D + c] * s_dx[r];
                s_dm[c] = s / (double)count;
            }
            for (size_t i = 0; i < count; i++) {
                uint8_t tok = tokens[start + i];
                if ((size_t)tok >= V) tok = 0u;
                double *ge = out_grad + off_emb + (size_t)tok * D;
                for (size_t j = 0; j < D; j++) ge[j] += s_dm[j];
            }
        }
        double inv_len = 1.0 / (double)len;
        for (size_t k = 0; k < n_params; k++) out_grad[k] *= inv_len;
    }

    free(cache);
    free(scratch);
    free(logits_p);
    free(probs_p);
    free(dy_patch);
    return 0;
}
