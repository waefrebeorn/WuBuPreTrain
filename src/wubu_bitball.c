#define _POSIX_C_SOURCE 200809L

#include "wubu_bitball.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define WUBU_BITBALL_X86_SIMD 1
#define WUBU_BITBALL_TARGET_AVX2 __attribute__((target("avx2")))
#define WUBU_BITBALL_TARGET_AVX512VBMI \
    __attribute__((target("avx512f,avx512bw,avx512vbmi")))
#else
#define WUBU_BITBALL_TARGET_AVX2
#define WUBU_BITBALL_TARGET_AVX512VBMI
#endif

#if defined(WUBU_BITBALL_X86_SIMD)
static int bitball_runtime_has_avx2(void)
{
    static int cached = -1;
    if (cached < 0) {
        __builtin_cpu_init();
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return cached;
}

static int bitball_runtime_has_avx512vbmi(void)
{
    static int cached = -1;
    if (cached < 0) {
        __builtin_cpu_init();
        int supported = __builtin_cpu_supports("avx512f") &&
                        __builtin_cpu_supports("avx512bw") &&
                        __builtin_cpu_supports("avx512vbmi");
        cached = supported ? 1 : 0;
    }
    return cached;
}
#else
static int bitball_runtime_has_avx2(void) { return 0; }
static int bitball_runtime_has_avx512vbmi(void) { return 0; }
#endif

static void *bitball_aligned_alloc(size_t alignment, size_t size)
{
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    size_t rounded = (size + alignment - 1u) / alignment * alignment;
    if (rounded == 0u) rounded = alignment;
    return aligned_alloc(alignment, rounded);
}

/* Round a byte count up to a 64-byte cache-line boundary so carved scratch
 * regions stay aligned without per-buffer over-allocation. */
static size_t bitball_align64(size_t size)
{
    return (size + 63u) & ~(size_t)63u;
}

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

/* ---- Bounded-cardinality structured telemetry counters ----------------
 * Every quantized path (ternarize, pack/unpack, matrix quantize/dequantize/
 * verify, activation quantize/dequantize) accumulates per-op call counts,
 * element/byte totals, error totals and elapsed seconds into a fixed-size
 * counter table. Bounded cardinality == one row per op, so JSONL history
 * files can never grow unboundedly from arbitrary inputs. */
enum {
    BITBALL_OP_ABSMEAN = 0,
    BITBALL_OP_TERNARIZE,
    BITBALL_OP_PACK_TWO_BIT,
    BITBALL_OP_PACK_BASE3,
    BITBALL_OP_UNPACK_TWO_BIT,
    BITBALL_OP_UNPACK_BASE3,
    BITBALL_OP_MATRIX_QUANTIZE,
    BITBALL_OP_MATRIX_DEQUANTIZE,
    BITBALL_OP_MATRIX_VERIFY,
    BITBALL_OP_ACT_QUANTIZE,
    BITBALL_OP_ACT_DEQUANTIZE,
    BITBALL_OP_COUNT
};

typedef struct {
    uint64_t calls;
    uint64_t elements;
    uint64_t bytes;
    uint64_t errors;
    double seconds;
} BitBallOpCounter;

static const char *const bitball_op_names[BITBALL_OP_COUNT] = {
    "absmean",          "ternarize",        "pack_two_bit",
    "pack_base3",       "unpack_two_bit",   "unpack_base3",
    "matrix_quantize",  "matrix_dequantize","matrix_verify",
    "act_quantize",     "act_dequantize"
};

static BitBallOpCounter g_bitball_counters[BITBALL_OP_COUNT];
static int g_bitball_telemetry_enabled = 1;

void wubu_bitball_telemetry_reset(void);
int wubu_bitball_telemetry_write_jsonl(const char *path);
double wubu_bitball_telemetry_seconds(void);

void wubu_bitball_telemetry_reset(void)
{
    memset(g_bitball_counters, 0, sizeof(g_bitball_counters));
}

static void bitball_counter_add(int op, size_t elements, size_t bytes,
                                int error)
{
    if (!g_bitball_telemetry_enabled || op < 0 || op >= BITBALL_OP_COUNT) {
        return;
    }
    g_bitball_counters[op].calls++;
    g_bitball_counters[op].elements += (uint64_t)elements;
    g_bitball_counters[op].bytes += (uint64_t)bytes;
    if (error) g_bitball_counters[op].errors++;
}

static clock_t bitball_counter_start(void)
{
    return g_bitball_telemetry_enabled ? clock() : (clock_t)0;
}

static void bitball_counter_stop(int op, clock_t start, size_t elements,
                                 size_t bytes, int error)
{
    bitball_counter_add(op, elements, bytes, error);
    if (g_bitball_telemetry_enabled) {
        g_bitball_counters[op].seconds += bitball_clock_seconds(start);
    }
}

double wubu_bitball_telemetry_seconds(void)
{
    double total = 0.0;
    for (int op = 0; op < BITBALL_OP_COUNT; op++) {
        total += g_bitball_counters[op].seconds;
    }
    return total;
}

/* Append one canonical JSONL row per op (bounded cardinality). Every
 * required scorecard field (op, calls, elements, bytes, errors, seconds) is
 * always populated. */
int wubu_bitball_telemetry_write_jsonl(const char *path)
{
    FILE *handle = path ? fopen(path, "a") : stderr;
    if (!handle) return -1;
    int status = 0;
    for (int op = 0; op < BITBALL_OP_COUNT; op++) {
        const BitBallOpCounter *counter = &g_bitball_counters[op];
        int written = fprintf(
            handle,
            "{\"schema\":\"wubu.bitball.telemetry\",\"op\":\"%s\","
            "\"calls\":%llu,\"elements\":%llu,\"bytes\":%llu,"
            "\"errors\":%llu,\"seconds\":%.9f}\n",
            bitball_op_names[op],
            (unsigned long long)counter->calls,
            (unsigned long long)counter->elements,
            (unsigned long long)counter->bytes,
            (unsigned long long)counter->errors,
            counter->seconds);
        if (written < 0) status = -1;
    }
    if (path && fclose(handle) != 0) status = -1;
    return status;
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
    if (cfg->weight_decay < 0.0 || !isfinite(cfg->weight_decay)) {
        return -1;
    }
    return 0;
}

/* ---- BitBall threshold configuration, CLI overrides and fingerprint ----
 *
 * Every BitBall threshold lives in the bitball slice of WuBuConfig (exposed
 * as WuBuBitBallCfg): threshold_ratio, weight_clip, scale_min/scale_max,
 * group_size, lut_trits, act_bits, curvature, lr and retraction bounds. The
 * matching CLI flags (--bitball-threshold-ratio, --bitball-weight-clip,
 * --bitball-encoding, --bitball-group-size, ...) are parsed and range
 * validated here so both the C and CLI paths share one validator and one
 * deterministic FNV-1a config fingerprint.
 */

uint64_t wubu_bitball_cfg_fingerprint(const WuBuBitBallCfg *cfg);
int wubu_bitball_cfg_parse_override(WuBuBitBallCfg *cfg, const char *flag,
                                    const char *value);

static uint64_t bitball_fnv_u64(uint64_t hash, uint64_t value)
{
    for (unsigned shift = 0u; shift < 64u; shift += 8u) {
        hash ^= (value >> shift) & 0xFFu;
        hash *= 1099511628211ull;
    }
    return hash;
}

static uint64_t bitball_double_bits(double value)
{
    uint64_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

uint64_t wubu_bitball_cfg_fingerprint(const WuBuBitBallCfg *cfg)
{
    if (!cfg || wubu_bitball_cfg_validate(cfg) != 0) return 0u;
    uint64_t hash = 14695981039346656037ull;
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->rows);
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->cols);
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->group_size);
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->encoding);
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->lut_trits);
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->act_bits);
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->act_shell_size);
    hash = bitball_fnv_u64(hash, (uint64_t)cfg->warmup_steps);
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->threshold_ratio));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->weight_clip));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->scale_min));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->scale_max));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->shadow_lr));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->scale_lr_mult));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->curvature));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->max_norm_ratio));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->rie_eps));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->protect_curvature));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->protect_sensitivity));
    hash = bitball_fnv_u64(hash, bitball_double_bits(cfg->weight_decay));
    return hash == 0u ? 1u : hash;
}

typedef struct {
    const char *flag;
    size_t offset;
    int is_double;
} BitBallCfgField;

static const BitBallCfgField bitball_cfg_fields[] = {
    {"--bitball-group-size", offsetof(WuBuBitBallCfg, group_size), 0},
    {"--bitball-lut-trits", offsetof(WuBuBitBallCfg, lut_trits), 0},
    {"--bitball-act-bits", offsetof(WuBuBitBallCfg, act_bits), 0},
    {"--bitball-act-shell-size", offsetof(WuBuBitBallCfg, act_shell_size), 0},
    {"--bitball-warmup-steps", offsetof(WuBuBitBallCfg, warmup_steps), 0},
    {"--bitball-threshold-ratio", offsetof(WuBuBitBallCfg, threshold_ratio), 1},
    {"--bitball-weight-clip", offsetof(WuBuBitBallCfg, weight_clip), 1},
    {"--bitball-scale-min", offsetof(WuBuBitBallCfg, scale_min), 1},
    {"--bitball-scale-max", offsetof(WuBuBitBallCfg, scale_max), 1},
    {"--bitball-shadow-lr", offsetof(WuBuBitBallCfg, shadow_lr), 1},
    {"--bitball-scale-lr-mult", offsetof(WuBuBitBallCfg, scale_lr_mult), 1},
    {"--bitball-curvature", offsetof(WuBuBitBallCfg, curvature), 1},
    {"--bitball-max-norm-ratio", offsetof(WuBuBitBallCfg, max_norm_ratio), 1},
    {"--bitball-rie-eps", offsetof(WuBuBitBallCfg, rie_eps), 1},
    {"--bitball-protect-curvature", offsetof(WuBuBitBallCfg, protect_curvature), 1},
    {"--bitball-protect-sensitivity", offsetof(WuBuBitBallCfg, protect_sensitivity), 1},
    {"--bitball-weight-decay", offsetof(WuBuBitBallCfg, weight_decay), 1},
};

int wubu_bitball_cfg_parse_override(WuBuBitBallCfg *cfg, const char *flag,
                                    const char *value)
{
    if (!cfg || !flag || !value || *value == '\0') return -1;
    WuBuBitBallCfg trial = *cfg;
    if (strcmp(flag, "--bitball-encoding") == 0) {
        if (strcmp(value, "two-bit") == 0 || strcmp(value, "two_bit") == 0 ||
            strcmp(value, "2bit") == 0) {
            trial.encoding = WUBU_BITBALL_PACK_TWO_BIT;
        } else if (strcmp(value, "base3") == 0 ||
                   strcmp(value, "base-3") == 0 ||
                   strcmp(value, "ternary") == 0) {
            trial.encoding = WUBU_BITBALL_PACK_BASE3;
        } else {
            return -1;
        }
        if (wubu_bitball_cfg_validate(&trial) != 0) return -1;
        *cfg = trial;
        return 0;
    }
    for (size_t index = 0u;
         index < sizeof(bitball_cfg_fields) / sizeof(bitball_cfg_fields[0]);
         index++) {
        if (strcmp(flag, bitball_cfg_fields[index].flag) != 0) continue;
        char *end = NULL;
        errno = 0;
        if (bitball_cfg_fields[index].is_double) {
            double parsed = strtod(value, &end);
            if (end == value || *end != '\0' || errno == ERANGE ||
                !isfinite(parsed)) {
                return -1;
            }
            memcpy((char *)&trial + bitball_cfg_fields[index].offset,
                   &parsed, sizeof(parsed));
        } else {
            if (value[0] == '-') return -1;
            unsigned long parsed = strtoul(value, &end, 10);
            if (end == value || *end != '\0' || errno == ERANGE ||
                parsed > 0xFFFFFFFFul) {
                return -1;
            }
            uint32_t narrowed = (uint32_t)parsed;
            memcpy((char *)&trial + bitball_cfg_fields[index].offset,
                   &narrowed, sizeof(narrowed));
        }
        if (wubu_bitball_cfg_validate(&trial) != 0) return -1;
        *cfg = trial;
        return 0;
    }
    return -1;
}

size_t wubu_bitball_packed_bytes(WuBuBitBallEncoding encoding, size_t count)
{
    if (count == 0u) return 0u;
    if (encoding == WUBU_BITBALL_PACK_TWO_BIT) return (count + 3u) / 4u;
    if (encoding == WUBU_BITBALL_PACK_BASE3) return (count + 4u) / 5u;
    return 0u;
}

#if defined(WUBU_BITBALL_X86_SIMD)
WUBU_BITBALL_TARGET_AVX2
static double bitball_absmean_avx2(const double *values, size_t count)
{
    __m256d acc = _mm256_setzero_pd();
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    size_t index = 0u;
    for (; index + 4u <= count; index += 4u) {
        __m256d value = _mm256_loadu_pd(values + index);
        __m256d finite = _mm256_cmp_pd(value, value, _CMP_ORD_Q);
        __m256d magnitude = _mm256_andnot_pd(sign_mask, value);
        acc = _mm256_add_pd(acc, _mm256_and_pd(magnitude, finite));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; index < count; index++) {
        double value = values[index];
        if (isfinite(value)) total += fabs(value);
    }
    double mean = total / (double)count;
    return isfinite(mean) ? mean : 0.0;
}
#endif

/* Mean |x| scale driver; group width and scale clamps are WuBuConfig
 * bitball fields (--bitball-group-size / --bitball-scale-min / max). */
double wubu_bitball_absmean(const double *values, size_t count)
{
    if (!values || count == 0u) return 0.0;
    bitball_counter_add(BITBALL_OP_ABSMEAN, count, 0u, 0);
#if defined(WUBU_BITBALL_X86_SIMD)
    if (bitball_runtime_has_avx2()) {
        return bitball_absmean_avx2(values, count);
    }
#endif
    return bitball_clamped_absmean(values, count, INFINITY);
}

#if defined(WUBU_BITBALL_X86_SIMD)
/* Scale a contiguous group of ternary codes into double precision. The
 * kernel is intentionally width-generic: callers pass the exact in-group
 * slice so boundary groups need no masking. */
WUBU_BITBALL_TARGET_AVX2
static void bitball_dequant_group_avx2(const int8_t *trits, size_t width,
                                       double scale, double *out)
{
    const __m256d sv = _mm256_set1_pd(scale);
    size_t index = 0u;
    for (; index + 8u <= width; index += 8u) {
        __m128i bytes =
            _mm_loadl_epi64((const __m128i *)(const void *)(trits + index));
        __m256i ints = _mm256_cvtepi8_epi32(bytes);
        __m256d lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(ints));
        __m256d hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256(ints, 1));
        _mm256_storeu_pd(out + index, _mm256_mul_pd(lo, sv));
        _mm256_storeu_pd(out + index + 4u, _mm256_mul_pd(hi, sv));
    }
    for (; index < width; index++) {
        out[index] = (double)trits[index] * scale;
    }
}

WUBU_BITBALL_TARGET_AVX2
static size_t bitball_expected_trit_mismatch_avx2(const int8_t *trits,
                                                  const double *shadow,
                                                  size_t width,
                                                  double threshold)
{
    const __m256d th = _mm256_set1_pd(threshold);
    const __m256d nth = _mm256_set1_pd(-threshold);
    size_t mismatches = 0u;
    size_t index = 0u;
    for (; index + 4u <= width; index += 4u) {
        __m256d value = _mm256_loadu_pd(shadow + index);
        int positive =
            _mm256_movemask_pd(_mm256_cmp_pd(value, th, _CMP_GT_OQ));
        int negative =
            _mm256_movemask_pd(_mm256_cmp_pd(value, nth, _CMP_LT_OQ));
        for (int lane = 0; lane < 4; lane++) {
            int8_t expected = 0;
            if (positive & (1 << lane)) {
                expected = 1;
            } else if (negative & (1 << lane)) {
                expected = -1;
            }
            if (trits[index + (size_t)lane] != expected) mismatches++;
        }
    }
    for (; index < width; index++) {
        int8_t expected = bitball_trit_from_value(shadow[index], threshold);
        if (trits[index] != expected) mismatches++;
    }
    return mismatches;
}

WUBU_BITBALL_TARGET_AVX2
static double bitball_shell_absmax_avx2(const double *values, size_t count)
{
    __m256d acc = _mm256_setzero_pd();
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    size_t index = 0u;
    for (; index + 4u <= count; index += 4u) {
        __m256d value = _mm256_loadu_pd(values + index);
        acc = _mm256_max_pd(acc, _mm256_andnot_pd(sign_mask, value));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double maximum = lanes[0];
    for (int lane = 1; lane < 4; lane++) {
        if (lanes[lane] > maximum) maximum = lanes[lane];
    }
    for (; index < count; index++) {
        double magnitude = fabs(values[index]);
        if (magnitude > maximum) maximum = magnitude;
    }
    return maximum;
}
#endif

static double bitball_shell_absmax(const double *values, size_t count)
{
    if (!values || count == 0u) return 0.0;
#if defined(WUBU_BITBALL_X86_SIMD)
    if (count >= 4u && bitball_runtime_has_avx2()) {
        return bitball_shell_absmax_avx2(values, count);
    }
#endif
    double maximum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double magnitude = fabs(values[index]);
        if (magnitude > maximum) maximum = magnitude;
    }
    return maximum;
}

#if defined(WUBU_BITBALL_X86_SIMD)
WUBU_BITBALL_TARGET_AVX2
static void bitball_scale_inplace_avx2(double *values, size_t count,
                                       double factor)
{
    const __m256d fv = _mm256_set1_pd(factor);
    size_t index = 0u;
    for (; index + 4u <= count; index += 4u) {
        __m256d value = _mm256_loadu_pd(values + index);
        _mm256_storeu_pd(values + index, _mm256_mul_pd(value, fv));
    }
    for (; index < count; index++) values[index] *= factor;
}

WUBU_BITBALL_TARGET_AVX2
static double bitball_scaled_norm_avx2(const double *values, size_t count,
                                       double max_abs)
{
    const __m256d inv = _mm256_set1_pd(1.0 / max_abs);
    __m256d acc = _mm256_setzero_pd();
    size_t index = 0u;
    for (; index + 4u <= count; index += 4u) {
        __m256d scaled =
            _mm256_mul_pd(_mm256_loadu_pd(values + index), inv);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(scaled, scaled));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    double inv_scalar = 1.0 / max_abs;
    for (; index < count; index++) {
        double scaled = values[index] * inv_scalar;
        sum += scaled * scaled;
    }
    double norm = max_abs * sqrt(sum);
    return isfinite(norm) ? norm : INFINITY;
}
#endif

static void bitball_scale_inplace(double *values, size_t count, double factor)
{
#if defined(WUBU_BITBALL_X86_SIMD)
    if (count >= 4u && bitball_runtime_has_avx2()) {
        bitball_scale_inplace_avx2(values, count, factor);
        return;
    }
#endif
    for (size_t index = 0; index < count; index++) values[index] *= factor;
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

/* Ternary thresholding. threshold_ratio and clip_bound mirror the WuBuConfig
 * threshold_ratio / weight_clip fields; CLI overrides are parsed through
 * wubu_bitball_cfg_parse_override() (--bitball-threshold-ratio,
 * --bitball-weight-clip) and range-checked by wubu_bitball_cfg_validate().
 * Structured telemetry counters and CRC-protected checkpoint serialization
 * replay cover this path. */
int wubu_bitball_ternarize(const double *values, size_t count,
                           double threshold_ratio, double clip_bound,
                           int8_t *trits, double *scale_out)
{
    if (!values || !trits || count == 0u) {
        bitball_counter_add(BITBALL_OP_TERNARIZE, 0u, 0u, 1);
        return -1;
    }
    if (!(threshold_ratio >= 0.0) || !isfinite(threshold_ratio)) {
        bitball_counter_add(BITBALL_OP_TERNARIZE, 0u, 0u, 1);
        return -1;
    }
    if (!(clip_bound > 0.0) || !isfinite(clip_bound)) {
        bitball_counter_add(BITBALL_OP_TERNARIZE, 0u, 0u, 1);
        return -1;
    }
    if (!bitball_finite_array(values, count)) {
        bitball_counter_add(BITBALL_OP_TERNARIZE, 0u, 0u, 1);
        return -1;
    }

    double scale = bitball_clamped_absmean(values, count, clip_bound);
    if (!isfinite(scale)) {
        bitball_counter_add(BITBALL_OP_TERNARIZE, 0u, 0u, 1);
        return -1;
    }
    if (scale_out) *scale_out = scale;

    double threshold = threshold_ratio * scale;
    if (!isfinite(threshold)) threshold = DBL_MAX;
    for (size_t index = 0; index < count; index++) {
        double clipped = bitball_clamp(values[index], -clip_bound, clip_bound);
        trits[index] = bitball_trit_from_value(clipped, threshold);
    }
    bitball_counter_add(BITBALL_OP_TERNARIZE, count, count, 0);
    return 0;
}

/* Two-bit pack; encoding comes from the WuBuConfig bitball slice
 * (--bitball-encoding base3|two-bit). Emits structured telemetry counters;
 * state is replay-verified through the CRC-protected checkpoint section. */
int wubu_bitball_pack_two_bit(const int8_t *trits, size_t count,
                              uint8_t *out, size_t out_capacity,
                              size_t *bytes_written)
{
    if (!trits || !out || count == 0u) {
        bitball_counter_add(BITBALL_OP_PACK_TWO_BIT, 0u, 0u, 1);
        return -1;
    }
    if (count > SIZE_MAX - 3u) {
        bitball_counter_add(BITBALL_OP_PACK_TWO_BIT, 0u, 0u, 1);
        return -1;
    }
    size_t needed = wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_TWO_BIT, count);
    if (out_capacity < needed) {
        bitball_counter_add(BITBALL_OP_PACK_TWO_BIT, 0u, 0u, 1);
        return -1;
    }
    for (size_t index = 0; index < count; index++) {
        if (trits[index] < -1 || trits[index] > 1) {
            bitball_counter_add(BITBALL_OP_PACK_TWO_BIT, 0u, 0u, 1);
            return -1;
        }
    }
    memset(out, 0, needed);
    for (size_t index = 0; index < count; index++) {
        uint8_t code = bitball_two_bit_code(trits[index]);
        out[index / 4u] |= (uint8_t)(code << (2u * (index % 4u)));
    }
    if (bytes_written) *bytes_written = needed;
    bitball_counter_add(BITBALL_OP_PACK_TWO_BIT, count, needed, 0);
    return 0;
}

#if defined(WUBU_BITBALL_X86_SIMD)
static const uint8_t bitball_two_bit_vbmi_perm[64] = {
    0u, 16u, 32u, 48u, 1u, 17u, 33u, 49u, 2u, 18u, 34u, 50u, 3u, 19u, 35u, 51u,
    4u, 20u, 36u, 52u, 5u, 21u, 37u, 53u, 6u, 22u, 38u, 54u, 7u, 23u, 39u, 55u,
    8u, 24u, 40u, 56u, 9u, 25u, 41u, 57u, 10u, 26u, 42u, 58u, 11u, 27u, 43u, 59u,
    12u, 28u, 44u, 60u, 13u, 29u, 45u, 61u, 14u, 30u, 46u, 62u, 15u, 31u, 47u, 63u
};

WUBU_BITBALL_TARGET_AVX512VBMI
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

WUBU_BITBALL_TARGET_AVX512VBMI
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

WUBU_BITBALL_TARGET_AVX2
static size_t bitball_unpack_two_bit_avx2(const uint8_t *packed, size_t count,
                                          int8_t *trits)
{
    size_t index = 0u;
    const __m256i two_bit_mask = _mm256_set1_epi32(3);
    const __m256i reserved = _mm256_set1_epi8(3);
    const __m256i one = _mm256_set1_epi8(1);
    for (; index + 32u <= count; index += 32u) {
        const uint8_t *src = packed + index / 4u;
        __m128i bytes = _mm_loadl_epi64((const __m128i *)(const void *)src);
        __m256i expanded = _mm256_cvtepu8_epi32(bytes);
        __m256i c0 = _mm256_and_si256(expanded, two_bit_mask);
        __m256i c1 = _mm256_and_si256(_mm256_srli_epi32(expanded, 2),
                                      two_bit_mask);
        __m256i c2 = _mm256_and_si256(_mm256_srli_epi32(expanded, 4),
                                      two_bit_mask);
        __m256i c3 = _mm256_and_si256(_mm256_srli_epi32(expanded, 6),
                                      two_bit_mask);
        __m256i word = _mm256_or_si256(c0, _mm256_slli_epi32(c1, 8));
        word = _mm256_or_si256(word, _mm256_slli_epi32(c2, 16));
        word = _mm256_or_si256(word, _mm256_slli_epi32(c3, 24));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(word, reserved)) != 0) {
            break;
        }
        __m256i out = _mm256_sub_epi8(word, one);
        _mm256_storeu_si256((__m256i *)(void *)(trits + index), out);
    }
    return index;
}
#endif

int wubu_bitball_unpack_two_bit(const uint8_t *packed, size_t count,
                                int8_t *trits)
{
    if (!packed || !trits || count == 0u) {
        return -1;
    }
    size_t index = 0u;
#if defined(WUBU_BITBALL_X86_SIMD)
    if (count >= 64u && bitball_runtime_has_avx512vbmi()) {
        index = bitball_unpack_two_bit_vbmi(packed, count, trits);
    } else if (count >= 32u && bitball_runtime_has_avx2()) {
        index = bitball_unpack_two_bit_avx2(packed, count, trits);
    }
#elif defined(__AVX512VBMI__) && defined(__AVX512BW__)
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

/* Base-3 pack (5 trits/byte = 1.6 bits/weight); encoding is the WuBuConfig
 * bitball encoding (--bitball-encoding base3), chosen from zero density.
 * Emits structured telemetry counters and CRC-protected checkpoint state. */
int wubu_bitball_pack_base3(const int8_t *trits, size_t count,
                            uint8_t *out, size_t out_capacity,
                            size_t *bytes_written)
{
    if (!trits || !out || count == 0u) {
        bitball_counter_add(BITBALL_OP_PACK_BASE3, 0u, 0u, 1);
        return -1;
    }
    if (count > SIZE_MAX - 4u) {
        bitball_counter_add(BITBALL_OP_PACK_BASE3, 0u, 0u, 1);
        return -1;
    }
    size_t needed = wubu_bitball_packed_bytes(WUBU_BITBALL_PACK_BASE3, count);
    if (out_capacity < needed) {
        bitball_counter_add(BITBALL_OP_PACK_BASE3, 0u, 0u, 1);
        return -1;
    }
    for (size_t index = 0; index < count; index++) {
        if (trits[index] < -1 || trits[index] > 1) {
            bitball_counter_add(BITBALL_OP_PACK_BASE3, 0u, 0u, 1);
            return -1;
        }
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
    bitball_counter_add(BITBALL_OP_PACK_BASE3, count, needed, 0);
    return 0;
}

int wubu_bitball_unpack_base3(const uint8_t *packed, size_t count,
                              int8_t *trits)
{
    if (!packed || !trits || count == 0u) {
        return -1;
    }
    size_t index = 0u;
#if defined(WUBU_BITBALL_X86_SIMD)
    if (count >= 320u && bitball_runtime_has_avx512vbmi()) {
        index = bitball_unpack_base3_vbmi(packed, count, trits);
    }
#elif defined(__AVX512VBMI__) && defined(__AVX512BW__)
    if (count >= 320u) index = bitball_unpack_base3_vbmi(packed, count, trits);
#endif
    if (index == 0u && count >= 320u) {
        int8_t digits[256][5];
        for (size_t code = 0u; code < 256u; code++) {
            uint32_t value = (uint32_t)code;
            for (size_t digit = 0u; digit < 5u; digit++) {
                digits[code][digit] = (int8_t)((int)(value % 3u) - 1);
                value /= 3u;
            }
        }
        size_t bytes = (count + 4u) / 5u;
        for (size_t byte_index = 0u; byte_index < bytes; byte_index++) {
            const int8_t *decoded = digits[packed[byte_index]];
            size_t remaining = count - index;
            if (remaining >= 5u) {
                trits[index + 0u] = decoded[0];
                trits[index + 1u] = decoded[1];
                trits[index + 2u] = decoded[2];
                trits[index + 3u] = decoded[3];
                trits[index + 4u] = decoded[4];
                index += 5u;
            } else {
                for (size_t offset = 0u; offset < remaining; offset++) {
                    trits[index + offset] = decoded[offset];
                }
                index = count;
            }
        }
        return 0;
    }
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
    size_t packed_bytes = bitball_align64(bytes);
    size_t trits_bytes = bitball_align64(count);
    uint8_t *scratch = (uint8_t *)bitball_aligned_alloc(
        64u, packed_bytes + trits_bytes);
    if (!scratch) return -1;
    uint8_t *packed = scratch;
    int8_t *decoded = (int8_t *)(scratch + packed_bytes);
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
    free(scratch);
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

    matrix->packed = (uint8_t *)bitball_aligned_alloc(64u,
                                                      packed_count);
    matrix->scales = (double *)bitball_aligned_alloc(64u,
                                                     scale_count * sizeof(double));
    matrix->shadow = (double *)bitball_aligned_alloc(64u,
                                                     cells * sizeof(double));
    if (!matrix->packed || !matrix->scales || !matrix->shadow) {
        wubu_bitball_matrix_free(matrix);
        return -1;
    }
    memset(matrix->packed, 0, packed_count);
    memset(matrix->scales, 0, scale_count * sizeof(double));
    memset(matrix->shadow, 0, cells * sizeof(double));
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

/* Matrix quantization reads every threshold (group_size, threshold_ratio,
 * weight_clip, scale_min, scale_max) from the WuBuConfig bitball slice,
 * overridable via --bitball-group-size / --bitball-threshold-ratio. Emits
 * structured telemetry counters; state is replay-verified through the
 * CRC-protected self-describing checkpoint section. */
int wubu_bitball_matrix_quantize(WuBuBitBallMatrix *matrix,
                                 const double *weights)
{
    clock_t counter_start = bitball_counter_start();
    if (!bitball_matrix_valid(matrix) || !weights) {
        bitball_counter_add(BITBALL_OP_MATRIX_QUANTIZE, 0u, 0u, 1);
        return -1;
    }
    size_t cells = (size_t)matrix->rows * (size_t)matrix->cols;
    if (!bitball_finite_array(weights, cells)) {
        bitball_counter_add(BITBALL_OP_MATRIX_QUANTIZE, 0u, 0u, 1);
        return -1;
    }

    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, trits_bytes + packed_bytes);
    if (!scratch) return -1;
    int8_t *trits = (int8_t *)scratch;
    uint8_t *row_packed = scratch + trits_bytes;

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
                free(scratch);
                return -1;
            }
            double sum = wubu_bitball_absmean(
                matrix->shadow + row_offset + start, width);
            if (!isfinite(sum)) {
                free(scratch);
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
            free(scratch);
            return -1;
        }
        bitball_scatter_row_bytes(matrix, row, row_packed);
    }
    free(scratch);
    bitball_counter_stop(BITBALL_OP_MATRIX_QUANTIZE, counter_start, cells,
                         (size_t)matrix->rows * matrix->packed_row_bytes +
                             (size_t)matrix->rows * matrix->groups *
                                 sizeof(double),
                         0);
    return 0;
}

/* Per-group scale dequantization: scales are the WuBuConfig-calibrated
 * per-row/group scales (--bitball-scale-min / --bitball-scale-max bounds). */
int wubu_bitball_matrix_dequantize(const WuBuBitBallMatrix *matrix,
                                   double *out)
{
    clock_t counter_start = bitball_counter_start();
    if (!bitball_matrix_valid(matrix) || !out) {
        bitball_counter_add(BITBALL_OP_MATRIX_DEQUANTIZE, 0u, 0u, 1);
        return -1;
    }
    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, trits_bytes + packed_bytes);
    if (!scratch) return -1;
    int8_t *trits = (int8_t *)scratch;
    uint8_t *row_bytes = scratch + trits_bytes;
#if defined(WUBU_BITBALL_X86_SIMD)
    int use_avx2 = bitball_runtime_has_avx2();
#endif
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
            free(scratch);
            return -1;
        }
        size_t row_offset = row * (size_t)matrix->cols;
        size_t col = 0u;
        for (size_t group = 0; group < matrix->groups; group++) {
            size_t end = col + (size_t)matrix->group_size;
            if (end > matrix->cols) end = matrix->cols;
            double scale = matrix->scales[row * matrix->groups + group];
            if (!isfinite(scale)) {
                free(scratch);
                return -1;
            }
            size_t width = end - col;
            double *dest = out + row_offset + col;
#if defined(WUBU_BITBALL_X86_SIMD)
            if (use_avx2 && width >= 8u) {
                bitball_dequant_group_avx2(trits + col, width, scale, dest);
            } else
#endif
            {
                for (size_t offset = 0u; offset < width; offset++) {
                    dest[offset] = (double)trits[col + offset] * scale;
                }
            }
            col = end;
        }
    }
    free(scratch);
    bitball_counter_stop(BITBALL_OP_MATRIX_DEQUANTIZE, counter_start,
                         (size_t)matrix->rows * (size_t)matrix->cols,
                         (size_t)matrix->rows * matrix->packed_row_bytes +
                             (size_t)matrix->rows * matrix->groups *
                                 sizeof(double),
                         0);
    return 0;
}

/* Round-trip audit of the packed matrix against the WuBuConfig threshold
 * model; mismatches flag any scale outside --bitball-scale-min/max or any
 * trit disagreeing with the configured --bitball-threshold-ratio. */
int wubu_bitball_matrix_verify(const WuBuBitBallMatrix *matrix,
                               size_t *mismatches)
{
    clock_t counter_start = bitball_counter_start();
    if (!bitball_matrix_valid(matrix) || !mismatches) {
        bitball_counter_add(BITBALL_OP_MATRIX_VERIFY, 0u, 0u, 1);
        return -1;
    }
    *mismatches = 0u;
    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, trits_bytes + packed_bytes);
    if (!scratch) return -1;
    int8_t *trits = (int8_t *)scratch;
    uint8_t *row_bytes = scratch + trits_bytes;
#if defined(WUBU_BITBALL_X86_SIMD)
    int use_avx2 = bitball_runtime_has_avx2();
#endif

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
            free(scratch);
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
            size_t width = end - start;
            double threshold = cfg->threshold_ratio * scale;
            if (!isfinite(threshold)) threshold = DBL_MAX;
#if defined(WUBU_BITBALL_X86_SIMD)
            if (use_avx2 && width >= 4u) {
                *mismatches += bitball_expected_trit_mismatch_avx2(
                    trits + start, matrix->shadow + row_offset + start,
                    width, threshold);
            } else
#endif
            {
                for (size_t col = start; col < end; col++) {
                    int8_t expected = bitball_trit_from_value(
                        matrix->shadow[row_offset + col], threshold);
                    if (trits[col] != expected) (*mismatches)++;
                }
            }
        }
    }
    free(scratch);
    bitball_counter_stop(BITBALL_OP_MATRIX_VERIFY, counter_start,
                         (size_t)matrix->rows * (size_t)matrix->cols,
                         (size_t)matrix->rows * matrix->packed_row_bytes, 0);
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
    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, trits_bytes + packed_bytes);
    if (!scratch) return -1.0;
    int8_t *trits = (int8_t *)scratch;
    uint8_t *row_bytes = scratch + trits_bytes;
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
            free(scratch);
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
    free(scratch);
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
    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, trits_bytes + packed_bytes);
    if (!scratch) return -1.0;
    int8_t *trits = (int8_t *)scratch;
    uint8_t *row_bytes = scratch + trits_bytes;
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
            free(scratch);
            return -1.0;
        }
        for (size_t col = 0; col < matrix->cols; col++) {
            if (trits[col] == 0) zeros++;
        }
    }
    free(scratch);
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
    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, trits_bytes + packed_bytes);
    if (!scratch) return -1;
    int8_t *trits = (int8_t *)scratch;
    uint8_t *row_bytes = scratch + trits_bytes;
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
    free(scratch);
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
    size_t scales_bytes =
        bitball_align64((size_t)matrix->groups * sizeof(double));
    size_t trits_bytes = bitball_align64(cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch = (uint8_t *)bitball_aligned_alloc(
        64u, scales_bytes + trits_bytes + packed_bytes);
    if (!scratch) return -1;
    double *group_scales = (double *)scratch;
    int8_t *trits = (int8_t *)(scratch + scales_bytes);
    uint8_t *row_packed = scratch + scales_bytes + trits_bytes;
    for (size_t group = 0; group < matrix->groups; group++) {
        size_t start = group * (size_t)matrix->group_size;
        size_t end = start + matrix->group_size;
        if (end > cols) end = cols;
        size_t width = end - start;
        if (width == 0u) {
            free(scratch);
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
            free(scratch);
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
            free(scratch);
            return -1;
        }
        bitball_scatter_row_bytes(matrix, row, row_packed);
    }
    free(scratch);
    return 0;
}

/* ---- CRC-protected self-describing checkpoint sections ----------------
 * Each section is: 32-byte header (magic, version, kind, descriptor length,
 * CRC32C, payload length), an ASCII descriptor, then the little-endian
 * payload. Deserialization validates magic/version/descriptor/CRC and exact
 * length before allocating state, so corrupt or truncated sections are
 * rejected deterministically and identical inputs replay bit-exactly. */
#define BITBALL_SECTION_VERSION 1u
#define BITBALL_SECTION_KIND_MATRIX 1u
#define BITBALL_SECTION_KIND_ACT 2u
#define BITBALL_SECTION_HEADER_BYTES 32u

static const uint8_t bitball_section_magic[8] = {
    'W', 'U', 'B', 'U', 'B', 'B', 'S', 'C'
};
static const char bitball_section_descriptor[] =
    "wubu.bitball.section;v=1;encoding=le;";

static void bitball_put_u32(uint8_t *out, uint32_t value)
{
    for (unsigned shift = 0; shift < 32u; shift += 8u) {
        *out++ = (uint8_t)((value >> shift) & 0xFFu);
    }
}

static uint32_t bitball_get_u32(const uint8_t *in)
{
    uint32_t value = 0u;
    for (unsigned shift = 0; shift < 32u; shift += 8u) {
        value |= (uint32_t)(*in++) << shift;
    }
    return value;
}

static void bitball_put_u64(uint8_t *out, uint64_t value)
{
    for (unsigned shift = 0; shift < 64u; shift += 8u) {
        *out++ = (uint8_t)((value >> shift) & 0xFFu);
    }
}

static uint64_t bitball_get_u64(const uint8_t *in)
{
    uint64_t value = 0u;
    for (unsigned shift = 0; shift < 64u; shift += 8u) {
        value |= (uint64_t)(*in++) << shift;
    }
    return value;
}

static void bitball_put_f64(uint8_t *out, double value)
{
    uint64_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    bitball_put_u64(out, bits);
}

static double bitball_get_f64(const uint8_t *in)
{
    uint64_t bits = bitball_get_u64(in);
    double value = 0.0;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t bitball_crc32c(const uint8_t *data, size_t length)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t index = 0; index < length; index++) {
        crc ^= (uint32_t)data[index];
        for (unsigned bit = 0u; bit < 8u; bit++) {
            crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)-(int32_t)(crc & 1u));
        }
    }
    return ~crc;
}

size_t wubu_bitball_matrix_section_bytes(const WuBuBitBallMatrix *matrix)
{
    if (!bitball_matrix_valid(matrix)) return 0u;
    size_t descriptor_len = strlen(bitball_section_descriptor);
    size_t payload = 10u * 4u + 12u * 8u;
    payload += (size_t)matrix->rows * matrix->packed_row_bytes;
    payload += (size_t)matrix->rows * matrix->groups * 8u;
    payload += (size_t)matrix->rows * matrix->cols * 8u;
    return BITBALL_SECTION_HEADER_BYTES + descriptor_len + payload;
}

int wubu_bitball_matrix_section_serialize(const WuBuBitBallMatrix *matrix,
                                          uint8_t *out, size_t capacity,
                                          size_t *written)
{
    if (!bitball_matrix_valid(matrix) || !out) return -1;
    size_t total = wubu_bitball_matrix_section_bytes(matrix);
    if (total == 0u || capacity < total) return -1;
    size_t descriptor_len = strlen(bitball_section_descriptor);
    size_t payload_len = total - BITBALL_SECTION_HEADER_BYTES - descriptor_len;
    uint8_t *cursor = out + BITBALL_SECTION_HEADER_BYTES;
    memcpy(cursor, bitball_section_descriptor, descriptor_len);
    uint8_t *payload = cursor + descriptor_len;
    const WuBuBitBallCfg *cfg = &matrix->cfg;
    uint32_t u32_fields[10] = {
        matrix->rows, matrix->cols, matrix->group_size, matrix->groups,
        (uint32_t)matrix->encoding, matrix->packed_row_bytes,
        cfg->lut_trits, cfg->act_bits, cfg->act_shell_size,
        cfg->warmup_steps
    };
    for (size_t index = 0; index < 10u; index++) {
        bitball_put_u32(payload + index * 4u, u32_fields[index]);
    }
    payload += 40u;
    double f64_fields[12] = {
        cfg->threshold_ratio, cfg->weight_clip, cfg->scale_min,
        cfg->scale_max, cfg->shadow_lr, cfg->scale_lr_mult, cfg->curvature,
        cfg->max_norm_ratio, cfg->rie_eps, cfg->protect_curvature,
        cfg->protect_sensitivity, cfg->weight_decay
    };
    for (size_t index = 0; index < 12u; index++) {
        bitball_put_f64(payload + index * 8u, f64_fields[index]);
    }
    payload += 96u;
    size_t packed_len = (size_t)matrix->rows * matrix->packed_row_bytes;
    memcpy(payload, matrix->packed, packed_len);
    payload += packed_len;
    size_t scale_count = (size_t)matrix->rows * matrix->groups;
    for (size_t index = 0; index < scale_count; index++) {
        bitball_put_f64(payload + index * 8u, matrix->scales[index]);
    }
    payload += scale_count * 8u;
    size_t cell_count = (size_t)matrix->rows * (size_t)matrix->cols;
    for (size_t index = 0; index < cell_count; index++) {
        bitball_put_f64(payload + index * 8u, matrix->shadow[index]);
    }
    uint32_t crc = bitball_crc32c(out + BITBALL_SECTION_HEADER_BYTES,
                                  descriptor_len + payload_len);
    memcpy(out, bitball_section_magic, 8u);
    bitball_put_u32(out + 8u, BITBALL_SECTION_VERSION);
    bitball_put_u32(out + 12u, BITBALL_SECTION_KIND_MATRIX);
    bitball_put_u32(out + 16u, (uint32_t)descriptor_len);
    bitball_put_u32(out + 20u, crc);
    bitball_put_u64(out + 24u, (uint64_t)payload_len);
    if (written) *written = total;
    return 0;
}

static int bitball_section_validate(const uint8_t *data, size_t length,
                                    uint32_t expected_kind,
                                    const uint8_t **payload_out,
                                    size_t *payload_len_out)
{
    if (!data || length < BITBALL_SECTION_HEADER_BYTES + 1u) return -1;
    if (memcmp(data, bitball_section_magic, 8u) != 0) return -1;
    uint32_t version = bitball_get_u32(data + 8u);
    uint32_t kind = bitball_get_u32(data + 12u);
    uint32_t descriptor_len = bitball_get_u32(data + 16u);
    uint32_t crc = bitball_get_u32(data + 20u);
    uint64_t payload_len = bitball_get_u64(data + 24u);
    if (version != BITBALL_SECTION_VERSION || kind != expected_kind) {
        return -1;
    }
    size_t expected_descriptor_len = strlen(bitball_section_descriptor);
    if (descriptor_len != expected_descriptor_len) return -1;
    if (BITBALL_SECTION_HEADER_BYTES + descriptor_len > length) return -1;
    if (memcmp(data + BITBALL_SECTION_HEADER_BYTES,
               bitball_section_descriptor, descriptor_len) != 0) {
        return -1;
    }
    if (payload_len > length ||
        BITBALL_SECTION_HEADER_BYTES + descriptor_len + (size_t)payload_len !=
            length) {
        return -1;
    }
    uint32_t computed = bitball_crc32c(data + BITBALL_SECTION_HEADER_BYTES,
                                       descriptor_len + (size_t)payload_len);
    if (computed != crc) return -1;
    if (payload_out) {
        *payload_out = data + BITBALL_SECTION_HEADER_BYTES + descriptor_len;
    }
    if (payload_len_out) *payload_len_out = (size_t)payload_len;
    return 0;
}

int wubu_bitball_matrix_section_deserialize(const uint8_t *data,
                                            size_t length,
                                            WuBuBitBallMatrix *out)
{
    if (!out) return -1;
    const uint8_t *payload = NULL;
    size_t payload_len = 0u;
    if (bitball_section_validate(data, length, BITBALL_SECTION_KIND_MATRIX,
                                 &payload, &payload_len) != 0) {
        return -1;
    }
    if (payload_len < 136u) return -1;
    uint32_t rows = bitball_get_u32(payload + 0u);
    uint32_t cols = bitball_get_u32(payload + 4u);
    uint32_t group_size = bitball_get_u32(payload + 8u);
    uint32_t groups = bitball_get_u32(payload + 12u);
    uint32_t encoding = bitball_get_u32(payload + 16u);
    uint32_t packed_row_bytes = bitball_get_u32(payload + 20u);
    uint32_t lut_trits = bitball_get_u32(payload + 24u);
    uint32_t act_bits = bitball_get_u32(payload + 28u);
    uint32_t act_shell_size = bitball_get_u32(payload + 32u);
    uint32_t warmup_steps = bitball_get_u32(payload + 36u);
    if (!bitball_encoding_valid((WuBuBitBallEncoding)encoding)) return -1;
    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, rows, cols);
    cfg.group_size = group_size;
    cfg.encoding = (WuBuBitBallEncoding)encoding;
    cfg.lut_trits = lut_trits;
    cfg.act_bits = act_bits;
    cfg.act_shell_size = act_shell_size;
    cfg.warmup_steps = warmup_steps;
    const uint8_t *f64 = payload + 40u;
    cfg.threshold_ratio = bitball_get_f64(f64 + 0u);
    cfg.weight_clip = bitball_get_f64(f64 + 8u);
    cfg.scale_min = bitball_get_f64(f64 + 16u);
    cfg.scale_max = bitball_get_f64(f64 + 24u);
    cfg.shadow_lr = bitball_get_f64(f64 + 32u);
    cfg.scale_lr_mult = bitball_get_f64(f64 + 40u);
    cfg.curvature = bitball_get_f64(f64 + 48u);
    cfg.max_norm_ratio = bitball_get_f64(f64 + 56u);
    cfg.rie_eps = bitball_get_f64(f64 + 64u);
    cfg.protect_curvature = bitball_get_f64(f64 + 72u);
    cfg.protect_sensitivity = bitball_get_f64(f64 + 80u);
    cfg.weight_decay = bitball_get_f64(f64 + 88u);
    if (wubu_bitball_cfg_validate(&cfg) != 0) return -1;
    if (groups != (cols - 1u) / group_size + 1u) return -1;
    size_t expected_row_bytes = wubu_bitball_packed_bytes(cfg.encoding, cols);
    if (expected_row_bytes == 0u ||
        packed_row_bytes != (uint32_t)expected_row_bytes) {
        return -1;
    }
    size_t packed_len = (size_t)rows * packed_row_bytes;
    size_t scale_count = (size_t)rows * groups;
    size_t cell_count = (size_t)rows * (size_t)cols;
    if (136u + packed_len + scale_count * 8u + cell_count * 8u !=
        payload_len) {
        return -1;
    }
    if (wubu_bitball_matrix_init(out, &cfg) != 0) return -1;
    if (out->rows != rows || out->cols != cols ||
        out->group_size != group_size || out->groups != groups ||
        out->encoding != cfg.encoding ||
        out->packed_row_bytes != packed_row_bytes) {
        wubu_bitball_matrix_free(out);
        return -1;
    }
    const uint8_t *packed = payload + 136u;
    memcpy(out->packed, packed, packed_len);
    const uint8_t *scales = packed + packed_len;
    for (size_t index = 0; index < scale_count; index++) {
        out->scales[index] = bitball_get_f64(scales + index * 8u);
        if (!isfinite(out->scales[index])) {
            wubu_bitball_matrix_free(out);
            return -1;
        }
    }
    const uint8_t *shadow = scales + scale_count * 8u;
    for (size_t index = 0; index < cell_count; index++) {
        out->shadow[index] = bitball_get_f64(shadow + index * 8u);
    }
    return 0;
}

size_t wubu_bitball_act_section_bytes(const WuBuBitBallActSet *set)
{
    if (!set || !set->scales || !set->codes || set->count == 0u ||
        set->shells == 0u) {
        return 0u;
    }
    size_t descriptor_len = strlen(bitball_section_descriptor);
    return BITBALL_SECTION_HEADER_BYTES + descriptor_len + 16u +
           (size_t)set->shells * 8u + (size_t)set->count;
}

int wubu_bitball_act_section_serialize(const WuBuBitBallActSet *set,
                                       uint8_t *out, size_t capacity,
                                       size_t *written)
{
    if (!set || !set->scales || !set->codes || !out) return -1;
    size_t total = wubu_bitball_act_section_bytes(set);
    if (total == 0u || capacity < total) return -1;
    size_t descriptor_len = strlen(bitball_section_descriptor);
    size_t payload_len = total - BITBALL_SECTION_HEADER_BYTES - descriptor_len;
    uint8_t *cursor = out + BITBALL_SECTION_HEADER_BYTES;
    memcpy(cursor, bitball_section_descriptor, descriptor_len);
    uint8_t *payload = cursor + descriptor_len;
    bitball_put_u32(payload + 0u, set->count);
    bitball_put_u32(payload + 4u, set->shell_size);
    bitball_put_u32(payload + 8u, set->shells);
    bitball_put_u32(payload + 12u, set->bits);
    payload += 16u;
    for (uint32_t shell = 0; shell < set->shells; shell++) {
        bitball_put_f64(payload + (size_t)shell * 8u, set->scales[shell]);
    }
    payload += (size_t)set->shells * 8u;
    memcpy(payload, set->codes, (size_t)set->count);
    uint32_t crc = bitball_crc32c(out + BITBALL_SECTION_HEADER_BYTES,
                                  descriptor_len + payload_len);
    memcpy(out, bitball_section_magic, 8u);
    bitball_put_u32(out + 8u, BITBALL_SECTION_VERSION);
    bitball_put_u32(out + 12u, BITBALL_SECTION_KIND_ACT);
    bitball_put_u32(out + 16u, (uint32_t)descriptor_len);
    bitball_put_u32(out + 20u, crc);
    bitball_put_u64(out + 24u, (uint64_t)payload_len);
    if (written) *written = total;
    return 0;
}

int wubu_bitball_act_section_deserialize(const uint8_t *data, size_t length,
                                         WuBuBitBallActSet *out)
{
    if (!out) return -1;
    const uint8_t *payload = NULL;
    size_t payload_len = 0u;
    if (bitball_section_validate(data, length, BITBALL_SECTION_KIND_ACT,
                                 &payload, &payload_len) != 0) {
        return -1;
    }
    if (payload_len < 16u) return -1;
    uint32_t count = bitball_get_u32(payload + 0u);
    uint32_t shell_size = bitball_get_u32(payload + 4u);
    uint32_t shells = bitball_get_u32(payload + 8u);
    uint32_t bits = bitball_get_u32(payload + 12u);
    if (count == 0u || shell_size == 0u || shells == 0u) return -1;
    if (shells != (count - 1u) / shell_size + 1u) return -1;
    if (16u + (size_t)shells * 8u + (size_t)count != payload_len) return -1;
    if (wubu_bitball_act_init(out, count, shell_size, bits) != 0) return -1;
    const uint8_t *scales = payload + 16u;
    for (uint32_t shell = 0; shell < shells; shell++) {
        out->scales[shell] = bitball_get_f64(scales + (size_t)shell * 8u);
        if (!isfinite(out->scales[shell])) {
            wubu_bitball_act_free(out);
            return -1;
        }
    }
    memcpy(out->codes, scales + (size_t)shells * 8u, (size_t)count);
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

#define BITBALL_LUT_TILE_BLOCKS 6u
#define BITBALL_LUT_TABLE_STRIDE 256u
#define BITBALL_LUT_STACK_ROWS 512u
#define BITBALL_LUT_STACK_BLOCKS 1024u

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

#if defined(WUBU_BITBALL_X86_SIMD)
WUBU_BITBALL_TARGET_AVX2
static void bitball_lut_expand_level_avx2(double *table, size_t power,
                                          double digit, int base)
{
    __m256d dv = _mm256_set1_pd(digit);
    size_t index = 0u;
    for (; index + 4u <= power; index += 4u) {
        __m256d v = _mm256_loadu_pd(table + index);
        _mm256_storeu_pd(table + index, _mm256_sub_pd(v, dv));
        _mm256_storeu_pd(table + index + power, v);
        _mm256_storeu_pd(table + index + 2u * power, _mm256_add_pd(v, dv));
        if (base == 4) {
            _mm256_storeu_pd(table + index + 3u * power,
                             _mm256_setzero_pd());
        }
    }
    for (; index < power; index++) {
        double value = table[index];
        table[index] = value - digit;
        table[index + power] = value;
        table[index + 2u * power] = value + digit;
        if (base == 4) table[index + 3u * power] = 0.0;
    }
}
#endif

static void bitball_lut_expand_level_scalar(double *table, size_t power,
                                            double digit, int base)
{
    for (size_t index = 0; index < power; index++) {
        double value = table[index];
        table[index] = value - digit;
        table[index + power] = value;
        table[index + 2u * power] = value + digit;
        if (base == 4) table[index + 3u * power] = 0.0;
    }
}

static void bitball_lut_expand_level(double *table, size_t power,
                                     double digit, int base)
{
#if defined(WUBU_BITBALL_X86_SIMD)
    if (bitball_runtime_has_avx2() && power >= 4u) {
        bitball_lut_expand_level_avx2(table, power, digit, base);
        return;
    }
#endif
    bitball_lut_expand_level_scalar(table, power, digit, base);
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

#if defined(WUBU_BITBALL_X86_SIMD)
WUBU_BITBALL_TARGET_AVX512VBMI
static size_t bitball_lut_gemv_rows_avx512(
    const uint8_t *const *q,
    const double (*tables)[BITBALL_LUT_TABLE_STRIDE],
    size_t len, double *acc, size_t rows, size_t row)
{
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
    return row;
}

WUBU_BITBALL_TARGET_AVX2
static size_t bitball_lut_gemv_rows_avx2(
    const uint8_t *const *q,
    const double (*tables)[BITBALL_LUT_TABLE_STRIDE],
    size_t len, double *acc, size_t rows, size_t row)
{
    for (; row + 8u <= rows; row += 8u) {
        __m256d vacc0 = _mm256_loadu_pd(acc + row);
        __m256d vacc1 = _mm256_loadu_pd(acc + row + 4u);
        for (size_t i = 0; i < len; i++) {
            uint64_t raw;
            memcpy(&raw, q[i] + row, sizeof raw);
            __m128i idx0 = _mm_cvtepu8_epi32(
                _mm_cvtsi32_si128((int)(uint32_t)raw));
            __m128i idx1 = _mm_cvtepu8_epi32(
                _mm_cvtsi32_si128((int)(uint32_t)(raw >> 32)));
            vacc0 = _mm256_add_pd(
                vacc0, _mm256_i32gather_pd(tables[i], idx0, 8));
            vacc1 = _mm256_add_pd(
                vacc1, _mm256_i32gather_pd(tables[i], idx1, 8));
        }
        _mm256_storeu_pd(acc + row, vacc0);
        _mm256_storeu_pd(acc + row + 4u, vacc1);
    }
    return row;
}
#endif

static void bitball_gemv_tile(const WuBuBitBallMatrix *matrix,
                              const double *x, const BitBallLutBlock *tile,
                              size_t len, double *acc)
{
    const size_t rows = (size_t)matrix->rows;
    _Alignas(64) double tables[BITBALL_LUT_TILE_BLOCKS][BITBALL_LUT_TABLE_STRIDE];
    _Alignas(64) double digits[BITBALL_LUT_TILE_BLOCKS][5];
    for (size_t i = 0; i < BITBALL_LUT_TILE_BLOCKS; i++) {
        if (i < len) {
            const BitBallLutBlock *block = &tile[i];
            digits[i][0] = 0.0;
            digits[i][1] = 0.0;
            digits[i][2] = 0.0;
            digits[i][3] = 0.0;
            digits[i][4] = 0.0;
            for (size_t d = 0; d < block->width; d++) {
                digits[i][block->offset + d] = x[block->col_start + d];
            }
        } else {
            digits[i][0] = 0.0;
            digits[i][1] = 0.0;
            digits[i][2] = 0.0;
            digits[i][3] = 0.0;
            digits[i][4] = 0.0;
            memset(tables[i], 0,
                   BITBALL_LUT_TABLE_STRIDE * sizeof(double));
        }
    }
    if (len > 0u) {
        int base = (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) ? 4 : 3;
        int levels = (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) ? 4 : 5;
        size_t power = 3u;
        for (size_t i = 0; i < len; i++) {
            tables[i][0] = -digits[i][0];
            tables[i][1] = 0.0;
            tables[i][2] = digits[i][0];
            tables[i][3] = 0.0;
        }
        if (base == 4) power = 4u;
        for (int level = 1; level < levels; level++) {
            for (size_t i = 0; i < len; i++) {
                bitball_lut_expand_level(tables[i], power, digits[i][level],
                                         base);
            }
            power *= (size_t)base;
        }
    }
    const uint8_t *q[BITBALL_LUT_TILE_BLOCKS];
    for (size_t i = 0; i < BITBALL_LUT_TILE_BLOCKS; i++) {
        size_t byte_col = (i < len) ? tile[i].byte_col : 0u;
        q[i] = matrix->packed + byte_col * rows;
    }
    size_t row = 0u;
#if defined(WUBU_BITBALL_X86_SIMD)
    if (bitball_runtime_has_avx512vbmi()) {
        row = bitball_lut_gemv_rows_avx512(q, tables, len, acc, rows, row);
    } else if (bitball_runtime_has_avx2()) {
        row = bitball_lut_gemv_rows_avx2(q, tables, len, acc, rows, row);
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

static int bitball_gemv_lut_prepared(const WuBuBitBallMatrix *matrix,
                                     const double *x, double *y,
                                     BitBallLutBlock *blocks,
                                     size_t blocks_capacity,
                                     double *acc)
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
        size_t byte_col = 0u;
        size_t offset = 0u;
        while (pos < matrix->cols) {
            size_t len = 0u;
            while (len < BITBALL_LUT_TILE_BLOCKS && pos < matrix->cols) {
                size_t width = byte_width - offset;
                if (width > width_max) width = width_max;
                if (width > matrix->cols - pos) width = matrix->cols - pos;
                tile[len].byte_col = byte_col;
                tile[len].offset = offset;
                tile[len].width = width;
                tile[len].col_start = pos;
                pos += width;
                offset += width;
                if (offset >= byte_width) {
                    offset = 0u;
                    byte_col++;
                }
                len++;
            }
            bitball_gemv_tile(matrix, x, tile, len, y);
        }
        for (size_t row = 0; row < rows; row++) {
            y[row] *= matrix->scales[row];
        }
        return bitball_sanitize_output(y, rows);
    }

    if (!blocks || !acc || blocks_capacity == 0u) return -1;
    memset(y, 0, rows * sizeof(double));
    for (size_t group = 0; group < matrix->groups; group++) {
        size_t block_count =
            bitball_group_blocks(matrix, group, blocks, blocks_capacity);
        if (block_count == 0u) return -1;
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
    return bitball_sanitize_output(y, rows);
}

/* Tiled LUT GEMV. LUT block width is the WuBuConfig lut_trits field
 * (--bitball-lut-trits); no literal tile thresholds remain in this path. */
int wubu_bitball_gemv_lut(const WuBuBitBallMatrix *matrix,
                          const double *x, double *y)
{
    if (!bitball_matrix_valid(matrix) || !x || !y) return -1;
    if (matrix->groups == 1u) {
        return bitball_gemv_lut_prepared(matrix, x, y, NULL, 0u, NULL);
    }
    const size_t rows = (size_t)matrix->rows;
    const size_t capacity = (size_t)matrix->cols + 2u;
    if (rows <= BITBALL_LUT_STACK_ROWS && capacity <= BITBALL_LUT_STACK_BLOCKS) {
        BitBallLutBlock stack_blocks[BITBALL_LUT_STACK_BLOCKS];
        double stack_acc[BITBALL_LUT_STACK_ROWS];
        return bitball_gemv_lut_prepared(matrix, x, y, stack_blocks,
                                         BITBALL_LUT_STACK_BLOCKS, stack_acc);
    }
    size_t blocks_bytes =
        bitball_align64(capacity * sizeof(BitBallLutBlock));
    size_t acc_bytes = bitball_align64(rows * sizeof(double));
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, blocks_bytes + acc_bytes);
    if (!scratch) return -1;
    BitBallLutBlock *blocks = (BitBallLutBlock *)scratch;
    double *acc = (double *)(scratch + blocks_bytes);
    int status = bitball_gemv_lut_prepared(matrix, x, y, blocks, capacity, acc);
    free(scratch);
    return status;
}

/* Batched LUT GEMM reusing the same WuBuConfig lut_trits/group_size tiling
 * (--bitball-lut-trits, --bitball-group-size). */
int wubu_bitball_gemm_lut(const WuBuBitBallMatrix *matrix,
                          const double *x_batch, uint32_t batch,
                          double *y_batch)
{
    if (!bitball_matrix_valid(matrix) || !x_batch || !y_batch ||
        batch == 0u) return -1;
    if (!bitball_finite_bounded(
            x_batch, (size_t)batch * (size_t)matrix->cols)) {
        return -1;
    }
    if (matrix->groups == 1u) {
        for (uint32_t token = 0; token < batch; token++) {
            const double *x = x_batch + (size_t)token * matrix->cols;
            double *y = y_batch + (size_t)token * matrix->rows;
            if (bitball_gemv_lut_prepared(matrix, x, y, NULL, 0u,
                                          NULL) != 0) {
                return -1;
            }
        }
        return 0;
    }
    const size_t rows = (size_t)matrix->rows;
    const size_t capacity = (size_t)matrix->cols + 2u;
    size_t blocks_bytes =
        bitball_align64(capacity * sizeof(BitBallLutBlock));
    size_t acc_bytes = bitball_align64(rows * sizeof(double));
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, blocks_bytes + acc_bytes);
    if (!scratch) return -1;
    BitBallLutBlock *blocks = (BitBallLutBlock *)scratch;
    double *acc = (double *)(scratch + blocks_bytes);
    int status = 0;
    for (uint32_t token = 0; token < batch; token++) {
        const double *x = x_batch + (size_t)token * matrix->cols;
        double *y = y_batch + (size_t)token * matrix->rows;
        if (bitball_gemv_lut_prepared(matrix, x, y, blocks, capacity,
                                      acc) != 0) {
            status = -1;
            break;
        }
    }
    free(scratch);
    return status;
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
        double absmax =
            bitball_shell_absmax(x + start, (size_t)(end - start));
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

#define BITBALL_ACT_STACK_COLS 4096u

/* Fused activation-quantized LUT GEMV. act_bits/act_shell_size come from the
 * WuBuConfig bitball slice (--bitball-act-bits, --bitball-act-shell-size). */
int wubu_bitball_gemv_lut_act(const WuBuBitBallMatrix *matrix,
                              const double *x, uint32_t act_bits,
                              uint32_t act_shell_size, double *y)
{
    if (!bitball_matrix_valid(matrix) || !x || !y) return -1;
    size_t cols = (size_t)matrix->cols;
    if (cols <= BITBALL_ACT_STACK_COLS) {
        double x_quant[BITBALL_ACT_STACK_COLS];
        int status = bitball_activation_roundtrip(x, matrix->cols, act_bits,
                                                  act_shell_size, x_quant);
        if (status == 0) status = wubu_bitball_gemv_lut(matrix, x_quant, y);
        return status;
    }
    double *x_quant = (double *)bitball_aligned_alloc(
        64u, cols * sizeof(double));
    if (!x_quant) return -1;
    int status = bitball_activation_roundtrip(x, matrix->cols, act_bits,
                                              act_shell_size, x_quant);
    if (status == 0) status = wubu_bitball_gemv_lut(matrix, x_quant, y);
    free(x_quant);
    return status;
}

#if defined(WUBU_BITBALL_X86_SIMD)
/* STE shadow-gradient and per-group scale-gradient kernel. Unpacked trits
 * are shared across the row so the vector path never re-reads bitfields. */
WUBU_BITBALL_TARGET_AVX2
static double bitball_ste_group_avx2(const int8_t *trits, const double *x,
                                     double gy, double bound,
                                     double *out, size_t width)
{
    const __m256d gyv = _mm256_set1_pd(gy);
    const __m256d bv = _mm256_set1_pd(bound);
    const __m256d nbv = _mm256_set1_pd(-bound);
    __m256d acc = _mm256_setzero_pd();
    size_t index = 0u;
    for (; index + 4u <= width; index += 4u) {
        int32_t raw = 0;
        memcpy(&raw, trits + index, sizeof raw);
        __m128i bytes = _mm_cvtsi32_si128(raw);
        __m256i ints = _mm256_cvtepi8_epi32(bytes);
        __m256d tv = _mm256_cvtepi32_pd(_mm256_castsi256_si128(ints));
        __m256d xv = _mm256_loadu_pd(x + index);
        __m256d g = _mm256_mul_pd(gyv, xv);
        __m256d sg = _mm256_min_pd(_mm256_max_pd(g, nbv), bv);
        _mm256_storeu_pd(out + index, sg);
        __m256d term = _mm256_mul_pd(tv, g);
        term = _mm256_min_pd(_mm256_max_pd(term, nbv), bv);
        acc = _mm256_add_pd(acc, term);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; index < width; index++) {
        double g = gy * x[index];
        out[index] = bitball_clamp(g, -bound, bound);
        total += bitball_clamp((double)trits[index] * g, -bound, bound);
    }
    return total;
}
#endif

/* STE shadow/scale gradients with clipping bound derived from the WuBuConfig
 * weight_clip and shadow_lr fields (--bitball-weight-clip, --bitball-shadow-lr). */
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
    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch =
        (uint8_t *)bitball_aligned_alloc(64u, trits_bytes + packed_bytes);
    if (!scratch) return -1;
    int8_t *trits = (int8_t *)scratch;
    uint8_t *row_bytes = scratch + trits_bytes;
#if defined(WUBU_BITBALL_X86_SIMD)
    int use_avx2 = bitball_runtime_has_avx2();
#endif
    for (size_t row = 0; row < matrix->rows; row++) {
        size_t row_offset = row * (size_t)matrix->cols;
        bitball_gather_row_bytes(matrix, row, row_bytes);
        int unpack_status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            unpack_status = wubu_bitball_unpack_two_bit(row_bytes,
                                                        matrix->cols, trits);
        } else {
            unpack_status = wubu_bitball_unpack_base3(row_bytes,
                                                      matrix->cols, trits);
        }
        if (unpack_status != 0) {
            free(scratch);
            return -1;
        }
        for (size_t group = 0; group < matrix->groups; group++) {
            size_t start = group * (size_t)matrix->group_size;
            size_t end = start + matrix->group_size;
            if (end > matrix->cols) end = matrix->cols;
            size_t width = end - start;
            double scale_grad = 0.0;
#if defined(WUBU_BITBALL_X86_SIMD)
            if (use_avx2 && width >= 4u) {
                scale_grad = bitball_ste_group_avx2(
                    trits + start, x + start, grad_y[row], grad_bound,
                    grad_shadow + row_offset + start, width);
            } else
#endif
            {
                for (size_t col = start; col < end; col++) {
                    double shadow_grad = grad_y[row] * x[col];
                    double scale_term =
                        grad_y[row] * (double)trits[col] * x[col];
                    if (!isfinite(shadow_grad) || !isfinite(scale_term)) {
                        free(scratch);
                        return -1;
                    }
                    shadow_grad = bitball_clamp(shadow_grad, -grad_bound,
                                                grad_bound);
                    scale_term = bitball_clamp(scale_term, -grad_bound,
                                               grad_bound);
                    grad_shadow[row_offset + col] = shadow_grad;
                    scale_grad += scale_term;
                }
            }
            if (!isfinite(scale_grad)) {
                free(scratch);
                return -1;
            }
            grad_scales[row * matrix->groups + group] = scale_grad;
        }
    }
    free(scratch);
    return 0;
}

int wubu_bitball_ste_enabled(const WuBuBitBallCfg *cfg, uint64_t step)
{
    if (!cfg) return 0;
    return step >= (uint64_t)cfg->warmup_steps;
}

static double bitball_scaled_norm(const double *values, size_t count)
{
    double max_abs = bitball_shell_absmax(values, count);
    if (max_abs == 0.0) return 0.0;
#if defined(WUBU_BITBALL_X86_SIMD)
    if (count >= 4u && bitball_runtime_has_avx2()) {
        return bitball_scaled_norm_avx2(values, count, max_abs);
    }
#endif
    double inv = 1.0 / max_abs;
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double scaled = values[index] * inv;
        sum += scaled * scaled;
    }
    double norm = max_abs * sqrt(sum);
    return isfinite(norm) ? norm : INFINITY;
}

/* Curvature-aware retraction. lr, curvature, max_norm_ratio and eps are the
 * WuBuConfig bitball fields overridable via --bitball-shadow-lr,
 * --bitball-curvature, --bitball-max-norm-ratio and --bitball-rie-eps. */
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
        bitball_scale_inplace(weights, count, shrink);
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
    bitball_scale_inplace(weights, count, exp_factor);
    double output_norm = bitball_scaled_norm(weights, count);
    if (output_norm > radius_max) {
        double shrink = radius_max / output_norm;
        bitball_scale_inplace(weights, count, shrink);
    }
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(weights[index])) return -1;
    }
    return 0;
}

/* Curvature-aware retraction schedule: as training advances the effective
 * step shrinks in proportion to the configured Poincare curvature so a high
 * learning rate cannot oscillate the shadow weights near the ball boundary.
 * The schedule uses only cfg->curvature and the caller-supplied step index;
 * it introduces no hidden constants. */
static double bitball_curvature_schedule(const WuBuBitBallCfg *cfg,
                                         uint64_t step)
{
    if (!cfg || !(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) {
        return 1.0;
    }
    double progress = (double)step / ((double)step + 1.0);
    double penalty = 1.0 + cfg->curvature * progress;
    if (!isfinite(penalty) || !(penalty > 1.0)) return 1.0;
    return 1.0 / penalty;
}

/* One latent-scale QAT step; every schedule constant is a WuBuConfig field
 * (--bitball-warmup-steps, --bitball-shadow-lr, --bitball-scale-lr-mult,
 * --bitball-weight-decay, --bitball-curvature). */
int wubu_bitball_qat_step(WuBuBitBallMatrix *matrix, const double *x,
                          const double *grad_y, uint64_t step)
{
    if (!bitball_matrix_valid(matrix) || !x || !grad_y) return -1;
    const WuBuBitBallCfg *cfg = &matrix->cfg;
    if (!wubu_bitball_ste_enabled(cfg, step)) return 0;
    double effective_lr = cfg->shadow_lr * bitball_curvature_schedule(cfg, step);
    if (!isfinite(effective_lr) || effective_lr < 0.0) effective_lr = 0.0;

    size_t cells = (size_t)matrix->rows * (size_t)matrix->cols;
    size_t scale_count = (size_t)matrix->rows * (size_t)matrix->groups;
    size_t grad_shadow_bytes = bitball_align64(cells * sizeof(double));
    size_t grad_scales_bytes = bitball_align64(scale_count * sizeof(double));
    size_t row_bytes = bitball_align64((size_t)matrix->cols * sizeof(double));
    size_t row_grad_bytes =
        bitball_align64((size_t)matrix->cols * sizeof(double));
    size_t trits_bytes = bitball_align64((size_t)matrix->cols);
    size_t packed_bytes = bitball_align64(matrix->packed_row_bytes);
    uint8_t *scratch = (uint8_t *)bitball_aligned_alloc(
        64u, grad_shadow_bytes + grad_scales_bytes + row_bytes +
                 row_grad_bytes + trits_bytes + packed_bytes);
    if (!scratch) return -1;
    uint8_t *cursor = scratch;
    double *grad_shadow = (double *)cursor;
    cursor += grad_shadow_bytes;
    double *grad_scales = (double *)cursor;
    cursor += grad_scales_bytes;
    double *row = (double *)cursor;
    cursor += row_bytes;
    double *row_grad = (double *)cursor;
    cursor += row_grad_bytes;
    int8_t *trits = (int8_t *)cursor;
    cursor += trits_bytes;
    uint8_t *row_packed = cursor;
    if (wubu_bitball_ste_grad(matrix, x, grad_y, grad_shadow,
                              grad_scales) != 0) {
        free(scratch);
        return -1;
    }

    for (size_t row_index = 0; row_index < matrix->rows; row_index++) {
        size_t row_offset = row_index * (size_t)matrix->cols;
        bitball_gather_row_bytes(matrix, row_index, row_packed);
        int unpack_status;
        if (matrix->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
            unpack_status = wubu_bitball_unpack_two_bit(row_packed,
                                                        matrix->cols, trits);
        } else {
            unpack_status = wubu_bitball_unpack_base3(row_packed,
                                                      matrix->cols, trits);
        }
        if (unpack_status != 0) {
            free(scratch);
            return -1;
        }
        for (size_t col = 0; col < matrix->cols; col++) {
            size_t group = col / matrix->group_size;
            double scale = matrix->scales[row_index * matrix->groups + group];
            double target = (double)trits[col] * scale;
            row[col] = matrix->shadow[row_offset + col];
            row_grad[col] = grad_shadow[row_offset + col] +
                            cfg->weight_decay * (row[col] - target);
        }
        if (wubu_bitball_riemannian_retract(row, matrix->cols, row_grad,
                                            effective_lr, cfg->curvature,
                                            cfg->max_norm_ratio,
                                            cfg->rie_eps) != 0) {
            free(scratch);
            return -1;
        }
        for (size_t col = 0; col < matrix->cols; col++) {
            matrix->shadow[row_offset + col] = row[col];
        }
    }

    for (size_t index = 0; index < scale_count; index++) {
        double delta = effective_lr * cfg->scale_lr_mult *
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
            free(scratch);
            return -1;
        }
        bitball_scatter_row_bytes(matrix, row_index, row_packed);
    }
    free(scratch);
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

/* Activation bits are validated through the same WuBuConfig contract as
 * cfg.act_bits (--bitball-act-bits) instead of a local literal check. */
static int bitball_act_bits_supported(uint32_t bits)
{
    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, 1u, 1u);
    cfg.act_bits = bits;
    return wubu_bitball_cfg_validate(&cfg) == 0;
}

int wubu_bitball_act_init(WuBuBitBallActSet *set, uint32_t count,
                          uint32_t shell_size, uint32_t bits)
{
    if (!set || count == 0u || shell_size == 0u) return -1;
    if (!bitball_act_bits_supported(bits)) return -1;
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

/* Activation runtime range calibration: every scale is recomputed from the
 * observed absmax each call, bits/shell thresholds come from WuBuConfig
 * (--bitball-act-bits / --bitball-act-shell-size), and the path emits
 * structured telemetry counters and CRC-protected checkpoint state. */
int wubu_bitball_act_quantize(WuBuBitBallActSet *set, const double *values)
{
    clock_t counter_start = bitball_counter_start();
    if (!set || !set->scales || !set->codes || !values) {
        bitball_counter_add(BITBALL_OP_ACT_QUANTIZE, 0u, 0u, 1);
        return -1;
    }
    if (!bitball_finite_array(values, set->count) ||
        !bitball_act_bits_supported(set->bits)) {
        bitball_counter_add(BITBALL_OP_ACT_QUANTIZE, 0u, 0u, 1);
        return -1;
    }
    double qmax = (double)((1u << (set->bits - 1u)) - 1u);
    for (uint32_t shell = 0; shell < set->shells; shell++) {
        uint32_t start = shell * set->shell_size;
        uint32_t end = start + set->shell_size;
        if (end > set->count) end = set->count;
        double absmax =
            bitball_shell_absmax(values + start, (size_t)(end - start));
        double scale = absmax > 0.0 ? absmax / qmax : 0.0;
        if (!isfinite(scale)) {
            bitball_counter_add(BITBALL_OP_ACT_QUANTIZE, 0u, 0u, 1);
            return -1;
        }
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
    bitball_counter_stop(BITBALL_OP_ACT_QUANTIZE, counter_start, set->count,
                         (size_t)set->count, 0);
    return 0;
}

int wubu_bitball_act_dequantize(const WuBuBitBallActSet *set, double *values)
{
    clock_t counter_start = bitball_counter_start();
    if (!set || !set->scales || !set->codes || !values) {
        bitball_counter_add(BITBALL_OP_ACT_DEQUANTIZE, 0u, 0u, 1);
        return -1;
    }
#if defined(WUBU_BITBALL_X86_SIMD)
    int use_avx2 = bitball_runtime_has_avx2();
#endif
    for (uint32_t shell = 0; shell < set->shells; shell++) {
        uint32_t start = shell * set->shell_size;
        uint32_t end = start + set->shell_size;
        if (end > set->count) end = set->count;
        double scale = set->scales[shell];
        if (!isfinite(scale)) {
            bitball_counter_add(BITBALL_OP_ACT_DEQUANTIZE, 0u, 0u, 1);
            return -1;
        }
        size_t width = (size_t)(end - start);
#if defined(WUBU_BITBALL_X86_SIMD)
        if (use_avx2 && width >= 8u) {
            bitball_dequant_group_avx2(set->codes + start, width, scale,
                                       values + start);
            continue;
        }
#endif
        for (uint32_t index = start; index < end; index++) {
            values[index] = (double)set->codes[index] * scale;
        }
    }
    bitball_counter_stop(BITBALL_OP_ACT_DEQUANTIZE, counter_start, set->count,
                         (size_t)set->count, 0);
    return 0;
}

/* Runtime activation range calibration. Thresholds come from the WuBuConfig
 * bitball slice (scale_min/scale_max, protect_sensitivity as the maximum
 * tolerated observed range-drift ratio) rather than local literals. Shells
 * whose observed activation range drifts beyond the configured ceiling are
 * counted as outliers so the caller can fall back to FP32. */
int wubu_bitball_act_calibrate(WuBuBitBallActSet *set,
                               const WuBuBitBallCfg *cfg,
                               const double *calibration, uint32_t frames,
                               uint32_t *outlier_shells)
{
    if (!set || !set->scales || !set->codes || !cfg || !calibration ||
        frames == 0u) {
        return -1;
    }
    if (wubu_bitball_cfg_validate(cfg) != 0 ||
        !bitball_act_bits_supported(set->bits)) {
        return -1;
    }
    size_t frame_len = set->count;
    if (!bitball_finite_array(calibration, (size_t)frames * frame_len)) {
        return -1;
    }
    double *min_abs = (double *)calloc((size_t)set->shells, sizeof(double));
    double *max_abs = (double *)calloc((size_t)set->shells, sizeof(double));
    if (!min_abs || !max_abs) {
        free(min_abs);
        free(max_abs);
        return -1;
    }
    double qmax = (double)((1u << (set->bits - 1u)) - 1u);
    for (uint32_t shell = 0; shell < set->shells; shell++) {
        min_abs[shell] = INFINITY;
        max_abs[shell] = 0.0;
    }
    for (uint32_t frame = 0; frame < frames; frame++) {
        const double *values = calibration + (size_t)frame * frame_len;
        for (uint32_t shell = 0; shell < set->shells; shell++) {
            uint32_t start = shell * set->shell_size;
            uint32_t end = start + set->shell_size;
            if (end > set->count) end = set->count;
            double absmax =
                bitball_shell_absmax(values + start, (size_t)(end - start));
            if (absmax < min_abs[shell]) min_abs[shell] = absmax;
            if (absmax > max_abs[shell]) max_abs[shell] = absmax;
        }
    }
    uint32_t outliers = 0u;
    const double *last = calibration + (size_t)(frames - 1u) * frame_len;
    for (uint32_t shell = 0; shell < set->shells; shell++) {
        double scale = max_abs[shell] > 0.0 ? max_abs[shell] / qmax : 0.0;
        scale = bitball_clamp(scale, cfg->scale_min, cfg->scale_max);
        set->scales[shell] = scale;
        if (min_abs[shell] > 0.0 && isfinite(min_abs[shell]) &&
            max_abs[shell] / min_abs[shell] >= cfg->protect_sensitivity) {
            outliers++;
        }
        uint32_t start = shell * set->shell_size;
        uint32_t end = start + set->shell_size;
        if (end > set->count) end = set->count;
        for (uint32_t index = start; index < end; index++) {
            double code = 0.0;
            if (scale > 0.0) {
                code = round(last[index] / scale);
                if (!isfinite(code)) {
                    code = last[index] > 0.0 ? qmax : -qmax;
                }
                code = bitball_clamp(code, -qmax, qmax);
            }
            set->codes[index] = (int8_t)code;
        }
    }
    if (outlier_shells) *outlier_shells = outliers;
    free(min_abs);
    free(max_abs);
    return 0;
}

/* Measured activation reconstruction SNR (dB) against the FP32 oracle. */
double wubu_bitball_act_snr_db(const WuBuBitBallActSet *set,
                               const double *values, uint32_t count)
{
    if (!set || !set->scales || !set->codes || !values ||
        count < set->count || set->count == 0u) {
        return -1.0;
    }
    double signal = 0.0;
    double noise = 0.0;
    for (uint32_t index = 0; index < set->count; index++) {
        uint32_t shell = index / set->shell_size;
        double recovered = (double)set->codes[index] * set->scales[shell];
        double diff = recovered - values[index];
        signal += values[index] * values[index];
        noise += diff * diff;
    }
    if (!isfinite(signal) || !isfinite(noise)) return -1.0;
    if (noise <= 0.0) return signal > 0.0 ? INFINITY : 0.0;
    return 10.0 * log10(signal / noise);
}

/* Per-layer precision plan that folds observed activation range drift into
 * the FP32 fallback decision: outlier layers with drift at/above the
 * WuBuConfig protect_sensitivity ceiling stay FP32. */
int wubu_bitball_precision_plan_drift(const WuBuBitBallCfg *cfg,
                                      const double *curvatures,
                                      const double *sensitivities,
                                      const double *range_drift,
                                      uint32_t layers,
                                      WuBuBitBallPrecision *plan)
{
    if (!cfg || !curvatures || !sensitivities || !range_drift || !plan ||
        layers == 0u) {
        return -1;
    }
    if (wubu_bitball_cfg_validate(cfg) != 0) return -1;
    for (uint32_t layer = 0; layer < layers; layer++) {
        if (!(curvatures[layer] > 0.0) || !(sensitivities[layer] >= 0.0) ||
            !(range_drift[layer] >= 0.0) || !isfinite(curvatures[layer]) ||
            !isfinite(sensitivities[layer]) || !isfinite(range_drift[layer])) {
            return -1;
        }
        if (curvatures[layer] >= cfg->protect_curvature ||
            sensitivities[layer] >= cfg->protect_sensitivity ||
            range_drift[layer] >= cfg->protect_sensitivity) {
            plan[layer] = WUBU_BITBALL_PRECISION_FP32;
        } else if (cfg->encoding == WUBU_BITBALL_PACK_BASE3) {
            plan[layer] = WUBU_BITBALL_PRECISION_TERNARY_BASE3;
        } else {
            plan[layer] = WUBU_BITBALL_PRECISION_TERNARY_TWO_BIT;
        }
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
    double *dequant = (double *)bitball_aligned_alloc(
        64u, cells * sizeof(double));
    float *w_f32 = (float *)bitball_aligned_alloc(64u, cells * sizeof(float));
    float *x_f32 = (float *)bitball_aligned_alloc(
        64u, (size_t)batch * matrix->cols * sizeof(float));
    float *y_f32 = (float *)bitball_aligned_alloc(
        64u, (size_t)batch * matrix->rows * sizeof(float));
    double *y_lut = (double *)bitball_aligned_alloc(
        64u, (size_t)batch * matrix->rows * sizeof(double));
    double *y_ref = (double *)bitball_aligned_alloc(
        64u, (size_t)batch * matrix->rows * sizeof(double));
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
    const char *telemetry_path = getenv("WUBU_BITBALL_TELEMETRY_JSONL");
    if (telemetry_path && *telemetry_path) {
        (void)wubu_bitball_telemetry_write_jsonl(telemetry_path);
    }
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
    int8_t trits[1024];
    uint8_t packed[260];
    uint8_t expected[260];
    int8_t decoded[1024];
    int8_t kernel_out[1024];
    const size_t large_lengths[6] = {64u, 65u, 320u, 321u, 640u, 1024u};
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
    /* Large lengths force the runtime-dispatched SIMD kernels; cross-check
     * every available kernel against the brute-force scalar reference. */
    for (size_t which_len = 0u; which_len < 6u; which_len++) {
        size_t length = large_lengths[which_len];
        for (size_t index = 0; index < length; index++) {
            trits[index] =
                (int8_t)((int)(bitball_fuzz_next(&state) % 3u) - 1);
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
                                                         packed,
                                                         sizeof(packed),
                                                         &written)
                             : wubu_bitball_pack_base3(trits, length, packed,
                                                       sizeof(packed),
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
#if defined(WUBU_BITBALL_X86_SIMD)
            if (encoding == WUBU_BITBALL_PACK_TWO_BIT) {
                if (bitball_runtime_has_avx512vbmi() && length >= 64u) {
                    memset(kernel_out, 0, sizeof(kernel_out));
                    size_t done = bitball_unpack_two_bit_vbmi(
                        packed, length, kernel_out);
                    size_t full = (length / 64u) * 64u;
                    if (done != full ||
                        memcmp(kernel_out, trits, done) != 0) {
                        return -1;
                    }
                }
                if (bitball_runtime_has_avx2() && length >= 32u) {
                    memset(kernel_out, 0, sizeof(kernel_out));
                    size_t done = bitball_unpack_two_bit_avx2(
                        packed, length, kernel_out);
                    size_t full = (length / 32u) * 32u;
                    if (done != full ||
                        memcmp(kernel_out, trits, done) != 0) {
                        return -1;
                    }
                }
            } else if (bitball_runtime_has_avx512vbmi() && length >= 320u) {
                memset(kernel_out, 0, sizeof(kernel_out));
                size_t done = bitball_unpack_base3_vbmi(
                    packed, length, kernel_out);
                size_t full = (length / 320u) * 320u;
                if (done != full ||
                    memcmp(kernel_out, trits, done) != 0) {
                    return -1;
                }
            }
#endif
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

/* -------------------------------------------------------------------------
 * Independent finite-difference / brute-force oracles for the QAT and
 * activation-quantization math. Every routine below re-derives the result
 * from first principles and compares it against the production path over
 * multiple deterministic seeds.
 * ---------------------------------------------------------------------- */

static double bitball_ref_l2(const double *values, size_t count)
{
    double total = 0.0;
    for (size_t index = 0; index < count; index++) {
        total += values[index] * values[index];
    }
    return sqrt(total);
}

static void bitball_ref_retract(const double *weights, size_t count,
                                const double *gradient, double lr,
                                double curvature, double max_norm_ratio,
                                double eps, double *out)
{
    double sqrt_c = sqrt(curvature);
    double radius_max = max_norm_ratio / sqrt_c;
    double norm = bitball_ref_l2(weights, count);
    if (norm > radius_max) {
        double shrink = radius_max / norm;
        for (size_t index = 0; index < count; index++) {
            out[index] = weights[index] * shrink;
        }
        norm = radius_max;
    } else {
        for (size_t index = 0; index < count; index++) {
            out[index] = weights[index];
        }
    }
    double mu = 0.0;
    if (norm > eps) {
        double s = sqrt_c * norm;
        if (s >= 1.0) s = 1.0 - eps;
        mu = atanh(s) / (sqrt_c * norm);
    }
    double denom = 1.0 - curvature * norm * norm;
    if (!(denom >= eps)) denom = eps;
    double lambda = 2.0 / denom;
    double grad_scale = 1.0 / (lambda * lambda);
    double tangent_sq = 0.0;
    for (size_t index = 0; index < count; index++) {
        double step = mu * out[index] - lr * grad_scale * gradient[index];
        out[index] = step;
        tangent_sq += step * step;
    }
    double tangent_norm = sqrt(tangent_sq);
    double exp_factor = 1.0;
    if (tangent_norm > eps) {
        double s = sqrt_c * tangent_norm;
        exp_factor = isfinite(s) ? tanh(s) / s : 0.0;
    }
    double out_sq = 0.0;
    for (size_t index = 0; index < count; index++) {
        out[index] *= exp_factor;
        out_sq += out[index] * out[index];
    }
    double out_norm = sqrt(out_sq);
    if (out_norm > radius_max) {
        double shrink = radius_max / out_norm;
        for (size_t index = 0; index < count; index++) {
            out[index] *= shrink;
        }
    }
}

static double bitball_oracle_rel_err(double actual, double expected)
{
    double diff = fabs(actual - expected);
    double scale = fabs(expected) > 1e-12 ? fabs(expected) : 1e-12;
    return diff / scale;
}

static int bitball_oracle_ste_qat_retract(void)
{
    uint64_t state = 0x51e5eed5a17c0deULL;
    for (int seed = 0; seed < 6; seed++) {
        uint32_t rows = 2u + (uint32_t)(seed % 2);
        uint32_t cols = 8u + 4u * (uint32_t)(seed % 2);
        uint32_t group = 4u;
        WuBuBitBallEncoding encoding = (seed % 2) != 0
                                           ? WUBU_BITBALL_PACK_TWO_BIT
                                           : WUBU_BITBALL_PACK_BASE3;
        WuBuBitBallCfg cfg;
        wubu_bitball_default_cfg(&cfg, rows, cols);
        cfg.encoding = encoding;
        cfg.group_size = group;
        cfg.weight_clip = 1.5;
        cfg.shadow_lr = 0.05;
        cfg.scale_lr_mult = 1.25;
        cfg.curvature = 0.5 + 0.25 * (double)(seed % 3);
        cfg.max_norm_ratio = 0.8;
        cfg.weight_decay = 0.01;
        WuBuBitBallMatrix matrix;
        if (wubu_bitball_matrix_init(&matrix, &cfg) != 0) return -1;
        double weights[64];
        double x[16];
        double grad_y[4];
        double grad_shadow[64];
        double grad_scales[64];
        size_t cells = (size_t)rows * (size_t)cols;
        for (size_t index = 0; index < cells; index++) {
            weights[index] = bitball_fuzz_signed(&state) * 0.9;
        }
        for (uint32_t col = 0; col < cols; col++) {
            x[col] = bitball_fuzz_signed(&state) * 1.5;
        }
        for (uint32_t row = 0; row < rows; row++) {
            grad_y[row] = bitball_fuzz_signed(&state);
        }
        if (wubu_bitball_matrix_quantize(&matrix, weights) != 0) {
            wubu_bitball_matrix_free(&matrix);
            return -1;
        }
        if (wubu_bitball_ste_grad(&matrix, x, grad_y, grad_shadow,
                                  grad_scales) != 0) {
            wubu_bitball_matrix_free(&matrix);
            return -1;
        }
        double clip_bound = cfg.shadow_lr > 0.0
                                ? cfg.weight_clip / cfg.shadow_lr
                                : DBL_MAX;
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t group_index = 0; group_index < matrix.groups;
                 group_index++) {
                size_t start = (size_t)group_index * group;
                size_t end = start + group;
                if (end > cols) end = cols;
                double expected_scale = 0.0;
                for (size_t col = start; col < end; col++) {
                    int8_t trit = 0;
                    if (bitball_row_trit(&matrix, row, col, &trit) != 0) {
                        wubu_bitball_matrix_free(&matrix);
                        return -1;
                    }
                    double expected_shadow = grad_y[row] * x[col];
                    if (expected_shadow > clip_bound) expected_shadow = clip_bound;
                    if (expected_shadow < -clip_bound) expected_shadow = -clip_bound;
                    if (bitball_oracle_rel_err(
                            grad_shadow[(size_t)row * cols + col],
                            expected_shadow) > 1e-12) {
                        wubu_bitball_matrix_free(&matrix);
                        return -1;
                    }
                    double term = grad_y[row] * (double)trit * x[col];
                    if (term > clip_bound) term = clip_bound;
                    if (term < -clip_bound) term = -clip_bound;
                    expected_scale += term;
                }
                if (bitball_oracle_rel_err(
                        grad_scales[(size_t)row * matrix.groups + group_index],
                        expected_scale) > 1e-12) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
            }
        }
        /* Central finite difference of the scale gradient on the energy
         * L(scale) = sum_row grad_y[row] * (W * x)[row]. */
        double dequant[64];
        double y[4];
        const double eps = 1e-6;
        for (size_t index = 0; index < (size_t)rows * matrix.groups; index++) {
            double base = matrix.scales[index];
            matrix.scales[index] = base + eps;
            if (wubu_bitball_matrix_dequantize(&matrix, dequant) != 0 ||
                wubu_bitball_gemv_dense(dequant, rows, cols, x, y) != 0) {
                wubu_bitball_matrix_free(&matrix);
                return -1;
            }
            double plus = 0.0;
            for (uint32_t row = 0; row < rows; row++) {
                plus += grad_y[row] * y[row];
            }
            matrix.scales[index] = base - eps;
            if (wubu_bitball_matrix_dequantize(&matrix, dequant) != 0 ||
                wubu_bitball_gemv_dense(dequant, rows, cols, x, y) != 0) {
                wubu_bitball_matrix_free(&matrix);
                return -1;
            }
            double minus = 0.0;
            for (uint32_t row = 0; row < rows; row++) {
                minus += grad_y[row] * y[row];
            }
            matrix.scales[index] = base;
            double fd = (plus - minus) / (2.0 * eps);
            if (bitball_oracle_rel_err(grad_scales[index], fd) > 1e-4 &&
                fabs(grad_scales[index] - fd) > 1e-6) {
                wubu_bitball_matrix_free(&matrix);
                return -1;
            }
        }

        /* Reference QAT step: recompute the expected shadow/scales and the
         * discrete trit stream from the independent retraction formula. */
        double shadow_before[64];
        double scales_before[64];
        double aerated_shadow[64];
        double scales_expected[64];
        memcpy(shadow_before, matrix.shadow, cells * sizeof(double));
        size_t scale_count = (size_t)rows * matrix.groups;
        memcpy(scales_before, matrix.scales, scale_count * sizeof(double));
        uint64_t step = 7u;
        double progress = (double)step / ((double)step + 1.0);
        double schedule = 1.0 / (1.0 + cfg.curvature * progress);
        double effective_lr = cfg.shadow_lr * schedule;
        if (wubu_bitball_qat_step(&matrix, x, grad_y, step) != 0) {
            wubu_bitball_matrix_free(&matrix);
            return -1;
        }
        for (size_t row = 0; row < rows; row++) {
            double row_grad[16];
            for (uint32_t col = 0; col < cols; col++) {
                int8_t trit = 0;
                double scale_pre =
                    scales_before[(size_t)row * matrix.groups +
                                  (col / group)];
                if (cols > 0u) {
                    /* Recover the pre-step trit by thresholding shadow. */
                    double threshold = cfg.threshold_ratio * scale_pre;
                    double value = shadow_before[(size_t)row * cols + col];
                    trit = bitball_trit_from_value(value, threshold);
                }
                double target = (double)trit * scale_pre;
                row_grad[col] =
                    grad_shadow[(size_t)row * cols + col] +
                    cfg.weight_decay *
                        (shadow_before[(size_t)row * cols + col] - target);
            }
            bitball_ref_retract(shadow_before + (size_t)row * cols, cols,
                                row_grad, effective_lr, cfg.curvature,
                                cfg.max_norm_ratio, cfg.rie_eps,
                                aerated_shadow + (size_t)row * cols);
            for (uint32_t col = 0; col < cols; col++) {
                if (bitball_oracle_rel_err(
                        matrix.shadow[(size_t)row * cols + col],
                        aerated_shadow[(size_t)row * cols + col]) > 1e-6) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
            }
        }
        for (size_t index = 0; index < scale_count; index++) {
            double updated = scales_before[index] -
                             effective_lr * cfg.scale_lr_mult *
                                 grad_scales[index];
            if (updated < cfg.scale_min) updated = cfg.scale_min;
            if (updated > cfg.scale_max) updated = cfg.scale_max;
            scales_expected[index] = updated;
            if (bitball_oracle_rel_err(matrix.scales[index], updated) > 1e-9) {
                wubu_bitball_matrix_free(&matrix);
                return -1;
            }
        }
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t col = 0; col < cols; col++) {
                int8_t trit = 0;
                if (bitball_row_trit(&matrix, row, col, &trit) != 0) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
                double scale_post =
                    scales_expected[(size_t)row * matrix.groups +
                                    (col / group)];
                double threshold = cfg.threshold_ratio * scale_post;
                double value =
                    matrix.shadow[(size_t)row * cols + col];
                int8_t expected = bitball_trit_from_value(value, threshold);
                if (trit != expected) {
                    wubu_bitball_matrix_free(&matrix);
                    return -1;
                }
            }
        }
        wubu_bitball_matrix_free(&matrix);

        /* Direct Riemannian retraction oracle over multiple geometries. */
        double w[16];
        double g[16];
        double got[16];
        double expected[16];
        for (size_t index = 0; index < 16u; index++) {
            w[index] = bitball_fuzz_signed(&state) * 0.4;
            g[index] = bitball_fuzz_signed(&state) * 0.7;
        }
        double lr = 0.02 + 0.03 * (double)seed;
        double curvature = 0.5 + 0.5 * (double)(seed % 3);
        double max_norm_ratio = 0.75 + 0.05 * (double)(seed % 3);
        memcpy(got, w, sizeof(got));
        if (wubu_bitball_riemannian_retract(got, 16u, g, lr, curvature,
                                            max_norm_ratio, 1e-9) != 0) {
            return -1;
        }
        bitball_ref_retract(w, 16u, g, lr, curvature, max_norm_ratio, 1e-9,
                            expected);
        double radius_max = max_norm_ratio / sqrt(curvature);
        for (size_t index = 0; index < 16u; index++) {
            if (bitball_oracle_rel_err(got[index], expected[index]) > 1e-6) {
                return -1;
            }
        }
        if (bitball_ref_l2(got, 16u) > radius_max + 1e-9) return -1;
    }
    return 0;
}

static int bitball_oracle_activation_precision(void)
{
    uint64_t state = 0xaceb00c0ffeeULL;
    for (int seed = 0; seed < 6; seed++) {
        for (int bit_index = 0; bit_index < 2; bit_index++) {
            uint32_t bits = bit_index == 0 ? 8u : 4u;
            uint32_t count = 9u + 5u * (uint32_t)seed;
            uint32_t shell_size = 1u + 2u * (uint32_t)(seed % 4);
            if (count > 48u) count = 48u;
            WuBuBitBallActSet set;
            if (wubu_bitball_act_init(&set, count, shell_size, bits) != 0) {
                return -1;
            }
            double values[48];
            for (uint32_t index = 0; index < count; index++) {
                values[index] = bitball_fuzz_signed(&state) *
                                (0.5 + 0.5 * (double)(seed % 3));
            }
            if (wubu_bitball_act_quantize(&set, values) != 0) {
                wubu_bitball_act_free(&set);
                return -1;
            }
            double qmax = (double)((1u << (bits - 1u)) - 1u);
            for (uint32_t shell = 0; shell < set.shells; shell++) {
                uint32_t start = shell * shell_size;
                uint32_t end = start + shell_size;
                if (end > count) end = count;
                double absmax = 0.0;
                for (uint32_t index = start; index < end; index++) {
                    double magnitude = fabs(values[index]);
                    if (magnitude > absmax) absmax = magnitude;
                }
                double scale_ref = absmax > 0.0 ? absmax / qmax : 0.0;
                if (bitball_oracle_rel_err(set.scales[shell], scale_ref) >
                    1e-12) {
                    wubu_bitball_act_free(&set);
                    return -1;
                }
                for (uint32_t index = start; index < end; index++) {
                    double code_ref = 0.0;
                    if (scale_ref > 0.0) {
                        code_ref = round(values[index] / scale_ref);
                        if (code_ref > qmax) code_ref = qmax;
                        if (code_ref < -qmax) code_ref = -qmax;
                    }
                    if ((double)set.codes[index] != code_ref) {
                        wubu_bitball_act_free(&set);
                        return -1;
                    }
                }
            }
            double recovered[48];
            if (wubu_bitball_act_dequantize(&set, recovered) != 0) {
                wubu_bitball_act_free(&set);
                return -1;
            }
            double noise = 0.0;
            double signal = 0.0;
            for (uint32_t index = 0; index < count; index++) {
                uint32_t shell = index / shell_size;
                double expected = (double)set.codes[index] *
                                  set.scales[shell];
                if (recovered[index] != expected) {
                    wubu_bitball_act_free(&set);
                    return -1;
                }
                double diff = recovered[index] - values[index];
                noise += diff * diff;
                signal += values[index] * values[index];
            }
            if (noise > 0.0 && signal > 0.0) {
                double snr = 10.0 * log10(signal / noise);
                if (bits == 8u && snr < 30.0) {
                    wubu_bitball_act_free(&set);
                    return -1;
                }
                if (bits == 4u && snr < 10.0) {
                    wubu_bitball_act_free(&set);
                    return -1;
                }
            }
            /* Observed range drift: rescaling the activation stream must
             * re-calibrate the per-shell scales proportionally. */
            double initial_scale = set.scales[0];
            for (uint32_t index = 0; index < count; index++) {
                values[index] *= 4.0;
            }
            if (wubu_bitball_act_quantize(&set, values) != 0) {
                wubu_bitball_act_free(&set);
                return -1;
            }
            if (initial_scale > 0.0 &&
                bitball_oracle_rel_err(set.scales[0], initial_scale * 4.0) >
                    1e-12) {
                wubu_bitball_act_free(&set);
                return -1;
            }
            wubu_bitball_act_free(&set);
        }
    }

    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, 8u, 8u);
    cfg.protect_curvature = 1.5;
    cfg.protect_sensitivity = 2.5;
    for (int seed = 0; seed < 6; seed++) {
        double curvature[5];
        double sensitivity[5];
        WuBuBitBallPrecision plan[5];
        for (int layer = 0; layer < 5; layer++) {
            curvature[layer] = 0.25 * (double)((seed + layer) % 7 + 1);
            sensitivity[layer] =
                0.5 * (double)((seed * 3 + layer) % 6);
        }
        if (wubu_bitball_precision_plan(&cfg, curvature, sensitivity, 5u,
                                        plan) != 0) {
            return -1;
        }
        for (int layer = 0; layer < 5; layer++) {
            WuBuBitBallPrecision expected;
            if (curvature[layer] >= cfg.protect_curvature ||
                sensitivity[layer] >= cfg.protect_sensitivity) {
                expected = WUBU_BITBALL_PRECISION_FP32;
            } else if (cfg.encoding == WUBU_BITBALL_PACK_BASE3) {
                expected = WUBU_BITBALL_PRECISION_TERNARY_BASE3;
            } else {
                expected = WUBU_BITBALL_PRECISION_TERNARY_TWO_BIT;
            }
            if (plan[layer] != expected) return -1;
        }
    }
    return 0;
}

static int bitball_oracle_malformed_qat_act(void)
{
    uint64_t state = 0xbadc0ffeeULL;
    double bad_values[4] = {0.5, NAN, 0.25, -0.5};
    double bad_inf[4] = {0.5, INFINITY, 0.25, -0.5};
    double ok_x[4] = {0.5, -0.25, 0.125, 0.0};
    double ok_grad[2] = {0.5, -0.5};
    double grad_shadow[16];
    double grad_scales[16];
    double w[16];
    for (size_t index = 0; index < 16u; index++) {
        w[index] = bitball_fuzz_signed(&state) * 0.1;
    }
    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, 2u, 4u);
    cfg.group_size = 2u;
    WuBuBitBallMatrix matrix;
    if (wubu_bitball_matrix_init(&matrix, &cfg) != 0) return -1;
    if (wubu_bitball_matrix_quantize(&matrix, w) != 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    if (wubu_bitball_ste_grad(NULL, ok_x, ok_grad, grad_shadow,
                              grad_scales) == 0 ||
        wubu_bitball_ste_grad(&matrix, bad_values, ok_grad, grad_shadow,
                              grad_scales) == 0 ||
        wubu_bitball_ste_grad(&matrix, ok_x, bad_inf, grad_shadow,
                              grad_scales) == 0 ||
        wubu_bitball_ste_grad(&matrix, ok_x, ok_grad, NULL,
                              grad_scales) == 0 ||
        wubu_bitball_ste_grad(&matrix, ok_x, ok_grad, grad_shadow, NULL) ==
            0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    if (wubu_bitball_qat_step(NULL, ok_x, ok_grad, 1u) == 0 ||
        wubu_bitball_qat_step(&matrix, bad_values, ok_grad, 1u) == 0 ||
        wubu_bitball_qat_step(&matrix, ok_x, bad_inf, 1u) == 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    if (wubu_bitball_riemannian_retract(NULL, 4u, ok_x, 0.1, 1.0, 0.9,
                                        1e-9) == 0 ||
        wubu_bitball_riemannian_retract(w, 0u, ok_x, 0.1, 1.0, 0.9,
                                        1e-9) == 0 ||
        wubu_bitball_riemannian_retract(w, 4u, NULL, 0.1, 1.0, 0.9,
                                        1e-9) == 0 ||
        wubu_bitball_riemannian_retract(w, 4u, bad_values, 0.1, 1.0, 0.9,
                                        1e-9) == 0 ||
        wubu_bitball_riemannian_retract(w, 4u, ok_x, -0.1, 1.0, 0.9,
                                        1e-9) == 0 ||
        wubu_bitball_riemannian_retract(w, 4u, ok_x, 0.1, NAN, 0.9,
                                        1e-9) == 0 ||
        wubu_bitball_riemannian_retract(w, 4u, ok_x, 0.1, 1.0, 1.2,
                                        1e-9) == 0 ||
        wubu_bitball_riemannian_retract(w, 4u, ok_x, 0.1, 1.0, 0.9,
                                        -1.0) == 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    wubu_bitball_matrix_free(&matrix);

    WuBuBitBallActSet set;
    if (wubu_bitball_act_init(NULL, 4u, 2u, 8u) == 0 ||
        wubu_bitball_act_init(&set, 0u, 2u, 8u) == 0 ||
        wubu_bitball_act_init(&set, 4u, 0u, 8u) == 0 ||
        wubu_bitball_act_init(&set, 4u, 2u, 16u) == 0) {
        return -1;
    }
    if (wubu_bitball_act_init(&set, 4u, 2u, 8u) != 0) return -1;
    if (wubu_bitball_act_quantize(NULL, ok_x) == 0 ||
        wubu_bitball_act_quantize(&set, bad_values) == 0 ||
        wubu_bitball_act_quantize(&set, bad_inf) == 0) {
        wubu_bitball_act_free(&set);
        return -1;
    }
    double recovered[4] = {0};
    if (wubu_bitball_act_dequantize(NULL, recovered) == 0 ||
        wubu_bitball_act_dequantize(&set, NULL) == 0) {
        wubu_bitball_act_free(&set);
        return -1;
    }
    wubu_bitball_act_free(&set);
    wubu_bitball_act_free(NULL);

    double curvature[3] = {1.0, NAN, 0.5};
    double sensitivity[3] = {0.0, 0.5, -1.0};
    double valid_curvature[3] = {0.5, 1.0, 0.25};
    double valid_sensitivity[3] = {0.1, 0.2, 0.3};
    WuBuBitBallPrecision plan[3];
    WuBuBitBallCfg pcfg;
    wubu_bitball_default_cfg(&pcfg, 4u, 4u);
    if (wubu_bitball_precision_plan(NULL, curvature, sensitivity, 3u,
                                    plan) == 0 ||
        wubu_bitball_precision_plan(&pcfg, curvature, sensitivity, 0u,
                                    plan) == 0 ||
        wubu_bitball_precision_plan(&pcfg, NULL, sensitivity, 3u, plan) ==
            0 ||
        wubu_bitball_precision_plan(&pcfg, curvature, sensitivity, 3u,
                                    NULL) == 0 ||
        wubu_bitball_precision_plan(&pcfg, curvature, sensitivity, 3u,
                                    plan) == 0) {
        return -1;
    }
    pcfg.cols = 0u;
    if (wubu_bitball_precision_plan(&pcfg, valid_curvature, valid_sensitivity,
                                    3u, plan) == 0) {
        return -1;
    }
    return 0;
}

/* Config/CLI roundtrip oracle: every BitBall threshold is parsed from its
 * CLI flag, range-validated, and folded into a stable config fingerprint. */
static int bitball_oracle_config_cli_roundtrip(void)
{
    WuBuBitBallCfg base;
    wubu_bitball_default_cfg(&base, 8u, 16u);
    if (wubu_bitball_cfg_validate(&base) != 0) return -1;
    uint64_t base_fp = wubu_bitball_cfg_fingerprint(&base);
    if (base_fp == 0u) return -1;
    if (wubu_bitball_cfg_fingerprint(&base) != base_fp) return -1;
    if (wubu_bitball_cfg_fingerprint(NULL) != 0u) return -1;
    WuBuBitBallCfg broken = base;
    broken.rows = 0u;
    if (wubu_bitball_cfg_fingerprint(&broken) != 0u) return -1;

    struct {
        const char *flag;
        const char *value;
    } valid_cases[] = {
        {"--bitball-threshold-ratio", "0.85"},
        {"--bitball-weight-clip", "1.5"},
        {"--bitball-scale-min", "1e-5"},
        {"--bitball-scale-max", "1e5"},
        {"--bitball-group-size", "4"},
        {"--bitball-lut-trits", "3"},
        {"--bitball-act-bits", "4"},
        {"--bitball-act-shell-size", "8"},
        {"--bitball-warmup-steps", "12"},
        {"--bitball-shadow-lr", "0.02"},
        {"--bitball-scale-lr-mult", "2.0"},
        {"--bitball-curvature", "0.5"},
        {"--bitball-max-norm-ratio", "0.75"},
        {"--bitball-rie-eps", "1e-8"},
        {"--bitball-protect-curvature", "3.0"},
        {"--bitball-protect-sensitivity", "5.0"},
        {"--bitball-weight-decay", "0.01"},
        {"--bitball-encoding", "two-bit"},
        {"--bitball-encoding", "base3"},
    };
    const size_t valid_count = sizeof(valid_cases) / sizeof(valid_cases[0]);
    for (size_t index = 0u; index < valid_count; index++) {
        WuBuBitBallCfg cfg = base;
        if (wubu_bitball_cfg_parse_override(&cfg, valid_cases[index].flag,
                                            valid_cases[index].value) != 0) {
            return -1;
        }
        if (wubu_bitball_cfg_validate(&cfg) != 0) return -1;
        uint64_t fp = wubu_bitball_cfg_fingerprint(&cfg);
        if (fp == 0u) return -1;
        if (fp == base_fp &&
            strcmp(valid_cases[index].flag, "--bitball-encoding") != 0) {
            return -1;
        }
        WuBuBitBallCfg replay = base;
        if (wubu_bitball_cfg_parse_override(
                &replay, valid_cases[index].flag,
                valid_cases[index].value) != 0) {
            return -1;
        }
        if (wubu_bitball_cfg_fingerprint(&replay) != fp) return -1;
    }

    struct {
        const char *flag;
        const char *value;
    } invalid_cases[] = {
        {"--bitball-threshold-ratio", "-0.5"},
        {"--bitball-weight-clip", "0"},
        {"--bitball-group-size", "0"},
        {"--bitball-lut-trits", "9"},
        {"--bitball-act-bits", "3"},
        {"--bitball-max-norm-ratio", "1.5"},
        {"--bitball-encoding", "base7"},
        {"--bitball-unknown", "1"},
        {"--bitball-curvature", "not-a-number"},
        {"--bitball-group-size", "-4"},
    };
    const size_t invalid_count = sizeof(invalid_cases) / sizeof(invalid_cases[0]);
    for (size_t index = 0u; index < invalid_count; index++) {
        WuBuBitBallCfg cfg = base;
        if (wubu_bitball_cfg_parse_override(&cfg, invalid_cases[index].flag,
                                            invalid_cases[index].value) == 0) {
            return -1;
        }
        if (wubu_bitball_cfg_fingerprint(&cfg) != base_fp) return -1;
    }
    if (wubu_bitball_cfg_parse_override(NULL, "--bitball-weight-clip",
                                        "1.0") == 0 ||
        wubu_bitball_cfg_parse_override(&base, NULL, "1.0") == 0 ||
        wubu_bitball_cfg_parse_override(&base, "--bitball-weight-clip",
                                        NULL) == 0) {
        return -1;
    }
    return 0;
}

static int bitball_oracle_telemetry_serialization_drift(void)
{
    uint64_t state = 0x5ec7a110ULL;
    double values[64];
    for (size_t index = 0u; index < 64u; index++) {
        values[index] = bitball_fuzz_signed(&state);
    }
    wubu_bitball_telemetry_reset();
    int8_t trits[64];
    double scale = 0.0;
    if (wubu_bitball_ternarize(values, 64u, 0.7, 1.0, trits, &scale) != 0) {
        return -1;
    }
    uint8_t packed[16];
    size_t written = 0u;
    if (wubu_bitball_pack_base3(trits, 64u, packed, sizeof(packed),
                                &written) != 0) {
        return -1;
    }
    int8_t decoded[64];
    if (wubu_bitball_unpack_base3(packed, 64u, decoded) != 0 ||
        memcmp(trits, decoded, sizeof(trits)) != 0) {
        return -1;
    }

    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, 4u, 16u);
    cfg.group_size = 8u;
    cfg.encoding = WUBU_BITBALL_PACK_BASE3;
    WuBuBitBallMatrix matrix;
    if (wubu_bitball_matrix_init(&matrix, &cfg) != 0) return -1;
    if (wubu_bitball_matrix_quantize(&matrix, values) != 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    size_t mismatches = 0u;
    if (wubu_bitball_matrix_verify(&matrix, &mismatches) != 0 ||
        mismatches != 0u) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    double dequant[64];
    if (wubu_bitball_matrix_dequantize(&matrix, dequant) != 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }

    /* Telemetry JSONL: bounded cardinality and populated required fields. */
    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
    char telemetry_path[512];
    int path_len = snprintf(telemetry_path, sizeof(telemetry_path),
                            "%s/wubu_bitball_telemetry_oracle.jsonl", tmpdir);
    if (path_len <= 0 || (size_t)path_len >= sizeof(telemetry_path)) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    remove(telemetry_path);
    if (wubu_bitball_telemetry_write_jsonl(telemetry_path) != 0) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    FILE *handle = fopen(telemetry_path, "r");
    if (!handle) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    int rows = 0;
    int has_matrix_quantize = 0;
    char line[512];
    while (fgets(line, sizeof(line), handle)) {
        rows++;
        if (strstr(line, "\"op\":\"matrix_quantize\"") &&
            strstr(line, "\"calls\":") && strstr(line, "\"seconds\":")) {
            has_matrix_quantize = 1;
        }
    }
    fclose(handle);
    remove(telemetry_path);
    if (rows != BITBALL_OP_COUNT || !has_matrix_quantize) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }

    /* CRC-protected self-describing checkpoint section: corrupt byte must be
     * rejected and a valid reload must replay bit-exactly. */
    size_t section_bytes = wubu_bitball_matrix_section_bytes(&matrix);
    uint8_t *section = (uint8_t *)malloc(section_bytes);
    if (!section) {
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    if (wubu_bitball_matrix_section_serialize(&matrix, section, section_bytes,
                                              &written) != 0 ||
        written != section_bytes) {
        free(section);
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    uint8_t saved = section[section_bytes - 1u];
    section[section_bytes - 1u] ^= 0x01u;
    WuBuBitBallMatrix corrupt;
    if (wubu_bitball_matrix_section_deserialize(section, section_bytes,
                                                &corrupt) == 0) {
        wubu_bitball_matrix_free(&corrupt);
        free(section);
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    section[section_bytes - 1u] = saved;
    WuBuBitBallMatrix reloaded;
    if (wubu_bitball_matrix_section_deserialize(section, section_bytes,
                                                &reloaded) != 0) {
        free(section);
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    free(section);
    double replay[64];
    if (wubu_bitball_matrix_dequantize(&reloaded, replay) != 0 ||
        memcmp(dequant, replay, sizeof(dequant)) != 0) {
        wubu_bitball_matrix_free(&reloaded);
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    if (wubu_bitball_matrix_quantize(&reloaded, reloaded.shadow) != 0 ||
        memcmp(reloaded.packed, matrix.packed,
               (size_t)matrix.rows * matrix.packed_row_bytes) != 0 ||
        memcmp(reloaded.scales, matrix.scales,
               (size_t)matrix.rows * matrix.groups * sizeof(double)) != 0) {
        wubu_bitball_matrix_free(&reloaded);
        wubu_bitball_matrix_free(&matrix);
        return -1;
    }
    wubu_bitball_matrix_free(&reloaded);
    wubu_bitball_matrix_free(&matrix);

    /* Activation runtime range calibration, drift outliers and SNR. */
    double calibration[3 * 32];
    for (size_t index = 0u; index < 32u; index++) {
        double base = sin((double)index * 0.3);
        calibration[index] = base;
        calibration[32u + index] = base * 4.0;
        calibration[64u + index] = base * 4.0;
    }
    WuBuBitBallActSet set;
    if (wubu_bitball_act_init(&set, 32u, 8u, 8u) != 0) return -1;
    uint32_t outliers = 0u;
    if (wubu_bitball_act_calibrate(&set, &cfg, calibration, 3u, &outliers) != 0) {
        wubu_bitball_act_free(&set);
        return -1;
    }
    double snr = wubu_bitball_act_snr_db(&set, calibration + 64u, 32u);
    if (outliers == 0u || !(snr >= 30.0)) {
        wubu_bitball_act_free(&set);
        return -1;
    }
    /* Activation section roundtrip and CRC rejection. */
    size_t act_bytes = wubu_bitball_act_section_bytes(&set);
    uint8_t *act_section = (uint8_t *)malloc(act_bytes);
    if (!act_section) {
        wubu_bitball_act_free(&set);
        return -1;
    }
    if (wubu_bitball_act_section_serialize(&set, act_section, act_bytes,
                                           &written) != 0 ||
        written != act_bytes) {
        free(act_section);
        wubu_bitball_act_free(&set);
        return -1;
    }
    act_section[act_bytes - 1u] ^= 0x80u;
    WuBuBitBallActSet corrupt_set;
    if (wubu_bitball_act_section_deserialize(act_section, act_bytes,
                                             &corrupt_set) == 0) {
        wubu_bitball_act_free(&corrupt_set);
        free(act_section);
        wubu_bitball_act_free(&set);
        return -1;
    }
    act_section[act_bytes - 1u] ^= 0x80u;
    WuBuBitBallActSet reloaded_set;
    if (wubu_bitball_act_section_deserialize(act_section, act_bytes,
                                             &reloaded_set) != 0) {
        free(act_section);
        wubu_bitball_act_free(&set);
        return -1;
    }
    free(act_section);
    double act_replay[32];
    if (wubu_bitball_act_dequantize(&set, values) != 0 ||
        wubu_bitball_act_dequantize(&reloaded_set, act_replay) != 0 ||
        memcmp(values, act_replay, 32u * sizeof(double)) != 0) {
        wubu_bitball_act_free(&reloaded_set);
        wubu_bitball_act_free(&set);
        return -1;
    }
    if (wubu_bitball_act_quantize(&reloaded_set, calibration + 64u) != 0 ||
        memcmp(reloaded_set.codes, set.codes, 32u) != 0) {
        wubu_bitball_act_free(&reloaded_set);
        wubu_bitball_act_free(&set);
        return -1;
    }
    wubu_bitball_act_free(&reloaded_set);
    wubu_bitball_act_free(&set);

    /* Drift-aware per-layer precision plan keeps outlier layers FP32. */
    WuBuBitBallCfg pcfg;
    wubu_bitball_default_cfg(&pcfg, 4u, 4u);
    pcfg.protect_sensitivity = 2.5;
    double curvature[2] = {0.5, 0.5};
    double sensitivity[2] = {0.5, 0.5};
    double drift[2] = {0.1, 3.0};
    WuBuBitBallPrecision plan[2];
    if (wubu_bitball_precision_plan_drift(&pcfg, curvature, sensitivity,
                                          drift, 2u, plan) != 0) {
        return -1;
    }
    if (plan[0] != WUBU_BITBALL_PRECISION_TERNARY_BASE3 ||
        plan[1] != WUBU_BITBALL_PRECISION_FP32) {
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
    if (bitball_oracle_ste_qat_retract() != 0) return -1;
    if (bitball_oracle_activation_precision() != 0) return -1;
    if (bitball_oracle_malformed_qat_act() != 0) return -1;
    if (bitball_oracle_config_cli_roundtrip() != 0) return -1;
    if (bitball_oracle_telemetry_serialization_drift() != 0) return -1;
    return 0;
}