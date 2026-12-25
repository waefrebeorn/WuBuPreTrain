#include "wubu_byte_patch.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int bp_finite_array(const double *values, size_t count)
{
    if (!values) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static double bp_norm(const double *values, uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t index = 0; index < dim; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

static double bp_dot(const double *left, const double *right, uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t index = 0; index < dim; index++) {
        sum += left[index] * right[index];
    }
    return sum;
}

static void bp_clamp_ball(const WuBuBytePatchCfg *cfg, double *point)
{
    double radius = bp_norm(point, cfg->dim);
    double limit = cfg->max_norm_ratio / sqrt(cfg->curvature);
    if (radius > limit && radius > cfg->eps) {
        double scale = limit / radius;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            point[index] *= scale;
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

static double bp_entropy_from_counts(const uint64_t *counts, uint64_t total)
{
    if (total == 0) return 0.0;
    double entropy = 0.0;
    double denominator = (double)total;
    for (size_t index = 0; index < 256u; index++) {
        if (counts[index] == 0) continue;
        double probability = (double)counts[index] / denominator;
        entropy -= probability * log2(probability);
    }
    return entropy;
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
    if (!(cfg->curvature > 0.0)) return -1;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0)) return -1;
    if (!(cfg->eps > 0.0)) return -1;
    if (!(cfg->entropy_smoothing > 0.0 &&
          cfg->entropy_smoothing <= 1.0)) return -1;
    if (!(cfg->entropy_jump_sigma >= 0.0) ||
        !isfinite(cfg->entropy_jump_sigma)) return -1;
    if (!(cfg->entropy_jump_min_bits >= 0.0) ||
        !isfinite(cfg->entropy_jump_min_bits)) return -1;
    if (!(cfg->code_symbol_ratio >= 0.0 &&
          cfg->code_symbol_ratio <= 1.0)) return -1;
    if (!(cfg->utf8_printable_ratio >= 0.0 &&
          cfg->utf8_printable_ratio <= 1.0)) return -1;
    if (!(cfg->binary_control_ratio >= 0.0 &&
          cfg->binary_control_ratio <= 1.0)) return -1;
    if (!(cfg->attention_temperature > 0.0)) return -1;
    if (!(cfg->pooling_temperature > 0.0)) return -1;
    if (!(cfg->controller_rate > 0.0)) return -1;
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
    if (!model || !cfg || !(cfg->eps > 0.0)) return -1;
    double denominator = (double)model->total + 256.0 * cfg->eps;
    double probability = ((double)model->counts[byte] + cfg->eps) /
                         denominator;
    double surprise = -log2(probability);
    if (surprise < 0.0) surprise = 0.0;
    if (surprise_out) *surprise_out = surprise;

    model->counts[byte]++;
    model->total++;
    double entropy = bp_entropy_from_counts(model->counts, model->total);
    model->previous_bits = model->bits;
    model->bits = entropy;
    if (model->steps == 0u) {
        model->ema_bits = entropy;
    } else {
        model->ema_bits += cfg->entropy_smoothing *
                           (entropy - model->ema_bits);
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
    WuBuByteEntropyModel model;
    wubu_byte_patch_entropy_init(&model);
    for (size_t index = 0; index < len; index++) {
        double surprise = 0.0;
        if (wubu_byte_patch_entropy_observe(&model, cfg, data[index],
                                            &surprise) != 0) {
            return -1;
        }
        out_entropy[index] = model.bits;
        if (out_surprise) out_surprise[index] = surprise;
    }
    return 0;
}

int wubu_byte_patch_entropy_global_boundaries(
    const WuBuBytePatchCfg *cfg, const uint8_t *data, size_t len,
    uint32_t *out_positions, size_t capacity, size_t *out_count)
{
    if (!cfg || !out_count || (len > 0u && !data)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    if (len > (size_t)UINT32_MAX) return -1;
    *out_count = 0;
    if (len < 3u) return 0;

    double *entropy = (double *)malloc(len * sizeof(double));
    double *jump = (double *)malloc(len * sizeof(double));
    if (!entropy || !jump) {
        free(entropy);
        free(jump);
        return -1;
    }
    if (wubu_byte_patch_entropy_series(cfg, data, len, entropy, NULL) != 0) {
        free(entropy);
        free(jump);
        return -1;
    }

    jump[0] = 0.0;
    double sum = 0.0;
    for (size_t index = 1u; index < len; index++) {
        jump[index] = entropy[index] - entropy[index - 1u];
        if (jump[index] < 0.0) jump[index] = 0.0;
        sum += jump[index];
    }
    double mean = sum / (double)(len - 1u);
    double variance = 0.0;
    for (size_t index = 1u; index < len; index++) {
        double delta = jump[index] - mean;
        variance += delta * delta;
    }
    variance /= (double)(len - 1u);
    double stddev = sqrt(variance);
    double threshold = mean + cfg->entropy_jump_sigma * stddev;
    if (threshold < cfg->entropy_jump_min_bits) {
        threshold = cfg->entropy_jump_min_bits;
    }

    size_t found = 0;
    for (size_t index = 1u; index + 1u < len; index++) {
        if (jump[index] >= threshold &&
            jump[index] >= cfg->entropy_jump_min_bits) {
            uint32_t position = (uint32_t)(index + 1u);
            if (found < capacity) out_positions[found] = position;
            found++;
        }
    }
    *out_count = found;
    free(entropy);
    free(jump);
    if (found > capacity) return -1;
    return 0;
}

int wubu_byte_patch_entropy_monotonic_boundaries(
    const WuBuBytePatchCfg *cfg, const uint32_t *positions, size_t count,
    size_t len, uint32_t *out_positions, size_t capacity, size_t *out_count)
{
    if (!cfg || !out_count || (count > 0u && !positions)) return -1;
    if (wubu_byte_patch_cfg_validate(cfg) != 0) return -1;
    *out_count = 0;
    if (count == 0u || len == 0u || len > (size_t)UINT32_MAX) return 0;
    uint32_t *sorted = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (!sorted) return -1;
    memcpy(sorted, positions, count * sizeof(uint32_t));
    for (size_t index = 1u; index < count; index++) {
        uint32_t value = sorted[index];
        size_t cursor = index;
        while (cursor > 0u && sorted[cursor - 1u] > value) {
            sorted[cursor] = sorted[cursor - 1u];
            cursor--;
        }
        sorted[cursor] = value;
    }

    size_t accepted = 0;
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

    size_t printable = 0u;
    size_t control = 0u;
    size_t code_symbols = 0u;
    for (size_t index = 0u; index < len; index++) {
        uint8_t value = data[index];
        if (value >= 0x20u && value <= 0x7Eu) {
            printable++;
            if (bp_is_code_symbol(value)) code_symbols++;
        } else if (value == '\n' || value == '\r' || value == '\t') {
            printable++;
        } else if (value < 0x20u || value == 0x7Fu) {
            control++;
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

    double *entropy = (double *)malloc(len * sizeof(double));
    uint32_t *candidates = (uint32_t *)malloc(len * sizeof(uint32_t));
    uint32_t *monotonic = (uint32_t *)malloc(len * sizeof(uint32_t));
    if (!entropy || !candidates || !monotonic) {
        free(entropy);
        free(candidates);
        free(monotonic);
        return -1;
    }
    if (wubu_byte_patch_entropy_series(cfg, data, len, entropy, NULL) != 0) {
        free(entropy);
        free(candidates);
        free(monotonic);
        return -1;
    }
    size_t candidate_count = 0u;
    if (wubu_byte_patch_entropy_global_boundaries(
            cfg, data, len, candidates, len, &candidate_count) != 0) {
        free(entropy);
        free(candidates);
        free(monotonic);
        return -1;
    }
    size_t monotonic_count = 0u;
    if (wubu_byte_patch_entropy_monotonic_boundaries(
            cfg, candidates, candidate_count, len, monotonic, len,
            &monotonic_count) != 0) {
        free(entropy);
        free(candidates);
        free(monotonic);
        return -1;
    }
    free(candidates);

    double global_entropy = 0.0;
    for (size_t index = 0u; index < len; index++) {
        global_entropy += entropy[index];
    }
    global_entropy /= (double)len;

    WuBuBytePatchController controller;
    wubu_byte_patch_controller_init(cfg, &controller);
    WuBuBoundaryKind class_kind = bp_class_boundary_kind(byte_class);

    size_t cursor = 0u;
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

        size_t best_candidate = 0u;
        double best_score = -1.0;
        for (size_t index = 0u; index < monotonic_count; index++) {
            uint32_t candidate = monotonic[index];
            if ((size_t)candidate < low || (size_t)candidate > raw_end) continue;
            double score = entropy[candidate] - entropy[candidate - 1u];
            if (score > best_score) {
                best_score = score;
                best_candidate = (size_t)candidate;
            }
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
            size_t snapped = 0u;
            if (wubu_byte_patch_snap_boundary(cfg, byte_class, data, len,
                                              low, high, end, &snapped) == 0 &&
                snapped > cursor) {
                if (snapped != end && kind == WUBU_BOUNDARY_ADAPTIVE_LIMIT) {
                    kind = class_kind;
                }
                end = snapped;
            }
        }
        if (end <= cursor) end = raw_end > cursor ? raw_end : len;
        if (end == len) kind = WUBU_BOUNDARY_END;

        double patch_entropy = 0.0;
        for (size_t index = cursor; index < end; index++) {
            patch_entropy += entropy[index];
        }
        patch_entropy /= (double)(end - cursor);

        uint32_t jumps = 0u;
        for (size_t index = 0u; index < monotonic_count; index++) {
            if ((size_t)monotonic[index] >= cursor &&
                (size_t)monotonic[index] < end) {
                jumps++;
            }
        }
        if (bp_plan_push(plan, (uint32_t)cursor, (uint32_t)(end - cursor),
                         byte_class, kind, patch_entropy,
                         best_score > 0.0 ? best_score : 0.0) != 0) {
            wubu_byte_patch_plan_free(plan);
            free(entropy);
            free(monotonic);
            return -1;
        }
        wubu_byte_patch_controller_observe(cfg, &controller,
                                           (uint32_t)(end - cursor),
                                           patch_entropy, global_entropy,
                                           jumps);
        cursor = end;
    }

    plan->total_bytes = len;
    free(entropy);
    free(monotonic);
    return 0;
}

int wubu_byte_patch_plan_validate(const WuBuBytePatchPlan *plan, size_t len)
{
    if (!plan) return -1;
    if (len > (size_t)UINT32_MAX) return -1;
    if (len == 0u) {
        return (plan->count == 0u && plan->total_bytes == 0u) ? 0 : -1;
    }
    if (plan->count == 0u || !plan->patches) return -1;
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

int wubu_byte_patch_hash_embedding(const WuBuByteHashEmbedder *embedder,
                                   const WuBuBytePatchCfg *cfg,
                                   const uint8_t *data, size_t len,
                                   size_t pos, double *out)
{
    if (!embedder || !cfg || !data || !out || pos >= len) return -1;
    if (embedder->dim != cfg->dim || embedder->buckets != cfg->hash_buckets ||
        !embedder->table) return -1;
    uint64_t bucket = wubu_byte_patch_hash_index(cfg, data, len, pos);
    const double *row = embedder->table + (size_t)bucket * (size_t)cfg->dim;
    double *tangent = (double *)malloc((size_t)cfg->dim * sizeof(double));
    if (!tangent) return -1;
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        tangent[index] = row[index] * cfg->hash_weight;
    }
    int status = wubu_byte_patch_embed_to_ball(cfg, tangent, out);
    free(tangent);
    return status;
}

int wubu_byte_patch_embed_to_ball(const WuBuBytePatchCfg *cfg,
                                  const double *tangent, double *out_ball)
{
    if (!cfg || !tangent || !out_ball) return -1;
    if (cfg->dim == 0u || !(cfg->curvature > 0.0) ||
        !(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0) ||
        !(cfg->eps > 0.0)) return -1;
    if (!bp_finite_array(tangent, cfg->dim)) return -1;
    double norm = bp_norm(tangent, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0u; index < cfg->dim; index++) {
            out_ball[index] = 0.0;
        }
        return 0;
    }
    double sqrt_curvature = sqrt(cfg->curvature);
    double radius = tanh(sqrt_curvature * norm * 0.5) / sqrt_curvature;
    double limit = cfg->max_norm_ratio / sqrt_curvature;
    if (radius > limit) radius = limit;
    double scale = radius / norm;
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        out_ball[index] = tangent[index] * scale;
    }
    return 0;
}

int wubu_byte_patch_mobius_add(const WuBuBytePatchCfg *cfg,
                               const double *left, const double *right,
                               double *out)
{
    if (!cfg || !left || !right || !out) return -1;
    if (cfg->dim == 0u || !(cfg->curvature > 0.0) ||
        !(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0) ||
        !(cfg->eps > 0.0)) return -1;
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
    if (fabs(denominator) < cfg->eps) return -1;
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        out[index] = (coefficient_left * left[index] +
                      coefficient_right * right[index]) / denominator;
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
    if (cfg->dim == 0u || !(cfg->curvature > 0.0) ||
        !(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0) ||
        !(cfg->eps > 0.0) || !(cfg->pooling_temperature > 0.0)) return -1;
    double *accumulator = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!accumulator) return -1;
    double total_weight = 0.0;
    for (size_t item = 0u; item < count; item++) {
        double weight = weights ? weights[item] : 1.0;
        if (!isfinite(weight) || weight < 0.0) {
            free(accumulator);
            return -1;
        }
        const double *point = points + item * (size_t)cfg->dim;
        double norm = bp_norm(point, cfg->dim);
        double radicand = 1.0 - cfg->curvature * norm * norm;
        if (radicand < cfg->eps) radicand = cfg->eps;
        double gamma = 1.0 / sqrt(radicand);
        double scaled = weight * pow(gamma, cfg->pooling_temperature);
        total_weight += scaled;
        for (uint32_t index = 0u; index < cfg->dim; index++) {
            accumulator[index] += scaled * point[index];
        }
    }
    if (total_weight <= cfg->eps) {
        free(accumulator);
        return -1;
    }
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        out[index] = accumulator[index] / total_weight;
    }
    free(accumulator);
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
