#define _POSIX_C_SOURCE 200809L

#include "wubu_omni_systems.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define WUBU_SYS_X86 1
#include <immintrin.h>
#define WUBU_SYS_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define WUBU_SYS_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,fma")))
#else
#define WUBU_SYS_X86 0
#define WUBU_SYS_TARGET_AVX2
#define WUBU_SYS_TARGET_AVX512
#endif

static const double kWuBuPi = 3.14159265358979323846264338327950288;

static bool checked_mul_size(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static uint64_t hash_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *bytes = (const uint8_t *)data;
    uint64_t h = hash;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t wubu_sys_hash_bytes(const void *data, size_t len, uint64_t seed)
{
    uint64_t h = seed;
    if (data != NULL && len > 0u) {
        h = hash_update(h, data, len);
    }
    return h;
}

const char *wubu_sys_backend_name(WuBuComputeBackend backend)
{
    switch (backend) {
    case WUBU_SYS_BACKEND_CPU:
        return "cpu";
    case WUBU_SYS_BACKEND_VULKAN:
        return "vulkan";
    default:
        return "unknown";
    }
}

static void put_u32le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void put_u64le(uint8_t *p, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xffu);
    }
}

static uint16_t get_u16le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_u32le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t get_u64le(const uint8_t *p)
{
    uint64_t v = 0;
    for (unsigned i = 0; i < 8u; i++) {
        v |= ((uint64_t)p[i]) << (8u * i);
    }
    return v;
}

static uint32_t get_u32be(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void rgb_set(uint8_t *image, uint32_t width, uint32_t height,
                    uint32_t x, uint32_t y, const uint8_t rgb[3])
{
    if (x >= width || y >= height) {
        return;
    }
    size_t idx = ((size_t)y * width + x) * 3u;
    image[idx + 0u] = rgb[0];
    image[idx + 1u] = rgb[1];
    image[idx + 2u] = rgb[2];
}

static void rgb_fill_rect(uint8_t *image, uint32_t width, uint32_t height,
                          uint32_t x0, uint32_t y0, uint32_t w, uint32_t h,
                          const uint8_t rgb[3])
{
    for (uint32_t y = y0; y < y0 + h && y < height; y++) {
        for (uint32_t x = x0; x < x0 + w && x < width; x++) {
            rgb_set(image, width, height, x, y, rgb);
        }
    }
}

/* 5x7 glyphs, one 5-bit row per byte. Covers digits and uppercase Latin. */
static const uint8_t kGlyphDigits[10][7] = {
    {0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e},
    {0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e},
    {0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f},
    {0x1e, 0x01, 0x01, 0x0e, 0x01, 0x01, 0x1e},
    {0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02},
    {0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e},
    {0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e},
    {0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
    {0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e},
    {0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c}
};

static const uint8_t kGlyphLetters[26][7] = {
    {0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11},
    {0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e},
    {0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e},
    {0x1e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1e},
    {0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f},
    {0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10},
    {0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0e},
    {0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11},
    {0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e},
    {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c},
    {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11},
    {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f},
    {0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11},
    {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11},
    {0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e},
    {0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10},
    {0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d},
    {0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11},
    {0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e},
    {0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},
    {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e},
    {0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04},
    {0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a},
    {0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11},
    {0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04},
    {0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f}
};

static const uint8_t *glyph_for_char(char ch)
{
    if (ch >= 'a' && ch <= 'z') {
        ch = (char)(ch - 'a' + 'A');
    }
    if (ch >= '0' && ch <= '9') {
        return kGlyphDigits[(unsigned)(ch - '0')];
    }
    if (ch >= 'A' && ch <= 'Z') {
        return kGlyphLetters[(unsigned)(ch - 'A')];
    }
    if (ch == '.') {
        static const uint8_t dot[7] = {0, 0, 0, 0, 0, 0x0c, 0x0c};
        return dot;
    }
    if (ch == '-') {
        static const uint8_t dash[7] = {0, 0, 0, 0x1f, 0, 0, 0};
        return dash;
    }
    if (ch == ':') {
        static const uint8_t colon[7] = {0, 0x0c, 0x0c, 0, 0x0c, 0x0c, 0};
        return colon;
    }
    if (ch == '_') {
        static const uint8_t under[7] = {0, 0, 0, 0, 0, 0, 0x1f};
        return under;
    }
    if (ch == '/') {
        static const uint8_t slash[7] = {1, 2, 2, 4, 8, 8, 16};
        return slash;
    }
    static const uint8_t box[7] = {0x1f, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1f};
    return box;
}

static void draw_text_rgb(uint8_t *image, uint32_t width, uint32_t height,
                          uint32_t x0, uint32_t y0, uint32_t scale,
                          const char *text, const uint8_t color[3])
{
    uint32_t cursor_x = x0;
    for (size_t i = 0; text[i] != '\0'; i++) {
        const uint8_t *glyph = glyph_for_char(text[i]);
        for (uint32_t row = 0; row < 7u; row++) {
            for (uint32_t col = 0; col < 5u; col++) {
                if ((glyph[row] & (uint8_t)(1u << (4u - col))) != 0u) {
                    rgb_fill_rect(image, width, height,
                                  cursor_x + col * scale,
                                  y0 + row * scale, scale, scale, color);
                }
            }
        }
        cursor_x += 6u * scale;
        if (cursor_x >= width) {
            break;
        }
    }
}

static int json_escape(const char *src, char *dst, size_t cap)
{
    size_t out = 0;
    for (size_t i = 0; src[i] != '\0'; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (out + 2u >= cap) {
                return WUBU_SYS_ERR_BOUNDS;
            }
            dst[out++] = '\\';
            dst[out++] = (char)c;
        } else if (c < 0x20u) {
            if (out + 6u >= cap) {
                return WUBU_SYS_ERR_BOUNDS;
            }
            int n = snprintf(dst + out, cap - out, "\\u%04x", (unsigned)c);
            if (n < 0) {
                return WUBU_SYS_ERR_INVALID;
            }
            out += (size_t)n;
        } else {
            if (out + 1u >= cap) {
                return WUBU_SYS_ERR_BOUNDS;
            }
            dst[out++] = (char)c;
        }
    }
    if (out >= cap) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    dst[out] = '\0';
    return WUBU_SYS_OK;
}

static const char *synth_doc_kind_name(WuBuSynthDocKind kind)
{
    switch (kind) {
    case WUBU_SYNTH_DOC_OCR:
        return "ocr";
    case WUBU_SYNTH_DOC_BAR_CHART:
        return "bar_chart";
    case WUBU_SYNTH_DOC_LINE_CHART:
        return "line_chart";
    case WUBU_SYNTH_DOC_DIAGRAM:
        return "diagram";
    case WUBU_SYNTH_DOC_CODE_SCREENSHOT:
        return "code_screenshot";
    default:
        return "unknown";
    }
}

void wubu_sys_synth_doc_default_cfg(WuBuSynthDocCfg *cfg,
                                    uint32_t width, uint32_t height,
                                    WuBuSynthDocKind kind)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->width = width;
    cfg->height = height;
    cfg->kind = kind;
    cfg->bg_rgb[0] = 245u;
    cfg->bg_rgb[1] = 247u;
    cfg->bg_rgb[2] = 250u;
    cfg->fg_rgb[0] = 20u;
    cfg->fg_rgb[1] = 24u;
    cfg->fg_rgb[2] = 34u;
    cfg->accent_rgb[0] = 38u;
    cfg->accent_rgb[1] = 112u;
    cfg->accent_rgb[2] = 214u;
    cfg->glyph_scale = 3u;
    cfg->n_shapes = 6u;
    cfg->seed = 0x5eed1234ULL;
}

int wubu_sys_synth_doc_generate(const WuBuSynthDocCfg *cfg, const char *text,
                                uint8_t *rgb_out, size_t rgb_cap,
                                char *ground_truth, size_t ground_truth_cap,
                                uint64_t *out_digest)
{
    if (cfg == NULL || text == NULL || rgb_out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (cfg->width == 0u || cfg->height == 0u || cfg->glyph_scale == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t pixels = 0;
    size_t bytes = 0;
    if (!checked_mul_size((size_t)cfg->width, (size_t)cfg->height, &pixels) ||
        !checked_mul_size(pixels, 3u, &bytes) || bytes > rgb_cap) {
        return WUBU_SYS_ERR_BOUNDS;
    }

    for (size_t i = 0; i < pixels; i++) {
        rgb_out[i * 3u + 0u] = cfg->bg_rgb[0];
        rgb_out[i * 3u + 1u] = cfg->bg_rgb[1];
        rgb_out[i * 3u + 2u] = cfg->bg_rgb[2];
    }

    if (cfg->width > 2u && cfg->height > 2u) {
        rgb_fill_rect(rgb_out, cfg->width, cfg->height, 0u, 0u,
                      cfg->width, 1u, cfg->fg_rgb);
        rgb_fill_rect(rgb_out, cfg->width, cfg->height, 0u,
                      cfg->height - 1u, cfg->width, 1u, cfg->fg_rgb);
        rgb_fill_rect(rgb_out, cfg->width, cfg->height, 0u, 0u,
                      1u, cfg->height, cfg->fg_rgb);
        rgb_fill_rect(rgb_out, cfg->width, cfg->height,
                      cfg->width - 1u, 0u, 1u, cfg->height, cfg->fg_rgb);
    }

    uint32_t margin = 4u * cfg->glyph_scale;
    uint32_t text_y = margin;
    draw_text_rgb(rgb_out, cfg->width, cfg->height, margin, text_y,
                  cfg->glyph_scale, text, cfg->fg_rgb);

    uint32_t plot_y = text_y + 10u * cfg->glyph_scale;
    uint32_t plot_h = (cfg->height > plot_y + margin)
                          ? cfg->height - plot_y - margin
                          : 0u;
    uint32_t plot_w = (cfg->width > 2u * margin)
                          ? cfg->width - 2u * margin
                          : 0u;
    uint32_t n_shapes = cfg->n_shapes > 0u ? cfg->n_shapes : 1u;

    if (plot_w > 0u && plot_h > 0u) {
        uint64_t rng = cfg->seed ^ ((uint64_t)cfg->kind << 40);
        if (cfg->kind == WUBU_SYNTH_DOC_BAR_CHART) {
            uint32_t gap = n_shapes > 1u ? (plot_w / (n_shapes * 4u)) : 0u;
            uint32_t bar_w = plot_w / n_shapes;
            if (bar_w > 2u * gap) {
                bar_w -= 2u * gap;
            }
            for (uint32_t i = 0; i < n_shapes; i++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                uint32_t bar_h = 1u + (uint32_t)((rng >> 17) % plot_h);
                rgb_fill_rect(rgb_out, cfg->width, cfg->height,
                              margin + i * (plot_w / n_shapes) + gap,
                              plot_y + (plot_h - bar_h),
                              bar_w > 0u ? bar_w : 1u, bar_h,
                              (i % 2u == 0u) ? cfg->accent_rgb : cfg->fg_rgb);
            }
        } else if (cfg->kind == WUBU_SYNTH_DOC_LINE_CHART ||
                   cfg->kind == WUBU_SYNTH_DOC_DIAGRAM) {
            for (uint32_t i = 0; i < n_shapes; i++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                uint32_t x = margin + (uint32_t)((rng >> 8) % plot_w);
                uint32_t y = plot_y + (uint32_t)((rng >> 24) % plot_h);
                if (cfg->kind == WUBU_SYNTH_DOC_LINE_CHART) {
                    uint32_t line_len = 1u + (uint32_t)((rng >> 40) % plot_w);
                    uint32_t end_x = x + line_len;
                    if (end_x > cfg->width - margin) {
                        end_x = cfg->width - margin;
                    }
                    rgb_fill_rect(rgb_out, cfg->width, cfg->height, x, y,
                                  end_x > x ? end_x - x : 1u, 1u,
                                  cfg->accent_rgb);
                } else {
                    uint32_t bw = 2u + (uint32_t)((rng >> 40) % (plot_w / 4u + 1u));
                    uint32_t bh = 2u + (uint32_t)((rng >> 48) % (plot_h / 4u + 1u));
                    rgb_fill_rect(rgb_out, cfg->width, cfg->height, x, y,
                                  bw, 1u, cfg->accent_rgb);
                    rgb_fill_rect(rgb_out, cfg->width, cfg->height, x, y,
                                  1u, bh, cfg->accent_rgb);
                    rgb_fill_rect(rgb_out, cfg->width, cfg->height,
                                  x, y + bh, bw, 1u, cfg->accent_rgb);
                    rgb_fill_rect(rgb_out, cfg->width, cfg->height,
                                  x + bw, y, 1u, bh, cfg->accent_rgb);
                }
            }
        } else if (cfg->kind == WUBU_SYNTH_DOC_CODE_SCREENSHOT) {
            uint32_t line_h = cfg->glyph_scale > 1u ? cfg->glyph_scale : 2u;
            uint32_t y = plot_y;
            for (uint32_t i = 0; i < n_shapes && y < plot_y + plot_h; i++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                uint32_t len = 4u + (uint32_t)((rng >> 16) % plot_w);
                if (len > plot_w) {
                    len = plot_w;
                }
                rgb_fill_rect(rgb_out, cfg->width, cfg->height, margin, y,
                              len, 1u, (i % 3u == 0u) ? cfg->accent_rgb
                                                     : cfg->fg_rgb);
                y += line_h * 2u;
            }
        } else {
            uint32_t base_y = plot_y + plot_h - 1u;
            rgb_fill_rect(rgb_out, cfg->width, cfg->height, margin, base_y,
                          plot_w, 1u, cfg->fg_rgb);
        }
    }

    if (ground_truth != NULL && ground_truth_cap > 0u) {
        char escaped[256];
        if (json_escape(text, escaped, sizeof(escaped)) != WUBU_SYS_OK) {
            return WUBU_SYS_ERR_BOUNDS;
        }
        int n = snprintf(ground_truth, ground_truth_cap,
                         "{\"kind\":\"%s\",\"width\":%u,\"height\":%u,"
                         "\"text\":\"%s\",\"objects\":%u}",
                         synth_doc_kind_name(cfg->kind), cfg->width,
                         cfg->height, escaped, cfg->n_shapes);
        if (n < 0 || (size_t)n >= ground_truth_cap) {
            return WUBU_SYS_ERR_BOUNDS;
        }
    }
    if (out_digest != NULL) {
        *out_digest = wubu_sys_hash_bytes(rgb_out, bytes, cfg->seed);
    }
    return WUBU_SYS_OK;
}

void wubu_sys_synth_audio_default_cfg(WuBuSynthAudioCfg *cfg,
                                      uint32_t sample_rate, uint32_t n_samples)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate = sample_rate;
    cfg->n_samples = n_samples;
    cfg->n_tones = 3u;
    cfg->freqs[0] = 220.0;
    cfg->freqs[1] = 330.0;
    cfg->freqs[2] = 440.0;
    cfg->amps[0] = 0.5;
    cfg->amps[1] = 0.3;
    cfg->amps[2] = 0.2;
    cfg->phase_offset = 0.1;
    cfg->chirp_rate = 0.0;
    cfg->rhythm_period = 0.0;
    cfg->rhythm_duty = 1.0;
    cfg->chord_shift = 1.0;
}

int wubu_sys_synth_audio_generate(const WuBuSynthAudioCfg *cfg,
                                  double *samples, uint32_t n_samples,
                                  double *out_rms, double *out_peak)
{
    if (cfg == NULL || samples == NULL || cfg->sample_rate == 0u ||
        n_samples == 0u || cfg->n_tones == 0u ||
        cfg->n_tones > WUBU_SYS_SYNTH_TONES_MAX) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (cfg->rhythm_period < 0.0 || cfg->rhythm_duty < 0.0 ||
        cfg->rhythm_duty > 1.0) {
        return WUBU_SYS_ERR_INVALID;
    }

    double amp_sum = 0.0;
    for (uint32_t k = 0; k < cfg->n_tones; k++) {
        if (cfg->freqs[k] <= 0.0 || cfg->amps[k] < 0.0) {
            return WUBU_SYS_ERR_INVALID;
        }
        amp_sum += cfg->amps[k];
    }
    double norm = amp_sum > 1.0 ? 1.0 / amp_sum : 1.0;
    double duration = (double)n_samples / (double)cfg->sample_rate;
    double sum_sq = 0.0;
    double peak = 0.0;

    for (uint32_t i = 0; i < n_samples; i++) {
        double t = (double)i / (double)cfg->sample_rate;
        double envelope = 1.0;
        if (cfg->rhythm_period > 0.0 && cfg->rhythm_duty < 1.0) {
            double phase = t / cfg->rhythm_period;
            phase -= floor(phase);
            envelope = phase <= cfg->rhythm_duty ? 1.0 : 0.0;
        }
        double sample = 0.0;
        double shift = (cfg->chord_shift > 0.0 && t >= 0.5 * duration)
                           ? cfg->chord_shift
                           : 1.0;
        for (uint32_t k = 0; k < cfg->n_tones; k++) {
            double f = cfg->freqs[k] * shift;
            double chirp = cfg->chirp_rate;
            double arg = 2.0 * kWuBuPi *
                         (f * t + 0.5 * chirp * t * t) +
                         cfg->phase_offset + 0.37 * (double)k;
            sample += cfg->amps[k] * norm * sin(arg);
        }
        sample *= envelope;
        samples[i] = sample;
        sum_sq += sample * sample;
        if (fabs(sample) > peak) {
            peak = fabs(sample);
        }
    }
    if (out_rms != NULL) {
        *out_rms = sqrt(sum_sq / (double)n_samples);
    }
    if (out_peak != NULL) {
        *out_peak = peak;
    }
    return WUBU_SYS_OK;
}

double wubu_sys_audio_goertzel_energy(const double *samples, uint32_t n_samples,
                                      uint32_t sample_rate, double freq_hz)
{
    if (samples == NULL || n_samples == 0u || sample_rate == 0u ||
        freq_hz < 0.0) {
        return 0.0;
    }
    double coeff = 2.0 * cos(2.0 * kWuBuPi * freq_hz / (double)sample_rate);
    double s1 = 0.0;
    double s2 = 0.0;
    for (uint32_t i = 0; i < n_samples; i++) {
        double s0 = samples[i] + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    double power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    if (power < 0.0) {
        power = 0.0;
    }
    return power / ((double)n_samples * (double)n_samples);
}

void wubu_sys_cursor_init(WuBuShardCursor *cursor, uint64_t dataset_hash,
                          uint32_t shard_idx)
{
    if (cursor == NULL) {
        return;
    }
    memset(cursor, 0, sizeof(*cursor));
    cursor->dataset_hash = dataset_hash;
    cursor->shard_idx = shard_idx;
}

int wubu_sys_cursor_advance(WuBuShardCursor *cursor, uint64_t rows,
                            uint64_t tokens, uint32_t shard_increment)
{
    if (cursor == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (UINT64_MAX - cursor->row_offset < rows ||
        UINT64_MAX - cursor->modality_tokens_emitted < tokens ||
        UINT32_MAX - cursor->shard_idx < shard_increment) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    cursor->row_offset += rows;
    cursor->modality_tokens_emitted += tokens;
    cursor->shard_idx += shard_increment;
    return WUBU_SYS_OK;
}

int wubu_sys_cursor_encode(const WuBuShardCursor *cursor,
                           uint8_t *buf, size_t buf_cap, size_t *written)
{
    const size_t payload = 36u;
    const size_t total = 40u;
    if (cursor == NULL || buf == NULL || buf_cap < total) {
        return buf_cap < total ? WUBU_SYS_ERR_BOUNDS : WUBU_SYS_ERR_INVALID;
    }
    buf[0] = 'W';
    buf[1] = 'C';
    buf[2] = 'U';
    buf[3] = 'R';
    put_u64le(buf + 4u, cursor->dataset_hash);
    put_u32le(buf + 12u, cursor->shard_idx);
    put_u64le(buf + 16u, cursor->row_offset);
    put_u64le(buf + 24u, cursor->modality_tokens_emitted);
    put_u32le(buf + 32u, cursor->modality_mask);
    uint64_t checksum = wubu_sys_hash_bytes(buf, payload, 1469598103934665603ULL);
    put_u32le(buf + 36u, (uint32_t)(checksum ^ (checksum >> 32)));
    if (written != NULL) {
        *written = total;
    }
    return WUBU_SYS_OK;
}

int wubu_sys_cursor_decode(const uint8_t *buf, size_t len,
                           WuBuShardCursor *out)
{
    const size_t payload = 36u;
    const size_t total = 40u;
    if (buf == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (len < total || buf[0] != 'W' || buf[1] != 'C' ||
        buf[2] != 'U' || buf[3] != 'R') {
        return WUBU_SYS_ERR_CORRUPT;
    }
    uint64_t checksum = wubu_sys_hash_bytes(buf, payload, 1469598103934665603ULL);
    uint32_t expected = (uint32_t)(checksum ^ (checksum >> 32));
    if (get_u32le(buf + 36u) != expected) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    memset(out, 0, sizeof(*out));
    out->dataset_hash = get_u64le(buf + 4u);
    out->shard_idx = get_u32le(buf + 12u);
    out->row_offset = get_u64le(buf + 16u);
    out->modality_tokens_emitted = get_u64le(buf + 24u);
    out->modality_mask = get_u32le(buf + 32u);
    return WUBU_SYS_OK;
}

int wubu_sys_cursor_save_atomic(const char *path,
                                const WuBuShardCursor *cursor)
{
    if (path == NULL || cursor == NULL || path[0] == '\0') {
        return WUBU_SYS_ERR_INVALID;
    }
    uint8_t data[40];
    if (wubu_sys_cursor_encode(cursor, data, sizeof(data), NULL) != WUBU_SYS_OK) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    size_t path_len = strlen(path);
    char *tmp = (char *)malloc(path_len + 5u);
    if (tmp == NULL) {
        return WUBU_SYS_ERR_NOMEM;
    }
    memcpy(tmp, path, path_len);
    memcpy(tmp + path_len, ".tmp", 5u);

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        free(tmp);
        return WUBU_SYS_ERR_IO;
    }
    size_t done = 0;
    while (done < sizeof(data)) {
        ssize_t n = write(fd, data + done, sizeof(data) - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            unlink(tmp);
            free(tmp);
            return WUBU_SYS_ERR_IO;
        }
        done += (size_t)n;
    }
    if (fsync(fd) != 0) {
        close(fd);
        unlink(tmp);
        free(tmp);
        return WUBU_SYS_ERR_IO;
    }
    if (close(fd) != 0 || rename(tmp, path) != 0) {
        unlink(tmp);
        free(tmp);
        return WUBU_SYS_ERR_IO;
    }
    free(tmp);
    return WUBU_SYS_OK;
}

int wubu_sys_cursor_load(const char *path, WuBuShardCursor *out)
{
    if (path == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        return WUBU_SYS_ERR_IO;
    }
    uint8_t buf[41];
    size_t n = fread(buf, 1u, sizeof(buf), fp);
    int read_error = ferror(fp) != 0;
    fclose(fp);
    if (read_error) {
        return WUBU_SYS_ERR_IO;
    }
    if (n != 40u) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    return wubu_sys_cursor_decode(buf, n, out);
}

int wubu_sys_gaad_layout(uint32_t width, uint32_t height, double phi_ratio,
                         uint32_t min_tile, uint32_t max_tiles,
                         uint32_t bytes_per_pixel,
                         WuBuGaadTile *tiles_out, uint32_t *n_tiles_out)
{
    if (tiles_out == NULL || n_tiles_out == NULL || width == 0u ||
        height == 0u || min_tile == 0u || max_tiles == 0u ||
        bytes_per_pixel == 0u || !(phi_ratio > 1.0) || !isfinite(phi_ratio)) {
        return WUBU_SYS_ERR_INVALID;
    }
    uint32_t count = 1u;
    memset(&tiles_out[0], 0, sizeof(tiles_out[0]));
    tiles_out[0].width = width;
    tiles_out[0].height = height;

    while (count < max_tiles) {
        int best = -1;
        uint64_t best_area = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint64_t area = (uint64_t)tiles_out[i].width * tiles_out[i].height;
            uint32_t longer = tiles_out[i].width >= tiles_out[i].height
                                  ? tiles_out[i].width
                                  : tiles_out[i].height;
            if (longer >= 2u * min_tile && (best < 0 || area > best_area)) {
                best = (int)i;
                best_area = area;
            }
        }
        if (best < 0) {
            break;
        }
        WuBuGaadTile parent = tiles_out[(size_t)best];
        bool horizontal = parent.width >= parent.height;
        uint32_t axis = horizontal ? parent.width : parent.height;
        uint32_t first = (uint32_t)llround((double)axis / phi_ratio);
        if (first < min_tile) {
            first = min_tile;
        }
        if (axis - first < min_tile) {
            first = axis - min_tile;
        }
        if (first < min_tile || axis - first < min_tile) {
            break;
        }

        WuBuGaadTile child = parent;
        child.depth = parent.depth + 1u;
        tiles_out[(size_t)best].depth = parent.depth + 1u;
        if (horizontal) {
            tiles_out[(size_t)best].width = first;
            child.x = parent.x + first;
            child.width = parent.width - first;
        } else {
            tiles_out[(size_t)best].height = first;
            child.y = parent.y + first;
            child.height = parent.height - first;
        }
        tiles_out[count] = child;
        count++;
    }

    uint64_t offset = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t pixels = (uint64_t)tiles_out[i].width * tiles_out[i].height;
        uint64_t bytes = pixels * (uint64_t)bytes_per_pixel;
        if (bytes > UINT32_MAX || offset > UINT64_MAX - bytes) {
            return WUBU_SYS_ERR_BOUNDS;
        }
        tiles_out[i].byte_offset = offset;
        tiles_out[i].byte_size = (uint32_t)bytes;
        offset += bytes;
    }
    *n_tiles_out = count;
    return WUBU_SYS_OK;
}

int wubu_sys_gaad_unpack(const WuBuGaadTile *tiles, uint32_t n_tiles,
                         const uint8_t *payload, size_t payload_len,
                         uint32_t bytes_per_pixel,
                         WuBuGaadVisitFn visit, void *user)
{
    if (tiles == NULL || payload == NULL || visit == NULL ||
        n_tiles == 0u || bytes_per_pixel == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    for (uint32_t i = 0; i < n_tiles; i++) {
        uint64_t expected = (uint64_t)tiles[i].width * tiles[i].height *
                            (uint64_t)bytes_per_pixel;
        if (tiles[i].width == 0u || tiles[i].height == 0u ||
            expected != tiles[i].byte_size ||
            tiles[i].byte_offset > payload_len ||
            tiles[i].byte_size > payload_len - tiles[i].byte_offset) {
            return WUBU_SYS_ERR_BOUNDS;
        }
        int rc = visit(user, &tiles[i], payload + tiles[i].byte_offset);
        if (rc != 0) {
            return rc;
        }
    }
    return WUBU_SYS_OK;
}

void wubu_sys_alignment_quality_default_cfg(WuBuAlignQualityCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_caption_chars = 8u;
    cfg->min_informative_tokens = 2u;
    cfg->min_unique_char_ratio = 0.20;
    cfg->min_snr_db = 18.0;
    cfg->min_vad_ratio = 0.30;
    cfg->vad_threshold = 0.05;
    cfg->clip_threshold = 0.98;
    cfg->max_clipped_ratio = 0.02;
}

static bool ends_with_ci(const char *s, const char *suffix)
{
    size_t ns = strlen(s);
    size_t suf = strlen(suffix);
    if (ns < suf) {
        return false;
    }
    for (size_t i = 0; i < suf; i++) {
        unsigned char a = (unsigned char)s[ns - suf + i];
        unsigned char b = (unsigned char)suffix[i];
        if (a >= 'A' && a <= 'Z') {
            a = (unsigned char)(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = (unsigned char)(b - 'A' + 'a');
        }
        if (a != b) {
            return false;
        }
    }
    return true;
}

int wubu_sys_alignment_quality_eval(const char *caption,
                                     const double *pcm, uint32_t n_samples,
                                     const WuBuAlignQualityCfg *cfg,
                                     WuBuAlignQualityReport *out)
{
    if (caption == NULL || cfg == NULL || out == NULL ||
        (pcm == NULL && n_samples > 0u)) {
        return WUBU_SYS_ERR_INVALID;
    }
    memset(out, 0, sizeof(*out));
    size_t cap_len = strlen(caption);
    uint32_t reason = 0u;

    if (cap_len < cfg->min_caption_chars) {
        reason |= WUBU_ALIGN_REASON_CAPTION_EMPTY;
    }
    bool url_only = (strncmp(caption, "http://", 7u) == 0 ||
                     strncmp(caption, "https://", 8u) == 0);
    bool has_space = strchr(caption, ' ') != NULL;
    bool ext_name = ends_with_ci(caption, ".jpg") ||
                    ends_with_ci(caption, ".jpeg") ||
                    ends_with_ci(caption, ".png") ||
                    ends_with_ci(caption, ".webp") ||
                    ends_with_ci(caption, ".bmp") ||
                    ends_with_ci(caption, ".gif");
    if (url_only) {
        reason |= WUBU_ALIGN_REASON_CAPTION_URL;
    }
    if (ext_name && !has_space) {
        reason |= WUBU_ALIGN_REASON_CAPTION_FILENAME;
    }

    uint32_t tokens = 0u;
    size_t token_run = 0u;
    bool seen[256];
    memset(seen, 0, sizeof(seen));
    uint32_t unique_alnum = 0u;
    uint32_t total_alnum = 0u;
    for (size_t i = 0; i < cap_len; i++) {
        unsigned char c = (unsigned char)caption[i];
        bool alnum = (c >= '0' && c <= '9') ||
                     (c >= 'A' && c <= 'Z') ||
                     (c >= 'a' && c <= 'z');
        if (alnum) {
            unsigned char low = c;
            if (low >= 'A' && low <= 'Z') {
                low = (unsigned char)(low - 'A' + 'a');
            }
            if (!seen[low]) {
                seen[low] = true;
                unique_alnum++;
            }
            total_alnum++;
            token_run++;
        } else {
            if (token_run >= 2u) {
                tokens++;
            }
            token_run = 0u;
        }
    }
    if (token_run >= 2u) {
        tokens++;
    }
    out->unique_char_ratio = total_alnum > 0u
                                 ? (double)unique_alnum / (double)total_alnum
                                 : 0.0;
    if (tokens < cfg->min_informative_tokens ||
        out->unique_char_ratio < cfg->min_unique_char_ratio) {
        reason |= WUBU_ALIGN_REASON_CAPTION_LOW_ENTROPY;
    }
    out->caption_ok = reason == 0u;

    if (n_samples == 0u) {
        reason |= WUBU_ALIGN_REASON_AUDIO_SILENT;
    } else {
        double sum_sq = 0.0;
        double peak = 0.0;
        uint64_t clipped = 0u;
        uint64_t active = 0u;
        for (uint32_t i = 0; i < n_samples; i++) {
            double v = pcm[i];
            double av = fabs(v);
            sum_sq += v * v;
            if (av > peak) {
                peak = av;
            }
            if (av >= cfg->clip_threshold) {
                clipped++;
            }
            if (av >= cfg->vad_threshold) {
                active++;
            }
        }
        double rms = sqrt(sum_sq / (double)n_samples);
        out->clipped_ratio = (double)clipped / (double)n_samples;
        out->vad_ratio = (double)active / (double)n_samples;
        if (rms <= 1e-12 || peak <= 0.0) {
            reason |= WUBU_ALIGN_REASON_AUDIO_SILENT;
            out->snr_db = 0.0;
        } else {
            double noise_sq = 0.0;
            uint32_t n_res = 0u;
            for (uint32_t i = 2u; i < n_samples; i++) {
                double residual = pcm[i] - 2.0 * pcm[i - 1u] + pcm[i - 2u];
                noise_sq += residual * residual;
                n_res++;
            }
            double noise_rms = n_res > 0u ? sqrt(noise_sq / (double)n_res) : 0.0;
            out->snr_db = 20.0 * log10(rms / (noise_rms + 1e-12));
            if (out->snr_db < cfg->min_snr_db) {
                reason |= WUBU_ALIGN_REASON_AUDIO_LOW_SNR;
            }
        }
        if (out->vad_ratio < cfg->min_vad_ratio) {
            reason |= WUBU_ALIGN_REASON_AUDIO_LOW_VAD;
        }
        if (out->clipped_ratio > cfg->max_clipped_ratio) {
            reason |= WUBU_ALIGN_REASON_AUDIO_CLIPPED;
        }
    }
    out->reason_mask = reason;
    out->audio_ok = (reason & 0xf0u) == 0u;
    return WUBU_SYS_OK;
}

int wubu_sys_prefetch_init(WuBuPrefetchQueue *queue,
                           const WuBuPrefetchCfg *cfg)
{
    if (queue == NULL || cfg == NULL || cfg->capacity == 0u ||
        cfg->byte_budget == 0u || cfg->low_watermark > cfg->byte_budget) {
        return WUBU_SYS_ERR_INVALID;
    }
    memset(queue, 0, sizeof(*queue));
    queue->cfg = *cfg;
    queue->slots = (WuBuPrefetchChunk *)calloc(cfg->capacity,
                                               sizeof(WuBuPrefetchChunk));
    if (queue->slots == NULL) {
        return WUBU_SYS_ERR_NOMEM;
    }
    return WUBU_SYS_OK;
}

void wubu_sys_prefetch_free(WuBuPrefetchQueue *queue)
{
    if (queue == NULL) {
        return;
    }
    if (queue->slots != NULL) {
        for (size_t i = 0; i < queue->cfg.capacity; i++) {
            free(queue->slots[i].data);
        }
    }
    free(queue->slots);
    memset(queue, 0, sizeof(*queue));
}

int wubu_sys_prefetch_push(WuBuPrefetchQueue *queue,
                           const void *data, size_t size)
{
    if (queue == NULL || data == NULL || size == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (queue->count >= queue->cfg.capacity ||
        size > queue->cfg.byte_budget - queue->used_bytes) {
        queue->backpressure_events++;
        return WUBU_SYS_ERR_BACKPRESSURE;
    }
    void *copy = malloc(size);
    if (copy == NULL) {
        return WUBU_SYS_ERR_NOMEM;
    }
    memcpy(copy, data, size);
    size_t tail = (queue->head + queue->count) % queue->cfg.capacity;
    queue->slots[tail].data = copy;
    queue->slots[tail].size = size;
    queue->slots[tail].seq = queue->next_seq++;
    queue->count++;
    queue->used_bytes += size;
    return WUBU_SYS_OK;
}

int wubu_sys_prefetch_peek(const WuBuPrefetchQueue *queue,
                           void *dst, size_t dst_cap, size_t *out_size)
{
    if (queue == NULL || dst == NULL || out_size == NULL || queue->count == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    const WuBuPrefetchChunk *chunk = &queue->slots[queue->head];
    if (dst_cap < chunk->size) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    memcpy(dst, chunk->data, chunk->size);
    *out_size = chunk->size;
    return WUBU_SYS_OK;
}

int wubu_sys_prefetch_pop(WuBuPrefetchQueue *queue,
                          void *dst, size_t dst_cap, size_t *out_size)
{
    int rc = wubu_sys_prefetch_peek(queue, dst, dst_cap, out_size);
    if (rc != WUBU_SYS_OK) {
        return rc;
    }
    WuBuPrefetchChunk *chunk = &queue->slots[queue->head];
    queue->used_bytes -= chunk->size;
    free(chunk->data);
    memset(chunk, 0, sizeof(*chunk));
    queue->head = (queue->head + 1u) % queue->cfg.capacity;
    queue->count--;
    return WUBU_SYS_OK;
}

bool wubu_sys_prefetch_can_resume(const WuBuPrefetchQueue *queue)
{
    return queue != NULL && queue->used_bytes <= queue->cfg.low_watermark;
}

static uint32_t popcount64(uint64_t v)
{
    uint32_t count = 0u;
    while (v != 0u) {
        v &= v - 1u;
        count++;
    }
    return count;
}

void wubu_sys_contamination_default_cfg(WuBuContaminationCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->max_hamming_distance = 8u;
    cfg->reject_exact = true;
}

int wubu_sys_fingerprint_rgb(const uint8_t *rgb, uint32_t width,
                              uint32_t height, uint32_t bytes_per_pixel,
                              WuBuMediaFingerprint *out)
{
    if (rgb == NULL || out == NULL || width == 0u || height == 0u ||
        bytes_per_pixel < 3u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t total_bytes = (size_t)width * height * bytes_per_pixel;
    memset(out, 0, sizeof(*out));
    out->modality = 1u;
    out->exact_hash = wubu_sys_hash_bytes(rgb, total_bytes,
                                          1469598103934665603ULL);

    double cells[64];
    for (uint32_t by = 0; by < 8u; by++) {
        uint32_t y0 = (uint32_t)(((uint64_t)by * height) / 8u);
        uint32_t y1 = (uint32_t)(((uint64_t)(by + 1u) * height) / 8u);
        if (y1 <= y0) {
            y1 = y0 + 1u;
        }
        if (y1 > height) {
            y1 = height;
        }
        if (y0 >= height) {
            y0 = height - 1u;
        }
        for (uint32_t bx = 0; bx < 8u; bx++) {
            uint32_t x0 = (uint32_t)(((uint64_t)bx * width) / 8u);
            uint32_t x1 = (uint32_t)(((uint64_t)(bx + 1u) * width) / 8u);
            if (x1 <= x0) {
                x1 = x0 + 1u;
            }
            if (x1 > width) {
                x1 = width;
            }
            if (x0 >= width) {
                x0 = width - 1u;
            }
            double sum = 0.0;
            uint64_t n = 0u;
            for (uint32_t y = y0; y < y1; y++) {
                for (uint32_t x = x0; x < x1; x++) {
                    size_t idx = ((size_t)y * width + x) * bytes_per_pixel;
                    sum += 0.299 * rgb[idx + 0u] + 0.587 * rgb[idx + 1u] +
                           0.114 * rgb[idx + 2u];
                    n++;
                }
            }
            cells[by * 8u + bx] = n > 0u ? sum / (double)n : 0.0;
        }
    }
    double mean = 0.0;
    for (size_t i = 0; i < 64u; i++) {
        mean += cells[i];
    }
    mean /= 64.0;
    uint64_t hash = 0u;
    for (size_t i = 0; i < 64u; i++) {
        if (cells[i] >= mean) {
            hash |= (uint64_t)1u << i;
        }
    }
    out->perceptual_hash = hash;
    return WUBU_SYS_OK;
}

int wubu_sys_fingerprint_audio(const double *pcm, uint32_t n_samples,
                                uint32_t sample_rate,
                                WuBuMediaFingerprint *out)
{
    if (pcm == NULL || out == NULL || n_samples == 0u || sample_rate == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t pcm_bytes = (size_t)n_samples * sizeof(double);
    memset(out, 0, sizeof(*out));
    out->modality = 2u;
    out->exact_hash = wubu_sys_hash_bytes(pcm, pcm_bytes,
                                          1469598103934665603ULL);
    double energy[64];
    for (uint32_t block = 0; block < 64u; block++) {
        uint32_t start = (uint32_t)(((uint64_t)block * n_samples) / 64u);
        uint32_t end = (uint32_t)(((uint64_t)(block + 1u) * n_samples) / 64u);
        if (end <= start) {
            end = start + 1u;
        }
        if (end > n_samples) {
            end = n_samples;
        }
        double sum = 0.0;
        uint32_t count = 0u;
        for (uint32_t i = start; i < end; i++) {
            sum += pcm[i] * pcm[i];
            count++;
        }
        energy[block] = count > 0u ? sum / (double)count : 0.0;
    }
    double mean = 0.0;
    for (size_t i = 0; i < 64u; i++) {
        mean += energy[i];
    }
    mean /= 64.0;
    uint64_t hash = 0u;
    for (size_t i = 0; i < 64u; i++) {
        if (energy[i] >= mean) {
            hash |= (uint64_t)1u << i;
        }
    }
    out->perceptual_hash = hash;
    out->acoustic_hash = hash;
    return WUBU_SYS_OK;
}

int wubu_sys_contamination_check(const WuBuMediaFingerprint *train,
                                  size_t n_train,
                                  const WuBuMediaFingerprint *val,
                                  size_t n_val,
                                  const WuBuContaminationCfg *cfg,
                                  WuBuContaminationReport *out)
{
    if (train == NULL || val == NULL || cfg == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    memset(out, 0, sizeof(*out));
    out->worst_hamming = UINT32_MAX;
    for (size_t i = 0; i < n_train; i++) {
        for (size_t j = 0; j < n_val; j++) {
            if (train[i].modality != val[j].modality) {
                continue;
            }
            if (cfg->reject_exact && train[i].exact_hash == val[j].exact_hash) {
                out->exact_matches++;
                out->contaminated = true;
            }
            uint64_t ta = train[i].modality == 2u
                              ? train[i].acoustic_hash
                              : train[i].perceptual_hash;
            uint64_t va = val[j].modality == 2u
                              ? val[j].acoustic_hash
                              : val[j].perceptual_hash;
            uint32_t dist = popcount64(ta ^ va);
            if (dist < out->worst_hamming) {
                out->worst_hamming = dist;
            }
            if (dist <= cfg->max_hamming_distance) {
                out->near_matches++;
                out->contaminated = true;
            }
        }
    }
    if (out->worst_hamming == UINT32_MAX) {
        out->worst_hamming = 64u;
    }
    return WUBU_SYS_OK;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-106/107/108 kernel shared infrastructure: runtime ISA dispatch,
 * finite/norm guards, NHWC layout conversion helpers, and bounded counters.
 * Every hot kernel keeps a scalar oracle and upgrades to AVX2 / AVX-512
 * behind a runtime CPU probe so results stay independent of -march.
 * ═══════════════════════════════════════════════════════════════════════════ */

enum {
    WUBU_SYS_K_PATCHIFY  = 0,
    WUBU_SYS_K_DEPTHWISE = 1,
    WUBU_SYS_K_TUBELET   = 2,
    WUBU_SYS_K_FFT       = 3,
    WUBU_SYS_K_SLOTS     = 4
};

typedef struct {
    uint64_t calls;
    uint64_t errors;
    uint64_t elements;
    uint64_t simd_calls;
} WuBuSysKernelCounters;

static WuBuSysKernelCounters g_sys_kernel_counters[WUBU_SYS_K_SLOTS];

/* Named deterministic saturation band + scale floor (no manifold constants). */
static const float kWuBuSysKernelClamp = 1.0e30f;
static const float kWuBuSysKernelEps   = 1.0e-12f;
static const double kWuBuSysFftClamp   = 1.0e100;

static int sys_isa_level(void)
{
    static int cached = 0;
    int level = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (level != 0) {
        return level;
    }
    level = 1;
#if WUBU_SYS_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        level = 3;
    } else if (__builtin_cpu_supports("avx2")) {
        level = 2;
    }
#endif
    __atomic_store_n(&cached, level, __ATOMIC_RELAXED);
    return level;
}

static void sys_counter_record(uint32_t slot, uint64_t elements,
                               uint64_t errors, bool simd)
{
    if (slot >= WUBU_SYS_K_SLOTS) {
        return;
    }
    __atomic_fetch_add(&g_sys_kernel_counters[slot].calls, 1u,
                       __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_sys_kernel_counters[slot].elements, elements,
                       __ATOMIC_RELAXED);
    if (errors != 0u) {
        __atomic_fetch_add(&g_sys_kernel_counters[slot].errors, errors,
                           __ATOMIC_RELAXED);
    }
    if (simd) {
        __atomic_fetch_add(&g_sys_kernel_counters[slot].simd_calls, 1u,
                           __ATOMIC_RELAXED);
    }
}

static void sys_counter_reject(uint32_t slot)
{
    sys_counter_record(slot, 0u, 1u, false);
}

void wubu_sys_kernel_counters_reset(void)
{
    for (uint32_t s = 0u; s < WUBU_SYS_K_SLOTS; s++) {
        __atomic_store_n(&g_sys_kernel_counters[s].calls, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&g_sys_kernel_counters[s].errors, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&g_sys_kernel_counters[s].elements, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&g_sys_kernel_counters[s].simd_calls, 0u, __ATOMIC_RELAXED);
    }
}

int wubu_sys_kernel_counters_snapshot(uint64_t *out, size_t n)
{
    if (out == NULL || n < (size_t)WUBU_SYS_K_SLOTS * 4u) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    for (uint32_t s = 0u; s < WUBU_SYS_K_SLOTS; s++) {
        out[(size_t)s * 4u + 0u] =
            __atomic_load_n(&g_sys_kernel_counters[s].calls, __ATOMIC_RELAXED);
        out[(size_t)s * 4u + 1u] =
            __atomic_load_n(&g_sys_kernel_counters[s].errors, __ATOMIC_RELAXED);
        out[(size_t)s * 4u + 2u] =
            __atomic_load_n(&g_sys_kernel_counters[s].elements, __ATOMIC_RELAXED);
        out[(size_t)s * 4u + 3u] =
            __atomic_load_n(&g_sys_kernel_counters[s].simd_calls, __ATOMIC_RELAXED);
    }
    return WUBU_SYS_OK;
}

static float sys_f32_finite(float v)
{
    if (v != v) {
        return 0.0f;
    }
    if (v > kWuBuSysKernelClamp) {
        return kWuBuSysKernelClamp;
    }
    if (v < -kWuBuSysKernelClamp) {
        return -kWuBuSysKernelClamp;
    }
    return v;
}

static double sys_f64_finite(double v)
{
    if (v != v) {
        return 0.0;
    }
    if (v > kWuBuSysFftClamp) {
        return kWuBuSysFftClamp;
    }
    if (v < -kWuBuSysFftClamp) {
        return -kWuBuSysFftClamp;
    }
    return v;
}

/* ── NHWC ↔ NCHW layout conversion helpers (batched, blocked) ─────────── */

static int sys_layout_check(uint32_t channels, uint32_t height, uint32_t width,
                            size_t *out_elems)
{
    if (channels == 0u || height == 0u || width == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t plane = 0u;
    size_t total = 0u;
    if (!checked_mul_size((size_t)height, (size_t)width, &plane) ||
        !checked_mul_size(plane, (size_t)channels, &total) ||
        total > SIZE_MAX / sizeof(float)) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    *out_elems = total;
    return WUBU_SYS_OK;
}

int wubu_sys_nhwc_to_nchw_f32(const float *in, uint32_t channels,
                              uint32_t height, uint32_t width, float *out)
{
    size_t total = 0u;
    int stat = sys_layout_check(channels, height, width, &total);
    if (stat != WUBU_SYS_OK) {
        return stat;
    }
    if (in == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    const size_t plane = (size_t)height * (size_t)width;
    for (uint32_t c0 = 0u; c0 < channels; c0 += 16u) {
        uint32_t c1 = c0 + 16u < channels ? c0 + 16u : channels;
        for (uint32_t c = c0; c < c1; c++) {
            float *dst = out + (size_t)c * plane;
            for (size_t p = 0u; p < plane; p++) {
                dst[p] = sys_f32_finite(in[p * channels + c]);
            }
        }
    }
    return WUBU_SYS_OK;
}

int wubu_sys_nchw_to_nhwc_f32(const float *in, uint32_t channels,
                              uint32_t height, uint32_t width, float *out)
{
    size_t total = 0u;
    int stat = sys_layout_check(channels, height, width, &total);
    if (stat != WUBU_SYS_OK) {
        return stat;
    }
    if (in == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    const size_t plane = (size_t)height * (size_t)width;
    for (uint32_t c0 = 0u; c0 < channels; c0 += 16u) {
        uint32_t c1 = c0 + 16u < channels ? c0 + 16u : channels;
        for (size_t p = 0u; p < plane; p++) {
            for (uint32_t c = c0; c < c1; c++) {
                out[p * channels + c] = sys_f32_finite(in[(size_t)c * plane + p]);
            }
        }
    }
    return WUBU_SYS_OK;
}

int wubu_sys_nhwc_to_nchw_u8(const uint8_t *in, uint32_t channels,
                             uint32_t height, uint32_t width, uint8_t *out)
{
    size_t total = 0u;
    int stat = sys_layout_check(channels, height, width, &total);
    if (stat != WUBU_SYS_OK) {
        return stat;
    }
    if (in == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    const size_t plane = (size_t)height * (size_t)width;
    for (uint32_t c0 = 0u; c0 < channels; c0 += 16u) {
        uint32_t c1 = c0 + 16u < channels ? c0 + 16u : channels;
        for (uint32_t c = c0; c < c1; c++) {
            uint8_t *dst = out + (size_t)c * plane;
            for (size_t p = 0u; p < plane; p++) {
                dst[p] = in[p * channels + c];
            }
        }
    }
    return WUBU_SYS_OK;
}

int wubu_sys_nchw_to_nhwc_u8(const uint8_t *in, uint32_t channels,
                             uint32_t height, uint32_t width, uint8_t *out)
{
    size_t total = 0u;
    int stat = sys_layout_check(channels, height, width, &total);
    if (stat != WUBU_SYS_OK) {
        return stat;
    }
    if (in == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    const size_t plane = (size_t)height * (size_t)width;
    for (uint32_t c0 = 0u; c0 < channels; c0 += 16u) {
        uint32_t c1 = c0 + 16u < channels ? c0 + 16u : channels;
        for (size_t p = 0u; p < plane; p++) {
            for (uint32_t c = c0; c < c1; c++) {
                out[p * channels + c] = in[(size_t)c * plane + p];
            }
        }
    }
    return WUBU_SYS_OK;
}

/* ── OMNI-106 patchify (SIMD row-conversion + NHWC native output) ─────── */

static void sys_patchify_scalar(const uint8_t *rgb, uint32_t width,
                                uint32_t ph, uint32_t pw, uint32_t ps,
                                float inv, float *out)
{
    const size_t row_len = (size_t)ps * 3u;
    const size_t patch_dim = row_len * ps;
    const size_t src_stride = (size_t)width * 3u;
    for (uint32_t py = 0u; py < ph; py++) {
        for (uint32_t y = 0u; y < ps; y++) {
            const uint8_t *src_row = rgb + (size_t)(py * ps + y) * src_stride;
            size_t out_base = (size_t)py * pw * patch_dim +
                              (size_t)y * row_len;
            for (uint32_t px = 0u; px < pw; px++) {
                const uint8_t *src = src_row + (size_t)px * row_len;
                float *dst = out + out_base + (size_t)px * patch_dim;
                for (size_t i = 0u; i < row_len; i++) {
                    dst[i] = (float)src[i] * inv;
                }
            }
        }
    }
}

#if WUBU_SYS_X86
static WUBU_SYS_TARGET_AVX2 void sys_patchify_avx2(
    const uint8_t *rgb, uint32_t width, uint32_t ph, uint32_t pw, uint32_t ps,
    float inv, float *out)
{
    const __m256 vscale = _mm256_set1_ps(inv);
    const __m128 vscale4 = _mm256_castps256_ps128(vscale);
    const size_t row_len = (size_t)ps * 3u;
    const size_t patch_dim = row_len * ps;
    const size_t src_stride = (size_t)width * 3u;
    for (uint32_t py = 0u; py < ph; py++) {
        for (uint32_t y = 0u; y < ps; y++) {
            const uint8_t *src_row = rgb + (size_t)(py * ps + y) * src_stride;
            size_t out_base = (size_t)py * pw * patch_dim +
                              (size_t)y * row_len;
            for (uint32_t px = 0u; px < pw; px++) {
                const uint8_t *src = src_row + (size_t)px * row_len;
                float *dst = out + out_base + (size_t)px * patch_dim;
                size_t i = 0u;
                for (; i + 8u <= row_len; i += 8u) {
                    __m128i bytes = _mm_loadl_epi64(
                        (const __m128i *)(const void *)(src + i));
                    __m256 ivals = _mm256_cvtepi32_ps(
                        _mm256_cvtepu8_epi32(bytes));
                    _mm256_storeu_ps(dst + i, _mm256_mul_ps(ivals, vscale));
                }
                if (i + 4u <= row_len) {
                    int raw = 0;
                    memcpy(&raw, src + i, sizeof(raw));
                    __m128i bytes = _mm_cvtsi32_si128(raw);
                    __m128 ivals = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(bytes));
                    _mm_storeu_ps(dst + i, _mm_mul_ps(ivals, vscale4));
                    i += 4u;
                }
                for (; i < row_len; i++) {
                    dst[i] = (float)src[i] * inv;
                }
            }
        }
    }
}

static WUBU_SYS_TARGET_AVX512 void sys_patchify_avx512(
    const uint8_t *rgb, uint32_t width, uint32_t ph, uint32_t pw, uint32_t ps,
    float inv, float *out)
{
    const __m512 vscale = _mm512_set1_ps(inv);
    const __m128 vscale4 = _mm_set1_ps(inv);
    const size_t row_len = (size_t)ps * 3u;
    const size_t patch_dim = row_len * ps;
    const size_t src_stride = (size_t)width * 3u;
    for (uint32_t py = 0u; py < ph; py++) {
        for (uint32_t y = 0u; y < ps; y++) {
            const uint8_t *src_row = rgb + (size_t)(py * ps + y) * src_stride;
            size_t out_base = (size_t)py * pw * patch_dim +
                              (size_t)y * row_len;
            for (uint32_t px = 0u; px < pw; px++) {
                const uint8_t *src = src_row + (size_t)px * row_len;
                float *dst = out + out_base + (size_t)px * patch_dim;
                size_t i = 0u;
                for (; i + 16u <= row_len; i += 16u) {
                    __m128i bytes = _mm_loadu_si128(
                        (const __m128i *)(const void *)(src + i));
                    __m512 ivals = _mm512_cvtepi32_ps(
                        _mm512_cvtepu8_epi32(bytes));
                    _mm512_storeu_ps(dst + i, _mm512_mul_ps(ivals, vscale));
                }
                if (i + 4u <= row_len) {
                    int raw = 0;
                    memcpy(&raw, src + i, sizeof(raw));
                    __m128i bytes = _mm_cvtsi32_si128(raw);
                    __m128 ivals = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(bytes));
                    _mm_storeu_ps(dst + i, _mm_mul_ps(ivals, vscale4));
                    i += 4u;
                }
                for (; i < row_len; i++) {
                    dst[i] = (float)src[i] * inv;
                }
            }
        }
    }
}
#endif

int wubu_sys_kernel_patchify_rgb(const uint8_t *rgb, uint32_t height,
                                  uint32_t width,
                                  const WuBuPatchKernelCfg *cfg,
                                  float *patches_out, size_t patch_cap,
                                  uint32_t *n_patches_out)
{
    if (rgb == NULL || cfg == NULL || patches_out == NULL ||
        n_patches_out == NULL || cfg->patch_size == 0u ||
        height == 0u || width == 0u ||
        height % cfg->patch_size != 0u || width % cfg->patch_size != 0u ||
        !isfinite(cfg->normalize_scale) ||
        cfg->normalize_scale < kWuBuSysKernelEps) {
        sys_counter_reject(WUBU_SYS_K_PATCHIFY);
        return WUBU_SYS_ERR_INVALID;
    }
    uint32_t ph = height / cfg->patch_size;
    uint32_t pw = width / cfg->patch_size;
    size_t n_patches = 0u;
    size_t patch_dim = 0u;
    if (!checked_mul_size(ph, pw, &n_patches) || n_patches > (size_t)UINT32_MAX ||
        !checked_mul_size(cfg->patch_size, cfg->patch_size, &patch_dim) ||
        !checked_mul_size(patch_dim, 3u, &patch_dim)) {
        sys_counter_reject(WUBU_SYS_K_PATCHIFY);
        return WUBU_SYS_ERR_BOUNDS;
    }
    size_t needed = 0u;
    if (!checked_mul_size(n_patches, patch_dim, &needed) || needed > patch_cap) {
        sys_counter_reject(WUBU_SYS_K_PATCHIFY);
        return WUBU_SYS_ERR_BOUNDS;
    }
    float inv = 1.0f / cfg->normalize_scale;
    if (!(inv > 0.0f) || !isfinite(inv)) {
        sys_counter_reject(WUBU_SYS_K_PATCHIFY);
        return WUBU_SYS_ERR_INVALID;
    }
    const int isa = sys_isa_level();
#if WUBU_SYS_X86
    if (isa >= 3) {
        sys_patchify_avx512(rgb, width, ph, pw, cfg->patch_size, inv,
                            patches_out);
    } else if (isa >= 2) {
        sys_patchify_avx2(rgb, width, ph, pw, cfg->patch_size, inv,
                          patches_out);
    } else
#endif
    {
        sys_patchify_scalar(rgb, width, ph, pw, cfg->patch_size, inv,
                            patches_out);
    }
    *n_patches_out = (uint32_t)n_patches;
    sys_counter_record(WUBU_SYS_K_PATCHIFY, (uint64_t)needed, 0u, isa >= 2);
    return WUBU_SYS_OK;
}

/* ── Compact int8 patchify variant with per-row scales (edge deployment) ─ */

int wubu_sys_kernel_patchify_rgb_q8(const uint8_t *rgb, uint32_t height,
                                     uint32_t width,
                                     const WuBuPatchKernelCfg *cfg,
                                     int8_t *patches_q8, float *row_scales,
                                     size_t patch_cap,
                                     uint32_t *n_patches_out)
{
    if (rgb == NULL || cfg == NULL || patches_q8 == NULL ||
        row_scales == NULL || n_patches_out == NULL ||
        cfg->patch_size == 0u || height == 0u || width == 0u ||
        height % cfg->patch_size != 0u || width % cfg->patch_size != 0u ||
        !isfinite(cfg->normalize_scale) ||
        cfg->normalize_scale < kWuBuSysKernelEps) {
        sys_counter_reject(WUBU_SYS_K_PATCHIFY);
        return WUBU_SYS_ERR_INVALID;
    }
    uint32_t ph = height / cfg->patch_size;
    uint32_t pw = width / cfg->patch_size;
    size_t n_patches = 0u;
    size_t patch_dim = 0u;
    size_t needed = 0u;
    if (!checked_mul_size(ph, pw, &n_patches) ||
        n_patches > (size_t)UINT32_MAX ||
        !checked_mul_size(cfg->patch_size, cfg->patch_size, &patch_dim) ||
        !checked_mul_size(patch_dim, 3u, &patch_dim) ||
        !checked_mul_size(n_patches, patch_dim, &needed)) {
        sys_counter_reject(WUBU_SYS_K_PATCHIFY);
        return WUBU_SYS_ERR_BOUNDS;
    }
    if (needed > patch_cap) {
        sys_counter_reject(WUBU_SYS_K_PATCHIFY);
        return WUBU_SYS_ERR_BOUNDS;
    }
    const size_t row_len = (size_t)cfg->patch_size * 3u;
    const size_t src_stride = (size_t)width * 3u;
    const float inv = 1.0f / cfg->normalize_scale;
    size_t row_idx = 0u;
    for (uint32_t py = 0u; py < ph; py++) {
        for (uint32_t px = 0u; px < pw; px++) {
            for (uint32_t y = 0u; y < cfg->patch_size; y++) {
                const uint8_t *src = rgb +
                    ((size_t)(py * cfg->patch_size + y) * src_stride +
                     (size_t)px * row_len);
                int8_t *dst = patches_q8 + row_idx * row_len;
                float vmax = 0.0f;
                for (size_t i = 0u; i < row_len; i++) {
                    float v = (float)src[i] * inv;
                    float a = fabsf(v);
                    if (a > vmax) {
                        vmax = a;
                    }
                }
                float scale = vmax > 0.0f ? vmax / 127.0f : 1.0f;
                row_scales[row_idx] = scale;
                float inv_scale = 1.0f / scale;
                for (size_t i = 0u; i < row_len; i++) {
                    long q = lroundf(((float)src[i] * inv) * inv_scale);
                    if (q < -127) {
                        q = -127;
                    }
                    if (q > 127) {
                        q = 127;
                    }
                    dst[i] = (int8_t)q;
                }
                row_idx++;
            }
        }
    }
    *n_patches_out = (uint32_t)n_patches;
    sys_counter_record(WUBU_SYS_K_PATCHIFY, (uint64_t)needed, 0u, false);
    return WUBU_SYS_OK;
}

int wubu_sys_kernel_patchify_dequant_q8(const int8_t *patches_q8,
                                        const float *row_scales,
                                        uint32_t height, uint32_t width,
                                        uint32_t patch_size, float *out)
{
    if (patches_q8 == NULL || row_scales == NULL || out == NULL ||
        height == 0u || width == 0u || patch_size == 0u ||
        height % patch_size != 0u || width % patch_size != 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    uint32_t ph = height / patch_size;
    uint32_t pw = width / patch_size;
    size_t row_len = (size_t)patch_size * 3u;
    size_t n_rows = 0u;
    if (!checked_mul_size(ph, pw, &n_rows) ||
        !checked_mul_size(n_rows, patch_size, &n_rows)) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    for (size_t r = 0u; r < n_rows; r++) {
        float scale = row_scales[r];
        if (!isfinite(scale)) {
            return WUBU_SYS_ERR_INVALID;
        }
        for (size_t i = 0u; i < row_len; i++) {
            out[r * row_len + i] = (float)patches_q8[r * row_len + i] * scale;
        }
    }
    return WUBU_SYS_OK;
}

int wubu_sys_kernel_unpatchify_rgb(const float *patches, uint32_t height,
                                    uint32_t width,
                                    const WuBuPatchKernelCfg *cfg,
                                    uint8_t *rgb_out)
{
    if (patches == NULL || cfg == NULL || rgb_out == NULL ||
        cfg->patch_size == 0u || !(cfg->normalize_scale > 0.0f) ||
        height == 0u || width == 0u ||
        height % cfg->patch_size != 0u || width % cfg->patch_size != 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    uint32_t ph = height / cfg->patch_size;
    uint32_t pw = width / cfg->patch_size;
    size_t idx = 0u;
    for (uint32_t py = 0; py < ph; py++) {
        for (uint32_t px = 0; px < pw; px++) {
            for (uint32_t y = 0; y < cfg->patch_size; y++) {
                for (uint32_t x = 0; x < cfg->patch_size; x++) {
                    size_t dst = ((size_t)(py * cfg->patch_size + y) * width +
                                  (px * cfg->patch_size + x)) * 3u;
                    for (uint32_t c = 0; c < 3u; c++) {
                        float v = patches[idx++] * cfg->normalize_scale;
                        long q = lround((double)v);
                        if (q < 0) {
                            q = 0;
                        }
                        if (q > 255) {
                            q = 255;
                        }
                        rgb_out[dst + c] = (uint8_t)q;
                    }
                }
            }
        }
    }
    return WUBU_SYS_OK;
}

int wubu_sys_kernel_pixel_unshuffle_rgb(const uint8_t *in, uint32_t height,
                                         uint32_t width, uint32_t factor,
                                         uint8_t *out)
{
    if (in == NULL || out == NULL || height == 0u || width == 0u ||
        factor == 0u || height % factor != 0u || width % factor != 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    uint32_t oh = height / factor;
    uint32_t ow = width / factor;
    size_t factor_sq = 0u;
    size_t block_channels = 0u;
    if (!checked_mul_size(factor, factor, &factor_sq) ||
        !checked_mul_size(factor_sq, 3u, &block_channels)) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    for (uint32_t oy = 0; oy < oh; oy++) {
        for (uint32_t ox = 0; ox < ow; ox++) {
            size_t dst_base = ((size_t)oy * ow + ox) * block_channels;
            for (uint32_t dy = 0; dy < factor; dy++) {
                for (uint32_t dx = 0; dx < factor; dx++) {
                    size_t src = ((size_t)(oy * factor + dy) * width +
                                  (ox * factor + dx)) * 3u;
                    size_t dst = dst_base + (size_t)(dy * factor + dx) * 3u;
                    out[dst + 0u] = in[src + 0u];
                    out[dst + 1u] = in[src + 1u];
                    out[dst + 2u] = in[src + 2u];
                }
            }
        }
    }
    return WUBU_SYS_OK;
}

/* Transpose channel-major depthwise weights into [k*k][channels] once per
 * call so the inner SIMD loop streams contiguous channel blocks. */
static void sys_dw_pack_weights(const float *weights, uint32_t k,
                                uint32_t channels, float *wpack)
{
    const uint32_t kk = k * k;
    for (uint32_t c = 0u; c < channels; c++) {
        for (uint32_t t = 0u; t < kk; t++) {
            wpack[(size_t)t * channels + c] =
                weights[(size_t)c * kk + t];
        }
    }
}

static void sys_dw_row_scalar(const float *in, uint32_t height, uint32_t width,
                              uint32_t channels, const float *wpack, uint32_t k,
                              uint32_t stride, uint32_t padding, uint32_t oy,
                              uint32_t out_w, float *out)
{
    for (uint32_t ox = 0u; ox < out_w; ox++) {
        float *dst = out + (size_t)ox * channels;
        for (uint32_t c = 0u; c < channels; c++) {
            float acc = 0.0f;
            for (uint32_t ky = 0u; ky < k; ky++) {
                int64_t iy = (int64_t)oy * (int64_t)stride + (int64_t)ky -
                             (int64_t)padding;
                if (iy < 0 || iy >= (int64_t)height) {
                    continue;
                }
                const float *in_row = in + (size_t)iy * width * channels;
                const float *wrow = wpack + (size_t)ky * k * channels;
                for (uint32_t kx = 0u; kx < k; kx++) {
                    int64_t ix = (int64_t)ox * (int64_t)stride +
                                 (int64_t)kx - (int64_t)padding;
                    if (ix < 0 || ix >= (int64_t)width) {
                        continue;
                    }
                    acc += in_row[(size_t)ix * channels + c] *
                           wrow[(size_t)kx * channels + c];
                }
            }
            dst[c] = sys_f32_finite(acc);
        }
    }
}

#if WUBU_SYS_X86
static WUBU_SYS_TARGET_AVX2 void sys_dw_row_avx2(
    const float *in, uint32_t height, uint32_t width, uint32_t channels,
    const float *wpack, uint32_t k, uint32_t stride, uint32_t padding,
    uint32_t oy, uint32_t out_w, float *out)
{
    const __m256 lo = _mm256_set1_ps(-kWuBuSysKernelClamp);
    const __m256 hi = _mm256_set1_ps(kWuBuSysKernelClamp);
    const __m256 zero = _mm256_setzero_ps();
    for (uint32_t ox = 0u; ox < out_w; ox++) {
        float *dst = out + (size_t)ox * channels;
        uint32_t c0 = 0u;
        for (; c0 + 8u <= channels; c0 += 8u) {
            __m256 acc = zero;
            for (uint32_t ky = 0u; ky < k; ky++) {
                int64_t iy = (int64_t)oy * (int64_t)stride + (int64_t)ky -
                             (int64_t)padding;
                if (iy < 0 || iy >= (int64_t)height) {
                    continue;
                }
                const float *in_row = in + (size_t)iy * width * channels;
                const float *wrow = wpack + (size_t)ky * k * channels;
                for (uint32_t kx = 0u; kx < k; kx++) {
                    int64_t ix = (int64_t)ox * (int64_t)stride +
                                 (int64_t)kx - (int64_t)padding;
                    if (ix < 0 || ix >= (int64_t)width) {
                        continue;
                    }
                    __m256 v = _mm256_loadu_ps(in_row + (size_t)ix * channels + c0);
                    __m256 w = _mm256_loadu_ps(wrow + (size_t)kx * channels + c0);
                    acc = _mm256_fmadd_ps(v, w, acc);
                }
            }
            __m256 ord = _mm256_cmp_ps(acc, acc, _CMP_ORD_Q);
            acc = _mm256_blendv_ps(zero, acc, ord);
            acc = _mm256_max_ps(acc, lo);
            acc = _mm256_min_ps(acc, hi);
            _mm256_storeu_ps(dst + c0, acc);
        }
        for (; c0 < channels; c0++) {
            float acc = 0.0f;
            for (uint32_t ky = 0u; ky < k; ky++) {
                int64_t iy = (int64_t)oy * (int64_t)stride + (int64_t)ky -
                             (int64_t)padding;
                if (iy < 0 || iy >= (int64_t)height) {
                    continue;
                }
                const float *in_row = in + (size_t)iy * width * channels;
                const float *wrow = wpack + (size_t)ky * k * channels;
                for (uint32_t kx = 0u; kx < k; kx++) {
                    int64_t ix = (int64_t)ox * (int64_t)stride +
                                 (int64_t)kx - (int64_t)padding;
                    if (ix < 0 || ix >= (int64_t)width) {
                        continue;
                    }
                    acc += in_row[(size_t)ix * channels + c0] *
                           wrow[(size_t)kx * channels + c0];
                }
            }
            dst[c0] = sys_f32_finite(acc);
        }
    }
}
#endif

int wubu_sys_kernel_depthwise_conv2d(const float *in, uint32_t height,
                                      uint32_t width, uint32_t channels,
                                      const float *weights,
                                      const WuBuDepthwiseConvCfg *cfg,
                                      float *out)
{
    if (in == NULL || weights == NULL || cfg == NULL || out == NULL ||
        height == 0u || width == 0u || channels == 0u ||
        cfg->kernel_size == 0u || cfg->stride == 0u) {
        sys_counter_reject(WUBU_SYS_K_DEPTHWISE);
        return WUBU_SYS_ERR_INVALID;
    }
    uint64_t padded_h = (uint64_t)height + 2u * (uint64_t)cfg->padding;
    uint64_t padded_w = (uint64_t)width + 2u * (uint64_t)cfg->padding;
    if (padded_h < cfg->kernel_size || padded_w < cfg->kernel_size) {
        sys_counter_reject(WUBU_SYS_K_DEPTHWISE);
        return WUBU_SYS_ERR_BOUNDS;
    }
    uint64_t out_h64 = (padded_h - cfg->kernel_size) / cfg->stride + 1u;
    uint64_t out_w64 = (padded_w - cfg->kernel_size) / cfg->stride + 1u;
    if (out_h64 == 0u || out_w64 == 0u ||
        out_h64 > (uint64_t)UINT32_MAX || out_w64 > (uint64_t)UINT32_MAX) {
        sys_counter_reject(WUBU_SYS_K_DEPTHWISE);
        return WUBU_SYS_ERR_BOUNDS;
    }
    size_t kk = 0u;
    size_t w_elems = 0u;
    size_t in_elems = 0u;
    size_t out_elems = 0u;
    if (!checked_mul_size(cfg->kernel_size, cfg->kernel_size, &kk) ||
        !checked_mul_size(kk, channels, &w_elems) ||
        !checked_mul_size((size_t)height, (size_t)width, &in_elems) ||
        !checked_mul_size(in_elems, channels, &in_elems) ||
        !checked_mul_size((size_t)out_h64, (size_t)out_w64, &out_elems) ||
        !checked_mul_size(out_elems, channels, &out_elems) ||
        w_elems > SIZE_MAX / sizeof(float) ||
        in_elems > SIZE_MAX / sizeof(float) ||
        out_elems > SIZE_MAX / sizeof(float)) {
        sys_counter_reject(WUBU_SYS_K_DEPTHWISE);
        return WUBU_SYS_ERR_BOUNDS;
    }
    uint32_t out_h = (uint32_t)out_h64;
    uint32_t out_w = (uint32_t)out_w64;
    uint32_t k = cfg->kernel_size;

    float wstack[256];
    float *wpack = w_elems <= 256u
                       ? wstack
                       : (float *)malloc(w_elems * sizeof(float));
    if (wpack == NULL) {
        sys_counter_reject(WUBU_SYS_K_DEPTHWISE);
        return WUBU_SYS_ERR_NOMEM;
    }
    sys_dw_pack_weights(weights, k, channels, wpack);

    const int isa = sys_isa_level();
    for (uint32_t oy = 0u; oy < out_h; oy++) {
        float *out_row = out + (size_t)oy * out_w * channels;
#if WUBU_SYS_X86
        if (isa >= 2) {
            sys_dw_row_avx2(in, height, width, channels, wpack, k,
                            cfg->stride, cfg->padding, oy, out_w, out_row);
            continue;
        }
#endif
        sys_dw_row_scalar(in, height, width, channels, wpack, k,
                          cfg->stride, cfg->padding, oy, out_w, out_row);
    }
    if (wpack != wstack) {
        free(wpack);
    }
    sys_counter_record(WUBU_SYS_K_DEPTHWISE, (uint64_t)out_elems, 0u, isa >= 2);
    return WUBU_SYS_OK;
}

int wubu_sys_fft_radix2(double *re, double *im, size_t n, bool inverse)
{
    if (re == NULL || im == NULL || n == 0u || (n & (n - 1u)) != 0u) {
        sys_counter_reject(WUBU_SYS_K_FFT);
        return WUBU_SYS_ERR_INVALID;
    }
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(re[i]) || !isfinite(im[i])) {
            sys_counter_reject(WUBU_SYS_K_FFT);
            return WUBU_SYS_ERR_INVALID;
        }
    }
    for (size_t i = 1u, j = 0u; i < n; i++) {
        size_t bit = n >> 1;
        for (; (j & bit) != 0u; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            double ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    for (size_t len = 2u; len <= n; len <<= 1) {
        double angle = 2.0 * kWuBuPi / (double)len * (inverse ? 1.0 : -1.0);
        double wlen_re = cos(angle);
        double wlen_im = sin(angle);
        for (size_t i = 0; i < n; i += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (size_t j = 0; j < len / 2u; j++) {
                size_t u = i + j;
                size_t v = u + len / 2u;
                double vr = re[v] * w_re - im[v] * w_im;
                double vi = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        if (len == n) {
            break;
        }
    }
    if (inverse) {
        double inv_n = 1.0 / (double)n;
        for (size_t i = 0u; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
    for (size_t i = 0u; i < n; i++) {
        re[i] = sys_f64_finite(re[i]);
        im[i] = sys_f64_finite(im[i]);
    }
    sys_counter_record(WUBU_SYS_K_FFT, (uint64_t)n, 0u, false);
    return WUBU_SYS_OK;
}

void wubu_sys_hann_window(double *window, size_t n)
{
    if (window == NULL || n == 0u) {
        return;
    }
    if (n == 1u) {
        window[0] = 1.0;
        return;
    }
    for (size_t i = 0; i < n; i++) {
        window[i] = 0.5 * (1.0 - cos(2.0 * kWuBuPi * (double)i /
                                    (double)(n - 1u)));
    }
}

static void bilinear_sample(const double *plane, uint32_t in_w, uint32_t in_h,
                            double x, double y, double *out)
{
    if (x < 0.0) {
        x = 0.0;
    }
    if (y < 0.0) {
        y = 0.0;
    }
    if (x > (double)(in_w - 1u)) {
        x = (double)(in_w - 1u);
    }
    if (y > (double)(in_h - 1u)) {
        y = (double)(in_h - 1u);
    }
    uint32_t x0 = (uint32_t)floor(x);
    uint32_t y0 = (uint32_t)floor(y);
    uint32_t x1 = x0 + 1u < in_w ? x0 + 1u : x0;
    uint32_t y1 = y0 + 1u < in_h ? y0 + 1u : y0;
    double fx = x - (double)x0;
    double fy = y - (double)y0;
    double v00 = plane[(size_t)y0 * in_w + x0];
    double v10 = plane[(size_t)y0 * in_w + x1];
    double v01 = plane[(size_t)y1 * in_w + x0];
    double v11 = plane[(size_t)y1 * in_w + x1];
    double top = v00 * (1.0 - fx) + v10 * fx;
    double bottom = v01 * (1.0 - fx) + v11 * fx;
    *out = top * (1.0 - fy) + bottom * fy;
}

int wubu_sys_complex_resize(const double *mag, const double *sin_phase,
                             const double *cos_phase, uint32_t in_width,
                             uint32_t in_height, uint32_t out_width,
                             uint32_t out_height, double *out_mag,
                             double *out_sin, double *out_cos)
{
    if (mag == NULL || sin_phase == NULL || cos_phase == NULL ||
        out_mag == NULL || out_sin == NULL || out_cos == NULL ||
        in_width == 0u || in_height == 0u || out_width == 0u ||
        out_height == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    for (uint32_t oy = 0; oy < out_height; oy++) {
        double sy = ((double)oy + 0.5) * (double)in_height /
                        (double)out_height - 0.5;
        for (uint32_t ox = 0; ox < out_width; ox++) {
            double sx = ((double)ox + 0.5) * (double)in_width /
                            (double)out_width - 0.5;
            size_t dst = (size_t)oy * out_width + ox;
            bilinear_sample(mag, in_width, in_height, sx, sy, &out_mag[dst]);
            bilinear_sample(sin_phase, in_width, in_height, sx, sy,
                            &out_sin[dst]);
            bilinear_sample(cos_phase, in_width, in_height, sx, sy,
                            &out_cos[dst]);
        }
    }
    return WUBU_SYS_OK;
}

uint64_t wubu_sys_frame_sad_u8(const uint8_t *a, const uint8_t *b,
                                size_t n_bytes)
{
    if (a == NULL || b == NULL) {
        return 0u;
    }
    uint64_t sad = 0u;
    for (size_t i = 0; i < n_bytes; i++) {
        sad += a[i] >= b[i] ? (uint64_t)(a[i] - b[i])
                            : (uint64_t)(b[i] - a[i]);
    }
    return sad;
}

static void sys_tubelet_scalar(const float *video, uint32_t ti, uint32_t ty,
                               uint32_t tx, uint32_t tube_t, uint32_t tube_h,
                               uint32_t tube_w, uint32_t channels,
                               uint32_t width, size_t frame_stride,
                               float inv_denom, float *dst)
{
    for (uint32_t c = 0u; c < channels; c++) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < tube_t; t++) {
            size_t fbase = (size_t)(ti * tube_t + t) * frame_stride;
            for (uint32_t y = 0u; y < tube_h; y++) {
                size_t row = fbase +
                             (size_t)(ty * tube_h + y) * width * channels;
                for (uint32_t x = 0u; x < tube_w; x++) {
                    acc += video[row + (size_t)(tx * tube_w + x) * channels + c];
                }
            }
        }
        dst[c] = sys_f32_finite(acc * inv_denom);
    }
}

#if WUBU_SYS_X86
static WUBU_SYS_TARGET_AVX2 void sys_tubelet_avx2(
    const float *video, uint32_t ti, uint32_t ty, uint32_t tx,
    uint32_t tube_t, uint32_t tube_h, uint32_t tube_w, uint32_t channels,
    uint32_t width, size_t frame_stride, float inv_denom, float *dst)
{
    const __m256 vden = _mm256_set1_ps(inv_denom);
    const __m256 lo = _mm256_set1_ps(-kWuBuSysKernelClamp);
    const __m256 hi = _mm256_set1_ps(kWuBuSysKernelClamp);
    const __m256 zero = _mm256_setzero_ps();
    uint32_t c0 = 0u;
    for (; c0 + 8u <= channels; c0 += 8u) {
        __m256 acc = zero;
        for (uint32_t t = 0u; t < tube_t; t++) {
            size_t fbase = (size_t)(ti * tube_t + t) * frame_stride;
            for (uint32_t y = 0u; y < tube_h; y++) {
                size_t row = fbase +
                             (size_t)(ty * tube_h + y) * width * channels;
                for (uint32_t x = 0u; x < tube_w; x++) {
                    acc = _mm256_add_ps(
                        acc, _mm256_loadu_ps(video + row +
                                             (size_t)(tx * tube_w + x) *
                                                 channels + c0));
                }
            }
        }
        acc = _mm256_mul_ps(acc, vden);
        __m256 ord = _mm256_cmp_ps(acc, acc, _CMP_ORD_Q);
        acc = _mm256_blendv_ps(zero, acc, ord);
        acc = _mm256_max_ps(acc, lo);
        acc = _mm256_min_ps(acc, hi);
        _mm256_storeu_ps(dst + c0, acc);
    }
    for (; c0 < channels; c0++) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < tube_t; t++) {
            size_t fbase = (size_t)(ti * tube_t + t) * frame_stride;
            for (uint32_t y = 0u; y < tube_h; y++) {
                size_t row = fbase +
                             (size_t)(ty * tube_h + y) * width * channels;
                for (uint32_t x = 0u; x < tube_w; x++) {
                    acc += video[row + (size_t)(tx * tube_w + x) * channels + c0];
                }
            }
        }
        dst[c0] = sys_f32_finite(acc * inv_denom);
    }
}
#endif

int wubu_sys_tubelet_project_f32(const float *video, uint32_t n_frames,
                                  uint32_t height, uint32_t width,
                                  uint32_t channels, uint32_t tube_t,
                                  uint32_t tube_h, uint32_t tube_w,
                                  float *out_features,
                                  uint32_t *n_tubelets_out)
{
    if (video == NULL || out_features == NULL || n_tubelets_out == NULL ||
        n_frames == 0u || height == 0u || width == 0u || channels == 0u ||
        tube_t == 0u || tube_h == 0u || tube_w == 0u ||
        n_frames < tube_t || height < tube_h || width < tube_w) {
        sys_counter_reject(WUBU_SYS_K_TUBELET);
        return WUBU_SYS_ERR_INVALID;
    }
    size_t frame_stride = 0u;
    size_t total = 0u;
    if (!checked_mul_size((size_t)height, (size_t)width, &frame_stride) ||
        !checked_mul_size(frame_stride, (size_t)channels, &frame_stride) ||
        !checked_mul_size((size_t)n_frames, frame_stride, &total) ||
        total > SIZE_MAX / sizeof(float)) {
        sys_counter_reject(WUBU_SYS_K_TUBELET);
        return WUBU_SYS_ERR_BOUNDS;
    }
    uint32_t nt = n_frames / tube_t;
    uint32_t ny = height / tube_h;
    uint32_t nx = width / tube_w;
    if ((uint64_t)nt * ny > UINT32_MAX / nx) {
        sys_counter_reject(WUBU_SYS_K_TUBELET);
        return WUBU_SYS_ERR_BOUNDS;
    }
    uint32_t n_tubelets = nt * ny * nx;
    if ((uint64_t)n_tubelets * channels > (uint64_t)SIZE_MAX / sizeof(float)) {
        sys_counter_reject(WUBU_SYS_K_TUBELET);
        return WUBU_SYS_ERR_BOUNDS;
    }
    uint64_t denom = (uint64_t)tube_t * tube_h * tube_w;
    float inv_denom = (float)(1.0 / (double)denom);
    const int isa = sys_isa_level();
    for (uint32_t ti = 0u; ti < nt; ti++) {
        for (uint32_t ty = 0u; ty < ny; ty++) {
            for (uint32_t tx = 0u; tx < nx; tx++) {
                float *dst = out_features +
                             (((size_t)ti * ny + ty) * nx + tx) * channels;
#if WUBU_SYS_X86
                if (isa >= 2) {
                    sys_tubelet_avx2(video, ti, ty, tx, tube_t, tube_h,
                                     tube_w, channels, width, frame_stride,
                                     inv_denom, dst);
                    continue;
                }
#endif
                sys_tubelet_scalar(video, ti, ty, tx, tube_t, tube_h, tube_w,
                                   channels, width, frame_stride, inv_denom,
                                   dst);
            }
        }
    }
    *n_tubelets_out = n_tubelets;
    sys_counter_record(WUBU_SYS_K_TUBELET,
                       (uint64_t)n_tubelets * channels, 0u, isa >= 2);
    return WUBU_SYS_OK;
}

/* ── CRC-protected self-describing kernel config checkpoint ───────────── */

size_t wubu_sys_kernel_state_encode(const WuBuPatchKernelCfg *pcfg,
                                    const WuBuDepthwiseConvCfg *dcfg,
                                    uint8_t *buf, size_t buf_cap)
{
    if (pcfg == NULL || dcfg == NULL || buf == NULL || buf_cap < 32u) {
        return 0u;
    }
    uint32_t scale_bits = 0u;
    memcpy(&scale_bits, &pcfg->normalize_scale, sizeof(scale_bits));
    buf[0] = 'W';
    buf[1] = 'K';
    buf[2] = 'C';
    buf[3] = 'P';
    put_u32le(buf + 4u, 1u);
    put_u32le(buf + 8u, pcfg->patch_size);
    put_u32le(buf + 12u, scale_bits);
    put_u32le(buf + 16u, dcfg->kernel_size);
    put_u32le(buf + 20u, dcfg->stride);
    put_u32le(buf + 24u, dcfg->padding);
    uint64_t h = wubu_sys_hash_bytes(buf, 28u, 1469598103934665603ULL);
    put_u32le(buf + 28u, (uint32_t)(h ^ (h >> 32)));
    return 32u;
}

int wubu_sys_kernel_state_decode(const uint8_t *buf, size_t len,
                                 WuBuPatchKernelCfg *pcfg,
                                 WuBuDepthwiseConvCfg *dcfg)
{
    if (buf == NULL || pcfg == NULL || dcfg == NULL || len < 32u) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (buf[0] != 'W' || buf[1] != 'K' || buf[2] != 'C' || buf[3] != 'P') {
        return WUBU_SYS_ERR_CORRUPT;
    }
    uint64_t h = wubu_sys_hash_bytes(buf, 28u, 1469598103934665603ULL);
    if (get_u32le(buf + 28u) != (uint32_t)(h ^ (h >> 32))) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    if (get_u32le(buf + 4u) != 1u) {
        return WUBU_SYS_ERR_UNSUPPORTED;
    }
    WuBuPatchKernelCfg pc;
    WuBuDepthwiseConvCfg dc;
    pc.patch_size = get_u32le(buf + 8u);
    uint32_t scale_bits = get_u32le(buf + 12u);
    memcpy(&pc.normalize_scale, &scale_bits, sizeof(pc.normalize_scale));
    dc.kernel_size = get_u32le(buf + 16u);
    dc.stride = get_u32le(buf + 20u);
    dc.padding = get_u32le(buf + 24u);
    if (pc.patch_size == 0u || !isfinite(pc.normalize_scale) ||
        pc.normalize_scale < kWuBuSysKernelEps || dc.kernel_size == 0u ||
        dc.stride == 0u) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    *pcfg = pc;
    *dcfg = dc;
    return WUBU_SYS_OK;
}

int wubu_sys_swarm_schedule(const WuBuSwarmCfg *cfg,
                            const WuBuSwarmTask *tasks, size_t n_tasks,
                            const WuBuSwarmWorker *workers, size_t n_workers,
                            WuBuTaskAssignment *assignments,
                            size_t assignment_cap, uint64_t *makespan_out)
{
    if (cfg == NULL || tasks == NULL || workers == NULL ||
        assignments == NULL || makespan_out == NULL || n_tasks == 0u ||
        n_workers == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (assignment_cap < n_tasks) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    uint32_t n_decode = 0u;
    uint32_t n_compute = 0u;
    for (size_t i = 0; i < n_workers; i++) {
        if (workers[i].role == WUBU_SWARM_ROLE_DECODE) {
            n_decode++;
        } else if (workers[i].role == WUBU_SWARM_ROLE_COMPUTE) {
            n_compute++;
        }
    }
    if (n_decode < cfg->min_decode_workers ||
        n_compute < cfg->min_compute_workers) {
        return WUBU_SYS_ERR_INVALID;
    }

    uint64_t *ready = (uint64_t *)malloc(n_workers * sizeof(uint64_t));
    if (ready == NULL) {
        return WUBU_SYS_ERR_NOMEM;
    }
    for (size_t i = 0; i < n_workers; i++) {
        ready[i] = workers[i].ready_at;
    }
    uint64_t makespan = 0u;
    for (size_t t = 0; t < n_tasks; t++) {
        size_t best = SIZE_MAX;
        uint64_t best_ready = UINT64_MAX;
        for (size_t w = 0; w < n_workers; w++) {
            bool eligible = tasks[t].role == WUBU_SWARM_ROLE_STREAM
                                ? true
                                : workers[w].role == tasks[t].role;
            if (eligible && ready[w] < best_ready) {
                best_ready = ready[w];
                best = w;
            }
        }
        if (best == SIZE_MAX) {
            free(ready);
            return WUBU_SYS_ERR_INVALID;
        }
        uint64_t cost = tasks[t].token_cost > 0u ? tasks[t].token_cost : 1u;
        if (UINT64_MAX - ready[best] < cost) {
            free(ready);
            return WUBU_SYS_ERR_BOUNDS;
        }
        assignments[t].task_id = tasks[t].task_id;
        assignments[t].worker_id = workers[best].worker_id;
        assignments[t].start_time = ready[best];
        assignments[t].end_time = ready[best] + cost;
        ready[best] = assignments[t].end_time;
        if (ready[best] > makespan) {
            makespan = ready[best];
        }
    }
    free(ready);
    *makespan_out = makespan;
    return WUBU_SYS_OK;
}

void wubu_sys_fused_manifold_default_cfg(WuBuFusedManifoldCfg *cfg,
                                         uint32_t head_dim)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->curvature = 1.0;
    cfg->tangent_beta = 1.0;
    cfg->theta_base = 10000.0;
    cfg->scale_t = 1.0;
    cfg->scale_y = 1.0;
    cfg->scale_x = 1.0;
    uint32_t total_pairs = head_dim / 2u;
    cfg->pairs_t = total_pairs / 4u;
    cfg->pairs_y = total_pairs / 4u;
    cfg->pairs_x = total_pairs - cfg->pairs_t - cfg->pairs_y;
}

int wubu_sys_tmrope_apply(const WuBuFusedManifoldCfg *cfg,
                          int32_t t, int32_t y, int32_t x,
                          uint32_t head_dim, const double *in,
                          double *out)
{
    if (cfg == NULL || in == NULL || out == NULL || head_dim < 2u ||
        (head_dim & 1u) != 0u || !(cfg->theta_base > 1.0) ||
        cfg->pairs_t + cfg->pairs_y + cfg->pairs_x != head_dim / 2u) {
        return WUBU_SYS_ERR_INVALID;
    }
    int32_t coords[3] = {t, y, x};
    double scales[3] = {cfg->scale_t, cfg->scale_y, cfg->scale_x};
    uint32_t counts[3] = {cfg->pairs_t, cfg->pairs_y, cfg->pairs_x};
    uint32_t pair_start = 0u;
    for (uint32_t axis = 0; axis < 3u; axis++) {
        for (uint32_t p = 0; p < counts[axis]; p++) {
            uint32_t pair = pair_start + p;
            double freq = pow(cfg->theta_base,
                              (double)(2u * p) / (double)head_dim);
            double angle = (double)coords[axis] * scales[axis] / freq;
            double c = cos(angle);
            double s = sin(angle);
            double a = in[2u * pair];
            double b = in[2u * pair + 1u];
            out[2u * pair] = a * c - b * s;
            out[2u * pair + 1u] = a * s + b * c;
        }
        pair_start += counts[axis];
    }
    return WUBU_SYS_OK;
}

int wubu_sys_poincare_exp_zero(double curvature,
                                const double *tangent, uint32_t dim,
                                double *out)
{
    if (tangent == NULL || out == NULL || dim == 0u || !(curvature > 0.0) ||
        !isfinite(curvature)) {
        return WUBU_SYS_ERR_INVALID;
    }
    double norm_sq = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        norm_sq += tangent[i] * tangent[i];
    }
    double x = sqrt(curvature * norm_sq);
    double factor = x > 1e-12 ? tanh(x) / x : 1.0;
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = factor * tangent[i];
    }
    return WUBU_SYS_OK;
}

int wubu_sys_fused_tmrope_exp_zero(const WuBuFusedManifoldCfg *cfg,
                                    int32_t t, int32_t y, int32_t x,
                                    uint32_t head_dim, const double *in,
                                    double *out)
{
    if (cfg == NULL || in == NULL || out == NULL || head_dim == 0u ||
        !(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) {
        return WUBU_SYS_ERR_INVALID;
    }
    double *rotated = (double *)malloc((size_t)head_dim * sizeof(double));
    if (rotated == NULL) {
        return WUBU_SYS_ERR_NOMEM;
    }
    int rc = wubu_sys_tmrope_apply(cfg, t, y, x, head_dim, in, rotated);
    if (rc != WUBU_SYS_OK) {
        free(rotated);
        return rc;
    }
    double norm_sq = 0.0;
    for (uint32_t i = 0; i < head_dim; i++) {
        rotated[i] *= cfg->tangent_beta;
        norm_sq += rotated[i] * rotated[i];
    }
    double scale = sqrt(cfg->curvature * norm_sq);
    double factor = scale > 1e-12 ? tanh(scale) / scale : 1.0;
    for (uint32_t i = 0; i < head_dim; i++) {
        out[i] = factor * rotated[i];
    }
    free(rotated);
    return WUBU_SYS_OK;
}

int wubu_sys_sparse_backward(const WuBuGradModule *modules, size_t n_modules,
                             const double *grad_output, double *grad_input,
                             double *const *grad_weights,
                             bool stop_at_frozen,
                             WuBuSparseBackwardStats *stats)
{
    if (modules == NULL || grad_output == NULL || grad_input == NULL ||
        grad_weights == NULL || stats == NULL || n_modules == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    memset(stats, 0, sizeof(*stats));
    stats->modules_total = n_modules;
    size_t max_dim = 0u;
    for (size_t i = 0; i < n_modules; i++) {
        if (modules[i].in_dim == 0u || modules[i].out_dim == 0u ||
            modules[i].weight == NULL) {
            return WUBU_SYS_ERR_INVALID;
        }
        if (modules[i].in_dim > max_dim) {
            max_dim = modules[i].in_dim;
        }
        if (modules[i].out_dim > max_dim) {
            max_dim = modules[i].out_dim;
        }
    }
    double *cur = (double *)malloc(max_dim * sizeof(double));
    double *next = (double *)malloc(max_dim * sizeof(double));
    if (cur == NULL || next == NULL) {
        free(cur);
        free(next);
        return WUBU_SYS_ERR_NOMEM;
    }
    size_t current_dim = modules[n_modules - 1u].out_dim;
    memcpy(cur, grad_output, current_dim * sizeof(double));

    for (size_t idx = n_modules; idx-- > 0u;) {
        const WuBuGradModule *m = &modules[idx];
        if (current_dim != m->out_dim) {
            free(cur);
            free(next);
            return WUBU_SYS_ERR_INVALID;
        }
        for (uint32_t j = 0; j < m->in_dim; j++) {
            double sum = 0.0;
            for (uint32_t o = 0; o < m->out_dim; o++) {
                sum += m->weight[(size_t)o * m->in_dim + j] * cur[o];
            }
            next[j] = sum;
        }
        if (m->requires_grad) {
            if (grad_weights[idx] == NULL || m->input == NULL) {
                free(cur);
                free(next);
                return WUBU_SYS_ERR_INVALID;
            }
            for (uint32_t o = 0; o < m->out_dim; o++) {
                for (uint32_t j = 0; j < m->in_dim; j++) {
                    grad_weights[idx][(size_t)o * m->in_dim + j] =
                        cur[o] * m->input[j];
                }
            }
            stats->modules_trained++;
            stats->grad_vectors_written++;
        } else {
            stats->modules_frozen_skipped++;
            if (stop_at_frozen) {
                memcpy(grad_input, next, (size_t)m->in_dim * sizeof(double));
                stats->early_exit = true;
                double norm_sq = 0.0;
                for (uint32_t j = 0; j < m->in_dim; j++) {
                    norm_sq += next[j] * next[j];
                }
                stats->grad_norm = sqrt(norm_sq);
                free(cur);
                free(next);
                return WUBU_SYS_OK;
            }
        }
        double *tmp = cur;
        cur = next;
        next = tmp;
        current_dim = m->in_dim;
    }
    memcpy(grad_input, cur, current_dim * sizeof(double));
    double norm_sq = 0.0;
    for (size_t i = 0; i < current_dim; i++) {
        norm_sq += cur[i] * cur[i];
    }
    stats->grad_norm = sqrt(norm_sq);
    free(cur);
    free(next);
    return WUBU_SYS_OK;
}

int wubu_sys_stream_state_init(WuBuStreamState *st, uint32_t dim,
                               uint32_t keyframe_count,
                               uint32_t audio_tail_len)
{
    if (st == NULL || dim == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    memset(st, 0, sizeof(*st));
    st->dim = dim;
    st->keyframe_count = keyframe_count;
    st->audio_tail_len = audio_tail_len;
    st->state = (double *)calloc(dim, sizeof(double));
    if (st->state == NULL) {
        return WUBU_SYS_ERR_NOMEM;
    }
    if (keyframe_count > 0u) {
        size_t n = 0u;
        if (!checked_mul_size(keyframe_count, dim, &n)) {
            wubu_sys_stream_state_free(st);
            return WUBU_SYS_ERR_BOUNDS;
        }
        st->keyframes = (double *)calloc(n, sizeof(double));
        if (st->keyframes == NULL) {
            wubu_sys_stream_state_free(st);
            return WUBU_SYS_ERR_NOMEM;
        }
    }
    if (audio_tail_len > 0u) {
        st->audio_tail = (double *)calloc(audio_tail_len, sizeof(double));
        if (st->audio_tail == NULL) {
            wubu_sys_stream_state_free(st);
            return WUBU_SYS_ERR_NOMEM;
        }
    }
    return WUBU_SYS_OK;
}

void wubu_sys_stream_state_free(WuBuStreamState *st)
{
    if (st == NULL) {
        return;
    }
    free(st->state);
    free(st->keyframes);
    free(st->audio_tail);
    memset(st, 0, sizeof(*st));
}

int wubu_sys_stream_state_encode(const WuBuStreamState *st,
                                 uint8_t *buf, size_t buf_cap,
                                 size_t *written)
{
    if (st == NULL || buf == NULL || st->dim == 0u ||
        st->state == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t state_count = st->dim;
    size_t keyframe_count = 0u;
    if (!checked_mul_size(st->keyframe_count, st->dim, &keyframe_count)) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    size_t payload_values = state_count + keyframe_count +
                            st->audio_tail_len;
    size_t payload_bytes = 0u;
    if (!checked_mul_size(payload_values, sizeof(double), &payload_bytes) ||
        payload_bytes > SIZE_MAX - 32u) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    size_t total = 32u + payload_bytes;
    if (buf_cap < total) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    buf[0] = 'W';
    buf[1] = 'S';
    buf[2] = 'N';
    buf[3] = 'P';
    put_u32le(buf + 4u, st->dim);
    put_u32le(buf + 8u, st->keyframe_count);
    put_u32le(buf + 12u, st->audio_tail_len);
    put_u64le(buf + 16u, st->step);
    uint8_t *cursor = buf + 32u;
    memcpy(cursor, st->state, state_count * sizeof(double));
    cursor += state_count * sizeof(double);
    if (keyframe_count > 0u) {
        if (st->keyframes == NULL) {
            return WUBU_SYS_ERR_INVALID;
        }
        memcpy(cursor, st->keyframes, keyframe_count * sizeof(double));
        cursor += keyframe_count * sizeof(double);
    }
    if (st->audio_tail_len > 0u) {
        if (st->audio_tail == NULL) {
            return WUBU_SYS_ERR_INVALID;
        }
        memcpy(cursor, st->audio_tail,
               (size_t)st->audio_tail_len * sizeof(double));
    }
    uint64_t h = wubu_sys_hash_bytes(buf, 24u, 1469598103934665603ULL);
    h = hash_update(h, buf + 32u, payload_bytes);
    put_u64le(buf + 24u, h);
    if (written != NULL) {
        *written = total;
    }
    return WUBU_SYS_OK;
}

int wubu_sys_stream_state_decode(const uint8_t *buf, size_t len,
                                 WuBuStreamState *out)
{
    if (buf == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (len < 32u || buf[0] != 'W' || buf[1] != 'S' ||
        buf[2] != 'N' || buf[3] != 'P') {
        return WUBU_SYS_ERR_CORRUPT;
    }
    uint32_t dim = get_u32le(buf + 4u);
    uint32_t kf = get_u32le(buf + 8u);
    uint32_t tail = get_u32le(buf + 12u);
    uint64_t step = get_u64le(buf + 16u);
    if (dim == 0u) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    size_t state_count = dim;
    size_t keyframe_count = 0u;
    if (!checked_mul_size(kf, dim, &keyframe_count)) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    size_t payload_values = state_count + keyframe_count + tail;
    size_t payload_bytes = 0u;
    if (!checked_mul_size(payload_values, sizeof(double), &payload_bytes) ||
        payload_bytes > SIZE_MAX - 32u) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    size_t total = 32u + payload_bytes;
    if (len < total) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    uint64_t h = wubu_sys_hash_bytes(buf, 24u, 1469598103934665603ULL);
    h = hash_update(h, buf + 32u, payload_bytes);
    if (get_u64le(buf + 24u) != h) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    WuBuStreamState tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.dim = dim;
    tmp.keyframe_count = kf;
    tmp.audio_tail_len = tail;
    tmp.step = step;
    tmp.state = (double *)malloc(state_count * sizeof(double));
    if (tmp.state == NULL) {
        return WUBU_SYS_ERR_NOMEM;
    }
    if (keyframe_count > 0u) {
        tmp.keyframes = (double *)malloc(keyframe_count * sizeof(double));
        if (tmp.keyframes == NULL) {
            wubu_sys_stream_state_free(&tmp);
            return WUBU_SYS_ERR_NOMEM;
        }
    }
    if (tail > 0u) {
        tmp.audio_tail = (double *)malloc((size_t)tail * sizeof(double));
        if (tmp.audio_tail == NULL) {
            wubu_sys_stream_state_free(&tmp);
            return WUBU_SYS_ERR_NOMEM;
        }
    }
    const uint8_t *cursor = buf + 32u;
    memcpy(tmp.state, cursor, state_count * sizeof(double));
    cursor += state_count * sizeof(double);
    if (keyframe_count > 0u) {
        memcpy(tmp.keyframes, cursor, keyframe_count * sizeof(double));
        cursor += keyframe_count * sizeof(double);
    }
    if (tail > 0u) {
        memcpy(tmp.audio_tail, cursor, (size_t)tail * sizeof(double));
    }
    *out = tmp;
    return WUBU_SYS_OK;
}

static WuBuOffloadDispatchFn gOffloadHook = NULL;
static void *gOffloadHookContext = NULL;

void wubu_sys_offload_default_cfg(WuBuOffloadCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->requested = WUBU_SYS_BACKEND_CPU;
    cfg->min_elements = 4096u;
    cfg->allow_cpu_fallback = true;
}

void wubu_sys_offload_reset_hook(void)
{
    gOffloadHook = NULL;
    gOffloadHookContext = NULL;
}

int wubu_sys_offload_set_hook(WuBuOffloadDispatchFn fn, void *context)
{
    gOffloadHook = fn;
    gOffloadHookContext = context;
    return WUBU_SYS_OK;
}

int wubu_sys_offload_select(const WuBuOffloadCfg *cfg, size_t elements,
                            WuBuOffloadDecision *decision)
{
    if (cfg == NULL || decision == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    memset(decision, 0, sizeof(*decision));
    if (cfg->requested == WUBU_SYS_BACKEND_CPU) {
        decision->selected = WUBU_SYS_BACKEND_CPU;
        decision->reason = "cpu requested";
        return WUBU_SYS_OK;
    }
    if (cfg->requested != WUBU_SYS_BACKEND_VULKAN) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (elements < cfg->min_elements) {
        if (!cfg->allow_cpu_fallback) {
            return WUBU_SYS_ERR_UNSUPPORTED;
        }
        decision->selected = WUBU_SYS_BACKEND_CPU;
        decision->fallback_used = true;
        decision->reason = "below offload threshold";
        return WUBU_SYS_OK;
    }
    if (gOffloadHook == NULL) {
        if (!cfg->allow_cpu_fallback) {
            return WUBU_SYS_ERR_UNSUPPORTED;
        }
        decision->selected = WUBU_SYS_BACKEND_CPU;
        decision->fallback_used = true;
        decision->reason = "vulkan hook unavailable";
        return WUBU_SYS_OK;
    }
    decision->selected = WUBU_SYS_BACKEND_VULKAN;
    decision->offloaded = true;
    decision->reason = "vulkan hook ready";
    return WUBU_SYS_OK;
}

int wubu_sys_offload_run(const WuBuOffloadCfg *cfg, uint32_t op,
                         size_t elements, const double *in, double *out,
                         WuBuOffloadDecision *decision)
{
    if (in == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    WuBuOffloadDecision local;
    WuBuOffloadDecision *dec = decision != NULL ? decision : &local;
    int rc = wubu_sys_offload_select(cfg, elements, dec);
    if (rc != WUBU_SYS_OK) {
        return rc;
    }
    if (dec->selected == WUBU_SYS_BACKEND_VULKAN && gOffloadHook != NULL) {
        int hook_rc = gOffloadHook(gOffloadHookContext, op, elements, in, out);
        if (hook_rc == 0) {
            dec->offloaded = true;
            return WUBU_SYS_OK;
        }
        if (cfg == NULL || !cfg->allow_cpu_fallback) {
            return hook_rc;
        }
        dec->selected = WUBU_SYS_BACKEND_CPU;
        dec->offloaded = false;
        dec->fallback_used = true;
        dec->reason = "vulkan dispatch failed; cpu fallback";
    }
    for (size_t i = 0; i < elements; i++) {
        out[i] = in[i];
    }
    dec->selected = WUBU_SYS_BACKEND_CPU;
    return WUBU_SYS_OK;
}

static const char *telemetry_name(WuBuTelemetryModality modality)
{
    switch (modality) {
    case WUBU_TELEM_TEXT:
        return "text";
    case WUBU_TELEM_IMAGE:
        return "image";
    case WUBU_TELEM_AUDIO:
        return "audio";
    case WUBU_TELEM_VIDEO:
        return "video";
    case WUBU_TELEM_ACTION:
        return "action";
    default:
        return "unknown";
    }
}

void wubu_sys_telemetry_init(WuBuTelemetry *telemetry)
{
    if (telemetry != NULL) {
        memset(telemetry, 0, sizeof(*telemetry));
    }
}

int wubu_sys_telemetry_add(WuBuTelemetry *telemetry,
                            WuBuTelemetryModality modality,
                            uint64_t tokens, double loss, double seconds,
                            double snr_db, double phase_coherence,
                            double curvature, double radius)
{
    if (telemetry == NULL || (unsigned)modality >= WUBU_TELEM_COUNT ||
        tokens == 0u || seconds < 0.0 || !isfinite(loss) || curvature < 0.0) {
        return WUBU_SYS_ERR_INVALID;
    }
    WuBuModalityMetrics *m = &telemetry->modality[modality];
    m->tokens += tokens;
    m->loss_sum += loss;
    m->seconds += seconds;
    m->snr_sum += snr_db;
    m->coherence_sum += phase_coherence;
    m->chi_sum += sqrt(curvature) * radius;
    m->samples++;
    return WUBU_SYS_OK;
}

int wubu_sys_telemetry_json(const WuBuTelemetry *telemetry,
                             char *buf, size_t buf_cap,
                             double *macro_loss_out,
                             double *mean_chi_out)
{
    if (telemetry == NULL || buf == NULL || buf_cap == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t off = 0u;
    int n = snprintf(buf, buf_cap, "{\"modalities\":{");
    if (n < 0 || (size_t)n >= buf_cap) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    off += (size_t)n;
    double macro_loss = 0.0;
    double chi_total = 0.0;
    uint64_t chi_samples = 0u;
    uint32_t active = 0u;
    bool first = true;
    for (uint32_t i = 0; i < (uint32_t)WUBU_TELEM_COUNT; i++) {
        const WuBuModalityMetrics *m = &telemetry->modality[i];
        if (m->tokens == 0u) {
            continue;
        }
        double loss = m->loss_sum / (double)m->tokens;
        double tps = m->seconds > 0.0 ? (double)m->tokens / m->seconds : 0.0;
        double snr = m->samples > 0u
                         ? m->snr_sum / (double)m->samples
                         : 0.0;
        double coherence = m->samples > 0u
                               ? m->coherence_sum / (double)m->samples
                               : 0.0;
        double chi = m->samples > 0u
                         ? m->chi_sum / (double)m->samples
                         : 0.0;
        macro_loss += loss;
        chi_total += m->chi_sum;
        chi_samples += m->samples;
        active++;
        n = snprintf(buf + off, buf_cap - off,
                     "%s\"%s\":{\"tokens\":%llu,\"loss\":%.6f,"
                     "\"tok_per_s\":%.3f,\"snr_db\":%.3f,"
                     "\"phase_coherence\":%.4f,\"operating_point\":%.6f}",
                     first ? "" : ",", telemetry_name((WuBuTelemetryModality)i),
                     (unsigned long long)m->tokens, loss, tps, snr,
                     coherence, chi);
        if (n < 0 || (size_t)n >= buf_cap - off) {
            return WUBU_SYS_ERR_BOUNDS;
        }
        off += (size_t)n;
        first = false;
    }
    if (active > 0u) {
        macro_loss /= (double)active;
    }
    double mean_chi = chi_samples > 0u
                          ? chi_total / (double)chi_samples
                          : 0.0;
    n = snprintf(buf + off, buf_cap - off,
                 "},\"macro_loss\":%.6f,\"mean_operating_point\":%.6f}",
                 macro_loss, mean_chi);
    if (n < 0 || (size_t)n >= buf_cap - off) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    if (macro_loss_out != NULL) {
        *macro_loss_out = macro_loss;
    }
    if (mean_chi_out != NULL) {
        *mean_chi_out = mean_chi;
    }
    return WUBU_SYS_OK;
}

static void media_probe_clear(WuBuMediaProbe *out, WuBuMediaKind kind)
{
    memset(out, 0, sizeof(*out));
    out->kind = kind;
}

int wubu_sys_media_probe_png(const uint8_t *buf, size_t len,
                             WuBuMediaProbe *out)
{
    if (buf == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    media_probe_clear(out, WUBU_MEDIA_PNG);
    static const uint8_t sig[8] = {0x89u, 0x50u, 0x4eu, 0x47u,
                                   0x0du, 0x0au, 0x1au, 0x0au};
    static const uint8_t iend[12] = {0u, 0u, 0u, 0u, 0x49u, 0x45u,
                                     0x4eu, 0x44u, 0xaeu, 0x42u,
                                     0x60u, 0x82u};
    if (len < 33u) {
        out->error_code = 1u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    bool signature_ok = memcmp(buf, sig, sizeof(sig)) == 0;
    bool ihdr_ok = get_u32be(buf + 8u) == 13u &&
                   memcmp(buf + 12u, "IHDR", 4u) == 0;
    bool iend_ok = len >= sizeof(iend) &&
                   memcmp(buf + len - sizeof(iend), iend, sizeof(iend)) == 0;
    out->width = get_u32be(buf + 16u);
    out->height = get_u32be(buf + 20u);
    uint8_t bit_depth = buf[24];
    uint8_t color_type = buf[25];
    static const uint8_t channel_map[7] = {1u, 0u, 3u, 1u, 2u, 0u, 4u};
    out->channels = color_type < 7u ? channel_map[color_type] : 0u;
    out->container_ok = signature_ok && ihdr_ok && iend_ok;
    out->dimensions_ok = out->width > 0u && out->height > 0u &&
                         out->channels > 0u &&
                         (bit_depth == 8u || bit_depth == 16u);
    if (!out->container_ok) {
        out->error_code = 1u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    if (!out->dimensions_ok) {
        out->error_code = 2u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    return WUBU_SYS_OK;
}

int wubu_sys_media_probe_wav(const uint8_t *buf, size_t len,
                             WuBuMediaProbe *out)
{
    if (buf == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    media_probe_clear(out, WUBU_MEDIA_WAV);
    if (len < 12u || memcmp(buf, "RIFF", 4u) != 0 ||
        memcmp(buf + 8u, "WAVE", 4u) != 0) {
        out->error_code = 1u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    bool found_fmt = false;
    bool found_data = false;
    uint16_t bits = 0u;
    size_t pos = 12u;
    while (pos + 8u <= len) {
        const uint8_t *id = buf + pos;
        uint32_t chunk_size = get_u32le(buf + pos + 4u);
        pos += 8u;
        if (chunk_size > len - pos) {
            out->error_code = 2u;
            return WUBU_SYS_ERR_CORRUPT;
        }
        if (memcmp(id, "fmt ", 4u) == 0 && chunk_size >= 16u) {
            uint16_t audio_format = get_u16le(buf + pos);
            out->channels = get_u16le(buf + pos + 2u);
            out->sample_rate = get_u32le(buf + pos + 4u);
            bits = get_u16le(buf + pos + 14u);
            found_fmt = audio_format == 1u;
        } else if (memcmp(id, "data", 4u) == 0) {
            out->payload_bytes = chunk_size;
            found_data = true;
        }
        pos += chunk_size;
        if ((chunk_size & 1u) != 0u) {
            if (pos >= len) {
                out->error_code = 2u;
                return WUBU_SYS_ERR_CORRUPT;
            }
            pos++;
        }
    }
    out->container_ok = found_fmt && found_data;
    out->dimensions_ok = out->channels > 0u && out->sample_rate > 0u &&
                         (bits == 8u || bits == 16u || bits == 24u ||
                          bits == 32u) &&
                         out->payload_bytes > 0u;
    if (!out->container_ok) {
        out->error_code = 3u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    if (!out->dimensions_ok) {
        out->error_code = 4u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    return WUBU_SYS_OK;
}

int wubu_sys_media_probe_zephyr_tile(const uint8_t *buf, size_t len,
                                     WuBuMediaProbe *out)
{
    if (buf == NULL || out == NULL) {
        return WUBU_SYS_ERR_INVALID;
    }
    media_probe_clear(out, WUBU_MEDIA_ZEPHYR_TILE);
    if (len < 16u || buf[0] != 'Z' || buf[1] != 'S') {
        out->error_code = 1u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    out->width = get_u32le(buf + 2u);
    out->height = get_u32le(buf + 6u);
    out->channels = get_u16le(buf + 10u);
    out->payload_bytes = get_u32le(buf + 12u);
    out->container_ok = (uint64_t)out->payload_bytes <=
                        (uint64_t)(len - 16u);
    uint64_t min_bytes = (uint64_t)out->width * out->height * out->channels;
    out->dimensions_ok = out->width > 0u && out->height > 0u &&
                         out->channels > 0u &&
                         (uint64_t)out->payload_bytes >= min_bytes;
    if (!out->container_ok) {
        out->error_code = 2u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    if (!out->dimensions_ok) {
        out->error_code = 3u;
        return WUBU_SYS_ERR_CORRUPT;
    }
    return WUBU_SYS_OK;
}

int wubu_sys_mmi_eval(const WuBuMmiProbe *probe, double min_gain,
                      WuBuMmiReport *out)
{
    if (probe == NULL || out == NULL || probe->full_n == 0u ||
        probe->text_n == 0u || probe->av_n == 0u ||
        probe->unimodal_n == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    memset(out, 0, sizeof(*out));
    out->full_accuracy = (double)probe->full_correct / (double)probe->full_n;
    double text_acc = (double)probe->text_correct / (double)probe->text_n;
    double av_acc = (double)probe->av_correct / (double)probe->av_n;
    double uni_acc = (double)probe->unimodal_correct /
                     (double)probe->unimodal_n;
    double best = text_acc;
    if (av_acc > best) {
        best = av_acc;
    }
    if (uni_acc > best) {
        best = uni_acc;
    }
    out->best_ablation_accuracy = best;
    out->mmi_gain = out->full_accuracy - best;
    out->fuses_simultaneous_modalities = out->mmi_gain >= min_gain;
    return WUBU_SYS_OK;
}

void wubu_sys_visual_metric_default_cfg(WuBuVisualMetricCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->max_value = 255.0;
    cfg->ssim_c1 = 6.5025;
    cfg->ssim_c2 = 58.5225;
    cfg->hist_bins = 32u;
}

double wubu_sys_psnr(const uint8_t *a, const uint8_t *b, size_t n_bytes,
                     double max_value)
{
    if (a == NULL || b == NULL || n_bytes == 0u || !(max_value > 0.0)) {
        return 0.0;
    }
    double mse = 0.0;
    for (size_t i = 0; i < n_bytes; i++) {
        double d = (double)a[i] - (double)b[i];
        mse += d * d;
    }
    mse /= (double)n_bytes;
    if (mse == 0.0) {
        return INFINITY;
    }
    return 10.0 * log10((max_value * max_value) / mse);
}

double wubu_sys_ssim_gray(const uint8_t *a, const uint8_t *b,
                          uint32_t width, uint32_t height,
                          const WuBuVisualMetricCfg *cfg)
{
    if (a == NULL || b == NULL || cfg == NULL || width == 0u ||
        height == 0u || !(cfg->ssim_c1 > 0.0) || !(cfg->ssim_c2 > 0.0)) {
        return 0.0;
    }
    uint32_t win_w = width < 8u ? width : 8u;
    uint32_t win_h = height < 8u ? height : 8u;
    uint32_t stride_x = win_w > 4u ? win_w / 2u : 1u;
    uint32_t stride_y = win_h > 4u ? win_h / 2u : 1u;
    double total = 0.0;
    size_t count = 0u;
    const double n = (double)win_w * (double)win_h;
    for (uint32_t wy = 0u; wy + win_h <= height; wy += stride_y) {
        for (uint32_t wx = 0u; wx + win_w <= width; wx += stride_x) {
            double mean_a = 0.0;
            double mean_b = 0.0;
            for (uint32_t y = 0u; y < win_h; y++) {
                const uint8_t *ra = a + (size_t)(wy + y) * width + wx;
                const uint8_t *rb = b + (size_t)(wy + y) * width + wx;
                for (uint32_t x = 0u; x < win_w; x++) {
                    mean_a += (double)ra[x];
                    mean_b += (double)rb[x];
                }
            }
            mean_a /= n;
            mean_b /= n;
            double var_a = 0.0;
            double var_b = 0.0;
            double cov = 0.0;
            for (uint32_t y = 0u; y < win_h; y++) {
                const uint8_t *ra = a + (size_t)(wy + y) * width + wx;
                const uint8_t *rb = b + (size_t)(wy + y) * width + wx;
                for (uint32_t x = 0u; x < win_w; x++) {
                    double da = (double)ra[x] - mean_a;
                    double db = (double)rb[x] - mean_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov += da * db;
                }
            }
            var_a /= n;
            var_b /= n;
            cov /= n;
            double numerator = (2.0 * mean_a * mean_b + cfg->ssim_c1) *
                               (2.0 * cov + cfg->ssim_c2);
            double denominator = (mean_a * mean_a + mean_b * mean_b +
                                  cfg->ssim_c1) *
                                 (var_a + var_b + cfg->ssim_c2);
            double s = denominator > 0.0 ? numerator / denominator : 1.0;
            if (s > 1.0) s = 1.0;
            if (s < -1.0) s = -1.0;
            total += s;
            count++;
        }
    }
    return count > 0u ? total / (double)count : 0.0;
}

double wubu_sys_chroma_hist_emd(const uint8_t *a, const uint8_t *b,
                                size_t n_pixels,
                                const WuBuVisualMetricCfg *cfg)
{
    if (a == NULL || b == NULL || cfg == NULL || n_pixels == 0u ||
        cfg->hist_bins == 0u || !(cfg->max_value > 0.0)) {
        return 0.0;
    }
    size_t bins = cfg->hist_bins;
    double *ha = (double *)calloc(bins * 3u, sizeof(double));
    double *hb = (double *)calloc(bins * 3u, sizeof(double));
    if (ha == NULL || hb == NULL) {
        free(ha);
        free(hb);
        return 0.0;
    }
    for (size_t i = 0; i < n_pixels; i++) {
        for (uint32_t c = 0; c < 3u; c++) {
            double va = (double)a[i * 3u + c] / cfg->max_value;
            double vb = (double)b[i * 3u + c] / cfg->max_value;
            size_t ia = (size_t)floor(va * (double)(bins - 1u) + 0.5);
            size_t ib = (size_t)floor(vb * (double)(bins - 1u) + 0.5);
            if (ia >= bins) {
                ia = bins - 1u;
            }
            if (ib >= bins) {
                ib = bins - 1u;
            }
            ha[c * bins + ia] += 1.0;
            hb[c * bins + ib] += 1.0;
        }
    }
    double emd = 0.0;
    for (uint32_t c = 0; c < 3u; c++) {
        double cdf_a = 0.0;
        double cdf_b = 0.0;
        for (size_t bin = 0; bin < bins; bin++) {
            cdf_a += ha[c * bins + bin] / (double)n_pixels;
            cdf_b += hb[c * bins + bin] / (double)n_pixels;
            emd += fabs(cdf_a - cdf_b);
        }
    }
    free(ha);
    free(hb);
    return emd / 3.0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-124: block-DCT image and video roundtrip codec
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_VISUAL_HEADER_BYTES 36u

static const uint8_t k_visual_magic[4] = {'W', 'V', 'C', 'D'};

static uint32_t vc_stream_hash(const uint8_t *buf, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        if (i >= 32u && i < 36u) {
            continue;
        }
        h ^= (uint32_t)buf[i];
        h *= 16777619u;
    }
    return h;
}

static void vc_dct_matrix(double *tab, uint32_t n)
{
    for (uint32_t k = 0; k < n; k++) {
        double scale = (k == 0u) ? sqrt(1.0 / (double)n)
                                 : sqrt(2.0 / (double)n);
        for (uint32_t x = 0; x < n; x++) {
            tab[k * n + x] =
                scale * cos(kWuBuPi * ((double)x + 0.5) * (double)k /
                            (double)n);
        }
    }
}

static void vc_dct_forward(const double *block, uint32_t n,
                           const double *tab, double *coeff)
{
    for (uint32_t v = 0; v < n; v++) {
        for (uint32_t u = 0; u < n; u++) {
            double sum = 0.0;
            for (uint32_t y = 0; y < n; y++) {
                double cy = tab[v * n + y];
                for (uint32_t x = 0; x < n; x++) {
                    sum += block[y * n + x] * cy * tab[u * n + x];
                }
            }
            coeff[v * n + u] = sum;
        }
    }
}

static void vc_dct_inverse(const double *coeff, uint32_t n,
                           const double *tab, double *block)
{
    for (uint32_t y = 0; y < n; y++) {
        for (uint32_t x = 0; x < n; x++) {
            double sum = 0.0;
            for (uint32_t v = 0; v < n; v++) {
                double cy = tab[v * n + y];
                for (uint32_t u = 0; u < n; u++) {
                    sum += coeff[v * n + u] * cy * tab[u * n + x];
                }
            }
            block[y * n + x] = sum;
        }
    }
}

/* Compact DCT coefficient coding: zigzag scan -> quantize -> zero-run +
 * adaptive Rice sign/magnitude into a fixed 31-byte block-channel budget. */
#define WUBU_VISUAL_BLOCK_BYTES 31u
#define WUBU_VISUAL_BLOCK_BITS  (WUBU_VISUAL_BLOCK_BYTES * 8u)

typedef struct {
    uint8_t *buf;
    uint32_t cap_bits;
    uint32_t bitpos;
} VcBitWriter;

typedef struct {
    const uint8_t *buf;
    uint32_t cap_bits;
    uint32_t bitpos;
} VcBitReader;

static void vc_bw_put(VcBitWriter *w, uint32_t value, uint32_t nbits)
{
    for (uint32_t i = 0u; i < nbits; i++) {
        if (w->bitpos >= w->cap_bits) return;
        uint32_t byte = w->bitpos >> 3u;
        uint32_t shift = w->bitpos & 7u;
        if ((value >> i) & 1u) w->buf[byte] |= (uint8_t)(1u << shift);
        w->bitpos++;
    }
}

static uint32_t vc_br_get(VcBitReader *r, uint32_t nbits)
{
    if (r->bitpos + nbits > r->cap_bits) {
        r->bitpos = r->cap_bits;
        return 0u;
    }
    uint32_t value = 0u;
    for (uint32_t i = 0u; i < nbits; i++) {
        uint32_t byte = r->bitpos >> 3u;
        uint32_t shift = r->bitpos & 7u;
        if ((r->buf[byte] >> shift) & 1u) value |= (1u << i);
        r->bitpos++;
    }
    return value;
}

static void vc_zigzag_order(uint32_t n, uint32_t *order)
{
    uint32_t out = 0u;
    for (int diag = 0; diag < (int)(2u * n - 1u); diag++) {
        if ((diag & 1) == 0) {
            int y = (diag < (int)n) ? diag : (int)n - 1;
            int x = diag - y;
            while (y >= 0 && x < (int)n) {
                order[out++] = (uint32_t)y * n + (uint32_t)x;
                y--;
                x++;
            }
        } else {
            int x = (diag < (int)n) ? diag : (int)n - 1;
            int y = diag - x;
            while (x >= 0 && y < (int)n) {
                order[out++] = (uint32_t)y * n + (uint32_t)x;
                x--;
                y++;
            }
        }
    }
}

static uint32_t vc_run_cost(uint32_t run)
{
    return (run < 12u) ? (run + 1u) : 18u;
}

static uint32_t vc_rice_cost(uint32_t u, uint32_t k)
{
    return (u >> k) + 1u + k;
}

static uint32_t vc_zz_unsigned(int32_t v)
{
    return (v > 0) ? (uint32_t)(2 * v - 1) : (uint32_t)(-2 * v);
}

static int32_t vc_zz_signed(uint32_t u)
{
    return (u & 1u) ? (int32_t)((u + 1u) >> 1) : -(int32_t)(u >> 1);
}

static void vc_encode_block(const int32_t *qz, uint32_t bs,
                            const uint32_t *order, uint8_t *out_blk,
                            int32_t *qrec)
{
    const uint32_t n = bs * bs;
    uint16_t runs[256];
    int32_t vals[256];
    uint32_t nz = 0u;
    uint32_t run = 0u;

    int32_t dc = qz[0];
    if (dc < -1024) dc = -1024;
    if (dc > 1023) dc = 1023;
    for (uint32_t i = 1u; i < n; i++) {
        int32_t v = qz[i];
        if (v == 0) {
            run++;
            continue;
        }
        if (nz < 255u) {
            runs[nz] = (uint16_t)run;
            vals[nz] = v;
            nz++;
        }
        run = 0u;
    }

    uint32_t keep = nz;
    uint32_t k = 0u;
    for (;;) {
        if (keep == 0u) {
            k = 0u;
            break;
        }
        uint32_t best_bits = UINT32_MAX;
        uint32_t best_k = 0u;
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t bits = 21u;
            for (uint32_t i = 0u; i < keep; i++) {
                bits += vc_run_cost(runs[i]) +
                        vc_rice_cost(vc_zz_unsigned(vals[i]), kk);
            }
            if (bits < best_bits) {
                best_bits = bits;
                best_k = kk;
            }
        }
        k = best_k;
        if (best_bits <= WUBU_VISUAL_BLOCK_BITS) break;
        keep--;
    }

    memset(qrec, 0, (size_t)n * sizeof(int32_t));
    qrec[0] = dc;
    uint32_t pos = 1u;
    for (uint32_t i = 0u; i < keep && pos < n; i++) {
        pos += runs[i];
        if (pos >= n) break;
        qrec[pos] = vals[i];
        pos++;
    }

    memset(out_blk, 0, WUBU_VISUAL_BLOCK_BYTES);
    VcBitWriter bw;
    bw.buf = out_blk;
    bw.cap_bits = WUBU_VISUAL_BLOCK_BITS;
    bw.bitpos = 0u;
    vc_bw_put(&bw, (uint32_t)(dc + 1024), 11u);
    vc_bw_put(&bw, keep, 8u);
    vc_bw_put(&bw, k, 2u);
    for (uint32_t i = 0u; i < keep; i++) {
        uint32_t r = runs[i];
        if (r < 12u) {
            for (uint32_t j = 0u; j < r; j++) vc_bw_put(&bw, 1u, 1u);
            vc_bw_put(&bw, 0u, 1u);
        } else {
            for (uint32_t j = 0u; j < 12u; j++) vc_bw_put(&bw, 1u, 1u);
            vc_bw_put(&bw, r - 12u, 6u);
        }
        uint32_t u = vc_zz_unsigned(vals[i]);
        uint32_t q = u >> k;
        for (uint32_t j = 0u; j < q; j++) vc_bw_put(&bw, 0u, 1u);
        vc_bw_put(&bw, 1u, 1u);
        if (k > 0u) vc_bw_put(&bw, u & ((1u << k) - 1u), k);
    }
    (void)order;
}

static void vc_decode_block(const uint8_t *in_blk, uint32_t bs,
                            const uint32_t *order, double qstep,
                            double *coeff)
{
    const uint32_t n = bs * bs;
    for (uint32_t i = 0u; i < n; i++) coeff[i] = 0.0;
    VcBitReader br;
    br.buf = in_blk;
    br.cap_bits = WUBU_VISUAL_BLOCK_BITS;
    br.bitpos = 0u;
    uint32_t dcu = vc_br_get(&br, 11u);
    int32_t dc = (int32_t)dcu - 1024;
    uint32_t nz = vc_br_get(&br, 8u);
    uint32_t k = vc_br_get(&br, 2u);
    coeff[order[0]] = (double)dc * qstep;
    uint32_t pos = 1u;
    for (uint32_t i = 0u; i < nz && pos < n; i++) {
        uint32_t r = 0u;
        while (r < 12u) {
            if (vc_br_get(&br, 1u) == 0u) break;
            r++;
        }
        if (r == 12u) r = 12u + vc_br_get(&br, 6u);
        pos += r;
        if (pos >= n) break;
        uint32_t q = 0u;
        while (q < 65536u && br.bitpos < br.cap_bits) {
            if (vc_br_get(&br, 1u) != 0u) break;
            q++;
        }
        uint32_t rem = (k > 0u) ? vc_br_get(&br, k) : 0u;
        uint32_t u = (q << k) | rem;
        coeff[order[pos]] = (double)vc_zz_signed(u) * qstep;
        pos++;
    }
}

void wubu_sys_visual_codec_default_cfg(WuBuVisualCodecCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->block_size = 8u;
    cfg->quant_step = 3.0;
}

size_t wubu_sys_visual_encoded_size(uint32_t width, uint32_t height,
                                    uint32_t n_frames,
                                    const WuBuVisualCodecCfg *cfg)
{
    if (cfg == NULL || width == 0u || height == 0u || n_frames == 0u ||
        cfg->block_size < 2u || cfg->block_size > 16u ||
        !(cfg->quant_step > 0.0) || !isfinite(cfg->quant_step)) {
        return 0u;
    }
    size_t blocks_x = ((size_t)width + cfg->block_size - 1u) / cfg->block_size;
    size_t blocks_y = ((size_t)height + cfg->block_size - 1u) / cfg->block_size;
    size_t payload = 0u;
    if (!checked_mul_size(blocks_x, blocks_y, &payload) ||
        !checked_mul_size(payload, n_frames, &payload) ||
        !checked_mul_size(payload, 3u, &payload) ||
        !checked_mul_size(payload, WUBU_VISUAL_BLOCK_BYTES, &payload) ||
        payload > SIZE_MAX - WUBU_VISUAL_HEADER_BYTES) {
        return 0u;
    }
    return payload + WUBU_VISUAL_HEADER_BYTES;
}

static int vc_encode_frames(const uint8_t *frames, uint32_t n_frames,
                            uint32_t width, uint32_t height,
                            const WuBuVisualCodecCfg *cfg,
                            uint8_t *packed, size_t packed_cap,
                            size_t *packed_len)
{
    if (packed_len != NULL) {
        *packed_len = 0u;
    }
    if (frames == NULL || packed == NULL || cfg == NULL || width == 0u ||
        height == 0u || n_frames == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t needed = wubu_sys_visual_encoded_size(width, height, n_frames, cfg);
    if (needed == 0u) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (packed_cap < needed) {
        return WUBU_SYS_ERR_BOUNDS;
    }

    const uint32_t bs = cfg->block_size;
    size_t frame_bytes = 0u;
    if (!checked_mul_size((size_t)width, (size_t)height, &frame_bytes) ||
        !checked_mul_size(frame_bytes, 3u, &frame_bytes)) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    const size_t coefs = (size_t)bs * bs;
    const size_t blocks_x = ((size_t)width + bs - 1u) / bs;
    const size_t blocks_y = ((size_t)height + bs - 1u) / bs;
    double *tab = (double *)malloc(coefs * sizeof(double));
    double *block = (double *)malloc(coefs * sizeof(double));
    double *coeff = (double *)malloc(coefs * sizeof(double));
    int32_t *qz = (int32_t *)malloc(coefs * sizeof(int32_t));
    int32_t *qrec = (int32_t *)malloc(coefs * sizeof(int32_t));
    uint32_t *order = (uint32_t *)malloc(coefs * sizeof(uint32_t));
    uint8_t *prev = (uint8_t *)malloc(frame_bytes);
    if (tab == NULL || block == NULL || coeff == NULL || qz == NULL ||
        qrec == NULL || order == NULL || prev == NULL) {
        free(tab); free(block); free(coeff); free(qz); free(qrec);
        free(order); free(prev);
        return WUBU_SYS_ERR_NOMEM;
    }
    vc_dct_matrix(tab, bs);
    vc_zigzag_order(bs, order);

    memset(packed, 0, needed);
    memcpy(packed, k_visual_magic, sizeof(k_visual_magic));
    put_u32le(packed + 4u, width);
    put_u32le(packed + 8u, height);
    put_u32le(packed + 12u, 3u);
    put_u32le(packed + 16u, bs);
    uint32_t qbits = 0u;
    float qf = (float)cfg->quant_step;
    memcpy(&qbits, &qf, sizeof(qbits));
    put_u32le(packed + 20u, qbits);
    put_u32le(packed + 24u, n_frames);
    put_u32le(packed + 28u, 0u);

    size_t pos = WUBU_VISUAL_HEADER_BYTES;
    for (uint32_t f = 0; f < n_frames; f++) {
        const uint8_t *src = frames + (size_t)f * frame_bytes;
        int inter = (f > 0u);
        for (size_t by = 0; by < blocks_y; by++) {
            for (size_t bx = 0; bx < blocks_x; bx++) {
                for (uint32_t ch = 0; ch < 3u; ch++) {
                    for (uint32_t yy = 0; yy < bs; yy++) {
                        size_t y = by * bs + yy;
                        if (y >= height) y = height - 1u;
                        for (uint32_t xx = 0; xx < bs; xx++) {
                            size_t x = bx * bs + xx;
                            if (x >= width) x = width - 1u;
                            size_t idx = (y * (size_t)width + x) * 3u + ch;
                            double v = (double)src[idx];
                            if (inter) {
                                v -= (double)prev[idx];
                            } else {
                                v -= 128.0;
                            }
                            block[(size_t)yy * bs + xx] = v;
                        }
                    }
                    vc_dct_forward(block, bs, tab, coeff);
                    for (size_t i = 0; i < coefs; i++) {
                        long q = lround(coeff[order[i]] / cfg->quant_step);
                        if (q < -32767L) q = -32767L;
                        if (q > 32767L) q = 32767L;
                        qz[i] = (int32_t)q;
                    }
                    vc_encode_block(qz, bs, order, packed + pos, qrec);
                    pos += WUBU_VISUAL_BLOCK_BYTES;
                    for (size_t i = 0; i < coefs; i++) {
                        coeff[order[i]] = (double)qrec[i] * cfg->quant_step;
                    }
                    vc_dct_inverse(coeff, bs, tab, block);
                    for (uint32_t yy = 0; yy < bs; yy++) {
                        size_t y = by * bs + yy;
                        if (y >= height) continue;
                        for (uint32_t xx = 0; xx < bs; xx++) {
                            size_t x = bx * bs + xx;
                            if (x >= width) continue;
                            double rec = block[(size_t)yy * bs + xx];
                            rec += inter ? (double)prev[(y * (size_t)width + x) * 3u + ch]
                                         : 128.0;
                            long px = lround(rec);
                            if (px < 0L) px = 0L;
                            if (px > 255L) px = 255L;
                            prev[(y * (size_t)width + x) * 3u + ch] =
                                (uint8_t)px;
                        }
                    }
                }
            }
        }
    }
    put_u32le(packed + 32u, vc_stream_hash(packed, needed));
    free(tab);
    free(block);
    free(coeff);
    free(qz);
    free(qrec);
    free(order);
    free(prev);
    if (packed_len != NULL) {
        *packed_len = needed;
    }
    return WUBU_SYS_OK;
}

static int vc_decode_frames(const uint8_t *packed, size_t packed_len,
                            uint32_t width, uint32_t height,
                            const WuBuVisualCodecCfg *cfg,
                            uint8_t *frames_out, size_t frames_cap,
                            uint32_t *n_frames_out)
{
    if (packed == NULL || frames_out == NULL || cfg == NULL ||
        width == 0u || height == 0u || packed_len < WUBU_VISUAL_HEADER_BYTES) {
        return WUBU_SYS_ERR_INVALID;
    }
    if (memcmp(packed, k_visual_magic, sizeof(k_visual_magic)) != 0) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    uint32_t h_w = get_u32le(packed + 4u);
    uint32_t h_h = get_u32le(packed + 8u);
    uint32_t h_c = get_u32le(packed + 12u);
    uint32_t h_bs = get_u32le(packed + 16u);
    uint32_t qbits = get_u32le(packed + 20u);
    uint32_t h_frames = get_u32le(packed + 24u);
    uint32_t flags = get_u32le(packed + 28u);
    uint32_t stored_hash = get_u32le(packed + 32u);
    float qf = 0.0f;
    memcpy(&qf, &qbits, sizeof(qf));
    if (h_w != width || h_h != height || h_c != 3u || flags != 0u ||
        h_bs != cfg->block_size || h_frames == 0u ||
        !(qf > 0.0f) || !isfinite(qf) ||
        fabs((double)qf - cfg->quant_step) > 1e-5) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    size_t needed = wubu_sys_visual_encoded_size(width, height, h_frames, cfg);
    if (needed == 0u || packed_len < needed) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    if (vc_stream_hash(packed, needed) != stored_hash) {
        return WUBU_SYS_ERR_CORRUPT;
    }
    size_t frame_bytes = 0u;
    if (!checked_mul_size((size_t)width, (size_t)height, &frame_bytes) ||
        !checked_mul_size(frame_bytes, 3u, &frame_bytes) ||
        !checked_mul_size(frame_bytes, h_frames, &frame_bytes)) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    if (frames_cap < frame_bytes) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    frame_bytes = (size_t)width * (size_t)height * 3u;

    const uint32_t bs = cfg->block_size;
    const size_t coefs = (size_t)bs * bs;
    const size_t blocks_x = ((size_t)width + bs - 1u) / bs;
    const size_t blocks_y = ((size_t)height + bs - 1u) / bs;
    double *tab = (double *)malloc(coefs * sizeof(double));
    double *coeff = (double *)malloc(coefs * sizeof(double));
    double *block = (double *)malloc(coefs * sizeof(double));
    uint32_t *order = (uint32_t *)malloc(coefs * sizeof(uint32_t));
    if (tab == NULL || coeff == NULL || block == NULL || order == NULL) {
        free(tab);
        free(coeff);
        free(block);
        free(order);
        return WUBU_SYS_ERR_NOMEM;
    }
    vc_dct_matrix(tab, bs);
    vc_zigzag_order(bs, order);

    size_t pos = WUBU_VISUAL_HEADER_BYTES;
    for (uint32_t f = 0; f < h_frames; f++) {
        uint8_t *dst = frames_out + (size_t)f * frame_bytes;
        uint8_t *prev = (f > 0u) ? frames_out + (size_t)(f - 1u) * frame_bytes
                                 : NULL;
        const double qstep = (double)qf;
        for (size_t by = 0; by < blocks_y; by++) {
            for (size_t bx = 0; bx < blocks_x; bx++) {
                for (uint32_t ch = 0; ch < 3u; ch++) {
                    vc_decode_block(packed + pos, bs, order, qstep, coeff);
                    pos += WUBU_VISUAL_BLOCK_BYTES;
                    vc_dct_inverse(coeff, bs, tab, block);
                    for (uint32_t yy = 0; yy < bs; yy++) {
                        size_t y = by * bs + yy;
                        if (y >= height) continue;
                        for (uint32_t xx = 0; xx < bs; xx++) {
                            size_t x = bx * bs + xx;
                            if (x >= width) continue;
                            double rec = block[(size_t)yy * bs + xx];
                            size_t idx = (y * (size_t)width + x) * 3u + ch;
                            rec += (f > 0u) ? (double)prev[idx] : 128.0;
                            long px = lround(rec);
                            if (px < 0L) px = 0L;
                            if (px > 255L) px = 255L;
                            dst[idx] = (uint8_t)px;
                        }
                    }
                }
            }
        }
    }
    free(tab);
    free(coeff);
    free(block);
    free(order);
    if (n_frames_out != NULL) {
        *n_frames_out = h_frames;
    }
    return WUBU_SYS_OK;
}

int wubu_sys_visual_encode_rgb(const uint8_t *rgb, uint32_t width,
                               uint32_t height,
                               const WuBuVisualCodecCfg *cfg,
                               uint8_t *packed, size_t packed_cap,
                               size_t *packed_len)
{
    return vc_encode_frames(rgb, 1u, width, height, cfg, packed, packed_cap,
                            packed_len);
}

int wubu_sys_visual_decode_rgb(const uint8_t *packed, size_t packed_len,
                               uint32_t width, uint32_t height,
                               const WuBuVisualCodecCfg *cfg,
                               uint8_t *rgb_out)
{
    uint32_t n_frames = 0u;
    size_t frame_bytes = 0u;
    if (!checked_mul_size((size_t)width, (size_t)height, &frame_bytes) ||
        !checked_mul_size(frame_bytes, 3u, &frame_bytes)) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    int rc = vc_decode_frames(packed, packed_len, width, height, cfg, rgb_out,
                              frame_bytes, &n_frames);
    return (rc == WUBU_SYS_OK && n_frames != 1u) ? WUBU_SYS_ERR_CORRUPT : rc;
}

int wubu_sys_video_encode_rgb(const uint8_t *frames, uint32_t n_frames,
                              uint32_t width, uint32_t height,
                              const WuBuVisualCodecCfg *cfg,
                              uint8_t *packed, size_t packed_cap,
                              size_t *packed_len)
{
    return vc_encode_frames(frames, n_frames, width, height, cfg, packed,
                            packed_cap, packed_len);
}

int wubu_sys_video_decode_rgb(const uint8_t *packed, size_t packed_len,
                              uint32_t width, uint32_t height,
                              const WuBuVisualCodecCfg *cfg,
                              uint8_t *frames_out, size_t frames_cap)
{
    uint32_t n_frames = 0u;
    return vc_decode_frames(packed, packed_len, width, height, cfg, frames_out,
                            frames_cap, &n_frames);
}

void wubu_sys_action_chunk_default_cfg(WuBuActionChunkCfg *cfg,
                                       uint32_t horizon,
                                       uint32_t action_dim,
                                       uint32_t n_bins)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->horizon = horizon;
    cfg->action_dim = action_dim <= WUBU_SYS_ACTION_DIM_MAX
                          ? action_dim
                          : WUBU_SYS_ACTION_DIM_MAX;
    cfg->n_bins = n_bins;
    for (uint32_t d = 0; d < WUBU_SYS_ACTION_DIM_MAX; d++) {
        cfg->min_value[d] = -1.0;
        cfg->max_value[d] = 1.0;
    }
}

int wubu_sys_action_chunk_quantize(const WuBuActionChunkCfg *cfg,
                                    const double *actions, size_t n_actions,
                                    uint16_t *tokens_out, size_t tokens_cap)
{
    if (cfg == NULL || actions == NULL || tokens_out == NULL ||
        cfg->horizon == 0u || cfg->action_dim == 0u ||
        cfg->action_dim > WUBU_SYS_ACTION_DIM_MAX || cfg->n_bins < 2u ||
        cfg->n_bins > UINT16_MAX + 1u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t expected = 0u;
    if (!checked_mul_size(cfg->horizon, cfg->action_dim, &expected) ||
        n_actions != expected || tokens_cap < n_actions) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    for (uint32_t d = 0; d < cfg->action_dim; d++) {
        if (!(cfg->max_value[d] > cfg->min_value[d])) {
            return WUBU_SYS_ERR_INVALID;
        }
    }
    double denom = (double)(cfg->n_bins - 1u);
    for (size_t i = 0; i < n_actions; i++) {
        uint32_t d = (uint32_t)(i % cfg->action_dim);
        double v = actions[i];
        if (!isfinite(v)) {
            return WUBU_SYS_ERR_INVALID;
        }
        if (v < cfg->min_value[d]) {
            v = cfg->min_value[d];
        }
        if (v > cfg->max_value[d]) {
            v = cfg->max_value[d];
        }
        double norm = (v - cfg->min_value[d]) /
                      (cfg->max_value[d] - cfg->min_value[d]);
        long bin = lround(norm * denom);
        if (bin < 0) {
            bin = 0;
        }
        if (bin > (long)(cfg->n_bins - 1u)) {
            bin = (long)(cfg->n_bins - 1u);
        }
        tokens_out[i] = (uint16_t)bin;
    }
    return WUBU_SYS_OK;
}

int wubu_sys_action_chunk_decode(const WuBuActionChunkCfg *cfg,
                                  const uint16_t *tokens, size_t n_tokens,
                                  double *actions_out, size_t actions_cap,
                                  double *max_abs_error_out)
{
    if (cfg == NULL || tokens == NULL || actions_out == NULL ||
        cfg->horizon == 0u || cfg->action_dim == 0u ||
        cfg->action_dim > WUBU_SYS_ACTION_DIM_MAX || cfg->n_bins < 2u ||
        cfg->n_bins > UINT16_MAX + 1u) {
        return WUBU_SYS_ERR_INVALID;
    }
    size_t expected = 0u;
    if (!checked_mul_size(cfg->horizon, cfg->action_dim, &expected) ||
        n_tokens != expected || actions_cap < n_tokens) {
        return WUBU_SYS_ERR_BOUNDS;
    }
    double max_error = 0.0;
    for (uint32_t d = 0; d < cfg->action_dim; d++) {
        if (!(cfg->max_value[d] > cfg->min_value[d])) {
            return WUBU_SYS_ERR_INVALID;
        }
        double half_step = 0.5 * (cfg->max_value[d] - cfg->min_value[d]) /
                           (double)(cfg->n_bins - 1u);
        if (half_step > max_error) {
            max_error = half_step;
        }
    }
    double denom = (double)(cfg->n_bins - 1u);
    for (size_t i = 0; i < n_tokens; i++) {
        if (tokens[i] >= cfg->n_bins) {
            return WUBU_SYS_ERR_BOUNDS;
        }
        uint32_t d = (uint32_t)(i % cfg->action_dim);
        double norm = (double)tokens[i] / denom;
        actions_out[i] = cfg->min_value[d] +
                         norm * (cfg->max_value[d] - cfg->min_value[d]);
    }
    if (max_abs_error_out != NULL) {
        *max_abs_error_out = max_error;
    }
    return WUBU_SYS_OK;
}
