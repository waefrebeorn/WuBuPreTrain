/* OMNI-021: Pure-C11 2D pixel-space patch decoder (pixel-shuffle and
 * transposed-convolution upsampling) wired into the WuBuZephyr PNG codec. */
#include "wubu_vision.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t wubu_vision_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float wubu_vision_randu(uint64_t *state)
{
    uint64_t v = wubu_vision_splitmix64(state) >> 11;
    return (float)((double)v / 9007199254740992.0);
}

static int wubu_vision_cfg_valid(const WuBuVisionPatchDecoderCfg *cfg)
{
    if (!cfg) return 0;
    if (cfg->patch_size == 0u || cfg->rows == 0u || cfg->cols == 0u) return 0;
    if (cfg->out_channels == 0u || cfg->out_channels > 16u) return 0;
    if (cfg->shuffle_r == 0u || cfg->shuffle_r > 8u) return 0;
    if (cfg->conv_k > 9u) return 0;
    if (cfg->patch_size > 4096u || cfg->rows > 4096u || cfg->cols > 4096u) return 0;
    return 1;
}

uint32_t wubu_vision_patch_decode_side(const WuBuVisionPatchDecoderCfg *cfg)
{
    if (!wubu_vision_cfg_valid(cfg)) return 0u;
    uint64_t side = (cfg->conv_k > 0u)
                        ? ((uint64_t)(cfg->patch_size - 1u) * cfg->shuffle_r + cfg->conv_k)
                        : ((uint64_t)cfg->patch_size * cfg->shuffle_r);
    if (side == 0u || side > 65535u) return 0u;
    return (uint32_t)side;
}

void wubu_vision_patch_decoder_default_cfg(WuBuVisionPatchDecoderCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->patch_size   = 16u;
    cfg->rows         = 1u;
    cfg->cols         = 1u;
    cfg->out_channels = 3u;
    cfg->shuffle_r    = 1u;
    cfg->conv_k       = 0u;
    cfg->in_channels  = 3u;
    cfg->seed         = 42u;
}

int wubu_vision_patch_decoder_init(WuBuVisionPatchDecoder *dec,
                                   const WuBuVisionPatchDecoderCfg *cfg)
{
    if (!dec || !wubu_vision_cfg_valid(cfg)) return -1;
    memset(dec, 0, sizeof(*dec));
    dec->cfg = *cfg;

    uint64_t feat = (uint64_t)cfg->out_channels * cfg->shuffle_r * cfg->shuffle_r;
    if (feat > 4096u) return -1;

    uint32_t in_ch = cfg->in_channels;
    if (cfg->conv_k > 0u) {
        if (in_ch == 0u) in_ch = cfg->out_channels;
        if (in_ch == 0u || in_ch > 256u) return -1;
        dec->feat_channels = cfg->out_channels;
    } else {
        if (in_ch == 0u) in_ch = (uint32_t)feat;
        if ((uint64_t)in_ch != feat) return -1;
        dec->feat_channels = (uint32_t)feat;
    }
    dec->cfg.in_channels = in_ch;

    if (cfg->conv_k > 0u) {
        uint64_t k = cfg->conv_k;
        uint64_t count = (uint64_t)cfg->out_channels * in_ch * k * k;
        if (count == 0u || count > (uint64_t)SIZE_MAX / sizeof(float)) return -1;
        dec->conv_w = (float *)malloc((size_t)count * sizeof(float));
        dec->conv_b = (float *)calloc(cfg->out_channels, sizeof(float));
        if (!dec->conv_w || !dec->conv_b) {
            wubu_vision_patch_decoder_free(dec);
            return -1;
        }
        uint64_t rng = cfg->seed ? cfg->seed : 1u;
        double scale = 1.0 / sqrt((double)in_ch * (double)k * (double)k);
        for (uint64_t i = 0u; i < count; i++) {
            dec->conv_w[i] = (float)((2.0 * (double)wubu_vision_randu(&rng) - 1.0) * scale);
        }
    }
    return 0;
}

void wubu_vision_patch_decoder_free(WuBuVisionPatchDecoder *dec)
{
    if (!dec) return;
    free(dec->conv_w);
    free(dec->conv_b);
    memset(dec, 0, sizeof(*dec));
}

int wubu_vision_pixel_shuffle(const float *feat, uint32_t in_h, uint32_t in_w,
                              uint32_t out_ch, uint32_t r, float *out)
{
    if (!feat || !out || in_h == 0u || in_w == 0u || out_ch == 0u ||
        r == 0u || r > 8u) return -1;
    uint64_t out_h = (uint64_t)in_h * r;
    uint64_t out_w = (uint64_t)in_w * r;
    if (out_h > 65535u || out_w > 65535u) return -1;
    uint64_t in_ch = (uint64_t)out_ch * r * r;
    if (in_ch > 4096u) return -1;
    for (uint32_t y = 0u; y < in_h; y++) {
        for (uint32_t x = 0u; x < in_w; x++) {
            const float *src = feat + ((size_t)y * in_w + x) * (size_t)in_ch;
            for (uint32_t sy = 0u; sy < r; sy++) {
                for (uint32_t sx = 0u; sx < r; sx++) {
                    size_t dst_px = (size_t)((uint64_t)y * r + sy) * (size_t)out_w +
                                    (uint64_t)x * r + sx;
                    float *dst = out + dst_px * out_ch;
                    for (uint32_t c = 0u; c < out_ch; c++) {
                        dst[c] = src[(size_t)c * r * r + (size_t)sy * r + sx];
                    }
                }
            }
        }
    }
    return 0;
}

static int wubu_vision_decode_conv_patch(const WuBuVisionPatchDecoder *dec,
                                         const float *patch,
                                         float *patch_rgb)
{
    uint32_t ps = dec->cfg.patch_size;
    uint32_t r = dec->cfg.shuffle_r;
    uint32_t k = dec->cfg.conv_k;
    uint32_t in_ch = dec->cfg.in_channels;
    uint32_t out_ch = dec->cfg.out_channels;
    uint32_t side = wubu_vision_patch_decode_side(&dec->cfg);
    if (side == 0u) return -1;

    size_t pix = (size_t)side * side * out_ch;
    for (size_t i = 0u; i < pix; i++) patch_rgb[i] = 0.0f;

    for (uint32_t iy = 0u; iy < ps; iy++) {
        for (uint32_t ix = 0u; ix < ps; ix++) {
            const float *src = patch + ((size_t)iy * ps + ix) * in_ch;
            for (uint32_t c = 0u; c < in_ch; c++) {
                float v = src[c];
                if (v == 0.0f) continue;
                for (uint32_t ky = 0u; ky < k; ky++) {
                    uint32_t oy = iy * r + ky;
                    for (uint32_t kx = 0u; kx < k; kx++) {
                        uint32_t ox = ix * r + kx;
                        float *dst = patch_rgb +
                                     ((size_t)oy * side + ox) * out_ch;
                        for (uint32_t oc = 0u; oc < out_ch; oc++) {
                            size_t widx = (((size_t)oc * in_ch + c) * k + ky) * k + kx;
                            dst[oc] += v * dec->conv_w[widx];
                        }
                    }
                }
            }
        }
    }
    for (size_t i = 0u; i < (size_t)side * side; i++) {
        for (uint32_t oc = 0u; oc < out_ch; oc++) {
            patch_rgb[i * out_ch + oc] += dec->conv_b[oc];
        }
    }
    return 0;
}

int wubu_vision_patch_decode_rgb_float(const WuBuVisionPatchDecoder *dec,
                                       const float *latents, size_t n_latents,
                                       float *rgb_out)
{
    if (!dec || !latents || !rgb_out || dec->cfg.out_channels != 3u) return -1;
    uint32_t ps = dec->cfg.patch_size;
    uint32_t rows = dec->cfg.rows;
    uint32_t cols = dec->cfg.cols;
    uint32_t r = dec->cfg.shuffle_r;
    uint32_t in_ch = dec->cfg.in_channels;
    uint32_t side = wubu_vision_patch_decode_side(&dec->cfg);
    if (side == 0u) return -1;
    size_t n_patches = (size_t)rows * cols;
    size_t patch_lat = (size_t)ps * ps * in_ch;
    if (n_patches == 0u || n_latents < n_patches) return -1;
    (void)patch_lat;

    uint64_t H64 = (uint64_t)rows * side;
    uint64_t W64 = (uint64_t)cols * side;
    if (H64 > 65535u || W64 > 65535u) return -1;
    uint32_t W = (uint32_t)W64;

    float *patch_rgb = NULL;
    if (dec->cfg.conv_k > 0u) {
        patch_rgb = (float *)malloc((size_t)side * side * 3u * sizeof(float));
        if (!patch_rgb) return -1;
    }

    for (uint32_t py = 0u; py < rows; py++) {
        for (uint32_t px = 0u; px < cols; px++) {
            size_t patch_idx = (size_t)py * cols + px;
            const float *p = latents + patch_idx * patch_lat;
            if (dec->cfg.conv_k > 0u) {
                if (wubu_vision_decode_conv_patch(dec, p, patch_rgb) != 0) {
                    free(patch_rgb);
                    return -1;
                }
                for (uint32_t oy = 0u; oy < side; oy++) {
                    for (uint32_t ox = 0u; ox < side; ox++) {
                        size_t dst = (((size_t)py * side + oy) * W +
                                      (size_t)px * side + ox) * 3u;
                        const float *src = patch_rgb + ((size_t)oy * side + ox) * 3u;
                        rgb_out[dst + 0u] = src[0];
                        rgb_out[dst + 1u] = src[1];
                        rgb_out[dst + 2u] = src[2];
                    }
                }
            } else {
                uint32_t in_ch_expected = 3u * r * r;
                if (in_ch != in_ch_expected) {
                    free(patch_rgb);
                    return -1;
                }
                for (uint32_t dy = 0u; dy < ps; dy++) {
                    for (uint32_t dx = 0u; dx < ps; dx++) {
                        const float *src = p + ((size_t)dy * ps + dx) * in_ch;
                        for (uint32_t sy = 0u; sy < r; sy++) {
                            for (uint32_t sx = 0u; sx < r; sx++) {
                                size_t oy = (size_t)py * side + (size_t)dy * r + sy;
                                size_t ox = (size_t)px * side + (size_t)dx * r + sx;
                                float *dst = rgb_out + (oy * W + ox) * 3u;
                                for (uint32_t c = 0u; c < 3u; c++) {
                                    dst[c] = src[(size_t)c * r * r +
                                                 (size_t)sy * r + sx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    free(patch_rgb);
    return 0;
}

int wubu_vision_patch_decode_rgb8(const WuBuVisionPatchDecoder *dec,
                                  const float *latents, size_t n_latents,
                                  uint8_t *rgb8_out)
{
    if (!dec || !rgb8_out) return -1;
    uint32_t side = wubu_vision_patch_decode_side(&dec->cfg);
    if (side == 0u) return -1;
    uint64_t H64 = (uint64_t)dec->cfg.rows * side;
    uint64_t W64 = (uint64_t)dec->cfg.cols * side;
    if (H64 == 0u || W64 == 0u || H64 > 65535u || W64 > 65535u) return -1;
    size_t n = (size_t)H64 * (size_t)W64 * 3u;
    float *rgb = (float *)malloc(n * sizeof(float));
    if (!rgb) return -1;
    if (wubu_vision_patch_decode_rgb_float(dec, latents, n_latents, rgb) != 0) {
        free(rgb);
        return -1;
    }
    for (size_t i = 0u; i < n; i++) {
        float v = rgb[i];
        if (!(v > 0.0f)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        rgb8_out[i] = (uint8_t)(v * 255.0f + 0.5f);
    }
    free(rgb);
    return 0;
}

int wubu_vision_patch_decode_png(const WuBuVisionPatchDecoder *dec,
                                 const float *latents, size_t n_latents,
                                 uint8_t *png_out, size_t png_cap,
                                 size_t *png_len)
{
    if (!dec || !png_out || !png_len) return -1;
    uint32_t side = wubu_vision_patch_decode_side(&dec->cfg);
    if (side == 0u) return -1;
    uint64_t H64 = (uint64_t)dec->cfg.rows * side;
    uint64_t W64 = (uint64_t)dec->cfg.cols * side;
    if (H64 == 0u || W64 == 0u || H64 > 65535u || W64 > 65535u) return -1;
    uint32_t H = (uint32_t)H64;
    uint32_t W = (uint32_t)W64;
    size_t n = (size_t)H * (size_t)W * 3u;
    uint8_t *rgb8 = (uint8_t *)malloc(n);
    if (!rgb8) return -1;
    if (wubu_vision_patch_decode_rgb8(dec, latents, n_latents, rgb8) != 0) {
        free(rgb8);
        return -1;
    }
    int rc = wubu_zephyr_png_encode_rgb8(rgb8, H, W, png_out, png_cap, png_len);
    free(rgb8);
    return rc;
}

int wubu_vision_patch_encode_rgb8(const WuBuVisionPatchDecoder *dec,
                                  const uint8_t *rgb, uint32_t H, uint32_t W,
                                  float *latents_out, size_t latent_cap)
{
    if (!dec || !rgb || !latents_out || dec->cfg.out_channels != 3u) return -1;
    if (dec->cfg.conv_k > 0u) return -1;
    uint32_t ps = dec->cfg.patch_size;
    uint32_t r = dec->cfg.shuffle_r;
    uint32_t side = wubu_vision_patch_decode_side(&dec->cfg);
    if (side == 0u) return -1;
    if (H != dec->cfg.rows * side || W != dec->cfg.cols * side) return -1;
    uint32_t in_ch = dec->cfg.in_channels;
    uint64_t n_patches = (uint64_t)dec->cfg.rows * dec->cfg.cols;
    uint64_t patch_lat = (uint64_t)ps * ps * in_ch;
    uint64_t need64 = n_patches * patch_lat;
    if (need64 == 0u || need64 > latent_cap ||
        need64 > (uint64_t)SIZE_MAX / sizeof(float)) return -1;

    for (uint32_t py = 0u; py < dec->cfg.rows; py++) {
        for (uint32_t px = 0u; px < dec->cfg.cols; px++) {
            float *p = latents_out + ((size_t)py * dec->cfg.cols + px) *
                                     (size_t)ps * ps * in_ch;
            for (uint32_t dy = 0u; dy < ps; dy++) {
                for (uint32_t dx = 0u; dx < ps; dx++) {
                    float *dst = p + ((size_t)dy * ps + dx) * in_ch;
                    for (uint32_t sy = 0u; sy < r; sy++) {
                        for (uint32_t sx = 0u; sx < r; sx++) {
                            size_t y = (size_t)py * side + (size_t)dy * r + sy;
                            size_t x = (size_t)px * side + (size_t)dx * r + sx;
                            const uint8_t *src = rgb + (y * W + x) * 3u;
                            for (uint32_t c = 0u; c < 3u; c++) {
                                dst[(size_t)c * r * r + (size_t)sy * r + sx] =
                                    (float)src[c] / 255.0f;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}