/* OMNI-021: Pure-C11 2D pixel-space patch decoder (pixel-shuffle and
 * transposed-convolution upsampling) wired into the WuBuZephyr PNG codec. */
#include "wubu_vision.h"
#include "wubu_omni.h"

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

/* =========================================================================
 * OMNI-020: Transfusion-compatible Rectified-Flow generation head
 *
 * Rectified Flow learns the straight-line velocity v = x_1 - x_0 for the
 * linear bridge x_t = (1-t)x_0 + t x_1 (SiT, arXiv:2401.08740).  The velocity
 * net is a stack of AdaLN-Zero blocks (DiT, arXiv:2212.09748): conditioning
 * (sinusoidal time features + class/label/model hidden state) drives six
 * shift/scale/gate vectors per block whose projections are zero-initialized,
 * so every residual block begins as the identity map.  Sampling integrates
 * the probability-flow ODE with Euler or Heun; Heun is the second-order
 * fixed-step limit used for low-NFE stable sampling (GAF, arXiv:2511.22693;
 * SC-Flow, arXiv:2607.12171).
 * ========================================================================= */

#define WUBU_RF_TWO_PI 6.283185307179586476925286766559

typedef struct {
    uint32_t dim;
    uint32_t hidden;
    uint32_t n_blocks;
    uint32_t cond_dim;
    uint32_t n_freq;
    uint32_t cond_in;
    float *cin;
    float *c1_pre;
    float *c1;
    float *c2_pre;
    float *c2;
    float *u0;
    float *mod;
    float *z1n;
    float *pre1;
    float *a1;
    float *umid;
    float *z2n;
    float *pre2;
    float *a2;
    float *unext;
    float *z1;
    float *z2;
    float *mean1;
    float *inv1;
    float *mean2;
    float *inv2;
    float *out_zfn;
    float *out_zfm;
    float *out_mean;
    float *out_inv;
    float *tmp1;
    float *tmp2;
    float *out_mod;
    float *bwd;
} WuBuRFWorkspace;

static float *rf_take(float **cursor, size_t n)
{
    float *p = *cursor;
    *cursor += n;
    return p;
}

static float rf_silu(float x)
{
    if (x >= 0.0f) {
        float e = expf(-x);
        return x / (1.0f + e);
    }
    float e = expf(x);
    return x * e / (1.0f + e);
}

static float rf_silu_grad(float x)
{
    float s;
    if (x >= 0.0f) {
        float e = expf(-x);
        s = 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        s = e / (1.0f + e);
    }
    return s * (1.0f + x * (1.0f - s));
}

static void rf_layernorm_fwd(const float *x, uint32_t n, float *y,
                             float *mean_out, float *inv_out)
{
    double mean = 0.0;
    for (uint32_t i = 0u; i < n; i++) mean += (double)x[i];
    mean /= (double)n;
    double var = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    float inv = (float)(1.0 / sqrt(var + 1e-5));
    for (uint32_t i = 0u; i < n; i++) {
        y[i] = (float)(((double)x[i] - mean) * (double)inv);
    }
    *mean_out = (float)mean;
    *inv_out = inv;
}

static void rf_layernorm_bwd(const float *dy, const float *y, uint32_t n,
                             float inv, float *dx)
{
    double sum_dy = 0.0;
    double sum_dy_y = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        sum_dy += (double)dy[i];
        sum_dy_y += (double)dy[i] * (double)y[i];
    }
    double c1 = sum_dy / (double)n;
    double c2 = sum_dy_y / (double)n;
    for (uint32_t i = 0u; i < n; i++) {
        dx[i] = (float)((double)inv * ((double)dy[i] - c1 -
                                       (double)y[i] * c2));
    }
}

static void rf_matvec(const float *w, const float *x, const float *b,
                      float *y, uint32_t rows, uint32_t cols)
{
    for (uint32_t i = 0u; i < rows; i++) {
        const float *row = w + (size_t)i * cols;
        double acc = (double)b[i];
        for (uint32_t j = 0u; j < cols; j++) {
            acc += (double)row[j] * (double)x[j];
        }
        y[i] = (float)acc;
    }
}

static void rf_fill_uniform(float *p, size_t n, uint64_t *rng, double scale)
{
    for (size_t i = 0u; i < n; i++) {
        uint64_t v = wubu_vision_splitmix64(rng) >> 11;
        double u = (double)v / 9007199254740992.0;
        p[i] = (float)((2.0 * u - 1.0) * scale);
    }
}

static void rf_random_normal(float *out, size_t n, uint64_t *rng)
{
    for (size_t i = 0u; i < n; i += 2u) {
        uint64_t a = wubu_vision_splitmix64(rng) >> 11;
        uint64_t b = wubu_vision_splitmix64(rng) >> 11;
        double u1 = ((double)a + 1.0) / 9007199254740993.0;
        double u2 = (double)b / 9007199254740992.0;
        double r = sqrt(-2.0 * log(u1));
        double theta = WUBU_RF_TWO_PI * u2;
        out[i] = (float)(r * cos(theta));
        if (i + 1u < n) out[i + 1u] = (float)(r * sin(theta));
    }
}

static int rf_cfg_valid(const WuBuRectifiedFlowCfg *cfg)
{
    if (!cfg) return 0;
    if (cfg->dim == 0u || cfg->dim > (1u << 22)) return 0;
    if (cfg->hidden == 0u || cfg->hidden > 1024u) return 0;
    if (cfg->n_blocks == 0u || cfg->n_blocks > 16u) return 0;
    if (cfg->cond_dim > 4096u) return 0;
    if (cfg->n_freq == 0u || cfg->n_freq > 64u) return 0;
    if (cfg->steps > 4096u) return 0;
    if (cfg->integrator > 1u) return 0;
    if (!isfinite(cfg->t_min) || !isfinite(cfg->t_max) ||
        cfg->t_min < 0.0f || cfg->t_max > 1.0f ||
        cfg->t_min >= cfg->t_max) return 0;
    if (!isfinite(cfg->train_t_max) ||
        cfg->train_t_max < cfg->t_min ||
        cfg->train_t_max > cfg->t_max) return 0;
    if (!isfinite(cfg->lr) || cfg->lr < 0.0f) return 0;
    if (!isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0f) return 0;
    if (!isfinite(cfg->grad_clip) || cfg->grad_clip < 0.0f) return 0;
    if (cfg->image_h > 65535u || cfg->image_w > 65535u) return 0;
    return 1;
}

void wubu_rectified_flow_default_cfg(WuBuRectifiedFlowCfg *cfg, uint32_t dim,
                                     uint32_t hidden, uint32_t cond_dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim           = dim;
    cfg->hidden        = hidden ? hidden : 64u;
    cfg->n_blocks      = 2u;
    cfg->cond_dim      = cond_dim;
    cfg->n_freq        = 8u;
    cfg->steps         = 50u;
    cfg->integrator    = WUBU_RECTIFIED_FLOW_HEUN;
    cfg->image_h       = 0u;
    cfg->image_w       = 0u;
    cfg->t_min         = 0.0f;
    cfg->t_max         = 1.0f;
    cfg->train_t_max   = 0.95f;
    cfg->lr            = 0.01f;
    cfg->weight_decay  = 0.0f;
    cfg->grad_clip     = 1.0f;
    cfg->seed          = 0x51F10A020ULL;
}

int wubu_rectified_flow_head_init(WuBuRectifiedFlowHead *head,
                                  const WuBuRectifiedFlowCfg *cfg)
{
    if (!head || !cfg) return -1;
    WuBuRectifiedFlowCfg c = *cfg;
    if (c.hidden == 0u) c.hidden = 64u;
    if (c.n_freq == 0u) c.n_freq = 8u;
    if (c.steps == 0u) c.steps = 50u;
    if (c.t_max <= c.t_min) { c.t_min = 0.0f; c.t_max = 1.0f; }
    if (c.train_t_max < c.t_min || c.train_t_max > c.t_max)
        c.train_t_max = c.t_min + 0.95f * (c.t_max - c.t_min);
    if (!rf_cfg_valid(&c)) return -1;

    memset(head, 0, sizeof(*head));
    head->cfg = c;
    const size_t D  = (size_t)c.dim;
    const size_t H  = (size_t)c.hidden;
    const size_t NB = (size_t)c.n_blocks;
    const size_t C  = 2u * (size_t)c.n_freq + (size_t)c.cond_dim;

    size_t off = 0u;
    head->off_cond_w1 = off; off += H * C;
    head->off_cond_b1 = off; off += H;
    head->off_cond_w2 = off; off += H * H;
    head->off_cond_b2 = off; off += H;
    head->off_in_w    = off; off += H * D;
    head->off_in_b    = off; off += H;
    head->off_blocks  = off;
    head->block_stride = 8u * H * H + 8u * H;
    off += NB * head->block_stride;
    head->off_out_ada_w = off; off += 2u * H * H;
    head->off_out_ada_b = off; off += 2u * H;
    head->off_out_w     = off; off += D * H;
    head->off_out_b     = off; off += D;
    head->off_skip_w    = off; off += D;
    if (off == 0u || off > (size_t)SIZE_MAX / sizeof(float) ||
        off > (size_t)1u << 27) return -1;
    head->n_params = off;
    head->params = (float *)calloc(off, sizeof(float));
    if (!head->params) return -1;

    uint64_t rng = c.seed ? c.seed : 0x9E3779B97F4A7C15ULL;
    double s_c = 1.0 / sqrt((double)C);
    double s_h = 1.0 / sqrt((double)H);
    double s_d = 1.0 / sqrt((double)D);
    rf_fill_uniform(head->params + head->off_cond_w1, H * C, &rng, s_c);
    rf_fill_uniform(head->params + head->off_cond_w2, H * H, &rng, s_h);
    rf_fill_uniform(head->params + head->off_in_w,    H * D, &rng, s_d);
    for (size_t b = 0u; b < NB; b++) {
        float *bp = head->params + head->off_blocks + b * head->block_stride;
        /* AdaLN-Zero: ada_w/ada_b stay zero-initialized at the block start. */
        float *f1w = bp + 6u * H * H + 6u * H;
        float *f1b = f1w + H * H;
        float *f2w = f1b + H;
        (void)f2w;
        rf_fill_uniform(f1w, H * H, &rng, s_h);
        rf_fill_uniform(f2w, H * H, &rng, s_h);
    }
    rf_fill_uniform(head->params + head->off_out_w, D * H, &rng, s_h);
    /* out_ada and skip_w are zero-initialized. */
    for (size_t i = 0u; i < head->n_params; i++) {
        if (!isfinite(head->params[i])) {
            wubu_rectified_flow_head_free(head);
            return -1;
        }
    }
    return 0;
}

void wubu_rectified_flow_head_free(WuBuRectifiedFlowHead *head)
{
    if (!head) return;
    free(head->params);
    memset(head, 0, sizeof(*head));
}

static WuBuRFWorkspace *rf_work_alloc(const WuBuRectifiedFlowHead *head)
{
    if (!head || !head->params) return NULL;
    WuBuRFWorkspace *ws = (WuBuRFWorkspace *)calloc(1u, sizeof(*ws));
    if (!ws) return NULL;
    const uint32_t D  = head->cfg.dim;
    const uint32_t H  = head->cfg.hidden;
    const uint32_t NB = head->cfg.n_blocks;
    const uint32_t C  = 2u * head->cfg.n_freq + head->cfg.cond_dim;
    ws->dim = D;
    ws->hidden = H;
    ws->n_blocks = NB;
    ws->cond_dim = head->cfg.cond_dim;
    ws->n_freq = head->cfg.n_freq;
    ws->cond_in = C;

    size_t total = (size_t)2u * C + (size_t)32u * H +
                   (size_t)NB * (size_t)16u * H + (size_t)4u * NB + 16u;
    float *buf = (float *)calloc(total, sizeof(float));
    if (!buf) { free(ws); return NULL; }
    float *cur = buf;
    ws->cin    = rf_take(&cur, C);
    ws->c1_pre = rf_take(&cur, H);
    ws->c1     = rf_take(&cur, H);
    ws->c2_pre = rf_take(&cur, H);
    ws->c2     = rf_take(&cur, H);
    ws->u0     = rf_take(&cur, H);
    ws->mod    = rf_take(&cur, (size_t)NB * 6u * H);
    ws->z1n    = rf_take(&cur, (size_t)NB * H);
    ws->pre1   = rf_take(&cur, (size_t)NB * H);
    ws->a1     = rf_take(&cur, (size_t)NB * H);
    ws->umid   = rf_take(&cur, (size_t)NB * H);
    ws->z2n    = rf_take(&cur, (size_t)NB * H);
    ws->pre2   = rf_take(&cur, (size_t)NB * H);
    ws->a2     = rf_take(&cur, (size_t)NB * H);
    ws->unext  = rf_take(&cur, (size_t)NB * H);
    ws->z1     = rf_take(&cur, (size_t)NB * H);
    ws->z2     = rf_take(&cur, (size_t)NB * H);
    ws->mean1  = rf_take(&cur, NB);
    ws->inv1   = rf_take(&cur, NB);
    ws->mean2  = rf_take(&cur, NB);
    ws->inv2   = rf_take(&cur, NB);
    ws->out_zfn = rf_take(&cur, H);
    ws->out_zfm = rf_take(&cur, H);
    ws->out_mean = rf_take(&cur, 1u);
    ws->out_inv  = rf_take(&cur, 1u);
    ws->tmp1   = rf_take(&cur, H);
    ws->tmp2   = rf_take(&cur, H);
    ws->out_mod = rf_take(&cur, (size_t)2u * H);
    ws->bwd    = rf_take(&cur, (size_t)16u * H + C);
    return ws;
}

static void rf_work_free(WuBuRFWorkspace *ws)
{
    if (!ws) return;
    free(ws->cin);
    free(ws);
}

static int rf_forward_cache(const WuBuRectifiedFlowHead *head,
                            const float *x, double t, const float *cond,
                            WuBuRFWorkspace *ws, float *v_out)
{
    if (!head || !head->params || !x || !ws || !v_out || !isfinite(t))
        return -1;
    const uint32_t D  = head->cfg.dim;
    const uint32_t H  = head->cfg.hidden;
    const uint32_t NB = head->cfg.n_blocks;
    const uint32_t F  = head->cfg.n_freq;
    const uint32_t C  = ws->cond_in;
    const float *p = head->params;

    for (uint32_t k = 0u; k < F; k++) {
        double ang = WUBU_RF_TWO_PI * (double)(k + 1u) * t;
        ws->cin[2u * k] = (float)sin(ang);
        ws->cin[2u * k + 1u] = (float)cos(ang);
    }
    if (head->cfg.cond_dim > 0u) {
        if (!cond) return -1;
        memcpy(ws->cin + 2u * F, cond,
               (size_t)head->cfg.cond_dim * sizeof(float));
    }
    for (uint32_t i = 0u; i < C; i++) {
        if (!isfinite(ws->cin[i])) return -1;
    }

    rf_matvec(p + head->off_cond_w1, ws->cin, p + head->off_cond_b1,
              ws->c1_pre, H, C);
    for (uint32_t i = 0u; i < H; i++) ws->c1[i] = rf_silu(ws->c1_pre[i]);
    rf_matvec(p + head->off_cond_w2, ws->c1, p + head->off_cond_b2,
              ws->c2_pre, H, H);
    for (uint32_t i = 0u; i < H; i++) ws->c2[i] = rf_silu(ws->c2_pre[i]);

    rf_matvec(p + head->off_in_w, x, p + head->off_in_b, ws->u0, H, D);

    for (uint32_t b = 0u; b < NB; b++) {
        const float *bp = p + head->off_blocks + (size_t)b * head->block_stride;
        const float *ada_w = bp;
        const float *ada_b = bp + 6u * H * H;
        const float *f1_w  = ada_b + 6u * H;
        const float *f1_b  = f1_w + H * H;
        const float *f2_w  = f1_b + H;
        const float *f2_b  = f2_w + H * H;
        float *mod = ws->mod + (size_t)b * 6u * H;
        rf_matvec(ada_w, ws->c2, ada_b, mod, 6u * H, H);
        const float *u_prev = (b == 0u) ? ws->u0
                                        : ws->unext + (size_t)(b - 1u) * H;
        float *z1n = ws->z1n + (size_t)b * H;
        float *pre1 = ws->pre1 + (size_t)b * H;
        float *a1 = ws->a1 + (size_t)b * H;
        float *umid = ws->umid + (size_t)b * H;
        float *z2n = ws->z2n + (size_t)b * H;
        float *pre2 = ws->pre2 + (size_t)b * H;
        float *a2 = ws->a2 + (size_t)b * H;
        float *unext = ws->unext + (size_t)b * H;
        float *z1 = ws->z1 + (size_t)b * H;
        float *z2 = ws->z2 + (size_t)b * H;

        rf_layernorm_fwd(u_prev, H, z1n, &ws->mean1[b], &ws->inv1[b]);
        const float *sh1 = mod;
        const float *sc1 = mod + H;
        const float *g1  = mod + 2u * H;
        const float *sh2 = mod + 3u * H;
        const float *sc2 = mod + 4u * H;
        const float *g2  = mod + 5u * H;
        for (uint32_t i = 0u; i < H; i++)
            z1[i] = z1n[i] * (1.0f + sc1[i]) + sh1[i];
        rf_matvec(f1_w, z1, f1_b, pre1, H, H);
        for (uint32_t i = 0u; i < H; i++) a1[i] = rf_silu(pre1[i]);
        for (uint32_t i = 0u; i < H; i++)
            umid[i] = u_prev[i] + g1[i] * a1[i];

        rf_layernorm_fwd(umid, H, z2n, &ws->mean2[b], &ws->inv2[b]);
        for (uint32_t i = 0u; i < H; i++)
            z2[i] = z2n[i] * (1.0f + sc2[i]) + sh2[i];
        rf_matvec(f2_w, z2, f2_b, pre2, H, H);
        for (uint32_t i = 0u; i < H; i++) a2[i] = pre2[i];
        for (uint32_t i = 0u; i < H; i++)
            unext[i] = umid[i] + g2[i] * a2[i];
    }

    const float *u_final = ws->unext + (size_t)(NB - 1u) * H;
    rf_layernorm_fwd(u_final, H, ws->out_zfn, ws->out_mean, ws->out_inv);
    rf_matvec(p + head->off_out_ada_w, ws->c2, p + head->off_out_ada_b,
              ws->out_mod, 2u * H, H);
    const float *osh = ws->out_mod;
    const float *osc = ws->out_mod + H;
    for (uint32_t i = 0u; i < H; i++)
        ws->out_zfm[i] = ws->out_zfn[i] * (1.0f + osc[i]) + osh[i];

    rf_matvec(p + head->off_out_w, ws->out_zfm, p + head->off_out_b,
              v_out, D, H);
    const float *skip = p + head->off_skip_w;
    for (uint32_t i = 0u; i < D; i++) v_out[i] += skip[i] * x[i];
    for (uint32_t i = 0u; i < D; i++) {
        if (!isfinite(v_out[i])) return -1;
    }
    return 0;
}

static void rf_backward(const WuBuRectifiedFlowHead *head,
                        const WuBuRFWorkspace *ws, const float *x,
                        const float *dv, float *dx_out, float *dcond_out,
                        float *grad_params)
{
    const uint32_t D  = head->cfg.dim;
    const uint32_t H  = head->cfg.hidden;
    const uint32_t NB = head->cfg.n_blocks;
    const uint32_t F  = head->cfg.n_freq;
    const uint32_t C  = ws->cond_in;
    const float *p = head->params;
    float *bwd = ws->bwd;
    float *du   = bwd;
    float *dc2  = du + H;
    float *dc1  = dc2 + H;
    float *dcin = dc1 + H;
    float *dmod = dcin + C;
    float *dln  = dmod + 6u * H;
    float *dz   = dln + H;
    float *dpre = dz + H;
    float *dgate = dpre + H;

    if (dx_out) {
        const float *skip = p + head->off_skip_w;
        for (uint32_t i = 0u; i < D; i++) dx_out[i] = dv[i] * skip[i];
    }
    /* Final output projection + adaLN. */
    float *g_out_w = grad_params + head->off_out_w;
    float *g_out_b = grad_params + head->off_out_b;
    float *g_skip  = grad_params + head->off_skip_w;
    float *g_out_ada_w = grad_params + head->off_out_ada_w;
    float *g_out_ada_b = grad_params + head->off_out_ada_b;
    for (uint32_t i = 0u; i < D; i++) {
        g_out_b[i] = dv[i];
        g_skip[i] = dv[i] * x[i];
        for (uint32_t j = 0u; j < H; j++)
            g_out_w[(size_t)i * H + j] = dv[i] * ws->out_zfm[j];
    }
    for (uint32_t i = 0u; i < H; i++) dz[i] = 0.0f;
    for (uint32_t i = 0u; i < D; i++) {
        const float *row = p + head->off_out_w + (size_t)i * H;
        double d = (double)dv[i];
        for (uint32_t j = 0u; j < H; j++)
            dz[j] += (float)(d * (double)row[j]);
    }
    for (uint32_t j = 0u; j < H; j++) {
        float dscale = dz[j] * ws->out_zfn[j];
        float dshift = dz[j];
        g_out_ada_b[j] = dshift;
        g_out_ada_b[H + j] = dscale;
        for (uint32_t k = 0u; k < H; k++) {
            g_out_ada_w[(size_t)j * H + k] = dshift * ws->c2[k];
            g_out_ada_w[(size_t)(H + j) * H + k] = dscale * ws->c2[k];
        }
        dgate[j] = dz[j] * (1.0f + ws->out_mod[H + j]);
    }
    rf_layernorm_bwd(dgate, ws->out_zfn, H, ws->out_inv[0], du);
    for (uint32_t k = 0u; k < H; k++) {
        double acc = 0.0;
        const float *ow = p + head->off_out_ada_w;
        for (uint32_t j = 0u; j < H; j++) {
            acc += (double)g_out_ada_b[j] * (double)ow[(size_t)j * H + k];
            acc += (double)g_out_ada_b[H + j] *
                   (double)ow[(size_t)(H + j) * H + k];
        }
        dc2[k] = (float)acc;
    }

    for (int bi = (int)NB - 1; bi >= 0; bi--) {
        const size_t b = (size_t)bi;
        const float *bp = p + head->off_blocks + b * head->block_stride;
        float *gp = grad_params + head->off_blocks + b * head->block_stride;
        const float *ada_w = bp;
        const float *ada_b = bp + 6u * H * H;
        float *g_ada_w = gp;
        float *g_ada_b = gp + 6u * H * H;
        const float *f1_w = ada_b + 6u * H;
        const float *f1_b = f1_w + H * H;
        const float *f2_w = f1_b + H;
        float *g_f1_w = g_ada_b + 6u * H;
        float *g_f1_b = g_f1_w + H * H;
        float *g_f2_w = g_f1_b + H;
        float *g_f2_b = g_f2_w + H * H;
        const float *mod = ws->mod + b * 6u * H;
        const float *z1n = ws->z1n + b * H;
        const float *pre1 = ws->pre1 + b * H;
        const float *a1 = ws->a1 + b * H;
        const float *umid = ws->umid + b * H;
        const float *z2n = ws->z2n + b * H;
        const float *a2 = ws->a2 + b * H;
        const float *z1 = ws->z1 + b * H;
        const float *z2 = ws->z2 + b * H;
        const float *sh1 = mod;
        const float *sc1 = mod + H;
        const float *g1  = mod + 2u * H;
        const float *sh2 = mod + 3u * H;
        const float *sc2 = mod + 4u * H;
        const float *g2  = mod + 5u * H;
        (void)sh1; (void)sh2; (void)umid;

        /* u_next = u_mid + g2 * a2 */
        for (uint32_t i = 0u; i < H; i++) {
            dgate[i] = du[i] * a2[i];
            dz[i] = du[i] * g2[i];
        }
        for (uint32_t i = 0u; i < H; i++) {
            g_f2_b[i] = dz[i];
            const float *row = f2_w + (size_t)i * H;
            for (uint32_t j = 0u; j < H; j++) {
                g_f2_w[(size_t)i * H + j] = dz[i] * z2[j];
                (void)row;
            }
        }
        for (uint32_t i = 0u; i < H; i++) dpre[i] = 0.0f;
        for (uint32_t i = 0u; i < H; i++) {
            const float *row = f2_w + (size_t)i * H;
            double d = (double)dz[i];
            for (uint32_t j = 0u; j < H; j++)
                dpre[j] += (float)(d * (double)row[j]);
        }
        /* z2 = z2n * (1+sc2) + sh2 */
        float *mod_grad = dmod;
        for (uint32_t j = 0u; j < H; j++) {
            mod_grad[3u * H + j] = dpre[j];
            mod_grad[4u * H + j] = dpre[j] * z2n[j];
            mod_grad[5u * H + j] = dgate[j];
            dln[j] = dpre[j] * (1.0f + sc2[j]);
        }
        rf_layernorm_bwd(dln, z2n, H, ws->inv2[b], dz);
        for (uint32_t i = 0u; i < H; i++) du[i] += dz[i];

        /* u_mid = u + g1 * a1 */
        for (uint32_t i = 0u; i < H; i++) {
            mod_grad[2u * H + i] = du[i] * a1[i];
            dpre[i] = du[i] * g1[i] * rf_silu_grad(pre1[i]);
        }
        for (uint32_t i = 0u; i < H; i++) {
            g_f1_b[i] = dpre[i];
            for (uint32_t j = 0u; j < H; j++)
                g_f1_w[(size_t)i * H + j] = dpre[i] * z1[j];
        }
        for (uint32_t i = 0u; i < H; i++) dz[i] = 0.0f;
        for (uint32_t i = 0u; i < H; i++) {
            const float *row = f1_w + (size_t)i * H;
            double d = (double)dpre[i];
            for (uint32_t j = 0u; j < H; j++)
                dz[j] += (float)(d * (double)row[j]);
        }
        for (uint32_t j = 0u; j < H; j++) {
            mod_grad[j] = dz[j];
            mod_grad[H + j] = dz[j] * z1n[j];
            dln[j] = dz[j] * (1.0f + sc1[j]);
        }
        rf_layernorm_bwd(dln, z1n, H, ws->inv1[b], dz);
        for (uint32_t i = 0u; i < H; i++) du[i] += dz[i];

        /* AdaLN projection: mod = ada_w * c2 + ada_b */
        for (uint32_t i = 0u; i < 6u * H; i++) {
            g_ada_b[i] = mod_grad[i];
            for (uint32_t k = 0u; k < H; k++)
                g_ada_w[(size_t)i * H + k] = mod_grad[i] * ws->c2[k];
        }
        for (uint32_t k = 0u; k < H; k++) {
            double acc = 0.0;
            for (uint32_t i = 0u; i < 6u * H; i++)
                acc += (double)mod_grad[i] *
                       (double)ada_w[(size_t)i * H + k];
            dc2[k] += (float)acc;
        }
    }

    /* Input projection u0 = in_w * x + in_b */
    float *g_in_w = grad_params + head->off_in_w;
    float *g_in_b = grad_params + head->off_in_b;
    for (uint32_t i = 0u; i < H; i++) {
        g_in_b[i] = du[i];
        for (uint32_t j = 0u; j < D; j++)
            g_in_w[(size_t)i * D + j] = du[i] * x[j];
    }
    if (dx_out) {
        for (uint32_t j = 0u; j < D; j++) {
            double acc = 0.0;
            for (uint32_t i = 0u; i < H; i++)
                acc += (double)du[i] * (double)p[head->off_in_w + (size_t)i * D + j];
            dx_out[j] += (float)acc;
        }
    }

    /* Condition encoder: c2 = silu(c2_pre), c1 = silu(c1_pre). */
    float *g_c1w = grad_params + head->off_cond_w1;
    float *g_c1b = grad_params + head->off_cond_b1;
    float *g_c2w = grad_params + head->off_cond_w2;
    float *g_c2b = grad_params + head->off_cond_b2;
    for (uint32_t i = 0u; i < H; i++)
        dpre[i] = dc2[i] * rf_silu_grad(ws->c2_pre[i]);
    for (uint32_t i = 0u; i < H; i++) {
        g_c2b[i] = dpre[i];
        for (uint32_t j = 0u; j < H; j++)
            g_c2w[(size_t)i * H + j] = dpre[i] * ws->c1[j];
    }
    for (uint32_t j = 0u; j < H; j++) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < H; i++)
            acc += (double)dpre[i] *
                   (double)p[head->off_cond_w2 + (size_t)i * H + j];
        dc1[j] = (float)acc;
    }
    for (uint32_t i = 0u; i < H; i++)
        dpre[i] = dc1[i] * rf_silu_grad(ws->c1_pre[i]);
    for (uint32_t i = 0u; i < H; i++) {
        g_c1b[i] = dpre[i];
        for (uint32_t j = 0u; j < C; j++)
            g_c1w[(size_t)i * C + j] = dpre[i] * ws->cin[j];
    }
    if (dcond_out && head->cfg.cond_dim > 0u) {
        for (uint32_t j = 0u; j < head->cfg.cond_dim; j++) {
            double acc = 0.0;
            for (uint32_t i = 0u; i < H; i++)
                acc += (double)dpre[i] *
                       (double)p[head->off_cond_w1 + (size_t)i * C +
                                 (size_t)(2u * F + j)];
            dcond_out[j] = (float)acc;
        }
    }
}

int wubu_rectified_flow_velocity(const WuBuRectifiedFlowHead *head,
                                 const float *x_t, double t,
                                 const float *cond, float *v_out)
{
    if (!head || !head->params || !x_t || !v_out) return -1;
    WuBuRFWorkspace *ws = rf_work_alloc(head);
    if (!ws) return -1;
    int rc = rf_forward_cache(head, x_t, t, cond, ws, v_out);
    rf_work_free(ws);
    return rc;
}

double wubu_rectified_flow_loss_grad(const WuBuRectifiedFlowHead *head,
                                     const float *x0, const float *x1,
                                     double t, const float *cond,
                                     float *d_x0, float *d_x1, float *d_cond,
                                     float *grad_params)
{
    if (!head || !head->params || !x0 || !x1 || !isfinite(t) ||
        (head->cfg.cond_dim > 0u && !cond)) return NAN;
    const uint32_t D = head->cfg.dim;
    WuBuRFWorkspace *ws = rf_work_alloc(head);
    if (!ws) return NAN;
    float *xt = (float *)malloc((size_t)D * sizeof(float));
    float *v = (float *)malloc((size_t)D * sizeof(float));
    float *dv = (float *)malloc((size_t)D * sizeof(float));
    float *dx = d_x0 || d_x1 ? (float *)malloc((size_t)D * sizeof(float)) : NULL;
    if (!xt || !v || !dv || ((d_x0 || d_x1) && !dx)) {
        free(xt); free(v); free(dv); free(dx);
        rf_work_free(ws);
        return NAN;
    }
    memset(xt, 0, (size_t)D * sizeof(float));
    for (uint32_t i = 0u; i < D; i++) {
        if (!isfinite(x0[i]) || !isfinite(x1[i])) {
            free(xt); free(v); free(dv); free(dx);
            rf_work_free(ws);
            return NAN;
        }
        xt[i] = (float)((1.0 - t) * (double)x0[i] + t * (double)x1[i]);
    }
    if (rf_forward_cache(head, xt, t, cond, ws, v) != 0) {
        free(xt); free(v); free(dv); free(dx);
        rf_work_free(ws);
        return NAN;
    }
    double loss = 0.0;
    for (uint32_t i = 0u; i < D; i++) {
        double target = (double)x1[i] - (double)x0[i];
        double diff = (double)v[i] - target;
        loss += diff * diff;
        dv[i] = (float)(2.0 * diff);
    }
    if (d_x0 || d_x1 || d_cond || grad_params) {
        float *dummy = NULL;
        float *gp = grad_params;
        if (!gp) {
            dummy = (float *)calloc(head->n_params, sizeof(float));
            gp = dummy;
        }
        if (gp) rf_backward(head, ws, xt, dv, dx, d_cond, gp);
        free(dummy);
        if (d_x0 || d_x1) {
            for (uint32_t i = 0u; i < D; i++) {
                float dxt = dx[i];
                if (d_x0) d_x0[i] = (float)((1.0 - t) * (double)dxt + (double)dv[i]);
                if (d_x1) d_x1[i] = (float)(t * (double)dxt - (double)dv[i]);
            }
        }
    }
    free(xt); free(v); free(dv); free(dx);
    rf_work_free(ws);
    return isfinite(loss) ? loss : NAN;
}

static int rf_step_update(WuBuRectifiedFlowHead *head, const float *x1,
                          const float *cond, uint64_t *rng,
                          float *grad_params, float *x0, double *loss_out)
{
    if (!head || !head->params || !x1 || !rng || !grad_params) return -1;
    if (head->cfg.cond_dim > 0u && !cond) return -1;
    uint32_t D = head->cfg.dim;
    if (head->cfg.train_t_max <= head->cfg.t_min) return -1;
    double r = (double)(wubu_vision_splitmix64(rng) >> 11) /
               9007199254740992.0;
    double t = (double)head->cfg.t_min +
               r * ((double)head->cfg.train_t_max - (double)head->cfg.t_min);
    rf_random_normal(x0, (size_t)D, rng);
    double loss = wubu_rectified_flow_loss_grad(head, x0, x1, t, cond,
                                                NULL, NULL, NULL, grad_params);
    if (!isfinite(loss)) return -1;
    double gnorm2 = 0.0;
    for (size_t i = 0u; i < head->n_params; i++) {
        double g = (double)grad_params[i];
        if (!isfinite(g)) return -1;
        gnorm2 += g * g;
    }
    double gscale = 1.0;
    if (head->cfg.grad_clip > 0.0f && gnorm2 > 0.0) {
        double gnorm = sqrt(gnorm2);
        if (gnorm > (double)head->cfg.grad_clip)
            gscale = (double)head->cfg.grad_clip / gnorm;
    }
    float lr = head->cfg.lr;
    float wd = head->cfg.weight_decay;
    for (size_t i = 0u; i < head->n_params; i++) {
        double g = (double)grad_params[i] * gscale;
        double v = (double)head->params[i];
        double nv = v - (double)lr * (g + (double)wd * v);
        if (!isfinite(nv)) return -1;
        head->params[i] = (float)nv;
    }
    if (loss_out) *loss_out = loss;
    return 0;
}

int wubu_rectified_flow_train_step(WuBuRectifiedFlowHead *head,
                                   const float *x1, const float *cond,
                                   uint64_t *rng, double *loss_out)
{
    if (!head || !head->params || !x1 || !rng) return -1;
    float *grad = (float *)calloc(head->n_params, sizeof(float));
    float *x0 = (float *)malloc((size_t)head->cfg.dim * sizeof(float));
    if (!grad || !x0) {
        free(grad); free(x0);
        return -1;
    }
    int rc = rf_step_update(head, x1, cond, rng, grad, x0, loss_out);
    free(grad); free(x0);
    return rc;
}

int wubu_rectified_flow_fit(WuBuRectifiedFlowHead *head,
                            const float *x1, const float *cond,
                            uint32_t n_steps, uint64_t seed, double *loss_out)
{
    if (!head || !head->params || !x1 || n_steps == 0u) return -1;
    float *grad = (float *)calloc(head->n_params, sizeof(float));
    float *x0 = (float *)malloc((size_t)head->cfg.dim * sizeof(float));
    if (!grad || !x0) {
        free(grad); free(x0);
        return -1;
    }
    uint64_t rng = seed ? seed : (head->cfg.seed ? head->cfg.seed : 1u);
    double last = 0.0;
    int rc = 0;
    for (uint32_t s = 0u; s < n_steps; s++) {
        rc = rf_step_update(head, x1, cond, &rng, grad, x0, &last);
        if (rc != 0) break;
    }
    if (loss_out) *loss_out = last;
    free(grad); free(x0);
    return rc;
}

int wubu_rectified_flow_sample(const WuBuRectifiedFlowHead *head,
                               const float *x_init, const float *cond,
                               uint32_t n_steps, uint32_t integrator,
                               float *x_out)
{
    if (!head || !head->params || !x_init || !x_out) return -1;
    if (head->cfg.cond_dim > 0u && !cond) return -1;
    uint32_t steps = n_steps ? n_steps : (head->cfg.steps ? head->cfg.steps : 50u);
    if (steps == 0u || steps > 4096u) return -1;
    if (integrator > 1u) return -1;
    const uint32_t D = head->cfg.dim;
    float *v0 = (float *)malloc((size_t)D * sizeof(float));
    float *v1 = (float *)malloc((size_t)D * sizeof(float));
    float *xp = (float *)malloc((size_t)D * sizeof(float));
    if (!v0 || !v1 || !xp) {
        free(v0); free(v1); free(xp);
        return -1;
    }
    memcpy(x_out, x_init, (size_t)D * sizeof(float));
    for (uint32_t i = 0u; i < D; i++) {
        if (!isfinite(x_out[i])) {
            free(v0); free(v1); free(xp);
            return -1;
        }
    }
    const double span = (double)head->cfg.t_max - (double)head->cfg.t_min;
    const double dt = span / (double)steps;
    WuBuRFWorkspace *ws = rf_work_alloc(head);
    if (!ws) {
        free(v0); free(v1); free(xp);
        return -1;
    }
    for (uint32_t s = 0u; s < steps; s++) {
        double t = (double)head->cfg.t_min + dt * (double)s;
        int f0 = rf_forward_cache(head, x_out, t, cond, ws, v0);
        if (f0 != 0) {
            rf_work_free(ws);
            free(v0); free(v1); free(xp);
            return -1;
        }
        if (integrator == WUBU_RECTIFIED_FLOW_EULER) {
            for (uint32_t i = 0u; i < D; i++)
                x_out[i] = (float)((double)x_out[i] + dt * (double)v0[i]);
        } else {
            for (uint32_t i = 0u; i < D; i++)
                xp[i] = (float)((double)x_out[i] + dt * (double)v0[i]);
            if (rf_forward_cache(head, xp, t + dt, cond, ws, v1) != 0) {
                rf_work_free(ws);
                free(v0); free(v1); free(xp);
                return -1;
            }
            for (uint32_t i = 0u; i < D; i++)
                x_out[i] = (float)((double)x_out[i] +
                                   0.5 * dt * ((double)v0[i] + (double)v1[i]));
        }
        for (uint32_t i = 0u; i < D; i++) {
            if (!isfinite(x_out[i])) {
                rf_work_free(ws);
                free(v0); free(v1); free(xp);
                return -1;
            }
        }
    }
    rf_work_free(ws);
    free(v0); free(v1); free(xp);
    return 0;
}

int wubu_rectified_flow_synth_rgb(const WuBuRectifiedFlowHead *head,
                                  const float *x_init, const float *cond,
                                  uint32_t n_steps, uint32_t integrator,
                                  float *rgb_out)
{
    if (!head || !rgb_out) return -1;
    if (wubu_rectified_flow_sample(head, x_init, cond, n_steps, integrator,
                                   rgb_out) != 0) return -1;
    for (uint32_t i = 0u; i < head->cfg.dim; i++) {
        float v = rgb_out[i];
        if (!isfinite(v)) return -1;
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        rgb_out[i] = v;
    }
    return 0;
}

int wubu_rectified_flow_synth_png(const WuBuRectifiedFlowHead *head,
                                  const float *x_init, const float *cond,
                                  uint32_t n_steps, uint32_t integrator,
                                  uint8_t *png_out, size_t png_cap,
                                  size_t *png_len)
{
    if (!head || !png_out || !png_len) return -1;
    uint32_t H = head->cfg.image_h;
    uint32_t W = head->cfg.image_w;
    if ((H == 0u) != (W == 0u)) {
        if (head->cfg.dim % 3u != 0u) return -1;
        uint32_t pixels = head->cfg.dim / 3u;
        if (H == 0u) {
            if (pixels == 0u || (pixels % W) != 0u) return -1;
            H = pixels / W;
        } else {
            if (pixels == 0u || (pixels % H) != 0u) return -1;
            W = pixels / H;
        }
    }
    if (H == 0u || W == 0u) {
        if (head->cfg.dim % 3u != 0u) return -1;
        uint32_t pixels = head->cfg.dim / 3u;
        uint32_t side = (uint32_t)sqrt((double)pixels);
        if ((uint64_t)side * side != (uint64_t)pixels) return -1;
        H = W = side;
    }
    if ((uint64_t)H * W * 3u != (uint64_t)head->cfg.dim) return -1;
    float *rgb = (float *)malloc((size_t)head->cfg.dim * sizeof(float));
    uint8_t *rgb8 = (uint8_t *)malloc((size_t)head->cfg.dim);
    if (!rgb || !rgb8) {
        free(rgb); free(rgb8);
        return -1;
    }
    int rc = wubu_rectified_flow_synth_rgb(head, x_init, cond, n_steps,
                                           integrator, rgb);
    if (rc == 0) {
        for (size_t i = 0u; i < (size_t)head->cfg.dim; i++)
            rgb8[i] = (uint8_t)(rgb[i] * 255.0f + 0.5f);
        rc = wubu_zephyr_png_encode_rgb8(rgb8, H, W, png_out, png_cap,
                                         png_len);
    }
    free(rgb); free(rgb8);
    return rc;
}

static void rf_zephyr_microtile(WuBuZephyrCfg *zcfg, uint32_t tile_res,
                                uint32_t sample_rate, uint32_t duration_ms)
{
    wubu_zephyr_microtile_cfg(zcfg, sample_rate ? sample_rate : 16000u,
                              duration_ms ? duration_ms : 250u, tile_res);
}

int wubu_rectified_flow_synth_zephyr_tile(const WuBuRectifiedFlowHead *head,
                                          const float *x_init, const float *cond,
                                          uint32_t n_steps, uint32_t integrator,
                                          uint32_t tile_res,
                                          uint32_t sample_rate,
                                          uint32_t duration_ms,
                                          uint8_t *tile_rgb8_out,
                                          float *pcm_out, size_t pcm_cap,
                                          size_t *pcm_written)
{
    if (!head || !tile_rgb8_out || !pcm_out || pcm_cap == 0u) return -1;
    WuBuZephyrCfg zcfg;
    rf_zephyr_microtile(&zcfg, tile_res, sample_rate, duration_ms);
    if (zcfg.res != tile_res) return -1;
    const uint64_t tile_n = (uint64_t)tile_res * tile_res * 3u;
    const uint64_t n_samples = (uint64_t)((double)zcfg.sample_rate *
                                          (double)zcfg.duration_secs);
    if (n_samples == 0u) return -1;
    int rc = -1;
    if ((uint64_t)head->cfg.dim == n_samples) {
        /* Continuous waveform mode: the flow head synthesizes PCM, which the
         * committed WuBuZephyr STFT codec packs into a phase-accurate tile. */
        float *wave = (float *)malloc((size_t)n_samples * sizeof(float));
        if (!wave) return -1;
        rc = wubu_rectified_flow_sample(head, x_init, cond, n_steps,
                                        integrator, wave);
        if (rc == 0) {
            for (uint64_t i = 0u; i < n_samples; i++) {
                float v = wave[i];
                if (!isfinite(v)) { rc = -1; break; }
                if (v < -1.0f) v = -1.0f;
                if (v > 1.0f) v = 1.0f;
                wave[i] = v;
            }
        }
        if (rc == 0) {
            rc = wubu_zephyr_encode_rgb(&zcfg, wave, (size_t)n_samples,
                                        tile_rgb8_out);
        }
        free(wave);
    } else if ((uint64_t)head->cfg.dim == tile_n) {
        /* Direct tile mode: sample the tile pixel field, then stamp the valid
         * ZS header/peak bar.  Decoding still verifies the packed STFT stream. */
        float *tilef = (float *)malloc((size_t)head->cfg.dim * sizeof(float));
        if (!tilef) return -1;
        rc = wubu_rectified_flow_synth_rgb(head, x_init, cond, n_steps,
                                           integrator, tilef);
        if (rc == 0) {
            for (size_t i = 0u; i < (size_t)head->cfg.dim; i++)
                tile_rgb8_out[i] = (uint8_t)(tilef[i] * 255.0f + 0.5f);
            rc = wubu_zephyr_enforce_header_peak(&zcfg, 0.5f, tile_rgb8_out);
        }
        free(tilef);
    } else {
        return -1;
    }
    if (rc != 0) return -1;

    size_t written = 0u;
    rc = wubu_zephyr_decode_rgb(&zcfg, tile_rgb8_out, pcm_out, pcm_cap,
                                &written);
    if (rc != 0 || written == 0u) return -1;
    for (size_t i = 0u; i < written; i++) {
        if (!isfinite(pcm_out[i])) return -1;
    }
    if (pcm_written) *pcm_written = written;
    return 0;
}

int wubu_rectified_flow_zephyr_roundtrip_snr(const uint8_t *tile_rgb8,
                                             uint32_t tile_res,
                                             uint32_t sample_rate,
                                             uint32_t duration_ms,
                                             double *snr_db_out)
{
    if (!tile_rgb8 || !snr_db_out || tile_res < 64u) return -1;
    WuBuZephyrCfg zcfg;
    rf_zephyr_microtile(&zcfg, tile_res, sample_rate, duration_ms);
    if (zcfg.res != tile_res) return -1;
    size_t n_expected = (size_t)((double)zcfg.sample_rate *
                                 (double)zcfg.duration_secs);
    if (n_expected == 0u) n_expected = 1u;
    size_t tile_bytes = (size_t)tile_res * (size_t)tile_res * 3u;
    float *pcm1 = (float *)calloc(n_expected, sizeof(float));
    float *pcm2 = (float *)calloc(n_expected, sizeof(float));
    uint8_t *tile2 = (uint8_t *)calloc(tile_bytes, 1u);
    if (!pcm1 || !pcm2 || !tile2) {
        free(pcm1); free(pcm2); free(tile2);
        return -1;
    }
    size_t w1 = 0u, w2 = 0u;
    int rc = wubu_zephyr_decode_rgb(&zcfg, tile_rgb8, pcm1, n_expected, &w1);
    if (rc == 0 && w1 > 0u) {
        rc = wubu_zephyr_encode_rgb(&zcfg, pcm1, w1, tile2);
    } else {
        rc = -1;
    }
    if (rc == 0) {
        rc = wubu_zephyr_decode_rgb(&zcfg, tile2, pcm2, n_expected, &w2);
    }
    if (rc == 0 && w1 > 0u && w2 > 0u) {
        size_t n = w1 < w2 ? w1 : w2;
        for (size_t i = 0u; i < n; i++) {
            if (!isfinite(pcm1[i]) || !isfinite(pcm2[i])) { rc = -1; break; }
        }
        if (rc == 0) {
            double snr = wubu_zephyr_snr_db(pcm1, pcm2, n);
            if (!isfinite(snr)) rc = -1;
            else *snr_db_out = snr;
        }
    }
    free(pcm1); free(pcm2); free(tile2);
    return rc;
}