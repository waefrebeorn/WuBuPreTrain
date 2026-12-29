#ifndef WUBU_VISION_H
#define WUBU_VISION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * OMNI-021: WuBuZephyr zero-dependency PNG RGB8 reader/writer
 * =========================================================================
 * Pure C11 PNG datastream subset for Omni WuBu visuals:
 *   - 8-bit truecolour RGB (colour type 2), non-interlaced
 *   - RFC 1950 zlib wrapper around RFC 1951 DEFLATE
 *   - adaptive scanline filtering None / Sub / Up / Average / Paeth
 *   - IEEE CRC-32 per chunk and Adler-32 for the zlib stream
 * The encoder emits LZ77 + fixed-Huffman DEFLATE blocks; the decoder accepts
 * stored, fixed-Huffman and dynamic-Huffman blocks.
 */

/* Upper bound (in bytes) for an encoded H x W RGB8 PNG. 0 on invalid dims. */
size_t wubu_zephyr_png_rgb8_cap(uint32_t H, uint32_t W);

/* Encode RGB8 pixels (row-major [H][W][3]) as a lossless PNG.
 * Returns 0 on success, -1 on invalid arguments or undersized output. */
int wubu_zephyr_png_encode_rgb8(const uint8_t *rgb, uint32_t H, uint32_t W,
                                uint8_t *out, size_t out_cap, size_t *out_len);

/* Decode an 8-bit RGB non-interlaced PNG. Allocates *rgb_out ([H][W][3]);
 * caller frees with free(). Returns 0 on success, -1 on malformed input. */
int wubu_zephyr_png_decode_rgb8(const uint8_t *png, size_t png_len,
                                uint8_t **rgb_out, uint32_t *H, uint32_t *W);

/* =========================================================================
 * OMNI-021: Pure-C11 2D pixel-space patch decoder
 * =========================================================================
 * Maps generated patch latents ([rows*cols] patches of [patch_size]^2
 * channel-last pixels) back to pixel space using either
 *   - pure pixel-shuffle (depth-to-space) by shuffle_r, or
 *   - a transposed convolution with stride shuffle_r and kernel conv_k
 *     producing RGB pixels directly.
 * Outputs float RGB in [0,1] or RGB8, and can emit a lossless PNG directly.
 */

typedef struct {
    uint32_t patch_size;   /* spatial size (height and width) of each patch */
    uint32_t rows;         /* patch grid rows                              */
    uint32_t cols;         /* patch grid columns                           */
    uint32_t out_channels; /* RGB = 3                                      */
    uint32_t shuffle_r;    /* pixel-shuffle / transposed-conv stride       */
    uint32_t conv_k;       /* transposed-conv kernel (0 = pure shuffle)    */
    uint32_t in_channels;  /* latent channels/pixel (0 = auto)             */
    uint64_t seed;         /* deterministic weight init seed               */
} WuBuVisionPatchDecoderCfg;

typedef struct {
    WuBuVisionPatchDecoderCfg cfg;
    uint32_t feat_channels; /* out_channels * shuffle_r * shuffle_r       */
    float *conv_w;          /* [feat_channels][in_channels][k][k]          */
    float *conv_b;          /* [feat_channels]                             */
} WuBuVisionPatchDecoder;

void wubu_vision_patch_decoder_default_cfg(WuBuVisionPatchDecoderCfg *cfg);
int  wubu_vision_patch_decoder_init(WuBuVisionPatchDecoder *dec,
                                    const WuBuVisionPatchDecoderCfg *cfg);
void wubu_vision_patch_decoder_free(WuBuVisionPatchDecoder *dec);

/* Decode latents to float RGB [H][W][3] (unclamped). Patch latent layout is
 * channel-last: [patch_size][patch_size][in_channels]. Returns 0 / -1. */
int wubu_vision_patch_decode_rgb_float(const WuBuVisionPatchDecoder *dec,
                                       const float *latents, size_t n_latents,
                                       float *rgb_out);

/* Decode latents, clamp to [0,1] and quantise to RGB8 (round to nearest). */
int wubu_vision_patch_decode_rgb8(const WuBuVisionPatchDecoder *dec,
                                  const float *latents, size_t n_latents,
                                  uint8_t *rgb8_out);

/* Decode latents to RGB8 and encode as a lossless PNG. */
int wubu_vision_patch_decode_png(const WuBuVisionPatchDecoder *dec,
                                 const float *latents, size_t n_latents,
                                 uint8_t *png_out, size_t png_cap,
                                 size_t *png_len);

/* Inverse pixel-shuffle: pack an RGB8 image matching the decoder geometry
 * into its latent patches (pure-shuffle mode only). Returns 0 / -1. */
int wubu_vision_patch_encode_rgb8(const WuBuVisionPatchDecoder *dec,
                                  const uint8_t *rgb, uint32_t H, uint32_t W,
                                  float *latents_out, size_t latent_cap);

/* Standalone depth-to-space shuffle: [in_h][in_w][out_ch*r*r] ->
 * [in_h*r][in_w*r][out_ch]. Returns 0 / -1. */
int wubu_vision_pixel_shuffle(const float *feat, uint32_t in_h, uint32_t in_w,
                              uint32_t out_ch, uint32_t r, float *out);

/* Output pixel height/width produced by a decoder config (0 on invalid). */
uint32_t wubu_vision_patch_decode_side(const WuBuVisionPatchDecoderCfg *cfg);

/* =========================================================================
 * OMNI-020: Transfusion-compatible Rectified-Flow velocity head
 * =========================================================================
 * Rectified-Flow velocity objective:
 *     L = E_{t,x0,x1} || v_theta(x_t, t, c) - (x1 - x0) ||^2
 *     x_t = (1 - t) x0 + t x1,   x0 ~ N(0,I),   x1 ~ data
 * The velocity trunk is a stack of AdaLN-Zero blocks (DiT, arXiv:2212.09748)
 * modulated by sinusoidal time features plus an optional class/label or WuBu
 * model hidden vector.  Every AdaLN shift/scale/gate projection is zero
 * initialized so the block starts as the identity map (stable training).
 * Sampling integrates the probability-flow ODE with configurable Euler or
 * Heun steps (SiT, arXiv:2401.08740; GAF, arXiv:2511.22693; SC-Flow,
 * arXiv:2607.12171).  The same head synthesizes RGB images (encoded with the
 * committed Zephyr PNG codec) and decodable WuBuZephyr audio tiles.
 */

typedef enum {
    WUBU_RECTIFIED_FLOW_EULER = 0,
    WUBU_RECTIFIED_FLOW_HEUN  = 1
} WuBuRectifiedFlowIntegrator;

typedef struct {
    uint32_t dim;          /* state dimension (H*W*3 pixels, or tile pixels)  */
    uint32_t hidden;       /* AdaLN-Zero trunk width (default 64)             */
    uint32_t n_blocks;     /* number of AdaLN-Zero blocks (1..16)             */
    uint32_t cond_dim;     /* external condition/label embedding width        */
    uint32_t n_freq;       /* sinusoidal timestep frequencies (default 8)     */
    uint32_t steps;        /* default ODE steps (default 50, max 4096)        */
    uint32_t integrator;   /* default 0=Euler, 1=Heun                         */
    uint32_t image_h;      /* image height for synth_png (0 => sqrt(dim/3))   */
    uint32_t image_w;      /* image width  for synth_png                      */
    float    t_min;        /* ODE flow start time (default 0.0)               */
    float    t_max;        /* ODE flow end time (default 1.0)                 */
    float    train_t_max;  /* training upper bound (default 0.95)             */
    float    lr;           /* SGD learning rate for flow fitting (default 1e-2)*/
    float    weight_decay; /* decoupled SGD weight decay (default 0.0)        */
    float    grad_clip;    /* global L2 grad-norm cap (0 disables, default 1) */
    uint64_t seed;         /* deterministic init/seed (0 => fixed default)    */
} WuBuRectifiedFlowCfg;

typedef struct {
    WuBuRectifiedFlowCfg cfg;
    size_t n_params;
    float *params;
    size_t off_cond_w1, off_cond_b1;
    size_t off_cond_w2, off_cond_b2;
    size_t off_in_w,    off_in_b;
    size_t off_blocks,  block_stride;
    size_t off_out_ada_w, off_out_ada_b;
    size_t off_out_w,   off_out_b;
    size_t off_skip_w;
} WuBuRectifiedFlowHead;

void wubu_rectified_flow_default_cfg(WuBuRectifiedFlowCfg *cfg, uint32_t dim,
                                     uint32_t hidden, uint32_t cond_dim);
int  wubu_rectified_flow_head_init(WuBuRectifiedFlowHead *head,
                                   const WuBuRectifiedFlowCfg *cfg);
void wubu_rectified_flow_head_free(WuBuRectifiedFlowHead *head);

/* Forward velocity v_theta(x_t, t, cond) -> v_out[dim].  cond may be NULL
 * when cfg.cond_dim == 0.  Returns 0 on success, -1 on invalid/non-finite. */
int wubu_rectified_flow_velocity(const WuBuRectifiedFlowHead *head,
                                 const float *x_t, double t,
                                 const float *cond, float *v_out);

/* Rectified-Flow loss L = ||v - (x1 - x0)||^2 with optional gradients wrt
 * x0, x1, cond and a full parameter gradient (overwritten when non-NULL).
 * Returns NAN on invalid or non-finite inputs. */
double wubu_rectified_flow_loss_grad(const WuBuRectifiedFlowHead *head,
                                     const float *x0, const float *x1,
                                     double t, const float *cond,
                                     float *d_x0, float *d_x1, float *d_cond,
                                     float *grad_params);

/* Deterministic one-step SGD update on a sampled x0 ~ N(0,I), t ~ U. */
int wubu_rectified_flow_train_step(WuBuRectifiedFlowHead *head,
                                   const float *x1, const float *cond,
                                   uint64_t *rng, double *loss_out);

/* Fit a fixed target/condition pair for n_steps Rectified-Flow steps. */
int wubu_rectified_flow_fit(WuBuRectifiedFlowHead *head,
                            const float *x1, const float *cond,
                            uint32_t n_steps, uint64_t seed, double *loss_out);

/* Integrate the probability-flow ODE from x_init at t_min to t_max using
 * Euler (0) or Heun (1).  n_steps == 0 uses cfg.steps, which defaults to 50.
 * Returns 0 on success, -1 on invalid input or non-finite trajectory. */
int wubu_rectified_flow_sample(const WuBuRectifiedFlowHead *head,
                               const float *x_init, const float *cond,
                               uint32_t n_steps, uint32_t integrator,
                               float *x_out);

/* Sample and clamp to [0,1] RGB float [dim] where dim == H*W*3 (cfg dims). */
int wubu_rectified_flow_synth_rgb(const WuBuRectifiedFlowHead *head,
                                  const float *x_init, const float *cond,
                                  uint32_t n_steps, uint32_t integrator,
                                  float *rgb_out);

/* Sample an RGB image and encode it losslessly as PNG via the committed
 * Zephyr PNG encoder.  Returns 0 / -1. */
int wubu_rectified_flow_synth_png(const WuBuRectifiedFlowHead *head,
                                  const float *x_init, const float *cond,
                                  uint32_t n_steps, uint32_t integrator,
                                  uint8_t *png_out, size_t png_cap,
                                  size_t *png_len);

/* Synthesize a decodable WuBuZephyr tile.  Two Rectified-Flow target modes
 * are accepted: a continuous PCM waveform (dim == expected sample count),
 * which the committed STFT codec packs into a tile, or a direct tile pixel
 * field (dim == res*res*3), whose valid ZS header/peak bar is stamped before
 * decoding.  Output PCM is finite-checked.  Returns 0 / -1. */
int wubu_rectified_flow_synth_zephyr_tile(const WuBuRectifiedFlowHead *head,
                                          const float *x_init, const float *cond,
                                          uint32_t n_steps, uint32_t integrator,
                                          uint32_t tile_res,
                                          uint32_t sample_rate,
                                          uint32_t duration_ms,
                                          uint8_t *tile_rgb8_out,
                                          float *pcm_out, size_t pcm_cap,
                                          size_t *pcm_written);

/* Decode -> re-encode -> decode a WuBuZephyr tile and report waveform SNR.
 * Returns 0 on success, -1 on invalid input or non-finite values. */
int wubu_rectified_flow_zephyr_roundtrip_snr(const uint8_t *tile_rgb8,
                                             uint32_t tile_res,
                                             uint32_t sample_rate,
                                             uint32_t duration_ms,
                                             double *snr_db_out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_VISION_H */