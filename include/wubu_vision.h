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

#ifdef __cplusplus
}
#endif

#endif /* WUBU_VISION_H */