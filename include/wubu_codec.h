#ifndef WUBU_CODEC_H
#define WUBU_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* src/wubu_codec.c public surface: WuBuZephyr zero-dependency PNG RGB8 codec. */

/* Upper bound (in bytes) for an encoded H x W RGB8 PNG. 0 on invalid dims. */
size_t wubu_zephyr_png_rgb8_cap(uint32_t H, uint32_t W);

/* Encode RGB8 pixels (row-major [H][W][3]) as a lossless PNG. */
int wubu_zephyr_png_encode_rgb8(const uint8_t *rgb, uint32_t H, uint32_t W,
                                uint8_t *out, size_t out_cap, size_t *out_len);

/* Decode an 8-bit RGB non-interlaced PNG. */
int wubu_zephyr_png_decode_rgb8(const uint8_t *png, size_t png_len,
                                uint8_t **rgb_out, uint32_t *H, uint32_t *W);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_CODEC_H */
