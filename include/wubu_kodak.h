/* G6 phase-exact audio<->image layout (WuBuZephyr "Kodak"):
 * R = sqrt(log1p(mag)) / mag_scale, G = (phase + pi) / (2*pi),
 * B = mag / (1 + mag). Decoding recovers magnitude and phase from RGB. */
#ifndef WUBU_KODAK_H
#define WUBU_KODAK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t width;
    uint32_t height;
    float   *pixels;      /* [height * width * 3] in [0, 1] */
    float    mag_scale;   /* sqrt(log1p(max_mag)); 0 = auto on pack */
    int      fixed_scale; /* non-zero: keep caller-provided mag_scale */
} WuBuKodak;

int  wubu_kodak_init(WuBuKodak *kd, uint32_t width, uint32_t height);
void wubu_kodak_free(WuBuKodak *kd);

/* Encode/decode a single STFT coefficient to/from an RGB pixel in [0, 1]. */
void wubu_kodak_pixel_pack(float mag, float phase, float mag_scale,
                           float rgb[3]);
void wubu_kodak_pixel_unpack(float r, float g, float b, float mag_scale,
                             float *mag, float *phase);

/* Pack/unpack a frames x bins STFT (magnitude, phase) into the RGB canvas.
 * Uses exact 1:1 placement when the grid fits, else nearest-neighbour
 * resampling (the reference Kodak layout). */
int  wubu_kodak_pack(WuBuKodak *kd, const float *mag, const float *phase,
                     uint32_t num_frames, uint32_t bins);
int  wubu_kodak_unpack(const WuBuKodak *kd, float *mag, float *phase,
                       uint32_t num_frames, uint32_t bins);

#ifdef __cplusplus
}
#endif
#endif
