/* G6 phase-exact audio<->image layout (WuBuZephyr "Kodak"):
 * R = sqrt(log1p(mag)) / mag_scale, G = (phase + pi) / (2*pi),
 * B = mag / (1 + mag) (magnitude disambiguation when R saturates).
 * Decoding recovers magnitude from R (refined by B at saturation) and phase
 * from G. */
#ifndef WUBU_KODAK_H
#define WUBU_KODAK_H

#include <stdint.h>
#include <stdbool.h>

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
 * Exact 1:1 placement only: returns -1 when the grid does not fit the canvas
 * (a resampled grid destroys phase coherence, so callers fall back to the
 * packed bitstream layout instead). */
int  wubu_kodak_pack(WuBuKodak *kd, const float *mag, const float *phase,
                     uint32_t num_frames, uint32_t bins);
int  wubu_kodak_unpack(const WuBuKodak *kd, float *mag, float *phase,
                       uint32_t num_frames, uint32_t bins);

/* Paired layout win predicate: the candidate layout is a win only when it
 * beats the matched control by at least min_snr_gain_db of waveform SNR or
 * by at least min_corr_gain of waveform correlation. */
bool wubu_audio_layout_win(double snr_candidate, double snr_control,
                           double corr_candidate, double corr_control,
                           double min_snr_gain_db, double min_corr_gain);

#ifdef __cplusplus
}
#endif
#endif
