/* G6 perceptual-band audio front-end: 5-band split, per-band RMS energy and
 * loudness-invariant band normalization over STFT magnitudes. */
#ifndef WUBU_BANDS_H
#define WUBU_BANDS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_BAND_COUNT 5u

typedef struct {
    int32_t start[WUBU_BAND_COUNT]; /* inclusive bin start per band */
    int32_t end[WUBU_BAND_COUNT];   /* exclusive bin end per band   */
} WuBuBandTable;

/* Default perceptual band upper edges (Hz): 300, 4k, 10k, 16k; the last
 * band is open-ended (extends to Nyquist). Callers may override via cfg. */
void wubu_band_default_edges_hz(double hi_hz[WUBU_BAND_COUNT]);

/* Partition [0, n_fft/2] into WUBU_BAND_COUNT bands using explicit upper
 * edges in Hz (non-positive or non-finite edge => Nyquist, bin_hz =
 * sample_rate / n_fft). Returns -1 on invalid arguments. */
int  wubu_band_split_edges(uint32_t n_fft, uint32_t sample_rate,
                           const double *hi_hz, WuBuBandTable *bt);

/* Partition using the default perceptual edges. */
int  wubu_band_split(uint32_t n_fft, uint32_t sample_rate, WuBuBandTable *bt);

/* Per-band RMS energy sqrt(mean(mag^2)) over a frames x bins magnitude grid.
 * out[WUBU_BAND_COUNT] receives the linear band energies. */
void wubu_band_energy(const WuBuBandTable *bt, const float *mag,
                      uint32_t num_frames, uint32_t bins,
                      float out[WUBU_BAND_COUNT]);

/* Normalize band energies to unit max (texture-preserving loudness removal). */
void wubu_band_normalize(float e[WUBU_BAND_COUNT]);

#ifdef __cplusplus
}
#endif
#endif
