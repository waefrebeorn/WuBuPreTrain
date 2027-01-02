/* wubu_bands.c -- G6 perceptual-band audio front-end (5-band split). */
#include "wubu_bands.h"

#include <math.h>
#include <string.h>

void wubu_band_default_edges_hz(double hi_hz[WUBU_BAND_COUNT])
{
    if (!hi_hz) return;
    hi_hz[0] = 300.0;
    hi_hz[1] = 4000.0;
    hi_hz[2] = 10000.0;
    hi_hz[3] = 16000.0;
    hi_hz[4] = 0.0; /* open-ended: Nyquist */
}

int wubu_band_split_edges(uint32_t n_fft, uint32_t sample_rate,
                          const double *hi_hz, WuBuBandTable *bt)
{
    if (!bt || !hi_hz || n_fft < 2u || sample_rate == 0u) return -1;
    memset(bt, 0, sizeof(*bt));
    int32_t bins = (int32_t)(n_fft / 2u + 1u);
    double bin_hz = (double)sample_rate / (double)n_fft;
    if (!(bin_hz > 0.0)) return -1;
    bt->start[0] = 0;
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
        int32_t edge = bins;
        double hi = hi_hz[b];
        if (hi > 0.0 && isfinite(hi)) {
            for (int32_t k = 0; k < bins; k++) {
                if ((double)k * bin_hz > hi) {
                    edge = k;
                    break;
                }
            }
        }
        if (edge <= bt->start[b]) edge = bt->start[b] + 1;
        if (edge > bins) edge = bins;
        bt->end[b] = edge;
        if (b + 1u < WUBU_BAND_COUNT) bt->start[b + 1u] = edge;
    }
    return 0;
}

int wubu_band_split(uint32_t n_fft, uint32_t sample_rate, WuBuBandTable *bt)
{
    double hi[WUBU_BAND_COUNT];
    wubu_band_default_edges_hz(hi);
    return wubu_band_split_edges(n_fft, sample_rate, hi, bt);
}

void wubu_band_energy(const WuBuBandTable *bt, const float *mag,
                      uint32_t num_frames, uint32_t bins,
                      float out[WUBU_BAND_COUNT])
{
    if (!out) return;
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) out[b] = 0.0f;
    if (!bt || !mag || num_frames == 0u || bins == 0u) return;
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
        int32_t lo = bt->start[b];
        int32_t hi = bt->end[b];
        if (lo < 0) lo = 0;
        if (hi > (int32_t)bins) hi = (int32_t)bins;
        if (hi <= lo) {
            out[b] = 0.0f;
            continue;
        }
        double acc = 0.0;
        uint64_t cnt = 0u;
        for (uint32_t t = 0u; t < num_frames; t++) {
            const float *row = mag + (size_t)t * (size_t)bins;
            for (int32_t k = lo; k < hi; k++) {
                double m = (double)row[k];
                acc += m * m;
                cnt++;
            }
        }
        out[b] = cnt ? (float)sqrt(acc / (double)cnt) : 0.0f;
    }
}

void wubu_band_normalize(float e[WUBU_BAND_COUNT])
{
    if (!e) return;
    float mx = 1e-9f;
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
        if (isfinite(e[b]) && e[b] > mx) mx = e[b];
    }
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
        float v = isfinite(e[b]) ? e[b] / mx : 0.0f;
        e[b] = v;
    }
}
