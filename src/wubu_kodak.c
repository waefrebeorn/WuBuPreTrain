/* wubu_kodak.c -- G6 phase-exact audio<->image layout (WuBuZephyr Kodak). */
#include "wubu_kodak.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float kodak_clamp01(float v)
{
    if (!isfinite(v)) return 0.0f;
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

int wubu_kodak_init(WuBuKodak *kd, uint32_t width, uint32_t height)
{
    if (!kd || width == 0u || height == 0u) return -1;
    memset(kd, 0, sizeof(*kd));
    size_t npix = (size_t)width * (size_t)height;
    if (npix > SIZE_MAX / 3u) return -1;
    kd->pixels = (float *)calloc(npix * 3u, sizeof(float));
    if (!kd->pixels) return -1;
    kd->width = width;
    kd->height = height;
    return 0;
}

void wubu_kodak_free(WuBuKodak *kd)
{
    if (!kd) return;
    free(kd->pixels);
    kd->pixels = NULL;
    kd->width = 0u;
    kd->height = 0u;
    kd->mag_scale = 0.0f;
    kd->fixed_scale = 0;
}

void wubu_kodak_pixel_pack(float mag, float phase, float mag_scale,
                           float rgb[3])
{
    if (!rgb) return;
    if (!isfinite(mag) || mag < 0.0f) mag = 0.0f;
    if (!isfinite(phase)) phase = 0.0f;
    if (!(mag_scale > 1e-9f) || !isfinite(mag_scale)) mag_scale = 1e-9f;
    double log_mag = log1p((double)mag);
    float r = (float)sqrt(log_mag) / mag_scale;
    float g = (phase + (float)3.14159265358979323846f) /
              (2.0f * 3.14159265358979323846f);
    float b = mag / (1.0f + mag);
    rgb[0] = kodak_clamp01(r);
    rgb[1] = kodak_clamp01(g);
    rgb[2] = kodak_clamp01(b);
}

void wubu_kodak_pixel_unpack(float r, float g, float b, float mag_scale,
                             float *mag, float *phase)
{
    (void)b;
    if (!(mag_scale > 1e-9f) || !isfinite(mag_scale)) mag_scale = 1e-9f;
    r = kodak_clamp01(r);
    g = kodak_clamp01(g);
    double log_mag = (double)r * (double)r * (double)mag_scale * (double)mag_scale;
    float m = (float)expm1(log_mag);
    if (!(m >= 0.0f) || !isfinite(m)) m = 0.0f;
    float ph = g * (2.0f * 3.14159265358979323846f) -
               3.14159265358979323846f;
    if (mag) *mag = m;
    if (phase) *phase = ph;
}

static void kodak_cell(uint32_t t, uint32_t k, uint32_t num_frames,
                       uint32_t bins, uint32_t width, uint32_t height,
                       uint32_t *y_out, uint32_t *x_out)
{
    if (num_frames <= height && bins <= width) {
        *y_out = t;
        *x_out = k;
        return;
    }
    uint32_t y = (uint32_t)(((double)t + 0.5) * (double)height /
                            (double)num_frames);
    uint32_t x = (uint32_t)(((double)k + 0.5) * (double)width /
                            (double)bins);
    if (y >= height) y = height - 1u;
    if (x >= width) x = width - 1u;
    *y_out = y;
    *x_out = x;
}

int wubu_kodak_pack(WuBuKodak *kd, const float *mag, const float *phase,
                    uint32_t num_frames, uint32_t bins)
{
    if (!kd || !kd->pixels || !mag || !phase || num_frames == 0u ||
        bins == 0u) return -1;
    const uint32_t W = kd->width;
    const uint32_t H = kd->height;
    memset(kd->pixels, 0, (size_t)W * (size_t)H * 3u * sizeof(float));

    if (!kd->fixed_scale || !(kd->mag_scale > 1e-9f)) {
        double mx = 0.0;
        for (size_t i = 0u; i < (size_t)num_frames * bins; i++) {
            double lg = log1p((double)(mag[i] > 0.0f ? mag[i] : 0.0f));
            if (lg > mx) mx = lg;
        }
        kd->mag_scale = (float)sqrt(mx > 1e-18 ? mx : 1e-18);
    }
    for (uint32_t t = 0u; t < num_frames; t++) {
        for (uint32_t k = 0u; k < bins; k++) {
            uint32_t y = 0u, x = 0u;
            kodak_cell(t, k, num_frames, bins, W, H, &y, &x);
            size_t off = ((size_t)y * W + x) * 3u;
            wubu_kodak_pixel_pack(mag[(size_t)t * bins + k],
                                  phase[(size_t)t * bins + k],
                                  kd->mag_scale, kd->pixels + off);
        }
    }
    return 0;
}

int wubu_kodak_unpack(const WuBuKodak *kd, float *mag, float *phase,
                      uint32_t num_frames, uint32_t bins)
{
    if (!kd || !kd->pixels || !mag || !phase || num_frames == 0u ||
        bins == 0u) return -1;
    const uint32_t W = kd->width;
    const uint32_t H = kd->height;
    for (uint32_t t = 0u; t < num_frames; t++) {
        for (uint32_t k = 0u; k < bins; k++) {
            uint32_t y = 0u, x = 0u;
            kodak_cell(t, k, num_frames, bins, W, H, &y, &x);
            const float *px = kd->pixels + ((size_t)y * W + x) * 3u;
            wubu_kodak_pixel_unpack(px[0], px[1], px[2], kd->mag_scale,
                                    &mag[(size_t)t * bins + k],
                                    &phase[(size_t)t * bins + k]);
        }
    }
    return 0;
}
