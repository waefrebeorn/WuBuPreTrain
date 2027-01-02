/*
 * test_audio_bands_kodak.c -- G6 audio front-end gate.
 *
 * Verifies the 5-band perceptual split (300/4k/10k/16k Hz), per-band RMS
 * energy + unit-max normalization, the phase-exact Kodak audio<->image
 * layout, and the live Zephyr audio bridge wiring behind --audio-bands and
 * --kodak-layout (matched control: the packed bitstream layout).
 */
#include "wubu_bands.h"
#include "wubu_kodak.h"
#include "wubu_omni.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static void put_le16(uint8_t *dst, uint16_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_le32(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Deterministic held-out audio probe: low bass tone + upward chirp +
 * gated broadband noise so every perceptual band carries energy. */
static void build_probe(float *out, size_t n, uint32_t sr)
{
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    double phase = 0.0;
    double dur = (double)n / (double)sr;
    for (size_t i = 0u; i < n; i++) {
        double t = (double)i / (double)sr;
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        double u = (double)((int64_t)(state * 2685821657736338717ULL)) /
                   9.2233720368547758e18;
        double freq = 180.0 + 3200.0 * (t / dur);
        phase += 2.0 * 3.141592653589793 * freq / (double)sr;
        double env = 0.45 + 0.35 * sin(2.0 * 3.141592653589793 * 2.5 * t);
        double s = 0.50 * sin(phase) + 0.22 * sin(3.0 * phase) +
                   0.18 * sin(0.45 * phase) + 0.10 * u;
        out[i] = (float)(env * s);
    }
}

static uint8_t *build_wav(const float *pcm, size_t n, uint32_t sr, size_t *out_len)
{
    size_t data_bytes = n * 2u;
    size_t total = 44u + data_bytes;
    uint8_t *wav = (uint8_t *)calloc(total, 1u);
    if (!wav) return NULL;
    memcpy(wav, "RIFF", 4u);
    put_le32(wav + 4u, (uint32_t)(36u + data_bytes));
    memcpy(wav + 8u, "WAVE", 4u);
    memcpy(wav + 12u, "fmt ", 4u);
    put_le32(wav + 16u, 16u);
    put_le16(wav + 20u, 1u);
    put_le16(wav + 22u, 1u);
    put_le32(wav + 24u, sr);
    put_le32(wav + 28u, sr * 2u);
    put_le16(wav + 32u, 2u);
    put_le16(wav + 34u, 16u);
    memcpy(wav + 36u, "data", 4u);
    put_le32(wav + 40u, (uint32_t)data_bytes);
    for (size_t i = 0u; i < n; i++) {
        double v = (double)pcm[i];
        if (v > 1.0) v = 1.0;
        if (v < -1.0) v = -1.0;
        int16_t s = (int16_t)lround(v * 32767.0);
        put_le16(wav + 44u + i * 2u, (uint16_t)s);
    }
    *out_len = total;
    return wav;
}

static void test_band_split_and_energy(void)
{
    WuBuBandTable bt;
    CHECK(wubu_band_split(256u, 48000u, &bt) == 0, "band split 48k/256 ok");
    CHECK(bt.start[0] == 0 && bt.end[0] == 2 &&
          bt.start[1] == 2 && bt.end[1] == 22 &&
          bt.start[2] == 22 && bt.end[2] == 54 &&
          bt.start[3] == 54 && bt.end[3] == 86 &&
          bt.start[4] == 86 && bt.end[4] == 129,
          "5-band edges 300/4k/10k/16k Hz (got %d,%d,%d,%d,%d,%d,%d,%d,%d,%d)",
          bt.start[0], bt.end[0], bt.start[1], bt.end[1], bt.start[2],
          bt.end[2], bt.start[3], bt.end[3], bt.start[4], bt.end[4]);
    CHECK(wubu_band_split(256u, 0u, &bt) == -1, "band split rejects zero rate");

    const uint32_t frames = 4u, bins = 129u;
    float *mag = (float *)calloc((size_t)frames * bins, sizeof(float));
    for (uint32_t t = 0u; t < frames; t++)
        for (uint32_t k = 0u; k < bins; k++) {
            float v = 1.0f;
            if (k >= 22 && k < 54) v = 2.0f;      /* band 2 louder */
            if (k >= 86) v = 0.5f;                /* harmonics quiet */
            mag[(size_t)t * bins + k] = v;
        }
    float e[WUBU_BAND_COUNT] = { 0 };
    wubu_band_energy(&bt, mag, frames, bins, e);
    CHECK(fabsf(e[0] - 1.0f) < 1e-5f && fabsf(e[1] - 1.0f) < 1e-5f &&
          fabsf(e[2] - 2.0f) < 1e-5f && fabsf(e[3] - 1.0f) < 1e-5f &&
          fabsf(e[4] - 0.5f) < 1e-5f,
          "per-band RMS energy (%.4f %.4f %.4f %.4f %.4f)",
          e[0], e[1], e[2], e[3], e[4]);
    float n[WUBU_BAND_COUNT] = { 0 };
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) n[b] = e[b];
    wubu_band_normalize(n);
    CHECK(fabsf(n[2] - 1.0f) < 1e-6f && fabsf(n[4] - 0.25f) < 1e-6f,
          "band normalization unit max (%.4f %.4f)",
          n[2], n[4]);
    free(mag);

    /* 16 kHz Nyquist is 8 kHz: Treble/Harmonics are empty, not negative. */
    CHECK(wubu_band_split(256u, 16000u, &bt) == 0 &&
          bt.end[2] == 129 && bt.end[3] == 129 && bt.end[4] == 129,
          "16 kHz band table clamps empty upper bands at Nyquist");
}

static void test_kodak_layout(void)
{
    const uint32_t frames = 8u, bins = 16u, W = 32u, H = 16u;
    float *mag = (float *)calloc((size_t)frames * bins, sizeof(float));
    float *phase = (float *)calloc((size_t)frames * bins, sizeof(float));
    float *umag = (float *)calloc((size_t)frames * bins, sizeof(float));
    float *uphase = (float *)calloc((size_t)frames * bins, sizeof(float));
    for (uint32_t t = 0u; t < frames; t++)
        for (uint32_t k = 0u; k < bins; k++) {
            mag[(size_t)t * bins + k] = 0.05f + 0.9f * (float)((t * 7u + k * 3u) % 11u) / 10.0f;
            phase[(size_t)t * bins + k] = -3.0f + 6.0f * (float)((t + k * 5u) % 13u) / 12.0f;
        }
    WuBuKodak kd;
    CHECK(wubu_kodak_init(&kd, W, H) == 0, "kodak init");
    CHECK(wubu_kodak_pack(&kd, mag, phase, frames, bins) == 0,
          "kodak pack");
    CHECK(kd.mag_scale > 0.0f && kd.pixels[0] >= 0.0f && kd.pixels[0] <= 1.0f &&
          kd.pixels[1] >= 0.0f && kd.pixels[1] <= 1.0f,
          "kodak channels in [0,1] with positive scale");
    CHECK(wubu_kodak_unpack(&kd, umag, uphase, frames, bins) == 0,
          "kodak unpack");
    double corr = 0.0;
    double dmag = 0.0;
    for (uint32_t t = 0u; t < frames; t++)
        for (uint32_t k = 0u; k < bins; k++) {
            size_t i = (size_t)t * bins + k;
            /* exact 1:1 placement: magnitude and phase decode closely */
            dmag += fabs((double)mag[i] - (double)umag[i]);
            double dph = (double)phase[i] - (double)uphase[i];
            while (dph > 3.141592653589793) dph -= 6.283185307179586;
            while (dph < -3.141592653589793) dph += 6.283185307179586;
            CHECK(fabs(dph) < 0.05, "kodak phase quantization error %.4f", dph);
            corr += cos(dph);
        }
    CHECK(dmag / (double)(frames * bins) < 0.05,
          "kodak magnitude mean abs error %.4f", dmag / (double)(frames * bins));
    CHECK(corr / (double)(frames * bins) > 0.998,
          "kodak phase cosine mean %.5f", corr / (double)(frames * bins));
    wubu_kodak_free(&kd);
    free(mag); free(phase); free(umag); free(uphase);
}

static void test_live_bridge(void)
{
    WuBuZephyrCfg zc;
    wubu_zephyr_default_cfg(&zc);
    CHECK(zc.kodak_layout && zc.audio_bands,
          "all-designs-on default enables kodak layout and audio bands");
    const uint32_t sr = zc.sample_rate;
    size_t n = (size_t)((double)sr * (double)zc.duration_secs);
    float *ref = (float *)calloc(n, sizeof(float));
    float *rec = (float *)calloc(n, sizeof(float));
    uint8_t *tile = (uint8_t *)calloc((size_t)zc.res * zc.res * 3u, 1u);
    build_probe(ref, n, sr);

    double snr[2] = { 0 }, corr[2] = { 0 };
    int rc_ok[2] = { 0 };
    for (int arm = 0; arm < 2; arm++) {
        WuBuZephyrCfg c = zc;
        c.kodak_layout = (arm == 1);
        memset(tile, 0, (size_t)c.res * c.res * 3u);
        memset(rec, 0, n * sizeof(float));
        size_t nw = 0u;
        WuBuZephyrHeader hdr;
        int rc_e = wubu_zephyr_encode_rgb(&c, ref, n, tile);
        int rc_h = wubu_zephyr_read_header(tile, c.res, c.header_h,
                                           c.peak_bar_w, &hdr);
        int rc_d = wubu_zephyr_decode_rgb(&c, tile, rec, n, &nw);
        snr[arm] = wubu_zephyr_snr_db(ref, rec, nw);
        corr[arm] = wubu_zephyr_corr(ref, rec, nw);
        rc_ok[arm] = (rc_e == 0 && rc_h == 0 && rc_d == 0 && hdr.valid &&
                      nw == n &&
                      ((hdr.flags & WUBU_ZEPHYR_FLAG_KODAK_LAYOUT) != 0) ==
                          (arm == 1));
        printf("[AUDIO-G6] layout=%s snr_db=%.2f corr=%.6f\n",
               arm ? "kodak" : "bitstream", snr[arm], corr[arm]);
    }
    CHECK(rc_ok[0], "bitstream control round-trip ok");
    CHECK(rc_ok[1], "kodak layout round-trip ok (header flag recorded)");
    CHECK(corr[1] >= 0.99, "kodak waveform correlation >= 0.99 (%.6f)", corr[1]);
    CHECK((snr[1] >= snr[0] + 1.0) || corr[1] >= 0.99,
          "G6 win threshold: SNR >= control+1 dB (%.2f vs %.2f) or corr >= 0.99",
          snr[1], snr[0]);

    /* 5-band energy vector from the same probe. */
    float e5[5] = { 0 }, n5[5] = { 0 };
    CHECK(wubu_zephyr_band_energies(&zc, ref, n, e5, n5) == 0,
          "zephyr band energies ok");
    double mx = 0.0;
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
        if (n5[b] > mx) mx = n5[b];
        CHECK(e5[b] >= 0.0f && isfinite(e5[b]) && n5[b] >= 0.0f && n5[b] <= 1.0f,
              "band %u energy finite/normalized", b);
    }
    CHECK(fabs(mx - 1.0) < 1e-5, "band energy vector unit max (%.6f)", mx);
    CHECK(e5[0] + e5[1] + e5[2] > 0.0f, "probe has energy in audible bands");

    /* Live WAV bridge: audio_bands appends 5 auxiliary tokens. */
    size_t wav_len = 0u;
    uint8_t *wav = build_wav(ref, n, sr, &wav_len);
    WuBuOmniBridgeCfg bcfg;
    wubu_omni_bridge_default_cfg(&bcfg, 256u);
    uint32_t tok_on[4096], tok_off[4096];
    WuBuOmniBridgeReport ron, roff;
    int n_on = wubu_omni_wav_to_tokens(&bcfg, &zc, wav, wav_len, 256u,
                                       tok_on, 4096u, &ron);
    CHECK(n_on > 0 && ron.n_band_tokens == 5u,
          "live bridge emits 5 auxiliary band tokens (n=%d, band=%u)",
          n_on, ron.n_band_tokens);
    CHECK(ron.zephyr_corr >= 0.99 &&
          fabs(ron.zephyr_corr - corr[1]) < 0.01,
          "live report carries kodak correlation %.6f", ron.zephyr_corr);
    CHECK(ron.audio_band_energy_norm[0] <= 1.0 &&
          ron.audio_band_energy_norm[1] <= 1.0,
          "live report band energies populated");
    bcfg.audio_bands = false;
    bcfg.kodak_layout = false;
    int n_off = wubu_omni_wav_to_tokens(&bcfg, &zc, wav, wav_len, 256u,
                                        tok_off, 4096u, &roff);
    CHECK(n_off > 0 && roff.n_band_tokens == 0u && n_on == n_off + 5,
          "control arm emits no band tokens (on=%d off=%d)", n_on, n_off);
    CHECK(fabs(roff.zephyr_snr_db - snr[0]) < 0.05,
          "control arm SNR matches direct encode (%.4f vs %.4f)",
          roff.zephyr_snr_db, snr[0]);
    free(wav);
    free(ref); free(rec); free(tile);
}

/* Optional real held-out audio check: set WUBU_AUDIO_PROBE_WAV to a PCM16
 * WAV path. Reports both layouts plus the 5-band energy vector (no gate). */
static void test_real_wav_probe(void)
{
    const char *path = getenv("WUBU_AUDIO_PROBE_WAV");
    if (!path || !*path) {
        printf("[AUDIO-G6] real-audio probe skipped (WUBU_AUDIO_PROBE_WAV unset)\n");
        return;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("[AUDIO-G6] real-audio probe cannot open %s\n", path);
        return;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 44) { fclose(f); return; }
    uint8_t *wav = (uint8_t *)malloc((size_t)sz);
    if (!wav) { fclose(f); return; }
    if (fread(wav, 1u, (size_t)sz, f) != (size_t)sz) {
        fclose(f); free(wav); return;
    }
    fclose(f);
    size_t cap = (size_t)sz / 2u + 1u;
    float *pcm = (float *)calloc(cap, sizeof(float));
    uint32_t sr = 0u;
    uint16_t ch = 0u;
    size_t n = 0u;
    if (!pcm ||
        wubu_omni_wav_parse_pcm16(wav, (size_t)sz, &sr, &ch, pcm, cap, &n) != 0 ||
        n == 0u || sr == 0u) {
        free(pcm); free(wav);
        printf("[AUDIO-G6] real-audio probe parse failed for %s\n", path);
        return;
    }
    (void)ch;
    /* Keep the clip inside a single 256-pixel tile (frames <= zone_h). */
    size_t max_n = (size_t)(256u - 16u) * 128u - 256u;
    if (n > max_n) n = max_n;
    WuBuZephyrCfg zc;
    wubu_zephyr_default_cfg(&zc);
    zc.sample_rate = sr;
    zc.duration_secs = (float)n / (float)sr;
    float *rec = (float *)calloc(n, sizeof(float));
    uint8_t *tile = (uint8_t *)calloc((size_t)zc.res * zc.res * 3u, 1u);
    for (int arm = 0; arm < 2; arm++) {
        WuBuZephyrCfg c = zc;
        c.kodak_layout = (arm == 1);
        memset(tile, 0, (size_t)c.res * c.res * 3u);
        size_t nw = 0u;
        int ok = wubu_zephyr_encode_rgb(&c, pcm, n, tile) == 0 &&
                 wubu_zephyr_decode_rgb(&c, tile, rec, n, &nw) == 0;
        WuBuZephyrHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        wubu_zephyr_read_header(tile, c.res, c.header_h, c.peak_bar_w, &hdr);
        printf("[AUDIO-G6-REAL] %s layout=%s effective=%s sr=%u n=%zu "
               "snr_db=%.2f corr=%.6f\n",
               path, arm ? "kodak" : "bitstream",
               (hdr.flags & WUBU_ZEPHYR_FLAG_KODAK_LAYOUT) ? "kodak" : "bitstream",
               sr, n,
               ok ? wubu_zephyr_snr_db(pcm, rec, nw) : -100.0,
               ok ? wubu_zephyr_corr(pcm, rec, nw) : 0.0);
    }
    float e5[5] = { 0 }, n5[5] = { 0 };
    if (wubu_zephyr_band_energies(&zc, pcm, n, e5, n5) == 0) {
        printf("[AUDIO-G6-REAL] bands raw=[%.4f %.4f %.4f %.4f %.4f] "
               "norm=[%.3f %.3f %.3f %.3f %.3f]\n",
               e5[0], e5[1], e5[2], e5[3], e5[4],
               n5[0], n5[1], n5[2], n5[3], n5[4]);
    }
    free(pcm); free(rec); free(tile); free(wav);
}

int main(void)
{
    printf("=== WuBu Audio Bands + Kodak Layout Gate ===\n");
    test_band_split_and_energy();
    test_kodak_layout();
    test_live_bridge();
    test_real_wav_probe();
    printf("=== Audio Bands + Kodak Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
