/*
 * test_nemo_speech_codec.c -- Dedicated regression for the FFT-backed
 * orthonormal DCT-II/III that drives the hyperbolic speech codec.
 *
 * Turns the quadratic-DCT weakness into a strict numeric gate:
 *   - the FFT-backed DCT-II matches a naive O(N^2) reference to < 1e-9,
 *   - DCT-II -> DCT-III round-trips to < 1e-11,
 *   - a frame_len=2048 stream allocates O(N) memory instead of an N^2 table,
 *   - the real-time factor stays bounded as frame_len grows (was O(N)),
 *   - the 8-bit lossy codec SNR stays in [min_snr_db, 80) dB at both sizes.
 */
#include "wubu_nemo_speech.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <unistd.h>
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    defined(__SANITIZE_UNDEFINED__)
#define WUBU_TEST_SANITIZED 1
#else
#define WUBU_TEST_SANITIZED 0
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(condition, fmt, ...) do { \
    if (condition) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double unit_signed(uint64_t *state)
{
    double unit = (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static void make_config(WuBuSpeechCfg *cfg, uint32_t frame_len)
{
    wubu_speech_default_cfg(cfg);
    cfg->frame_len = frame_len;
    cfg->hop_len = frame_len / 2u;
    cfg->shell_dim[0] = frame_len;
    cfg->shell_dim[1] = frame_len / 2u;
    cfg->shell_dim[2] = frame_len / 4u;
}

static void reference_dct_ii(const double *x, double *out, uint32_t n)
{
    double pi = acos(-1.0);
    for (uint32_t k = 0u; k < n; k++) {
        double alpha = (k == 0u) ? sqrt(1.0 / (double)n)
                                 : sqrt(2.0 / (double)n);
        double sum = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            sum += x[i] * cos(pi * (double)k * ((double)i + 0.5) / (double)n);
        }
        out[k] = alpha * sum;
    }
}

static void reference_dct_iii(const double *x, double *out, uint32_t n)
{
    double pi = acos(-1.0);
    for (uint32_t i = 0u; i < n; i++) {
        double sum = 0.0;
        for (uint32_t k = 0u; k < n; k++) {
            double alpha = (k == 0u) ? sqrt(1.0 / (double)n)
                                     : sqrt(2.0 / (double)n);
            sum += alpha * x[k] *
                   cos(pi * (double)k * ((double)i + 0.5) / (double)n);
        }
        out[i] = sum;
    }
}

#if defined(__linux__)
static long resident_bytes(void)
{
    FILE *fp = fopen("/proc/self/statm", "r");
    if (!fp) return -1;
    long pages = 0;
    long resident = 0;
    int rc = fscanf(fp, "%ld %ld", &pages, &resident);
    fclose(fp);
    if (rc != 2 || resident < 0) return -1;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return -1;
    return resident * page;
}
#endif

static void test_memory_scaling(void)
{
    printf("[Codec 1] frame_len=2048 stream memory is O(N)\n");
#if defined(__linux__)
    WuBuSpeechCfg cfg;
    make_config(&cfg, WUBU_SPEECH_MAX_FRAME_LEN);
    long before = resident_bytes();
    WuBuSpeechStream stream;
    int rc = wubu_speech_stream_init(&stream, &cfg);
    CHECK(rc == WUBU_SPEECH_OK, "2048-frame stream init rc=%d", rc);
    if (rc != WUBU_SPEECH_OK) return;
    double chunk[8] = {0.0};
    uint32_t got = 0u;
    double out[8] = {0.0};
    int frc = wubu_speech_stream_feed(&stream, chunk, 8u, out, 8u, &got, NULL);
    CHECK(frc == WUBU_SPEECH_OK, "2048-frame feed rc=%d", frc);
    long after = resident_bytes();
    if (before > 0 && after > 0) {
        long delta = after - before;
        CHECK(delta < 4L * 1024L * 1024L,
              "2048-frame stream RSS delta=%ld bytes < 4 MiB "
              "(old N^2 table was 33554432 bytes)",
              delta);
    } else {
        printf("  (resident memory unavailable; skipping RSS bound)\n");
    }
    wubu_speech_stream_destroy(&stream);
#else
    printf("  (non-Linux host; skipping RSS bound)\n");
#endif
}

static void test_dct_parity(void)
{
    printf("[Codec 2] FFT DCT-II equals naive DCT-II and inverts exactly\n");
    uint32_t sizes[] = {16u, 64u, 256u, 1024u};
    uint64_t rng = 0xC0DEC0DE1234ULL;
    for (size_t s = 0u; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        uint32_t n = sizes[s];
        WuBuSpeechCfg cfg;
        make_config(&cfg, n);
        WuBuSpeechStream stream;
        int rc = wubu_speech_stream_init(&stream, &cfg);
        CHECK(rc == WUBU_SPEECH_OK, "dct stream init n=%u rc=%d", n, rc);
        if (rc != WUBU_SPEECH_OK) continue;

        double *input = (double *)calloc(n, sizeof(double));
        double *fast = (double *)calloc(n, sizeof(double));
        double *ref = (double *)calloc(n, sizeof(double));
        double *back = (double *)calloc(n, sizeof(double));
        CHECK(input && fast && ref && back, "dct allocation n=%u", n);
        if (input && fast && ref && back) {
            for (uint32_t i = 0u; i < n; i++) input[i] = unit_signed(&rng);
            int frc = wubu_speech_dct_forward(&stream, input, fast);
            CHECK(frc == WUBU_SPEECH_OK, "dct forward rc=%d n=%u", frc, n);
            reference_dct_ii(input, ref, n);
            double max_diff = 0.0;
            for (uint32_t k = 0u; k < n; k++) {
                double d = fabs(fast[k] - ref[k]);
                if (d > max_diff) max_diff = d;
            }
            CHECK(max_diff < 1e-9,
                  "n=%u fast-vs-naive DCT-II max diff=%.3e < 1e-9", n, max_diff);

            reference_dct_iii(fast, ref, n);
            double naive_round = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double d = fabs(ref[i] - input[i]);
                if (d > naive_round) naive_round = d;
            }
            CHECK(naive_round < 1e-10,
                  "n=%u naive DCT-III round-trip err=%.3e", n, naive_round);

            int irc = wubu_speech_dct_inverse(&stream, fast, back);
            CHECK(irc == WUBU_SPEECH_OK, "dct inverse rc=%d n=%u", irc, n);
            double max_round = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double d = fabs(back[i] - input[i]);
                if (d > max_round) max_round = d;
            }
            CHECK(max_round < 1e-11,
                  "n=%u fast DCT-II/III round-trip err=%.3e < 1e-11",
                  n, max_round);
        }
        free(input); free(fast); free(ref); free(back);
        wubu_speech_stream_destroy(&stream);
    }
}

static double measure_rtf(uint32_t frame_len, uint32_t frames,
                          double *snr_out)
{
    WuBuSpeechCfg cfg;
    make_config(&cfg, frame_len);
    WuBuSpeechStream stream;
    if (wubu_speech_stream_init(&stream, &cfg) != WUBU_SPEECH_OK) return -1.0;
    uint32_t total = frames * cfg.hop_len;
    double *signal = (double *)calloc(total, sizeof(double));
    double *recon = (double *)calloc((size_t)total + frame_len, sizeof(double));
    if (!signal || !recon) {
        free(signal); free(recon);
        wubu_speech_stream_destroy(&stream);
        return -1.0;
    }
    double pi = acos(-1.0);
    for (uint32_t i = 0u; i < total; i++) {
        double t = (double)i / (double)cfg.sample_rate;
        double envelope = 0.55 + 0.25 * sin(2.0 * pi * 3.0 * t);
        double value = 0.5 * sin(2.0 * pi * 220.0 * t) +
                       0.3 * sin(2.0 * pi * 440.0 * t + 0.4) +
                       0.2 * sin(2.0 * pi * 660.0 * t + 1.1);
        signal[i] = envelope * value;
    }
    uint32_t pos = 0u, out_total = 0u;
    int bad = 0;
    while (pos < total) {
        uint32_t chunk = cfg.hop_len;
        if (pos + chunk > total) chunk = total - pos;
        uint32_t got = 0u;
        if (wubu_speech_stream_feed(&stream, signal + pos, chunk,
                                    recon + out_total, chunk, &got, NULL) !=
            WUBU_SPEECH_OK) {
            bad = 1;
            break;
        }
        out_total += got;
        pos += chunk;
    }
    uint32_t flushed = 0u;
    if (!bad && wubu_speech_stream_flush(&stream, recon + out_total, frame_len,
                                        &flushed, NULL) != WUBU_SPEECH_OK) {
        bad = 1;
    }
    double snr = bad ? -1e9 : wubu_speech_snr_db(signal, recon, total);
    if (snr_out) *snr_out = snr;
    double audio_s = (double)total / (double)cfg.sample_rate;
    double rtf = audio_s > 0.0 ? stream.process_seconds / audio_s : -1.0;
    free(signal); free(recon);
    wubu_speech_stream_destroy(&stream);
    return rtf;
}

static void test_rtf_scaling(void)
{
    printf("[Codec 3] Real-time factor stays bounded as frame_len grows\n");
    double snr_small = 0.0, snr_large = 0.0;
    double rtf_small = 1e9, rtf_large = 1e9;
    for (int attempt = 0; attempt < 3; attempt++) {
        double sample = 0.0;
        double r = measure_rtf(256u, 256u, &sample);
        if (isfinite(r) && r > 0.0 && r < rtf_small) rtf_small = r;
        snr_small = sample;
    }
    for (int attempt = 0; attempt < 3; attempt++) {
        double sample = 0.0;
        double r = measure_rtf(WUBU_SPEECH_MAX_FRAME_LEN, 32u, &sample);
        if (isfinite(r) && r > 0.0 && r < rtf_large) rtf_large = r;
        snr_large = sample;
    }
    CHECK(isfinite(rtf_small) && rtf_small > 0.0, "rtf_256=%.6f", rtf_small);
    CHECK(isfinite(rtf_large) && rtf_large > 0.0, "rtf_2048=%.6f", rtf_large);
    CHECK(isfinite(snr_small) && snr_small >= 30.0 && snr_small < 80.0,
          "8-bit codec SNR_256=%.3f dB in [30, 80)", snr_small);
    CHECK(isfinite(snr_large) && snr_large >= 30.0 && snr_large < 80.0,
          "8-bit codec SNR_2048=%.3f dB in [30, 80)", snr_large);
#if WUBU_TEST_SANITIZED
    CHECK(rtf_small < 5.0 && rtf_large < 5.0,
          "sanitized rtf bounded (%.4f, %.4f)", rtf_small, rtf_large);
#else
    CHECK(rtf_large < 0.10,
          "rtf_2048=%.6f < 0.10 (naive O(N^2) DCT measured 0.0828)", rtf_large);
    double ratio = rtf_large / (rtf_small > 1e-6 ? rtf_small : 1e-6);
    CHECK(ratio < 4.0,
          "rtf_2048/rtf_256=%.3f < 4.0 (naive O(N) scaling was ~8.4)",
          ratio);
#endif
    printf("  rtf_256=%.6f rtf_2048=%.6f ratio=%.3f snr_256=%.3f snr_2048=%.3f\n",
           rtf_small, rtf_large,
           rtf_large / (rtf_small > 1e-6 ? rtf_small : 1e-6),
           snr_small, snr_large);
}

int main(void)
{
    /* Memory check first, before other tests raise the resident high-water. */
    test_memory_scaling();
    test_dct_parity();
    test_rtf_scaling();

    printf("test_nemo_speech_codec: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
