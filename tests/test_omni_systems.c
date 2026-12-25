#define _POSIX_C_SOURCE 200809L

/*
 * test_omni_systems.c -- Deterministic tests for the self-contained Omni
 * systems, memory, streaming, serving, kernel, safety, and eval module.
 */
#include "wubu_omni_systems.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= (tol)) {                                          \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

static void put_u16le_test(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void put_u32le_test(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void put_u32be_test(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)((v >> 24) & 0xffu);
    p[1] = (uint8_t)((v >> 16) & 0xffu);
    p[2] = (uint8_t)((v >> 8) & 0xffu);
    p[3] = (uint8_t)(v & 0xffu);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-099 synthetic OCR / chart / diagram / code-screenshot renderer
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_099_synth_doc(void)
{
    uint8_t img[160u * 120u * 3u];
    uint8_t img2[sizeof(img)];
    char truth[256];
    uint64_t digest = 0u;
    uint64_t digest2 = 0u;
    WuBuSynthDocCfg cfg;
    wubu_sys_synth_doc_default_cfg(&cfg, 160u, 120u,
                                   WUBU_SYNTH_DOC_BAR_CHART);
    cfg.n_shapes = 4u;
    cfg.glyph_scale = 2u;
    int rc = wubu_sys_synth_doc_generate(&cfg, "WUBU OCR 42", img, sizeof(img),
                                         truth, sizeof(truth), &digest);
    CHECK(rc == WUBU_SYS_OK, "OMNI-099 synthetic bar chart renders");
    CHECK(digest != 0u, "OMNI-099 digest non-zero");
    CHECK(strstr(truth, "\"kind\":\"bar_chart\"") != NULL,
          "OMNI-099 ground truth includes chart kind");
    CHECK(strstr(truth, "\"objects\":4") != NULL,
          "OMNI-099 ground truth includes object count");
    CHECK(strstr(truth, "WUBU OCR 42") != NULL,
          "OMNI-099 ground truth preserves exact label text");
    size_t non_bg = 0u;
    for (size_t i = 0; i < sizeof(img); i += 3u) {
        if (img[i] != cfg.bg_rgb[0] || img[i + 1u] != cfg.bg_rgb[1] ||
            img[i + 2u] != cfg.bg_rgb[2]) {
            non_bg++;
        }
    }
    CHECK(non_bg > 100u, "OMNI-099 chart contains rendered foreground");
    rc = wubu_sys_synth_doc_generate(&cfg, "WUBU OCR 42", img2, sizeof(img2),
                                     NULL, 0u, &digest2);
    CHECK(rc == WUBU_SYS_OK && digest == digest2,
          "OMNI-099 procedural renderer is deterministic");
    CHECK(wubu_sys_synth_doc_generate(&cfg, "x", img, 8u,
                                      truth, sizeof(truth), NULL) ==
              WUBU_SYS_ERR_BOUNDS,
          "OMNI-099 undersized RGB buffer rejected");
    CHECK(wubu_sys_synth_doc_generate(&cfg, "x", img, sizeof(img),
                                      truth, 8u, NULL) ==
              WUBU_SYS_ERR_BOUNDS,
          "OMNI-099 undersized ground-truth buffer rejected");

    uint64_t seen[5];
    for (uint32_t k = 0; k < 5u; k++) {
        WuBuSynthDocCfg kcfg;
        wubu_sys_synth_doc_default_cfg(&kcfg, 96u, 64u,
                                       (WuBuSynthDocKind)k);
        kcfg.n_shapes = 3u;
        kcfg.glyph_scale = 1u;
        CHECK(wubu_sys_synth_doc_generate(&kcfg, "DOC", img, sizeof(img),
                                          truth, sizeof(truth), &seen[k]) ==
                  WUBU_SYS_OK,
              "OMNI-099 all document kinds render");
    }
    CHECK(seen[0] != seen[1] && seen[1] != seen[2] && seen[2] != seen[3],
          "OMNI-099 distinct document kinds produce distinct pixels");
    printf("[metric] OMNI-099 non_bg_pixels=%zu digest=%016llx\n", non_bg,
           (unsigned long long)digest);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-100 procedural harmonic / chord / rhythm audio
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_100_synth_audio(void)
{
    WuBuSynthAudioCfg cfg;
    wubu_sys_synth_audio_default_cfg(&cfg, 16000u, 8000u);
    cfg.n_tones = 2u;
    cfg.freqs[0] = 440.0;
    cfg.freqs[1] = 880.0;
    cfg.amps[0] = 0.6;
    cfg.amps[1] = 0.4;
    cfg.chord_shift = 1.0;
    double samples[8000];
    double rms = 0.0;
    double peak = 0.0;
    int rc = wubu_sys_synth_audio_generate(&cfg, samples, 8000u, &rms, &peak);
    CHECK(rc == WUBU_SYS_OK, "OMNI-100 harmonic audio generates");
    CHECK(rms > 0.1 && rms < 1.0, "OMNI-100 RMS in expected bounded range");
    CHECK(peak > 0.1 && peak <= 1.0, "OMNI-100 peak bounded");
    double e440 = wubu_sys_audio_goertzel_energy(samples, 8000u, 16000u, 440.0);
    double e880 = wubu_sys_audio_goertzel_energy(samples, 8000u, 16000u, 880.0);
    double e660 = wubu_sys_audio_goertzel_energy(samples, 8000u, 16000u, 660.0);
    CHECK(e440 > e660, "OMNI-100 tone 440 dominates off-frequency 660");
    CHECK(e880 > e660, "OMNI-100 harmonic 880 dominates off-frequency 660");

    WuBuSynthAudioCfg rhythm;
    wubu_sys_synth_audio_default_cfg(&rhythm, 16000u, 8000u);
    rhythm.n_tones = 1u;
    rhythm.freqs[0] = 440.0;
    rhythm.amps[0] = 1.0;
    rhythm.rhythm_period = 0.001;
    rhythm.rhythm_duty = 0.25;
    double pulsed[8000];
    double prms = 0.0;
    CHECK(wubu_sys_synth_audio_generate(&rhythm, pulsed, 8000u, &prms, NULL) ==
              WUBU_SYS_OK,
          "OMNI-100 rhythm gate runs");
    CHECK(prms < rms, "OMNI-100 rhythm duty cycle reduces energy");
    uint32_t zero_like = 0u;
    for (size_t i = 0; i < 8000u; i++) {
        if (fabs(pulsed[i]) < 1e-12) {
            zero_like++;
        }
    }
    CHECK(zero_like > 4000u, "OMNI-100 rhythm gate creates silent intervals");
    rhythm.n_tones = WUBU_SYS_SYNTH_TONES_MAX + 1u;
    CHECK(wubu_sys_synth_audio_generate(&rhythm, pulsed, 8000u, NULL, NULL) ==
              WUBU_SYS_ERR_INVALID,
          "OMNI-100 invalid tone count rejected");
    printf("[metric] OMNI-100 rms=%.6f peak=%.6f e440=%.6f e660=%.6f\n",
           rms, peak, e440, e660);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-101 shard cursor + atomic resume bookmark
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_101_cursor(void)
{
    WuBuShardCursor c;
    wubu_sys_cursor_init(&c, 0x1122334455667788ULL, 2u);
    c.modality_mask = 0x1fu;
    CHECK(wubu_sys_cursor_advance(&c, 40u, 900u, 1u) == WUBU_SYS_OK,
          "OMNI-101 cursor advance");
    CHECK(c.shard_idx == 3u && c.row_offset == 40u &&
              c.modality_tokens_emitted == 900u,
          "OMNI-101 cursor values updated");
    uint8_t encoded[64];
    size_t written = 0u;
    CHECK(wubu_sys_cursor_encode(&c, encoded, sizeof(encoded), &written) ==
                  WUBU_SYS_OK && written == 40u,
          "OMNI-101 cursor encodes fixed record");
    WuBuShardCursor decoded;
    CHECK(wubu_sys_cursor_decode(encoded, written, &decoded) == WUBU_SYS_OK,
          "OMNI-101 cursor decodes");
    CHECK(decoded.dataset_hash == c.dataset_hash &&
              decoded.shard_idx == c.shard_idx &&
              decoded.row_offset == c.row_offset &&
              decoded.modality_tokens_emitted == c.modality_tokens_emitted &&
              decoded.modality_mask == c.modality_mask,
          "OMNI-101 cursor round-trips all fields");
    encoded[17] ^= 0x40u;
    CHECK(wubu_sys_cursor_decode(encoded, written, &decoded) ==
              WUBU_SYS_ERR_CORRUPT,
          "OMNI-101 cursor checksum rejects corruption");
    CHECK(wubu_sys_cursor_advance(&c, UINT64_MAX, 0u, 0u) ==
              WUBU_SYS_ERR_BOUNDS,
          "OMNI-101 cursor overflow rejected");

    char path[128];
    snprintf(path, sizeof(path), "/tmp/wubu_cursor_%ld.bin", (long)getpid());
    unlink(path);
    CHECK(wubu_sys_cursor_save_atomic(path, &c) == WUBU_SYS_OK,
          "OMNI-101 atomic cursor save");
    WuBuShardCursor loaded;
    CHECK(wubu_sys_cursor_load(path, &loaded) == WUBU_SYS_OK,
          "OMNI-101 cursor load");
    CHECK(loaded.dataset_hash == c.dataset_hash &&
              loaded.row_offset == c.row_offset &&
              loaded.modality_tokens_emitted == c.modality_tokens_emitted,
          "OMNI-101 persisted cursor matches");
    unlink(path);
    printf("[metric] OMNI-101 cursor_row=%llu tokens=%llu\n",
           (unsigned long long)loaded.row_offset,
           (unsigned long long)loaded.modality_tokens_emitted);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-102 GAAD golden-subdivision poster layout and unpack
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t visited;
    uint64_t bytes;
    uint64_t area;
} GaadVisitState;

static int gaad_visit(void *user, const WuBuGaadTile *tile,
                      const uint8_t *pixel_bytes)
{
    GaadVisitState *state = (GaadVisitState *)user;
    (void)pixel_bytes;
    state->visited++;
    state->bytes += tile->byte_size;
    state->area += (uint64_t)tile->width * tile->height;
    return 0;
}

static void test_omni_102_gaad(void)
{
    WuBuGaadTile tiles[32];
    uint32_t n_tiles = 0u;
    double phi = 1.6180339887498948482;
    CHECK(wubu_sys_gaad_layout(320u, 200u, phi, 16u, 24u, 3u,
                               tiles, &n_tiles) == WUBU_SYS_OK,
          "OMNI-102 golden layout succeeds");
    CHECK(n_tiles >= 8u && n_tiles <= 24u, "OMNI-102 tile count honors budget");
    uint64_t area = 0u;
    uint64_t bytes = 0u;
    uint64_t expected_offset = 0u;
    uint32_t depths_positive = 0u;
    for (uint32_t i = 0; i < n_tiles; i++) {
        area += (uint64_t)tiles[i].width * tiles[i].height;
        bytes += tiles[i].byte_size;
        CHECK(tiles[i].byte_offset == expected_offset,
              "OMNI-102 tile offsets contiguous");
        expected_offset += tiles[i].byte_size;
        if (tiles[i].depth > 0u) {
            depths_positive++;
        }
    }
    CHECK(area == 320u * 200u, "OMNI-102 tiles cover exact poster area");
    CHECK(bytes == 320u * 200u * 3u, "OMNI-102 byte sizes exact");
    CHECK(depths_positive > 0u, "OMNI-102 tiles record subdivision depth");
    CHECK(tiles[0].width < 320u, "OMNI-102 first tile was golden-subdivided");

    uint8_t *payload = (uint8_t *)malloc((size_t)bytes);
    CHECK(payload != NULL, "OMNI-102 payload alloc");
    if (payload != NULL) {
        memset(payload, 0x5a, (size_t)bytes);
        GaadVisitState state = {0u, 0u, 0u};
        CHECK(wubu_sys_gaad_unpack(tiles, n_tiles, payload, (size_t)bytes,
                                   3u, gaad_visit, &state) == WUBU_SYS_OK,
              "OMNI-102 unpack visits all tiles");
        CHECK(state.visited == n_tiles && state.area == area &&
                  state.bytes == bytes,
              "OMNI-102 unpack accounting matches layout");
        CHECK(wubu_sys_gaad_unpack(tiles, n_tiles, payload,
                                   (size_t)bytes - 1u, 3u,
                                   gaad_visit, &state) == WUBU_SYS_ERR_BOUNDS,
              "OMNI-102 truncated poster rejected");
        free(payload);
    }
    CHECK(wubu_sys_gaad_layout(100u, 100u, 1.0, 8u, 8u, 3u,
                               tiles, &n_tiles) == WUBU_SYS_ERR_INVALID,
          "OMNI-102 non-golden ratio rejected");
    printf("[metric] OMNI-102 tiles=%u area=%llu bytes=%llu\n", n_tiles,
           (unsigned long long)area, (unsigned long long)bytes);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-103 cross-modal alignment quality gate
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_103_alignment(void)
{
    WuBuAlignQualityCfg cfg;
    wubu_sys_alignment_quality_default_cfg(&cfg);
    double sine[8000];
    for (size_t i = 0; i < 8000u; i++) {
        sine[i] = 0.55 * sin(2.0 * 3.14159265358979323846 *
                             440.0 * (double)i / 16000.0);
    }
    WuBuAlignQualityReport rep;
    int rc = wubu_sys_alignment_quality_eval(
        "A red tractor parked beside a golden field", sine, 8000u, &cfg, &rep);
    CHECK(rc == WUBU_SYS_OK, "OMNI-103 alignment evaluation runs");
    CHECK(rep.caption_ok, "OMNI-103 descriptive caption accepted");
    CHECK(rep.audio_ok, "OMNI-103 clean harmonic audio accepted");
    CHECK(rep.reason_mask == 0u, "OMNI-103 good pair has zero rejection bits");
    CHECK(rep.snr_db > cfg.min_snr_db, "OMNI-103 SNR metric exceeds gate");
    CHECK(rep.vad_ratio > 0.9, "OMNI-103 VAD ratio reflects active signal");
    double good_snr = rep.snr_db;
    double good_vad = rep.vad_ratio;

    wubu_sys_alignment_quality_eval("IMG_0421.jpg", sine, 8000u, &cfg, &rep);
    CHECK(!rep.caption_ok &&
              (rep.reason_mask & WUBU_ALIGN_REASON_CAPTION_FILENAME) != 0u,
          "OMNI-103 filename-only caption rejected");

    wubu_sys_alignment_quality_eval("https://example.com/image", sine, 8000u,
                                    &cfg, &rep);
    CHECK(!rep.caption_ok &&
              (rep.reason_mask & WUBU_ALIGN_REASON_CAPTION_URL) != 0u,
          "OMNI-103 URL-only caption rejected");

    double clipped[8000];
    for (size_t i = 0; i < 8000u; i++) {
        double v = sin(2.0 * 3.14159265358979323846 * 440.0 *
                       (double)i / 16000.0);
        clipped[i] = fabs(v) > 0.92 ? (v >= 0.0 ? 1.0 : -1.0) : v;
    }
    wubu_sys_alignment_quality_eval(
        "A bright signal waveform with clipped transients",
        clipped, 8000u, &cfg, &rep);
    CHECK(!rep.audio_ok &&
              (rep.reason_mask & WUBU_ALIGN_REASON_AUDIO_CLIPPED) != 0u,
          "OMNI-103 clipped audio rejected");

    double noise[8000];
    uint64_t rng = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < 8000u; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        noise[i] = ((double)(rng >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
        noise[i] *= 0.3;
    }
    wubu_sys_alignment_quality_eval(
        "A noisy recording with low signal quality", noise, 8000u, &cfg, &rep);
    CHECK(!rep.audio_ok &&
              (rep.reason_mask & WUBU_ALIGN_REASON_AUDIO_LOW_SNR) != 0u,
          "OMNI-103 noisy audio rejected by SNR gate");
    double noisy_snr = rep.snr_db;

    double silence[8000] = {0.0};
    wubu_sys_alignment_quality_eval(
        "A silent recording with no speech present", silence, 8000u, &cfg, &rep);
    CHECK(!rep.audio_ok &&
              (rep.reason_mask & WUBU_ALIGN_REASON_AUDIO_SILENT) != 0u,
          "OMNI-103 silent audio rejected");
    printf("[metric] OMNI-103 good_snr_db=%.3f good_vad=%.3f noise_snr_db=%.3f\n",
           good_snr, good_vad, noisy_snr);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-104 bounded-RAM prefetch queue with backpressure
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_104_prefetch(void)
{
    WuBuPrefetchCfg cfg = {3u, 16u, 6u};
    WuBuPrefetchQueue q;
    CHECK(wubu_sys_prefetch_init(&q, &cfg) == WUBU_SYS_OK,
          "OMNI-104 prefetch init");
    uint8_t a[6] = {1, 2, 3, 4, 5, 6};
    uint8_t b[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    uint8_t c[4] = {21, 22, 23, 24};
    CHECK(wubu_sys_prefetch_push(&q, a, sizeof(a)) == WUBU_SYS_OK,
          "OMNI-104 push first chunk");
    CHECK(wubu_sys_prefetch_push(&q, b, sizeof(b)) == WUBU_SYS_OK,
          "OMNI-104 push second chunk");
    CHECK(wubu_sys_prefetch_push(&q, c, sizeof(c)) ==
              WUBU_SYS_ERR_BACKPRESSURE,
          "OMNI-104 byte budget triggers backpressure");
    CHECK(q.backpressure_events == 1u && q.used_bytes == 14u,
          "OMNI-104 backpressure accounting");
    uint64_t first_bp = q.backpressure_events;
    size_t first_peak = q.used_bytes;
    uint8_t out[16];
    size_t out_len = 0u;
    CHECK(wubu_sys_prefetch_peek(&q, out, sizeof(out), &out_len) ==
                  WUBU_SYS_OK &&
              out_len == 6u && memcmp(out, a, 6u) == 0,
          "OMNI-104 FIFO peek returns first chunk");
    CHECK(wubu_sys_prefetch_pop(&q, out, sizeof(out), &out_len) == WUBU_SYS_OK &&
              out_len == 6u && memcmp(out, a, 6u) == 0,
          "OMNI-104 FIFO pop returns first chunk");
    CHECK(!wubu_sys_prefetch_can_resume(&q),
          "OMNI-104 still above low watermark");
    CHECK(wubu_sys_prefetch_pop(&q, out, sizeof(out), &out_len) == WUBU_SYS_OK &&
              out_len == 8u && memcmp(out, b, 8u) == 0,
          "OMNI-104 second pop returns second chunk");
    CHECK(wubu_sys_prefetch_can_resume(&q) && q.used_bytes == 0u,
          "OMNI-104 resume after draining below watermark");
    CHECK(wubu_sys_prefetch_pop(&q, out, sizeof(out), &out_len) ==
              WUBU_SYS_ERR_INVALID,
          "OMNI-104 empty pop rejected");
    wubu_sys_prefetch_free(&q);

    WuBuPrefetchCfg small = {2u, 64u, 8u};
    CHECK(wubu_sys_prefetch_init(&q, &small) == WUBU_SYS_OK,
          "OMNI-104 small queue init");
    uint8_t one = 1u;
    CHECK(wubu_sys_prefetch_push(&q, &one, 1u) == WUBU_SYS_OK &&
              wubu_sys_prefetch_push(&q, &one, 1u) == WUBU_SYS_OK,
          "OMNI-104 capacity slots fill");
    CHECK(wubu_sys_prefetch_push(&q, &one, 1u) == WUBU_SYS_ERR_BACKPRESSURE,
          "OMNI-104 slot capacity triggers backpressure");
    wubu_sys_prefetch_free(&q);
    printf("[metric] OMNI-104 backpressure_events=%llu peak_used_bytes=%zu\n",
           (unsigned long long)first_bp, first_peak);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-105 cross-modal contamination and media fingerprints
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_105_contamination(void)
{
    uint8_t img[32u * 24u * 3u];
    uint8_t near[32u * 24u * 3u];
    uint8_t other[32u * 24u * 3u];
    for (uint32_t y = 0; y < 24u; y++) {
        for (uint32_t x = 0; x < 32u; x++) {
            size_t idx = ((size_t)y * 32u + x) * 3u;
            img[idx + 0u] = (uint8_t)(x * 8u);
            img[idx + 1u] = (uint8_t)(y * 10u);
            img[idx + 2u] = 100u;
            other[idx + 0u] = (uint8_t)(248u - x * 8u);
            other[idx + 1u] = (uint8_t)(240u - y * 10u);
            other[idx + 2u] = 155u;
        }
    }
    memcpy(near, img, sizeof(img));
    size_t tweak = (5u * 32u + 7u) * 3u;
    near[tweak + 0u] = (uint8_t)(near[tweak + 0u] + 5u);

    WuBuMediaFingerprint f0, f1, f2;
    CHECK(wubu_sys_fingerprint_rgb(img, 32u, 24u, 3u, &f0) == WUBU_SYS_OK,
          "OMNI-105 RGB fingerprint");
    CHECK(wubu_sys_fingerprint_rgb(near, 32u, 24u, 3u, &f1) == WUBU_SYS_OK,
          "OMNI-105 near-duplicate RGB fingerprint");
    CHECK(wubu_sys_fingerprint_rgb(other, 32u, 24u, 3u, &f2) == WUBU_SYS_OK,
          "OMNI-105 disjoint RGB fingerprint");
    CHECK(f0.exact_hash != f1.exact_hash,
          "OMNI-105 exact hash detects pixel change");
    uint32_t diff = 0u;
    for (uint64_t v = f0.perceptual_hash ^ f1.perceptual_hash; v != 0u;
         v &= v - 1u) {
        diff++;
    }
    CHECK(diff <= 8u, "OMNI-105 perceptual hash tolerates resampling tweak");

    WuBuContaminationCfg cfg;
    wubu_sys_contamination_default_cfg(&cfg);
    WuBuContaminationReport rep;
    CHECK(wubu_sys_contamination_check(&f0, 1u, &f1, 1u, &cfg, &rep) ==
              WUBU_SYS_OK,
          "OMNI-105 contamination check runs");
    CHECK(rep.contaminated && rep.near_matches >= 1u,
          "OMNI-105 near-duplicate train/val overlap flagged");
    uint32_t near_matches = rep.near_matches;
    CHECK(wubu_sys_contamination_check(&f0, 1u, &f2, 1u, &cfg, &rep) ==
              WUBU_SYS_OK,
          "OMNI-105 disjoint contamination check runs");
    CHECK(!rep.contaminated, "OMNI-105 disjoint image not flagged");

    double a[512];
    double b[512];
    for (size_t i = 0; i < 512u; i++) {
        a[i] = sin(2.0 * 3.14159265358979323846 * 440.0 * (double)i / 16000.0);
        b[i] = sin(2.0 * 3.14159265358979323846 * 660.0 * (double)i / 16000.0);
    }
    WuBuMediaFingerprint fa, fb;
    CHECK(wubu_sys_fingerprint_audio(a, 512u, 16000u, &fa) == WUBU_SYS_OK,
          "OMNI-105 audio fingerprint");
    CHECK(wubu_sys_fingerprint_audio(b, 512u, 16000u, &fb) == WUBU_SYS_OK,
          "OMNI-105 second audio fingerprint");
    CHECK(fa.modality == 2u && fa.exact_hash != fb.exact_hash,
          "OMNI-105 distinct audio tracks hash differently");
    printf("[metric] OMNI-105 perceptual_hamming=%u near_matches=%u\n",
           diff, near_matches);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-106 2D patchify, pixel-unshuffle, depthwise Conv2D
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_106_vision_kernels(void)
{
    uint8_t rgb[4u * 4u * 3u];
    for (size_t i = 0; i < sizeof(rgb); i++) {
        rgb[i] = (uint8_t)((i * 9u + 3u) & 0xffu);
    }
    WuBuPatchKernelCfg pcfg = {2u, 255.0f};
    float patches[4u * 2u * 2u * 3u];
    uint32_t n_patches = 0u;
    CHECK(wubu_sys_kernel_patchify_rgb(rgb, 4u, 4u, &pcfg, patches,
                                       sizeof(patches) / sizeof(patches[0]),
                                       &n_patches) == WUBU_SYS_OK,
          "OMNI-106 patchify runs");
    CHECK(n_patches == 4u, "OMNI-106 produces exact patch count");
    uint8_t restored[sizeof(rgb)];
    CHECK(wubu_sys_kernel_unpatchify_rgb(patches, 4u, 4u, &pcfg, restored) ==
              WUBU_SYS_OK,
          "OMNI-106 unpatchify runs");
    CHECK(memcmp(rgb, restored, sizeof(rgb)) == 0,
          "OMNI-106 patchify/unpatchify round-trip exact");

    uint8_t unshuffled[4u * 4u * 3u];
    CHECK(wubu_sys_kernel_pixel_unshuffle_rgb(rgb, 4u, 4u, 2u, unshuffled) ==
              WUBU_SYS_OK,
          "OMNI-106 pixel-unshuffle runs");
    CHECK(memcmp(unshuffled, rgb, 3u) == 0 &&
              memcmp(unshuffled + 3u, rgb + 3u, 3u) == 0 &&
              memcmp(unshuffled + 6u, rgb + 12u, 3u) == 0,
          "OMNI-106 pixel-unshuffle preserves 2x2 subpixel layout");

    float input[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    float weights[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    WuBuDepthwiseConvCfg ccfg = {3u, 1u, 0u};
    float conv[1] = {0.0f};
    CHECK(wubu_sys_kernel_depthwise_conv2d(input, 3u, 3u, 1u, weights,
                                           &ccfg, conv) == WUBU_SYS_OK,
          "OMNI-106 depthwise Conv2D runs");
    CHECK_NEAR(conv[0], 45.0, 1e-6, "OMNI-106 3x3 sum kernel exact");
    WuBuDepthwiseConvCfg bad = {3u, 1u, 0u};
    CHECK(wubu_sys_kernel_depthwise_conv2d(input, 2u, 2u, 1u, weights, &bad,
                                           conv) == WUBU_SYS_ERR_BOUNDS,
          "OMNI-106 undersized input rejected");
    CHECK(wubu_sys_kernel_pixel_unshuffle_rgb(rgb, 4u, 4u, 3u, unshuffled) ==
              WUBU_SYS_ERR_INVALID,
          "OMNI-106 non-divisible unshuffle rejected");
    printf("[metric] OMNI-106 patches=%u conv0=%.3f\n", n_patches, conv[0]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-107 radix-2 FFT, Hann window, complex-domain resize
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_107_fft(void)
{
    double re[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double im[8] = {0.0};
    CHECK(wubu_sys_fft_radix2(re, im, 8u, false) == WUBU_SYS_OK,
          "OMNI-107 FFT impulse transform");
    for (size_t i = 0; i < 8u; i++) {
        CHECK_NEAR(re[i], 1.0, 1e-12, "OMNI-107 impulse has flat spectrum");
        CHECK_NEAR(im[i], 0.0, 1e-12, "OMNI-107 impulse spectrum real");
    }

    double r2[8];
    double i2[8];
    for (size_t i = 0; i < 8u; i++) {
        r2[i] = sin(0.4 * (double)i) + 0.2 * (double)i;
        i2[i] = cos(0.7 * (double)i);
        re[i] = r2[i];
        im[i] = i2[i];
    }
    CHECK(wubu_sys_fft_radix2(re, im, 8u, false) == WUBU_SYS_OK &&
              wubu_sys_fft_radix2(re, im, 8u, true) == WUBU_SYS_OK,
          "OMNI-107 FFT round-trip runs");
    for (size_t i = 0; i < 8u; i++) {
        CHECK_NEAR(re[i], r2[i], 1e-11, "OMNI-107 FFT round-trip real");
        CHECK_NEAR(im[i], i2[i], 1e-11, "OMNI-107 FFT round-trip imag");
    }

    double window[8];
    wubu_sys_hann_window(window, 8u);
    CHECK_NEAR(window[0], 0.0, 1e-12, "OMNI-107 Hann starts at zero");
    CHECK_NEAR(window[7], 0.0, 1e-12, "OMNI-107 Hann ends at zero");
    CHECK_NEAR(window[4], 0.9504844339512095, 1e-12,
               "OMNI-107 Hann mid-sample value");
    CHECK_NEAR(window[3], window[4], 1e-12,
               "OMNI-107 Hann window is symmetric");
    double hann_mid = window[4];
    wubu_sys_hann_window(window, 7u);
    CHECK_NEAR(window[0], 0.0, 1e-12, "OMNI-107 odd-length Hann accepted");

    double mag_in[4] = {1.0, 2.0, 3.0, 4.0};
    double sin_in[4] = {5.0, 5.0, 5.0, 5.0};
    double cos_in[4] = {7.0, 7.0, 7.0, 7.0};
    double mag_out[16], sin_out[16], cos_out[16];
    CHECK(wubu_sys_complex_resize(mag_in, sin_in, cos_in, 2u, 2u,
                                  4u, 4u, mag_out, sin_out, cos_out) ==
              WUBU_SYS_OK,
          "OMNI-107 complex-domain resize runs");
    for (size_t i = 0; i < 16u; i++) {
        CHECK_NEAR(sin_out[i], 5.0, 1e-12, "OMNI-107 sin plane constant resize");
        CHECK_NEAR(cos_out[i], 7.0, 1e-12, "OMNI-107 cos plane constant resize");
    }
    CHECK_NEAR(mag_out[0], 1.0, 1e-12, "OMNI-107 mag corner exact");
    CHECK_NEAR(mag_out[15], 4.0, 1e-12, "OMNI-107 mag opposite corner exact");
    CHECK(wubu_sys_fft_radix2(re, im, 6u, false) == WUBU_SYS_ERR_INVALID,
          "OMNI-107 non-power-of-two FFT rejected");
    printf("[metric] OMNI-107 hann_mid=%.6f resize_mag_corner=%.3f\n",
           hann_mid, mag_out[15]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-108 inter-frame SAD and 3D tubelet projection
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_108_tubelets(void)
{
    uint8_t a[3] = {1, 2, 3};
    uint8_t b[3] = {3, 2, 0};
    CHECK(wubu_sys_frame_sad_u8(a, b, 3u) == 5u,
          "OMNI-108 frame SAD exact");
    CHECK(wubu_sys_frame_sad_u8(a, a, 3u) == 0u,
          "OMNI-108 identical frame SAD zero");

    float video[2u * 2u * 4u * 1u];
    for (size_t i = 0; i < 16u; i++) {
        video[i] = (float)i;
    }
    float tubelets[2] = {0.0f, 0.0f};
    uint32_t n_tubelets = 0u;
    CHECK(wubu_sys_tubelet_project_f32(video, 2u, 2u, 4u, 1u, 2u, 2u, 2u,
                                       tubelets, &n_tubelets) == WUBU_SYS_OK,
          "OMNI-108 tubelet projection runs");
    CHECK(n_tubelets == 2u, "OMNI-108 tubelet count exact");
    CHECK_NEAR(tubelets[0], 6.5, 1e-6, "OMNI-108 left tubelet mean");
    CHECK_NEAR(tubelets[1], 8.5, 1e-6, "OMNI-108 right tubelet mean");
    CHECK(wubu_sys_tubelet_project_f32(video, 1u, 2u, 4u, 1u, 2u, 2u, 2u,
                                       tubelets, &n_tubelets) ==
              WUBU_SYS_ERR_INVALID,
          "OMNI-108 tube deeper than clip rejected");
    printf("[metric] OMNI-108 sad=%llu tubelets=(%.3f,%.3f)\n",
           (unsigned long long)wubu_sys_frame_sad_u8(a, b, 3u),
           tubelets[0], tubelets[1]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-113 heterogeneous modality-parallel worker scheduler
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_113_swarm(void)
{
    WuBuSwarmCfg cfg = {1u, 1u};
    WuBuSwarmWorker workers[4] = {
        {0u, WUBU_SWARM_ROLE_DECODE, 0u},
        {1u, WUBU_SWARM_ROLE_DECODE, 5u},
        {2u, WUBU_SWARM_ROLE_COMPUTE, 0u},
        {3u, WUBU_SWARM_ROLE_STREAM, 0u}
    };
    WuBuSwarmTask tasks[4] = {
        {10u, WUBU_SWARM_ROLE_DECODE, 1u, 10u},
        {11u, WUBU_SWARM_ROLE_COMPUTE, 0u, 4u},
        {12u, WUBU_SWARM_ROLE_DECODE, 1u, 3u},
        {13u, WUBU_SWARM_ROLE_STREAM, 2u, 2u}
    };
    WuBuTaskAssignment assign[4];
    uint64_t makespan = 0u;
    CHECK(wubu_sys_swarm_schedule(&cfg, tasks, 4u, workers, 4u,
                                  assign, 4u, &makespan) == WUBU_SYS_OK,
          "OMNI-113 swarm schedule runs");
    CHECK(makespan == 10u, "OMNI-113 makespan balances decode straggler");
    CHECK(assign[0].worker_id == 0u && assign[2].worker_id == 1u,
          "OMNI-113 decode tasks assigned only to decode workers");
    CHECK(assign[1].worker_id == 2u,
          "OMNI-113 compute task assigned only to compute worker");
    CHECK(assign[3].worker_id == 3u,
          "OMNI-113 stream task uses available stream worker");
    WuBuSwarmCfg bad = {1u, 2u};
    CHECK(wubu_sys_swarm_schedule(&bad, tasks, 4u, workers, 4u,
                                  assign, 4u, &makespan) ==
              WUBU_SYS_ERR_INVALID,
          "OMNI-113 insufficient compute workers rejected");
    CHECK(wubu_sys_swarm_schedule(&cfg, tasks, 4u, workers, 4u,
                                  assign, 2u, &makespan) ==
              WUBU_SYS_ERR_BOUNDS,
          "OMNI-113 undersized assignment buffer rejected");
    printf("[metric] OMNI-113 makespan=%llu decode_workers=(%u,%u)\n",
           (unsigned long long)makespan, assign[0].worker_id,
           assign[2].worker_id);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-115 fused tangent lift + 3D TMRoPE + Poincare exp_0
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_115_fused_manifold(void)
{
    WuBuFusedManifoldCfg cfg;
    wubu_sys_fused_manifold_default_cfg(&cfg, 8u);
    cfg.curvature = 0.75;
    cfg.tangent_beta = 0.8;
    cfg.theta_base = 1000.0;
    cfg.scale_t = 1.2;
    cfg.scale_y = 0.7;
    cfg.scale_x = 0.3;
    cfg.pairs_t = 1u;
    cfg.pairs_y = 1u;
    cfg.pairs_x = 2u;

    double in[8] = {0.2, -0.1, 0.4, 0.3, -0.2, 0.5, 0.1, -0.35};
    double fused[8];
    double rotated[8];
    double lifted[8];
    double ref[8];
    CHECK(wubu_sys_tmrope_apply(&cfg, 3, 2, 5, 8u, in, rotated) == WUBU_SYS_OK,
          "OMNI-115 TMRoPE reference runs");
    double norm_in = 0.0;
    double norm_rot = 0.0;
    for (size_t i = 0; i < 8u; i++) {
        norm_in += in[i] * in[i];
        norm_rot += rotated[i] * rotated[i];
    }
    CHECK_NEAR(norm_rot, norm_in, 1e-12, "OMNI-115 TMRoPE preserves norm");
    for (size_t i = 0; i < 8u; i++) {
        lifted[i] = rotated[i] * cfg.tangent_beta;
    }
    CHECK(wubu_sys_poincare_exp_zero(cfg.curvature, lifted, 8u, ref) ==
              WUBU_SYS_OK,
          "OMNI-115 Poincare exp_0 reference runs");
    CHECK(wubu_sys_fused_tmrope_exp_zero(&cfg, 3, 2, 5, 8u, in, fused) ==
              WUBU_SYS_OK,
          "OMNI-115 fused tangent/TMRoPE/exp_0 runs");
    for (size_t i = 0; i < 8u; i++) {
        CHECK_NEAR(fused[i], ref[i], 1e-12,
                   "OMNI-115 fused output matches scalar reference");
    }
    double ball_norm = 0.0;
    for (size_t i = 0; i < 8u; i++) {
        ball_norm += fused[i] * fused[i];
    }
    double chi = sqrt(cfg.curvature * ball_norm);
    CHECK(chi < 1.0 && chi > 0.0, "OMNI-115 output stays inside Poincare ball");
    WuBuFusedManifoldCfg bad = cfg;
    bad.pairs_x = 1u;
    CHECK(wubu_sys_fused_tmrope_exp_zero(&bad, 3, 2, 5, 8u, in, fused) ==
              WUBU_SYS_ERR_INVALID,
          "OMNI-115 inconsistent pair partition rejected");
    printf("[metric] OMNI-115 fused_chi=%.6f norm_err=%.2e\n", chi,
           fabs(norm_rot - norm_in));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-116 sparse backward through frozen modality modules
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_116_sparse_backward(void)
{
    double w0[4] = {1.0, 0.0, 0.0, 1.0};
    double w1[2] = {1.0, 2.0};
    double in0[2] = {0.5, -0.25};
    double in1[2] = {3.0, 4.0};
    double grad_out[1] = {1.0};
    double grad_in_full[2] = {0.0, 0.0};
    double gw0_full[4] = {0.0};
    double gw1_full[2] = {0.0};
    double *gw_full[2] = {gw0_full, gw1_full};
    WuBuGradModule modules[2] = {
        {2u, 2u, w0, in0, true},
        {2u, 1u, w1, in1, true}
    };
    WuBuSparseBackwardStats stats;
    CHECK(wubu_sys_sparse_backward(modules, 2u, grad_out, grad_in_full,
                                   gw_full, false, &stats) == WUBU_SYS_OK,
          "OMNI-116 full sparse backward runs");
    CHECK(stats.modules_trained == 2u &&
              stats.modules_frozen_skipped == 0u && !stats.early_exit,
          "OMNI-116 all trainable modules backpropagate");
    size_t full_trained = stats.modules_trained;
    CHECK_NEAR(grad_in_full[0], 1.0, 1e-12, "OMNI-116 grad input dim 0");
    CHECK_NEAR(grad_in_full[1], 2.0, 1e-12, "OMNI-116 grad input dim 1");
    CHECK_NEAR(gw1_full[0], 3.0, 1e-12, "OMNI-116 layer1 grad w0");
    CHECK_NEAR(gw1_full[1], 4.0, 1e-12, "OMNI-116 layer1 grad w1");
    CHECK_NEAR(gw0_full[0], 0.5, 1e-12, "OMNI-116 layer0 grad w00");
    CHECK_NEAR(gw0_full[3], -0.5, 1e-12, "OMNI-116 layer0 grad w11");

    double grad_in_sparse[2] = {77.0, 77.0};
    double gw0_sparse[4] = {9.0, 9.0, 9.0, 9.0};
    double gw1_sparse[2] = {9.0, 9.0};
    double *gw_sparse[2] = {gw0_sparse, gw1_sparse};
    modules[1].requires_grad = false;
    CHECK(wubu_sys_sparse_backward(modules, 2u, grad_out, grad_in_sparse,
                                   gw_sparse, true, &stats) == WUBU_SYS_OK,
          "OMNI-116 frozen early-exit backward runs");
    CHECK(stats.early_exit && stats.modules_trained == 0u &&
              stats.modules_frozen_skipped == 1u,
          "OMNI-116 frozen module stops upward propagation");
    CHECK(gw0_sparse[0] == 9.0 && gw1_sparse[0] == 9.0,
          "OMNI-116 frozen skip leaves weight gradients untouched");
    CHECK_NEAR(grad_in_sparse[0], 1.0, 1e-12, "OMNI-116 early-exit input grad");
    CHECK_NEAR(grad_in_sparse[1], 2.0, 1e-12, "OMNI-116 early-exit input grad 2");
    printf("[metric] OMNI-116 full_trained=%zu frozen_skip=%zu grad_norm=%.6f\n",
           full_trained, stats.modules_frozen_skipped, stats.grad_norm);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-117 checksummed streaming session state snapshot
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_117_state_snapshot(void)
{
    WuBuStreamState st;
    CHECK(wubu_sys_stream_state_init(&st, 3u, 2u, 4u) == WUBU_SYS_OK,
          "OMNI-117 stream state init");
    st.step = 99u;
    st.state[0] = 0.25;
    st.state[1] = -0.50;
    st.state[2] = 0.75;
    st.keyframes[0] = 1.0;
    st.keyframes[1] = 2.0;
    st.keyframes[2] = 3.0;
    st.keyframes[3] = 4.0;
    st.keyframes[4] = 5.0;
    st.keyframes[5] = 6.0;
    st.audio_tail[0] = -0.1;
    st.audio_tail[1] = 0.2;
    st.audio_tail[2] = -0.3;
    st.audio_tail[3] = 0.4;
    uint8_t buf[512];
    size_t written = 0u;
    CHECK(wubu_sys_stream_state_encode(&st, buf, sizeof(buf), &written) ==
              WUBU_SYS_OK,
          "OMNI-117 snapshot encodes");
    CHECK(written > 32u, "OMNI-117 snapshot includes state payload");
    size_t snapshot_bytes = written;
    uint64_t snapshot_step = st.step;
    WuBuStreamState dec;
    CHECK(wubu_sys_stream_state_decode(buf, written, &dec) == WUBU_SYS_OK,
          "OMNI-117 snapshot decodes");
    CHECK(dec.step == st.step && dec.dim == st.dim &&
              dec.keyframe_count == st.keyframe_count &&
              dec.audio_tail_len == st.audio_tail_len,
          "OMNI-117 snapshot metadata round-trips");
    CHECK(memcmp(dec.state, st.state, 3u * sizeof(double)) == 0 &&
              memcmp(dec.keyframes, st.keyframes, 6u * sizeof(double)) == 0 &&
              memcmp(dec.audio_tail, st.audio_tail, 4u * sizeof(double)) == 0,
          "OMNI-117 snapshot tensors round-trip");
    buf[written - 1u] ^= 0x01u;
    WuBuStreamState bad;
    CHECK(wubu_sys_stream_state_decode(buf, written, &bad) ==
              WUBU_SYS_ERR_CORRUPT,
          "OMNI-117 checksum rejects payload corruption");
    CHECK(wubu_sys_stream_state_decode(buf, written - 1u, &bad) ==
              WUBU_SYS_ERR_CORRUPT,
          "OMNI-117 truncated snapshot rejected");
    wubu_sys_stream_state_free(&dec);
    wubu_sys_stream_state_free(&st);
    printf("[metric] OMNI-117 snapshot_bytes=%zu step=%llu\n", snapshot_bytes,
           (unsigned long long)snapshot_step);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-118 optional Vulkan offload hook + CPU fallback
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t calls;
} OffloadHookState;

static int offload_test_hook(void *context, uint32_t op, size_t elements,
                             const double *in, double *out)
{
    OffloadHookState *state = (OffloadHookState *)context;
    (void)op;
    state->calls++;
    for (size_t i = 0; i < elements; i++) {
        out[i] = in[i] * 2.0;
    }
    return 0;
}

static void test_omni_118_offload(void)
{
    wubu_sys_offload_reset_hook();
    WuBuOffloadCfg cfg;
    wubu_sys_offload_default_cfg(&cfg);
    WuBuOffloadDecision dec;
    CHECK(wubu_sys_offload_select(&cfg, 10000u, &dec) == WUBU_SYS_OK &&
              dec.selected == WUBU_SYS_BACKEND_CPU &&
              strcmp(wubu_sys_backend_name(dec.selected), "cpu") == 0,
          "OMNI-118 CPU backend selected by default");
    cfg.requested = WUBU_SYS_BACKEND_VULKAN;
    cfg.min_elements = 1024u;
    CHECK(wubu_sys_offload_select(&cfg, 2048u, &dec) == WUBU_SYS_OK &&
              dec.selected == WUBU_SYS_BACKEND_CPU && dec.fallback_used,
          "OMNI-118 missing Vulkan hook falls back to CPU");
    double in[4] = {1.0, 2.0, 3.0, 4.0};
    double out[4] = {0.0};
    CHECK(wubu_sys_offload_run(&cfg, 0u, 4u, in, out, &dec) == WUBU_SYS_OK &&
              dec.fallback_used && dec.selected == WUBU_SYS_BACKEND_CPU &&
              out[3] == in[3],
          "OMNI-118 CPU fallback executes exact reference");
    OffloadHookState hook_state = {0u};
    cfg.min_elements = 2u;
    CHECK(wubu_sys_offload_set_hook(offload_test_hook, &hook_state) ==
              WUBU_SYS_OK,
          "OMNI-118 Vulkan hook registration");
    CHECK(wubu_sys_offload_run(&cfg, 0u, 4u, in, out, &dec) == WUBU_SYS_OK &&
              dec.offloaded && dec.selected == WUBU_SYS_BACKEND_VULKAN &&
              hook_state.calls == 1u && out[3] == 8.0,
          "OMNI-118 Vulkan dispatch hook used when available");
    bool hook_offloaded = dec.offloaded;
    wubu_sys_offload_reset_hook();
    cfg.min_elements = 1024u;
    cfg.allow_cpu_fallback = false;
    CHECK(wubu_sys_offload_select(&cfg, 2048u, &dec) ==
              WUBU_SYS_ERR_UNSUPPORTED,
          "OMNI-118 strict Vulkan request fails without hook");
    printf("[metric] OMNI-118 offloaded=%d calls=%u\n",
           hook_offloaded ? 1 : 0, hook_state.calls);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-119 per-modality live telemetry
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_119_telemetry(void)
{
    WuBuTelemetry telemetry;
    wubu_sys_telemetry_init(&telemetry);
    CHECK(wubu_sys_telemetry_add(&telemetry, WUBU_TELEM_TEXT, 100u,
                                 50.0, 2.0, 20.0, 0.9, 4.0, 0.5) ==
              WUBU_SYS_OK,
          "OMNI-119 add text telemetry");
    CHECK(wubu_sys_telemetry_add(&telemetry, WUBU_TELEM_IMAGE, 50u,
                                 40.0, 1.0, 30.0, 0.8, 1.0, 0.2) ==
              WUBU_SYS_OK,
          "OMNI-119 add image telemetry");
    char json[1024];
    double macro_loss = 0.0;
    double mean_chi = 0.0;
    CHECK(wubu_sys_telemetry_json(&telemetry, json, sizeof(json),
                                  &macro_loss, &mean_chi) == WUBU_SYS_OK,
          "OMNI-119 telemetry JSON renders");
    CHECK(strstr(json, "\"text\"") != NULL &&
              strstr(json, "\"image\"") != NULL &&
              strstr(json, "\"tok_per_s\":50.000") != NULL &&
              strstr(json, "\"operating_point\":1.000000") != NULL,
          "OMNI-119 JSON exposes per-modality tok/s and operating point");
    CHECK_NEAR(macro_loss, 0.65, 1e-12, "OMNI-119 macro loss exact");
    CHECK_NEAR(mean_chi, 0.6, 1e-12, "OMNI-119 mean operating point exact");
    size_t json_len = strlen(json);
    CHECK(wubu_sys_telemetry_add(&telemetry, WUBU_TELEM_TEXT, 0u,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) ==
              WUBU_SYS_ERR_INVALID,
          "OMNI-119 zero-token telemetry rejected");
    CHECK(wubu_sys_telemetry_json(&telemetry, json, 8u,
                                  NULL, NULL) == WUBU_SYS_ERR_BOUNDS,
          "OMNI-119 undersized telemetry buffer rejected");
    printf("[metric] OMNI-119 macro_loss=%.6f mean_chi=%.6f json_bytes=%zu\n",
           macro_loss, mean_chi, json_len);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-120 deterministic malformed-media probes
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_120_media_probes(void)
{
    uint8_t png[45];
    memset(png, 0, sizeof(png));
    static const uint8_t sig[8] = {0x89u, 0x50u, 0x4eu, 0x47u,
                                   0x0du, 0x0au, 0x1au, 0x0au};
    memcpy(png, sig, 8u);
    png[11] = 13u;
    memcpy(png + 12u, "IHDR", 4u);
    put_u32be_test(png + 16u, 16u);
    put_u32be_test(png + 20u, 8u);
    png[24] = 8u;
    png[25] = 2u;
    static const uint8_t iend[12] = {0u, 0u, 0u, 0u, 0x49u, 0x45u,
                                     0x4eu, 0x44u, 0xaeu, 0x42u,
                                     0x60u, 0x82u};
    memcpy(png + 33u, iend, sizeof(iend));
    WuBuMediaProbe probe;
    CHECK(wubu_sys_media_probe_png(png, sizeof(png), &probe) == WUBU_SYS_OK,
          "OMNI-120 valid PNG probe accepts minimal PNG");
    CHECK(probe.width == 16u && probe.height == 8u && probe.channels == 3u,
          "OMNI-120 PNG dimensions/channels parsed");
    uint32_t png_w = probe.width;
    uint32_t png_h = probe.height;
    uint8_t bad_png[45];
    memcpy(bad_png, png, sizeof(png));
    memset(bad_png + 16u, 0, 4u);
    CHECK(wubu_sys_media_probe_png(bad_png, sizeof(bad_png), &probe) ==
              WUBU_SYS_ERR_CORRUPT && !probe.dimensions_ok,
          "OMNI-120 zero-width PNG rejected");
    CHECK(wubu_sys_media_probe_png(png, 20u, &probe) == WUBU_SYS_ERR_CORRUPT,
          "OMNI-120 truncated PNG rejected");

    uint8_t wav[44];
    memset(wav, 0, sizeof(wav));
    memcpy(wav, "RIFF", 4u);
    put_u32le_test(wav + 4u, 36u);
    memcpy(wav + 8u, "WAVE", 4u);
    memcpy(wav + 12u, "fmt ", 4u);
    put_u32le_test(wav + 16u, 16u);
    put_u16le_test(wav + 20u, 1u);
    put_u16le_test(wav + 22u, 2u);
    put_u32le_test(wav + 24u, 48000u);
    put_u32le_test(wav + 28u, 192000u);
    put_u16le_test(wav + 32u, 4u);
    put_u16le_test(wav + 34u, 16u);
    memcpy(wav + 36u, "data", 4u);
    put_u32le_test(wav + 40u, 4u);
    uint8_t wav_full[48];
    memcpy(wav_full, wav, 44u);
    memset(wav_full + 44u, 0, 4u);
    CHECK(wubu_sys_media_probe_wav(wav_full, sizeof(wav_full), &probe) ==
              WUBU_SYS_OK,
          "OMNI-120 valid WAV probe accepts canonical WAV");
    CHECK(probe.sample_rate == 48000u && probe.channels == 2u &&
              probe.payload_bytes == 4u,
          "OMNI-120 WAV metadata parsed");
    uint32_t wav_sr = probe.sample_rate;
    uint32_t wav_channels = probe.channels;
    CHECK(wubu_sys_media_probe_wav(wav, 44u, &probe) == WUBU_SYS_ERR_CORRUPT,
          "OMNI-120 truncated WAV data rejected");

    uint8_t tile[20];
    memset(tile, 0, sizeof(tile));
    tile[0] = 'Z';
    tile[1] = 'S';
    put_u32le_test(tile + 2u, 2u);
    put_u32le_test(tile + 6u, 2u);
    put_u16le_test(tile + 10u, 1u);
    put_u32le_test(tile + 12u, 4u);
    CHECK(wubu_sys_media_probe_zephyr_tile(tile, sizeof(tile), &probe) ==
              WUBU_SYS_OK,
          "OMNI-120 valid Zephyr tile probe");
    CHECK(probe.width == 2u && probe.height == 2u &&
              probe.payload_bytes == 4u,
          "OMNI-120 Zephyr tile header parsed");
    uint32_t tile_w = probe.width;
    uint32_t tile_h = probe.height;
    CHECK(wubu_sys_media_probe_zephyr_tile(tile, 16u, &probe) ==
              WUBU_SYS_ERR_CORRUPT,
          "OMNI-120 truncated Zephyr tile rejected");
    put_u32le_test(tile + 2u, 0u);
    CHECK(wubu_sys_media_probe_zephyr_tile(tile, sizeof(tile), &probe) ==
              WUBU_SYS_ERR_CORRUPT,
          "OMNI-120 zero-dimension Zephyr tile rejected");
    printf("[metric] OMNI-120 png=%ux%u wav_sr=%u ch=%u tile=%ux%u\n",
           png_w, png_h, wav_sr, wav_channels, tile_w, tile_h);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-123 Modality Maturity Index
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_123_mmi(void)
{
    WuBuMmiProbe probe = {10u, 10u, 10u, 4u, 10u, 5u, 10u, 3u};
    WuBuMmiReport rep;
    CHECK(wubu_sys_mmi_eval(&probe, 0.2, &rep) == WUBU_SYS_OK,
          "OMNI-123 MMI evaluation runs");
    CHECK_NEAR(rep.full_accuracy, 1.0, 1e-12, "OMNI-123 full accuracy");
    CHECK_NEAR(rep.best_ablation_accuracy, 0.5, 1e-12,
               "OMNI-123 best ablation accuracy");
    CHECK_NEAR(rep.mmi_gain, 0.5, 1e-12, "OMNI-123 maturity gain");
    CHECK(rep.fuses_simultaneous_modalities,
          "OMNI-123 positive gain passes fusion threshold");
    double good_mmi = rep.mmi_gain;
    bool good_mmi_fused = rep.fuses_simultaneous_modalities;

    WuBuMmiProbe shortcut = {10u, 6u, 10u, 8u, 10u, 5u, 10u, 4u};
    CHECK(wubu_sys_mmi_eval(&shortcut, 0.2, &rep) == WUBU_SYS_OK,
          "OMNI-123 shortcut evaluation runs");
    CHECK_NEAR(rep.mmi_gain, -0.2, 1e-12,
               "OMNI-123 text shortcut produces negative gain");
    CHECK(!rep.fuses_simultaneous_modalities,
          "OMNI-123 text shortcut fails fusion gate");
    WuBuMmiProbe empty = {0u, 0u, 10u, 4u, 10u, 5u, 10u, 3u};
    CHECK(wubu_sys_mmi_eval(&empty, 0.2, &rep) == WUBU_SYS_ERR_INVALID,
          "OMNI-123 empty probe rejected");
    printf("[metric] OMNI-123 mmi_gain=%.6f fused=%d\n", good_mmi,
           good_mmi_fused ? 1 : 0);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-124 PSNR, SSIM, chroma-histogram EMD
 * ═══════════════════════════════════════════════════════════════════════════ */

static void omni124_rgb_to_gray(const uint8_t *rgb, size_t n_pixels,
                                uint8_t *gray)
{
    for (size_t i = 0; i < n_pixels; i++) {
        uint32_t r = rgb[i * 3u + 0u];
        uint32_t g = rgb[i * 3u + 1u];
        uint32_t b = rgb[i * 3u + 2u];
        gray[i] = (uint8_t)((77u * r + 150u * g + 29u * b + 128u) >> 8u);
    }
}

static void omni124_make_natural_frame(uint8_t *rgb, uint32_t w, uint32_t h,
                                       uint32_t frame_idx)
{
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            double fx = (double)x / (double)w;
            double fy = (double)y / (double)h;
            double wave = 88.0 +
                48.0 * sin(19.5 * fx + 0.7 * (double)frame_idx) +
                32.0 * cos(27.0 * fy + 0.4 * (double)frame_idx);
            double tex = 18.0 * sin(69.0 * fx + 19.0 * fy) +
                         12.0 * cos(107.0 * fy - 25.0 * fx) +
                          8.0 * sin(23.0 * fx * fy + 0.3);
            uint32_t hash = (uint32_t)x * 374761393u +
                            (uint32_t)y * 668265263u +
                            (frame_idx + 1u) * 1442695041u;
            hash = (hash ^ (hash >> 13u)) * 1274126177u;
            int grain = (int)((hash >> 24u) & 0xFFu) - 128;
            grain /= 14;
            int r = (int)(wave + 0.90 * tex) + grain;
            int g = (int)(wave * 0.86 + 1.10 * tex) + grain + 18;
            int b = (int)(wave * 0.72 - 0.80 * tex) + grain + 32;
            if (x > w / 5u && x < w / 2u && y > h / 4u && y < h / 2u) {
                r += 52; g += 28;
            }
            if (x > w / 2u && x < w - w / 8u && y > h / 2u && y < h - h / 8u) {
                g += 26; b += 58;
            }
            if ((uint32_t)(x + y) == (w + frame_idx * 3u)) {
                r = 232; g = 206; b = 58;
            }
            if (r < 0) r = 0;
            if (r > 255) r = 255;
            if (g < 0) g = 0;
            if (g > 255) g = 255;
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            size_t idx = ((size_t)y * w + x) * 3u;
            rgb[idx + 0u] = (uint8_t)r;
            rgb[idx + 1u] = (uint8_t)g;
            rgb[idx + 2u] = (uint8_t)b;
        }
    }
}

static void omni124_corrupt_rgb(uint8_t *rgb, uint32_t w, uint32_t h)
{
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            if (((x * 13u + y * 7u + x * y) % 4u) != 0u) continue;
            size_t idx = ((size_t)y * w + x) * 3u;
            uint8_t v = (((x + y) & 1u) != 0u) ? 255u : 0u;
            rgb[idx + 0u] = v;
            rgb[idx + 1u] = (uint8_t)(255u - v);
            rgb[idx + 2u] = v;
        }
    }
}

static void test_omni_124_visual_metrics(void)
{
    const uint32_t w = 256u;
    const uint32_t h = 256u;
    const size_t n_pix = (size_t)w * h;
    const size_t n_bytes = n_pix * 3u;

    WuBuVisualMetricCfg cfg;
    wubu_sys_visual_metric_default_cfg(&cfg);
    WuBuVisualCodecCfg ccfg;
    wubu_sys_visual_codec_default_cfg(&ccfg);

    uint8_t *ref = (uint8_t *)malloc(n_bytes);
    uint8_t *rec = (uint8_t *)malloc(n_bytes);
    uint8_t *corrupt = (uint8_t *)malloc(n_bytes);
    uint8_t *gray_ref = (uint8_t *)malloc(n_pix);
    uint8_t *gray_rec = (uint8_t *)malloc(n_pix);
    uint8_t *gray_bad = (uint8_t *)malloc(n_pix);
    size_t pack_cap = wubu_sys_visual_encoded_size(w, h, 1u, &ccfg);
    uint8_t *packed = (uint8_t *)malloc(pack_cap ? pack_cap : 1u);
    CHECK(ref && rec && corrupt && gray_ref && gray_rec && gray_bad &&
              packed && pack_cap > 0u,
          "OMNI-124 codec buffers allocated");
    if (!ref || !rec || !corrupt || !gray_ref || !gray_rec || !gray_bad ||
        !packed || pack_cap == 0u) {
        free(ref); free(rec); free(corrupt);
        free(gray_ref); free(gray_rec); free(gray_bad); free(packed);
        return;
    }

    omni124_make_natural_frame(ref, w, h, 0u);
    double psnr_same = wubu_sys_psnr(ref, ref, n_bytes, cfg.max_value);
    omni124_rgb_to_gray(ref, n_pix, gray_ref);
    double ssim_same = wubu_sys_ssim_gray(gray_ref, gray_ref, w, h, &cfg);
    double emd_same = wubu_sys_chroma_hist_emd(ref, ref, n_pix, &cfg);
    CHECK(isinf(psnr_same), "OMNI-124 identical PSNR is infinite");
    CHECK_NEAR(ssim_same, 1.0, 1e-12, "OMNI-124 identical SSIM is one");
    CHECK_NEAR(emd_same, 0.0, 1e-12, "OMNI-124 identical histogram EMD zero");

    size_t packed_len = 0u;
    CHECK(wubu_sys_visual_encode_rgb(ref, w, h, &ccfg, packed, pack_cap,
                                     &packed_len) == WUBU_SYS_OK,
          "OMNI-124 natural image encodes");
    CHECK(packed_len == pack_cap, "OMNI-124 image codec reports exact length");
    CHECK(packed_len * 2u <= n_bytes,
          "OMNI-124 genuine compression <= 0.50x raw");
    CHECK(wubu_sys_visual_decode_rgb(packed, packed_len, w, h, &ccfg, rec) ==
              WUBU_SYS_OK,
          "OMNI-124 structured image decodes");
    omni124_rgb_to_gray(rec, n_pix, gray_rec);
    double psnr_img = wubu_sys_psnr(ref, rec, n_bytes, cfg.max_value);
    double ssim_img = wubu_sys_ssim_gray(gray_ref, gray_rec, w, h, &cfg);
    CHECK(isfinite(psnr_img) && psnr_img >= 32.0,
          "OMNI-124 reconstructed image PSNR >= 32 dB");
    CHECK(isfinite(ssim_img) && ssim_img >= 0.92,
          "OMNI-124 reconstructed image windowed SSIM >= 0.92");

    memcpy(corrupt, rec, n_bytes);
    omni124_corrupt_rgb(corrupt, w, h);
    omni124_rgb_to_gray(corrupt, n_pix, gray_bad);
    double psnr_bad = wubu_sys_psnr(ref, corrupt, n_bytes, cfg.max_value);
    double ssim_bad = wubu_sys_ssim_gray(gray_ref, gray_bad, w, h, &cfg);
    double emd_bad = wubu_sys_chroma_hist_emd(ref, corrupt, n_pix, &cfg);
    CHECK(isfinite(psnr_bad) && psnr_bad < 32.0 && psnr_bad < psnr_img,
          "OMNI-124 corrupted image PSNR drops below threshold");
    CHECK(ssim_bad < 0.92 && ssim_bad < ssim_img,
          "OMNI-124 corrupted image SSIM drops below threshold");
    CHECK(emd_bad > emd_same, "OMNI-124 corrupted image histogram EMD rises");

    size_t corrupt_off = packed_len > 40u ? packed_len - 2u : 0u;
    packed[corrupt_off] ^= 0xFFu;
    CHECK(wubu_sys_visual_decode_rgb(packed, packed_len, w, h, &ccfg, rec) !=
              WUBU_SYS_OK,
          "OMNI-124 decode rejects corrupted image bitstream");

    const uint32_t n_frames = 4u;
    uint8_t *frames = (uint8_t *)malloc((size_t)n_frames * n_bytes);
    uint8_t *dec_frames = (uint8_t *)malloc((size_t)n_frames * n_bytes);
    size_t vpack_cap = wubu_sys_visual_encoded_size(w, h, n_frames, &ccfg);
    uint8_t *vpacked = (uint8_t *)malloc(vpack_cap ? vpack_cap : 1u);
    CHECK(frames && dec_frames && vpacked && vpack_cap > 0u,
          "OMNI-124 video codec buffers allocated");
    if (frames && dec_frames && vpacked && vpack_cap > 0u) {
        for (uint32_t f = 0; f < n_frames; f++) {
            omni124_make_natural_frame(frames + (size_t)f * n_bytes, w, h, f);
        }
        size_t vpacked_len = 0u;
        CHECK(wubu_sys_video_encode_rgb(frames, n_frames, w, h, &ccfg, vpacked,
                                        vpack_cap, &vpacked_len) == WUBU_SYS_OK,
              "OMNI-124 structured video encodes");
        CHECK(wubu_sys_video_decode_rgb(vpacked, vpacked_len, w, h, &ccfg,
                                        dec_frames,
                                        (size_t)n_frames * n_bytes) ==
                  WUBU_SYS_OK,
              "OMNI-124 structured video decodes");
        double vpsnr_sum = 0.0;
        double vssim_min = 1.0;
        for (uint32_t f = 0; f < n_frames; f++) {
            uint8_t *fr = frames + (size_t)f * n_bytes;
            uint8_t *fd = dec_frames + (size_t)f * n_bytes;
            double p = wubu_sys_psnr(fr, fd, n_bytes, cfg.max_value);
            omni124_rgb_to_gray(fr, n_pix, gray_bad);
            omni124_rgb_to_gray(fd, n_pix, gray_rec);
            double s = wubu_sys_ssim_gray(gray_bad, gray_rec, w, h, &cfg);
            vpsnr_sum += p;
            if (s < vssim_min) vssim_min = s;
        }
        double vpsnr = vpsnr_sum / (double)n_frames;
        CHECK(vpacked_len * 2u <= (size_t)n_frames * n_bytes,
              "OMNI-124 video compression <= 0.50x raw");
        CHECK(isfinite(vpsnr) && vpsnr >= 32.0,
              "OMNI-124 reconstructed video mean PSNR >= 32 dB");
        CHECK(isfinite(vssim_min) && vssim_min >= 0.92,
              "OMNI-124 reconstructed video minimum SSIM >= 0.92");

        uint8_t *frame_bad = dec_frames + (size_t)2u * n_bytes;
        omni124_corrupt_rgb(frame_bad, w, h);
        omni124_rgb_to_gray(frames + (size_t)2u * n_bytes, n_pix, gray_bad);
        omni124_rgb_to_gray(frame_bad, n_pix, gray_rec);
        double p_bad = wubu_sys_psnr(frames + (size_t)2u * n_bytes, frame_bad,
                                     n_bytes, cfg.max_value);
        double s_bad = wubu_sys_ssim_gray(gray_bad, gray_rec, w, h, &cfg);
        CHECK(p_bad < 32.0, "OMNI-124 corrupted video frame PSNR drops");
        CHECK(s_bad < 0.92, "OMNI-124 corrupted video frame SSIM drops");
        printf("[metric] OMNI-124 video_psnr=%.3f video_ssim=%.6f "
               "corrupt_video_psnr=%.3f corrupt_video_ssim=%.6f\n",
               vpsnr, vssim_min, p_bad, s_bad);
    }
    free(frames);
    free(dec_frames);
    free(vpacked);

    printf("[metric] OMNI-124 psnr=%.3f ssim=%.6f emd=%.6f "
           "corrupt_psnr=%.3f corrupt_ssim=%.6f\n",
           psnr_img, ssim_img, emd_same, psnr_bad, ssim_bad);
    free(ref);
    free(rec);
    free(corrupt);
    free(gray_ref);
    free(gray_rec);
    free(gray_bad);
    free(packed);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-127 continuous motor-action chunk quantization / decoding
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_127_action_chunks(void)
{
    WuBuActionChunkCfg cfg;
    wubu_sys_action_chunk_default_cfg(&cfg, 4u, 2u, 256u);
    cfg.min_value[0] = -2.0;
    cfg.max_value[0] = 2.0;
    cfg.min_value[1] = 0.0;
    cfg.max_value[1] = 1.0;
    double actions[8] = {
        -1.9, 0.1, -1.0, 0.3, 0.0, 0.5, 1.9, 0.9
    };
    uint16_t tokens[8] = {0u};
    CHECK(wubu_sys_action_chunk_quantize(&cfg, actions, 8u, tokens, 8u) ==
              WUBU_SYS_OK,
          "OMNI-127 action chunk quantizes");
    double decoded[8] = {0.0};
    double max_error = 0.0;
    CHECK(wubu_sys_action_chunk_decode(&cfg, tokens, 8u, decoded, 8u,
                                       &max_error) == WUBU_SYS_OK,
          "OMNI-127 action chunk decodes");
    double worst = 0.0;
    for (size_t i = 0; i < 8u; i++) {
        double err = fabs(decoded[i] - actions[i]);
        if (err > worst) {
            worst = err;
        }
    }
    CHECK(worst <= max_error + 1e-12,
          "OMNI-127 quantization error bounded by half bin width");
    CHECK_NEAR(decoded[0], -1.9, 0.02, "OMNI-127 first action reconstructs");
    CHECK_NEAR(decoded[7], 0.9, 0.01, "OMNI-127 last action reconstructs");

    double clamped_in[8] = {-5.0, -1.0, 5.0, 2.0, 0.0, 0.0, 0.0, 0.0};
    CHECK(wubu_sys_action_chunk_quantize(&cfg, clamped_in, 8u, tokens, 8u) ==
              WUBU_SYS_OK,
          "OMNI-127 out-of-range actions quantize with clamping");
    CHECK(wubu_sys_action_chunk_decode(&cfg, tokens, 8u, decoded, 8u,
                                       &max_error) == WUBU_SYS_OK,
          "OMNI-127 clamped actions decode");
    CHECK_NEAR(decoded[0], -2.0, 1e-12, "OMNI-127 lower clamp");
    CHECK_NEAR(decoded[2], 2.0, 1e-12, "OMNI-127 upper clamp");
    tokens[3] = 300u;
    CHECK(wubu_sys_action_chunk_decode(&cfg, tokens, 8u, decoded, 8u,
                                       NULL) == WUBU_SYS_ERR_BOUNDS,
          "OMNI-127 invalid token bin rejected");
    CHECK(wubu_sys_action_chunk_quantize(&cfg, actions, 7u, tokens, 8u) ==
              WUBU_SYS_ERR_BOUNDS,
          "OMNI-127 wrong action count rejected");
    printf("[metric] OMNI-127 worst_error=%.6f bound=%.6f\n", worst, max_error);
}

static void test_systems_overflow_regressions(void)
{
    uint8_t pixel[3] = {1u, 2u, 3u};
    WuBuPatchKernelCfg pcfg = {1u, 255.0f};
    float patch_out[3] = {0.0f, 0.0f, 0.0f};
    uint32_t n_patches = 0u;
    CHECK(wubu_sys_kernel_patchify_rgb(pixel, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                       &pcfg, patch_out, 3u,
                                       &n_patches) == WUBU_SYS_ERR_BOUNDS,
          "patchify rejects n_patches uint32 overflow");
    CHECK(wubu_sys_kernel_pixel_unshuffle_rgb(pixel, 0xFFFFFFFFu,
                                              0xFFFFFFFFu, 0xFFFFFFFFu,
                                              pixel) == WUBU_SYS_ERR_BOUNDS,
          "pixel_unshuffle rejects factor*factor*3 overflow");

    WuBuActionChunkCfg acfg;
    wubu_sys_action_chunk_default_cfg(&acfg, 1u, 1u, 4u);
    double nan_actions[1] = {NAN};
    uint16_t tok[1] = {0u};
    CHECK(wubu_sys_action_chunk_quantize(&acfg, nan_actions, 1u, tok, 1u) ==
              WUBU_SYS_ERR_INVALID,
          "action_chunk_quantize rejects NaN actions");
}

int main(void)
{
    test_omni_099_synth_doc();
    test_omni_100_synth_audio();
    test_omni_101_cursor();
    test_omni_102_gaad();
    test_omni_103_alignment();
    test_omni_104_prefetch();
    test_omni_105_contamination();
    test_omni_106_vision_kernels();
    test_omni_107_fft();
    test_omni_108_tubelets();
    test_omni_113_swarm();
    test_omni_115_fused_manifold();
    test_omni_116_sparse_backward();
    test_omni_117_state_snapshot();
    test_omni_118_offload();
    test_omni_119_telemetry();
    test_omni_120_media_probes();
    test_omni_123_mmi();
    test_omni_124_visual_metrics();
    test_omni_127_action_chunks();
    test_systems_overflow_regressions();

    printf("pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
