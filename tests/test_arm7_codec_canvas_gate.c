/*
 * test_arm7_codec_canvas_gate.c -- Arm-7 unified canvas/codec roundtrip gate.
 *
 * Arm-7 requires ONE canvas/codec contract for every modality before any
 * multimodal pretrain claim (docs/TRAINING_DIVERSIFICATION_DESIGN.md:112-152):
 *   - modality roundtrip PSNR/SNR gate (>= 30 dB or exact lossless)
 *   - canvas replay snapshot determinism
 *   - cross-modal retrieval/alignment over shared codec latents
 *   - unified next-token loss parity
 *   - per-modality token budget
 *
 * The per-modality measurements below exercise the PRESENT paths (text-as-RGB
 * + 2D canvas, image codec, Zephyr audio codec, video codec). The unified
 * contract probes are intentionally unresolved: this gate fails closed until
 * the single canvas/codec contract lands, so no multimodal pretrain claim can
 * cite a passing Arm-7 gate.
 */
#include "wubu_flex_infer.h"
#include "wubu_omni.h"
#include "wubu_omni_systems.h"
#include "wubu_omni_unify.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define WUBU_ARM7_WEAK __attribute__((weak))
#else
#define WUBU_ARM7_WEAK
#endif

/* Proposed Arm-7 unified contract surface. Undefined until adoption lands. */
extern int wubu_omni_canvas_codec_roundtrip(int mod, const void *in, size_t n,
                                            void *out, size_t out_cap,
                                            double *metric_out) WUBU_ARM7_WEAK;
extern int wubu_omni_canvas_replay_snapshot(const void *canvas, void *out,
                                            size_t out_cap,
                                            uint64_t *hash_out) WUBU_ARM7_WEAK;
extern int wubu_omni_canvas_cross_modal_retrieve(const float *query,
                                                 const float *candidates,
                                                 size_t n, uint32_t dim,
                                                 uint32_t topk,
                                                 uint32_t *idx_out,
                                                 double *score_out) WUBU_ARM7_WEAK;
extern int wubu_omni_canvas_loss_parity(const void *stream,
                                        double *delta_out) WUBU_ARM7_WEAK;
extern int wubu_omni_canvas_token_budget(int mod, const void *item, size_t n,
                                         uint32_t *tokens_out) WUBU_ARM7_WEAK;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define ARM7_MIN_PSNR_DB 30.0
#define ARM7_MIN_SNR_DB  30.0

static void fill_natural_rgb(uint8_t *rgb, uint32_t w, uint32_t h, uint32_t frame)
{
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            double fx = (double)x / (double)(w ? w : 1u);
            double fy = (double)y / (double)(h ? h : 1u);
            double wave = 0.5 + 0.22 * sin(6.2831853 * (fx + 0.13 * (double)frame));
            double grad = 0.20 * fx + 0.25 * fy;
            double grain = (((x * 37u + y * 17u + frame * 11u) % 13u) / 13.0) - 0.5;
            int r = (int)(255.0 * (wave + 0.30 * grain));
            int g = (int)(255.0 * (0.45 + grad + 0.25 * sin(6.2831853 * fy)));
            int b = (int)(255.0 * (0.55 + 0.20 * cos(6.2831853 * (fx - fy))));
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

static void test_text_canvas_roundtrip(void)
{
    printf("[1] text-as-RGB + 2D canvas token page roundtrip\n");
    const uint8_t msg[] =
        "Arm7 canvas codec contract: text, image, audio, video -> one canvas.";
    const size_t msg_len = sizeof(msg) - 1u;

    WuBuOmniPixelText pt;
    memset(&pt, 0, sizeof(pt));
    CHECK(wubu_omni_bytes_to_rgb(msg, msg_len, &pt) == 0,
          "text bytes encode to RGB triplets");
    uint8_t back[sizeof(msg)];
    memset(back, 0, sizeof(back));
    int written = -1;
    if (pt.rgb && pt.n_pixels > 0u) {
        written = wubu_omni_rgb_to_bytes(pt.rgb, pt.n_pixels, msg_len,
                                         back, sizeof(back));
    }
    CHECK(written == (int)msg_len && memcmp(back, msg, msg_len) == 0,
          "text-as-RGB roundtrip is byte exact (written=%d)", written);
    printf("[metric] arm7_text bytes=%zu rgb_tokens=%zu exact=%d\n",
           msg_len, pt.n_pixels, written == (int)msg_len ? 1 : 0);
    wubu_omni_pixel_text_free(&pt);

    WuBuCanvas2D canvas_a, canvas_b;
    memset(&canvas_a, 0, sizeof(canvas_a));
    memset(&canvas_b, 0, sizeof(canvas_b));
    CHECK(wubu_flex_canvas_init(&canvas_a, 8u, 8u, 256u) == 0 &&
          wubu_flex_canvas_init(&canvas_b, 8u, 8u, 256u) == 0,
          "2D canvas pages initialize");
    uint32_t page[64];
    for (uint32_t i = 0u; i < 64u; i++) {
        page[i] = (uint32_t)((msg[i % msg_len] + i) & 0xFFu);
    }
    uint32_t restored[64];
    memset(restored, 0, sizeof(restored));
    CHECK(wubu_flex_canvas_put_patch(&canvas_a, 0u, 0u, 8u, 8u, page) == 0,
          "canvas token page put succeeds");
    uint64_t hash_before = wubu_flex_canvas_hash(&canvas_a);
    CHECK(wubu_flex_canvas_get_patch(&canvas_a, 0u, 0u, 8u, 8u, restored) == 0,
          "canvas token page get succeeds");
    CHECK(wubu_flex_canvas_put_patch(&canvas_b, 0u, 0u, 8u, 8u, restored) == 0,
          "canvas token page replay put succeeds");
    uint64_t hash_after = wubu_flex_canvas_hash(&canvas_b);
    CHECK(memcmp(page, restored, sizeof(page)) == 0 && hash_before == hash_after,
          "canvas token page roundtrip exact (hash=%016llx)",
          (unsigned long long)hash_before);
    printf("[metric] arm7_canvas_page tokens=64 hash_exact=%d hash=%016llx\n",
           hash_before == hash_after ? 1 : 0, (unsigned long long)hash_before);
    wubu_flex_canvas_free(&canvas_a);
    wubu_flex_canvas_free(&canvas_b);
}

static void test_image_codec_roundtrip(void)
{
    printf("[2] image codec roundtrip (visual DCT)\n");
    const uint32_t w = 64u, h = 64u;
    const size_t n_bytes = (size_t)w * h * 3u;
    uint8_t *ref = (uint8_t *)malloc(n_bytes);
    uint8_t *rec = (uint8_t *)malloc(n_bytes);
    WuBuVisualCodecCfg ccfg;
    wubu_sys_visual_codec_default_cfg(&ccfg);
    size_t cap = wubu_sys_visual_encoded_size(w, h, 1u, &ccfg);
    uint8_t *packed = (uint8_t *)malloc(cap ? cap : 1u);
    if (!ref || !rec || !packed || cap == 0u) {
        CHECK(0, "image codec buffers allocated");
        free(ref); free(rec); free(packed);
        return;
    }
    fill_natural_rgb(ref, w, h, 0u);
    size_t packed_len = 0u;
    int rc_e = wubu_sys_visual_encode_rgb(ref, w, h, &ccfg, packed, cap,
                                          &packed_len);
    int rc_d = wubu_sys_visual_decode_rgb(packed, packed_len, w, h, &ccfg, rec);
    double psnr = (rc_e == WUBU_SYS_OK && rc_d == WUBU_SYS_OK)
                      ? wubu_sys_psnr(ref, rec, n_bytes, 255.0)
                      : 0.0;
    CHECK(rc_e == WUBU_SYS_OK && rc_d == WUBU_SYS_OK,
          "image encode/decode succeeds");
    CHECK(isfinite(psnr) && psnr >= ARM7_MIN_PSNR_DB,
          "image roundtrip PSNR >= %.1f dB (%.2f)", ARM7_MIN_PSNR_DB, psnr);
    printf("[metric] arm7_image psnr_db=%.2f packed_bytes=%zu ratio=%.3f "
           "rgb_tokens=%zu\n",
           psnr, packed_len, (double)packed_len / (double)n_bytes,
           packed_len / 3u);
    free(ref); free(rec); free(packed);
}

static void test_audio_codec_roundtrip(void)
{
    printf("[3] Zephyr audio codec roundtrip (RGB tile)\n");
    WuBuOmniUnifyCfg ucfg;
    wubu_omni_unify_default_cfg(&ucfg);
    WuBuZephyrCfg z = ucfg.zephyr;
    size_t nz = (size_t)((double)z.sample_rate * (double)z.duration_secs + 0.5);
    if (nz < z.n_fft) nz = z.n_fft;
    float *pcm = (float *)malloc(nz * sizeof(float));
    float *rec = (float *)malloc(nz * sizeof(float));
    uint8_t *tile = (uint8_t *)malloc((size_t)z.res * z.res * 3u);
    if (!pcm || !rec || !tile) {
        CHECK(0, "audio codec buffers allocated");
        free(pcm); free(rec); free(tile);
        return;
    }
    const double two_pi = 6.28318530717958647692;
    const double sr = (double)z.sample_rate;
    for (size_t i = 0u; i < nz; i++) {
        double t = (double)i / sr;
        pcm[i] = (float)(0.38 * sin(two_pi * 440.0 * t) +
                         0.26 * sin(two_pi * 660.0 * t + 0.3) +
                         0.20 * sin(two_pi * 1320.0 * t + 0.7));
    }
    size_t wrote = 0u;
    int rc_e = wubu_omni_audio_rgb_encode(&z, pcm, nz, tile);
    int rc_d = wubu_omni_audio_rgb_decode(&z, tile, rec, nz, &wrote);
    double snr = (rc_e == 0 && rc_d == 0)
                     ? wubu_zephyr_snr_db(pcm, rec, nz) : -100.0;
    WuBuZephyrCodecContract contract;
    double gate_snr = -100.0;
    int gate_ok = (wubu_zephyr_codec_contract_init(&z, &contract) == 0 &&
                   wubu_zephyr_codec_roundtrip_gate(&contract, pcm, rec, nz,
                                                    &gate_snr) == 0);
    CHECK(rc_e == 0 && rc_d == 0 && wrote == nz,
          "audio encode/decode writes every sample (wrote=%zu)", wrote);
    CHECK(isfinite(snr) && snr >= ARM7_MIN_SNR_DB,
          "audio roundtrip SNR >= %.1f dB (%.2f)", ARM7_MIN_SNR_DB, snr);
    CHECK(gate_ok, "Zephyr codec contract roundtrip gate passes (%.2f dB)",
          gate_snr);
    printf("[metric] arm7_audio snr_db=%.2f gate_snr_db=%.2f tile=%ux%u "
           "rgb_tokens=%u samples=%zu\n",
           snr, gate_snr, z.res, z.res, z.res * z.res, nz);
    free(pcm); free(rec); free(tile);
}

static void test_video_codec_roundtrip(void)
{
    printf("[4] video codec roundtrip + token budget\n");
    const uint32_t w = 32u, h = 32u, n_frames = 4u;
    const size_t frame_bytes = (size_t)w * h * 3u;
    const size_t total_bytes = frame_bytes * n_frames;
    uint8_t *ref = (uint8_t *)malloc(total_bytes);
    uint8_t *rec = (uint8_t *)malloc(total_bytes);
    WuBuVisualCodecCfg ccfg;
    wubu_sys_visual_codec_default_cfg(&ccfg);
    size_t cap = wubu_sys_visual_encoded_size(w, h, n_frames, &ccfg);
    uint8_t *packed = (uint8_t *)malloc(cap ? cap : 1u);
    if (!ref || !rec || !packed || cap == 0u) {
        CHECK(0, "video codec buffers allocated");
        free(ref); free(rec); free(packed);
        return;
    }
    for (uint32_t f = 0u; f < n_frames; f++) {
        fill_natural_rgb(ref + (size_t)f * frame_bytes, w, h, f);
    }
    size_t packed_len = 0u;
    int rc_e = wubu_sys_video_encode_rgb(ref, n_frames, w, h, &ccfg, packed,
                                         cap, &packed_len);
    int rc_d = wubu_sys_video_decode_rgb(packed, packed_len, w, h, &ccfg, rec,
                                         total_bytes);
    double psnr_sum = 0.0;
    if (rc_e == WUBU_SYS_OK && rc_d == WUBU_SYS_OK) {
        for (uint32_t f = 0u; f < n_frames; f++) {
            const uint8_t *fr = ref + (size_t)f * frame_bytes;
            const uint8_t *fd = rec + (size_t)f * frame_bytes;
            psnr_sum += wubu_sys_psnr(fr, fd, frame_bytes, 255.0);
        }
    }
    double mean_psnr = (rc_e == WUBU_SYS_OK && rc_d == WUBU_SYS_OK)
                           ? psnr_sum / (double)n_frames : 0.0;
    CHECK(rc_e == WUBU_SYS_OK && rc_d == WUBU_SYS_OK,
          "video encode/decode succeeds");
    CHECK(isfinite(mean_psnr) && mean_psnr >= ARM7_MIN_PSNR_DB,
          "video mean roundtrip PSNR >= %.1f dB (%.2f)",
          ARM7_MIN_PSNR_DB, mean_psnr);

    WuBuOmniBudgetCfg bcfg;
    wubu_omni_budget_default_cfg(&bcfg);
    WuBuOmniFrameBudget per_frame[4];
    memset(per_frame, 0, sizeof(per_frame));
    uint32_t total_budget = 256u;
    int budget_rc = wubu_omni_video_token_budget(&bcfg, ref, n_frames, h, w,
                                                 total_budget, per_frame);
    uint32_t budget_sum = 0u;
    for (uint32_t f = 0u; f < n_frames; f++) {
        budget_sum += per_frame[f].fast_tokens + per_frame[f].slow_tokens;
    }
    CHECK(budget_rc == (int)total_budget && budget_sum <= total_budget,
          "video token budget respects total (%u <= %u, rc=%d)",
          budget_sum, total_budget, budget_rc);
    printf("[metric] arm7_video mean_psnr_db=%.2f packed_bytes=%zu "
           "rgb_tokens=%zu budget_tokens=%u total_budget=%u\n",
           mean_psnr, packed_len, packed_len / 3u, budget_sum, total_budget);
    free(ref); free(rec); free(packed);
}

static void test_unified_contract_probes(void)
{
    printf("[5] Arm-7 unified canvas/codec contract probes (must fail)\n");

    /* Existing loss balancer is present; parity over one token stream is not.
     * Exercise the present balancer so the gap is specifically the shared
     * codec/stream contract rather than the weighting math. */
    WuBuOmniLossBalancer lb;
    wubu_omni_loss_balancer_init(&lb);
    double mod_loss[WUBU_MOD_COUNT] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    size_t mod_tok[WUBU_MOD_COUNT] = {64u, 64u, 64u, 64u, 64u, 64u};
    double mod_ent[WUBU_MOD_COUNT] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
    double mult[WUBU_MOD_COUNT];
    memset(mult, 0, sizeof(mult));
    double total = wubu_omni_loss_balance(&lb, mod_loss, mod_tok, mod_ent, mult);
    CHECK(isfinite(total) && total > 0.0,
          "present per-modality loss balancer remains finite (%.4f)", total);
    printf("[metric] arm7_loss_balancer_total=%.6f\n", total);

    /* All five probes below are unresolved: one canvas/codec contract, replay
     * snapshot, cross-modal retrieval, loss parity, per-modality token budget. */
    CHECK(wubu_omni_canvas_codec_roundtrip != NULL,
          "Arm-7 single canvas/codec contract present across all modalities");
    CHECK(wubu_omni_canvas_replay_snapshot != NULL,
          "Arm-7 canvas replay snapshot present (deterministic hash)");
    CHECK(wubu_omni_canvas_cross_modal_retrieve != NULL,
          "Arm-7 cross-modal retrieval/alignment over shared codec latents");
    CHECK(wubu_omni_canvas_loss_parity != NULL,
          "Arm-7 unified next-token loss parity gate present");
    CHECK(wubu_omni_canvas_token_budget != NULL,
          "Arm-7 unified per-modality token budget ledger present");

    printf("[metric] arm7_contract "
           "codec_roundtrip=%d replay_snapshot=%d cross_modal_retrieve=%d "
           "loss_parity=%d token_budget=%d\n",
           wubu_omni_canvas_codec_roundtrip != NULL,
           wubu_omni_canvas_replay_snapshot != NULL,
           wubu_omni_canvas_cross_modal_retrieve != NULL,
           wubu_omni_canvas_loss_parity != NULL,
           wubu_omni_canvas_token_budget != NULL);
}

int main(void)
{
    test_text_canvas_roundtrip();
    test_image_codec_roundtrip();
    test_audio_codec_roundtrip();
    test_video_codec_roundtrip();
    test_unified_contract_probes();

    printf("ARM7 GATE: %s (pass=%d fail=%d)\n",
           g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
