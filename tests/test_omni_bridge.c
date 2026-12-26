/*
 * test_omni_bridge.c -- End-to-end C11 tests for the unified Omni RGB-patch
 * bridge: WuBuZephyr WAV -> Hann 50%-COLA STFT-to-RGB -> quantized tokens and
 * Pixel PPM RGB patches -> quantized tokens -> live WuBuModel ball forward.
 */
#include "wubu_model.h"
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

static uint8_t *build_wav_fixture(uint32_t sample_rate, size_t n_samples,
                                  size_t *out_len)
{
    size_t data_bytes = n_samples * 2u;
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
    put_le32(wav + 24u, sample_rate);
    put_le32(wav + 28u, sample_rate * 2u);
    put_le16(wav + 32u, 2u);
    put_le16(wav + 34u, 16u);
    memcpy(wav + 36u, "data", 4u);
    put_le32(wav + 40u, (uint32_t)data_bytes);

    const double two_pi = 6.28318530717958647692;
    double duration = (double)n_samples / (double)sample_rate;
    for (size_t i = 0u; i < n_samples; i++) {
        double t = (double)i / (double)sample_rate;
        double chirp = two_pi * (220.0 * t +
            0.5 * (1760.0 - 220.0) * t * t / duration);
        double value = 0.36 * sin(two_pi * 440.0 * t)
                     + 0.28 * sin(two_pi * 660.0 * t + 0.3)
                     + 0.22 * sin(two_pi * 1320.0 * t + 0.7)
                     + 0.14 * sin(chirp);
        if (value < -1.0) value = -1.0;
        if (value > 1.0) value = 1.0;
        int16_t sample = (int16_t)lround(value * 32767.0);
        put_le16(wav + 44u + i * 2u, (uint16_t)sample);
    }
    if (out_len) *out_len = total;
    return wav;
}

static void test_bridge_config_and_ppm(void)
{
    WuBuOmniBridgeCfg cfg;
    wubu_omni_bridge_default_cfg(&cfg, WUBU_OMNI_VOCAB_SIZE);
    CHECK(cfg.patch_size == 16u, "bridge default patch_size");
    CHECK(cfg.quant_levels == 6u, "bridge default quant_levels for omni vocab");
    CHECK(cfg.min_snr_db >= 40.0, "bridge default min_snr_db >= 40 dB");
    CHECK((uint64_t)cfg.quant_levels * cfg.quant_levels * cfg.quant_levels <=
          WUBU_OMNI_VOCAB_SIZE, "quant_levels cube fits vocabulary");

    const uint8_t p6[] = "P6\n2 2\n255\n"
                         "\x01\x02\x03\x04\x05\x06"
                         "\x07\x08\x09\x0a\x0b\x0c";
    uint32_t h = 0u, w = 0u;
    uint8_t *rgb = NULL;
    CHECK(wubu_omni_ppm_parse(p6, sizeof(p6) - 1u, &h, &w, &rgb) == 0,
          "P6 PPM parse succeeds");
    CHECK(h == 2u && w == 2u && rgb != NULL, "P6 PPM dimensions");
    if (rgb) {
        CHECK(rgb[0] == 0x01u && rgb[5] == 0x06u && rgb[11] == 0x0cu,
              "P6 PPM pixel payload");
        free(rgb);
    }

    const uint8_t p3[] = "P3\n# comment\n2 1\n15\n"
                         "15 0 7  8 4 2\n";
    rgb = NULL;
    CHECK(wubu_omni_ppm_parse(p3, sizeof(p3) - 1u, &h, &w, &rgb) == 0,
          "P3 PPM parse succeeds");
    CHECK(h == 1u && w == 2u && rgb != NULL, "P3 PPM dimensions");
    if (rgb) {
        CHECK(rgb[0] == 255u && rgb[1] == 0u && rgb[5] == 34u,
              "P3 PPM maxval scaling");
        free(rgb);
    }
    CHECK(wubu_omni_ppm_parse((const uint8_t *)"P9\n1 1\n255\n", 11u,
                              &h, &w, &rgb) != 0,
          "malformed PPM rejected");
}

static void test_wav_zephyr_and_rgb_tokens(void)
{
    WuBuOmniBridgeCfg cfg;
    wubu_omni_bridge_default_cfg(&cfg, WUBU_MODEL_VOCAB);
    WuBuZephyrCfg zc;
    wubu_zephyr_default_cfg(&zc);

    size_t wav_len = 0u;
    size_t n_samples = (size_t)zc.sample_rate * 1u;
    uint8_t *wav = build_wav_fixture(zc.sample_rate, n_samples, &wav_len);
    CHECK(wav != NULL, "WAV fixture allocation");
    if (wav) {
        uint32_t tokens[4096];
        WuBuOmniBridgeReport rep;
        int n_tok = wubu_omni_wav_to_tokens(&cfg, &zc, wav, wav_len,
                                            WUBU_MODEL_VOCAB, tokens, 4096u,
                                            &rep);
        CHECK(n_tok > 0, "WAV -> WuBuZephyr -> tokens succeeds (%d)", n_tok);
        CHECK(rep.zephyr_snr_db >= 40.0,
              "WuBuZephyr Hann 50%% COLA round-trip SNR >= 40 dB (got %.2f dB)",
              rep.zephyr_snr_db);
        CHECK(rep.snr_ok, "WuBuZephyr SNR gate reports ok");
        CHECK(rep.n_tokens == (uint32_t)n_tok && rep.n_patches == (uint32_t)n_tok,
              "audio token and patch counts match");
        int tokens_ok = 1;
        for (int i = 0; i < n_tok; i++) {
            if (tokens[i] >= WUBU_MODEL_VOCAB) tokens_ok = 0;
        }
        CHECK(tokens_ok, "all audio Omni tokens are inside model vocabulary");
        free(wav);
    }

    uint32_t img_w = 64u, img_h = 64u;
    uint8_t *rgb = (uint8_t *)malloc((size_t)img_w * img_h * 3u);
    CHECK(rgb != NULL, "RGB fixture allocation");
    if (rgb) {
        for (uint32_t y = 0u; y < img_h; y++) {
            for (uint32_t x = 0u; x < img_w; x++) {
                size_t off = ((size_t)y * img_w + x) * 3u;
                rgb[off + 0u] = (uint8_t)((x * 4u) & 0xFFu);
                rgb[off + 1u] = (uint8_t)((y * 4u) & 0xFFu);
                rgb[off + 2u] = (uint8_t)(((x + y) * 2u) & 0xFFu);
            }
        }
        uint32_t tokens[4096];
        WuBuOmniBridgeReport rep;
        int n_tok = wubu_omni_rgb_to_tokens(&cfg, rgb, img_h, img_w,
                                            WUBU_MOD_IMAGE, 0u, 0u,
                                            WUBU_MODEL_VOCAB, tokens, 4096u,
                                            &rep);
        CHECK(n_tok == 16, "64x64 RGB patchification yields 16 tokens (got %d)", n_tok);
        CHECK(rep.rows == 4u && rep.cols == 4u, "RGB patch grid is 4x4");
        CHECK(rep.quant_psnr_db > 15.0,
              "RGB patch quantization PSNR finite and positive (%.2f dB)",
              rep.quant_psnr_db);
        free(rgb);
    }
}

static void test_live_model_forward_and_parity(void)
{
    WuBuOmniBridgeCfg cfg;
    wubu_omni_bridge_default_cfg(&cfg, WUBU_MODEL_VOCAB);
    uint32_t img_w = 64u, img_h = 64u;
    uint8_t *rgb = (uint8_t *)malloc((size_t)img_w * img_h * 3u);
    CHECK(rgb != NULL, "RGB model fixture allocation");
    if (!rgb) return;
    for (size_t i = 0u; i < (size_t)img_w * img_h * 3u; i++)
        rgb[i] = (uint8_t)((i * 17u + 3u) & 0xFFu);
    uint32_t tokens[4096];
    WuBuOmniBridgeReport rep;
    int n_tok = wubu_omni_rgb_to_tokens(&cfg, rgb, img_h, img_w,
                                        WUBU_MOD_IMAGE, 0u, 0u,
                                        WUBU_MODEL_VOCAB, tokens, 4096u, &rep);
    free(rgb);
    CHECK(n_tok > 0, "RGB tokens for model forward");
    if (n_tok <= 0) return;

    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel model;
    CHECK(wubu_init(&model, &mcfg, 424242ULL) == 0, "tiny WuBuModel init");
    WuBuState state;
    CHECK(wubu_state_init(&state, &model.cfg) == 0, "WuBuState init");

    uint8_t byte_tokens[64];
    size_t T = (size_t)n_tok < 32u ? (size_t)n_tok : 32u;
    for (size_t i = 0u; i < T; i++) byte_tokens[i] = (uint8_t)(tokens[i] & 0xFFu);

    float logits[WUBU_MODEL_MAX_VOCAB];
    bool finite = true;
    for (size_t i = 0u; i < T; i++) {
        wubu_step_token(&model, &state, byte_tokens[i], logits);
        for (uint32_t v = 0u; v < model.cfg.vocab_size; v++) {
            if (!isfinite(logits[v])) finite = false;
        }
    }
    CHECK(finite, "live WuBuModel Omni forward produced finite logits");

    float seq_logits[WUBU_MODEL_MAX_VOCAB];
    uint32_t loops = model.cfg.n_loops > 0u ? model.cfg.n_loops : 1u;
    CHECK(wubu_seq_logits(&model, byte_tokens, T, loops, seq_logits) == 0,
          "seq logits forward succeeds");
    double parity = 0.0;
    for (uint32_t v = 0u; v < model.cfg.vocab_size; v++) {
        double diff = fabs((double)logits[v] - (double)seq_logits[v]);
        if (diff > parity) parity = diff;
    }
    CHECK(parity < 1e-3, "stream vs seq logits parity < 1e-3 (%.3e)", parity);

    double max_logit = -1e300;
    uint32_t argmax = 0u;
    double sum_exp = 0.0;
    for (uint32_t v = 0u; v < model.cfg.vocab_size; v++) {
        double lv = (double)logits[v];
        if (lv > max_logit) { max_logit = lv; argmax = v; }
    }
    for (uint32_t v = 0u; v < model.cfg.vocab_size; v++)
        sum_exp += exp((double)logits[v] - max_logit);
    double top1_prob = 1.0 / sum_exp;
    CHECK(isfinite(top1_prob) && top1_prob > 0.0 && top1_prob <= 1.0,
          "top-1 logprob is a valid probability (%.6f)", top1_prob);
    CHECK(argmax < model.cfg.vocab_size, "argmax token in vocabulary");

    printf("[metric] omni_bridge: audio (see above) | rgb_tokens=%d | parity=%.3e | top1_prob=%.6f\n",
           n_tok, parity, top1_prob);

    wubu_state_free(&state);
    wubu_free(&model);
}

int main(void)
{
    printf("=== WuBu Omni RGB-Patch Bridge Tests ===\n");
    test_bridge_config_and_ppm();
    test_wav_zephyr_and_rgb_tokens();
    test_live_model_forward_and_parity();
    printf("=== Omni Bridge Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}