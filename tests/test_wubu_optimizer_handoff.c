/*
 * test_wubu_optimizer_handoff.c -- optimizer handoff on resume.
 *
 * The CUDA device trainer is AdamW-only. A checkpoint trained with Muon (or
 * Riemannian-Muon / MP-2S) must be convertible to AdamW on resume instead of
 * refusing to train. This gate checks the deterministic conversion:
 *   - opt_type becomes the requested optimizer,
 *   - AdamW moments are cleared (the previous optimizer never updated them),
 *   - Muon state is dropped when leaving Muon, and re-zeroed when re-entering,
 *   - a saved Muon checkpoint reloads as Muon and trains after the handoff.
 */
#include "wubu_model.h"
#include "../src/wubu_gpu_backend.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

static WuBuConfig tiny_cfg(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 16u;
    cfg.n_heads = 4u;
    cfg.d_ff = 32u;
    cfg.ctx_len = 32u;
    cfg.opt_type = (uint32_t)WUBU_OPT_MUON;
    cfg.muon_lr = 0.02f;
    cfg.muon_beta = 0.92f;
    return cfg;
}

static uint8_t *make_tokens(size_t n_tokens, uint64_t seed)
{
    uint8_t *tokens = (uint8_t *)malloc(n_tokens);
    if (!tokens) return NULL;
    uint64_t rng = seed;
    for (size_t i = 0u; i < n_tokens; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        tokens[i] = (uint8_t)(32u + (rng % 95u));
    }
    return tokens;
}

static int buffers_all_zero(const float *buf, size_t n)
{
    for (size_t i = 0u; i < n; i++)
        if (buf[i] != 0.0f) return 0;
    return 1;
}

static void test_convert_resets_state(void)
{
    WuBuConfig cfg = tiny_cfg();
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4242ULL) == 0);
    if (g_failures) return;

    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    m.opt_muon = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m && m.opt_v && m.opt_muon);
    if (!m.opt_m || !m.opt_v || !m.opt_muon) { wubu_free(&m); return; }
    for (size_t i = 0u; i < m.n_params; i++) {
        m.opt_m[i] = 0.25f;
        m.opt_v[i] = 0.5f;
        m.opt_muon[i] = -0.75f;
    }

    CHECK(wubu_model_convert_optimizer(&m, WUBU_OPT_ADAMW) == 0);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_ADAMW);
    CHECK(m.opt_muon == NULL);
    CHECK(buffers_all_zero(m.opt_m, m.n_params));
    CHECK(buffers_all_zero(m.opt_v, m.n_params));

    /* Writing AdamW moments and re-entering Muon must clear them again. */
    for (size_t i = 0u; i < m.n_params; i++) {
        m.opt_m[i] = 1.0f;
        m.opt_v[i] = 2.0f;
    }
    CHECK(wubu_model_convert_optimizer(&m, WUBU_OPT_MUON) == 0);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);
    CHECK(buffers_all_zero(m.opt_m, m.n_params));
    CHECK(buffers_all_zero(m.opt_v, m.n_params));

    /* Converting to the same optimizer is a no-op that keeps state valid. */
    CHECK(wubu_model_convert_optimizer(&m, WUBU_OPT_MUON) == 0);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);

    wubu_free(&m);
}

static void test_muon_checkpoint_hands_off_to_adamw(void)
{
    WuBuConfig cfg = tiny_cfg();
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 777ULL) == 0);
    if (g_failures) return;

    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = make_tokens(n_tokens, 0xABCDEF12345ULL);
    CHECK(tokens != NULL);
    if (!tokens) { wubu_free(&m); return; }

    WuBuGpuModelStepResult res;
    memset(&res, 0, sizeof(res));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    int rc = wubu_gpu_model_train_step(&m, tokens, n_tokens, T, 0.02, 1.0, &ac, &res);
    CHECK(rc == 0);
    CHECK(res.finite);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_optimizer_handoff_%ld.wubu",
             (long)getpid());
    CHECK(wubu_save(&m, path, true) == 0);
    wubu_free(&m);

    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0);
    CHECK(loaded.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);
    CHECK(loaded.opt_muon != NULL);

    CHECK(wubu_model_convert_optimizer(&loaded, WUBU_OPT_ADAMW) == 0);
    CHECK(loaded.cfg.opt_type == (uint32_t)WUBU_OPT_ADAMW);
    CHECK(loaded.opt_muon == NULL);
    CHECK(loaded.opt_m && loaded.opt_v);
    CHECK(buffers_all_zero(loaded.opt_m, loaded.n_params));
    CHECK(buffers_all_zero(loaded.opt_v, loaded.n_params));

    /* The converted model must take a clean AdamW step. */
    WuBuGpuModelStepResult after;
    memset(&after, 0, sizeof(after));
    rc = wubu_gpu_model_train_step(&loaded, tokens, n_tokens, T, 0.02, 1.0, &ac, &after);
    CHECK(rc == 0);
    CHECK(after.finite);
    CHECK(after.loss_after <= after.loss_before + 1e-6);

    wubu_free(&loaded);
    free(tokens);
    unlink(path);
}

int main(void)
{
    test_convert_resets_state();
    test_muon_checkpoint_hands_off_to_adamw();

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_optimizer_handoff: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_wubu_optimizer_handoff: ALL PASS\n");
    return 0;
}
