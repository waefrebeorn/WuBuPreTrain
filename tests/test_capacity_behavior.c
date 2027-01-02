/*
 * test_capacity_behavior.c -- behavior tests for the usable-model capacity
 * ceilings (WUBU_MODEL_MAX_LAYERS / WUBU_MODEL_MAX_VOCAB / WUBU_CKPT_MAX_BYTES).
 * These exercise real code paths instead of asserting header literals:
 *  - wubu_init accepts non-byte vocab sizes within the cap, rejects over-cap
 *  - wubu_logit_argmax_vocab never inspects entries past the model vocab
 *  - wubu_load / wubu_load_mmap refuse a checkpoint larger than the cap
 */
#include "wubu_model.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static WuBuConfig tiny_cfg(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.d_model = 16u;
    cfg.n_heads = 2u;
    cfg.d_ff = 32u;
    cfg.n_layers = 4u;
    cfg.ctx_len = 16u;
    cfg.vocab_size = WUBU_MODEL_VOCAB;
    return cfg;
}

static void test_init_accepts_bounded_vocab(void)
{
    WuBuModel m;
    WuBuConfig cfg = tiny_cfg();
    cfg.vocab_size = 4096u;
    cfg.n_layers = 20u;
    int rc = wubu_init(&m, &cfg, 42u);
    CHECK(rc == 0, "wubu_init rejected vocab=4096 layers=20 (rc=%d)", rc);
    if (rc == 0) {
        CHECK(m.cfg.vocab_size == 4096u, "vocab not preserved: %u", m.cfg.vocab_size);
        CHECK(m.cfg.n_layers == 20u, "layers not preserved: %u", m.cfg.n_layers);
        wubu_free(&m);
    }

    cfg = tiny_cfg();
    cfg.vocab_size = WUBU_MODEL_MAX_VOCAB + 1u;
    CHECK(wubu_init(&m, &cfg, 42u) != 0, "wubu_init accepted vocab over cap");
    wubu_free(&m);

    cfg = tiny_cfg();
    cfg.vocab_size = 1u;
    CHECK(wubu_init(&m, &cfg, 42u) != 0, "wubu_init accepted vocab=1");
    wubu_free(&m);

    cfg = tiny_cfg();
    cfg.n_layers = WUBU_MODEL_MAX_LAYERS + 1u;
    CHECK(wubu_init(&m, &cfg, 42u) != 0, "wubu_init accepted layers over cap");
    wubu_free(&m);

    cfg = tiny_cfg();
    cfg.n_layers = WUBU_MODEL_MAX_LAYERS;
    rc = wubu_init(&m, &cfg, 42u);
    CHECK(rc == 0, "wubu_init rejected n_layers=%u (rc=%d)", WUBU_MODEL_MAX_LAYERS, rc);
    if (rc == 0) wubu_free(&m);
}

static void test_argmax_bounded_by_vocab(void)
{
    float logits[512];
    for (size_t i = 0u; i < 512u; i++) logits[i] = 0.0f;
    logits[5] = 1.5f;
    logits[300] = 100.0f; /* out-of-vocab sentinel */

    CHECK(wubu_logit_argmax_vocab(logits, 256u) == 5,
          "argmax must ignore entries past vocab=256");
    CHECK(wubu_logit_argmax_vocab(logits, 512u) == 300,
          "argmax should honour an expanded vocab");
    CHECK(wubu_logit_argmax_vocab(logits, 0u) == -1,
          "argmax must reject vocab=0");
    CHECK(wubu_logit_argmax_vocab(logits, WUBU_MODEL_MAX_VOCAB + 1u) == -1,
          "argmax must reject vocab over cap");
}

static void test_checkpoint_cap_rejects_oversize_sparse_file(void)
{
    char path[] = "/tmp/wubu_ckpt_cap_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) {
        CHECK(0, "mkstemp failed");
        return;
    }
    off_t over = (off_t)WUBU_CKPT_MAX_BYTES + 1;
    if (ftruncate(fd, over) != 0) {
        close(fd);
        unlink(path);
        CHECK(0, "ftruncate sparse %lld failed", (long long)over);
        return;
    }
    close(fd);

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_load(&m, path) != 0, "wubu_load accepted oversize checkpoint");
    CHECK(wubu_load_mmap(&m, path) != 0, "wubu_load_mmap accepted oversize checkpoint");
    unlink(path);
}

int main(void)
{
    test_init_accepts_bounded_vocab();
    test_argmax_bounded_by_vocab();
    test_checkpoint_cap_rejects_oversize_sparse_file();

    printf("test_capacity_behavior: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
