/* MP-2S resume round-trip gate.
 * Saves observed MP-2S optimizer state, reloads it, and requires the exported
 * state blob to match. Also requires optimizer conversion to AdamW to keep the
 * MP-2S design flag and its state. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_model.h"
#include "wubu_mp2s.h"

int main(void)
{
    WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
    c.mp2s = 1u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &c, 3u) != 0) {
        fprintf(stderr, "mp2s resume gate: init failed\n");
        return 1;
    }
    if (wubu_model_mp2s_ensure(&m) != 0 || !m.mp2s_ctx) {
        fprintf(stderr, "mp2s resume gate: state allocation failed\n");
        wubu_free(&m);
        return 1;
    }
    size_t D = m.cfg.d_model;
    float *x = (float *)calloc(D ? D : 1u, sizeof(float));
    if (!x) { wubu_free(&m); return 1; }
    for (size_t i = 0; i < D; i++) x[i] = 0.01f * (float)(i + 1u);
    wubu_mp2s_observe_cin((WuBuMp2sState *)m.mp2s_ctx, 0, WUBU_MP2S_W_IN, x, 1u, D);

    size_t nb = wubu_mp2s_state_blob_bytes((WuBuMp2sState *)m.mp2s_ctx);
    uint8_t *before = (uint8_t *)malloc(nb ? nb : 1u);
    size_t wrote = 0;
    if (!before || wubu_mp2s_state_export((WuBuMp2sState *)m.mp2s_ctx, before, nb, &wrote) != 0) {
        fprintf(stderr, "mp2s resume gate: export failed\n");
        free(x); free(before); wubu_free(&m);
        return 1;
    }

    const char *path = "/tmp/wubu_mp2s_resume_gate.wubu";
    if (wubu_save(&m, path, true) != 0) {
        fprintf(stderr, "mp2s resume gate: save failed\n");
        free(x); free(before); wubu_free(&m);
        return 1;
    }

    if (wubu_model_convert_optimizer(&m, WUBU_OPT_ADAMW) != 0 ||
        m.cfg.mp2s == 0u || !m.mp2s_ctx) {
        fprintf(stderr, "mp2s resume gate: conversion cleared MP-2S flag or state\n");
        free(x); free(before); wubu_free(&m);
        return 1;
    }
    wubu_free(&m);

    memset(&m, 0, sizeof(m));
    if (wubu_load(&m, path) != 0 || !m.mp2s_ctx || m.cfg.mp2s == 0u) {
        fprintf(stderr, "mp2s resume gate: load did not restore MP-2S state\n");
        free(x); free(before); wubu_free(&m);
        return 1;
    }
    size_t na = wubu_mp2s_state_blob_bytes((WuBuMp2sState *)m.mp2s_ctx);
    uint8_t *after = (uint8_t *)malloc(na ? na : 1u);
    size_t wa = 0;
    int same = 0;
    if (after && wubu_mp2s_state_export((WuBuMp2sState *)m.mp2s_ctx, after, na, &wa) == 0)
        same = (wa == wrote && memcmp(before, after, wa) == 0);
    printf("mp2s resume gate: bytes=%zu identical=%d flag=%u\n", wa, same, m.cfg.mp2s);
    free(before); free(after); free(x);
    wubu_free(&m);
    return same ? 0 : 1;
}
