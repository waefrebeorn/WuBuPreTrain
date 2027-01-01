/*
 * test_euclidparam_model.c -- live-model wiring checks for EuclidParam.
 *
 * Exercises the CPU forward/backward through the mapped tok_emb/lm_w rows
 * (geodesic_decode off so the lm_w readout path is taken), verifying finite
 * loss/gradients, that gradients reach the mapped rows, and that every mapped
 * row stays strictly inside the ball.
 */
#include "wubu_model.h"
#include "wubu_euclidparam.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                 \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                    ##__VA_ARGS__);                                           \
        }                                                                     \
    } while (0)

static WuBuConfig make_cfg(int ep_on)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 16u;
    cfg.geodesic_decode = 0u;
    cfg.tie_embeddings = 0u;
    cfg.euclidparam_embed = ep_on ? 1u : 0u;
    cfg.euclidparam_readout = ep_on ? 1u : 0u;
    cfg.euclidparam_radius = 1.0f;
    return cfg;
}

static double row_norm(const float *row, size_t d)
{
    double ss = 0.0;
    for (size_t j = 0; j < d; j++) ss += (double)row[j] * (double)row[j];
    return sqrt(ss);
}

static void run_arm(int ep_on, double *loss_out)
{
    WuBuConfig cfg = make_cfg(ep_on);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "init ep=%d", ep_on);
    const size_t V = m.cfg.vocab_size, D = m.cfg.d_model;
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "grad alloc");
    if (!grad) { wubu_free(&m); return; }
    uint8_t tok[16];
    for (size_t i = 0; i < 16u; i++) tok[i] = (uint8_t)(1u + (i * 7u) % 200u);
    double loss = wubu_seq_forward_backward(&m, tok, 16u, grad, NULL);
    *loss_out = loss;
    CHECK(isfinite(loss), "loss finite ep=%d (%.6f)", ep_on, loss);
    int finite_g = 1, emb_grad = 0, lm_grad = 0;
    for (size_t i = 0; i < m.n_params; i++)
        if (!isfinite(grad[i])) finite_g = 0;
    for (size_t i = 0; i < V * D; i++) {
        if (fabs(grad[m.off_emb + i]) > 1e-12) emb_grad = 1;
        if (m.off_lm_w != SIZE_MAX && fabs(grad[m.off_lm_w + i]) > 1e-12) lm_grad = 1;
    }
    CHECK(finite_g, "gradients finite ep=%d", ep_on);
    CHECK(emb_grad, "embedding rows receive gradient ep=%d", ep_on);
    CHECK(lm_grad, "lm_w rows receive gradient ep=%d", ep_on);

    if (ep_on) {
        WuBuEuclidParam ep = { 1.0 };
        double R = 1.0 / sqrt(ep.curvature);
        int on_ball = 1;
        for (size_t v = 0; v < V; v++) {
            float row[64];
            wubu_ep_row_fwd(&ep, m.params + m.off_emb + v * D, row, D);
            if (!(row_norm(row, D) < R)) on_ball = 0;
            if (m.off_lm_w != SIZE_MAX) {
                wubu_ep_row_fwd(&ep, m.params + m.off_lm_w + v * D, row, D);
                if (!(row_norm(row, D) < R)) on_ball = 0;
            }
        }
        CHECK(on_ball, "all mapped tok_emb/lm_w rows strictly inside the ball");
    }
    free(grad);
    wubu_free(&m);
}

int main(void)
{
    double l_on = 0.0, l_off = 0.0;
    run_arm(1, &l_on);
    run_arm(0, &l_off);
    CHECK(isfinite(l_on) && isfinite(l_off), "both arms run (%.4f / %.4f)", l_on, l_off);
    printf("test_euclidparam_model: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
