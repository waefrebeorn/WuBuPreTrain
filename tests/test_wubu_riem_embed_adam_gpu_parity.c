/*
 * test_wubu_riem_embed_adam_gpu_parity.c -- CPU/device parity gate for the
 * full-vector Riemannian AdamW row step (riem_embed_adam).
 *
 * Drives one production CPU update (wubu_model_adamw_update_conformal with
 * cfg.riem_embed_adam=1) and one wubu_gpu_model_train_step on two identically
 * initialized models, then compares parameters and optimizer moments. With a
 * CUDA build this exercises wubu_t_riem_adamw_rows_kernel inside the device
 * trainer; on hosts without a GPU the backend dispatch falls back to the CPU
 * path, so the same gate still catches wiring drift (the flag must reach the
 * update, rows must stay in the ball, moments must match).
 */
#include "../src/wubu_gpu_backend.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    cfg.riem_embed_adam = 1u;
    return cfg;
}

static void fill_tokens(uint8_t *tokens, size_t n, uint64_t seed)
{
    uint64_t rng = seed;
    for (size_t i = 0; i < n; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        tokens[i] = (uint8_t)(32u + (rng % 95u));
    }
}

static void test_riem_rows_dispatch_parity(void)
{
    WuBuConfig cfg = tiny_cfg();
    const size_t T = 16u;
    uint8_t *tokens = (uint8_t *)malloc(2u * T + 1u);
    CHECK(tokens != NULL);
    if (!tokens) return;
    fill_tokens(tokens, 2u * T + 1u, 0x1234ABCD9876ull);

    WuBuAdamWConfig ac = wubu_adamw_config_default();
    const double lr = 0.02;
    const double grad_clip = 1.0;

    WuBuModel cpu, gpu;
    CHECK(wubu_init(&cpu, &cfg, 31415ULL) == 0);
    CHECK(wubu_init(&gpu, &cfg, 31415ULL) == 0);
    if (g_failures) { free(tokens); return; }

    if (!cpu.opt_m) cpu.opt_m = (float *)calloc(cpu.n_params, sizeof(float));
    if (!cpu.opt_v) cpu.opt_v = (float *)calloc(cpu.n_params, sizeof(float));
    CHECK(cpu.opt_m != NULL && cpu.opt_v != NULL);

    double *grad = (double *)calloc(cpu.n_params, sizeof(double));
    CHECK(grad != NULL);
    if (!grad) { free(tokens); return; }
    double bn2 = 0.0;
    (void)wubu_seq_forward_backward(&cpu, tokens, T, grad, &bn2);
    double gn2 = 0.0;
    for (size_t i = 0; i < cpu.n_params; i++) gn2 += grad[i] * grad[i];
    double gnorm = sqrt(gn2);
    double clip = (gnorm > grad_clip) ? grad_clip / gnorm : 1.0;

    cpu.step += 1u;
    int rc = wubu_model_adamw_update_conformal(&cpu, grad, lr, clip, &ac,
                                               false, false, 1.0, 1.0, false,
                                               0.0, 0.0);
    CHECK(rc == 0);

    WuBuGpuModelStepResult res;
    memset(&res, 0, sizeof(res));
    CHECK(wubu_gpu_model_train_step(&gpu, tokens, T + 1u, T, lr, grad_clip,
                                    &ac, &res) == 0);
    CHECK(res.finite);

    double worst = 0.0, worst_m = 0.0, worst_v = 0.0;
    for (size_t i = 0; i < cpu.n_params; i++) {
        double d = fabs((double)cpu.params[i] - (double)gpu.params[i]);
        if (d > worst) worst = d;
        if (cpu.opt_m && gpu.opt_m) {
            double dm = fabs((double)cpu.opt_m[i] - (double)gpu.opt_m[i]);
            if (dm > worst_m) worst_m = dm;
        }
        if (cpu.opt_v && gpu.opt_v) {
            double dv = fabs((double)cpu.opt_v[i] - (double)gpu.opt_v[i]);
            if (dv > worst_v) worst_v = dv;
        }
    }
    CHECK(worst < 2e-5);
    CHECK(worst_m < 2e-5);
    CHECK(worst_v < 2e-5);

    double c_emb = (double)cfg.c_min_base;
    double max_bn2 = 0.0;
    for (uint32_t v = 0; v < cfg.vocab_size; v++) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < cfg.d_model; d++) {
            double xv = (double)gpu.params[gpu.off_emb + (size_t)v * cfg.d_model + d];
            n2 += xv * xv;
        }
        if (c_emb * n2 > max_bn2) max_bn2 = c_emb * n2;
    }
    CHECK(max_bn2 < 1.0);
    printf("[metric] riem_embed_adam_gpu_parity worst_param=%.3e worst_m=%.3e worst_v=%.3e max_bn2=%.6f\n",
           worst, worst_m, worst_v, max_bn2);

    free(grad);
    free(tokens);
    wubu_free(&cpu);
    wubu_free(&gpu);
}

int main(void)
{
    test_riem_rows_dispatch_parity();
    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_riem_embed_adam_gpu_parity: %d failure(s)\n",
                g_failures);
        return 1;
    }
    printf("test_wubu_riem_embed_adam_gpu_parity: ALL PASS\n");
    return 0;
}
