/*
 * test_wubu_conformal_gpu_parity.c -- Conformal optimizer parity gate.
 *
 * Verifies that the GPU backend model step (wubu_gpu_model_train_step) applies
 * exactly the same conformal LR damping and boundary-invariant tangent clip as
 * the production CPU optimizer (wubu_model_adamw_update_conformal), that the
 * conformal terms are actually wired into that dispatch path, and that both
 * paths disable them for a Euclidean model, matching the CPU training loop's
 * euclidean_mode gate. Runs on the CPU fallback dispatch path when no
 * CUDA/HIP device is present.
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
    cfg.riem_embed_adam = 0u;
    return cfg;
}

static void fill_random_tokens(uint8_t *tokens, size_t n, uint64_t seed)
{
    uint64_t rng = seed;
    for (size_t i = 0u; i < n; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        tokens[i] = (uint8_t)(32u + (rng % 95u));
    }
}

/* One CPU optimizer step using the shared production update entry point. */
static int cpu_reference_step(WuBuModel *m, const uint8_t *window, size_t T,
                              double lr, double grad_clip,
                              const WuBuAdamWConfig *ac)
{
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!grad) return -1;
    double bn2 = 0.0;
    double loss = wubu_seq_forward_backward(m, window, T, grad, &bn2);
    if (!isfinite(loss) || !isfinite(bn2)) { free(grad); return -1; }
    double gn2 = 0.0;
    for (size_t i = 0u; i < m->n_params; i++) gn2 += grad[i] * grad[i];
    double gnorm = sqrt(gn2);
    double clip = (grad_clip > 0.0 && gnorm > grad_clip)
                      ? grad_clip / gnorm : 1.0;
    m->step += 1u;
    wubu_model_adamw_update_conformal(m, grad, lr, clip, ac, false, false,
                                      1.0, 1.0, false,
                                      ac->conformal_lr_exp,
                                      ac->max_tangent_norm);
    free(grad);
    return 0;
}

static void test_dispatch_parity(int euclidean, double floor)
{
    WuBuConfig cfg = tiny_cfg();
    cfg.euclidean_mode = (uint32_t)(euclidean ? 1 : 0);
    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = (uint8_t *)malloc(n_tokens);
    CHECK(tokens != NULL);
    if (!tokens) return;
    fill_random_tokens(tokens, n_tokens, 0x5EED5EED1234ABCDull);

    WuBuAdamWConfig ac = wubu_adamw_config_default();
    ac.conformal_lr_exp = 1.0;
    ac.max_tangent_norm = 2.0;
    ac.conformal_lr_floor = floor;

    WuBuAdamWConfig legacy = wubu_adamw_config_default();

    const double lr = 0.02;
    const double grad_clip = 1.0;

    WuBuModel cpu, gpu, ctrl;
    CHECK(wubu_init(&cpu, &cfg, 9911ULL) == 0);
    CHECK(wubu_init(&gpu, &cfg, 9911ULL) == 0);
    CHECK(wubu_init(&ctrl, &cfg, 9911ULL) == 0);
    if (g_failures) {
        free(tokens);
        return;
    }

    /* Exercise an out-of-ball parameter through the live dispatcher too. */
    const size_t idx = cpu.off_emb + 5u;
    cpu.params[idx] = 5.0f;
    gpu.params[idx] = 5.0f;
    ctrl.params[idx] = 5.0f;
    if (!cpu.opt_m) cpu.opt_m = (float *)calloc(cpu.n_params, sizeof(float));
    if (!cpu.opt_v) cpu.opt_v = (float *)calloc(cpu.n_params, sizeof(float));
    CHECK(cpu.opt_m != NULL && cpu.opt_v != NULL);

    CHECK(cpu_reference_step(&cpu, tokens, T, lr, grad_clip, &ac) == 0);
    WuBuGpuModelStepResult res;
    memset(&res, 0, sizeof(res));
    CHECK(wubu_gpu_model_train_step(&gpu, tokens, T + 1u, T, lr, grad_clip,
                                    &ac, &res) == 0);
    CHECK(res.finite);

    double worst = 0.0;
    for (size_t i = 0u; i < cpu.n_params; i++) {
        double d = fabs((double)cpu.params[i] - (double)gpu.params[i]);
        if (d > worst) worst = d;
    }
    CHECK(worst < 2e-5);
    if (floor > 0.0) {
        CHECK(fabs((double)gpu.params[idx] - 5.0) > 1e-9);
    }

    memset(&res, 0, sizeof(res));
    CHECK(wubu_gpu_model_train_step(&ctrl, tokens, T + 1u, T, lr, grad_clip,
                                    &legacy, &res) == 0);

    double changed = 0.0;
    for (size_t i = 0u; i < ctrl.n_params; i++) {
        double d = fabs((double)ctrl.params[i] - (double)gpu.params[i]);
        if (d > changed) changed = d;
    }
    if (!euclidean) {
        /* Conformal must actually change the update on the live GPU path. */
        CHECK(changed > 2e-5);
    } else {
        /* Euclidean mode disables the conformal terms on both paths. */
        CHECK(changed == 0.0);
    }

    free(tokens);
    wubu_free(&cpu);
    wubu_free(&gpu);
    wubu_free(&ctrl);
}

int main(void)
{
    test_dispatch_parity(0, 0.05);
    test_dispatch_parity(0, 0.0);
    test_dispatch_parity(1, 0.05);

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_conformal_gpu_parity: %d failure(s)\n",
                g_failures);
        return 1;
    }
    printf("test_wubu_conformal_gpu_parity: ALL PASS\n");
    return 0;
}