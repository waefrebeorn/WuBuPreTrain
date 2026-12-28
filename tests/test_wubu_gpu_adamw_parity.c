/*
 * test_wubu_gpu_adamw_parity.c -- host gate tying the GPU backend model step
 * to the production AdamW update.
 *
 * The legacy GPU step hardcoded beta2=0.999 and applied no weight decay, while
 * the production CPU optimizer uses beta2=0.95 plus decoupled weight decay.
 * This test drives two real wubu_gpu_model_train_step updates on a tiny model
 * and checks the updated parameters against an independent reference of the
 * production rule (wubu_adamw_config_default) and against the legacy rule
 * (beta2=0.999, no decay), which must differ by more than the parity tolerance.
 *
 * This is a host-only check of the CPU fallback dispatch path: no CUDA/HIP
 * device is launched here.
 */
#include "../src/wubu_gpu_backend.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define N_TRACKED_MAX 16u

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
    return cfg;
}

/* Independent reference of one AdamW parameter step: bias-corrected moments
 * plus optional decoupled weight decay. */
static double adamw_ref_param(double p, double m_prev, double v_prev,
                              double g_raw, double clip, int step, double lr,
                              const WuBuAdamWConfig *cfg, int use_wd)
{
    double inv_bc1 = 1.0 / (1.0 - pow(cfg->beta1, (double)step));
    double inv_bc2 = 1.0 / (1.0 - pow(cfg->beta2, (double)step));
    double g = g_raw * clip;
    double mv = cfg->beta1 * m_prev + (1.0 - cfg->beta1) * g;
    double vv = cfg->beta2 * v_prev + (1.0 - cfg->beta2) * g * g;
    double p_after = use_wd ? p * (1.0 - lr * cfg->weight_decay) : p;
    double update = lr * inv_bc1 * mv / (sqrt(vv * inv_bc2) + cfg->eps);
    return p_after - update;
}

typedef struct {
    const char *name;
    size_t idx;
    int wd;
} TrackedParam;

static void test_gpu_adamw_matches_production(void)
{
    WuBuConfig cfg = tiny_cfg();
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 9911ULL) == 0);
    if (g_failures) return;

    WuBuAdamWConfig prod = wubu_adamw_config_default();
    WuBuAdamWConfig legacy;
    legacy.beta1 = 0.9;
    legacy.beta2 = 0.999;
    legacy.eps = 1e-8;
    legacy.weight_decay = 0.0;

    CHECK(fabs(prod.beta1 - 0.9) < 1e-12);
    CHECK(fabs(prod.beta2 - 0.95) < 1e-12);
    CHECK(fabs(prod.eps - 1e-8) < 1e-20);
    CHECK(fabs(prod.weight_decay - 0.01) < 1e-12);

    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = (uint8_t *)malloc(n_tokens);
    CHECK(tokens != NULL);
    if (!tokens) { wubu_free(&m); return; }
    uint64_t rng = 0x5EED5EED1234ABCDull;
    for (size_t i = 0u; i < n_tokens; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        tokens[i] = (uint8_t)(32u + (rng % 95u));
    }

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL);
    if (!grad) { free(tokens); wubu_free(&m); return; }

    const size_t base = m.off_layers;
    TrackedParam tracked[] = {
        { "emb",           m.off_emb,              0 },
        { "ln1",           base,                   0 },
        { "w_in",          base + m.lo_w_in,       1 },
        { "b_decay",       base + m.lo_b_decay,    0 },
        { "w_out",         base + m.lo_w_out,      1 },
        { "w_gate",        base + m.lo_w_gate,     1 },
        { "ln_f",          m.off_ln_f,             0 },
        { "lm_w",          m.off_lm_w,             1 },
        { "lm_b",          m.off_lm_b,             0 },
    };
    const size_t n_tracked = sizeof(tracked) / sizeof(tracked[0]);

    const double lr = 0.02;
    const double grad_clip = 1.0;
    double worst_parity_err = 0.0;
    double worst_legacy_gap = 0.0;

    for (int step = 1; step <= 2; step++) {
        const uint8_t *window = tokens + (size_t)(step - 1) * T;
        memset(grad, 0, m.n_params * sizeof(double));
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(&m, window, T, grad, &bn2);
        CHECK(isfinite(loss));

        double gn2 = 0.0;
        for (size_t i = 0u; i < m.n_params; i++) gn2 += grad[i] * grad[i];
        double gnorm = sqrt(gn2);
        double clip = (grad_clip > 0.0 && gnorm > grad_clip)
                    ? grad_clip / gnorm : 1.0;

        double expect[N_TRACKED_MAX];
        double legacy_expect[N_TRACKED_MAX];
        for (size_t j = 0u; j < n_tracked; j++) {
            size_t idx = tracked[j].idx;
            CHECK(idx < m.n_params);
            double m_prev = m.opt_m ? (double)m.opt_m[idx] : 0.0;
            double v_prev = m.opt_v ? (double)m.opt_v[idx] : 0.0;
            expect[j] = adamw_ref_param(m.params[idx], m_prev,
                                        v_prev, grad[idx], clip,
                                        step, lr, &prod, tracked[j].wd);
            legacy_expect[j] = adamw_ref_param(m.params[idx], m_prev,
                                               v_prev, grad[idx], clip,
                                               step, lr, &legacy, 0);
        }

        WuBuGpuModelStepResult res;
        memset(&res, 0, sizeof(res));
        int rc = wubu_gpu_model_train_step(&m, window, T + 1u, T, lr,
                                           grad_clip, &prod, &res);
        CHECK(rc == 0);
        CHECK(res.finite);

        for (size_t j = 0u; j < n_tracked; j++) {
            size_t idx = tracked[j].idx;
            double got = (double)m.params[idx];
            double err = fabs(got - expect[j]);
            double gap = fabs(expect[j] - legacy_expect[j]);
            if (err > worst_parity_err) worst_parity_err = err;
            if (gap > worst_legacy_gap) worst_legacy_gap = gap;
            if (err >= 2e-5) {
                fprintf(stderr,
                        "FAIL step=%d param=%s idx=%zu got=%.9f prod=%.9f legacy=%.9f err=%.3e\n",
                        step, tracked[j].name, idx, got, expect[j],
                        legacy_expect[j], err);
                g_failures++;
            }
        }
    }

    printf("[gpu-adamw-parity] worst_err=%.3e legacy_gap=%.3e "
           "(gate: err<2e-5, legacy_gap>2e-5)\n",
           worst_parity_err, worst_legacy_gap);
    CHECK(worst_parity_err < 2e-5);
    CHECK(worst_legacy_gap > 2e-5);

    free(grad);
    free(tokens);
    wubu_free(&m);
}

int main(void)
{
    test_gpu_adamw_matches_production();

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_gpu_adamw_parity: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_wubu_gpu_adamw_parity: ALL PASS\n");
    return 0;
}
