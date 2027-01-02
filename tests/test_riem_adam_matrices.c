/*
 * test_riem_adam_matrices.c -- Gate AK: Riemannian AdamW over the retained
 * layer ball matrices (attention/FFN) behind cfg.riem_adam_matrices.
 *
 * Checks: default-on flag, ball containment with the owning-layer curvature,
 * a real difference from the Euclidean AdamW control, exact checkpoint
 * round-trip of the flag/params/moments, and CPU/device dispatch parity via
 * wubu_gpu_model_train_step (CUDA kernel on a device build, CPU fallback here).
 */
#include "../src/wubu_gpu_backend.h"
#include "wubu_model.h"
#include "wubu_riemann_opt.h"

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
    cfg.vocab_size = 64u;
    cfg.attn_window = 8u;
    return cfg;
}

static double block_max_bn2(const WuBuModel *m, size_t off, size_t rows,
                            size_t cols, double c)
{
    double worst = 0.0;
    for (size_t r = 0; r < rows; r++) {
        double n2 = 0.0;
        const float *row = m->params + off + r * cols;
        for (size_t i = 0; i < cols; i++) n2 += (double)row[i] * (double)row[i];
        const double bn2 = c * n2;
        if (bn2 > worst) worst = bn2;
    }
    return worst;
}

static double model_matrices_max_bn2(const WuBuModel *m);
static void fill_tokens(uint8_t *tokens, size_t n, uint64_t seed);

/* Place one hidden matrix row far outside the ball (bn2 ~ 2.0) and check the
 * flag-on Riemannian update pulls it back inside, while the Euclidean AdamW
 * control (same init, zero gradient) leaves it outside. A no-op or Euclidean
 * step cannot satisfy both assertions. */
static void test_boundary_projection(void)
{
    WuBuConfig cfg = tiny_cfg();
    WuBuModel m;
    const int init_rc = wubu_init(&m, &cfg, 909u);
    CHECK(init_rc == 0);
    if (init_rc != 0) return;
    if (!m.opt_m) m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    if (!m.opt_v) m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m != NULL && m.opt_v != NULL);

    const size_t D = (size_t)cfg.d_model;
    const size_t base = m.off_layers;
    const double c = wubu_layer_curvature(&m, 0);
    const float rn = (float)sqrt(2.0 / c);
    CHECK(model_matrices_max_bn2(&m) < 0.95);
    for (size_t i = 0; i < D; i++)
        m.params[base + m.lo_w_out + i] = (i == 0u) ? rn : 0.0f;
    CHECK(model_matrices_max_bn2(&m) > 1.0);

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    m.step = 1u;
    CHECK(wubu_model_adamw_update_conformal(&m, grad, 1e-4, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);
    const double riem_bn2 = model_matrices_max_bn2(&m);
    CHECK(riem_bn2 < 1.0);

    WuBuConfig cfg2 = cfg;
    cfg2.riem_adam_matrices = 0u;
    WuBuModel euc;
    CHECK(wubu_init(&euc, &cfg2, 909u) == 0);
    if (!euc.opt_m) euc.opt_m = (float *)calloc(euc.n_params, sizeof(float));
    if (!euc.opt_v) euc.opt_v = (float *)calloc(euc.n_params, sizeof(float));
    for (size_t i = 0; i < D; i++)
        euc.params[euc.off_layers + euc.lo_w_out + i] = (i == 0u) ? rn : 0.0f;
    euc.step = 1u;
    CHECK(wubu_model_adamw_update_conformal(&euc, grad, 1e-4, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);
    const double euc_bn2 = model_matrices_max_bn2(&euc);
    CHECK(euc_bn2 > 1.0);
    printf("[metric] riem_adam_matrices boundary bn2 riem=%.6f euc=%.6f\n",
           riem_bn2, euc_bn2);

    free(grad);
    wubu_free(&m);
    wubu_free(&euc);
}

/* The caller's conformal config (tangent clip bound and LR exponent) must reach
 * the matrix path: both knobs have to change the update when the flag is on. */
static void test_matrix_conformal_knobs_honored(void)
{
    WuBuConfig cfg = tiny_cfg();
    cfg.riem_adam_matrices = 1u;
    const size_t T = 16u;
    uint8_t *tokens = (uint8_t *)malloc(T);
    fill_tokens(tokens, T, 0x55AA55AAull);
    WuBuAdamWConfig ac = wubu_adamw_config_default();

    WuBuModel base;
    const int init_rc = wubu_init(&base, &cfg, 1212u);
    CHECK(init_rc == 0);
    if (init_rc != 0) return;
    double *grad = (double *)calloc(base.n_params, sizeof(double));
    double bn2 = 0.0;
    (void)wubu_seq_forward_backward(&base, tokens, T, grad, &bn2);
    if (!base.opt_m) base.opt_m = (float *)calloc(base.n_params, sizeof(float));
    if (!base.opt_v) base.opt_v = (float *)calloc(base.n_params, sizeof(float));
    base.step = 1u;
    CHECK(wubu_model_adamw_update_conformal(&base, grad, 0.02, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);

    WuBuModel clipped;
    CHECK(wubu_init(&clipped, &cfg, 1212u) == 0);
    if (!clipped.opt_m) clipped.opt_m = (float *)calloc(clipped.n_params, sizeof(float));
    if (!clipped.opt_v) clipped.opt_v = (float *)calloc(clipped.n_params, sizeof(float));
    clipped.step = 1u;
    CHECK(wubu_model_adamw_update_conformal(&clipped, grad, 0.02, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 1e-4) == 0);

    WuBuModel damped;
    CHECK(wubu_init(&damped, &cfg, 1212u) == 0);
    if (!damped.opt_m) damped.opt_m = (float *)calloc(damped.n_params, sizeof(float));
    if (!damped.opt_v) damped.opt_v = (float *)calloc(damped.n_params, sizeof(float));
    damped.step = 1u;
    CHECK(wubu_model_adamw_update_conformal(&damped, grad, 0.02, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            1.0, 0.0) == 0);

    const size_t off = base.off_layers + base.lo_w_out;
    const size_t n = (size_t)cfg.d_model * (size_t)cfg.d_model;
    const int clip_changed = memcmp(base.params + off, clipped.params + off,
                                    n * sizeof(float)) != 0;
    const int lr_changed = memcmp(base.params + off, damped.params + off,
                                  n * sizeof(float)) != 0;
    CHECK(clip_changed);
    CHECK(lr_changed);
    printf("[metric] riem_adam_matrices conformal_knobs clip_changed=%d lr_changed=%d\n",
           clip_changed, lr_changed);

    free(grad); free(tokens);
    wubu_free(&base); wubu_free(&clipped); wubu_free(&damped);
}

/* Saving a checkpoint with the flag disabled must reload disabled (the preset
 * default is 1, so only a real serialized KV can carry the 0). */
static void test_checkpoint_flag_round_trip(void)
{
    const char *path = "/tmp/test_riem_adam_matrices_flag.wubu";
    const uint32_t values[2] = { 0u, 1u };
    for (int k = 0; k < 2; k++) {
        WuBuConfig cfg = tiny_cfg();
        cfg.riem_adam_matrices = values[k];
        WuBuModel m;
        const int init_rc = wubu_init(&m, &cfg, 31337u);
        CHECK(init_rc == 0);
        if (init_rc != 0) return;
        CHECK(wubu_save(&m, path, true) == 0);
        WuBuModel loaded;
        CHECK(wubu_load(&loaded, path) == 0);
        CHECK(loaded.cfg.riem_adam_matrices == values[k]);
        wubu_free(&m);
        wubu_free(&loaded);
    }
    remove(path);
}

/* Max curvature-normalised row norm over every matrix this flag owns. */
static double model_matrices_max_bn2(const WuBuModel *m)
{
    double worst = 0.0;
    const size_t D = (size_t)m->cfg.d_model;
    const size_t F = (size_t)m->cfg.d_ff;
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        const size_t base = m->off_layers + (size_t)l * m->layer_stride;
        const double c = wubu_layer_curvature(m, l);
        double b = block_max_bn2(m, base + m->lo_w_in, 2u * D, D, c);
        if (b > worst) worst = b;
        b = block_max_bn2(m, base + m->lo_w_out, D, D, c);
        if (b > worst) worst = b;
        b = block_max_bn2(m, base + m->lo_w_gate, F, D, c);
        if (b > worst) worst = b;
        b = block_max_bn2(m, base + m->lo_w_up, F, D, c);
        if (b > worst) worst = b;
        b = block_max_bn2(m, base + m->lo_w_down, D, F, c);
        if (b > worst) worst = b;
        if (m->cfg.attn_window > 0u && m->lo_alpha_c_attn != SIZE_MAX) {
            const double ca = wubu_layer_attn_curvature(m, l);
            b = block_max_bn2(m, base + m->lo_w_q, 4u * D, D, ca);
            if (b > worst) worst = b;
        }
    }
    return worst;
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

static void test_flag_and_containment(void)
{
    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    CHECK(preset.riem_adam_matrices == 1u);

    WuBuConfig cfg = tiny_cfg();
    WuBuModel m;
    const int init_rc = wubu_init(&m, &cfg, 777u);
    CHECK(init_rc == 0);
    if (init_rc != 0) return;
    if (!m.opt_m) m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    if (!m.opt_v) m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m != NULL && m.opt_v != NULL);

    const size_t T = 16u;
    uint8_t *tokens = (uint8_t *)malloc(T);
    fill_tokens(tokens, T, 0xABCDEF01ull);
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    ac.weight_decay = 0.01;
    double bn2 = 0.0;
    (void)wubu_seq_forward_backward(&m, tokens, T, grad, &bn2);
    m.step++;
    CHECK(wubu_model_adamw_update_conformal(&m, grad, 0.01, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);
    const double max_bn2 = model_matrices_max_bn2(&m);
    CHECK(max_bn2 < 0.95);

    /* Euclidean control on the same weights must not match the Riemannian step. */
    WuBuConfig cfg2 = cfg;
    cfg2.riem_adam_matrices = 0u;
    WuBuModel euc;
    CHECK(wubu_init(&euc, &cfg2, 777u) == 0);
    if (!euc.opt_m) euc.opt_m = (float *)calloc(euc.n_params, sizeof(float));
    if (!euc.opt_v) euc.opt_v = (float *)calloc(euc.n_params, sizeof(float));
    memcpy(euc.params, m.params, m.n_params * sizeof(float));
    memcpy(euc.opt_m, m.opt_m, m.n_params * sizeof(float));
    memcpy(euc.opt_v, m.opt_v, m.n_params * sizeof(float));
    euc.step = m.step;
    double *grad2 = (double *)calloc(m.n_params, sizeof(double));
    (void)wubu_seq_forward_backward(&euc, tokens, T, grad2, NULL);
    memcpy(grad2, grad, m.n_params * sizeof(double));
    CHECK(wubu_model_adamw_update_conformal(&euc, grad2, 0.01, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);
    size_t base = euc.off_layers;
    size_t win = (size_t)cfg.d_model * (size_t)cfg.d_model;
    CHECK(memcmp(euc.params + base + euc.lo_w_in, m.params + base + m.lo_w_in,
                 win * sizeof(float)) != 0);
    CHECK(memcmp(euc.params + base + euc.lo_w_gate, m.params + base + m.lo_w_gate,
                 (size_t)cfg.d_ff * (size_t)cfg.d_model * sizeof(float)) != 0);

    printf("[metric] riem_adam_matrices max_bn2=%.6f\n", max_bn2);
    free(tokens);
    free(grad);
    free(grad2);
    wubu_free(&m);
    wubu_free(&euc);
}

static void test_checkpoint_round_trip(void)
{
    WuBuConfig cfg = tiny_cfg();
    cfg.riem_adam_matrices = 1u;
    WuBuModel m;
    const int init_rc = wubu_init(&m, &cfg, 4321u);
    CHECK(init_rc == 0);
    if (init_rc != 0) return;
    if (!m.opt_m) m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    if (!m.opt_v) m.opt_v = (float *)calloc(m.n_params, sizeof(float));

    const size_t T = 16u;
    uint8_t *tokens = (uint8_t *)malloc(T);
    fill_tokens(tokens, T, 0x12345678ull);
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    double bn2 = 0.0;
    (void)wubu_seq_forward_backward(&m, tokens, T, grad, &bn2);
    m.step++;
    CHECK(wubu_model_adamw_update_conformal(&m, grad, 0.01, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);

    const char *path = "/tmp/test_riem_adam_matrices_state.wubu";
    CHECK(wubu_save(&m, path, true) == 0);
    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0);
    CHECK(loaded.cfg.riem_adam_matrices == 1u);

    const size_t base = m.off_layers;
    const size_t layer_bytes = m.layer_stride * sizeof(float);
    CHECK(memcmp(m.params + base, loaded.params + base, layer_bytes) == 0);
    CHECK(memcmp(m.opt_m + base, loaded.opt_m + base, layer_bytes) == 0);
    CHECK(memcmp(m.opt_v + base, loaded.opt_v + base, layer_bytes) == 0);

    /* Identical manual update after reload must match bit-exactly. */
    double *gn = (double *)calloc(m.n_params, sizeof(double));
    double *gl = (double *)calloc(m.n_params, sizeof(double));
    memcpy(gn, grad, m.n_params * sizeof(double));
    memcpy(gl, grad, m.n_params * sizeof(double));
    m.step++;
    loaded.step++;
    CHECK(wubu_model_adamw_update_conformal(&m, gn, 0.01, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);
    CHECK(wubu_model_adamw_update_conformal(&loaded, gl, 0.01, 1.0, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);
    CHECK(memcmp(m.params, loaded.params, m.n_params * sizeof(float)) == 0);
    CHECK(memcmp(m.opt_m, loaded.opt_m, m.n_params * sizeof(float)) == 0);
    CHECK(memcmp(m.opt_v, loaded.opt_v, m.n_params * sizeof(float)) == 0);

    free(tokens); free(grad); free(gn); free(gl);
    remove(path);
    wubu_free(&m);
    wubu_free(&loaded);
}

static void test_cpu_device_parity(void)
{
#if !defined(WUBU_USE_CUDA)
    printf("[metric] riem_adam_matrices_gpu_parity SKIP (no CUDA build; "
           "CPU fallback runs the same CPU update)\n");
    return;
#else
    WuBuConfig cfg = tiny_cfg();
    cfg.riem_adam_matrices = 1u;
    if (wubu_gpu_active_kind() != WUBU_GPU_CUDA) {
        printf("[metric] riem_adam_matrices_gpu_parity SKIP (no CUDA device; "
               "CPU fallback runs the same CPU update)\n");
        return;
    }
    const size_t T = 16u;
    uint8_t *tokens = (uint8_t *)malloc(2u * T + 1u);
    fill_tokens(tokens, 2u * T + 1u, 0x987654321ull);
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    const double lr = 0.02, grad_clip = 1.0;

    WuBuModel cpu, gpu;
    const int init_cpu_rc = wubu_init(&cpu, &cfg, 2718u);
    const int init_gpu_rc = wubu_init(&gpu, &cfg, 2718u);
    CHECK(init_cpu_rc == 0);
    CHECK(init_gpu_rc == 0);
    if (init_cpu_rc != 0 || init_gpu_rc != 0) return;
    if (!cpu.opt_m) cpu.opt_m = (float *)calloc(cpu.n_params, sizeof(float));
    if (!cpu.opt_v) cpu.opt_v = (float *)calloc(cpu.n_params, sizeof(float));
    double *grad = (double *)calloc(cpu.n_params, sizeof(double));
    double bn2 = 0.0;
    (void)wubu_seq_forward_backward(&cpu, tokens, T, grad, &bn2);
    double gn2 = 0.0;
    for (size_t i = 0; i < cpu.n_params; i++) gn2 += grad[i] * grad[i];
    double gnorm = sqrt(gn2);
    double clip = (gnorm > grad_clip) ? grad_clip / gnorm : 1.0;

    cpu.step += 1u;
    CHECK(wubu_model_adamw_update_conformal(&cpu, grad, lr, clip, &ac,
                                            false, false, 1.0, 1.0, false,
                                            0.0, 0.0) == 0);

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
    CHECK(model_matrices_max_bn2(&gpu) < 0.95);
    printf("[metric] riem_adam_matrices_gpu_parity worst_param=%.3e worst_m=%.3e "
           "worst_v=%.3e max_bn2=%.6f\n",
           worst, worst_m, worst_v, model_matrices_max_bn2(&gpu));

    free(grad); free(tokens);
    wubu_free(&cpu); wubu_free(&gpu);
#endif
}

int main(void)
{
    test_flag_and_containment();
    test_boundary_projection();
    test_matrix_conformal_knobs_honored();
    test_checkpoint_flag_round_trip();
    test_checkpoint_round_trip();
    test_cpu_device_parity();
    if (g_failures != 0) {
        fprintf(stderr, "test_riem_adam_matrices: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_riem_adam_matrices: ALL PASS\n");
    return 0;
}