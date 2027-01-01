/*
 * test_wubu_cuda_probe.c -- end-to-end CUDA training probe.
 *
 * Confirms that the full WuBu default training step runs on the GPU with
 * parameters resident in device memory, that the loss trajectory matches the
 * CPU trainer, that the checkpoint written through wubu_save() reloads on the
 * CPU path, and that device throughput beats the CPU. Exits non-zero and
 * prints CUDA_PROBE FAIL on any gate miss.
 */
#include "wubu_model.h"
#include "../src/wubu_gpu_backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_probe_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[cuda-probe] FAIL: %s\n", msg);                  \
            g_probe_fail++;                                                   \
        }                                                                     \
    } while (0)

static double probe_now(void)
{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cpu_train_step(WuBuModel *m, const uint8_t *tokens, size_t T,
                          double lr, double grad_clip,
                          const WuBuAdamWConfig *ac,
                          WuBuGpuModelStepResult *out)
{
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!grad) return -1;
    double bn2 = 0.0;
    double loss_before = wubu_seq_forward_backward(m, tokens, T, grad, &bn2);
    if (!isfinite(loss_before) || !isfinite(bn2)) { free(grad); return -1; }
    double gn2 = 0.0;
    for (size_t i = 0; i < m->n_params; i++) gn2 += grad[i] * grad[i];
    double gnorm = sqrt(gn2);
    if (!isfinite(gnorm)) { free(grad); return -1; }
    double clip = 1.0;
    if (grad_clip > 0.0 && gnorm > grad_clip) clip = grad_clip / gnorm;
    m->step += 1u;
    wubu_model_adamw_update(m, grad, lr, clip, ac, false, false, 1.0, 1.0, false);
    memset(grad, 0, m->n_params * sizeof(double));
    double bn2_after = 0.0;
    double loss_after = wubu_seq_forward_backward(m, tokens, T, grad, &bn2_after);
    free(grad);
    if (!isfinite(loss_after) || !isfinite(bn2_after)) return -1;
    if (out) {
        memset(out, 0, sizeof(*out));
        out->seq_len = T;
        out->loss_before = loss_before;
        out->loss_after = loss_after;
        out->grad_norm = gnorm;
        out->max_bn2 = (bn2 > bn2_after) ? bn2 : bn2_after;
        out->finite = true;
        out->decreased = (loss_after < loss_before);
    }
    return 0;
}

/* One independent CPU reference step: forward/backward, then the same
 * Muon+AdamW / AdamW split the CLI uses for the active optimizer. */
static int cpu_reference_step(WuBuModel *m, const uint8_t *tokens, size_t T,
                              double lr, double grad_clip,
                              const WuBuAdamWConfig *ac,
                              const WuBuMuonConfig *mc, int use_muon,
                              double *out_loss_before, double *out_gnorm,
                              float *out_grad)
{
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!grad) return -1;
    double bn2 = 0.0;
    double loss_before = wubu_seq_forward_backward(m, tokens, T, grad, &bn2);
    if (!isfinite(loss_before) || !isfinite(bn2)) { free(grad); return -1; }
    double gn2 = 0.0;
    for (size_t i = 0; i < m->n_params; i++) gn2 += grad[i] * grad[i];
    double gnorm = sqrt(gn2);
    if (!isfinite(gnorm)) { free(grad); return -1; }
    if (out_grad) {
        for (size_t i = 0; i < m->n_params; i++) out_grad[i] = (float)grad[i];
    }
    double clip = (grad_clip > 0.0 && gnorm > grad_clip) ? grad_clip / gnorm : 1.0;
    m->step += 1u;
    if (use_muon)
        wubu_model_muon_update(m, grad, lr, clip, ac->weight_decay, mc);
    wubu_model_adamw_update(m, grad, lr, clip, ac, use_muon != 0, false,
                            1.0, 1.0, false);
    free(grad);
    if (out_loss_before) *out_loss_before = loss_before;
    if (out_gnorm) *out_gnorm = gnorm;
    return 0;
}

/* Batched CPU reference: consumes the same n_windows consecutive
 * (T+1)-byte windows as wubu_gpu_trainer_step_batch, averages the window
 * losses and accumulated gradients (1/n_windows), then performs one
 * optimizer update, mirroring the CUDA batched step semantics. */
static int cpu_batch_reference_step(WuBuModel *m, const uint8_t *tokens,
                                    size_t n_windows, size_t T,
                                    double lr, double grad_clip,
                                    const WuBuAdamWConfig *ac,
                                    const WuBuMuonConfig *mc, int use_muon,
                                    double *out_loss, double *out_gnorm)
{
    if (!m || !tokens || n_windows == 0u) return -1;
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!grad) return -1;
    const size_t window = T + 1u;
    double loss_sum = 0.0;
    for (size_t w = 0; w < n_windows; w++) {
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(m, tokens + w * window, T,
                                                grad, &bn2);
        if (!isfinite(loss) || !isfinite(bn2)) { free(grad); return -1; }
        loss_sum += loss;
    }
    double inv = 1.0 / (double)n_windows;
    double gn2 = 0.0;
    for (size_t i = 0; i < m->n_params; i++) {
        grad[i] *= inv;
        gn2 += grad[i] * grad[i];
    }
    double gnorm = sqrt(gn2);
    if (!isfinite(gnorm)) { free(grad); return -1; }
    double clip = (grad_clip > 0.0 && gnorm > grad_clip) ? grad_clip / gnorm : 1.0;
    m->step += 1u;
    if (use_muon)
        wubu_model_muon_update(m, grad, lr, clip, ac->weight_decay, mc);
    wubu_model_adamw_update(m, grad, lr, clip, ac, use_muon != 0, false,
                            1.0, 1.0, false);
    free(grad);
    if (out_loss) *out_loss = loss_sum * inv;
    if (out_gnorm) *out_gnorm = gnorm;
    return 0;
}

/* Relative L2 difference between a CPU and a GPU gradient segment. */
static void probe_grad_seg(const char *tag, const char *name,
                           const float *cg, const float *gg,
                           size_t off, size_t len)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < len; i++) {
        double d = (double)cg[off + i] - (double)gg[off + i];
        e2 += d * d;
        r2 += (double)cg[off + i] * (double)cg[off + i];
    }
    printf("[cuda-probe] %s grad %s rel=%.3e\n", tag, name,
           r2 > 0.0 ? sqrt(e2 / r2) : 0.0);
}

/* Trains a model with one feature configuration on device and compares a
 * multi-step trajectory against the independent CPU reference. Fails unless
 * the trainer reports on-device execution and the per-step loss, gradient
 * norm, and final parameters agree within the caller's bounds. */
static int run_live_config_probe(const WuBuConfig *cfg_in, const char *tag,
                                 uint64_t seed, int n_steps,
                                 double max_rel_loss, double max_rel_gnorm,
                                 double max_param_rel)
{
    const int before = g_probe_fail;
    WuBuConfig cfg = *cfg_in;

    WuBuModel cpu_m, gpu_m;
    memset(&cpu_m, 0, sizeof(cpu_m));
    memset(&gpu_m, 0, sizeof(gpu_m));
    if (wubu_init(&cpu_m, &cfg, seed) != 0 || wubu_init(&gpu_m, &cfg, seed) != 0) {
        fprintf(stderr, "[cuda-probe] %s model init failed\n", tag);
        g_probe_fail++;
        return -1;
    }
    const size_t T = (size_t)cfg.ctx_len;
    uint8_t *tokens = (uint8_t *)malloc(T + 1u);
    if (!tokens) { g_probe_fail++; return -1; }
    for (size_t i = 0; i < T + 1u; i++)
        tokens[i] = (uint8_t)(32u + ((i * 29u + 7u) % 90u));

    const char *why = NULL;
    if (!wubu_gpu_trainer_supported(&gpu_m, &why)) {
        fprintf(stderr, "[cuda-probe] %s config unsupported: %s\n", tag,
                why ? why : "?");
        printf("CUDA_PROBE FAIL\n");
        g_probe_fail++;
        free(tokens);
        return -1;
    }

    if (!cpu_m.opt_m) cpu_m.opt_m = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!cpu_m.opt_v) cpu_m.opt_v = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!cpu_m.opt_muon) cpu_m.opt_muon = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_m) gpu_m.opt_m = (float *)calloc(gpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_v) gpu_m.opt_v = (float *)calloc(gpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_muon) gpu_m.opt_muon = (float *)calloc(gpu_m.n_params, sizeof(float));

    WuBuAdamWConfig ac = wubu_adamw_config_default();
    WuBuMuonConfig mc = wubu_muon_config_default(&cfg);
    const double lr = 1e-3;
    const int use_muon = (cfg.opt_type == (uint32_t)WUBU_OPT_MUON);

    int create_rc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(&gpu_m, &create_rc);
    if (!tr) {
        fprintf(stderr, "[cuda-probe] %s trainer create failed (%d)\n",
                tag, create_rc);
        g_probe_fail++;
        free(tokens);
        return -1;
    }

    double worst_rel_loss = 0.0, worst_rel_gnorm = 0.0;
    float *cpu_grad0 = (float *)malloc(cpu_m.n_params * sizeof(float));
    float *gpu_grad0 = (float *)malloc(gpu_m.n_params * sizeof(float));
    WuBuGpuModelStepResult res;
    memset(&res, 0, sizeof(res));
    for (int s = 0; s < n_steps; s++) {
        double cpu_loss = 0.0, cpu_gnorm = 0.0;
        if (cpu_reference_step(&cpu_m, tokens, T, lr, 1.0, &ac, &mc,
                               use_muon, &cpu_loss, &cpu_gnorm,
                               s == 0 ? cpu_grad0 : NULL) != 0) {
            fprintf(stderr, "[cuda-probe] %s CPU step %d failed\n", tag, s);
            g_probe_fail++;
            break;
        }
        int rc = wubu_gpu_trainer_step(tr, tokens, T, lr, 1.0, &ac, &res);
        if (rc != 0) {
            fprintf(stderr, "[cuda-probe] %s CUDA step %d failed rc=%d\n",
                    tag, s, rc);
            g_probe_fail++;
            break;
        }
        if (s == 0 && cpu_grad0 && gpu_grad0 &&
            wubu_gpu_trainer_copy_grad(tr, gpu_grad0, gpu_m.n_params) == 0) {
            for (size_t l = 0; l < gpu_m.cfg.n_layers; l++) {
                size_t base = gpu_m.off_layers + l * gpu_m.layer_stride;
                char nm[64];
                const size_t D = (size_t)gpu_m.cfg.d_model;
                const size_t F = (size_t)gpu_m.cfg.d_ff;
                snprintf(nm, sizeof(nm), "l%zu ln1", l);
                probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                               base + gpu_m.lo_ln1, D);
                snprintf(nm, sizeof(nm), "l%zu w_in", l);
                probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                               base + gpu_m.lo_w_in, D * D);
                snprintf(nm, sizeof(nm), "l%zu w_out", l);
                probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                               base + gpu_m.lo_w_out, D * D);
                snprintf(nm, sizeof(nm), "l%zu w_gate", l);
                probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                               base + gpu_m.lo_w_gate, F * D);
                if (gpu_m.cfg.attn_window > 0u && gpu_m.lo_ln_attn != SIZE_MAX) {
                    snprintf(nm, sizeof(nm), "l%zu ln_attn", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_ln_attn, D);
                    snprintf(nm, sizeof(nm), "l%zu w_q", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_w_q, D * D);
                    snprintf(nm, sizeof(nm), "l%zu w_k", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_w_k, D * D);
                    snprintf(nm, sizeof(nm), "l%zu w_v", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_w_v, D * D);
                    snprintf(nm, sizeof(nm), "l%zu w_o", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_w_o, D * D);
                    snprintf(nm, sizeof(nm), "l%zu log_beta", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_log_beta_attn,
                                   gpu_m.cfg.n_heads);
                    snprintf(nm, sizeof(nm), "l%zu alpha_attn", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_alpha_c_attn, 1u);
                }
                if (gpu_m.cfg.delta_mem != 0u && gpu_m.lo_delta_wk != SIZE_MAX) {
                    size_t R = gpu_m.cfg.delta_rank;
                    if (R == 0u) R = D / gpu_m.cfg.n_heads;
                    const size_t DR = (size_t)gpu_m.cfg.n_heads * R;
                    snprintf(nm, sizeof(nm), "l%zu delta_wk", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_delta_wk, DR * D);
                    snprintf(nm, sizeof(nm), "l%zu delta_wo", l);
                    probe_grad_seg(tag, nm, cpu_grad0, gpu_grad0,
                                   base + gpu_m.lo_delta_wo, D * DR);
                }
            }
        }
        double rel_loss = fabs(res.loss_before - cpu_loss) /
                          (cpu_loss > 1.0 ? cpu_loss : 1.0);
        double gdenom = cpu_gnorm > 1.0 ? cpu_gnorm : 1.0;
        double rel_gnorm = fabs(res.grad_norm - cpu_gnorm) / gdenom;
        if (rel_loss > worst_rel_loss) worst_rel_loss = rel_loss;
        if (rel_gnorm > worst_rel_gnorm) worst_rel_gnorm = rel_gnorm;
        printf("[cuda-probe] %s step=%d loss cpu=%.6f gpu=%.6f rel=%.3e "
               "gnorm cpu=%.4f gpu=%.4f rel=%.3e\n",
               tag, s, cpu_loss, res.loss_before, rel_loss,
               cpu_gnorm, res.grad_norm, rel_gnorm);
        CHECK(isfinite(res.loss_before) && rel_loss < max_rel_loss,
                    "feature loss diverges from CPU");
        CHECK(isfinite(res.grad_norm) && rel_gnorm < max_rel_gnorm,
                    "feature gradient norm diverges from CPU");
        CHECK(res.finite, "feature CUDA step returned non-finite values");
    }
    WuBuGpuTrainStats st;
    memset(&st, 0, sizeof(st));
    wubu_gpu_trainer_stats(tr, &st);
    printf("[cuda-probe] %s muon=%d geglu=%u topk=%u softcap=%.1f "
           "zl=%.5f attn_w=%u delta_r=%u steps=%d worst_loss_rel=%.3e "
           "worst_gnorm_rel=%.3e on_device=%s device_bytes=%zu\n",
           tag, use_muon, (unsigned)(cfg.ffn_act == 2u),
           (unsigned)cfg.ffn_topk, (double)cfg.logit_softcap,
           (double)cfg.z_loss, (unsigned)cfg.attn_window,
           (unsigned)cfg.delta_rank, n_steps, worst_rel_loss,
           worst_rel_gnorm, st.on_device ? "yes" : "no", st.device_bytes);
    CHECK(st.on_device, "feature trainer did not run on device");
    CHECK(st.steps == (size_t)n_steps,
                "feature step count mismatch");
    CHECK(st.device_bytes > 0, "feature device residency missing");

    if (wubu_gpu_trainer_sync(tr, &gpu_m) == 0) {
        double perr2 = 0.0, pref2 = 0.0;
        for (size_t i = 0; i < gpu_m.n_params; i++) {
            double d = (double)cpu_m.params[i] - (double)gpu_m.params[i];
            perr2 += d * d;
            pref2 += (double)gpu_m.params[i] * (double)gpu_m.params[i];
        }
        double prel = (pref2 > 0.0) ? sqrt(perr2 / pref2) : 0.0;
        printf("[cuda-probe] %s param_rel_l2=%.3e\n", tag, prel);
        if (gpu_m.cfg.attn_window > 0u && gpu_m.lo_ln_attn != SIZE_MAX) {
            const size_t D = gpu_m.cfg.d_model;
            const char *names[] = {"ln_attn", "w_q", "w_k", "w_v", "w_o",
                                   "alpha_c_attn", "log_beta_attn"};
            size_t offs[] = {gpu_m.lo_ln_attn, gpu_m.lo_w_q, gpu_m.lo_w_k,
                             gpu_m.lo_w_v, gpu_m.lo_w_o,
                             gpu_m.lo_alpha_c_attn, gpu_m.lo_log_beta_attn};
            size_t lens[] = {D, D * D, D * D, D * D, D * D, 1u,
                             (size_t)gpu_m.cfg.n_heads};
            for (size_t s = 0; s < sizeof(names) / sizeof(names[0]); s++) {
                for (size_t l = 0; l < gpu_m.cfg.n_layers; l++) {
                    size_t off = gpu_m.off_layers + l * gpu_m.layer_stride + offs[s];
                    double e2 = 0.0, r2 = 0.0;
                    for (size_t i = 0; i < lens[s]; i++) {
                        double d = (double)cpu_m.params[off + i] -
                                   (double)gpu_m.params[off + i];
                        e2 += d * d;
                        r2 += (double)gpu_m.params[off + i] *
                              (double)gpu_m.params[off + i];
                    }
                    printf("[cuda-probe] %s seg l%zu %s rel=%.3e\n", tag, l,
                           names[s], r2 > 0.0 ? sqrt(e2 / r2) : 0.0);
                }
            }
        }
        if (gpu_m.cfg.delta_mem != 0u && gpu_m.lo_delta_wk != SIZE_MAX) {
            const size_t D = gpu_m.cfg.d_model, H = gpu_m.cfg.n_heads;
            size_t R = gpu_m.cfg.delta_rank;
            if (R == 0u) R = H ? D / H : 0u;
            const size_t DR = H * R;
            const char *names[] = {"delta_wk", "delta_wq", "delta_wv",
                                   "delta_wa", "delta_wo"};
            size_t offs[] = {gpu_m.lo_delta_wk, gpu_m.lo_delta_wq,
                             gpu_m.lo_delta_wv, gpu_m.lo_delta_wa,
                             gpu_m.lo_delta_wo};
            size_t lens[] = {DR * D, DR * D, DR * D, H * D, D * DR};
            for (size_t s = 0; s < sizeof(names) / sizeof(names[0]); s++) {
                for (size_t l = 0; l < gpu_m.cfg.n_layers; l++) {
                    size_t off = gpu_m.off_layers + l * gpu_m.layer_stride + offs[s];
                    double e2 = 0.0, r2 = 0.0;
                    for (size_t i = 0; i < lens[s]; i++) {
                        double d = (double)cpu_m.params[off + i] -
                                   (double)gpu_m.params[off + i];
                        e2 += d * d;
                        r2 += (double)gpu_m.params[off + i] *
                              (double)gpu_m.params[off + i];
                    }
                    printf("[cuda-probe] %s seg l%zu %s rel=%.3e\n", tag, l,
                           names[s], r2 > 0.0 ? sqrt(e2 / r2) : 0.0);
                }
            }
        }
        CHECK(prel < max_param_rel,
                    "feature parameters diverge from CPU step");
    } else {
        CHECK(0, "feature device->host sync failed");
    }
    wubu_gpu_trainer_destroy(tr);
    free(cpu_grad0);
    free(gpu_grad0);
    wubu_free(&cpu_m);
    wubu_free(&gpu_m);
    free(tokens);
    return (g_probe_fail == before) ? 0 : -1;
}

/* Correctness gate for the batched training path (wubu_gpu_trainer_step_batch).
 * Identical CPU/GPU models consume the same B windows; the CPU reference
 * averages the window losses and accumulated gradients over the batch and
 * applies one optimizer update, which is exactly what the batched device step
 * must do. Without this, a batched kernel that skips windows, mixes them or
 * mis-scales gradients would still pass the rc/finite checks. */
static int run_batched_step_probe(const WuBuConfig *cfg_in, const char *tag,
                                  uint64_t seed, size_t B,
                                  double max_rel_loss, double max_rel_gnorm,
                                  double max_param_rel)
{
    const int before = g_probe_fail;
    WuBuConfig cfg = *cfg_in;
    WuBuModel cpu_m, gpu_m;
    memset(&cpu_m, 0, sizeof(cpu_m));
    memset(&gpu_m, 0, sizeof(gpu_m));
    if (wubu_init(&cpu_m, &cfg, seed) != 0 || wubu_init(&gpu_m, &cfg, seed) != 0) {
        fprintf(stderr, "[cuda-probe] %s batch model init failed\n", tag);
        g_probe_fail++;
        return -1;
    }
    const size_t T = (size_t)cfg.ctx_len;
    const size_t n = B * (T + 1u);
    uint8_t *tokens = (uint8_t *)malloc(n);
    if (!tokens) { g_probe_fail++; return -1; }
    for (size_t i = 0; i < n; i++)
        tokens[i] = (uint8_t)(32u + ((i * 41u + 13u) % 90u));

    const char *why = NULL;
    if (!wubu_gpu_trainer_supported(&gpu_m, &why)) {
        fprintf(stderr, "[cuda-probe] %s batch config unsupported: %s\n", tag,
                why ? why : "?");
        printf("CUDA_PROBE FAIL\n");
        g_probe_fail++;
        free(tokens);
        return -1;
    }
    if (!cpu_m.opt_m) cpu_m.opt_m = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!cpu_m.opt_v) cpu_m.opt_v = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!cpu_m.opt_muon) cpu_m.opt_muon = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_m) gpu_m.opt_m = (float *)calloc(gpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_v) gpu_m.opt_v = (float *)calloc(gpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_muon) gpu_m.opt_muon = (float *)calloc(gpu_m.n_params, sizeof(float));

    WuBuAdamWConfig ac = wubu_adamw_config_default();
    WuBuMuonConfig mc = wubu_muon_config_default(&cfg);
    const double lr = 1e-3;
    const int use_muon = (cfg.opt_type == (uint32_t)WUBU_OPT_MUON);

    double cpu_loss = 0.0, cpu_gnorm = 0.0;
    if (cpu_batch_reference_step(&cpu_m, tokens, B, T, lr, 1.0, &ac, &mc,
                                 use_muon, &cpu_loss, &cpu_gnorm) != 0) {
        fprintf(stderr, "[cuda-probe] %s CPU batch reference failed\n", tag);
        g_probe_fail++;
        free(tokens);
        return -1;
    }
    int create_rc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(&gpu_m, &create_rc);
    if (!tr) {
        fprintf(stderr, "[cuda-probe] %s batch trainer create failed (%d)\n",
                tag, create_rc);
        g_probe_fail++;
        free(tokens);
        return -1;
    }
    WuBuGpuModelStepResult res;
    memset(&res, 0, sizeof(res));
    int rc = wubu_gpu_trainer_step_batch(tr, tokens, B, T, lr, 1.0, &ac, &res);
    double rel_loss = 0.0, rel_gnorm = 0.0, prel = 0.0;
    bool synced = false;
    if (rc == 0) {
        rel_loss = fabs(res.loss_before - cpu_loss) /
                   (cpu_loss > 1.0 ? cpu_loss : 1.0);
        double gdenom = cpu_gnorm > 1.0 ? cpu_gnorm : 1.0;
        rel_gnorm = fabs(res.grad_norm - cpu_gnorm) / gdenom;
        synced = (wubu_gpu_trainer_sync(tr, &gpu_m) == 0);
        if (synced) {
            double perr2 = 0.0, pref2 = 0.0;
            for (size_t i = 0; i < gpu_m.n_params; i++) {
                double d = (double)cpu_m.params[i] - (double)gpu_m.params[i];
                perr2 += d * d;
                pref2 += (double)gpu_m.params[i] * (double)gpu_m.params[i];
            }
            prel = (pref2 > 0.0) ? sqrt(perr2 / pref2) : 0.0;
        }
    }
    printf("[cuda-probe] %s B=%zu loss_rel=%.3e gnorm_rel=%.3e "
           "param_rel_l2=%.3e\n", tag, B, rel_loss, rel_gnorm, prel);
    CHECK(rc == 0, "batched step failed");
    CHECK(isfinite(res.loss_before) && rel_loss < max_rel_loss,
          "batched loss diverges from CPU");
    CHECK(isfinite(res.grad_norm) && rel_gnorm < max_rel_gnorm,
          "batched gradient norm diverges from CPU");
    CHECK(res.finite, "batched step returned non-finite values");
    CHECK(synced, "batched device->host sync failed");
    CHECK(prel < max_param_rel, "batched parameters diverge from CPU");

    wubu_gpu_trainer_destroy(tr);
    wubu_free(&cpu_m);
    wubu_free(&gpu_m);
    free(tokens);
    return (g_probe_fail == before) ? 0 : -1;
}

/* Throughput on the real checkpoint named by WUBU_PROBE_CKPT. Optional
 * WUBU_PROBE_MIN_TOK_S turns the measurement into a gate. */
static void run_real_ckpt_bench(void)
{
    const char *path = getenv("WUBU_PROBE_CKPT");
    if (!path || !*path) return;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_load(&m, path) != 0) { CHECK(0, "bench checkpoint load failed"); return; }
    const size_t T = (size_t)m.cfg.ctx_len, B = 16u, n = B * (T + 1u);
    uint8_t *tok = (uint8_t *)malloc(n);
    if (!tok) { CHECK(0, "bench alloc failed"); wubu_free(&m); return; }
    const char *txt = "the quick brown fox jumps over the lazy dog and keeps running. ";
    for (size_t i = 0; i < n; i++) tok[i] = (uint8_t)txt[(i + i / 97u) % strlen(txt)];
    double bn2 = 0.0;
    double cpu_loss = wubu_seq_forward_backward(&m, tok, T, NULL, &bn2);
    int crc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(&m, &crc);
    if (!tr) { CHECK(0, "bench trainer create failed"); free(tok); wubu_free(&m); return; }
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    WuBuGpuModelStepResult res;
    memset(&res, 0, sizeof(res));
    CHECK(wubu_gpu_trainer_step(tr, tok, T, 1e-6, 1.0, &ac, &res) == 0, "bench parity step failed");
    double rel = fabs(res.loss_before - cpu_loss) / (cpu_loss > 1.0 ? cpu_loss : 1.0);
    printf("[cuda-probe] real-ckpt loss cpu=%.6f gpu=%.6f rel=%.3e\n", cpu_loss, res.loss_before, rel);
    CHECK(isfinite(rel) && rel < 5e-3, "real checkpoint loss diverges from CPU");

    /* Batched-path correctness on the real checkpoint: a fresh CPU copy of the
     * checkpoint consumes the first two windows, whose losses and gradients
     * must be averaged before one optimizer update. */
    {
        const size_t Bp = 2u;
        WuBuModel bcpu, bgpu;
        memset(&bcpu, 0, sizeof(bcpu));
        memset(&bgpu, 0, sizeof(bgpu));
        if (wubu_load(&bcpu, path) != 0 || wubu_load(&bgpu, path) != 0) {
            CHECK(0, "real-ckpt batched parity checkpoint reload failed");
        } else {
            if (!bcpu.opt_m) bcpu.opt_m = (float *)calloc(bcpu.n_params, sizeof(float));
            if (!bcpu.opt_v) bcpu.opt_v = (float *)calloc(bcpu.n_params, sizeof(float));
            if (!bcpu.opt_muon) bcpu.opt_muon = (float *)calloc(bcpu.n_params, sizeof(float));
            if (!bgpu.opt_m) bgpu.opt_m = (float *)calloc(bgpu.n_params, sizeof(float));
            if (!bgpu.opt_v) bgpu.opt_v = (float *)calloc(bgpu.n_params, sizeof(float));
            if (!bgpu.opt_muon) bgpu.opt_muon = (float *)calloc(bgpu.n_params, sizeof(float));
            WuBuMuonConfig bmc = wubu_muon_config_default(&bcpu.cfg);
            const int use_muon = (bcpu.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);
            double bcpu_loss = 0.0, bcpu_gnorm = 0.0;
            int brc = cpu_batch_reference_step(&bcpu, tok, Bp, T, 1e-6, 1.0,
                                               &ac, &bmc, use_muon,
                                               &bcpu_loss, &bcpu_gnorm);
            int bcrc = 0;
            WuBuGpuTrainer *btr = wubu_gpu_trainer_create(&bgpu, &bcrc);
            CHECK(brc == 0 && btr != NULL, "real-ckpt batched parity setup failed");
            if (brc == 0 && btr) {
                WuBuGpuModelStepResult bres;
                memset(&bres, 0, sizeof(bres));
                int rc = wubu_gpu_trainer_step_batch(btr, tok, Bp, T, 1e-6, 1.0,
                                                     &ac, &bres);
                double b_loss = 0.0, b_gnorm = 0.0, b_prel = 0.0;
                bool synced = false;
                if (rc == 0) {
                    b_loss = fabs(bres.loss_before - bcpu_loss) /
                             (bcpu_loss > 1.0 ? bcpu_loss : 1.0);
                    double gdenom = bcpu_gnorm > 1.0 ? bcpu_gnorm : 1.0;
                    b_gnorm = fabs(bres.grad_norm - bcpu_gnorm) / gdenom;
                    synced = (wubu_gpu_trainer_sync(btr, &bgpu) == 0);
                    if (synced) {
                        double perr2 = 0.0, pref2 = 0.0;
                        for (size_t i = 0; i < bgpu.n_params; i++) {
                            double d = (double)bcpu.params[i] - (double)bgpu.params[i];
                            perr2 += d * d;
                            pref2 += (double)bgpu.params[i] * (double)bgpu.params[i];
                        }
                        b_prel = (pref2 > 0.0) ? sqrt(perr2 / pref2) : 0.0;
                    }
                }
                printf("[cuda-probe] real-ckpt batch-parity B=%zu loss_rel=%.3e "
                       "gnorm_rel=%.3e param_rel_l2=%.3e\n",
                       Bp, b_loss, b_gnorm, b_prel);
                CHECK(rc == 0, "real-ckpt batched step failed");
                CHECK(isfinite(bres.loss_before) && b_loss < 5e-3,
                      "real-ckpt batched loss diverges from CPU");
                CHECK(isfinite(bres.grad_norm) && b_gnorm < 1e-2,
                      "real-ckpt batched gradient norm diverges from CPU");
                CHECK(synced, "real-ckpt batched device->host sync failed");
                CHECK(b_prel < 3e-2,
                      "real-ckpt batched parameters diverge from CPU");
                wubu_gpu_trainer_destroy(btr);
            }
            wubu_free(&bcpu);
            wubu_free(&bgpu);
        }
    }

    CHECK(wubu_gpu_trainer_step_batch(tr, tok, B, T, 1e-4, 1.0, &ac, &res) == 0, "bench warmup failed");
    double first = res.loss_before, t0 = probe_now(), el = 0.0;
    int steps = 0;
    while (steps < 200 && (steps < 3 || el < 20.0)) {
        if (wubu_gpu_trainer_step_batch(tr, tok, B, T, 1e-4, 1.0, &ac, &res) != 0 || !res.finite) {
            CHECK(0, "bench step failed"); break;
        }
        steps++;
        el = probe_now() - t0;
    }
    double tps = el > 0.0 ? (double)steps * (double)(B * T) / el : 0.0;
    printf("[cuda-probe] real-ckpt batch=%zu steps=%d tok_s=%.1f loss=%.4f->%.4f\n", B, steps, tps, first, res.loss_before);
    const char *mn = getenv("WUBU_PROBE_MIN_TOK_S");
    if (mn && *mn) CHECK(tps >= atof(mn), "real checkpoint throughput below target");
    wubu_gpu_trainer_destroy(tr);
    free(tok);
    wubu_free(&m);
}

/* Small matched configuration shared by the per-feature parity ablations:
 * 2 layers, d=32, 4 heads, ff=64, ctx=32. Every feature is off unless the
 * case turns it on, so an ablation isolates exactly one feature's arithmetic
 * and optimizer coverage. */
static WuBuConfig probe_base_cfg(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 32u;
    cfg.attn_c_min = 1e-3f;
    cfg.attn_c_max = 4.0f;
    cfg.attn_tangent_beta = 0.25f;
    cfg.attn_nest_decay = 0.5f;
    cfg.muon_lr = 0.02f;
    cfg.muon_beta = 0.95f;
    cfg.ns_steps = 5u;
    cfg.ns_a = 3.4445f;
    cfg.ns_b = -4.7750f;
    cfg.ns_c = 2.0315f;
    return cfg;
}

typedef struct {
    const char *tag;
    unsigned ffn_act;
    unsigned ffn_topk;
    unsigned attn_window;
    unsigned delta_rank;    /* 0 keeps DeltaNet memory off */
    int softcap_zl;
    int use_muon;
    unsigned product_head_split;
    float attn_nest_decay;
    double max_rel_loss;
    double max_rel_gnorm;
    double max_param_rel;
    float product_euc_curv;
} ProbeFeatureCase;

/* Per-feature GPU/CPU parity ablations: baseline, then one feature at a time,
 * then the combined live-checkpoint feature set. */
static int run_feature_parity_suite(int n_steps)
{
    const ProbeFeatureCase cases[] = {
        { "feature-base",   0u, 0u, 0u, 0u, 0, 0, 0u, 0.5f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-geglu",  2u, 0u, 0u, 0u, 0, 0, 0u, 0.5f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-topk",   0u, 8u, 0u, 0u, 0, 0, 0u, 0.5f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-attn",   0u, 0u, 8u, 0u, 0, 0, 0u, 0.5f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-attn-nonest", 0u, 0u, 8u, 0u, 0, 0, 0u, 0.0f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-delta",  0u, 0u, 0u, 8u, 0, 0, 0u, 0.5f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-muon",   0u, 0u, 0u, 0u, 0, 1, 0u, 0.5f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-product-split", 0u, 0u, 0u, 0u, 0, 0, 2u, 0.5f, 5e-6, 5e-5, 5e-5, 1e-9f },
        { "feature-split-euc-curv", 0u, 0u, 0u, 0u, 0, 0, 4u, 0.5f, 5e-6, 5e-5, 5e-5, 0.25f },
        { "feature-split-mixed-euc", 0u, 0u, 0u, 0u, 0, 0, 2u, 0.5f, 5e-6, 5e-5, 5e-5, 0.05f },
        { "live-features",  2u, 8u, 8u, 8u, 1, 1, 0u, 0.5f, 5e-5, 1e-4, 1e-4, 1e-9f },
    };
    int rc = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const ProbeFeatureCase *c = &cases[i];
        WuBuConfig cfg = probe_base_cfg();
        cfg.ffn_act = c->ffn_act;
        cfg.ffn_topk = c->ffn_topk;
        cfg.attn_window = c->attn_window;
        cfg.attn_nest_decay = c->attn_nest_decay;
        cfg.delta_mem = c->delta_rank > 0u ? 1u : 0u;
        cfg.delta_rank = c->delta_rank;
        if (c->softcap_zl) {
            cfg.logit_softcap = 30.0f;
            cfg.z_loss = 1e-4f;
        }
        cfg.opt_type = c->use_muon ? (uint32_t)WUBU_OPT_MUON
                                   : (uint32_t)WUBU_OPT_ADAMW;
        cfg.product_head_split = c->product_head_split;
        cfg.product_euc_curv = c->product_euc_curv;
        if (run_live_config_probe(&cfg, c->tag, 20261231ULL + i, n_steps,
                                  c->max_rel_loss, c->max_rel_gnorm,
                                  c->max_param_rel) != 0)
            rc = -1;
    }
    {
        WuBuConfig cfg = probe_base_cfg();
        cfg.d_ff = 128u;
        cfg.curv_moe_experts = 4u;
        cfg.curv_moe_topk = 2u;
        cfg.curv_moe_balance = 0.01f;
        cfg.curv_moe_temp = 1.0f;
        cfg.curv_moe_curv_init = 0.1f;
        if (run_live_config_probe(&cfg, "feature-curv-moe", 20261240ULL,
                                  n_steps, 2e-4, 5e-4, 5e-4) != 0)
            rc = -1;
    }
    {
        WuBuConfig cfg = probe_base_cfg();
        cfg.d_ff = 128u;
        cfg.curv_moe_experts = 4u;
        cfg.curv_moe_topk = 2u;
        cfg.curv_moe_euclid = 1u;
        cfg.curv_moe_balance = 0.01f;
        cfg.curv_moe_temp = 1.0f;
        cfg.curv_moe_curv_init = 0.1f;
        if (run_live_config_probe(&cfg, "feature-curv-moe-euclid", 20261241ULL,
                                  n_steps, 2e-4, 5e-4, 5e-4) != 0)
            rc = -1;
    }
    return rc;
}

/* Exact geometry and flags of the live Hermes checkpoint (mine.wubu):
 * d128 4L 16H ff256 ctx128, ball attention window 16 + nest, DeltaNet memory
 * at the default rank d_model/n_heads, GeGLU, Muon, z-loss 1e-4, softcap 30. */
static int run_live_checkpoint_probe(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_BASE);
    cfg.attn_window = 16u;
    cfg.attn_c_min = 1e-3f;
    cfg.attn_c_max = 4.0f;
    cfg.attn_tangent_beta = 0.25f;
    cfg.attn_nest_decay = 0.5f;
    cfg.delta_mem = 1u;
    cfg.delta_rank = 0u;       /* auto: d_model / n_heads, as in mine.wubu */
    cfg.ffn_act = 2u;          /* GeGLU */
    cfg.logit_softcap = 30.0f;
    cfg.z_loss = 1e-4f;
    cfg.opt_type = (uint32_t)WUBU_OPT_MUON;
    cfg.muon_curv = 1.0f / 1024.0f;
    cfg.muon_lr = 0.02f;
    cfg.muon_beta = 0.95f;
    cfg.ns_steps = 5u;
    cfg.ns_a = 3.4445f;
    cfg.ns_b = -4.7750f;
    cfg.ns_c = 2.0315f;
    return run_live_config_probe(&cfg, "live-checkpoint", 20261232ULL,
                                 2, 5e-4, 1e-3, 1e-3);
}

int main(void)
{
    const char *scale_env = getenv("WUBU_PROBE_SCALE");
    const char *steps_env = getenv("WUBU_PROBE_STEPS");
    int scale = scale_env ? atoi(scale_env) : (int)WUBU_SCALE_BASE;
    int n_steps = steps_env ? atoi(steps_env) : 3;
    if (n_steps < 2) n_steps = 2;
    const uint64_t seed = 20261230ULL;

    WuBuGpuDeviceInfo info;
    memset(&info, 0, sizeof(info));
    int sel = wubu_gpu_select_backend("cuda", 0, &info);
    if (sel != 0 || info.kind != WUBU_GPU_CUDA) {
        const char *req = getenv("WUBU_PROBE_REQUIRE_CUDA");
        fprintf(stderr, "[cuda-probe] CUDA backend unavailable (%d)\n", sel);
        if (req && req[0] && strcmp(req, "0") != 0) {
            printf("CUDA_PROBE FAIL\n");
            return 1;
        }
        printf("CUDA_PROBE SKIP (device-gated)\n");
        return 0;
    }
    printf("[cuda-probe] device=%s compute=%d.%d mem=%.2fGiB\n",
           info.name, info.compute_major, info.compute_minor,
           (double)info.global_mem_bytes / (1024.0 * 1024.0 * 1024.0));

    WuBuConfig cfg = wubu_preset((WuBuScalePreset)scale);
    WuBuModel cpu_m, gpu_m;
    memset(&cpu_m, 0, sizeof(cpu_m));
    memset(&gpu_m, 0, sizeof(gpu_m));
    if (wubu_init(&cpu_m, &cfg, seed) != 0 || wubu_init(&gpu_m, &cfg, seed) != 0) {
        fprintf(stderr, "[cuda-probe] model init failed\n");
        printf("CUDA_PROBE FAIL\n");
        return 1;
    }
    if (!cpu_m.opt_m) cpu_m.opt_m = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!cpu_m.opt_v) cpu_m.opt_v = (float *)calloc(cpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_m) gpu_m.opt_m = (float *)calloc(gpu_m.n_params, sizeof(float));
    if (!gpu_m.opt_v) gpu_m.opt_v = (float *)calloc(gpu_m.n_params, sizeof(float));

    const size_t T = (size_t)cfg.ctx_len;
    uint8_t *tokens = (uint8_t *)malloc(T + 1u);
    if (!tokens) return 1;
    for (size_t i = 0; i < T + 1u; i++)
        tokens[i] = (uint8_t)(32u + ((i * 37u + 11u) % 90u));

    const char *why = NULL;
    if (!wubu_gpu_trainer_supported(&gpu_m, &why)) {
        fprintf(stderr, "[cuda-probe] config unsupported: %s\n", why ? why : "?");
        printf("CUDA_PROBE FAIL\n");
        return 1;
    }
    int create_rc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(&gpu_m, &create_rc);
    if (!tr) {
        fprintf(stderr, "[cuda-probe] trainer create failed (%d)\n", create_rc);
        printf("CUDA_PROBE FAIL\n");
        return 1;
    }

    const double lr = 1e-3;
    const double grad_clip = 1.0;
    WuBuAdamWConfig ac = wubu_adamw_config_default();

    /* CPU reference run */
    WuBuGpuModelStepResult cpu_res[8], gpu_res[8];
    double cpu_t0 = probe_now();
    for (int s = 0; s < n_steps && s < 8; s++) {
        if (cpu_train_step(&cpu_m, tokens, T, lr, grad_clip, &ac, &cpu_res[s]) != 0) {
            fprintf(stderr, "[cuda-probe] CPU step %d failed\n", s);
            g_probe_fail++;
            break;
        }
    }
    double cpu_elapsed = probe_now() - cpu_t0;

    /* CUDA run */
    double gpu_t0 = probe_now();
    for (int s = 0; s < n_steps && s < 8; s++) {
        int rc = wubu_gpu_trainer_step(tr, tokens, T, lr, grad_clip, &ac, &gpu_res[s]);
        if (rc != 0) {
            fprintf(stderr, "[cuda-probe] CUDA step %d failed rc=%d\n", s, rc);
            g_probe_fail++;
            break;
        }
    }
    double gpu_elapsed = probe_now() - gpu_t0;

    WuBuGpuTrainStats st;
    memset(&st, 0, sizeof(st));
    wubu_gpu_trainer_stats(tr, &st);
    CHECK(st.on_device, "trainer did not record on-device execution");
    CHECK(st.steps == (size_t)n_steps, "trainer step count mismatch");
    CHECK(st.device_bytes > 0, "no device residency reported");
    unsigned long long init_h2d = 3ull * gpu_m.n_params * sizeof(float);
    CHECK(st.h2d_bytes <= init_h2d + (unsigned long long)n_steps * (T + 1u) + 64ull,
                "per-step host->device traffic exceeds token window");
    CHECK(st.d2h_bytes <= (unsigned long long)n_steps * 4096ull + 64ull,
                "per-step device->host traffic exceeds scalar budget");

    /* Loss parity */
    for (int s = 0; s < n_steps && s < 8; s++) {
        double ref = cpu_res[s].loss_before > 1.0 ? cpu_res[s].loss_before : 1.0;
        double rel = fabs(cpu_res[s].loss_before - gpu_res[s].loss_before) / ref;
        printf("[cuda-probe] step=%d cpu_before=%.6f gpu_before=%.6f rel=%.3e\n",
               s, cpu_res[s].loss_before, gpu_res[s].loss_before, rel);
        CHECK(rel < 5e-3, "loss_before diverges from CPU");
        CHECK(isfinite(gpu_res[s].loss_before) &&
                    isfinite(gpu_res[s].loss_after) &&
                    isfinite(gpu_res[s].grad_norm) &&
                    isfinite(gpu_res[s].max_bn2),
                    "CUDA step returned non-finite scalars");
        CHECK(gpu_res[s].finite, "CUDA parameter scan found non-finite values");
        CHECK(gpu_res[s].decreased, "CUDA step did not decrease loss");
    }
    double tail_cpu = cpu_res[n_steps - 1].loss_after;
    double tail_gpu = gpu_res[n_steps - 1].loss_after;
    double tail_rel = fabs(tail_cpu - tail_gpu) / (tail_cpu > 1.0 ? tail_cpu : 1.0);
    printf("[cuda-probe] after %d steps cpu_loss=%.6f gpu_loss=%.6f rel=%.3e\n",
           n_steps, tail_cpu, tail_gpu, tail_rel);
    CHECK(tail_rel < 1e-2, "final loss diverges from CPU");

    /* Sync the device-trained weights before comparing parameters. */
    CHECK(wubu_gpu_trainer_sync(tr, &gpu_m) == 0, "device->host sync failed");

    /* Parameter parity */
    int gpu_params_finite = 1;
    double perr2 = 0.0, pref2 = 0.0;
    for (size_t i = 0; i < gpu_m.n_params; i++) {
        if (!isfinite(gpu_m.params[i])) gpu_params_finite = 0;
        double d = (double)cpu_m.params[i] - (double)gpu_m.params[i];
        perr2 += d * d;
        pref2 += (double)gpu_m.params[i] * (double)gpu_m.params[i];
    }
    double prel = (pref2 > 0.0) ? sqrt(perr2 / pref2) : 0.0;
    printf("[cuda-probe] param_rel_l2=%.3e\n", prel);
    CHECK(gpu_params_finite, "synced GPU parameters contain non-finite values");
    CHECK(prel < 2e-2, "parameters diverge from CPU trainer");

    /* Sync + checkpoint interchangeability */
    wubu_gpu_trainer_destroy(tr);

    const char *ckpt = "/tmp/wubu_cuda_probe.wubu";
    remove(ckpt);
    CHECK(wubu_save(&gpu_m, ckpt, true) == 0, "checkpoint save failed");
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(wubu_load(&loaded, ckpt) == 0, "CPU wubu_load rejected CUDA checkpoint");
    CHECK(loaded.step == gpu_m.step, "reloaded step mismatch");
    CHECK(loaded.tokens_seen == gpu_m.tokens_seen, "reloaded tokens_seen mismatch");
    double max_diff = 0.0;
    if (loaded.n_params == gpu_m.n_params) {
        for (size_t i = 0; i < loaded.n_params; i++) {
            double d = fabs((double)loaded.params[i] - (double)gpu_m.params[i]);
            if (d > max_diff) max_diff = d;
        }
    }
    printf("[cuda-probe] checkpoint_load max_param_diff=%.3e\n", max_diff);
    CHECK(loaded.n_params == gpu_m.n_params, "reloaded parameter count mismatch");
    CHECK(max_diff <= 1e-6, "reloaded parameters differ from saved model");
    if (loaded.n_params == gpu_m.n_params) {
        double bn2 = 0.0;
        double reload_loss = wubu_seq_forward_backward(&loaded, tokens, T, NULL, &bn2);
        double rel = fabs(reload_loss - tail_gpu) / (tail_gpu > 1.0 ? tail_gpu : 1.0);
        printf("[cuda-probe] cpu_forward(reloaded)=%.6f rel_to_gpu=%.3e\n",
               reload_loss, rel);
        CHECK(isfinite(reload_loss) && rel < 1e-3,
                    "CPU eval of CUDA checkpoint disagrees with GPU loss");
    }
    wubu_free(&loaded);

    /* Tokens/s gate */
    double cpu_tps = (double)(n_steps * T) / (cpu_elapsed > 1e-9 ? cpu_elapsed : 1e-9);
    double gpu_tps = (double)(n_steps * T) / (gpu_elapsed > 1e-9 ? gpu_elapsed : 1e-9);
    printf("[cuda-probe] cpu_tok_s=%.1f gpu_tok_s=%.1f speedup=%.2fx\n",
           cpu_tps, gpu_tps, gpu_tps / cpu_tps);
    CHECK(gpu_tps > cpu_tps, "CUDA training did not beat CPU tokens/s");

    wubu_free(&cpu_m);
    wubu_free(&gpu_m);
    free(tokens);
    remove(ckpt);

    if (run_feature_parity_suite(3) != 0) g_probe_fail++;
    if (run_live_checkpoint_probe() != 0) g_probe_fail++;
    {
        WuBuConfig bcfg = probe_base_cfg();
        bcfg.ffn_act = 2u;
        bcfg.ffn_topk = 8u;
        bcfg.attn_window = 8u;
        bcfg.delta_mem = 1u;
        bcfg.delta_rank = 8u;
        bcfg.logit_softcap = 30.0f;
        bcfg.z_loss = 1e-4f;
        bcfg.opt_type = (uint32_t)WUBU_OPT_MUON;
        if (run_batched_step_probe(&bcfg, "batched-step", 20261233ULL, 4u,
                                   5e-3, 1e-2, 3e-2) != 0)
            g_probe_fail++;
    }
    run_real_ckpt_bench();

    if (g_probe_fail == 0) {
        printf("CUDA_PROBE PASS\n");
        return 0;
    }
    printf("CUDA_PROBE FAIL\n");
    return 1;
}
