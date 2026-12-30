/*
 * wubu_gpu_train_loop.c -- CLI training loop driven by the device-resident
 * CUDA trainer.
 *
 * Each training step runs embedding -> Ball-SSM layer forward -> LM head ->
 * cross-entropy -> backward -> decoupled AdamW entirely on the GPU with the
 * parameters, AdamW moments, gradients and activations resident in device
 * memory. Only the token window is staged host->device per step and the
 * loss/grad scalars return device->host. When the run ends (or a checkpoint is
 * written) wubu_gpu_trainer_sync() copies the updated parameters/moments back
 * so the regular wubu_save() produces a checkpoint indistinguishable from the
 * CPU trainer's.
 */
#include "wubu_gpu_backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_wubu_gpu_training_requested = 0;

void wubu_gpu_set_training_requested(int on)
{
    g_wubu_gpu_training_requested = on ? 1 : 0;
}

int wubu_gpu_training_requested(void)
{
    return g_wubu_gpu_training_requested;
}

static double gpu_train_now_sec(void)
{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double gpu_train_lr(const WuBuTrainConfig *tcfg, int step)
{
    const double pi = 3.14159265358979323846;
    double lr_max = (tcfg->lr_max > 0.0) ? tcfg->lr_max : 1e-3;
    double lr_min = (tcfg->lr_min >= 0.0) ? tcfg->lr_min : lr_max * 0.05;
    int warmup = (tcfg->warmup_steps > 0) ? tcfg->warmup_steps : 0;
    if (warmup > 0 && step < warmup)
        return lr_max * ((double)(step + 1) / (double)warmup);
    int steps = (tcfg->steps > 0) ? tcfg->steps : 1;
    int decay = steps - warmup;
    if (decay <= 1) return lr_max;
    double progress = (double)(step - warmup) / (double)(decay - 1);
    if (progress < 0.0) progress = 0.0;
    if (progress > 1.0) progress = 1.0;
    double cosine = 0.5 * (1.0 + cos(pi * progress));
    return lr_min + (lr_max - lr_min) * cosine;
}

static uint64_t gpu_train_rng_next(uint64_t *state)
{
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state;
}

static void gpu_train_fill_stats(WuBuTrainStats *out_stats, const WuBuTrainConfig *tcfg,
                                 size_t ring_bytes, uint64_t run_steps, uint64_t run_tokens,
                                 uint64_t stream_bytes, double elapsed, double last_loss,
                                 double last_gnorm, double max_bn2, double val_loss,
                                 double val_bpc, const WuBuModel *m)
{
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->steps_done = run_steps;
    out_stats->total_tokens = run_tokens;
    out_stats->stream_bytes_read = stream_bytes;
    out_stats->ring_budget_bytes = ring_bytes;
    out_stats->elapsed_sec = elapsed;
    out_stats->tok_per_sec = (elapsed > 1e-6) ? ((double)run_tokens / elapsed) : 0.0;
    out_stats->final_train_loss = last_loss;
    out_stats->best_val_loss = val_loss;
    out_stats->best_val_bpc = val_bpc;
    out_stats->best_val_ppl = (val_loss < 40.0) ? exp(val_loss) : exp(40.0);
    out_stats->final_val_loss = val_loss;
    out_stats->final_val_bpc = val_bpc;
    out_stats->final_val_ppl = out_stats->best_val_ppl;
    out_stats->max_ball_norm2 = max_bn2;
    out_stats->last_grad_norm = last_gnorm;
    if (m) {
        for (uint32_t l = 0; l < m->cfg.n_layers && l < WUBU_MODEL_MAX_LAYERS; l++)
            out_stats->curvatures[l] = 0.0;
    }
    (void)tcfg;
}

static int gpu_train_eval(const WuBuModel *m, const uint8_t *val_data, size_t val_len,
                          double *out_loss, double *out_bpc)
{
    if (out_loss) *out_loss = 0.0;
    if (out_bpc) *out_bpc = 0.0;
    if (!m || !val_data || val_len < (size_t)m->cfg.ctx_len + 1u || val_len < 8u) return -1;
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes(m, val_data, val_len, 4, &ev) != 0) return -1;
    if (out_loss) *out_loss = ev.loss;
    if (out_bpc) *out_bpc = ev.bpc;
    return 0;
}

static void gpu_train_report(const char *tag, const WuBuGpuTrainStats *st,
                             const WuBuModel *m, double tok_per_sec,
                             double val_bpc, double last_loss)
{
    fprintf(stdout,
            "[WuBu GPU TRAIN] backend=cuda on_device=%s steps=%zu tokens=%zu "
            "tok/s=%.2f loss=%.6f val_bpc=%.4f device_bytes=%zu h2d=%llu d2h=%llu\n",
            (st && st->on_device) ? "yes" : "no",
            st ? st->steps : 0, st ? st->tokens : 0, tok_per_sec, last_loss,
            val_bpc, st ? st->device_bytes : 0,
            st ? st->h2d_bytes : 0ULL, st ? st->d2h_bytes : 0ULL);
    (void)m; (void)tag;
    fflush(stdout);
}

int wubu_gpu_train_buffer(WuBuModel *m, const uint8_t *train_data, size_t train_len,
                          const uint8_t *val_data, size_t val_len,
                          const WuBuTrainConfig *tcfg, WuBuTrainStats *out_stats)
{
    if (!m || !train_data || !tcfg) return -1;
    const char *why = NULL;
    if (!wubu_gpu_trainer_supported(m, &why)) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: cannot train on device: %s\n",
                why ? why : "unsupported configuration");
        return -3;
    }
    const size_t T = (size_t)m->cfg.ctx_len;
    if (T < 2u || train_len < T + 1u) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: training data shorter than context\n");
        return -1;
    }
    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) return -1;

    int create_rc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(m, &create_rc);
    if (!tr) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device trainer create failed (%d)\n", create_rc);
        return create_rc ? create_rc : -1;
    }

    const double t0 = gpu_train_now_sec();
    uint64_t rng = tcfg->seed ? tcfg->seed : 0x5EED5EEDULL;
    uint64_t run_steps = 0, run_tokens = 0;
    double last_loss = 0.0, last_gnorm = 0.0, max_bn2 = 0.0;
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    int steps = (tcfg->steps > 0) ? tcfg->steps : 1;
    int rc = 0;

    for (int s = 0; s < steps; s++) {
        if (tcfg->max_seconds > 0.0 && (gpu_train_now_sec() - t0) >= tcfg->max_seconds) break;
        size_t span = train_len - (T + 1u);
        size_t off = span ? (size_t)(gpu_train_rng_next(&rng) % (uint64_t)span) : 0u;
        double lr = gpu_train_lr(tcfg, s);
        WuBuGpuModelStepResult res;
        int src = wubu_gpu_trainer_step(tr, train_data + off, T, lr,
                                        tcfg->grad_clip, &ac, &res);
        if (src != 0) {
            fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device step failed (rc=%d) at step %d\n",
                    src, s);
            rc = src;
            break;
        }
        last_loss = res.loss_after;
        last_gnorm = res.grad_norm;
        if (res.max_bn2 > max_bn2) max_bn2 = res.max_bn2;
        run_steps += 1u;
        run_tokens += T;
    }

    if (rc == 0 && wubu_gpu_trainer_sync(tr, m) != 0) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device->host parameter sync failed\n");
        rc = -1;
    }

    double val_loss = last_loss, val_bpc = last_loss / 0.69314718055994530942;
    if (rc == 0 && val_data) {
        double vl = 0.0, vb = 0.0;
        if (gpu_train_eval(m, val_data, val_len, &vl, &vb) == 0) {
            val_loss = vl;
            val_bpc = vb;
        }
    }
    if (rc == 0 && tcfg->save_path) {
        if (wubu_save(m, tcfg->save_path, tcfg->save_opt_state) != 0) {
            fprintf(stderr, "[WuBu GPU TRAIN] ERROR: failed to save %s\n", tcfg->save_path);
            rc = -1;
        }
    }

    double elapsed = gpu_train_now_sec() - t0;
    WuBuGpuTrainStats st;
    memset(&st, 0, sizeof(st));
    wubu_gpu_trainer_stats(tr, &st);
    double tok_s = (elapsed > 1e-6) ? ((double)run_tokens / elapsed) : 0.0;
    gpu_train_report("buffer", &st, m, tok_s, val_bpc, last_loss);
    gpu_train_fill_stats(out_stats, tcfg, train_len, run_steps, run_tokens,
                         (uint64_t)train_len, elapsed, last_loss, last_gnorm,
                         max_bn2, val_loss, val_bpc, m);
    wubu_gpu_trainer_destroy(tr);
    return rc;
}

int wubu_gpu_train_stream(WuBuModel *m, FILE *stream_in, size_t ring_bytes,
                          const uint8_t *val_data, size_t val_len,
                          const WuBuTrainConfig *tcfg, WuBuTrainStats *out_stats)
{
    if (!m || !stream_in || !tcfg) return -1;
    const char *why = NULL;
    if (!wubu_gpu_trainer_supported(m, &why)) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: cannot train on device: %s\n",
                why ? why : "unsupported configuration");
        return -3;
    }
    const size_t T = (size_t)m->cfg.ctx_len;
    if (T < 2u) return -1;
    size_t min_ring = T * 4u + 1024u;
    if (ring_bytes < min_ring) ring_bytes = min_ring;
    uint8_t *ring = (uint8_t *)malloc(ring_bytes);
    if (!ring) return -1;
    size_t fill = fread(ring, 1, ring_bytes, stream_in);
    if (fill < T + 1u) {
        free(ring);
        return -1;
    }
    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) { free(ring); return -1; }

    int create_rc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(m, &create_rc);
    if (!tr) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device trainer create failed (%d)\n", create_rc);
        free(ring);
        return create_rc ? create_rc : -1;
    }

    const double t0 = gpu_train_now_sec();
    uint64_t rng = tcfg->seed ? tcfg->seed : 0x5EED5EEDULL;
    uint64_t run_steps = 0, run_tokens = 0;
    uint64_t stream_bytes = (uint64_t)fill;
    double last_loss = 0.0, last_gnorm = 0.0, max_bn2 = 0.0;
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    int steps = (tcfg->steps > 0) ? tcfg->steps : 1;
    int rc = 0;
    uint8_t *tokens = (uint8_t *)malloc(T + 1u);
    if (!tokens) { wubu_gpu_trainer_destroy(tr); free(ring); return -1; }

    for (int s = 0; s < steps; s++) {
        if (tcfg->max_seconds > 0.0 && (gpu_train_now_sec() - t0) >= tcfg->max_seconds) break;
        size_t span = fill - (T + 1u);
        size_t off = span ? (size_t)(gpu_train_rng_next(&rng) % (uint64_t)span) : 0u;
        memcpy(tokens, ring + off, T + 1u);
        double lr = gpu_train_lr(tcfg, s);
        WuBuGpuModelStepResult res;
        int src = wubu_gpu_trainer_step(tr, tokens, T, lr, tcfg->grad_clip, &ac, &res);
        if (src != 0) {
            fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device step failed (rc=%d) at step %d\n",
                    src, s);
            rc = src;
            break;
        }
        last_loss = res.loss_after;
        last_gnorm = res.grad_norm;
        if (res.max_bn2 > max_bn2) max_bn2 = res.max_bn2;
        run_steps += 1u;
        run_tokens += T;
    }
    free(tokens);

    if (rc == 0 && wubu_gpu_trainer_sync(tr, m) != 0) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device->host parameter sync failed\n");
        rc = -1;
    }
    double val_loss = last_loss, val_bpc = last_loss / 0.69314718055994530942;
    if (rc == 0 && val_data) {
        double vl = 0.0, vb = 0.0;
        if (gpu_train_eval(m, val_data, val_len, &vl, &vb) == 0) {
            val_loss = vl;
            val_bpc = vb;
        }
    }
    if (rc == 0 && tcfg->save_path) {
        if (wubu_save(m, tcfg->save_path, tcfg->save_opt_state) != 0) {
            fprintf(stderr, "[WuBu GPU TRAIN] ERROR: failed to save %s\n", tcfg->save_path);
            rc = -1;
        }
    }
    double elapsed = gpu_train_now_sec() - t0;
    WuBuGpuTrainStats st;
    memset(&st, 0, sizeof(st));
    wubu_gpu_trainer_stats(tr, &st);
    double tok_s = (elapsed > 1e-6) ? ((double)run_tokens / elapsed) : 0.0;
    gpu_train_report("stream", &st, m, tok_s, val_bpc, last_loss);
    gpu_train_fill_stats(out_stats, tcfg, ring_bytes, run_steps, run_tokens,
                         stream_bytes, elapsed, last_loss, last_gnorm, max_bn2,
                         val_loss, val_bpc, m);
    wubu_gpu_trainer_destroy(tr);
    free(ring);
    return rc;
}
