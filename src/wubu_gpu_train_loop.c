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
#include "wubu_gpu_train_loop.h"
#include "wubu_gpu_backend.h"
#include "wubu_geo_audit.h"
#include "wubu_kvfs.h"
#include "wubu_opt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int wubu_ctx_schedule_parse(const char *schedule, size_t train_len,
                            uint32_t *stages, size_t cap, size_t *out_n)
{
    if (!out_n || (!stages && cap > 0u)) return -1;
    *out_n = 0u;
    if (!schedule || schedule[0] == '\0') return 0;
    const char *p = schedule;
    size_t n = 0u;
    while (*p) {
        if (n >= cap) return -1;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p || v < 2u || v > (unsigned long)WUBU_KVFS_MAX_CTX_LIMIT) {
            return -1;
        }
        if (train_len <= (size_t)v + 1u) return -1;
        stages[n++] = (uint32_t)v;
        if (*end == '\0') break;
        if (*end != ',') return -1;
        p = end + 1;
    }
    if (n == 0u) return -1;
    *out_n = n;
    return 0;
}

size_t wubu_ctx_schedule_stage(size_t n_stages, uint64_t global_step,
                               uint64_t total_steps)
{
    if (n_stages == 0u) return 0u;
    if (total_steps == 0u) return n_stages - 1u;
    uint64_t stage = (global_step * (uint64_t)n_stages) / total_steps;
    if (stage >= (uint64_t)n_stages) stage = (uint64_t)n_stages - 1u;
    return (size_t)stage;
}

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
    if (tcfg->lr_schedule == WUBU_LR_ONE_MINUS_SQRT) {
        return wubu_lr_one_minus_sqrt(step, tcfg->steps, tcfg->warmup_frac,
                                      tcfg->decay_frac, tcfg->lr_max,
                                      tcfg->min_lr_ratio, tcfg->anneal_only);
    }
    if (tcfg->lr_schedule == WUBU_LR_WSD || tcfg->anneal_only) {
        return wubu_lr_wsd(step, tcfg->steps, tcfg->warmup_frac,
                           tcfg->decay_frac, tcfg->lr_max,
                           tcfg->min_lr_ratio, tcfg->anneal_only);
    }
    return wubu_lr_warmup_cosine(step, tcfg->warmup_steps, tcfg->steps,
                                 tcfg->lr_max, tcfg->lr_min);
}

static int gpu_train_window_count(const WuBuTrainConfig *tcfg, size_t *out)
{
    if (!tcfg || !out) return -1;
    int batch = (tcfg->batch_size > 0) ? tcfg->batch_size : 1;
    int accum = (tcfg->accum_steps > 1) ? tcfg->accum_steps
                                       : ((tcfg->grad_accum > 1) ? tcfg->grad_accum : 1);
    if (batch < 1 || accum < 1) return -1;
    if ((size_t)batch > SIZE_MAX / (size_t)accum) return -1;
    *out = (size_t)batch * (size_t)accum;
    return 0;
}

static WuBuAdamWConfig gpu_train_adamw_config(const WuBuTrainConfig *tcfg)
{
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    ac.weight_decay = (tcfg && tcfg->weight_decay > 0.0) ? tcfg->weight_decay : 0.0;
    return ac;
}

/* Hand a resumed checkpoint's optimizer over to AdamW when it uses an
 * optimizer the device trainer cannot run (Riemannian-Muon / MP-2S; plain
 * Muon runs natively on the device). wubu_model_convert_optimizer resets the
 * incompatible momentum buffers so the handoff is deterministic. */
static void gpu_train_handoff_optimizer(WuBuModel *m, WuBuTrainConfig *tcfg)
{
    if (!m) return;
    const uint32_t opt = m->cfg.opt_type;
    if (opt == (uint32_t)WUBU_OPT_ADAMW || opt == (uint32_t)WUBU_OPT_MUON ||
        opt == (uint32_t)WUBU_OPT_MP2S) return;
    if (wubu_model_convert_optimizer(m, WUBU_OPT_ADAMW) == 0) {
        fprintf(stderr,
                "[WuBu GPU TRAIN] optimizer handoff: opt_type=%u -> AdamW "
                "(device trainer cannot run this optimizer; momentum buffers reset)\n",
                (unsigned)opt);
        if (tcfg && (uint32_t)tcfg->opt_type == opt)
            tcfg->opt_type = WUBU_OPT_ADAMW;
    }
}

static int gpu_train_validate_config(WuBuModel *m, const WuBuTrainConfig *tcfg,
                                     size_t *out_windows)
{
    if (!m || !tcfg || !out_windows) return -1;
    /* The device trainer implements decoupled AdamW and Muon. Checkpoints
     * trained with other optimizers are handed over to AdamW before this
     * check (gpu_train_handoff_optimizer). */
    const uint32_t model_opt = m->cfg.opt_type;
    if (model_opt != (uint32_t)WUBU_OPT_ADAMW &&
        model_opt != (uint32_t)WUBU_OPT_MUON &&
        model_opt != (uint32_t)WUBU_OPT_MP2S) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device trainer supports AdamW/Muon only\n");
        return -3;
    }
    if ((uint32_t)tcfg->opt_type != model_opt) {
        fprintf(stderr,
                "[WuBu GPU TRAIN] ERROR: requested optimizer (%u) does not match "
                "model optimizer (%u)\n",
                (unsigned)tcfg->opt_type, (unsigned)model_opt);
        return -3;
    }
    if (tcfg->muon_mom_warmup > 0 || tcfg->muon_rms_match ||
        tcfg->muon_polar_express || tcfg->cautious_opt || tcfg->normuon ||
        tcfg->muon_gram_ns || tcfg->muon_soft_alpha > 0.0 ||
        tcfg->muon_aspect_scale || tcfg->muon_io_clip > 0.0) {
        fprintf(stderr,
                "[WuBu GPU TRAIN] ERROR: requested Muon variant is not wired to the CUDA trainer\n");
        return -3;
    }
    if (tcfg->stoch_loops || tcfg->ema_decay > 0.0 || tcfg->async_step ||
        tcfg->sphere_layers || tcfg->hive_world > 1) {
        fprintf(stderr,
                "[WuBu GPU TRAIN] ERROR: requested training feature is not wired to the CUDA trainer\n");
        return -3;
    }
    if (gpu_train_window_count(tcfg, out_windows) != 0) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: invalid batch/grad-accum configuration\n");
        return -1;
    }
    return 0;
}

static uint64_t gpu_train_rng_next(uint64_t *state)
{
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state;
}

static void gpu_train_ring_copy(uint8_t *dst, const uint8_t *ring,
                                size_t ring_bytes, size_t off, size_t n)
{
    size_t first = ring_bytes - off;
    if (first >= n) {
        memcpy(dst, ring + off, n);
    } else {
        memcpy(dst, ring + off, first);
        memcpy(dst + first, ring, n - first);
    }
}

static void gpu_train_fill_stats(WuBuTrainStats *out_stats, const WuBuTrainConfig *tcfg,
                                 size_t ring_bytes, uint64_t run_steps, uint64_t run_tokens,
                                 uint64_t stream_bytes, double elapsed, double last_loss,
                                 double last_gnorm, double max_gnorm, double max_bn2,
                                 double val_loss,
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
    out_stats->max_grad_norm = max_gnorm;
    if (m) {
        for (uint32_t l = 0; l < m->cfg.n_layers && l < WUBU_MODEL_MAX_LAYERS; l++)
            out_stats->curvatures[l] = wubu_layer_curvature(m, l);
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

static const char *gpu_train_backend_name(void)
{
    switch (wubu_gpu_active_kind()) {
    case WUBU_GPU_CUDA: return "cuda";
    case WUBU_GPU_HIP:  return "rocm";
    default:            return "cpu";
    }
}

static void gpu_train_report(const char *tag, const WuBuGpuTrainStats *st,
                             const WuBuModel *m, double tok_per_sec,
                             double val_bpc, double last_loss)
{
    fprintf(stdout,
            "[WuBu GPU TRAIN] backend=%s on_device=%s steps=%zu tokens=%zu "
            "tok/s=%.2f loss=%.6f val_bpc=%.4f device_bytes=%zu h2d=%llu d2h=%llu "
            "attn_entropy=%.4f attn_min_head=%.4f attn_frob=%.4f attn_collapse_rows=%llu\n",
            gpu_train_backend_name(),
            (st && st->on_device) ? "yes" : "no",
            st ? st->steps : 0, st ? st->tokens : 0, tok_per_sec, last_loss,
            val_bpc, st ? st->device_bytes : 0,
            st ? st->h2d_bytes : 0ULL, st ? st->d2h_bytes : 0ULL,
            st ? st->attn_entropy : 0.0, st ? st->attn_entropy_min_head : 0.0,
            st ? st->attn_frob_uniformity : 0.0,
            (unsigned long long)(st ? st->attn_collapse_rows : 0ULL));
    if (st && st->attn_entropy_heads > 0u) {
        uint32_t nh = st->attn_entropy_heads;
        if (nh > WUBU_BALL_ATTN_MAX_HEADS) nh = WUBU_BALL_ATTN_MAX_HEADS;
        fprintf(stdout, "[WuBu GPU ATTN] per_head=[");
        for (uint32_t h = 0; h < nh; h++)
            fprintf(stdout, "%s%.4f", h ? "," : "", st->attn_entropy_per_head[h]);
        fprintf(stdout, "]\n");
    }
    (void)m; (void)tag;
    fflush(stdout);
}

/* GPU JSONL telemetry: mirrors the CPU --eval-history attention fields,
 * including the measured per-head entropy array that WuBuGpuTrainStats
 * already carries. */
static void gpu_train_write_eval_jsonl(const WuBuTrainConfig *tcfg,
                                       const WuBuGpuTrainStats *st,
                                       const WuBuModel *m, double tok_per_sec,
                                       double val_bpc, double last_loss,
                                       double elapsed)
{
    if (!tcfg || !tcfg->eval_history_path || !tcfg->eval_history_path[0]) return;
    FILE *fp = fopen(tcfg->eval_history_path, "a");
    if (!fp) return;
    uint32_t nh = st ? st->attn_entropy_heads : 0u;
    if (nh > WUBU_BALL_ATTN_MAX_HEADS) nh = WUBU_BALL_ATTN_MAX_HEADS;
    fprintf(fp,
            "{\"step\":%llu,\"tokens_seen\":%llu,\"train_loss\":%.6f,"
            "\"val_bpc\":%.6f,\"elapsed_sec\":%.3f,\"tok_per_sec\":%.2f,"
            "\"attn_entropy_mean\":%.6f,\"attn_entropy_min_head\":%.6f,"
            "\"attn_collapse_rows\":%llu,\"attn_specnorm_cap\":%.6f,"
            "\"attn_entropy_per_head\":[",
            (unsigned long long)m->step,
            (unsigned long long)m->tokens_seen, last_loss, val_bpc, elapsed,
            tok_per_sec,
            st ? st->attn_entropy : 0.0,
            st ? st->attn_entropy_min_head : 0.0,
            (unsigned long long)(st ? st->attn_collapse_rows : 0ULL),
            (double)m->cfg.attn_specnorm);
    for (uint32_t h = 0; h < nh; h++)
        fprintf(fp, "%s%.6f", h ? "," : "",
                st ? st->attn_entropy_per_head[h] : 0.0);
    fprintf(fp, "]}\n");
    fclose(fp);
}

static void gpu_train_apply_conformal(WuBuGpuTrainer *tr, const WuBuModel *m,
                                      const WuBuTrainConfig *tcfg)
{
    if (!tr || !m || !tcfg) return;
    const double c = (m->cfg.c_min_base > 0.0f) ? (double)m->cfg.c_min_base : 0.05;
    const int geometric = (m->cfg.euclidean_mode == 0u);
    (void)wubu_gpu_trainer_set_conformal(
        tr, (geometric && tcfg->conformal_lr) ? 1 : 0, tcfg->conformal_lr_exp,
        (geometric && tcfg->clip_boundary_invariant) ? 1 : 0,
        tcfg->max_tangent_norm, c, tcfg->conformal_lr_floor);
}

int wubu_gpu_train_buffer(WuBuModel *m, const uint8_t *train_data, size_t train_len,
                          const uint8_t *val_data, size_t val_len,
                          const WuBuTrainConfig *tcfg, WuBuTrainStats *out_stats)
{
    if (!m || !train_data || !tcfg) return -1;
    WuBuTrainConfig local_cfg = *tcfg;
    gpu_train_handoff_optimizer(m, &local_cfg);
    tcfg = &local_cfg;
    size_t n_windows = 0u;
    int cfg_rc = gpu_train_validate_config(m, tcfg, &n_windows);
    if (cfg_rc != 0) return cfg_rc;
    const char *why = NULL;
    if (!wubu_gpu_trainer_supported(m, &why)) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: cannot train on device: %s\n",
                why ? why : "unsupported configuration");
        return -3;
    }
    /* Progressive context schedule: the device trainer always allocates for
     * the largest stage (tr->T) and every step passes its own seq_len, so a
     * growing ramp needs no kernel-side change. */
    uint32_t ctx_stages[32];
    size_t n_ctx_stages = 0u;
    if (wubu_ctx_schedule_parse(tcfg->ctx_schedule, train_len, ctx_stages,
                                sizeof(ctx_stages) / sizeof(ctx_stages[0]),
                                &n_ctx_stages) != 0) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: invalid --ctx-schedule\n");
        return -1;
    }
    size_t T_max = (size_t)m->cfg.ctx_len;
    for (size_t i = 0u; i < n_ctx_stages; i++) {
        if ((size_t)ctx_stages[i] > T_max) T_max = (size_t)ctx_stages[i];
    }
    if (T_max < 2u || train_len < T_max + 1u) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: training data shorter than context\n");
        return -1;
    }
    const size_t max_stride = T_max + 1u;
    if (n_windows > SIZE_MAX / max_stride) return -1;
    uint8_t *windows = (uint8_t *)malloc(n_windows * max_stride);
    if (!windows) return -1;
    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) { free(windows); return -1; }

    const uint32_t schedule_ctx0 = (uint32_t)m->cfg.ctx_len;
    m->cfg.ctx_len = (uint32_t)T_max;
    int create_rc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(m, &create_rc);
    if (!tr) {
        m->cfg.ctx_len = schedule_ctx0;
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device trainer create failed (%d)\n", create_rc);
        free(windows);
        return create_rc ? create_rc : -1;
    }
    m->cfg.ctx_len = schedule_ctx0;

    gpu_train_apply_conformal(tr, m, tcfg);

    const double t0 = gpu_train_now_sec();
    uint64_t rng = tcfg->seed ? tcfg->seed : 0x5EED5EEDULL;
    uint64_t run_steps = 0, run_tokens = 0;
    double last_loss = 0.0, last_gnorm = 0.0, max_gnorm = 0.0, max_bn2 = 0.0;
    WuBuAdamWConfig ac = gpu_train_adamw_config(tcfg);
    int steps = (tcfg->steps > 0) ? tcfg->steps : 1;
    int rc = 0;
    if (m->cfg.block_probe && wubu_model_block_probe_hook(m, m->step) != 0)
        rc = -4;

    for (int s = 0; s < steps && rc == 0; s++) {
        if (tcfg->max_seconds > 0.0 && (gpu_train_now_sec() - t0) >= tcfg->max_seconds) break;
        size_t T = T_max;
        if (n_ctx_stages > 0u) {
            size_t stage = wubu_ctx_schedule_stage(n_ctx_stages,
                                                   m->step + (uint64_t)s,
                                                   (uint64_t)steps);
            T = (size_t)ctx_stages[stage];
            if (m->cfg.ctx_len != (uint32_t)T) {
                m->cfg.ctx_len = (uint32_t)T;
                printf("[WuBu GPU CTX] step %llu -> ctx_len=%zu (stage %zu/%zu)\n",
                       (unsigned long long)(m->step + (uint64_t)s), T,
                       stage + 1u, n_ctx_stages);
                fflush(stdout);
            }
        } else {
            m->cfg.ctx_len = (uint32_t)T;
        }
        const size_t win_stride = T + 1u;
        size_t span = train_len - win_stride;
        for (size_t w = 0u; w < n_windows; w++) {
            size_t off = span ? (size_t)(gpu_train_rng_next(&rng) % (uint64_t)span) : 0u;
            memcpy(windows + w * win_stride, train_data + off, win_stride);
        }
        double lr = gpu_train_lr(tcfg, s);
        WuBuGpuModelStepResult res;
        wubu_gpu_trainer_set_recompute_loss(tr, (s + 1 == steps) ? 1 : 0);
        int src = wubu_gpu_trainer_step_batch(tr, windows, n_windows, T, lr,
                                              tcfg->grad_clip, &ac, &res);
        if (src != 0) {
            fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device step failed (rc=%d) at step %d\n",
                    src, s);
            rc = src;
            break;
        }
        last_loss = (res.loss_after > 0.0) ? res.loss_after : res.loss_before;
        last_gnorm = res.grad_norm;
        if (isfinite(last_gnorm) && last_gnorm > max_gnorm) max_gnorm = last_gnorm;
        if (res.max_bn2 > max_bn2) max_bn2 = res.max_bn2;
        run_steps += 1u;
        run_tokens += n_windows * T;
        if (wubu_geo_audit_due(m->cfg.geo_audit, m->cfg.geo_audit_every,
                               (uint64_t)(s + 1))) {
            if (wubu_model_geo_audit_hook(m, m->step) != 0) {
                rc = -4;
                break;
            }
        }
        if (m->cfg.block_probe && m->cfg.block_probe_steps > 0u &&
            (((uint64_t)(s + 1)) % (uint64_t)m->cfg.block_probe_steps) == 0u) {
            if (wubu_model_block_probe_hook(m, m->step) != 0) {
                rc = -4;
                break;
            }
        }
    }
    free(windows);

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
    gpu_train_write_eval_jsonl(tcfg, &st, m, tok_s, val_bpc, last_loss, elapsed);
    gpu_train_fill_stats(out_stats, tcfg, train_len, run_steps, run_tokens,
                         (uint64_t)train_len, elapsed, last_loss, last_gnorm,
                         max_gnorm, max_bn2, val_loss, val_bpc, m);
    wubu_gpu_trainer_destroy(tr);
    return rc;
}

int wubu_gpu_train_stream(WuBuModel *m, FILE *stream_in, size_t ring_bytes,
                          const uint8_t *val_data, size_t val_len,
                          const WuBuTrainConfig *tcfg, WuBuTrainStats *out_stats)
{
    if (!m || !stream_in || !tcfg) return -1;
    WuBuTrainConfig local_cfg = *tcfg;
    gpu_train_handoff_optimizer(m, &local_cfg);
    tcfg = &local_cfg;
    size_t n_windows = 0u;
    int cfg_rc = gpu_train_validate_config(m, tcfg, &n_windows);
    if (cfg_rc != 0) return cfg_rc;
    const char *why = NULL;
    if (!wubu_gpu_trainer_supported(m, &why)) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: cannot train on device: %s\n",
                why ? why : "unsupported configuration");
        return -3;
    }
    const size_t T = (size_t)m->cfg.ctx_len;
    if (T < 2u) return -1;
    const size_t win_stride = T + 1u;
    if (n_windows > SIZE_MAX / win_stride) return -1;
    size_t min_ring = T * 4u + 1024u;
    if (ring_bytes < min_ring) ring_bytes = min_ring;
    uint8_t *ring = (uint8_t *)malloc(ring_bytes);
    uint8_t *windows = (uint8_t *)malloc(n_windows * win_stride);
    if (!ring || !windows) { free(ring); free(windows); return -1; }
    size_t fill = fread(ring, 1, ring_bytes, stream_in);
    if (fill < win_stride) {
        free(ring);
        free(windows);
        return -1;
    }
    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) { free(ring); free(windows); return -1; }

    int create_rc = 0;
    WuBuGpuTrainer *tr = wubu_gpu_trainer_create(m, &create_rc);
    if (!tr) {
        fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device trainer create failed (%d)\n", create_rc);
        free(ring);
        free(windows);
        return create_rc ? create_rc : -1;
    }

    gpu_train_apply_conformal(tr, m, tcfg);

    const double t0 = gpu_train_now_sec();
    uint64_t rng = tcfg->seed ? tcfg->seed : 0x5EED5EEDULL;
    uint64_t run_steps = 0, run_tokens = 0;
    uint64_t stream_bytes = (uint64_t)fill;
    size_t write_pos = fill % ring_bytes;
    bool eof_hit = (feof(stream_in) != 0);
    double last_loss = 0.0, last_gnorm = 0.0, max_gnorm = 0.0, max_bn2 = 0.0;
    WuBuAdamWConfig ac = gpu_train_adamw_config(tcfg);
    int steps = (tcfg->steps > 0) ? tcfg->steps : 1;
    int rc = 0;
    if (m->cfg.block_probe && wubu_model_block_probe_hook(m, m->step) != 0)
        rc = -4;

    for (int s = 0; s < steps && rc == 0; s++) {
        if (tcfg->max_seconds > 0.0 && (gpu_train_now_sec() - t0) >= tcfg->max_seconds) break;
        if (s > 0 && !eof_hit) {
            size_t pull = n_windows * T;
            if (pull > ring_bytes) pull = ring_bytes;
            size_t got_total = 0u;
            while (got_total < pull) {
                size_t chunk = ring_bytes - write_pos;
                if (chunk > pull - got_total) chunk = pull - got_total;
                size_t n = fread(ring + write_pos, 1, chunk, stream_in);
                if (n == 0u) { eof_hit = true; break; }
                write_pos = (write_pos + n) % ring_bytes;
                if (fill < ring_bytes) {
                    fill += n;
                    if (fill > ring_bytes) fill = ring_bytes;
                }
                got_total += n;
                stream_bytes += (uint64_t)n;
            }
        }
        size_t span = fill - win_stride;
        for (size_t w = 0u; w < n_windows; w++) {
            size_t off = span ? (size_t)(gpu_train_rng_next(&rng) % (uint64_t)span) : 0u;
            gpu_train_ring_copy(windows + w * win_stride, ring, ring_bytes,
                                off, win_stride);
        }
        double lr = gpu_train_lr(tcfg, s);
        WuBuGpuModelStepResult res;
        wubu_gpu_trainer_set_recompute_loss(tr, (s + 1 == steps) ? 1 : 0);
        int src = wubu_gpu_trainer_step_batch(tr, windows, n_windows, T, lr,
                                              tcfg->grad_clip, &ac, &res);
        if (src != 0) {
            fprintf(stderr, "[WuBu GPU TRAIN] ERROR: device step failed (rc=%d) at step %d\n",
                    src, s);
            rc = src;
            break;
        }
        last_loss = (res.loss_after > 0.0) ? res.loss_after : res.loss_before;
        last_gnorm = res.grad_norm;
        if (isfinite(last_gnorm) && last_gnorm > max_gnorm) max_gnorm = last_gnorm;
        if (res.max_bn2 > max_bn2) max_bn2 = res.max_bn2;
        run_steps += 1u;
        run_tokens += n_windows * T;
        if (wubu_geo_audit_due(m->cfg.geo_audit, m->cfg.geo_audit_every,
                               (uint64_t)(s + 1))) {
            if (wubu_model_geo_audit_hook(m, m->step) != 0) {
                rc = -4;
                break;
            }
        }
        if (m->cfg.block_probe && m->cfg.block_probe_steps > 0u &&
            (((uint64_t)(s + 1)) % (uint64_t)m->cfg.block_probe_steps) == 0u) {
            if (wubu_model_block_probe_hook(m, m->step) != 0) {
                rc = -4;
                break;
            }
        }
    }
    free(windows);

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
    gpu_train_write_eval_jsonl(tcfg, &st, m, tok_s, val_bpc, last_loss, elapsed);
    gpu_train_fill_stats(out_stats, tcfg, ring_bytes, run_steps, run_tokens,
                         stream_bytes, elapsed, last_loss, last_gnorm, max_gnorm,
                         max_bn2, val_loss, val_bpc, m);
    wubu_gpu_trainer_destroy(tr);
    free(ring);
    return rc;
}
