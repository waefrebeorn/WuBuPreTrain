/*
 * wubu_physics_scale_config.c -- Scale config defaults, validation and budgets.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * Bidirectional physics-bounded controller
 * ===================================================================== */

void wubu_scale_config_default(WuBuScaleConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode = WUBU_SCALE_MODE_OFF;
    cfg->check_every = 50u;
    cfg->min_params = 0u;
    cfg->max_params = 0u;
    cfg->eff_rank_high = 0.80;
    cfg->eff_rank_low = 0.35;
    cfg->bn2_thresh = 0.65;
    cfg->entropy_high = 2.5;
    cfg->entropy_low = 0.40;
    cfg->fisher_high = 0.0;
    cfg->fisher_low = 0.0;
    cfg->energy_floor = 0.99;
    cfg->max_bpc_delta = 0.01;
    cfg->logit_parity_tol = 1e-4;
    cfg->stall_bpc_slope = 1e-4;
    cfg->stall_curv_vel = 1e-6;
    cfg->degrade_bpc_slope = 0.0;
    cfg->target_tolerance = 0.05;
    cfg->parity_tolerance = 1e-5;
    cfg->fold_ridge = 1e-4;
    cfg->redundancy_thresh = 0.50;
    cfg->merge_absorb = 1.0;
    cfg->interior_bound = 0.80;
    cfg->ffn_step = 16u;
    cfg->min_d_ff = 0u;
    cfg->ball_step = 1u;
    cfg->max_loops = WUBU_MODEL_MAX_LOOPS;
    cfg->calibrate = true;
    cfg->rank_high_margin = 0.05;
    cfg->rank_low_margin = 0.03;
    cfg->entropy_high_margin = 0.25;
    cfg->entropy_low_margin = 0.25;
    cfg->fisher_high_factor = 2.0;
    cfg->fisher_low_factor = 0.5;
    cfg->bn2_margin = 0.05;
    cfg->bpc_deviation = 0.05;
    cfg->bpc_sustain_count = 2u;
    cfg->baseline_refresh_every = 64u;
    cfg->baseline_probe_bytes = 256u;
    cfg->baseline_grad_bytes = 64u;
}

void wubu_scale_baseline_init(WuBuScaleBaseline *baseline)
{
    if (!baseline) return;
    memset(baseline, 0, sizeof(*baseline));
}

int wubu_scale_config_validate(const WuBuScaleConfig *cfg)
{
    if (!cfg) return -1;
    if (cfg->min_params > 0u && cfg->max_params > 0u &&
        cfg->min_params > cfg->max_params) return -1;
    if (!cfg->calibrate) return 0;
    if (!isfinite(cfg->rank_high_margin) || cfg->rank_high_margin <= 0.0) return -1;
    if (!isfinite(cfg->rank_low_margin) || cfg->rank_low_margin <= 0.0) return -1;
    if (!isfinite(cfg->entropy_high_margin) || cfg->entropy_high_margin <= 0.0) return -1;
    if (!isfinite(cfg->entropy_low_margin) || cfg->entropy_low_margin <= 0.0) return -1;
    if (!isfinite(cfg->fisher_high_factor) || cfg->fisher_high_factor <= 1.0) return -1;
    if (!isfinite(cfg->fisher_low_factor) || cfg->fisher_low_factor <= 0.0 ||
        cfg->fisher_low_factor >= 1.0) return -1;
    if (!isfinite(cfg->bn2_margin) || cfg->bn2_margin <= 0.0) return -1;
    if (!isfinite(cfg->bpc_deviation) || cfg->bpc_deviation <= 0.0) return -1;
    if (cfg->bpc_sustain_count == 0u) return -1;
    if (cfg->baseline_refresh_every == 0u) return -1;
    if (cfg->baseline_probe_bytes == 0u) return -1;
    if (cfg->baseline_grad_bytes < 2u) return -1;
    return 0;
}

int wubu_scale_calibrate(const WuBuModel *m,
                         const uint8_t *probe, size_t probe_len,
                         const WuBuScaleConfig *cfg,
                         WuBuPhysicsTracker *tracker,
                         WuBuScaleBaseline *out)
{
    if (!m || !probe || probe_len == 0u || !cfg || !out) return -1;
    if (wubu_scale_config_validate(cfg) != 0) return -2;
    WuBuPhysicsTracker local;
    if (!tracker) {
        wubu_physics_tracker_init(&local);
        tracker = &local;
    }
    WuBuScaleBaseline tmp;
    wubu_scale_baseline_init(&tmp);
    size_t pbytes = (cfg->baseline_probe_bytes > 0u)
                  ? cfg->baseline_probe_bytes : probe_len;
    size_t gbytes = (cfg->baseline_grad_bytes > 0u)
                  ? cfg->baseline_grad_bytes : pbytes;
    if (wubu_physics_telemetry(m, probe, probe_len, pbytes, gbytes,
                               tracker, &tmp.tel) != 0)
        return -3;
    tmp.valid = true;
    tmp.captured_step = m->step;
    tmp.observations = 0u;
    tmp.bpc_sustain = 0u;
    *out = tmp;
    return 0;
}

size_t wubu_scale_predicted_params(const WuBuModel *m, WuBuScaleDecisionKind kind,
                                   uint32_t target_ffn, uint32_t target_layers,
                                   uint32_t target_loops)
{
    if (!m) return 0u;
    WuBuConfig c = m->cfg;
    switch (kind) {
        case WUBU_SCALE_GROW_FFN:
        case WUBU_SCALE_SHRINK_FFN:
            if (target_ffn > 0u) c.d_ff = target_ffn;
            break;
        case WUBU_SCALE_GROW_BALL:
        case WUBU_SCALE_SHRINK_BALL:
            if (target_layers > 0u) c.n_layers = target_layers;
            break;
        case WUBU_SCALE_GROW_LOOP:
        case WUBU_SCALE_SHRINK_LOOP:
            if (target_loops > 0u) c.n_loops = target_loops;
            break;
        default:
            break;
    }
    return wubu_count_params(&c);
}

double wubu_scale_estimate_flops_per_token(const WuBuConfig *cfg)
{
    if (!cfg) return 0.0;
    const double d = (double)cfg->d_model;
    const double f = (double)cfg->d_ff;
    const double v = (double)cfg->vocab_size;
    const double t = (double)cfg->ctx_len;
    const double layers = (double)cfg->n_layers;
    const double loops = (double)(cfg->n_loops ? cfg->n_loops : 1u);
    /* Per-layer matmul work: gated FFN (gate/up/down) plus attention when on. */
    const double layer_ffn = 6.0 * d * f;
    const double layer_attn = (cfg->attn_window > 0u)
                            ? (4.0 * d * d + 4.0 * t * d) : 0.0;
    const double forward = 2.0 * v * d + loops * layers * (layer_ffn + layer_attn);
    /* Training step = forward + backward pass (3x forward MAC count). */
    return 3.0 * forward;
}
