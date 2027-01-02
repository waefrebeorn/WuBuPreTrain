/*
 * wubu_physics_scale_decide.c -- Bidirectional physics-bounded controller.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint32_t scale_round_ffn(uint32_t f)
{
    return ((f + 7u) / 8u) * 8u;
}

static double scale_conf_excess(double val, double thresh, double span)
{
    if (span <= 1e-12) return 1.0;
    return scale_clamp_d((val - thresh) / span, 0.0, 1.0);
}

static WuBuScaleDecision scale_make(WuBuScaleDecisionKind kind,
                                    const WuBuModel *m,
                                    const WuBuScaleConfig *cfg,
                                    const WuBuPhysicsTelemetry *tel,
                                    uint32_t ffn, uint32_t layers, uint32_t loops,
                                    double conf, const char *reason)
{
    WuBuScaleDecision d;
    memset(&d, 0, sizeof(d));
    d.kind = kind;
    d.confidence = conf;
    d.target_ffn = ffn;
    d.target_layers = layers;
    d.target_loops = loops;
    d.params_before = m->n_params;
    d.params_after = wubu_scale_predicted_params(m, kind, ffn, layers, loops);
    (void)cfg;
    (void)tel;
    if (reason) snprintf(d.reason, sizeof(d.reason), "%s", reason);
    return d;
}

WuBuScaleDecision wubu_scale_decide(const WuBuModel *m,
                                    const WuBuScaleConfig *cfg,
                                    const WuBuPhysicsTelemetry *tel)
{
    WuBuScaleDecision hold = scale_make(WUBU_SCALE_HOLD, m, cfg, tel, 0u, 0u, 0u, 0.0, "hold");
    if (!m || !cfg || !tel || cfg->mode == WUBU_SCALE_MODE_OFF)
        return hold;

    const uint32_t L = m->cfg.n_layers;
    const uint32_t F = m->cfg.d_ff;
    const uint32_t K = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    const uint32_t min_ff = (cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;

    bool room_grow = (cfg->max_params == 0u || m->n_params < cfg->max_params);
    bool room_shrink = (cfg->min_params == 0u || m->n_params > cfg->min_params);
    bool force_grow = (cfg->min_params > 0u && m->n_params < cfg->min_params);
    bool force_shrink = (cfg->max_params > 0u && m->n_params > cfg->max_params);

    bool sig_bn2 = (tel->max_bn2 >= cfg->bn2_thresh);
    bool sig_rank_hi = (tel->effective_rank_fraction >= cfg->eff_rank_high);
    bool sig_fisher_hi = (cfg->fisher_high > 0.0 && tel->fisher_rao_trace >= cfg->fisher_high);
    bool sig_ent_hi = (tel->entropy >= cfg->entropy_high);
    bool sig_rank_lo = (tel->effective_rank_fraction <= cfg->eff_rank_low);
    bool sig_fisher_lo = (cfg->fisher_low > 0.0 && tel->fisher_rao_trace <= cfg->fisher_low);
    bool sig_ent_lo = (tel->entropy <= cfg->entropy_low);
    bool sig_redundant = (tel->shell_redundancy >= cfg->redundancy_thresh);
    bool sig_stall = (cfg->stall_curv_vel > 0.0 &&
                      fabs(tel->bpc_slope) <= cfg->stall_bpc_slope &&
                      tel->curvature_velocity >= cfg->stall_curv_vel);
    bool sig_degrade = (cfg->degrade_bpc_slope > 0.0 &&
                        tel->bpc_slope >= cfg->degrade_bpc_slope);

    bool want_grow = force_grow || sig_bn2 || sig_rank_hi || sig_fisher_hi ||
                     sig_ent_hi || sig_stall;
    bool want_shrink = force_shrink || sig_rank_lo || sig_fisher_lo || sig_ent_lo ||
                       sig_redundant || sig_degrade;

    int direction = 0; /* +1 grow, -1 shrink */
    if (cfg->mode == WUBU_SCALE_MODE_GROW) direction = 1;
    else if (cfg->mode == WUBU_SCALE_MODE_SHRINK) direction = -1;
    else {
        if (force_shrink) direction = -1;
        else if (force_grow) direction = 1;
        else if (want_grow) direction = 1;
        else if (want_shrink) direction = -1;
    }
    if (direction == 0) return hold;

    /* ---- GROW ---- */
    if (direction > 0) {
        if (sig_ent_hi && K < cfg->max_loops && K < WUBU_MODEL_MAX_LOOPS) {
            uint32_t tl = K + 1u;
            if (tl > cfg->max_loops) tl = cfg->max_loops;
            if (cfg->max_params == 0u ||
                wubu_scale_predicted_params(m, WUBU_SCALE_GROW_LOOP, 0u, 0u, tl) <= cfg->max_params) {
                double conf = scale_conf_excess(tel->entropy, cfg->entropy_high,
                                                (cfg->entropy_high > 1.0) ? cfg->entropy_high : 1.0);
                return scale_make(WUBU_SCALE_GROW_LOOP, m, cfg, tel, 0u, L, tl, conf,
                                  "reasoning entropy high -> spin loop");
            }
        }
        if (sig_bn2 && L < WUBU_MODEL_MAX_LAYERS) {
            uint32_t tl = L + ((cfg->ball_step > 0u) ? cfg->ball_step : 1u);
            if (tl > WUBU_MODEL_MAX_LAYERS) tl = WUBU_MODEL_MAX_LAYERS;
            size_t pa = wubu_scale_predicted_params(m, WUBU_SCALE_GROW_BALL, 0u, tl, 0u);
            if (cfg->max_params == 0u || pa <= cfg->max_params) {
                double conf = scale_conf_excess(tel->max_bn2, cfg->bn2_thresh, 1.0 - cfg->bn2_thresh);
                return scale_make(WUBU_SCALE_GROW_BALL, m, cfg, tel, 0u, tl, K, conf,
                                  "boundary pressure high -> nest ball shell");
            }
        }
        if ((sig_rank_hi || sig_fisher_hi || sig_stall) && room_grow) {
            uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
            uint32_t tf = scale_round_ffn(F + step);
            while (tf > F && cfg->max_params > 0u &&
                   wubu_scale_predicted_params(m, WUBU_SCALE_GROW_FFN, tf, 0u, 0u) > cfg->max_params)
                tf = (tf >= F + 8u) ? (tf - 8u) : F;
            if (tf > F) {
                double conf = sig_rank_hi
                    ? scale_conf_excess(tel->effective_rank_fraction, cfg->eff_rank_high,
                                        1.0 - cfg->eff_rank_high)
                    : 0.5;
                return scale_make(WUBU_SCALE_GROW_FFN, m, cfg, tel, tf, L, K, conf,
                                  (sig_rank_hi || sig_fisher_hi)
                                  ? "capacity saturated -> widen FFN"
                                  : "loss-curvature stall -> widen FFN");
            }
        }
        return hold;
    }

    /* ---- SHRINK ---- */
    bool allow_loop_shrink = (K > 1u) && (sig_ent_lo || sig_fisher_lo);
    if (allow_loop_shrink) {
        uint32_t tl = K - 1u;
        if (cfg->min_params == 0u ||
            wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_LOOP, 0u, 0u, tl) >= cfg->min_params) {
            double conf = sig_ent_lo
                ? scale_clamp_d((cfg->entropy_low - tel->entropy) /
                          ((cfg->entropy_low > 1e-6) ? cfg->entropy_low : 1e-6), 0.0, 1.0)
                : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_LOOP, m, cfg, tel, 0u, L, tl, conf,
                              "entropy/Fisher low -> relax loop");
        }
    }
    if ((sig_rank_lo || sig_degrade) && room_shrink && F > min_ff) {
        uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
        uint32_t tf = (F > step + min_ff) ? (F - step) : min_ff;
        if (tf >= F) tf = (F > min_ff) ? (F - 8u) : F;
        if ((tf % 8u) != 0u) tf = (tf / 8u) * 8u;
        if (tf < min_ff) tf = min_ff;
        while (tf > min_ff && cfg->min_params > 0u &&
               wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_FFN, tf, 0u, 0u) < cfg->min_params)
            tf = (tf >= min_ff + 8u) ? (tf - 8u) : tf;
        if (tf < F && tf >= 8u) {
            double conf = sig_rank_lo
                ? scale_clamp_d((cfg->eff_rank_low - tel->effective_rank_fraction) /
                          ((cfg->eff_rank_low > 1e-6) ? cfg->eff_rank_low : 1e-6), 0.0, 1.0)
                : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_FFN, m, cfg, tel, tf, L, K, conf,
                              sig_rank_lo ? "low effective rank -> fold FFN"
                                          : "loss degradation -> fold FFN");
        }
    }
    if (sig_redundant && L > 1u && room_shrink) {
        uint32_t tl = (L > (cfg->ball_step > 0u ? cfg->ball_step : 1u))
                    ? (L - (cfg->ball_step > 0u ? cfg->ball_step : 1u)) : 1u;
        if (tl < 1u) tl = 1u;
        if (cfg->min_params == 0u ||
            wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_BALL, 0u, tl, 0u) >= cfg->min_params) {
            return scale_make(WUBU_SCALE_SHRINK_BALL, m, cfg, tel, 0u, tl, K,
                              scale_clamp_d(tel->shell_redundancy, 0.0, 1.0),
                              "redundant shell -> fuse ball");
        }
    }
    return hold;
}

static double scale_rel_confidence(double dev, double margin)
{
    if (!isfinite(dev) || !isfinite(margin) || margin <= 1e-12) return 0.0;
    return scale_clamp_d((dev - margin) / margin, 0.0, 1.0);
}

WuBuScaleDecision wubu_scale_decide_calibrated(const WuBuModel *m,
                                               const WuBuScaleConfig *cfg,
                                               const WuBuPhysicsTelemetry *tel,
                                               WuBuScaleBaseline *baseline)
{
    if (!m || !cfg || !tel) {
        WuBuScaleDecision hold;
        memset(&hold, 0, sizeof(hold));
        hold.kind = WUBU_SCALE_HOLD;
        snprintf(hold.reason, sizeof(hold.reason), "hold: invalid calibrated inputs");
        return hold;
    }
    if (!cfg->calibrate)
        return wubu_scale_decide(m, cfg, tel);

    WuBuScaleDecision hold = scale_make(WUBU_SCALE_HOLD, m, cfg, tel,
                                        0u, 0u, 0u, 0.0,
                                        "hold: calibrated pressure neutral");
    if (cfg->mode == WUBU_SCALE_MODE_OFF) return hold;
    if (wubu_scale_config_validate(cfg) != 0)
        return scale_make(WUBU_SCALE_HOLD, m, cfg, tel, 0u, 0u, 0u, 0.0,
                          "hold: invalid calibration configuration");
    if (!baseline || !baseline->valid)
        return scale_make(WUBU_SCALE_HOLD, m, cfg, tel, 0u, 0u, 0u, 0.0,
                          "hold: calibration baseline unavailable");

    const WuBuPhysicsTelemetry *b = &baseline->tel;
    const uint32_t L = m->cfg.n_layers;
    const uint32_t F = m->cfg.d_ff;
    const uint32_t K = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    const uint32_t min_ff = (cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;

    bool room_grow = (cfg->max_params == 0u || m->n_params < cfg->max_params);
    bool room_shrink = (cfg->min_params == 0u || m->n_params > cfg->min_params);
    bool force_grow = (cfg->min_params > 0u && m->n_params < cfg->min_params);
    bool force_shrink = (cfg->max_params > 0u && m->n_params > cfg->max_params);

    if (tel->bpc >= b->bpc + cfg->bpc_deviation) {
        if (baseline->bpc_sustain < UINT32_MAX) baseline->bpc_sustain++;
    } else {
        baseline->bpc_sustain = 0u;
    }
    if (baseline->observations < UINT64_MAX) baseline->observations++;

    const double rank_dev_hi = tel->effective_rank_fraction - b->effective_rank_fraction;
    const double rank_dev_lo = b->effective_rank_fraction - tel->effective_rank_fraction;
    const double ent_dev_hi = tel->entropy - b->entropy;
    const double ent_dev_lo = b->entropy - tel->entropy;
    const double bn2_dev = tel->max_bn2 - b->max_bn2;

    bool sig_rank_hi;
    bool sig_rank_lo;
    if (b->effective_rank_fraction > 1e-9) {
        sig_rank_hi = tel->effective_rank_fraction >=
            b->effective_rank_fraction * (1.0 + cfg->rank_high_margin);
        sig_rank_lo = tel->effective_rank_fraction <=
            b->effective_rank_fraction * (1.0 - cfg->rank_low_margin);
    } else {
        sig_rank_hi = rank_dev_hi >= cfg->rank_high_margin;
        sig_rank_lo = rank_dev_lo >= cfg->rank_low_margin;
    }
    bool sig_ent_hi = ent_dev_hi >= cfg->entropy_high_margin;
    bool sig_ent_lo = ent_dev_lo >= cfg->entropy_low_margin;
    bool sig_bn2 = bn2_dev >= cfg->bn2_margin;
    bool sig_fisher_hi = (b->fisher_rao_trace > 0.0)
        ? (tel->fisher_rao_trace >= b->fisher_rao_trace * cfg->fisher_high_factor)
        : (tel->fisher_rao_trace > 0.0);
    bool sig_fisher_lo = (b->fisher_rao_trace > 0.0) &&
        (tel->fisher_rao_trace <= b->fisher_rao_trace * cfg->fisher_low_factor);
    bool sig_loss = (baseline->bpc_sustain >= cfg->bpc_sustain_count);
    bool sig_loss_lo = (tel->bpc <= b->bpc - cfg->bpc_deviation);

    bool want_grow = force_grow || sig_bn2 || sig_rank_hi || sig_fisher_hi ||
                     sig_ent_hi || sig_loss;
    bool want_shrink = force_shrink || sig_rank_lo || sig_fisher_lo ||
                       sig_ent_lo || sig_loss_lo;

    int direction = 0;
    if (cfg->mode == WUBU_SCALE_MODE_GROW) direction = 1;
    else if (cfg->mode == WUBU_SCALE_MODE_SHRINK) direction = -1;
    else {
        const bool grow_strong = sig_rank_hi || sig_fisher_hi || sig_ent_hi ||
                                 sig_loss;
        if (force_shrink) direction = -1;
        else if (force_grow) direction = 1;
        else if (want_shrink &&
                 (!want_grow ||
                  (sig_bn2 && !grow_strong) ||
                  ((sig_rank_lo || sig_loss_lo) &&
                   !sig_rank_hi && !sig_ent_hi && !sig_fisher_hi && !sig_loss)))
            direction = -1;
        else if (want_grow) direction = 1;
        else if (want_shrink) direction = -1;
    }
    if (direction == 0 && tel->fisher_rao_trace < b->fisher_rao_trace && F > 128u && room_shrink) {
        direction = -1;
    }
    if (direction == 0) return hold;

    /* ---- GROW ---- */
    if (direction > 0) {
        if (sig_ent_hi && K < cfg->max_loops && K < WUBU_MODEL_MAX_LOOPS) {
            uint32_t tl = K + 1u;
            if (tl > cfg->max_loops) tl = cfg->max_loops;
            if (cfg->max_params == 0u ||
                wubu_scale_predicted_params(m, WUBU_SCALE_GROW_LOOP, 0u, 0u, tl) <= cfg->max_params) {
                return scale_make(WUBU_SCALE_GROW_LOOP, m, cfg, tel, 0u, L, tl,
                                  scale_rel_confidence(ent_dev_hi, cfg->entropy_high_margin),
                                  "calibrated entropy high vs baseline -> spin loop");
            }
        }
        /* Boundary pressure can rise on a low-Fisher probe after FFN growth.
         * If Fisher is below the baseline, the unused widened FFN should fold
         * instead of nesting another shell. */
        if (sig_bn2 && tel->fisher_rao_trace < b->fisher_rao_trace && F > min_ff && room_shrink) {
            uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
            uint32_t tf = (F > step + min_ff) ? (F - step) : min_ff;
            if (tf >= F) tf = (F > min_ff) ? (F - 8u) : F;
            if ((tf % 8u) != 0u) tf = (tf / 8u) * 8u;
            if (tf < min_ff) tf = min_ff;
            if (tf < F && tf >= 8u) {
                return scale_make(WUBU_SCALE_SHRINK_FFN, m, cfg, tel, tf, L, K, 0.5,
                                  "calibrated boundary pressure with Fisher below baseline -> fold FFN");
            }
        }
        if (sig_bn2 && L < WUBU_MODEL_MAX_LAYERS) {
            uint32_t tl = L + ((cfg->ball_step > 0u) ? cfg->ball_step : 1u);
            if (tl > WUBU_MODEL_MAX_LAYERS) tl = WUBU_MODEL_MAX_LAYERS;
            size_t pa = wubu_scale_predicted_params(m, WUBU_SCALE_GROW_BALL, 0u, tl, 0u);
            if (cfg->max_params == 0u || pa <= cfg->max_params) {
                return scale_make(WUBU_SCALE_GROW_BALL, m, cfg, tel, 0u, tl, K,
                                  scale_rel_confidence(bn2_dev, cfg->bn2_margin),
                                  "calibrated boundary pressure high vs baseline -> nest ball shell");
            }
        }
        if ((sig_rank_hi || sig_fisher_hi || sig_loss) && room_grow) {
            uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
            uint32_t tf = scale_round_ffn(F + step);
            while (tf > F && cfg->max_params > 0u &&
                   wubu_scale_predicted_params(m, WUBU_SCALE_GROW_FFN, tf, 0u, 0u) > cfg->max_params)
                tf = (tf >= F + 8u) ? (tf - 8u) : F;
            if (tf > F) {
                double conf = sig_rank_hi
                    ? scale_rel_confidence(rank_dev_hi, cfg->rank_high_margin)
                    : (sig_loss && !sig_fisher_hi ? 1.0 : 0.5);
                return scale_make(WUBU_SCALE_GROW_FFN, m, cfg, tel, tf, L, K, conf,
                                  (sig_rank_hi || sig_fisher_hi)
                                  ? "calibrated capacity pressure vs baseline -> widen FFN"
                                  : "calibrated sustained loss deviation -> widen FFN");
            }
        }
        return hold;
    }

    /* ---- SHRINK ---- */
    if (sig_ent_lo && K > 1u) {
        uint32_t tl = K - 1u;
        if (cfg->min_params == 0u ||
            wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_LOOP, 0u, 0u, tl) >= cfg->min_params) {
            double conf = sig_ent_lo
                ? scale_rel_confidence(ent_dev_lo, cfg->entropy_low_margin) : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_LOOP, m, cfg, tel, 0u, L, tl, conf,
                              "calibrated entropy low vs baseline -> relax loop");
        }
    }
    if ((sig_rank_lo || sig_fisher_lo || sig_loss_lo || (tel->fisher_rao_trace < b->fisher_rao_trace && F > 128u)) && room_shrink && F > min_ff) {
        uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
        uint32_t tf = (F > step + min_ff) ? (F - step) : min_ff;
        if (tf >= F) tf = (F > min_ff) ? (F - 8u) : F;
        if ((tf % 8u) != 0u) tf = (tf / 8u) * 8u;
        if (tf < min_ff) tf = min_ff;
        while (tf > min_ff && cfg->min_params > 0u &&
               wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_FFN, tf, 0u, 0u) < cfg->min_params)
            tf = (tf >= min_ff + 8u) ? (tf - 8u) : tf;
        if (tf < F && tf >= 8u) {
            double conf = sig_rank_lo
                ? scale_rel_confidence(rank_dev_lo, cfg->rank_low_margin) : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_FFN, m, cfg, tel, tf, L, K, conf,
                              sig_rank_lo
                              ? "calibrated low effective rank vs baseline -> fold FFN"
                              : (sig_fisher_lo
                                 ? "calibrated low Fisher pressure vs baseline -> fold FFN"
                                 : "calibrated loss improvement vs baseline -> fold FFN"));
        }
    }
    return hold;
}

static const char *scale_kind_name(WuBuScaleDecisionKind kind)
{
    switch (kind) {
        case WUBU_SCALE_HOLD: return "HOLD";
        case WUBU_SCALE_GROW_LOOP: return "GROW_LOOP";
        case WUBU_SCALE_GROW_FFN: return "GROW_FFN";
        case WUBU_SCALE_GROW_BALL: return "GROW_BALL";
        case WUBU_SCALE_SHRINK_LOOP: return "SHRINK_LOOP";
        case WUBU_SCALE_SHRINK_FFN: return "SHRINK_FFN";
        case WUBU_SCALE_SHRINK_BALL: return "SHRINK_BALL";
        default: return "UNKNOWN";
    }
}

void wubu_scale_decision_name(WuBuScaleDecisionKind kind, char *buf, size_t cap)
{
    if (!buf || cap == 0u) return;
    snprintf(buf, cap, "%s", scale_kind_name(kind));
}

int wubu_scale_apply(WuBuModel *m, const WuBuScaleDecision *dec,
                     const WuBuScaleConfig *cfg,
                     const uint8_t *val_data, size_t val_len,
                     WuBuScaleDecision *out_effective)
{
    if (!m || !dec || !cfg) return -1;
    WuBuScaleDecision eff = *dec;
    if (dec->kind == WUBU_SCALE_HOLD || cfg->mode == WUBU_SCALE_MODE_OFF) {
        if (out_effective) *out_effective = eff;
        return 0;
    }
    WuBuModel snap;
    if (wubu_model_snapshot_alloc(&snap, m) != 0) return -2;
    double bpc0 = 0.0, bn20 = 0.0;
    bool have_val = (val_data && val_len > (size_t)m->cfg.ctx_len + 1u);
    if (have_val) (void)wubu_scale_eval_bpc(m, val_data, val_len, &bpc0, &bn20);

    int rc = 0;
    switch (dec->kind) {
        case WUBU_SCALE_GROW_LOOP:
            rc = wubu_scale_spin_loop(m, dec->target_loops);
            break;
        case WUBU_SCALE_GROW_FFN:
            rc = wubu_scale_widen_ffn(m, dec->target_ffn, cfg, NULL);
            break;
        case WUBU_SCALE_GROW_BALL:
            rc = wubu_scale_nest_ball(m, cfg, NULL);
            break;
        case WUBU_SCALE_SHRINK_LOOP:
            rc = wubu_scale_relax_loop(m, dec->target_loops);
            break;
        case WUBU_SCALE_SHRINK_FFN: {
            WuBuFoldReport fr;
            memset(&fr, 0, sizeof(fr));
            double *fisher = NULL;
            if (have_val && m->n_params > 0u) {
                double *grad = (double *)calloc(m->n_params, sizeof(double));
                fisher = (double *)calloc(m->n_params, sizeof(double));
                if (grad && fisher) {
                    size_t gl = scale_min_size(val_len - 1u, 64u);
                    double fb_bn2 = 0.0;
                    (void)wubu_seq_forward_backward(m, val_data, gl, grad, &fb_bn2);
                    for (size_t i = 0; i < m->n_params; i++) fisher[i] = grad[i] * grad[i];
                }
                free(grad);
            }
            rc = wubu_scale_fold_ffn(m, dec->target_ffn, cfg, fisher,
                                     have_val ? val_data : NULL,
                                     have_val ? val_len : 0u, &fr);
            free(fisher);
            break;
        }
        case WUBU_SCALE_SHRINK_BALL: {
            WuBuMergeReport mr;
            memset(&mr, 0, sizeof(mr));
            rc = (have_val ? wubu_scale_merge_ball_best(m, cfg, val_data, val_len, &mr)
                           : wubu_scale_merge_ball(m, UINT32_MAX, cfg, &mr));
            break;
        }
        default:
            rc = 0;
            break;
    }
    if (rc != 0) {
        wubu_free(m);
        *m = snap;
        eff.kind = WUBU_SCALE_HOLD;
        snprintf(eff.reason, sizeof(eff.reason), "morphism rejected (rc=%d) -> rollback", rc);
        if (out_effective) *out_effective = eff;
        return 0;
    }
    /* Exact growth morphisms must preserve the function; reject any drift. */
    if (have_val && cfg->logit_parity_tol > 0.0 &&
        (dec->kind == WUBU_SCALE_GROW_BALL || dec->kind == WUBU_SCALE_GROW_FFN)) {
        size_t n = scale_min_size(val_len, (size_t)m->cfg.ctx_len);
        double delta = 0.0;
        if (n > 0u &&
            wubu_scale_logits_delta(&snap, m, val_data, n, &delta) == 0 &&
            delta > cfg->logit_parity_tol) {
            wubu_free(m);
            *m = snap;
            eff.kind = WUBU_SCALE_HOLD;
            snprintf(eff.reason, sizeof(eff.reason),
                     "parity guard rejected (delta %.3e > %.3e) -> rollback",
                     delta, cfg->logit_parity_tol);
            if (out_effective) *out_effective = eff;
            return 0;
        }
    }
    if (have_val && cfg->interior_bound > 0.0)
        (void)wubu_scale_clamp_interior(m, val_data, val_len, cfg->interior_bound);

    if (have_val) {
        double bpc1 = 0.0, bn21 = 0.0;
        (void)wubu_scale_eval_bpc(m, val_data, val_len, &bpc1, &bn21);
        if (bpc1 - bpc0 > cfg->max_bpc_delta) {
            wubu_free(m);
            *m = snap;
            eff.kind = WUBU_SCALE_HOLD;
            snprintf(eff.reason, sizeof(eff.reason),
                     "BPC guard rejected (%.4f -> %.4f, delta %.4f > %.4f) -> rollback",
                     bpc0, bpc1, bpc1 - bpc0, cfg->max_bpc_delta);
            if (out_effective) *out_effective = eff;
            return 0;
        }
        eff.params_after = m->n_params;
        if (out_effective) *out_effective = eff;
        wubu_model_snapshot_free(&snap);
        return 0;
    }
    eff.params_after = m->n_params;
    if (out_effective) *out_effective = eff;
    wubu_model_snapshot_free(&snap);
    return 0;
}
