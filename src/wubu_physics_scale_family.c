/*
 * wubu_physics_scale_family.c -- Model-family target planning and driver.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * Unified model-family target planning + grow/shrink round-trip driver
 * ===================================================================== */

static uint32_t family_ff_step(const WuBuScaleConfig *cfg)
{
    uint32_t step = (cfg && cfg->ffn_step > 0u) ? cfg->ffn_step : 16u;
    step = ((step + 7u) / 8u) * 8u;
    if (step < 8u) step = 8u;
    return step;
}

static uint32_t family_ff_floor(const WuBuScaleConfig *cfg)
{
    uint32_t floor_ff = (cfg && cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;
    floor_ff = ((floor_ff + 7u) / 8u) * 8u;
    if (floor_ff < 8u) floor_ff = 8u;
    return floor_ff;
}

static size_t family_distance(size_t a, size_t b)
{
    return (a >= b) ? (a - b) : (b - a);
}

static uint32_t family_best_ff_for_params(const WuBuConfig *base,
                                          uint32_t layers, uint32_t loops,
                                          size_t target, uint32_t step,
                                          uint32_t anchor_ff, uint32_t min_ff,
                                          uint32_t max_ff, int direction,
                                          size_t *out_params)
{
    WuBuConfig c = *base;
    c.n_layers = layers;
    c.n_loops = loops;
    c.d_ff = anchor_ff;
    size_t p0 = wubu_count_params(&c);
    c.d_ff = anchor_ff + 8u;
    size_t p1 = wubu_count_params(&c);
    if (p1 <= p0) {
        if (out_params) *out_params = p0;
        return anchor_ff;
    }

    /* FFN width enters the parameter count linearly, so solve analytically
     * for the closest quantum, then verify the neighbouring candidates. */
    double slope = (double)(p1 - p0) / 8.0;
    double ideal = (double)anchor_ff + ((double)target - (double)p0) / slope;
    if (direction > 0 && ideal < (double)anchor_ff) ideal = (double)anchor_ff;
    if (direction < 0 && ideal > (double)anchor_ff) ideal = (double)anchor_ff;
    if (ideal < (double)min_ff) ideal = (double)min_ff;
    if (ideal > (double)max_ff) ideal = (double)max_ff;

    double rel = (ideal - (double)anchor_ff) / (double)step;
    long long k = (rel >= 0.0) ? (long long)llround(rel) : -(long long)llround(-rel);
    uint32_t cand = anchor_ff;
    if (k >= 0) {
        size_t f = (size_t)anchor_ff + (size_t)k * (size_t)step;
        if (f > max_ff) f = max_ff;
        cand = (uint32_t)f;
    } else {
        size_t d = (size_t)(-k) * (size_t)step;
        cand = (d >= anchor_ff) ? min_ff : (uint32_t)(anchor_ff - (uint32_t)d);
        if (cand < min_ff) cand = min_ff;
    }
    if (direction > 0 && cand < anchor_ff) cand = anchor_ff;
    if (direction < 0 && cand > anchor_ff) cand = anchor_ff;

    uint32_t candidates[6];
    int nc = 0;
    candidates[nc++] = anchor_ff;
    candidates[nc++] = cand;
    if (cand <= UINT32_MAX - step && cand + step <= max_ff) candidates[nc++] = cand + step;
    if (cand >= step && cand - step >= min_ff) candidates[nc++] = cand - step;
    candidates[nc++] = min_ff;
    if (max_ff != UINT32_MAX) candidates[nc++] = max_ff;

    uint32_t best_f = anchor_ff;
    size_t best_p = p0;
    size_t best_dist = family_distance(p0, target);
    for (int i = 0; i < nc; i++) {
        uint32_t f = candidates[i];
        if (f < min_ff || f > max_ff || (f % 8u) != 0u) continue;
        c.d_ff = f;
        size_t p = wubu_count_params(&c);
        size_t dist = family_distance(p, target);
        if (dist < best_dist || (dist == best_dist && f == anchor_ff)) {
            best_f = f;
            best_p = p;
            best_dist = dist;
        }
    }
    if (out_params) *out_params = best_p;
    return best_f;
}

int wubu_scale_plan_family(const WuBuModel *m, const WuBuScaleConfig *cfg,
                           uint32_t target_layers, uint32_t target_ff,
                           uint32_t target_loops, size_t target_params,
                           WuBuFamilyPlan *out)
{
    if (!m || !out) return -1;
    memset(out, 0, sizeof(*out));

    const WuBuConfig base = m->cfg;
    const uint32_t cur_l = base.n_layers;
    const uint32_t cur_f = base.d_ff;
    const uint32_t cur_k = base.n_loops ? base.n_loops : 1u;
    const uint32_t step = family_ff_step(cfg);
    const uint32_t floor_ff = family_ff_floor(cfg);
    const double tolerance = (cfg && cfg->target_tolerance >= 0.0)
                           ? cfg->target_tolerance : 0.0;

    if (target_layers > WUBU_MODEL_MAX_LAYERS) return -2;
    if (target_loops > WUBU_MODEL_MAX_LOOPS) return -2;
    if (target_ff > 0u && (target_ff % 8u) != 0u) return -2;
    if (target_ff > 0u && target_ff < floor_ff) return -2;

    uint32_t plan_l = target_layers ? target_layers : cur_l;
    uint32_t plan_k = target_loops ? target_loops : cur_k;
    uint32_t plan_f = target_ff ? target_ff : cur_f;

    if (target_params > 0u && target_layers == 0u && target_ff == 0u) {
        /* Search layers x FFN for the closest parameter budget.  Growth is
         * monotonic (no shrinking one dimension while growing another), and
         * checkpoints that share physical layers keep the physical layer count
         * fixed because nested-ball growth is intentionally unsupported. */
        const size_t cur_params = wubu_count_params(&base);
        const bool grow = target_params >= cur_params;
        uint32_t lo_l = grow ? cur_l : 1u;
        uint32_t hi_l = grow ? WUBU_MODEL_MAX_LAYERS : cur_l;
        if (base.share_every2 != 0u) { lo_l = cur_l; hi_l = cur_l; }
        uint32_t min_ff = grow ? cur_f : ((floor_ff < cur_f) ? floor_ff : cur_f);
        uint32_t max_ff = grow ? UINT32_MAX : cur_f;
        int direction = grow ? 1 : -1;
        size_t best_dist = family_distance(cur_params, target_params);
        uint32_t best_l = cur_l, best_f = cur_f;
        for (uint32_t l = lo_l; l <= hi_l; l++) {
            size_t cand_p = 0u;
            uint32_t cand_f = family_best_ff_for_params(&base, l, plan_k,
                                                        target_params, step,
                                                        cur_f, min_ff, max_ff,
                                                        direction, &cand_p);
            size_t dist = family_distance(cand_p, target_params);
            uint32_t cand_dl = (l >= cur_l) ? (l - cur_l) : (cur_l - l);
            uint32_t best_dl = (best_l >= cur_l) ? (best_l - cur_l) : (cur_l - best_l);
            if (dist < best_dist ||
                (dist == best_dist && cand_dl < best_dl) ||
                (dist == best_dist && cand_dl == best_dl && cand_f < best_f)) {
                best_dist = dist;
                best_l = l;
                best_f = cand_f;
            }
        }
        plan_l = best_l;
        plan_f = best_f;
    }

    WuBuConfig planned = base;
    planned.n_layers = plan_l;
    planned.d_ff = plan_f;
    planned.n_loops = plan_k;
    size_t predicted = wubu_count_params(&planned);

    out->target_layers = target_layers;
    out->target_ff = target_ff;
    out->target_loops = target_loops;
    out->target_params = target_params;
    out->tolerance = tolerance;
    out->planned_layers = plan_l;
    out->planned_ff = plan_f;
    out->planned_loops = plan_k;
    out->predicted_params = predicted;
    out->relative_error = (target_params > 0u)
        ? (double)family_distance(predicted, target_params) / (double)target_params
        : 0.0;
    out->within_tolerance = (target_params == 0u) ||
                            (out->relative_error <= tolerance + 1e-12);
    (void)cur_k;
    return 0;
}

static int family_model_finite(const WuBuModel *m)
{
    if (!m || !m->params || m->n_params == 0u) return 0;
    for (size_t i = 0; i < m->n_params; i++) {
        if (!isfinite((double)m->params[i])) return 0;
    }
    return 1;
}

static int family_apply_one(WuBuModel *m, WuBuScaleDecisionKind kind,
                            uint32_t target_ff, uint32_t target_layers,
                            uint32_t target_loops, const WuBuScaleConfig *cfg,
                            const uint8_t *val_data, size_t val_len,
                            const uint8_t *probe, size_t probe_len,
                            WuBuFamilyApplyReport *rep)
{
    const bool exact_growth = (kind == WUBU_SCALE_GROW_BALL ||
                               kind == WUBU_SCALE_GROW_FFN);
    const uint32_t loops_before = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    float logits_before[256];
    bool have_before = false;
    if (exact_growth) {
        if (wubu_seq_logits(m, probe, probe_len, loops_before, logits_before) != 0) {
            snprintf(rep->error, sizeof(rep->error),
                     "pre-growth logits failed for kind=%d", (int)kind);
            return -1;
        }
        have_before = true;
    }

    WuBuScaleDecision dec;
    memset(&dec, 0, sizeof(dec));
    dec.kind = kind;
    dec.target_ffn = target_ff;
    dec.target_layers = target_layers;
    dec.target_loops = target_loops;
    dec.params_before = m->n_params;
    dec.params_after = wubu_scale_predicted_params(m, kind, target_ff,
                                                   target_layers, target_loops);

    WuBuScaleDecision eff;
    memset(&eff, 0, sizeof(eff));
    int rc = wubu_scale_apply(m, &dec, cfg, val_data, val_len, &eff);
    if (rc != 0 || eff.kind != kind) {
        rep->ops_rolled_back++;
        snprintf(rep->error, sizeof(rep->error),
                 "morphism %d rejected (%.120s)", (int)kind,
                 eff.reason[0] ? eff.reason : "guard rollback");
        return -2;
    }
    rep->ops_applied++;
    if (kind == WUBU_SCALE_GROW_LOOP || kind == WUBU_SCALE_GROW_FFN ||
        kind == WUBU_SCALE_GROW_BALL) rep->grow_ops++;
    else rep->shrink_ops++;

    if (have_before) {
        float logits_after[256];
        if (wubu_seq_logits(m, probe, probe_len, loops_before, logits_after) != 0) {
            snprintf(rep->error, sizeof(rep->error),
                     "post-growth logits failed for kind=%d", (int)kind);
            return -3;
        }
        double mx = 0.0;
        for (int i = 0; i < 256; i++) {
            double d = fabs((double)logits_before[i] - (double)logits_after[i]);
            if (d > mx) mx = d;
        }
        if (!isfinite(mx)) {
            snprintf(rep->error, sizeof(rep->error),
                     "non-finite logits parity for kind=%d", (int)kind);
            return -4;
        }
        if (mx > rep->growth_logits_max_abs) rep->growth_logits_max_abs = mx;
    }
    return 0;
}

int wubu_scale_apply_family(WuBuModel *m, const WuBuFamilyPlan *plan,
                            const WuBuScaleConfig *cfg,
                            const uint8_t *val_data, size_t val_len,
                            WuBuFamilyApplyReport *out)
{
    if (!m || !plan || !cfg || !out) return -1;
    WuBuScaleConfig local_cfg = *cfg;
    local_cfg.mode = WUBU_SCALE_MODE_AUTO;
    cfg = &local_cfg;
    memset(out, 0, sizeof(*out));
    out->target_params = plan->target_params;
    out->layers_before = m->cfg.n_layers;
    out->layers_after = m->cfg.n_layers;
    out->ff_before = m->cfg.d_ff;
    out->ff_after = m->cfg.d_ff;
    out->loops_before = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    out->loops_after = out->loops_before;
    out->d_model = m->cfg.d_model;
    out->n_heads = m->cfg.n_heads;
    out->ctx_len = m->cfg.ctx_len;
    out->params_before = m->n_params;
    out->params_after = m->n_params;

    if (!val_data || val_len <= (size_t)m->cfg.ctx_len + 1u) {
        snprintf(out->error, sizeof(out->error),
                 "family scaling requires validation calibration data > ctx_len");
        return -2;
    }

    WuBuPhysicsTracker tracker;
    wubu_physics_tracker_init(&tracker);
    WuBuPhysicsTelemetry tb;
    memset(&tb, 0, sizeof(tb));
    if (wubu_physics_telemetry(m, val_data, val_len, 256u, 64u, &tracker, &tb) != 0) {
        snprintf(out->error, sizeof(out->error), "pre-scale telemetry failed");
        return -3;
    }
    out->bpc_before = tb.bpc;
    out->max_bn2_before = tb.max_bn2;
    out->effective_rank_before = tb.effective_rank;
    out->null_space_before = tb.null_space_ratio;
    out->fisher_before = tb.fisher_rao_trace;
    {
        double bpc_full = 0.0, bn2_full = 0.0;
        if (wubu_scale_eval_bpc(m, val_data, val_len, &bpc_full, &bn2_full) == 0) {
            out->bpc_before = bpc_full;
            if (bn2_full > out->max_bn2_before) out->max_bn2_before = bn2_full;
        }
    }

    uint8_t probe[32];
    size_t probe_len = (val_len < sizeof(probe)) ? val_len : sizeof(probe);
    if (probe_len > (size_t)m->cfg.ctx_len) probe_len = (size_t)m->cfg.ctx_len;
    if (probe_len < 2u) probe_len = 2u;
    memcpy(probe, val_data, probe_len);

    /* Loop depth first (shared parameters), then nested shells, then FFN
     * tangent width.  Every step goes through the BPC-guarded morphism. */
    uint32_t k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    while (k < plan->planned_loops) {
        if (family_apply_one(m, WUBU_SCALE_GROW_LOOP, 0u, 0u, k + 1u, cfg,
                             val_data, val_len, probe, probe_len, out) != 0)
            return -4;
        k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    }
    while (k > plan->planned_loops) {
        if (family_apply_one(m, WUBU_SCALE_SHRINK_LOOP, 0u, 0u, k - 1u, cfg,
                             val_data, val_len, probe, probe_len, out) != 0)
            return -4;
        k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    }

    while (m->cfg.n_layers < plan->planned_layers) {
        if (family_apply_one(m, WUBU_SCALE_GROW_BALL, 0u, m->cfg.n_layers + 1u,
                             0u, cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -5;
    }
    while (m->cfg.n_layers > plan->planned_layers) {
        if (family_apply_one(m, WUBU_SCALE_SHRINK_BALL, 0u, m->cfg.n_layers - 1u,
                             0u, cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -5;
    }

    if (plan->planned_ff > m->cfg.d_ff) {
        if (family_apply_one(m, WUBU_SCALE_GROW_FFN, plan->planned_ff, 0u, 0u,
                             cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -6;
    } else if (plan->planned_ff < m->cfg.d_ff) {
        if (family_apply_one(m, WUBU_SCALE_SHRINK_FFN, plan->planned_ff, 0u, 0u,
                             cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -6;
    }

    out->layers_after = m->cfg.n_layers;
    out->ff_after = m->cfg.d_ff;
    out->loops_after = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    out->params_after = m->n_params;

    if (out->layers_after != plan->planned_layers ||
        out->ff_after != plan->planned_ff ||
        out->loops_after != plan->planned_loops) {
        snprintf(out->error, sizeof(out->error),
                 "target layout mismatch after morphisms (%uL/%uF/%uK vs %uL/%uF/%uK)",
                 out->layers_after, out->ff_after, out->loops_after,
                 plan->planned_layers, plan->planned_ff, plan->planned_loops);
        return -7;
    }

    WuBuPhysicsTelemetry ta;
    memset(&ta, 0, sizeof(ta));
    if (wubu_physics_telemetry(m, val_data, val_len, 256u, 64u, &tracker, &ta) != 0) {
        snprintf(out->error, sizeof(out->error), "post-scale telemetry failed");
        return -8;
    }
    out->bpc_after = ta.bpc;
    out->max_bn2_after = ta.max_bn2;
    out->effective_rank_after = ta.effective_rank;
    out->null_space_after = ta.null_space_ratio;
    out->fisher_after = ta.fisher_rao_trace;
    out->curvature_velocity_after = ta.curvature_velocity;
    out->shell_redundancy_after = ta.shell_redundancy;
    {
        double bpc_full = 0.0, bn2_full = 0.0;
        if (wubu_scale_eval_bpc(m, val_data, val_len, &bpc_full, &bn2_full) == 0) {
            out->bpc_after = bpc_full;
            if (bn2_full > out->max_bn2_after) out->max_bn2_after = bn2_full;
        }
    }

    if (cfg->interior_bound > 0.0 &&
        (!isfinite(out->max_bn2_after) || out->max_bn2_after >= cfg->interior_bound)) {
        (void)wubu_scale_clamp_interior(m, val_data, val_len, cfg->interior_bound);
        double bpc_clamped = 0.0, bn2_clamped = 0.0;
        if (wubu_scale_eval_bpc(m, val_data, val_len,
                                &bpc_clamped, &bn2_clamped) == 0) {
            out->bpc_after = bpc_clamped;
            out->max_bn2_after = bn2_clamped;
        }
    }

    out->bpc_delta = out->bpc_after - out->bpc_before;
    out->finite = family_model_finite(m) &&
                  isfinite(out->bpc_before) && isfinite(out->bpc_after) &&
                  isfinite(out->max_bn2_before) && isfinite(out->max_bn2_after);
    out->growth_parity_ok = isfinite(out->growth_logits_max_abs) &&
                            out->growth_logits_max_abs <= cfg->parity_tolerance;
    out->bpc_guard_ok = isfinite(out->bpc_delta) &&
                        out->bpc_delta <= cfg->max_bpc_delta + 1e-9;
    out->interior_ok = isfinite(out->max_bn2_after) &&
                       cfg->interior_bound > 0.0 &&
                       out->max_bn2_after < cfg->interior_bound;

    if (!out->finite) {
        snprintf(out->error, sizeof(out->error),
                 "non-finite state after family scaling");
        return -9;
    }
    if (!out->growth_parity_ok) {
        snprintf(out->error, sizeof(out->error),
                 "exact growth parity %.3e > %.3e",
                 out->growth_logits_max_abs, cfg->parity_tolerance);
        return -10;
    }
    if (!out->bpc_guard_ok) {
        snprintf(out->error, sizeof(out->error),
                 "BPC guard failed: %.4f -> %.4f (delta %+.4f > %+.4f)",
                 out->bpc_before, out->bpc_after, out->bpc_delta,
                 cfg->max_bpc_delta);
        return -11;
    }
    if (!out->interior_ok) {
        snprintf(out->error, sizeof(out->error),
                 "interior bound failed: max_bn2 %.4f >= %.4f",
                 out->max_bn2_after, cfg->interior_bound);
        return -12;
    }
    return 0;
}
