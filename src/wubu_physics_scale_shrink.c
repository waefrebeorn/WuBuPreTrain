/*
 * wubu_physics_scale_shrink.c -- Physics-bounded shrink morphisms.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * Physics-bounded shrink morphisms
 * ===================================================================== */

/* Post-fold healing: the reduced FFN has strictly less hidden rank than the
 * teacher, so local tangent matching leaves a small residual that compounds
 * across layers.  Run a short FFN-only Adam calibration against the live
 * sequence loss; all non-FFN parameters and the model's optimizer buffers are
 * left untouched. */
static void scale_heal_folded_ffn(WuBuModel *m, const uint8_t *data, size_t len, int steps,
                                  double target_bpc)
{
    if (!m || !m->params || !data) return;
    const size_t T = (size_t)m->cfg.ctx_len;
    if (T < 2u || len <= T + 1u) return;
    const size_t avail = len - T;
    size_t n_win = avail / T;
    if (n_win < 1u) n_win = 1u;
    const size_t D = (size_t)m->cfg.d_model;
    const size_t F = (size_t)m->cfg.d_ff;
    const size_t ffn_elems = 2u * F * D + D * F;
    const size_t n_tot = m->n_params;
    double *grad = (double *)calloc(n_tot, sizeof(double));
    double *am = (double *)calloc(n_tot, sizeof(double));
    double *av = (double *)calloc(n_tot, sizeof(double));
    if (!grad || !am || !av) { free(grad); free(am); free(av); return; }

    const double lr = 0.003, b1 = 0.9, b2 = 0.999;
    (void)ffn_elems;
    for (int step = 1; step <= steps; step++) {
        if (target_bpc > 0.0 && step > 1 && (step % 5) == 0) {
            double cur_bpc = 1e30, cur_bn2 = 0.0;
            if (wubu_scale_eval_bpc(m, data, len, &cur_bpc, &cur_bn2) == 0 &&
                isfinite(cur_bpc) && cur_bpc <= target_bpc)
                break;
        }
        size_t off = ((size_t)(step - 1) % n_win) * T;
        if (off + T >= len) off = (len > T + 1u) ? (len - T - 1u) : 0u;
        memset(grad, 0, n_tot * sizeof(double));
        double bn2 = 0.0;
        (void)wubu_seq_forward_backward(m, data + off, T, grad, &bn2);
        double bc1 = 1.0 - pow(b1, (double)step);
        double bc2 = 1.0 - pow(b2, (double)step);
        for (size_t l = 0; l < m->cfg.n_layers; l++) {
            const size_t base = m->off_layers + l * m->layer_stride;
            const size_t segs[3] = {
                base + m->lo_w_gate, base + m->lo_w_up, base + m->lo_w_down
            };
            const size_t lens[3] = { F * D, F * D, D * F };
            for (int s = 0; s < 3; s++) {
                for (size_t i = 0; i < lens[s]; i++) {
                    size_t idx = segs[s] + i;
                    double g = grad[idx];
                    if (!isfinite(g)) continue;
                    am[idx] = b1 * am[idx] + (1.0 - b1) * g;
                    av[idx] = b2 * av[idx] + (1.0 - b2) * g * g;
                    double upd = lr * (am[idx] / bc1) / (sqrt(av[idx] / bc2) + 1e-8);
                    if (upd > 0.05) upd = 0.05;
                    if (upd < -0.05) upd = -0.05;
                    m->params[idx] -= (float)upd;
                }
            }
        }
    }
    free(grad); free(am); free(av);
}

int wubu_scale_fold_ffn(WuBuModel *m, uint32_t new_d_ff,
                        const WuBuScaleConfig *cfg,
                        const double *fisher_diag,
                        const uint8_t *calib_data, size_t calib_len,
                        WuBuFoldReport *out)
{
    if (!m || !m->params) return -1;
    const uint32_t F0 = m->cfg.d_ff;
    if (new_d_ff >= F0 || new_d_ff < 8u || (new_d_ff % 8u) != 0u) return -2;
    uint32_t floor_ff = (cfg && cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;
    if (new_d_ff < floor_ff) return -3;
    const double ridge = (cfg && cfg->fold_ridge > 0.0) ? cfg->fold_ridge : 1e-4;
    const double energy_floor = (cfg && cfg->energy_floor > 0.0) ? cfg->energy_floor : 0.0;

    WuBuConfig nc = m->cfg;
    nc.d_ff = new_d_ff;
    if (nc.curv_moe_hidden > 0u) {
        if (nc.curv_moe_experts > 1u && (new_d_ff % nc.curv_moe_experts) == 0u)
            nc.curv_moe_hidden = new_d_ff / nc.curv_moe_experts;
        else
            nc.curv_moe_hidden = 0u;
    }
    if (wubu_validate_config(&nc, NULL, 0u) != 0) return -4;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -5;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -6; }

    ScaleCalib *cal = scale_collect_calib(m, calib_data, calib_len, 128u, 256u);
    if (!cal) { wubu_free(&built); return -7; }

    scale_copy_global_blocks(built.params, &built, m->params, m);
    if (built.opt_m) {
        scale_copy_global_blocks(built.opt_m, &built, m->opt_m, m);
        scale_copy_global_blocks(built.opt_v, &built, m->opt_v, m);
    }
    if (built.opt_muon)
        scale_copy_global_blocks(built.opt_muon, &built, m->opt_muon, m);
    if (built.ema_params)
        scale_copy_global_blocks(built.ema_params, &built, m->ema_params, m);

    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t moe_e = (m->cfg.curv_moe_experts > 1u &&
                            m->lo_moe_proto != SIZE_MAX &&
                            (F0 % m->cfg.curv_moe_experts) == 0u &&
                            (new_d_ff % m->cfg.curv_moe_experts) == 0u)
                         ? m->cfg.curv_moe_experts : 1u;
    const uint32_t Fe0 = F0 / moe_e, Fe1 = new_d_ff / moe_e;
    double e_before = 0.0, e_after = 0.0;
    for (size_t l = 0; l < m->cfg.n_layers; l++) {
        ScaleImpEntry *imp = (ScaleImpEntry *)calloc(F0, sizeof(ScaleImpEntry));
        if (!imp) { scale_free_calib(cal, m->cfg.n_layers); wubu_free(&built); return -7; }
        scale_layer_importance(m, l, fisher_diag, imp);
        qsort(imp, F0, sizeof(ScaleImpEntry), scale_cmp_imp_desc);
        uint32_t *keep = (uint32_t *)calloc(new_d_ff, sizeof(uint32_t));
        uint8_t *chosen = (uint8_t *)calloc(F0, 1u);
        if (!keep || !chosen) {
            free(imp); free(keep); free(chosen); scale_free_calib(cal, m->cfg.n_layers);
            wubu_free(&built); return -7;
        }
        for (uint32_t e = 0; e < moe_e; e++) {
            const uint32_t lo_i = e * Fe0, hi_i = lo_i + Fe0;
            uint32_t got = 0;
            for (uint32_t r = 0; r < F0 && got < Fe1; r++) {
                uint32_t idx = imp[r].idx;
                if (idx >= lo_i && idx < hi_i) {
                    keep[(size_t)e * Fe1 + got] = idx;
                    chosen[idx] = 1u;
                    got++;
                }
            }
        }

        /* If the discarded neurons are exactly zero (relaxed capacity), the
         * kept columns already represent the function bit-for-bit; skip the
         * ridge refit so the fold is exact rather than approximate. */
        bool removed_zero = true;
        {
            const size_t base_l = m->off_layers + l * m->layer_stride;
            const float *g_l = m->params + base_l + m->lo_w_gate;
            const float *u_l = m->params + base_l + m->lo_w_up;
            const float *v_l = m->params + base_l + m->lo_w_down;
            for (uint32_t s = 0; s < F0 && removed_zero; s++) {
                if (chosen[s]) continue;
                for (size_t i = 0; i < D; i++) {
                    if (g_l[(size_t)s * D + i] != 0.0f ||
                        u_l[(size_t)s * D + i] != 0.0f) {
                        removed_zero = false;
                        break;
                    }
                }
                if (!removed_zero) break;
                for (size_t d = 0; d < D; d++) {
                    if (v_l[d * F0 + s] != 0.0f) {
                        removed_zero = false;
                        break;
                    }
                }
            }
        }
        free(chosen);
        if (removed_zero) {
            for (uint32_t a = 1u; a < new_d_ff; a++) {
                uint32_t v = keep[a];
                uint32_t b = a;
                while (b > 0u && keep[b - 1u] > v) {
                    keep[b] = keep[b - 1u];
                    b--;
                }
                keep[b] = v;
            }
        }

        float *w_new = NULL;
        float *wg_new = NULL, *up_new = NULL;
        double ret_l = 1.0, e0_l = 0.0, e1_l = 0.0;
        if (!removed_zero) {
            w_new = (float *)calloc((size_t)new_d_ff * D, sizeof(float));
            if (!w_new) {
                free(imp); free(keep); scale_free_calib(cal, m->cfg.n_layers);
                wubu_free(&built); return -7;
            }
            int frc = scale_ls_fit_down_experts(m, l, &cal[l], keep, new_d_ff,
                                                moe_e, ridge, w_new,
                                                &ret_l, &e0_l, &e1_l);
            if (frc != 0) {
                free(imp); free(keep); free(w_new);
                scale_free_calib(cal, m->cfg.n_layers);
                wubu_free(&built);
                return -8;
            }
            if (ret_l < 0.995) {
                wg_new = (float *)calloc((size_t)new_d_ff * D, sizeof(float));
                up_new = (float *)calloc((size_t)new_d_ff * D, sizeof(float));
                if (!wg_new || !up_new) {
                    free(imp); free(keep); free(w_new); free(wg_new); free(up_new);
                    scale_free_calib(cal, m->cfg.n_layers);
                    wubu_free(&built); return -7;
                }
                int drc = scale_distill_fold_experts(m, l, &cal[l], keep, new_d_ff,
                                                     moe_e, wg_new, up_new, w_new,
                                                     &ret_l, &e0_l, &e1_l);
                if (drc != 0) {
                    free(imp); free(keep); free(w_new); free(wg_new); free(up_new);
                    scale_free_calib(cal, m->cfg.n_layers);
                    wubu_free(&built); return -8;
                }
            }
        }

        ScaleFfnPlan plan;
        memset(&plan, 0, sizeof(plan));
        plan.mode = 2;
        plan.new_F = new_d_ff;
        plan.keep = keep;

        scale_copy_layer(built.params, &built, m->params, m, l, l, &plan);
        if (built.opt_m) {
            scale_copy_layer(built.opt_m, &built, m->opt_m, m, l, l, &plan);
            scale_copy_layer(built.opt_v, &built, m->opt_v, m, l, l, &plan);
        }
        if (built.opt_muon)
            scale_copy_layer(built.opt_muon, &built, m->opt_muon, m, l, l, &plan);
        if (built.ema_params)
            scale_copy_layer(built.ema_params, &built, m->ema_params, m, l, l, &plan);
        if (w_new) {
            const size_t db = built.off_layers + l * built.layer_stride;
            if (wg_new) {
                memcpy(built.params + db + built.lo_w_gate, wg_new,
                       (size_t)new_d_ff * D * sizeof(float));
                memcpy(built.params + db + built.lo_w_up, up_new,
                       (size_t)new_d_ff * D * sizeof(float));
            }
            memcpy(built.params + db + built.lo_w_down, w_new,
                   (size_t)new_d_ff * D * sizeof(float));
            /* The refit W_down (and any distilled gate/up rows) is a fresh
             * parameter block: its historical moments are meaningless, and
             * its EMA shadow starts at the new weights. */
            if (built.opt_m) {
                memset(built.opt_m + db + built.lo_w_down, 0,
                       (size_t)new_d_ff * D * sizeof(float));
                memset(built.opt_v + db + built.lo_w_down, 0,
                       (size_t)new_d_ff * D * sizeof(float));
                if (wg_new) {
                    memset(built.opt_m + db + built.lo_w_gate, 0,
                           (size_t)new_d_ff * D * sizeof(float));
                    memset(built.opt_v + db + built.lo_w_gate, 0,
                           (size_t)new_d_ff * D * sizeof(float));
                    memset(built.opt_m + db + built.lo_w_up, 0,
                           (size_t)new_d_ff * D * sizeof(float));
                    memset(built.opt_v + db + built.lo_w_up, 0,
                           (size_t)new_d_ff * D * sizeof(float));
                }
            }
            if (built.opt_muon) {
                memset(built.opt_muon + db + built.lo_w_down, 0,
                       (size_t)new_d_ff * D * sizeof(float));
                if (wg_new) {
                    memset(built.opt_muon + db + built.lo_w_gate, 0,
                           (size_t)new_d_ff * D * sizeof(float));
                    memset(built.opt_muon + db + built.lo_w_up, 0,
                           (size_t)new_d_ff * D * sizeof(float));
                }
            }
            if (built.ema_params) {
                if (wg_new) {
                    memcpy(built.ema_params + db + built.lo_w_gate, wg_new,
                           (size_t)new_d_ff * D * sizeof(float));
                    memcpy(built.ema_params + db + built.lo_w_up, up_new,
                           (size_t)new_d_ff * D * sizeof(float));
                }
                memcpy(built.ema_params + db + built.lo_w_down, w_new,
                       (size_t)new_d_ff * D * sizeof(float));
            }
        }

        e_before += e0_l;
        e_after += e1_l;
        free(imp); free(keep); free(w_new); free(wg_new); free(up_new);
    }
    scale_free_calib(cal, m->cfg.n_layers);

    double ratio = (e_before > 1e-18) ? (e_after / e_before) : 1.0;
    if (ratio > 1.0) ratio = 1.0;
    if (out) {
        out->retained_energy = ratio;
        out->output_energy_before = e_before;
        out->output_energy_after = e_after;
        out->kept_count = new_d_ff;
        out->removed_count = F0 - new_d_ff;
    }
    if (ratio < energy_floor) {
        wubu_free(&built);
        return -9;
    }
    scale_copy_meta(&built, m);
    wubu_free(m);
    *m = built;
    if (ratio < 0.9995 && calib_data && calib_len > (size_t)built.cfg.ctx_len + 1u)
        scale_heal_folded_ffn(m, calib_data, calib_len, 120, 0.0);
    return 0;
}

int wubu_scale_prune_ffn_naive(WuBuModel *m, uint32_t new_d_ff)
{
    if (!m || !m->params) return -1;
    const uint32_t F0 = m->cfg.d_ff;
    if (new_d_ff >= F0 || new_d_ff < 8u) return -2;
    WuBuConfig nc = m->cfg;
    nc.d_ff = new_d_ff;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -3;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -4; }

    scale_copy_global_blocks(built.params, &built, m->params, m);
    if (built.opt_m) {
        scale_copy_global_blocks(built.opt_m, &built, m->opt_m, m);
        scale_copy_global_blocks(built.opt_v, &built, m->opt_v, m);
    }
    if (built.opt_muon)
        scale_copy_global_blocks(built.opt_muon, &built, m->opt_muon, m);
    if (built.ema_params)
        scale_copy_global_blocks(built.ema_params, &built, m->ema_params, m);
    for (size_t l = 0; l < m->cfg.n_layers; l++) {
        ScaleImpEntry *imp = (ScaleImpEntry *)calloc(F0, sizeof(ScaleImpEntry));
        uint32_t *keep = (uint32_t *)calloc(new_d_ff, sizeof(uint32_t));
        if (!imp || !keep) { free(imp); free(keep); wubu_free(&built); return -5; }
        scale_layer_importance(m, l, NULL, imp);
        qsort(imp, F0, sizeof(ScaleImpEntry), scale_cmp_imp_desc);
        const uint32_t moe_e = (m->cfg.curv_moe_experts > 1u &&
                                m->lo_moe_proto != SIZE_MAX &&
                                (F0 % m->cfg.curv_moe_experts) == 0u &&
                                (new_d_ff % m->cfg.curv_moe_experts) == 0u)
                             ? m->cfg.curv_moe_experts : 1u;
        const uint32_t Fe0 = F0 / moe_e, Fe1 = new_d_ff / moe_e;
        for (uint32_t e = 0; e < moe_e; e++) {
            const uint32_t lo_i = e * Fe0, hi_i = lo_i + Fe0;
            uint32_t got = 0;
            for (uint32_t r = 0; r < F0 && got < Fe1; r++) {
                uint32_t idx = imp[r].idx;
                if (idx >= lo_i && idx < hi_i) keep[(size_t)e * Fe1 + got++] = idx;
            }
        }
        /* Keep surviving neurons in canonical ascending order so a fold that
         * removes only relaxed (zero) neurons is bit-for-bit exact. */
        for (uint32_t a = 1u; a < new_d_ff; a++) {
            uint32_t v = keep[a];
            uint32_t b = a;
            while (b > 0u && keep[b - 1u] > v) {
                keep[b] = keep[b - 1u];
                b--;
            }
            keep[b] = v;
        }
        ScaleFfnPlan plan;
        memset(&plan, 0, sizeof(plan));
        plan.mode = 2;
        plan.new_F = new_d_ff;
        plan.keep = keep;
        plan.rem = NULL;
        plan.coef = NULL;
        plan.n_removed = 0;
        scale_copy_layer(built.params, &built, m->params, m, l, l, &plan);
        if (built.opt_m) {
            scale_copy_layer(built.opt_m, &built, m->opt_m, m, l, l, &plan);
            scale_copy_layer(built.opt_v, &built, m->opt_v, m, l, l, &plan);
        }
        if (built.opt_muon)
            scale_copy_layer(built.opt_muon, &built, m->opt_muon, m, l, l, &plan);
        if (built.ema_params)
            scale_copy_layer(built.ema_params, &built, m->ema_params, m, l, l, &plan);
        free(imp); free(keep);
    }
    scale_copy_meta(&built, m);
    wubu_free(m);
    *m = built;
    return 0;
}

double scale_layer_residual_energy(const WuBuModel *m, size_t l)
{
    const size_t D = (size_t)m->cfg.d_model;
    const size_t F = (size_t)m->cfg.d_ff;
    const size_t b = m->off_layers + l * m->layer_stride;
    const float *lp = m->params + b;
    double e = 0.0;
    for (size_t i = 0; i < D * D; i++) e += (double)lp[m->lo_w_out + i] * (double)lp[m->lo_w_out + i];
    for (size_t i = 0; i < D * F; i++) e += (double)lp[m->lo_w_down + i] * (double)lp[m->lo_w_down + i];
    if (m->cfg.attn_window > 0u)
        for (size_t i = 0; i < D * D; i++) e += (double)lp[m->lo_w_o + i] * (double)lp[m->lo_w_o + i];
    if (m->cfg.delta_mem != 0u) {
        size_t DR = (size_t)m->cfg.n_heads * scale_delta_rank(&m->cfg);
        for (size_t i = 0; i < D * DR; i++) e += (double)lp[m->lo_delta_wo + i] * (double)lp[m->lo_delta_wo + i];
    }
    return e;
}

int wubu_scale_merge_ball(WuBuModel *m, uint32_t layer,
                          const WuBuScaleConfig *cfg,
                          WuBuMergeReport *out)
{
    if (!m || !m->params) return -1;
    if (m->cfg.n_layers <= 1u) return -2;
    if (m->cfg.share_every2 != 0u) return -3;
    if (m->cfg.curv_delta_res != 0u) return -4;

    const uint32_t L0 = m->cfg.n_layers;
    uint32_t victim = layer;
    if (victim == UINT32_MAX) {
        double best = 1e300;
        victim = 0u;
        for (uint32_t l = 0; l < L0; l++) {
            double e = scale_layer_residual_energy(m, l);
            if (l == 0u || e < best) { best = e; victim = l; }
        }
    }
    if (victim >= L0) return -5;

    const double c_parent0 = wubu_layer_curvature(m, victim > 0u ? victim - 1u : 0u);
    const double c_child = wubu_layer_curvature(m, victim);
    /* Geodesic (Mobius) gyro-composition of nested shells through their
     * ball radii R = c^{-1/2}: fusing an inner shell into its parent
     * expands the outer ball radius R_fused = R_parent + R_child. */
    const double r_parent = 1.0 / sqrt((c_parent0 > 1e-12) ? c_parent0 : 1e-12);
    const double r_child = 1.0 / sqrt((c_child > 1e-12) ? c_child : 1e-12);
    double c_fused = 1.0 / ((r_parent + r_child) * (r_parent + r_child));
    {
        double fl = scale_curv_floor(&m->cfg, victim > 0u ? victim - 1u : 0u);
        if (c_fused < fl * 1.0001) c_fused = fl * 1.0001;
    }
    double e_child = scale_layer_residual_energy(m, victim);
    double e_parent = scale_layer_residual_energy(m, victim > 0u ? victim - 1u : 0u);
    double near_identity = e_child / (e_parent + e_child + 1e-18);
    double absorb_base = (cfg && cfg->merge_absorb >= 0.0)
                       ? scale_clamp_d(cfg->merge_absorb, 0.0, 1.0) : 1.0;
    const double absorb = absorb_base * scale_clamp_d(near_identity, 0.0, 1.0);

    WuBuConfig nc = m->cfg;
    nc.n_layers = L0 - 1u;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -6;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -7; }

    uint32_t layer_map[WUBU_MODEL_MAX_LAYERS];
    for (uint32_t l = 0; l < nc.n_layers; l++) {
        uint32_t old = (l < victim) ? l : (l + 1u);
        layer_map[l] = old;
    }
    ScaleFfnPlan same;
    memset(&same, 0, sizeof(same));
    scale_copy_model_arrays(built.params, &built, m->params, m, layer_map, nc.n_layers, &same);
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, layer_map, nc.n_layers, &same);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, layer_map, nc.n_layers, &same);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m,
                                layer_map, nc.n_layers, &same);
    if (built.ema_params)
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m,
                                layer_map, nc.n_layers, &same);

    const uint32_t parent = (victim > 0u) ? (victim - 1u) : 0u;
    const size_t D = (size_t)built.cfg.d_model;
    const size_t F = (size_t)built.cfg.d_ff;
    float *pl = built.params + built.off_layers + (size_t)parent * built.layer_stride;

    /* Absorb the redundant shell's residual projections into the parent. */
    if (absorb > 0.0) {
        const float *src_l = m->params + m->off_layers + (size_t)victim * m->layer_stride;
        for (size_t i = 0; i < D * D; i++)
            pl[built.lo_w_out + i] += (float)(absorb * (double)src_l[m->lo_w_out + i]);
        for (size_t i = 0; i < D * F; i++)
            pl[built.lo_w_down + i] += (float)(absorb * (double)src_l[m->lo_w_down + i]);
        if (built.cfg.attn_window > 0u)
            for (size_t i = 0; i < D * D; i++)
                pl[built.lo_w_o + i] += (float)(absorb * (double)src_l[m->lo_w_o + i]);
        if (built.cfg.delta_mem != 0u) {
            size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
            for (size_t i = 0; i < D * DR; i++)
                pl[built.lo_delta_wo + i] += (float)(absorb * (double)src_l[m->lo_delta_wo + i]);
        }
    }

    /* Möbius gyro-composition of shell curvatures. */
    pl[built.lo_alpha_c] = (float)scale_alpha_from_c(&built.cfg, c_fused, parent);
    if (built.cfg.per_head_curv != 0u) {
        const float *src_l = m->params + m->off_layers + (size_t)victim * m->layer_stride;
        const float *src_p = m->params + m->off_layers + (size_t)(victim > 0u ? victim - 1u : 0u) * m->layer_stride;
        for (uint32_t h = 0; h < built.cfg.n_heads; h++) {
            double cp = scale_c_from_alpha(&m->cfg, (double)src_p[m->lo_alpha_c_heads + h], parent);
            double cc = scale_c_from_alpha(&m->cfg, (double)src_l[m->lo_alpha_c_heads + h], victim);
            double rp = 1.0 / sqrt((cp > 1e-12) ? cp : 1e-12);
            double rc = 1.0 / sqrt((cc > 1e-12) ? cc : 1e-12);
            double cf = 1.0 / ((rp + rc) * (rp + rc));
            double flh = scale_curv_floor(&built.cfg, parent);
            if (cf < flh * 1.0001) cf = flh * 1.0001;
            pl[built.lo_alpha_c_heads + h] = (float)scale_alpha_from_c(&built.cfg, cf, parent);
        }
    }

    /* The parent's absorbed projections and fused curvature are fresh
     * parameters: sync its EMA shadow and clear stale moments there. */
    {
        const size_t pb = built.off_layers + (size_t)parent * built.layer_stride;
        if (built.ema_params)
            memcpy(built.ema_params + pb, built.params + pb,
                   built.layer_stride * sizeof(float));
        if (built.opt_m) {
            memset(built.opt_m + pb + built.lo_w_out, 0, D * D * sizeof(float));
            memset(built.opt_v + pb + built.lo_w_out, 0, D * D * sizeof(float));
            memset(built.opt_m + pb + built.lo_w_down, 0, D * F * sizeof(float));
            memset(built.opt_v + pb + built.lo_w_down, 0, D * F * sizeof(float));
            if (built.cfg.attn_window > 0u) {
                memset(built.opt_m + pb + built.lo_w_o, 0, D * D * sizeof(float));
                memset(built.opt_v + pb + built.lo_w_o, 0, D * D * sizeof(float));
            }
            if (built.cfg.delta_mem != 0u) {
                size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
                memset(built.opt_m + pb + built.lo_delta_wo, 0, D * DR * sizeof(float));
                memset(built.opt_v + pb + built.lo_delta_wo, 0, D * DR * sizeof(float));
            }
        }
        if (built.opt_muon) {
            memset(built.opt_muon + pb + built.lo_w_out, 0, D * D * sizeof(float));
            memset(built.opt_muon + pb + built.lo_w_down, 0, D * F * sizeof(float));
            if (built.cfg.attn_window > 0u)
                memset(built.opt_muon + pb + built.lo_w_o, 0, D * D * sizeof(float));
            if (built.cfg.delta_mem != 0u) {
                size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
                memset(built.opt_muon + pb + built.lo_delta_wo, 0, D * DR * sizeof(float));
            }
        }
    }

    scale_copy_meta(&built, m);
    const size_t params_before = m->n_params;
    const size_t params_after = built.n_params;
    wubu_free(m);
    *m = built;

    if (out) {
        out->removed_layer = victim;
        out->curvature_before = c_parent0;
        out->curvature_after = c_fused;
        out->absorbed_scale = absorb;
        out->params_before = params_before;
        out->params_after = params_after;
    }
    return 0;
}

int wubu_scale_merge_ball_best(WuBuModel *m,
                               const WuBuScaleConfig *cfg,
                               const uint8_t *val_data, size_t val_len,
                               WuBuMergeReport *out)
{
    if (!m || !m->params) return -1;
    if (!val_data || val_len <= (size_t)m->cfg.ctx_len + 1u)
        return wubu_scale_merge_ball(m, UINT32_MAX, cfg, out);
    WuBuModel base;
    if (wubu_model_snapshot_alloc(&base, m) != 0) return -2;
    WuBuModel best;
    memset(&best, 0, sizeof(best));
    bool have_best = false;
    double best_bpc = 1e300;
    WuBuMergeReport best_rep;
    memset(&best_rep, 0, sizeof(best_rep));
    for (uint32_t l = 1u; l < m->cfg.n_layers; l++) {
        WuBuModel trial;
        if (wubu_model_snapshot_alloc(&trial, &base) != 0) continue;
        WuBuMergeReport mr;
        memset(&mr, 0, sizeof(mr));
        int rc = wubu_scale_merge_ball(&trial, l, cfg, &mr);
        if (rc == 0) {
            if (cfg && cfg->interior_bound > 0.0)
                (void)wubu_scale_clamp_interior(&trial, val_data, val_len, cfg->interior_bound);
            double bpc = 1e30, bn2 = 0.0;
            if (wubu_scale_eval_bpc(&trial, val_data, val_len, &bpc, &bn2) == 0 &&
                bpc < best_bpc) {
                best_bpc = bpc;
                best_rep = mr;
                if (have_best) wubu_free(&best);
                best = trial;
                have_best = true;
                continue;
            }
        }
        wubu_free(&trial);
    }
    wubu_model_snapshot_free(&base);
    if (!have_best) return -3;
    double pre_bpc = 1e30, pre_bn2 = 0.0;
    if (wubu_scale_eval_bpc(m, val_data, val_len, &pre_bpc, &pre_bn2) != 0 ||
        !isfinite(pre_bpc))
        pre_bpc = 0.0;
    wubu_free(m);
    *m = best;
    if (val_len > (size_t)m->cfg.ctx_len + 1u)
        scale_heal_folded_ffn(m, val_data, val_len, 60, pre_bpc);
    if (out) *out = best_rep;
    return 0;
}
