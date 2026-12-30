/*
 * wubu_physics_scale_grow.c -- Exact function-preserving growth morphisms.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int wubu_scale_nest_ball(WuBuModel *m, const WuBuScaleConfig *cfg,
                         double *out_logit_delta)
{
    (void)cfg;
    if (!m || !m->params) return -1;
    if (m->cfg.n_layers >= WUBU_MODEL_MAX_LAYERS) return -2;
    if (m->cfg.share_every2 != 0u) return -3;

    WuBuConfig nc = m->cfg;
    nc.n_layers = m->cfg.n_layers + 1u;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -4;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -5; }

    const uint32_t L0 = m->cfg.n_layers;
    uint32_t layer_map[WUBU_MODEL_MAX_LAYERS];
    for (uint32_t l = 0; l < L0; l++) layer_map[l] = l;
    ScaleFfnPlan same;
    memset(&same, 0, sizeof(same));
    scale_copy_model_arrays(built.params, &built, m->params, m, layer_map, L0, &same);
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, layer_map, L0, &same);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, layer_map, L0, &same);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m, layer_map, L0, &same);
    if (built.ema_params)
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m,
                                layer_map, L0, &same);

    /* New shell: inherit the last shell's input path, zero all output paths. */
    scale_copy_layer(built.params, &built, m->params, m, L0, L0 - 1u, &same);
    const size_t D = (size_t)built.cfg.d_model;
    const size_t F = (size_t)built.cfg.d_ff;
    float *nl = built.params + built.off_layers + (size_t)L0 * built.layer_stride;
    memset(nl + built.lo_w_out, 0, D * D * sizeof(float));
    memset(nl + built.lo_w_down, 0, D * F * sizeof(float));
    if (built.cfg.attn_window > 0u)
        memset(nl + built.lo_w_o, 0, D * D * sizeof(float));
    if (built.cfg.delta_mem != 0u) {
        size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
        memset(nl + built.lo_delta_wo, 0, D * DR * sizeof(float));
    }

    /* GradMax-aligned input tangent directions from the embedding covariance. */
    double *cov = scale_embedding_cov(m);
    double *dir = (double *)calloc(D, sizeof(double));
    double *gdir = (double *)calloc(D, sizeof(double));
    if (cov && dir && gdir) {
        if (scale_top_eigenvector(cov, D, dir) == 0) {
            double rms_w = 0.0;
            const float *prev = m->params + m->off_layers + (size_t)(L0 - 1u) * m->layer_stride;
            const float *pin = prev + m->lo_w_in;
            for (size_t i = 0; i < D * D; i++) rms_w += (double)pin[i] * (double)pin[i];
            rms_w = sqrt(rms_w / (double)(D * D));
            if (rms_w < 1e-6) rms_w = 1.0 / sqrt((double)D);
            uint64_t st = 0x11ULL + (uint64_t)L0;
            for (size_t rows = 0; rows < D; rows++) {
                double sign = (rows & 1u) ? -1.0 : 1.0;
                for (size_t i = 0; i < D; i++)
                    nl[built.lo_w_in + rows * D + i] =
                        (float)(sign * rms_w * sqrt((double)D) * dir[i] +
                                0.02 * rms_w * scale_urand(&st));
            }
            scale_gradmax_rows(nl + built.lo_w_gate, F, D, dir, rms_w, st + 1u);
            scale_gradmax_rows(nl + built.lo_w_up, F, D, dir, rms_w, st + 2u);
            (void)gdir;
        }
    }
    free(cov); free(dir); free(gdir);

    /* New nested shell curvature: two times the shell floor, inverted to alpha. */
    double c_target = 2.0 * scale_curv_floor(&built.cfg, L0);
    nl[built.lo_alpha_c] = (float)scale_alpha_from_c(&built.cfg, c_target, L0);
    if (built.cfg.per_head_curv != 0u) {
        for (uint32_t h = 0; h < built.cfg.n_heads; h++) {
            double frac = (built.cfg.n_heads > 1u)
                        ? ((double)h / (double)(built.cfg.n_heads - 1u)) : 0.5;
            double ch = c_target * (0.75 + 0.5 * frac);
            nl[built.lo_alpha_c_heads + h] =
                (float)scale_alpha_from_c(&built.cfg, ch, L0);
        }
    }
    /* Zero new-shell optimizer moments; the fresh EMA shadow starts at the
     * new shell's own parameters. */
    if (built.opt_m) {
        const size_t mb = built.off_layers + (size_t)L0 * built.layer_stride;
        memset(built.opt_m + mb, 0, built.layer_stride * sizeof(float));
        memset(built.opt_v + mb, 0, built.layer_stride * sizeof(float));
    }
    if (built.opt_muon) {
        const size_t mb = built.off_layers + (size_t)L0 * built.layer_stride;
        memset(built.opt_muon + mb, 0, built.layer_stride * sizeof(float));
    }
    if (built.ema_params) {
        const size_t mb = built.off_layers + (size_t)L0 * built.layer_stride;
        memcpy(built.ema_params + mb, built.params + mb,
               built.layer_stride * sizeof(float));
    }

    scale_copy_meta(&built, m);
    double delta = scale_internal_probe_delta(m, &built);
    if (out_logit_delta) *out_logit_delta = delta;
    wubu_free(m);
    *m = built;
    return 0;
}

int wubu_scale_widen_ffn(WuBuModel *m, uint32_t new_d_ff,
                         const WuBuScaleConfig *cfg,
                         double *out_logit_delta)
{
    (void)cfg;
    if (!m || !m->params) return -1;
    const uint32_t F0 = m->cfg.d_ff;
    if (new_d_ff == F0) {
        if (out_logit_delta) *out_logit_delta = 0.0;
        return 0;
    }
    if (new_d_ff < F0 || (new_d_ff % 8u) != 0u) return -2;

    WuBuConfig nc = m->cfg;
    nc.d_ff = new_d_ff;
    if (wubu_validate_config(&nc, NULL, 0u) != 0) return -3;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -4;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -5; }

    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t add = new_d_ff - F0;
    float *fill_gate = (float *)calloc((size_t)add * D, sizeof(float));
    float *fill_up = (float *)calloc((size_t)add * D, sizeof(float));
    double *cov = scale_embedding_cov(m);
    double *dir = (double *)calloc(D, sizeof(double));
    if (fill_gate && fill_up && cov && dir && scale_top_eigenvector(cov, D, dir) == 0) {
        double rms = 0.0;
        const float *g0 = m->params + m->off_layers + m->lo_w_gate;
        for (size_t i = 0; i < (size_t)F0 * D; i++) rms += (double)g0[i] * (double)g0[i];
        rms = sqrt(rms / (double)((size_t)F0 * D));
        if (rms < 1e-6) rms = 1.0 / sqrt((double)D);
        scale_gradmax_rows(fill_gate, add, D, dir, rms, 0x7717ULL);
        scale_gradmax_rows(fill_up, add, D, dir, rms, 0x9923ULL);
    }
    free(cov); free(dir);

    ScaleFfnPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.mode = 1;
    plan.new_F = new_d_ff;
    plan.fill_gate = fill_gate;
    plan.fill_up = fill_up;

    scale_copy_model_arrays(built.params, &built, m->params, m, NULL, m->cfg.n_layers, &plan);
    ScaleFfnPlan p2 = plan;
    p2.fill_gate = NULL;
    p2.fill_up = NULL;
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, NULL, m->cfg.n_layers, &p2);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, NULL, m->cfg.n_layers, &p2);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m, NULL,
                                m->cfg.n_layers, &p2);
    if (built.ema_params) {
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m, NULL,
                                m->cfg.n_layers, &p2);
        /* Newly added FFN rows/columns shadow their fresh parameters. */
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            const size_t db = built.off_layers + (size_t)l * built.layer_stride;
            const size_t add = (size_t)new_d_ff - (size_t)F0;
            memcpy(built.ema_params + db + built.lo_w_gate + (size_t)F0 * D,
                   built.params + db + built.lo_w_gate + (size_t)F0 * D,
                   add * D * sizeof(float));
            memcpy(built.ema_params + db + built.lo_w_up + (size_t)F0 * D,
                   built.params + db + built.lo_w_up + (size_t)F0 * D,
                   add * D * sizeof(float));
            for (size_t d = 0; d < D; d++)
                memcpy(built.ema_params + db + built.lo_w_down + d * new_d_ff + F0,
                       built.params + db + built.lo_w_down + d * new_d_ff + F0,
                       add * sizeof(float));
        }
    }
    free(fill_gate); free(fill_up);

    scale_copy_meta(&built, m);
    double delta = scale_internal_probe_delta(m, &built);
    if (out_logit_delta) *out_logit_delta = delta;
    wubu_free(m);
    *m = built;
    return 0;
}

int wubu_scale_spin_loop(WuBuModel *m, uint32_t new_loops)
{
    if (!m || !m->params) return -1;
    if (new_loops > WUBU_MODEL_MAX_LOOPS) return -2;
    if (new_loops < 1u) new_loops = 1u;
    if (new_loops == m->cfg.n_loops) return 0;

    /* Loop depth alone adds no static parameters unless loop-attention mixing
     * is active; in that case rebuild the layout-aware parameter store. */
    if (m->off_loop_res_w == SIZE_MAX && m->cfg.loop_attn_res == 0u) {
        m->cfg.n_loops = new_loops;
        return 0;
    }

    WuBuConfig nc = m->cfg;
    nc.n_loops = new_loops;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -3;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -4; }
    ScaleFfnPlan same;
    memset(&same, 0, sizeof(same));
    scale_copy_model_arrays(built.params, &built, m->params, m, NULL, m->cfg.n_layers, &same);
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, NULL, m->cfg.n_layers, &same);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, NULL, m->cfg.n_layers, &same);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m, NULL,
                                m->cfg.n_layers, &same);
    if (built.ema_params)
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m, NULL,
                                m->cfg.n_layers, &same);
    scale_copy_meta(&built, m);
    wubu_free(m);
    *m = built;
    return 0;
}

int wubu_scale_relax_loop(WuBuModel *m, uint32_t new_loops)
{
    if (new_loops < 1u) new_loops = 1u;
    return wubu_scale_spin_loop(m, new_loops);
}
