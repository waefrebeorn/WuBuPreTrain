/*
 * wubu_physics_scale_eval.c -- Interior closure and held-out BPC guards.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * Interior closure + BPC guards
 * ===================================================================== */

int wubu_scale_eval_bpc(const WuBuModel *m,
                        const uint8_t *data, size_t data_len,
                        double *out_bpc, double *out_max_bn2)
{
    if (!m || !data || data_len <= (size_t)m->cfg.ctx_len + 1u) return -1;
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes_nograd(m, data, data_len, 4, &ev) != 0) return -2;
    if (out_bpc) *out_bpc = ev.bpc;
    if (out_max_bn2) {
        double bn2 = 0.0;
        size_t T = (size_t)m->cfg.ctx_len;
        if (T >= data_len) T = data_len - 1u;
        if (T >= 2u) (void)wubu_probe_geometric_bn2(m, data, T, &bn2);
        *out_max_bn2 = bn2;
    }
    return 0;
}

static double scale_probe_max_bn2(const WuBuModel *m, const uint8_t *data, size_t data_len)
{
    if (!m || !data || data_len < 2u) return 0.0;
    size_t T = (size_t)m->cfg.ctx_len;
    if (T > 32u) T = 32u;
    if (T >= data_len) T = data_len - 1u;
    if (T < 2u) return 0.0;
    double mx = 0.0;
    for (size_t w = 0; w < 2u; w++) {
        size_t off = w * T;
        if (off + T >= data_len) break;
        double bn2 = 0.0;
        if (wubu_probe_geometric_bn2(m, data + off, T, &bn2) == 0 && bn2 > mx) mx = bn2;
    }
    return mx;
}

int wubu_scale_clamp_interior(WuBuModel *m,
                              const uint8_t *data, size_t data_len,
                              double boundary)
{
    if (!m || !data || data_len == 0u) return -1;
    if (boundary <= 0.0) return 0;
    const size_t probe_n = scale_min_size(data_len, 128u);
    for (int it = 0; it < 16; it++) {
        double mx = scale_probe_max_bn2(m, data, probe_n);
        if (mx < boundary) return 0;
        if (it < 8) {
            double factor = scale_clamp_d((boundary * 0.97) / mx, 0.05, 0.99);
            double cum_prev = 0.0;
            for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                float *lp = m->params + m->off_layers + (size_t)l * m->layer_stride;
                double c = wubu_layer_curvature(m, l);
                double fl = scale_curv_floor(&m->cfg, l);
                double cn = (c * factor > fl * 1.0001) ? (c * factor) : (fl * 1.0001);
                double alpha_eff = scale_alpha_from_c(&m->cfg, cn, l);
                if (m->cfg.curv_delta_res != 0u) {
                    lp[m->lo_alpha_c] = (float)(alpha_eff - cum_prev);
                    cum_prev = alpha_eff;
                } else {
                    lp[m->lo_alpha_c] = (float)alpha_eff;
                }
                if (m->cfg.per_head_curv != 0u) {
                    for (uint32_t h = 0; h < m->cfg.n_heads; h++) {
                        double ch = scale_c_from_alpha(&m->cfg, (double)lp[m->lo_alpha_c_heads + h], l);
                        double chn = (ch * factor > fl * 1.0001) ? (ch * factor) : (fl * 1.0001);
                        lp[m->lo_alpha_c_heads + h] =
                            (float)scale_alpha_from_c(&m->cfg, chn, l);
                    }
                }
            }
        } else {
            /* Curvature floor reached: damp residual output projections so
             * the interior ball closure stays strictly below the boundary. */
            const size_t D = (size_t)m->cfg.d_model;
            const size_t F = (size_t)m->cfg.d_ff;
            const double damp = 0.85;
            for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                float *lp = m->params + m->off_layers + (size_t)l * m->layer_stride;
                for (size_t i = 0; i < D * D; i++) lp[m->lo_w_out + i] *= (float)damp;
                for (size_t i = 0; i < D * F; i++) lp[m->lo_w_down + i] *= (float)damp;
                if (m->cfg.attn_window > 0u)
                    for (size_t i = 0; i < D * D; i++) lp[m->lo_w_o + i] *= (float)damp;
                if (m->cfg.delta_mem != 0u) {
                    size_t DR = (size_t)m->cfg.n_heads * scale_delta_rank(&m->cfg);
                    for (size_t i = 0; i < D * DR; i++) lp[m->lo_delta_wo + i] *= (float)damp;
                }
            }
        }
    }
    double mx = scale_probe_max_bn2(m, data, probe_n);
    return (mx < boundary) ? 0 : -1;
}
