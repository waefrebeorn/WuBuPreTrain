/*
 * wubu_physics_scale_calib.c -- FFN importance, calibration and ridge folding.
 */
#include "wubu_physics_scale_internal.h"
#include "wubu_curv_moe.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * FFN neuron importance + ridge fold coefficients
 * ===================================================================== */

int scale_cmp_imp_desc(const void *a, const void *b)
{
    const ScaleImpEntry *x = (const ScaleImpEntry *)a;
    const ScaleImpEntry *y = (const ScaleImpEntry *)b;
    if (x->imp < y->imp) return 1;
    if (x->imp > y->imp) return -1;
    return (x->idx < y->idx) ? -1 : ((x->idx > y->idx) ? 1 : 0);
}

void scale_layer_importance(const WuBuModel *m, size_t l,
                                   const double *fisher_diag,
                                   ScaleImpEntry *entries)
{
    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t F = m->cfg.d_ff;
    const size_t base = m->off_layers + l * m->layer_stride;
    const float *g = m->params + base + m->lo_w_gate;
    const float *u = m->params + base + m->lo_w_up;
    const float *v = m->params + base + m->lo_w_down;
    for (uint32_t j = 0; j < F; j++) {
        double energy = 0.0;
        for (size_t i = 0; i < D; i++) {
            double gv = (double)g[(size_t)j * D + i];
            double uv = (double)u[(size_t)j * D + i];
            energy += gv * gv + uv * uv;
        }
        for (size_t d = 0; d < D; d++) {
            double vv = (double)v[d * F + j];
            energy += vv * vv;
        }
        double fw = 1.0;
        if (fisher_diag) {
            double fs = 0.0;
            for (size_t i = 0; i < D; i++) {
                fs += fisher_diag[base + m->lo_w_gate + (size_t)j * D + i];
                fs += fisher_diag[base + m->lo_w_up + (size_t)j * D + i];
            }
            for (size_t d = 0; d < D; d++)
                fs += fisher_diag[base + m->lo_w_down + d * F + j];
            fw = 1.0 + fs;
        }
        entries[j].idx = j;
        entries[j].imp = energy * fw;
    }
}

static int scale_cholesky_factor(double *A, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j <= i; j++) {
            double s = A[i * n + j];
            for (size_t k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (s <= 1e-14) return -1;
                A[i * n + j] = sqrt(s);
            } else {
                A[i * n + j] = s / A[j * n + j];
            }
        }
    }
    return 0;
}

static void scale_cholesky_solve(const double *L, size_t n, double *b)
{
    for (size_t i = 0; i < n; i++) {
        double s = b[i];
        for (size_t k = 0; k < i; k++) s -= L[i * n + k] * b[k];
        b[i] = s / L[i * n + i];
    }
    for (size_t ii = n; ii-- > 0; ) {
        double s = b[ii];
        for (size_t k = ii + 1; k < n; k++) s -= L[k * n + ii] * b[k];
        b[ii] = s / L[ii * n + ii];
    }
}

static void scale_add_norm_row(ScaleCalib *c, const float *v,
                               const float *norm_w, size_t D)
{
    if (c->rows >= c->cap) return;
    double ss = 0.0;
    for (size_t i = 0; i < D; i++) ss += (double)v[i] * (double)v[i];
    double inv = 1.0 / sqrt(ss / (double)D + 1e-12);
    float *dst = c->x + c->rows * D;
    for (size_t i = 0; i < D; i++) {
        double val = (double)v[i] * inv;
        if (norm_w) val *= (double)norm_w[i];
        dst[i] = (float)val;
    }
    c->rows++;
}

void scale_free_calib(ScaleCalib *cal, size_t n_layers)
{
    if (!cal) return;
    for (size_t l = 0; l < n_layers; l++) {
        free(cal[l].x);
        for (size_t e = 0; e < 8u; e++) free(cal[l].x_exp[e]);
    }
    free(cal);
}

ScaleCalib *scale_collect_calib(const WuBuModel *m,
                                       const uint8_t *data, size_t data_len,
                                       size_t max_tokens, size_t max_rows)
{
    const uint32_t L = m->cfg.n_layers;
    const size_t D = (size_t)m->cfg.d_model;
    ScaleCalib *cal = (ScaleCalib *)calloc(L, sizeof(ScaleCalib));
    if (!cal) return NULL;
    for (uint32_t l = 0; l < L; l++) {
        cal[l].cap = max_rows;
        cal[l].rows = 0u;
        cal[l].x = (float *)calloc(max_rows * D, sizeof(float));
        if (!cal[l].x) { scale_free_calib(cal, L); return NULL; }
    }
    if (!data || data_len < 8u) {
        /* Synthetic fallback calibration on normalized tangent directions. */
        uint64_t st = 0xabcdef12345ULL;
        for (uint32_t l = 0; l < L; l++) {
            const float *ln2 = m->params + m->off_layers + (size_t)l * m->layer_stride + m->lo_ln2;
            size_t n = (max_rows < 32u) ? max_rows : 32u;
            for (size_t r = 0; r < n; r++) {
                for (size_t i = 0; i < D; i++)
                    cal[l].x[cal[l].rows * D + i] = (float)scale_urand(&st);
                cal[l].rows++;
            }
            for (size_t r = 0; r < n; r++) {
                float *row = cal[l].x + r * D;
                double ss = 0.0;
                for (size_t i = 0; i < D; i++) ss += (double)row[i] * (double)row[i];
                double inv = 1.0 / sqrt(ss / (double)D + 1e-12);
                for (size_t i = 0; i < D; i++)
                    row[i] = (float)((double)row[i] * inv * (double)ln2[i]);
            }
        }
        return cal;
    }
    /* Capture the actual per-layer FFN tangent inputs (rmsnorm(x1_l) * ln2)
     * by running the live model forward on calibration windows. */
    float *capbuf = (float *)calloc((size_t)L * max_rows * D, sizeof(float));
    const uint32_t moe_e = (m->cfg.curv_moe_experts > 1u &&
                            m->cfg.curv_moe_experts <= 8u &&
                            m->lo_moe_proto != SIZE_MAX &&
                            (m->cfg.d_ff % m->cfg.curv_moe_experts) == 0u)
                         ? m->cfg.curv_moe_experts : 0u;
    float *moecap = NULL;
    if (moe_e > 0u)
        moecap = (float *)calloc((size_t)L * moe_e * max_rows * D, sizeof(float));
    if (capbuf) {
        wubu_probe_begin_ffn_capture(capbuf, max_rows, D, L);
        if (moecap)
            wubu_moe_capture_begin(moecap, max_rows, D, L, moe_e);
        uint32_t k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
        size_t T = (size_t)m->cfg.ctx_len;
        if (T > 32u) T = 32u;
        if (T >= data_len) T = data_len - 1u;
        if (T >= 2u) {
            size_t max_win = max_rows / T + 2u;
            for (size_t w = 0; w < max_win; w++) {
                size_t off = w * T;
                if (off + T >= data_len) break;
                float logits[256];
                if (wubu_seq_logits(m, data + off, T, k, logits) != 0) break;
            }
        }
        wubu_probe_end_ffn_capture();
        if (moecap) {
            /* Re-collect expert inputs through the recurrent step path so the
             * folded FFN is calibrated on the same distribution that eval uses. */
            wubu_moe_capture_begin(moecap, max_rows, D, L, moe_e);
            WuBuState st;
            if (wubu_state_init(&st, &m->cfg) == 0) {
                size_t n_tok = scale_min_size(data_len, max_tokens);
                for (size_t t = 0; t < n_tok; t++) {
                    float logits[256];
                    wubu_step_token(m, &st, data[t], logits);
                }
                wubu_state_free(&st);
            }
        }
        for (uint32_t l = 0; l < L; l++) {
            size_t rows = wubu_probe_ffn_capture_rows(l);
            if (rows > 0u) {
                memcpy(cal[l].x, capbuf + (size_t)l * max_rows * D, rows * D * sizeof(float));
                cal[l].rows = rows;
            }
            for (uint32_t e = 0; e < moe_e; e++) {
                size_t erows = wubu_moe_capture_rows(l, e);
                const float *edata = wubu_moe_capture_data(l, e);
                if (erows >= 4u && edata) {
                    cal[l].x_exp[e] = (float *)calloc(erows * D, sizeof(float));
                    if (cal[l].x_exp[e]) {
                        memcpy(cal[l].x_exp[e], edata, erows * D * sizeof(float));
                        cal[l].rows_exp[e] = erows;
                    }
                }
            }
        }
        if (moecap) wubu_moe_capture_end();
        free(capbuf);
        free(moecap);
        moecap = NULL;
    } else {
        free(moecap);
    }
    bool need_fallback = false;
    for (uint32_t l = 0; l < L; l++) if (cal[l].rows < 4u) need_fallback = true;
    if (need_fallback) {
        size_t n_tok = scale_min_size(data_len, max_tokens);
        WuBuState st;
        if (wubu_state_init(&st, &m->cfg) == 0) {
            float logits[256];
            for (size_t t = 0; t < n_tok; t++) {
                wubu_step_token(m, &st, data[t], logits);
                for (uint32_t l = 0; l < L; l++) {
                    if (cal[l].rows >= 4u) continue;
                    const float *ln2 = m->params + m->off_layers +
                                       (size_t)l * m->layer_stride + m->lo_ln2;
                    if ((size_t)l < st.n_state_slots)
                        scale_add_norm_row(&cal[l], st.h_state + (size_t)l * D, ln2, D);
                    if (st.last_hidden)
                        scale_add_norm_row(&cal[l], st.last_hidden, ln2, D);
                }
            }
            wubu_state_free(&st);
        }
    }
    return cal;
}

static int scale_solve_ridge(const double *M, const double *Y, size_t rows,
                             size_t F1, size_t D, size_t start, size_t end,
                             double ridge, double *W_out)
{
    if (end <= start) return -1;
    (void)rows;
    double *G = (double *)calloc(F1 * F1, sizeof(double));
    double *B = (double *)calloc(F1 * D, sizeof(double));
    double *b = (double *)calloc(F1, sizeof(double));
    if (!G || !B || !b) { free(G); free(B); free(b); return -2; }
    for (size_t r = start; r < end; r++) {
        const double *m = M + r * F1;
        const double *y = Y + r * D;
        for (size_t i = 0; i < F1; i++) {
            double mi = m[i];
            double *gi = G + i * F1;
            for (size_t j = 0; j <= i; j++) gi[j] += mi * m[j];
            double *bi = B + i * D;
            for (size_t d = 0; d < D; d++) bi[d] += mi * y[d];
        }
    }
    double trace = 0.0;
    for (size_t i = 0; i < F1; i++) trace += G[i * F1 + i];
    double lam = ridge * (trace / (double)F1) + 1e-10;
    for (size_t i = 0; i < F1; i++) {
        for (size_t j = 0; j < i; j++) G[j * F1 + i] = G[i * F1 + j];
        G[i * F1 + i] += lam;
    }
    if (scale_cholesky_factor(G, F1) != 0) { free(G); free(B); free(b); return -3; }
    for (size_t d = 0; d < D; d++) {
        for (size_t i = 0; i < F1; i++) b[i] = B[i * D + d];
        scale_cholesky_solve(G, F1, b);
        for (size_t i = 0; i < F1; i++) W_out[d * F1 + i] = b[i];
    }
    free(G); free(B); free(b);
    return 0;
}

static double scale_eval_fit(const double *M, const double *Y, size_t rows,
                             size_t F1, size_t D, size_t start, size_t end,
                             const double *W, double *out_y_energy)
{
    double err2 = 0.0, y2 = 0.0;
    (void)rows;
    for (size_t r = start; r < end; r++) {
        const double *m = M + r * F1;
        const double *y = Y + r * D;
        for (size_t d = 0; d < D; d++) {
            double yh = 0.0;
            const double *wd = W + d * F1;
            for (size_t k = 0; k < F1; k++) yh += wd[k] * m[k];
            double dy = y[d] - yh;
            err2 += dy * dy;
            y2 += y[d] * y[d];
        }
    }
    if (out_y_energy) *out_y_energy = y2;
    if (y2 <= 1e-18) return 0.0;
    double ret = 1.0 - err2 / y2;
    return scale_clamp_d(ret, 0.0, 1.0);
}

/* Optimal least-squares folding of an FFN layer onto the kept neuron basis.
 * Fits W_down_new = argmin ||M_kept W_down_new^T - Y_orig||^2 over live
 * calibrated tangent inputs, with ridge regularization and a held-out
 * spectral energy retention measurement. */
int scale_ls_fit_down(const WuBuModel *m, size_t l, const ScaleCalib *cal,
                             const uint32_t *keep, uint32_t F1,
                             double ridge, float *W_out,
                             double *out_retention, double *out_before, double *out_after)
{
    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t F0 = m->cfg.d_ff;
    if (!cal || cal->rows < 4u) return -1;
    const size_t rows = cal->rows;
    const size_t base = m->off_layers + l * m->layer_stride;
    const float *wg = m->params + base + m->lo_w_gate;
    const float *wu = m->params + base + m->lo_w_up;
    const float *wd = m->params + base + m->lo_w_down;
    double *M = (double *)calloc(rows * F1, sizeof(double));
    double *Y = (double *)calloc(rows * D, sizeof(double));
    double *Wfit = (double *)calloc((size_t)F1 * D, sizeof(double));
    float *ga = (float *)calloc(F0, sizeof(float));
    float *ua = (float *)calloc(F0, sizeof(float));
    float *ma = (float *)calloc(F0, sizeof(float));
    if (!M || !Y || !Wfit || !ga || !ua || !ma) {
        free(M); free(Y); free(Wfit); free(ga); free(ua); free(ma);
        return -2;
    }
    uint32_t act_kind = (m->cfg.ffn_act == 1u) ? 1u
                      : (m->cfg.ffn_act == 2u) ? 2u
                      : (m->cfg.ffn_act == 3u) ? 3u
                      : (m->cfg.fast_silu != 0u) ? 4u : 0u;
    for (size_t r = 0; r < rows; r++) {
        const float *x = cal->x + r * D;
        for (uint32_t j = 0; j < F0; j++) {
            double sg = 0.0, su = 0.0;
            const float *gr = wg + (size_t)j * D;
            const float *ur = wu + (size_t)j * D;
            for (size_t i = 0; i < D; i++) {
                sg += (double)gr[i] * (double)x[i];
                su += (double)ur[i] * (double)x[i];
            }
            ga[j] = (float)sg;
            ua[j] = (float)su;
        }
        wubu_ffn_act_fwd(act_kind, ga, ua, ma, F0);
        for (uint32_t k = 0; k < F1; k++) M[r * F1 + k] = (double)ma[keep[k]];
        for (size_t d = 0; d < D; d++) {
            double sy = 0.0;
            const float *wd_d = wd + d * F0;
            for (uint32_t j = 0; j < F0; j++) sy += (double)wd_d[j] * (double)ma[j];
            Y[r * D + d] = sy;
        }
    }
    free(ga); free(ua); free(ma);

    size_t n_fit = (rows >= 32u) ? ((rows * 3u) / 4u) : rows;
    double ret = 1.0, y2_eval = 0.0;
    if (n_fit < rows) {
        if (scale_solve_ridge(M, Y, rows, F1, D, 0u, n_fit, ridge, Wfit) != 0) {
            free(M); free(Y); free(Wfit);
            return -3;
        }
        ret = scale_eval_fit(M, Y, rows, F1, D, n_fit, rows, Wfit, &y2_eval);
    }
    if (scale_solve_ridge(M, Y, rows, F1, D, 0u, rows, ridge, Wfit) != 0) {
        free(M); free(Y); free(Wfit);
        return -3;
    }
    for (size_t d = 0; d < D; d++)
        for (uint32_t k = 0; k < F1; k++)
            W_out[d * F1 + k] = (float)Wfit[d * F1 + k];
    if (out_retention) *out_retention = ret;
    if (out_before) *out_before = (n_fit < rows) ? y2_eval : 0.0;
    if (out_after) *out_after = (n_fit < rows) ? y2_eval * ret : 0.0;
    free(M); free(Y); free(Wfit);
    return 0;
}

/* Expert-aware folding: the MoE FFN partitions d_ff into E contiguous expert
 * blocks of width F0/E.  A fold must keep F1/E neurons per block and refit
 * each block's W_down independently so expert routing semantics are preserved.
 * keep[] is indexed by new global column k and stores the source global column. */
int scale_ls_fit_down_experts(const WuBuModel *m, size_t l, const ScaleCalib *cal,
                              const uint32_t *keep, uint32_t F1, uint32_t E,
                              double ridge, float *W_out, double *out_retention,
                              double *out_before, double *out_after)
{
    if (!m || !cal || !keep || !W_out || E == 0u) return -1;
    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t F0 = m->cfg.d_ff;
    if ((F0 % E) != 0u || (F1 % E) != 0u) return -1;
    const uint32_t Fe0 = F0 / E, Fe1 = F1 / E;
    if (!cal || cal->rows < 4u) return -1;
    size_t rows_max = cal->rows;
    for (uint32_t e = 0; e < E && e < 8u; e++)
        if (cal->rows_exp[e] > rows_max) rows_max = cal->rows_exp[e];
    const size_t rows = rows_max;
    const size_t base = m->off_layers + l * m->layer_stride;
    const float *wg = m->params + base + m->lo_w_gate;
    const float *wu = m->params + base + m->lo_w_up;
    const float *wd = m->params + base + m->lo_w_down;
    double *M = (double *)calloc(rows * Fe1, sizeof(double));
    double *Y = (double *)calloc(rows * D, sizeof(double));
    double *Wfit = (double *)calloc((size_t)Fe1 * D, sizeof(double));
    float *ga = (float *)calloc(Fe0, sizeof(float));
    float *ua = (float *)calloc(Fe0, sizeof(float));
    float *ma = (float *)calloc(Fe0, sizeof(float));
    if (!M || !Y || !Wfit || !ga || !ua || !ma) {
        free(M); free(Y); free(Wfit); free(ga); free(ua); free(ma);
        return -2;
    }
    const uint32_t act_kind = (m->cfg.ffn_act == 1u) ? 1u
                      : (m->cfg.ffn_act == 2u) ? 2u
                      : (m->cfg.ffn_act == 3u) ? 3u
                      : (m->cfg.fast_silu != 0u) ? 4u : 0u;
    double before_sum = 0.0, after_sum = 0.0;
    int rc = 0;
    for (uint32_t e = 0; e < E && rc == 0; e++) {
        const size_t sblk = (size_t)e * Fe0;
        size_t rows_e = cal->rows;
        const float *xmat = cal->x;
        if (e < 8u && cal->rows_exp[e] >= 4u && cal->x_exp[e]) {
            rows_e = cal->rows_exp[e];
            xmat = cal->x_exp[e];
        }
        for (size_t r = 0; r < rows_e; r++) {
            const float *x = xmat + r * D;
            for (uint32_t j = 0; j < Fe0; j++) {
                double sg = 0.0, su = 0.0;
                const float *gr = wg + (sblk + j) * D;
                const float *ur = wu + (sblk + j) * D;
                for (size_t i = 0; i < D; i++) {
                    sg += (double)gr[i] * (double)x[i];
                    su += (double)ur[i] * (double)x[i];
                }
                ga[j] = (float)sg;
                ua[j] = (float)su;
            }
            wubu_ffn_act_fwd(act_kind, ga, ua, ma, Fe0);
            for (uint32_t k = 0; k < Fe1; k++) {
                uint32_t src = keep[(size_t)e * Fe1 + k];
                if (src < (uint32_t)sblk || src >= (uint32_t)(sblk + Fe0)) {
                    rc = -4;
                    break;
                }
                M[r * Fe1 + k] = (double)ma[src - (uint32_t)sblk];
            }
            if (rc != 0) break;
            for (size_t d = 0; d < D; d++) {
                double sy = 0.0;
                const float *wd_d = wd + (size_t)e * D * Fe0 + d * Fe0;
                for (uint32_t j = 0; j < Fe0; j++) sy += (double)wd_d[j] * (double)ma[j];
                Y[r * D + d] = sy;
            }
        }
        if (rc != 0) break;
        size_t n_fit = (rows_e >= 32u) ? ((rows_e * 3u) / 4u) : rows_e;
        double ret_e = 1.0, y2_eval = 0.0;
        if (n_fit < rows_e) {
            if (scale_solve_ridge(M, Y, rows_e, Fe1, D, 0u, n_fit, ridge, Wfit) != 0) {
                rc = -3;
                break;
            }
            ret_e = scale_eval_fit(M, Y, rows_e, Fe1, D, n_fit, rows_e, Wfit, &y2_eval);
        }
        if (scale_solve_ridge(M, Y, rows_e, Fe1, D, 0u, rows_e, ridge, Wfit) != 0) {
            rc = -3;
            break;
        }
        for (size_t d = 0; d < D; d++)
            for (uint32_t k = 0; k < Fe1; k++)
                W_out[(size_t)e * D * Fe1 + d * Fe1 + k] = (float)Wfit[d * Fe1 + k];
        if (n_fit < rows_e) {
            before_sum += y2_eval;
            after_sum += y2_eval * ret_e;
        }
    }
    free(M); free(Y); free(Wfit); free(ga); free(ua); free(ma);
    if (rc != 0) return rc;
    double ratio = (before_sum > 1e-18) ? (after_sum / before_sum) : 1.0;
    if (ratio > 1.0) ratio = 1.0;
    if (out_retention) *out_retention = ratio;
    if (out_before) *out_before = before_sum;
    if (out_after) *out_after = after_sum;
    return 0;
}

/* Distill a folded FFN block (per expert) back onto the teacher's calibrated
 * outputs.  The reduced layer starts from the LS-fit W_down + kept gate/up
 * rows and is fine-tuned with Adam on the calibration activations so the
 * folded capacity preserves the teacher's output energy. */
int scale_distill_fold_experts(const WuBuModel *m, size_t l, const ScaleCalib *cal,
                               const uint32_t *keep, uint32_t F1, uint32_t E,
                               float *W_gate_out, float *W_up_out, float *W_down_out,
                               double *out_retention, double *out_before,
                               double *out_after)
{
    if (!m || !cal || !keep || !W_gate_out || !W_up_out || !W_down_out || E == 0u)
        return -1;
    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t F0 = m->cfg.d_ff;
    if ((F0 % E) != 0u || (F1 % E) != 0u || cal->rows < 4u) return -1;
    const uint32_t Fe0 = F0 / E, Fe1 = F1 / E;
    size_t rows_max = cal->rows;
    for (uint32_t e = 0; e < E && e < 8u; e++)
        if (cal->rows_exp[e] > rows_max) rows_max = cal->rows_exp[e];
    const size_t rows = rows_max;
    const size_t base = m->off_layers + l * m->layer_stride;
    const float *wg = m->params + base + m->lo_w_gate;
    const float *wu = m->params + base + m->lo_w_up;
    const float *wd = m->params + base + m->lo_w_down;
    double *Ysrc = (double *)calloc(rows * D, sizeof(double));
    double *ga = (double *)calloc(Fe0, sizeof(double));
    double *ua = (double *)calloc(Fe0, sizeof(double));
    double *ma = (double *)calloc(Fe0, sizeof(double));
    if (!Ysrc || !ga || !ua || !ma) {
        free(Ysrc); free(ga); free(ua); free(ma);
        return -2;
    }
    const double y2_total = 0.0;
    (void)y2_total;
    const size_t n_par = (size_t)Fe1 * D;
    double *G = (double *)malloc(n_par * sizeof(double));
    double *U = (double *)malloc(n_par * sizeof(double));
    double *Dn = (double *)malloc((size_t)D * Fe1 * sizeof(double));
    double *mG = (double *)calloc(n_par, sizeof(double));
    double *mU = (double *)calloc(n_par, sizeof(double));
    double *mD = (double *)calloc((size_t)D * Fe1, sizeof(double));
    double *vG = (double *)calloc(n_par, sizeof(double));
    double *vU = (double *)calloc(n_par, sizeof(double));
    double *vD = (double *)calloc((size_t)D * Fe1, sizeof(double));
    double *gG = (double *)calloc(n_par, sizeof(double));
    double *gU = (double *)calloc(n_par, sizeof(double));
    double *gD = (double *)calloc((size_t)D * Fe1, sizeof(double));
    if (!G || !U || !Dn || !mG || !mU || !mD || !vG || !vU || !vD || !gG || !gU || !gD) {
        free(Ysrc); free(ga); free(ua); free(ma);
        free(G); free(U); free(Dn); free(mG); free(mU); free(mD);
        free(vG); free(vU); free(vD); free(gG); free(gU); free(gD);
        return -2;
    }
    double before_sum = 0.0, after_sum = 0.0;
    const int max_steps = 1500;
    const double lr = 0.008, b1 = 0.9, b2 = 0.999;
    const uint32_t act_kind = (m->cfg.ffn_act == 1u) ? 1u
                            : (m->cfg.ffn_act == 2u) ? 2u
                            : (m->cfg.ffn_act == 3u) ? 3u
                            : (m->cfg.fast_silu != 0u) ? 4u : 0u;
    for (uint32_t e = 0; e < E; e++) {
        const size_t sblk = (size_t)e * Fe0;
        const size_t dblk = (size_t)e * D * Fe1;
        size_t rows_e = cal->rows;
        const float *xmat = cal->x;
        if (e < 8u && cal->rows_exp[e] >= 4u && cal->x_exp[e]) {
            rows_e = cal->rows_exp[e];
            xmat = cal->x_exp[e];
        }
        for (size_t r = 0; r < rows_e; r++) {
            const float *x = xmat + r * D;
            float *gaf = (float *)calloc(Fe0, sizeof(float));
            float *uaf = (float *)calloc(Fe0, sizeof(float));
            float *maf = (float *)calloc(Fe0, sizeof(float));
            if (gaf && uaf && maf) {
                for (uint32_t j = 0; j < Fe0; j++) {
                    double sg = 0.0, su = 0.0;
                    const float *gr = wg + (sblk + j) * D;
                    const float *ur = wu + (sblk + j) * D;
                    for (size_t i = 0; i < D; i++) {
                        sg += (double)gr[i] * (double)x[i];
                        su += (double)ur[i] * (double)x[i];
                    }
                    gaf[j] = (float)sg;
                    uaf[j] = (float)su;
                }
                wubu_ffn_act_fwd(act_kind, gaf, uaf, maf, Fe0);
                for (size_t d = 0; d < D; d++) {
                    double sy = 0.0;
                    const float *wd_d = wd + (size_t)e * D * Fe0 + d * Fe0;
                    for (uint32_t j = 0; j < Fe0; j++) sy += (double)wd_d[j] * (double)maf[j];
                    Ysrc[r * D + d] = sy;
                }
            }
            free(gaf); free(uaf); free(maf);
        }
        for (uint32_t j = 0; j < Fe1; j++) {
            uint32_t src = keep[(size_t)e * Fe1 + j];
            uint32_t local = (src >= e * Fe0 && src < (e + 1u) * Fe0) ? (src - e * Fe0) : 0u;
            for (size_t i = 0; i < D; i++) {
                G[(size_t)j * D + i] = wg[(sblk + local) * D + i];
                U[(size_t)j * D + i] = wu[(sblk + local) * D + i];
            }
        }
        for (size_t d = 0; d < D; d++)
            for (uint32_t j = 0; j < Fe1; j++)
                Dn[d * Fe1 + j] = W_down_out[dblk + d * Fe1 + j];
        memset(mG, 0, n_par * sizeof(double));
        memset(mU, 0, n_par * sizeof(double));
        memset(mD, 0, (size_t)D * Fe1 * sizeof(double));
        memset(vG, 0, n_par * sizeof(double));
        memset(vU, 0, n_par * sizeof(double));
        memset(vD, 0, (size_t)D * Fe1 * sizeof(double));
        double best_ret = -1.0;
        for (int step = 1; step <= max_steps; step++) {
            memset(gG, 0, n_par * sizeof(double));
            memset(gU, 0, n_par * sizeof(double));
            memset(gD, 0, (size_t)D * Fe1 * sizeof(double));
            double err2 = 0.0, y2 = 0.0;
            for (size_t r = 0; r < rows_e; r++) {
                const float *x = xmat + r * D;
                double b[128], h[128], sig[128];
                for (uint32_t j = 0; j < Fe1; j++) {
                    double sa = 0.0, sb = 0.0;
                    for (size_t i = 0; i < D; i++) {
                        sa += G[(size_t)j * D + i] * (double)x[i];
                        sb += U[(size_t)j * D + i] * (double)x[i];
                    }
                    b[j] = sb;
                    sig[j] = 1.0 / (1.0 + exp(-sa));
                    h[j] = sig[j] * sa * sb;
                }
                double yh[256];
                for (size_t d = 0; d < D; d++) {
                    double s = 0.0;
                    for (uint32_t j = 0; j < Fe1; j++) s += Dn[d * Fe1 + j] * h[j];
                    yh[d] = s;
                    double dy = s - Ysrc[r * D + d];
                    err2 += dy * dy;
                    y2 += Ysrc[r * D + d] * Ysrc[r * D + d];
                    for (uint32_t j = 0; j < Fe1; j++) gD[d * Fe1 + j] += dy * h[j];
                }
                for (uint32_t j = 0; j < Fe1; j++) {
                    double dh = 0.0;
                    for (size_t d = 0; d < D; d++) dh += (yh[d] - Ysrc[r * D + d]) * Dn[d * Fe1 + j];
                    double dsig = sig[j] * (1.0 + sig[j] * (1.0 - sig[j]));
                    double da = dh * dsig * b[j];
                    double db = dh * sig[j];
                    for (size_t i = 0; i < D; i++) {
                        gG[(size_t)j * D + i] += da * (double)x[i];
                        gU[(size_t)j * D + i] += db * (double)x[i];
                    }
                }
            }
            double norm = 1.0 / (double)rows_e;
            double bc1 = 1.0 - pow(b1, (double)step);
            double bc2 = 1.0 - pow(b2, (double)step);
            for (size_t i = 0; i < n_par; i++) {
                double gr = gG[i] * norm;
                mG[i] = b1 * mG[i] + (1 - b1) * gr; vG[i] = b2 * vG[i] + (1 - b2) * gr * gr;
                G[i] -= lr * (mG[i] / bc1) / (sqrt(vG[i] / bc2) + 1e-8);
                gr = gU[i] * norm;
                mU[i] = b1 * mU[i] + (1 - b1) * gr; vU[i] = b2 * vU[i] + (1 - b2) * gr * gr;
                U[i] -= lr * (mU[i] / bc1) / (sqrt(vU[i] / bc2) + 1e-8);
            }
            for (size_t i = 0; i < (size_t)D * Fe1; i++) {
                double gr = gD[i] * norm;
                mD[i] = b1 * mD[i] + (1 - b1) * gr; vD[i] = b2 * vD[i] + (1 - b2) * gr * gr;
                Dn[i] -= lr * (mD[i] / bc1) / (sqrt(vD[i] / bc2) + 1e-8);
            }
            double ret = (y2 > 1e-18) ? (1.0 - err2 / y2) : 1.0;
            if (ret > best_ret) best_ret = ret;
            if ((step % 25) == 0 && ret >= 0.995) break;
        }
        for (uint32_t j = 0; j < Fe1; j++) {
            for (size_t i = 0; i < D; i++) {
                W_gate_out[((size_t)e * Fe1 + j) * D + i] = (float)G[(size_t)j * D + i];
                W_up_out[((size_t)e * Fe1 + j) * D + i] = (float)U[(size_t)j * D + i];
            }
        }
        for (size_t d = 0; d < D; d++)
            for (uint32_t j = 0; j < Fe1; j++)
                W_down_out[dblk + d * Fe1 + j] = (float)Dn[d * Fe1 + j];
        double y2e = 0.0;
        for (size_t r = 0; r < rows_e; r++)
            for (size_t d = 0; d < D; d++) y2e += Ysrc[r * D + d] * Ysrc[r * D + d];
        before_sum += y2e;
        after_sum += y2e * (best_ret > 1.0 ? 1.0 : best_ret);
    }
    double ratio = (before_sum > 1e-18) ? (after_sum / before_sum) : 1.0;
    if (ratio > 1.0) ratio = 1.0;
    if (out_retention) *out_retention = ratio;
    if (out_before) *out_before = before_sum;
    if (out_after) *out_after = after_sum;
    free(Ysrc); free(ga); free(ua); free(ma);
    free(G); free(U); free(Dn); free(mG); free(mU); free(mD);
    free(vG); free(vU); free(vD); free(gG); free(gU); free(gD);
    return 0;
}
