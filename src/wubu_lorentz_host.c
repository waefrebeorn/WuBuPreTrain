/* Host entry points so the CUDA trainer can run the Lorentz readout mixture. */
#include "wubu_model.h"
#include <stdlib.h>

#include "wubu_euclidparam.h"
#include <math.h>
#include <string.h>
#include <stdbool.h>

static inline double sigmoid_d(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static double wubu_lorentz_cfg_curv(const WuBuConfig *cfg)
{
    double c = (double)cfg->lorentz_curv;
    return (c > 0.0 && isfinite(c)) ? c : 1.0;
}

static inline bool wubu_ep_embed_on(const WuBuConfig *cfg)
{
    return cfg->euclidparam_embed != 0u && cfg->emb_unit_norm == 0u;
}

static inline WuBuEuclidParam wubu_ep_cfg(const WuBuConfig *cfg)
{
    WuBuEuclidParam ep;
    double radius = (double)cfg->euclidparam_radius;
    if (!(radius > 0.0) || !isfinite(radius)) radius = 1.0;
    ep.curvature = 1.0 / (radius * radius);
    return ep;
}

static float *wubu_ep_emb_table(const WuBuModel *m)
{
    const size_t V = (size_t)m->cfg.vocab_size, D = (size_t)m->cfg.d_model;
    float *tab = (float *)malloc(V * D * sizeof(float));
    if (!tab) return NULL;
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    const float *emb = m->params + m->off_emb;
    for (size_t v = 0; v < V; v++)
        wubu_ep_row_fwd(&ep, emb + v * D, tab + v * D, D);
    return tab;
}


static inline bool wubu_lorentz_rows_shared(const WuBuModel *m);
static inline const float *wubu_lorentz_rows(const WuBuModel *m, float **owned);
static inline bool wubu_lorentz_rows_mapped(const WuBuModel *m);
void wubu_lorentz_backward(const WuBuModel *m, const float *xf, size_t T,
                           const float *dlor, float *dxf_acc, double *grad_accum);

void wubu_lorentz_mix_host(WuBuModel *m, const float *hid, size_t T,
                           float *logits, float *base_out, float *lor_out)
{
    if (!m || !hid || !logits) return;
    wubu_lorentz_mix_rows(m, hid, T, logits, base_out, lor_out, NULL, NULL);
}

void wubu_lorentz_backward_host(WuBuModel *m, const float *xf, size_t T,
                                const float *dlor, float *dxf_acc, float *grad_f32)
{
    if (!m || !xf || !dlor || !dxf_acc || !grad_f32) return;
    double *g = (double *)calloc(m->n_params, sizeof(double));
    if (!g) return;
    wubu_lorentz_backward(m, xf, T, dlor, dxf_acc, g);
    for (size_t i = 0; i < m->n_params; i++) {
        if (g[i] != 0.0) grad_f32[i] += (float)g[i];
    }
    free(g);
}

void wubu_lorentz_mix_rows(const WuBuModel *m, const float *hid, size_t T,
                                  float *logits, float *base_out, float *lor_out,
                                  double *g_out, double *scale_out)
{
    const size_t D = m->cfg.d_model;
    const size_t V = m->cfg.vocab_size;
    float *lor_owned = NULL;
    const float *lm_w = wubu_lorentz_rows(m, &lor_owned);
    const bool lor_mapped = wubu_lorentz_rows_mapped(m);
    const double c = wubu_lorentz_cfg_curv(&m->cfg);
    const double g = sigmoid_d((double)m->params[m->off_lorentz_mix]);
    const double sc = (double)m->params[m->off_lorentz_scale];
    if (g_out) *g_out = g;
    if (scale_out) *scale_out = sc;
    double *hp = (double *)malloc(V * D * sizeof(double));
    if (!hp) return;
    double pd[D];
    float rowe[D];
    WuBuEuclidParam ep;
    {
        double rr = (double)m->cfg.euclidparam_radius;
        if (!(rr > 0.0) || !isfinite(rr)) rr = 1.0;
        ep.curvature = 1.0 / (rr * rr);
    }
    for (size_t v = 0; v < V; v++) {
        const float *row = lm_w + v * D;
        if (lor_mapped) {
            wubu_ep_row_fwd(&ep, row, rowe, D);
            row = rowe;
        }
        for (size_t j = 0; j < D; j++) pd[j] = (double)row[j];
        wubu_lorentz_project_to_ball(c, pd, hp + v * D, D);
    }
    double hd[D], u[D];
    for (size_t t = 0; t < T; t++) {
        for (size_t j = 0; j < D; j++) hd[j] = (double)hid[t * D + j];
        wubu_lorentz_project_to_ball(c, hd, u, D);
        for (size_t v = 0; v < V; v++) {
            double base = (double)logits[t * V + v];
            double lor = wubu_lorentz_score(c, u, hp + v * D, D);
            if (base_out) base_out[t * V + v] = (float)base;
            if (lor_out)  lor_out[t * V + v]  = (float)lor;
            logits[t * V + v] = (float)((1.0 - g) * base + g * sc * lor);
        }
    }
    free(hp);
    free(lor_owned);
}

static inline bool wubu_ep_embed_on(const WuBuConfig *cfg);
static float *wubu_ep_emb_table(const WuBuModel *m);

/* Lorentz readout prototype rows. With a separate lm_head the rows are lm_w
 * (mapped by EuclidParam readout when on). Under geodesic shared decoding no
 * lm_head exists, so the Lorentz branch scores against the shared token table
 * tok_emb (mapped by EuclidParam embed when on) instead of being skipped. */
static inline bool wubu_lorentz_rows_shared(const WuBuModel *m)
{
    return m->off_lm_w == SIZE_MAX;
}

static inline const float *wubu_lorentz_rows(const WuBuModel *m, float **owned)
{
    *owned = NULL;
    if (!wubu_lorentz_rows_shared(m)) return m->params + m->off_lm_w;
    if (wubu_ep_embed_on(&m->cfg)) {
        *owned = wubu_ep_emb_table(m);
        if (*owned) return *owned;
    }
    return m->params + m->off_emb;
}

static inline bool wubu_lorentz_rows_mapped(const WuBuModel *m)
{
    if (wubu_lorentz_rows_shared(m)) return wubu_ep_embed_on(&m->cfg);
    return m->cfg.euclidparam_readout != 0u;
}

/* Single-token forward convenience wrapper used by the streaming step path. */

/* Analytic backward of the Lorentz branch into d_xf (dxf_acc) and lm_w. */
void wubu_lorentz_backward(const WuBuModel *m, const float *xf, size_t T,
                                  const float *dlor, float *dxf_acc, double *grad_accum)
{
    const size_t D = m->cfg.d_model;
    const size_t V = m->cfg.vocab_size;
    float *lor_owned = NULL;
    const float *lm_w = wubu_lorentz_rows(m, &lor_owned);
    const float *lm_raw = wubu_lorentz_rows_shared(m) ? m->params + m->off_emb
                                                      : m->params + m->off_lm_w;
    const size_t lor_goff = wubu_lorentz_rows_shared(m) ? m->off_emb : m->off_lm_w;
    const bool lor_mapped = wubu_lorentz_rows_mapped(m);
    const double c = wubu_lorentz_cfg_curv(&m->cfg);
    double *hp  = (double *)malloc(V * D * sizeof(double));
    double *dpp = (double *)calloc(V * D, sizeof(double));
    if (!hp || !dpp) { free(hp); free(dpp); return; }
    double pd[D];
    float rowe[D];
    WuBuEuclidParam ep;
    {
        double rr = (double)m->cfg.euclidparam_radius;
        if (!(rr > 0.0) || !isfinite(rr)) rr = 1.0;
        ep.curvature = 1.0 / (rr * rr);
    }
    for (size_t v = 0; v < V; v++) {
        const float *row = lm_w + v * D;
        if (lor_mapped) {
            wubu_ep_row_fwd(&ep, row, rowe, D);
            row = rowe;
        }
        for (size_t j = 0; j < D; j++) pd[j] = (double)row[j];
        wubu_lorentz_project_to_ball(c, pd, hp + v * D, D);
    }
    double hd[D], u[D], du[D], dp[D], dx[D], db[D];
    for (size_t t = 0; t < T; t++) {
        for (size_t j = 0; j < D; j++) hd[j] = (double)xf[t * D + j];
        wubu_lorentz_project_to_ball(c, hd, u, D);
        memset(du, 0, D * sizeof(double));
        for (size_t v = 0; v < V; v++) {
            double dl = (double)dlor[t * V + v];
            if (dl == 0.0) continue;
            memset(dp, 0, D * sizeof(double));
            wubu_lorentz_score_bwd(c, u, hp + v * D, dl, du, dp, D);
            for (size_t j = 0; j < D; j++) dpp[v * D + j] += dp[j];
        }
        memset(dx, 0, D * sizeof(double));
        wubu_lorentz_project_to_ball_bwd(c, hd, du, dx, D);
        for (size_t j = 0; j < D; j++) dxf_acc[t * D + j] += (float)dx[j];
    }
    for (size_t v = 0; v < V; v++) {
        const float *row = lm_w + v * D;
        if (lor_mapped) {
            wubu_ep_row_fwd(&ep, row, rowe, D);
            row = rowe;
        }
        for (size_t j = 0; j < D; j++) pd[j] = (double)row[j];
        memset(db, 0, D * sizeof(double));
        wubu_lorentz_project_to_ball_bwd(c, pd, dpp + v * D, db, D);
        if (lor_mapped) {
            double dzb[D];
            wubu_ep_row_vjp_f64(&ep, lm_raw + v * D, db, dzb, D);
            for (size_t j = 0; j < D; j++) grad_accum[lor_goff + v * D + j] += dzb[j];
        } else {
            for (size_t j = 0; j < D; j++) grad_accum[lor_goff + v * D + j] += db[j];
        }
    }
    free(hp); free(dpp);
    free(lor_owned);
}


