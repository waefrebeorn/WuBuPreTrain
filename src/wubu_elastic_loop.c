/*
 * wubu_elastic_loop.c -- Elastic Latent Recurrence + Last-Loop KV Cache +
 * Rank-H Householder Gated DeltaProduct (GDP) SLERM + relu2 FFN.
 *
 * Pure C11. No GPU. All hyperparameters are supplied via WuBuElasticLoopCfg.
 */
#include "wubu_elastic_loop.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_ELASTIC_PI 3.14159265358979323846264338327950288

/* ------------------------------------------------------------------------- *
 * Deterministic RNG
 * ------------------------------------------------------------------------- */

static uint64_t el_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double el_unit(uint64_t *s)
{
    return (double)(el_splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static float el_gauss(uint64_t *s)
{
    double u1 = el_unit(s);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = el_unit(s);
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * WUBU_ELASTIC_PI * u2));
}

static void el_fill_gauss(float *p, size_t n, double scale, uint64_t *rng)
{
    for (size_t i = 0u; i < n; i++) p[i] = (float)(scale * (double)el_gauss(rng));
}

/* ------------------------------------------------------------------------- *
 * Poincare ball helpers (matching WuBu absorption conventions)
 * ------------------------------------------------------------------------- */

static double el_sqnorm(const float *x, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t i = 0u; i < dim; i++) s += (double)x[i] * (double)x[i];
    return s;
}

int wubu_elastic_exp0(const float *v, uint32_t dim, double c,
                      double max_norm_ratio, float *x)
{
    if (!v || !x || dim == 0u || !(c > 0.0)) return -1;
    double sc = sqrt(c);
    double nr = sqrt(el_sqnorm(v, dim));
    double scale;
    if (nr < 1e-12) {
        scale = 1.0;
    } else {
        double arg = sc * nr;
        scale = tanh(arg) / arg;
    }
    double rmax = (max_norm_ratio > 0.0 && max_norm_ratio < 1.0) ? max_norm_ratio : 1.0;
    double out_r = nr * scale;
    double lim = rmax / sc;
    if (out_r > lim && out_r > 0.0) scale *= lim / out_r;
    for (uint32_t i = 0u; i < dim; i++) x[i] = (float)((double)v[i] * scale);
    return 0;
}

int wubu_elastic_log0(const float *x, uint32_t dim, double c, float *v)
{
    if (!x || !v || dim == 0u || !(c > 0.0)) return -1;
    double sc = sqrt(c);
    double nr = sqrt(el_sqnorm(x, dim));
    if (nr < 1e-12) {
        for (uint32_t i = 0u; i < dim; i++) v[i] = 0.0f;
        return 0;
    }
    double arg = sc * nr;
    if (arg > 1.0 - 1e-9) arg = 1.0 - 1e-9;
    if (arg < 1e-12) {
        for (uint32_t i = 0u; i < dim; i++) v[i] = x[i];
        return 0;
    }
    double scale = atanh(arg) / (sc * nr);
    for (uint32_t i = 0u; i < dim; i++) v[i] = (float)((double)x[i] * scale);
    return 0;
}

int wubu_elastic_mobius_mix(const float *h_k, const float *h_0,
                            float alpha, float beta, uint32_t dim,
                            double c, double max_norm_ratio, float *out)
{
    if (!h_k || !h_0 || !out || dim == 0u) return -1;
    float *vk = (float *)malloc((size_t)dim * sizeof(float));
    float *v0 = (float *)malloc((size_t)dim * sizeof(float));
    if (!vk || !v0) { free(vk); free(v0); return -1; }
    if (wubu_elastic_log0(h_k, dim, c, vk) != 0 ||
        wubu_elastic_log0(h_0, dim, c, v0) != 0) {
        free(vk); free(v0); return -1;
    }
    for (uint32_t i = 0u; i < dim; i++) vk[i] = (float)(alpha * vk[i] + beta * v0[i]);
    int rc = wubu_elastic_exp0(vk, dim, c, max_norm_ratio, out);
    free(vk); free(v0);
    return rc;
}

int wubu_elastic_loop_schedule(uint32_t max_loops, float *alpha_out, float *beta_out)
{
    if (!alpha_out || !beta_out || max_loops == 0u) return -1;
    if (max_loops > WUBU_ELASTIC_MAX_LOOPS) max_loops = WUBU_ELASTIC_MAX_LOOPS;
    for (uint32_t k = 0u; k < max_loops; k++) {
        float a = 1.0f / (float)(k + 2u);
        alpha_out[k] = a;
        beta_out[k] = 1.0f - a;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Rank-H Householder Gated DeltaProduct (GDP)
 * ------------------------------------------------------------------------- */

static void gdp_matvec(const double *M, const double *x, double *y, uint32_t d)
{
    for (uint32_t i = 0u; i < d; i++) {
        double s = 0.0;
        for (uint32_t j = 0u; j < d; j++) s += M[(size_t)i * d + j] * x[j];
        y[i] = s;
    }
}

int wubu_gdp_step_forward(const double *S_prev, const double *k, const double *beta,
                          const double *v, double alpha, const double *q,
                          uint32_t d, uint32_t H, double *S_next, double *o)
{
    if (!S_prev || !k || !beta || !v || !q || !S_next || !o) return -1;
    if (d == 0u || H == 0u || H > WUBU_ELASTIC_MAX_GDP_RANK) return -1;
    size_t dd = (size_t)d * d;
    double *T = (double *)malloc(dd * sizeof(double));
    double *u = (double *)malloc((size_t)d * sizeof(double));
    if (!T || !u) { free(T); free(u); return -1; }
    memcpy(T, S_prev, dd * sizeof(double));

    for (uint32_t h = 0u; h < H; h++) {
        const double *kh = k + (size_t)h * d;
        gdp_matvec(T, kh, u, d);
        double bh = beta[h];
        for (uint32_t i = 0u; i < d; i++) {
            double bu = bh * u[i];
            double *row = T + (size_t)i * d;
            for (uint32_t j = 0u; j < d; j++) row[j] -= bu * kh[j];
        }
    }
    for (size_t i = 0u; i < dd; i++) T[i] *= alpha;
    const double *klast = k + (size_t)(H - 1u) * d;
    for (uint32_t i = 0u; i < d; i++) {
        for (uint32_t j = 0u; j < d; j++) {
            S_next[(size_t)i * d + j] =
                T[(size_t)i * d + j] + v[i] * klast[j];
        }
    }
    for (uint32_t i = 0u; i < d; i++) {
        double s = 0.0;
        for (uint32_t j = 0u; j < d; j++) s += S_next[(size_t)i * d + j] * q[j];
        o[i] = s;
    }
    free(T); free(u);
    return 0;
}

int wubu_gdp_step_backward(const double *S_prev, const double *k, const double *beta,
                           const double *v, double alpha, const double *q,
                           const double *dO, const double *dS_next,
                           uint32_t d, uint32_t H,
                           double *dS_prev, double *dk, double *dbeta,
                           double *dv, double *dalpha, double *dq)
{
    if (!S_prev || !k || !beta || !v || !q || !dO || !dS_prev ||
        !dk || !dbeta || !dv || !dalpha || !dq) return -1;
    if (d == 0u || H == 0u || H > WUBU_ELASTIC_MAX_GDP_RANK) return -1;
    size_t dd = (size_t)d * d;

    double *Th = (double *)calloc((size_t)(H + 1u) * dd, sizeof(double));
    double *uh = (double *)calloc((size_t)H * d, sizeof(double));
    double *Sn = (double *)calloc(dd, sizeof(double));
    double *dS = (double *)calloc(dd, sizeof(double));
    double *dT = (double *)calloc(dd, sizeof(double));
    double *g  = (double *)calloc((size_t)d, sizeof(double));
    if (!Th || !uh || !Sn || !dS || !dT || !g) {
        free(Th); free(uh); free(Sn); free(dS); free(dT); free(g);
        return -1;
    }
    memcpy(Th, S_prev, dd * sizeof(double));

    for (uint32_t h = 0u; h < H; h++) {
        double *Th_h = Th + (size_t)h * dd;
        double *Th_n = Th + (size_t)(h + 1u) * dd;
        const double *kh = k + (size_t)h * d;
        gdp_matvec(Th_h, kh, uh + (size_t)h * d, d);
        const double *u_h = uh + (size_t)h * d;
        double bh = beta[h];
        memcpy(Th_n, Th_h, dd * sizeof(double));
        for (uint32_t i = 0u; i < d; i++) {
            double bu = bh * u_h[i];
            double *row = Th_n + (size_t)i * d;
            for (uint32_t j = 0u; j < d; j++) row[j] -= bu * kh[j];
        }
    }
    const double *Th_H = Th + (size_t)H * dd;
    const double *klast = k + (size_t)(H - 1u) * d;
    for (uint32_t i = 0u; i < d; i++) {
        for (uint32_t j = 0u; j < d; j++) {
            Sn[(size_t)i * d + j] = alpha * Th_H[(size_t)i * d + j] + v[i] * klast[j];
        }
    }
    for (uint32_t j = 0u; j < d; j++) {
        double s = 0.0;
        for (uint32_t i = 0u; i < d; i++) s += Sn[(size_t)i * d + j] * dO[i];
        dq[j] = s;
    }

    /* gradients: output o = Sn q */
    if (dS_next) memcpy(dS, dS_next, dd * sizeof(double));
    for (uint32_t i = 0u; i < d; i++) {
        for (uint32_t j = 0u; j < d; j++) {
            dS[(size_t)i * d + j] += dO[i] * q[j];
        }
    }

    /* S_next = alpha * Th_H + v outer k_last */
    double da = 0.0;
    for (size_t i = 0u; i < dd; i++) {
        dT[i] = alpha * dS[i];
        da += dS[i] * Th_H[i];
    }
    *dalpha = da;
    for (uint32_t i = 0u; i < d; i++) {
        double s = 0.0;
        for (uint32_t j = 0u; j < d; j++) s += dS[(size_t)i * d + j] * klast[j];
        dv[i] = s;
    }
    memset(dbeta, 0, (size_t)H * sizeof(double));
    memset(dk, 0, (size_t)H * d * sizeof(double));
    for (uint32_t j = 0u; j < d; j++) {
        double s = 0.0;
        for (uint32_t i = 0u; i < d; i++) s += dS[(size_t)i * d + j] * v[i];
        dk[(size_t)(H - 1u) * d + j] += s;
    }

    /* reverse Householder product */
    for (int h = (int)H - 1; h >= 0; h--) {
        const double *Th_h = Th + (size_t)h * dd;
        const double *u_h = uh + (size_t)h * d;
        const double *kh = k + (size_t)h * d;
        for (uint32_t i = 0u; i < d; i++) {
            double s = 0.0;
            for (uint32_t j = 0u; j < d; j++) s += dT[(size_t)i * d + j] * kh[j];
            g[i] = s;
        }
        double dbeta_h = 0.0;
        for (uint32_t i = 0u; i < d; i++) dbeta_h -= g[i] * u_h[i];
        dbeta[h] = dbeta_h;
        double bh = beta[h];
        for (uint32_t j = 0u; j < d; j++) {
            double s1 = 0.0, s2 = 0.0;
            for (uint32_t i = 0u; i < d; i++) {
                s1 += dT[(size_t)i * d + j] * u_h[i];
                s2 += Th_h[(size_t)i * d + j] * g[i];
            }
            dk[(size_t)h * d + j] += -bh * (s1 + s2);
        }
        for (uint32_t i = 0u; i < d; i++) {
            double bi = bh * g[i];
            double *row = dT + (size_t)i * d;
            for (uint32_t j = 0u; j < d; j++) row[j] -= bi * kh[j];
        }
    }
    memcpy(dS_prev, dT, dd * sizeof(double));

    free(Th); free(uh); free(Sn); free(dS); free(dT); free(g);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Squared ReLU FFN
 * ------------------------------------------------------------------------- */

void wubu_relu2_ffn_forward(const double *x, const double *w1, const double *b1,
                            const double *w2, const double *b2,
                            size_t d_in, size_t d_ff, double *y)
{
    double *a = (double *)malloc(d_ff * sizeof(double));
    if (!a) return;
    for (size_t f = 0u; f < d_ff; f++) {
        double s = b1[f];
        const double *row = w1 + f * d_in;
        for (size_t i = 0u; i < d_in; i++) s += row[i] * x[i];
        double z = (s > 0.0) ? s : 0.0;
        a[f] = z * z;
    }
    for (size_t i = 0u; i < d_in; i++) {
        double s = b2[i];
        const double *row = w2 + i * d_ff;
        for (size_t f = 0u; f < d_ff; f++) s += row[f] * a[f];
        y[i] = s;
    }
    free(a);
}

void wubu_relu2_ffn_backward(const double *x, const double *w1, const double *b1,
                             const double *w2, const double *b2, const double *dy,
                             size_t d_in, size_t d_ff,
                             double *dx, double *dw1, double *db1,
                             double *dw2, double *db2)
{
    (void)b2;
    double *z = (double *)malloc(d_ff * sizeof(double));
    double *a = (double *)malloc(d_ff * sizeof(double));
    double *da = (double *)malloc(d_ff * sizeof(double));
    double *dz = (double *)malloc(d_ff * sizeof(double));
    if (!z || !a || !da || !dz) { free(z); free(a); free(da); free(dz); return; }
    for (size_t f = 0u; f < d_ff; f++) {
        double s = b1[f];
        const double *row = w1 + f * d_in;
        for (size_t i = 0u; i < d_in; i++) s += row[i] * x[i];
        z[f] = s;
        double r = (s > 0.0) ? s : 0.0;
        a[f] = r * r;
        da[f] = 0.0;
        dz[f] = 0.0;
    }
    for (size_t i = 0u; i < d_in; i++) {
        double dyi = dy[i];
        const double *row = w2 + i * d_ff;
        for (size_t f = 0u; f < d_ff; f++) da[f] += dyi * row[f];
        db2[i] += dyi;
        double *dw2i = dw2 + i * d_ff;
        for (size_t f = 0u; f < d_ff; f++) dw2i[f] += dyi * a[f];
    }
    for (size_t f = 0u; f < d_ff; f++) {
        dz[f] = (z[f] > 0.0) ? (2.0 * z[f] * da[f]) : 0.0;
        db1[f] += dz[f];
        double *dw1f = dw1 + f * d_in;
        for (size_t i = 0u; i < d_in; i++) dw1f[i] += dz[f] * x[i];
    }
    for (size_t i = 0u; i < d_in; i++) {
        double s = 0.0;
        for (size_t f = 0u; f < d_ff; f++) s += dz[f] * w1[f * d_in + i];
        dx[i] = s;
    }
    free(z); free(a); free(da); free(dz);
}

/* ------------------------------------------------------------------------- *
 * Elastic loop model
 * ------------------------------------------------------------------------- */

struct WuBuElasticLoop {
    WuBuElasticLoopCfg cfg;
    uint32_t d, F, H, C, R, Kmax;
    uint32_t n_pre, n_rec, n_out, n_layers;
    float *layer_w;   /* [n_layers * d * d] */
    float *layer_b;   /* [n_layers * d] */
    float *cond;      /* [Kmax * d] */
    float *ad_a;      /* [Kmax * d * R] */
    float *ad_b;      /* [Kmax * R * d] */
    float *ff_w1;     /* [n_rec * F * d] */
    float *ff_b1;     /* [n_rec * F] */
    float *ff_w3;     /* [n_rec * F * d] */
    float *ff_w2;     /* [n_rec * d * F] */
    float *ff_b2;     /* [n_rec * d] */
    float *gdp_wk;    /* [n_rec * H * d * d] */
    float *gdp_wb;    /* [n_rec * H * d] */
    float *gdp_wv;    /* [n_rec * d * d] */
    float *gdp_wq;    /* [n_rec * d * d] */
    float *gdp_wa;    /* [n_rec * d] */
    float *kv_wq;     /* [n_rec * C * d] */
    float *kv_wk;     /* [n_rec * C * d] */
    float *kv_wv;     /* [n_rec * C * d] */
    float *kv_wo;     /* [n_rec * d * C] */
};

void wubu_elastic_loop_default_cfg(WuBuElasticLoopCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_input_layers = 1u;
    cfg->n_recurrent_layers = 1u;
    cfg->n_output_layers = 1u;
    cfg->n_loops = 4u;
    cfg->d_model = 32u;
    cfg->d_ff = 64u;
    cfg->n_heads = 4u;
    cfg->kv_heads = 2u;
    cfg->kv_head_dim = 8u;
    cfg->adapter_rank = 4u;
    cfg->gdp_rank = 3u;
    cfg->ffn_act = (uint32_t)WUBU_ELASTIC_FFN_RELU2;
    cfg->curvature = 1.0;
    cfg->max_norm_ratio = 0.85;
    cfg->layer_scale = 0.1;
}

static int el_cfg_valid(const WuBuElasticLoopCfg *c)
{
    if (!c) return 0;
    if (c->d_model == 0u || c->n_input_layers == 0u || c->n_recurrent_layers == 0u ||
        c->n_output_layers == 0u) return 0;
    if (c->n_loops == 0u || c->n_loops > WUBU_ELASTIC_MAX_LOOPS) return 0;
    if (c->gdp_rank == 0u || c->gdp_rank > WUBU_ELASTIC_MAX_GDP_RANK) return 0;
    if (!(c->curvature > 0.0)) return 0;
    if (!(c->max_norm_ratio > 0.0) || !(c->max_norm_ratio < 1.0)) return 0;
    if (c->kv_heads > 0u && c->kv_head_dim == 0u) return 0;
    return 1;
}

WuBuElasticLoop *wubu_elastic_loop_new(const WuBuElasticLoopCfg *cfg, uint64_t seed)
{
    if (!el_cfg_valid(cfg)) return NULL;
    WuBuElasticLoop *el = (WuBuElasticLoop *)calloc(1u, sizeof(*el));
    if (!el) return NULL;
    el->cfg = *cfg;
    el->d = cfg->d_model;
    el->F = cfg->d_ff;
    el->H = cfg->gdp_rank;
    el->C = cfg->kv_heads * cfg->kv_head_dim;
    el->R = cfg->adapter_rank;
    el->Kmax = cfg->n_loops;
    el->n_pre = cfg->n_input_layers;
    el->n_rec = cfg->n_recurrent_layers;
    el->n_out = cfg->n_output_layers;
    el->n_layers = el->n_pre + el->n_rec + el->n_out;

    size_t d = el->d, F = el->F, H = el->H, C = el->C, R = el->R, K = el->Kmax;
    size_t nr = el->n_rec;
    el->layer_w = (float *)calloc(el->n_layers * d * d, sizeof(float));
    el->layer_b = (float *)calloc(el->n_layers * d, sizeof(float));
    el->cond    = (float *)calloc(K * d, sizeof(float));
    el->ad_a    = (float *)calloc(K * d * R, sizeof(float));
    el->ad_b    = (float *)calloc(K * R * d, sizeof(float));
    el->ff_w1   = (float *)calloc(nr * F * d, sizeof(float));
    el->ff_b1   = (float *)calloc(nr * F, sizeof(float));
    el->ff_w3   = (float *)calloc(nr * F * d, sizeof(float));
    el->ff_w2   = (float *)calloc(nr * d * F, sizeof(float));
    el->ff_b2   = (float *)calloc(nr * d, sizeof(float));
    el->gdp_wk  = (float *)calloc(nr * H * d * d, sizeof(float));
    el->gdp_wb  = (float *)calloc(nr * H * d, sizeof(float));
    el->gdp_wv  = (float *)calloc(nr * d * d, sizeof(float));
    el->gdp_wq  = (float *)calloc(nr * d * d, sizeof(float));
    el->gdp_wa  = (float *)calloc(nr * d, sizeof(float));
    el->kv_wq   = (float *)calloc(nr * C * d, sizeof(float));
    el->kv_wk   = (float *)calloc(nr * C * d, sizeof(float));
    el->kv_wv   = (float *)calloc(nr * C * d, sizeof(float));
    el->kv_wo   = (float *)calloc(nr * d * C, sizeof(float));

    if (!el->layer_w || !el->layer_b || !el->cond || !el->ad_a || !el->ad_b ||
        !el->ff_w1 || !el->ff_b1 || !el->ff_w3 || !el->ff_w2 || !el->ff_b2 ||
        !el->gdp_wk || !el->gdp_wb || !el->gdp_wv || !el->gdp_wq || !el->gdp_wa ||
        !el->kv_wq || !el->kv_wk || !el->kv_wv || !el->kv_wo) {
        wubu_elastic_loop_free(el);
        return NULL;
    }

    uint64_t rng = seed ? seed : UINT64_C(0x57554255454C4153);
    double s_d = 1.0 / sqrt((double)d);
    double s_f = (F > 0u) ? (1.0 / sqrt((double)F)) : 0.0;
    el_fill_gauss(el->layer_w, el->n_layers * d * d, s_d, &rng);
    el_fill_gauss(el->ad_a, K * d * R, s_d, &rng);
    /* cond and ad_b stay zero so loop=1 is exact. */
    if (F > 0u) {
        el_fill_gauss(el->ff_w1, nr * F * d, s_d, &rng);
        el_fill_gauss(el->ff_w3, nr * F * d, s_d, &rng);
        el_fill_gauss(el->ff_w2, nr * d * F, s_f, &rng);
    }
    el_fill_gauss(el->gdp_wk, nr * H * d * d, s_d, &rng);
    el_fill_gauss(el->gdp_wb, nr * H * d, s_d, &rng);
    el_fill_gauss(el->gdp_wv, nr * d * d, s_d, &rng);
    el_fill_gauss(el->gdp_wq, nr * d * d, s_d, &rng);
    el_fill_gauss(el->gdp_wa, nr * d, s_d, &rng);
    el_fill_gauss(el->kv_wq, nr * C * d, s_d, &rng);
    el_fill_gauss(el->kv_wk, nr * C * d, s_d, &rng);
    el_fill_gauss(el->kv_wv, nr * C * d, s_d, &rng);
    el_fill_gauss(el->kv_wo, nr * d * C, s_d, &rng);
    return el;
}

void wubu_elastic_loop_free(WuBuElasticLoop *el)
{
    if (!el) return;
    free(el->layer_w); free(el->layer_b);
    free(el->cond); free(el->ad_a); free(el->ad_b);
    free(el->ff_w1); free(el->ff_b1); free(el->ff_w3); free(el->ff_w2); free(el->ff_b2);
    free(el->gdp_wk); free(el->gdp_wb); free(el->gdp_wv); free(el->gdp_wq); free(el->gdp_wa);
    free(el->kv_wq); free(el->kv_wk); free(el->kv_wv); free(el->kv_wo);
    free(el);
}

int wubu_elastic_loop_inject_fill(WuBuElasticLoop *el, uint32_t loop, float value)
{
    if (!el || loop >= el->Kmax) return -1;
    for (uint32_t i = 0u; i < el->d; i++) el->cond[(size_t)loop * el->d + i] = value;
    for (size_t i = 0u; i < (size_t)el->d * el->R; i++) el->ad_a[(size_t)loop * el->d * el->R + i] = value;
    for (size_t i = 0u; i < (size_t)el->R * el->d; i++) el->ad_b[(size_t)loop * el->R * el->d + i] = value;
    return 0;
}

static float el_dot(const float *a, const float *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += (double)a[i] * (double)b[i];
    return (float)s;
}

static float el_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* Hyperbolic residual layer: v' = v + s * (W v + b); h' = exp_0(v'). */
static void el_hyper_layer(const WuBuElasticLoop *el, uint32_t li,
                           const float *hin, float *hout,
                           float *tv, float *vout)
{
    const uint32_t d = el->d;
    const double c = el->cfg.curvature;
    const double rmax = el->cfg.max_norm_ratio;
    const double ls = el->cfg.layer_scale;
    const float *w = el->layer_w + (size_t)li * d * d;
    const float *b = el->layer_b + (size_t)li * d;
    wubu_elastic_log0(hin, d, c, tv);
    for (uint32_t i = 0u; i < d; i++) {
        double s = 0.0;
        const float *row = w + (size_t)i * d;
        for (uint32_t j = 0u; j < d; j++) s += (double)row[j] * (double)tv[j];
        vout[i] = (float)((double)tv[i] + ls * (s + (double)b[i]));
    }
    wubu_elastic_exp0(vout, d, c, rmax, hout);
}

/* One recurrent layer pass over the sequence (causal attention + GDP + FFN). */
static int el_recurrent_layer(WuBuElasticLoop *el, uint32_t li, uint32_t k_loop,
                              uint32_t n_loops, float *h, uint32_t T,
                              WuBuKvCacheMode kv_mode, float *kv_cache,
                              float *kv_loop, double *S)
{
    const uint32_t d = el->d;
    const uint32_t H = el->H;
    const size_t C = el->C;
    const double c = el->cfg.curvature;
    const double rmax = el->cfg.max_norm_ratio;
    const double ls = el->cfg.layer_scale;
    const uint32_t kv_heads = el->cfg.kv_heads;
    const uint32_t hd = el->cfg.kv_head_dim;

    float *v    = (float *)malloc((size_t)d * sizeof(float));
    float *v2   = (float *)malloc((size_t)d * sizeof(float));
    float *vout = (float *)malloc((size_t)d * sizeof(float));
    float *o    = (float *)malloc((size_t)d * sizeof(float));
    float *kg   = (float *)malloc((size_t)H * d * sizeof(float));
    float *bg   = (float *)malloc((size_t)H * sizeof(float));
    float *vg   = (float *)malloc((size_t)d * sizeof(float));
    float *qg   = (float *)malloc((size_t)d * sizeof(float));
    double *kgd = (double *)malloc((size_t)H * d * sizeof(double));
    double *bgd = (double *)malloc((size_t)H * sizeof(double));
    double *vgd = (double *)malloc((size_t)d * sizeof(double));
    double *qgd = (double *)malloc((size_t)d * sizeof(double));
    double *Sn  = (double *)malloc((size_t)d * d * sizeof(double));
    double *ogd = (double *)malloc((size_t)d * sizeof(double));
    float *qa   = (float *)malloc((C ? C : 1u) * sizeof(float));
    float *ka   = (float *)malloc((C ? C : 1u) * sizeof(float));
    float *va   = (float *)malloc((C ? C : 1u) * sizeof(float));
    float *attn = (float *)calloc(C ? C : 1u, sizeof(float));
    float *scores = (float *)malloc((size_t)T * sizeof(float));
    float *ffa = (float *)malloc((el->F ? el->F : 1u) * sizeof(float));
    float *ffy = (float *)malloc((size_t)d * sizeof(float));
    if (!v || !v2 || !vout || !o || !kg || !bg || !vg || !qg || !kgd || !bgd ||
        !vgd || !qgd || !Sn || !ogd || !qa || !ka || !va || !attn || !scores ||
        !ffa || !ffy) {
        free(v); free(v2); free(vout); free(o); free(kg); free(bg); free(vg); free(qg);
        free(kgd); free(bgd); free(vgd); free(qgd); free(Sn); free(ogd);
        free(qa); free(ka); free(va); free(attn); free(scores); free(ffa); free(ffy);
        return -1;
    }

    const float *wq = el->kv_wq + (size_t)li * C * d;
    const float *wk = el->kv_wk + (size_t)li * C * d;
    const float *wv = el->kv_wv + (size_t)li * C * d;
    const float *wo = el->kv_wo + (size_t)li * d * C;

    for (uint32_t t = 0u; t < T; t++) {
        wubu_elastic_log0(h + (size_t)t * d, d, c, v);

        if (C > 0u) {
            for (size_t cc = 0u; cc < C; cc++) {
                qa[cc] = el_dot(wq + cc * d, v, d);
                ka[cc] = el_dot(wk + cc * d, v, d);
                va[cc] = el_dot(wv + cc * d, v, d);
            }
            float *dst = kv_loop + (size_t)t * 2u * C;
            memcpy(dst, ka, C * sizeof(float));
            memcpy(dst + C, va, C * sizeof(float));
            if (kv_mode == WUBU_KV_CACHE_FULL && kv_cache) {
                float *cd = kv_cache + ((size_t)k_loop * T + t) * 2u * C;
                memcpy(cd, dst, 2u * C * sizeof(float));
            } else if (kv_mode == WUBU_KV_CACHE_LAST && kv_cache && k_loop + 1u == n_loops) {
                memcpy(kv_cache + (size_t)t * 2u * C, dst, 2u * C * sizeof(float));
            }
            memset(attn, 0, C * sizeof(float));
            if (kv_heads > 0u && hd > 0u) {
                for (uint32_t hh = 0u; hh < kv_heads; hh++) {
                    size_t base = (size_t)hh * hd;
                    double maxs = -1e30;
                    for (uint32_t s = 0u; s <= t; s++) {
                        const float *ks = kv_loop + ((size_t)s * 2u) * C + base;
                        double sc = 0.0;
                        for (uint32_t q = 0u; q < hd; q++) sc += (double)qa[base + q] * (double)ks[q];
                        sc /= sqrt((double)hd);
                        scores[s] = (float)sc;
                        if (sc > maxs) maxs = sc;
                    }
                    double sum = 0.0;
                    for (uint32_t s = 0u; s <= t; s++) {
                        double e = exp((double)scores[s] - maxs);
                        scores[s] = (float)e;
                        sum += e;
                    }
                    if (sum < 1e-30) sum = 1e-30;
                    for (uint32_t s = 0u; s <= t; s++) {
                        double p = (double)scores[s] / sum;
                        const float *vs = kv_loop + ((size_t)s * 2u + 1u) * C + base;
                        for (uint32_t q = 0u; q < hd; q++) {
                            attn[base + q] += (float)(p * (double)vs[q]);
                        }
                    }
                }
            }
            for (uint32_t i = 0u; i < d; i++) {
                double s = 0.0;
                const float *row = wo + (size_t)i * C;
                for (size_t cc = 0u; cc < C; cc++) s += (double)row[cc] * (double)attn[cc];
                v2[i] = (float)((double)v[i] + ls * s);
            }
        } else {
            memcpy(v2, v, (size_t)d * sizeof(float));
        }

        /* GDP recurrence step */
        const float *gwk = el->gdp_wk + (size_t)li * H * d * d;
        const float *gwb = el->gdp_wb + (size_t)li * H * d;
        const float *gwv = el->gdp_wv + (size_t)li * d * d;
        const float *gwq = el->gdp_wq + (size_t)li * d * d;
        const float *gwa = el->gdp_wa + (size_t)li * d;
        for (uint32_t hh = 0u; hh < H; hh++) {
            const float *wk_h = gwk + (size_t)hh * d * d;
            for (uint32_t j = 0u; j < d; j++) {
                double s = 0.0;
                const float *row = wk_h + (size_t)j * d;
                for (uint32_t i = 0u; i < d; i++) s += (double)row[i] * (double)v2[i];
                kg[hh * d + j] = tanhf((float)s);
            }
            double bs = 0.0;
            const float *brow = gwb + (size_t)hh * d;
            for (uint32_t i = 0u; i < d; i++) bs += (double)brow[i] * (double)v2[i];
            bg[hh] = el_sigmoid((float)bs);
        }
        for (uint32_t i = 0u; i < d; i++) {
            vg[i] = el_dot(gwv + (size_t)i * d, v2, d);
            qg[i] = el_dot(gwq + (size_t)i * d, v2, d);
        }
        float ag = el_sigmoid(el_dot(gwa, v2, d));
        for (uint32_t i = 0u; i < d; i++) {
            vgd[i] = (double)vg[i];
            qgd[i] = (double)qg[i];
        }
        for (uint32_t i = 0u; i < (size_t)H * d; i++) kgd[i] = (double)kg[i];
        for (uint32_t i = 0u; i < H; i++) bgd[i] = (double)bg[i];
        if (wubu_gdp_step_forward(S, kgd, bgd, vgd, (double)ag, qgd, d, H, Sn, ogd) != 0) {
            free(v); free(v2); free(vout); free(o); free(kg); free(bg); free(vg); free(qg);
            free(kgd); free(bgd); free(vgd); free(qgd); free(Sn); free(ogd);
            free(qa); free(ka); free(va); free(attn); free(scores); free(ffa); free(ffy);
            return -1;
        }
        memcpy(S, Sn, (size_t)d * d * sizeof(double));
        for (uint32_t i = 0u; i < d; i++) o[i] = (float)ogd[i];
        for (uint32_t i = 0u; i < d; i++) v2[i] = (float)((double)v2[i] + ls * (double)o[i]);

        /* FFN sublayer */
        if (el->F > 0u) {
            const float *fw1 = el->ff_w1 + (size_t)li * el->F * d;
            const float *fb1 = el->ff_b1 + (size_t)li * el->F;
            const float *fw2 = el->ff_w2 + (size_t)li * d * el->F;
            const float *fb2 = el->ff_b2 + (size_t)li * d;
            if (el->cfg.ffn_act == (uint32_t)WUBU_ELASTIC_FFN_RELU2) {
                for (uint32_t f = 0u; f < el->F; f++) {
                    double s = (double)fb1[f];
                    const float *row = fw1 + (size_t)f * d;
                    for (uint32_t i = 0u; i < d; i++) s += (double)row[i] * (double)v2[i];
                    double r = (s > 0.0) ? s : 0.0;
                    ffa[f] = (float)(r * r);
                }
                for (uint32_t i = 0u; i < d; i++) {
                    double s = (double)fb2[i];
                    const float *row = fw2 + (size_t)i * el->F;
                    for (uint32_t f = 0u; f < el->F; f++) s += (double)row[f] * (double)ffa[f];
                    ffy[i] = (float)s;
                }
            } else {
                const float *fw3 = el->ff_w3 + (size_t)li * el->F * d;
                for (uint32_t f = 0u; f < el->F; f++) {
                    float g = el_dot(fw1 + (size_t)f * d, v2, d) + fb1[f];
                    float u = el_dot(fw3 + (size_t)f * d, v2, d);
                    ffa[f] = g * el_sigmoid(g) * u;
                }
                for (uint32_t i = 0u; i < d; i++) {
                    ffy[i] = fb2[i] + el_dot(fw2 + (size_t)i * el->F, ffa, el->F);
                }
            }
            for (uint32_t i = 0u; i < d; i++) v2[i] = (float)((double)v2[i] + ls * (double)ffy[i]);
        }

        /* residual linear layer + ball projection */
        const float *lw = el->layer_w + (size_t)(el->n_pre + li) * d * d;
        const float *lb = el->layer_b + (size_t)(el->n_pre + li) * d;
        for (uint32_t i = 0u; i < d; i++) {
            double s = 0.0;
            const float *row = lw + (size_t)i * d;
            for (uint32_t j = 0u; j < d; j++) s += (double)row[j] * (double)v2[j];
            vout[i] = (float)((double)v2[i] + ls * (s + (double)lb[i]));
        }
        wubu_elastic_exp0(vout, d, c, rmax, h + (size_t)t * d);
    }

    free(v); free(v2); free(vout); free(o); free(kg); free(bg); free(vg); free(qg);
    free(kgd); free(bgd); free(vgd); free(qgd); free(Sn); free(ogd);
    free(qa); free(ka); free(va); free(attn); free(scores); free(ffa); free(ffy);
    return 0;
}

int wubu_elastic_loop_forward(WuBuElasticLoop *el,
                              const float *x, uint32_t T,
                              uint32_t n_loops,
                              WuBuKvCacheMode kv_mode,
                              float *out,
                              WuBuElasticLoopStats *stats)
{
    if (!el || !x || !out || T == 0u) return -1;
    if (n_loops == 0u) n_loops = el->cfg.n_loops;
    if (n_loops > el->Kmax) return -1;
    const uint32_t d = el->d;
    const double c = el->cfg.curvature;
    const double rmax = el->cfg.max_norm_ratio;
    const size_t C = el->C;

    float *h  = (float *)malloc((size_t)T * d * sizeof(float));
    float *h0 = (float *)malloc((size_t)T * d * sizeof(float));
    float *tv = (float *)malloc((size_t)d * sizeof(float));
    float *vo = (float *)malloc((size_t)d * sizeof(float));
    float *sumv = (float *)malloc((size_t)d * sizeof(float));
    float *kv_loop = (float *)calloc((size_t)T * 2u * (C ? C : 1u), sizeof(float));
    size_t kv_elems = (kv_mode == WUBU_KV_CACHE_FULL) ? ((size_t)n_loops * T * 2u * C)
                                                      : ((size_t)T * 2u * C);
    float *kv_cache = (kv_elems > 0u) ? (float *)calloc(kv_elems, sizeof(float)) : NULL;
    double *S = (double *)calloc((size_t)el->n_rec * d * d, sizeof(double));
    float alpha[WUBU_ELASTIC_MAX_LOOPS], beta[WUBU_ELASTIC_MAX_LOOPS];
    float *rvec = (float *)malloc((el->R ? el->R : 1u) * sizeof(float));
    if (!h || !h0 || !tv || !vo || !sumv || !kv_loop || !S || !rvec ||
        (kv_elems > 0u && !kv_cache)) {
        free(h); free(h0); free(tv); free(vo); free(sumv); free(kv_loop);
        free(kv_cache); free(S); free(rvec);
        return -1;
    }
    wubu_elastic_loop_schedule(n_loops, alpha, beta);

    for (uint32_t t = 0u; t < T; t++) {
        wubu_elastic_exp0(x + (size_t)t * d, d, c, rmax, h + (size_t)t * d);
    }
    /* Prelude */
    for (uint32_t l = 0u; l < el->n_pre; l++) {
        for (uint32_t t = 0u; t < T; t++) {
            float *ht = h + (size_t)t * d;
            el_hyper_layer(el, l, ht, sumv, tv, vo);
            memcpy(ht, sumv, (size_t)d * sizeof(float));
        }
    }
    memcpy(h0, h, (size_t)T * d * sizeof(float));

    for (uint32_t k = 0u; k < n_loops; k++) {
        /* loop-step conditioning + low-rank tangent adapter (k > 0 only so
         * loop=1 is exact even with non-zero adapters) */
        if (k > 0u) {
            const float *ck = el->cond + (size_t)k * d;
            const float *ak = el->ad_a + (size_t)k * d * el->R;
            const float *bk = el->ad_b + (size_t)k * el->R * d;
            for (uint32_t t = 0u; t < T; t++) {
                wubu_elastic_log0(h + (size_t)t * d, d, c, tv);
                for (uint32_t i = 0u; i < d; i++) tv[i] += ck[i];
                if (el->R > 0u) {
                    for (uint32_t r = 0u; r < el->R; r++) {
                        rvec[r] = el_dot(ak + (size_t)r * d, tv, d);
                    }
                    for (uint32_t i = 0u; i < d; i++) {
                        tv[i] += el_dot(bk + (size_t)i * el->R, rvec, el->R);
                    }
                }
                wubu_elastic_exp0(tv, d, c, rmax, h + (size_t)t * d);
            }
        }
        for (uint32_t li = 0u; li < el->n_rec; li++) {
            if (el_recurrent_layer(el, li, k, n_loops, h, T, kv_mode,
                                   kv_cache, kv_loop, S + (size_t)li * d * d) != 0) {
                free(h); free(h0); free(tv); free(vo); free(sumv); free(kv_loop);
                free(kv_cache); free(S); free(rvec);
                return -1;
            }
        }
        if (k + 1u < n_loops) {
            for (uint32_t t = 0u; t < T; t++) {
                float *ht = h + (size_t)t * d;
                float *h0t = h0 + (size_t)t * d;
                wubu_elastic_log0(ht, d, c, tv);
                wubu_elastic_log0(h0t, d, c, vo);
                for (uint32_t i = 0u; i < d; i++) tv[i] = (float)(alpha[k] * tv[i] + beta[k] * vo[i]);
                wubu_elastic_exp0(tv, d, c, rmax, ht);
            }
        }
    }
    /* Coda */
    for (uint32_t l = 0u; l < el->n_out; l++) {
        uint32_t li = el->n_pre + el->n_rec + l;
        for (uint32_t t = 0u; t < T; t++) {
            float *ht = h + (size_t)t * d;
            el_hyper_layer(el, li, ht, sumv, tv, vo);
            memcpy(ht, sumv, (size_t)d * sizeof(float));
        }
    }
    memcpy(out, h, (size_t)T * d * sizeof(float));

    if (stats) {
        double max_bn2 = 0.0, sum_r = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            double r2 = el_sqnorm(out + (size_t)t * d, d);
            if (c * r2 > max_bn2) max_bn2 = c * r2;
            sum_r += sqrt(c * r2);
        }
        memset(stats, 0, sizeof(*stats));
        stats->n_loops = n_loops;
        stats->kv_full_elems = (size_t)n_loops * T * 2u * C;
        stats->kv_last_elems = (size_t)T * 2u * C;
        stats->kv_reduction = (stats->kv_last_elems > 0u)
                            ? ((double)stats->kv_full_elems / (double)stats->kv_last_elems)
                            : 1.0;
        stats->max_bn2 = max_bn2;
        stats->final_radius = sum_r / (double)T;
        double an = 0.0;
        for (size_t i = 0u; i < (size_t)el->Kmax * el->R * d; i++) an += (double)el->ad_b[i] * (double)el->ad_b[i];
        stats->adapter_norm = sqrt(an);
    }

    free(h); free(h0); free(tv); free(vo); free(sumv); free(kv_loop);
    free(kv_cache); free(S); free(rvec);
    return 0;
}