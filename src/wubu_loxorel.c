/*
 * wubu_loxorel.c -- passive epsilon-Loxo-Rel causal propagator (opt-in).
 *
 * Spin Transformer paper section 5.1, Definition 1, Eqs. (5.1)-(5.4).
 * See include/wubu_loxorel.h for the operator definitions.  Every paper
 * number is an unreproduced claim until the local same-seed gate agrees.
 */
#include "wubu_loxorel.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_LOXOREL_EPS_TOL 1e-12

int wubu_loxorel_validate(const WuBuLoxoRelCfg *cfg)
{
    if (!cfg) return -1;
    if (cfg->n_heads == 0u) return -2;
    if (cfg->d_head < 2u || (cfg->d_head & 1u) != 0u) return -3;
    if (!isfinite(cfg->eps_rel) || !(cfg->eps_rel > 0.0)) return -4;
    if (!cfg->gamma || !cfg->eta || !cfg->omega) return -5;
    const size_t m = cfg->d_head / 2u;
    for (uint32_t h = 0; h < cfg->n_heads; h++) {
        double g = cfg->gamma[h];
        if (!isfinite(g) || g < 0.0) return -6;
        for (size_t r = 0; r < m; r++) {
            const size_t idx = (size_t)h * m + r;
            double e = cfg->eta[idx];
            double w = cfg->omega[idx];
            if (!isfinite(e) || !isfinite(w)) return -7;
            if (fabs(e) > g + WUBU_LOXOREL_EPS_TOL) return -8;
        }
    }
    return 0;
}

int wubu_loxorel_params_from_rope(uint32_t n_heads, uint32_t d_head,
                                  double rope_base, double gamma,
                                  double eta_scale, double omega_scale,
                                  double *gamma_out, double *eta_out,
                                  double *omega_out)
{
    if (n_heads == 0u || d_head < 2u || (d_head & 1u) != 0u) return -1;
    if (!isfinite(rope_base) || !(rope_base > 1.0)) return -2;
    if (!isfinite(gamma) || gamma < 0.0) return -3;
    if (!isfinite(eta_scale) || !isfinite(omega_scale)) return -4;
    if (!gamma_out || !eta_out || !omega_out) return -5;
    const size_t m = d_head / 2u;
    for (uint32_t h = 0; h < n_heads; h++) {
        gamma_out[h] = gamma;
        for (size_t r = 0; r < m; r++) {
            const size_t idx = (size_t)h * m + r;
            const double freq = pow(rope_base, -2.0 * (double)r / (double)d_head);
            const double om = omega_scale * freq;
            double et = eta_scale * freq;
            if (et > gamma) et = gamma;
            if (et < -gamma) et = -gamma;
            omega_out[idx] = om;
            eta_out[idx] = et;
        }
    }
    return 0;
}

static int loxo_plane_rates(const WuBuLoxoRelCfg *cfg, uint32_t head, size_t r,
                            double *gamma, double *eta, double *omega)
{
    const size_t m = cfg->d_head / 2u;
    const size_t idx = (size_t)head * m + r;
    *gamma = cfg->gamma[head];
    *eta   = cfg->eta[idx];
    *omega = cfg->omega[idx];
    return 0;
}

int wubu_loxorel_propagate(const WuBuLoxoRelCfg *cfg, uint32_t head,
                           double lag, const double *k, double *out)
{
    if (wubu_loxorel_validate(cfg) != 0) return -1;
    if (head >= cfg->n_heads || !k || !out) return -2;
    if (!isfinite(lag)) return -3;
    const size_t dh = cfg->d_head;
    if (lag < 0.0) {
        for (size_t j = 0; j < dh; j++) out[j] = 0.0;
        return 0;
    }
    const size_t m = dh / 2u;
    for (size_t r = 0; r < m; r++) {
        double g, e, w;
        loxo_plane_rates(cfg, head, r, &g, &e, &w);
        const double decay = exp(-0.5 * (g - e) * lag);
        const double theta = w * lag;
        const double c = cos(theta), s = sin(theta);
        const double x = k[2u * r];
        const double y = k[2u * r + 1u];
        out[2u * r]      = decay * ( x * c + y * s);
        out[2u * r + 1u] = decay * (-x * s + y * c);
    }
    return 0;
}

/* Helper used by survival and transport: squared Euclidean norm. */
static double loxo_norm2(const double *v, size_t n)
{
    double s = 0.0;
    for (size_t j = 0; j < n; j++) s += v[j] * v[j];
    return s;
}

double wubu_loxorel_survival(const WuBuLoxoRelCfg *cfg, uint32_t head,
                             double lag, const double *k)
{
    if (wubu_loxorel_validate(cfg) != 0) return 0.0;
    if (head >= cfg->n_heads || !k || !isfinite(lag) || lag < 0.0) return 0.0;
    const size_t dh = cfg->d_head;
    const size_t m = dh / 2u;
    double gk2 = 0.0;
    double decay_sum = 0.0;
    for (size_t r = 0; r < m; r++) {
        double g, e, w;
        loxo_plane_rates(cfg, head, r, &g, &e, &w);
        const double decay = exp(-0.5 * (g - e) * lag);
        const double theta = w * lag;
        const double c = cos(theta), s = sin(theta);
        const double x = k[2u * r];
        const double y = k[2u * r + 1u];
        const double ox = decay * ( x * c + y * s);
        const double oy = decay * (-x * s + y * c);
        gk2 += ox * ox + oy * oy;
        decay_sum += exp(-(g - e) * lag);
    }
    const double eps = cfg->eps_rel;
    const double den = loxo_norm2(k, dh) + eps * eps;
    const double num = gk2 + (eps * eps / (double)m) * decay_sum;
    if (!(den > 0.0) || !isfinite(num)) return 0.0;
    return num / den;
}

int wubu_loxorel_transport_key(const WuBuLoxoRelCfg *cfg, uint32_t head,
                               double lag, const double *k, double *out)
{
    if (wubu_loxorel_validate(cfg) != 0) return -1;
    if (head >= cfg->n_heads || !k || !out) return -2;
    if (!isfinite(lag)) return -3;
    const size_t dh = cfg->d_head;
    if (lag < 0.0) {
        for (size_t j = 0; j < dh; j++) out[j] = 0.0;
        return 0;
    }
    const size_t m = dh / 2u;
    double gk2 = 0.0;
    double decay_sum = 0.0;
    for (size_t r = 0; r < m; r++) {
        double g, e, w;
        loxo_plane_rates(cfg, head, r, &g, &e, &w);
        const double decay = exp(-0.5 * (g - e) * lag);
        const double theta = w * lag;
        const double c = cos(theta), s = sin(theta);
        const double x = k[2u * r];
        const double y = k[2u * r + 1u];
        out[2u * r]      = decay * ( x * c + y * s);
        out[2u * r + 1u] = decay * (-x * s + y * c);
        gk2 += out[2u * r] * out[2u * r] + out[2u * r + 1u] * out[2u * r + 1u];
        decay_sum += exp(-(g - e) * lag);
    }
    const double eps = cfg->eps_rel;
    const double den = loxo_norm2(k, dh) + eps * eps;
    const double num = gk2 + (eps * eps / (double)m) * decay_sum;
    const double K = (den > 0.0) ? (num / den) : 0.0;
    if (!(K > 0.0) || !isfinite(K)) {
        for (size_t j = 0; j < dh; j++) out[j] = 0.0;
        return 0;
    }
    const double inv_s = 1.0 / sqrt(K);
    for (size_t j = 0; j < dh; j++) out[j] *= inv_s;
    return 0;
}

static int loxo_finite_span(const double *v, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* Precomputed per-lag plane terms for one head: decay, squared decay and the
 * plane rotation cosine/sine for integer lags 0..n_lags-1.  Values are the
 * exact same expressions the pair loop used, evaluated once per lag instead
 * of once per (query, key) pair. */
typedef struct {
    size_t m;
    size_t n_lags;
    double *decay;   /* [n_lags * m] exp(-0.5 (Gamma - eta) lag) */
    double *decay2;  /* [n_lags * m] exp(-(Gamma - eta) lag) */
    double *cs;      /* [n_lags * m] cos(omega * lag) */
    double *sn;      /* [n_lags * m] sin(omega * lag) */
} LoxoLagTable;

static int loxo_lag_table_init(LoxoLagTable *tb, size_t n_lags, size_t m)
{
    tb->m = m;
    tb->n_lags = n_lags;
    const size_t n = n_lags * m;
    tb->decay  = (double *)malloc(n * sizeof(double));
    tb->decay2 = (double *)malloc(n * sizeof(double));
    tb->cs     = (double *)malloc(n * sizeof(double));
    tb->sn     = (double *)malloc(n * sizeof(double));
    if (!tb->decay || !tb->decay2 || !tb->cs || !tb->sn) return -1;
    return 0;
}

static void loxo_lag_table_free(LoxoLagTable *tb)
{
    free(tb->decay);
    free(tb->decay2);
    free(tb->cs);
    free(tb->sn);
    tb->decay = NULL;
    tb->decay2 = NULL;
    tb->cs = NULL;
    tb->sn = NULL;
}

static void loxo_plane_terms(const WuBuLoxoRelCfg *cfg, uint32_t head, size_t m,
                             double D, double *decay, double *decay2,
                             double *cs, double *sn)
{
    for (size_t r = 0; r < m; r++) {
        double g, e, w;
        loxo_plane_rates(cfg, head, r, &g, &e, &w);
        const double theta = w * D;
        decay[r]  = exp(-0.5 * (g - e) * D);
        decay2[r] = exp(-(g - e) * D);
        cs[r] = cos(theta);
        sn[r] = sin(theta);
    }
}

static void loxo_lag_table_build(LoxoLagTable *tb, const WuBuLoxoRelCfg *cfg,
                                 uint32_t head)
{
    const size_t m = tb->m;
    for (size_t lag = 0; lag < tb->n_lags; lag++) {
        const size_t off = lag * m;
        loxo_plane_terms(cfg, head, m, (double)lag,
                         tb->decay + off, tb->decay2 + off,
                         tb->cs + off, tb->sn + off);
    }
}

/* Fused survival + propagator action for one (query, key) pair using a
 * precomputed lag row.  Writes the unnormalized transported key into out and
 * returns K_rel.  Arithmetic order matches survival() and propagate(). */
static double loxo_pair_survival_transport(const double *decay,
                                           const double *decay2,
                                           const double *cs,
                                           const double *sn,
                                           size_t m, const double *k,
                                           double den, double eps2,
                                           double *out)
{
    double gk2 = 0.0;
    double decay_sum = 0.0;
    for (size_t r = 0; r < m; r++) {
        const double d = decay[r];
        const double c = cs[r];
        const double s = sn[r];
        const double x = k[2u * r];
        const double y = k[2u * r + 1u];
        const double ox = d * (x * c + y * s);
        const double oy = d * (-x * s + y * c);
        out[2u * r]      = ox;
        out[2u * r + 1u] = oy;
        gk2 += ox * ox + oy * oy;
        decay_sum += decay2[r];
    }
    const double num = gk2 + (eps2 / (double)m) * decay_sum;
    if (!(den > 0.0) || !isfinite(num)) return 0.0;
    return num / den;
}

static void loxo_lag_row(const LoxoLagTable *tb, const WuBuLoxoRelCfg *cfg,
                         uint32_t head, double D, double *scratch,
                         const double **decay, const double **decay2,
                         const double **cs, const double **sn)
{
    if (D == (double)(size_t)D && (size_t)D < tb->n_lags) {
        const size_t off = (size_t)D * tb->m;
        *decay  = tb->decay + off;
        *decay2 = tb->decay2 + off;
        *cs     = tb->cs + off;
        *sn     = tb->sn + off;
        return;
    }
    const size_t m = tb->m;
    loxo_plane_terms(cfg, head, m, D, scratch, scratch + m,
                     scratch + 2u * m, scratch + 3u * m);
    *decay  = scratch;
    *decay2 = scratch + m;
    *cs     = scratch + 2u * m;
    *sn     = scratch + 3u * m;
}

int wubu_loxorel_attention_forward(const WuBuLoxoRelCfg *cfg, uint32_t head,
                                   const double *q, const double *k,
                                   const double *v, const double *taus,
                                   size_t T, double beta, double *out)
{
    int rc = wubu_loxorel_validate(cfg);
    if (rc != 0) return rc;
    if (head >= cfg->n_heads) return -2;
    if (!q || !k || !v || !taus || !out) return -3;
    if (T == 0u) return -4;
    if (!isfinite(beta)) return -5;
    const size_t dh = cfg->d_head;
    const size_t m = dh / 2u;
    const size_t td = T * dh;
    for (size_t i = 0; i < T; i++)
        if (!isfinite(taus[i])) return -6;
    if (!loxo_finite_span(q, td) || !loxo_finite_span(k, td) ||
        !loxo_finite_span(v, td)) return -7;
    double *krow = (double *)malloc(td * sizeof(double));
    double *logits = (double *)malloc(T * sizeof(double));
    double *dens = (double *)malloc(T * sizeof(double));
    double *scratch = (double *)malloc(4u * m * sizeof(double));
    LoxoLagTable tb;
    memset(&tb, 0, sizeof(tb));
    if (!krow || !logits || !dens || !scratch ||
        loxo_lag_table_init(&tb, T, m) != 0) {
        free(krow);
        free(logits);
        free(dens);
        free(scratch);
        loxo_lag_table_free(&tb);
        return -8;
    }
    loxo_lag_table_build(&tb, cfg, head);
    const double eps = cfg->eps_rel;
    const double eps2 = eps * eps;
    for (size_t j = 0; j < T; j++)
        dens[j] = loxo_norm2(k + j * dh, dh) + eps2;
    for (size_t i = 0; i < T; i++) {
        const double *qi = q + i * dh;
        double *oi = out + i * dh;
        double maxlog = -INFINITY;
        for (size_t j = 0; j <= i; j++) logits[j] = -INFINITY;
        for (size_t j = 0; j <= i; j++) {
            const double D = taus[i] - taus[j];
            if (D < 0.0) continue;
            const double *decay, *decay2, *cs, *sn;
            loxo_lag_row(&tb, cfg, head, D, scratch, &decay, &decay2, &cs, &sn);
            const double *kj = k + j * dh;
            double *krj = krow + j * dh;
            const double K = loxo_pair_survival_transport(decay, decay2, cs, sn,
                                                          m, kj, dens[j], eps2,
                                                          krj);
            if (!(K > 0.0) || !isfinite(K)) continue;
            const double inv_s = 1.0 / sqrt(K);
            double dot = 0.0;
            for (size_t t = 0; t < dh; t++) {
                krj[t] *= inv_s;
                dot += qi[t] * krj[t];
            }
            const double sc = log(K) + beta * dot;
            if (!isfinite(sc)) continue;
            logits[j] = sc;
            if (sc > maxlog) maxlog = sc;
        }
        for (size_t t = 0; t < dh; t++) oi[t] = 0.0;
        if (!isfinite(maxlog)) continue;
        double Z = 0.0;
        for (size_t j = 0; j <= i; j++) {
            if (!isfinite(logits[j])) continue;
            const double wgt = exp(logits[j] - maxlog);
            Z += wgt;
            const double *vj = v + j * dh;
            for (size_t t = 0; t < dh; t++) oi[t] += wgt * vj[t];
        }
        if (Z > 0.0) {
            const double invZ = 1.0 / Z;
            for (size_t t = 0; t < dh; t++) oi[t] *= invZ;
        }
    }
    loxo_lag_table_free(&tb);
    free(krow);
    free(logits);
    free(dens);
    free(scratch);
    return 0;
}

int wubu_loxorel_attention_last_row_forward(const WuBuLoxoRelCfg *cfg,
                                            uint32_t head,
                                            const double *q, const double *k,
                                            const double *v, const double *taus,
                                            size_t T, double beta, double *out)
{
    int rc = wubu_loxorel_validate(cfg);
    if (rc != 0) return rc;
    if (head >= cfg->n_heads) return -2;
    if (!q || !k || !v || !taus || !out) return -3;
    if (T == 0u) return -4;
    if (!isfinite(beta)) return -5;
    const size_t dh = cfg->d_head;
    const size_t m = dh / 2u;
    const size_t td = T * dh;
    for (size_t i = 0; i < T; i++)
        if (!isfinite(taus[i])) return -6;
    if (!loxo_finite_span(q, td) || !loxo_finite_span(k, td) ||
        !loxo_finite_span(v, td)) return -7;
    double *krow = (double *)malloc(td * sizeof(double));
    double *logits = (double *)malloc(T * sizeof(double));
    double *dens = (double *)malloc(T * sizeof(double));
    double *scratch = (double *)malloc(4u * m * sizeof(double));
    LoxoLagTable tb;
    memset(&tb, 0, sizeof(tb));
    if (!krow || !logits || !dens || !scratch ||
        loxo_lag_table_init(&tb, T, m) != 0) {
        free(krow);
        free(logits);
        free(dens);
        free(scratch);
        loxo_lag_table_free(&tb);
        return -8;
    }
    loxo_lag_table_build(&tb, cfg, head);
    const double eps = cfg->eps_rel;
    const double eps2 = eps * eps;
    for (size_t j = 0; j < T; j++)
        dens[j] = loxo_norm2(k + j * dh, dh) + eps2;
    const size_t i = T - 1u;
    const double *qi = q + i * dh;
    double maxlog = -INFINITY;
    for (size_t j = 0; j <= i; j++) logits[j] = -INFINITY;
    for (size_t j = 0; j <= i; j++) {
        const double D = taus[i] - taus[j];
        if (D < 0.0) continue;
        const double *decay, *decay2, *cs, *sn;
        loxo_lag_row(&tb, cfg, head, D, scratch, &decay, &decay2, &cs, &sn);
        const double *kj = k + j * dh;
        double *krj = krow + j * dh;
        const double K = loxo_pair_survival_transport(decay, decay2, cs, sn,
                                                      m, kj, dens[j], eps2,
                                                      krj);
        if (!(K > 0.0) || !isfinite(K)) continue;
        const double inv_s = 1.0 / sqrt(K);
        double dot = 0.0;
        for (size_t t = 0; t < dh; t++) {
            krj[t] *= inv_s;
            dot += qi[t] * krj[t];
        }
        const double sc = log(K) + beta * dot;
        if (!isfinite(sc)) continue;
        logits[j] = sc;
        if (sc > maxlog) maxlog = sc;
    }
    for (size_t t = 0; t < dh; t++) out[t] = 0.0;
    if (isfinite(maxlog)) {
        double Z = 0.0;
        for (size_t j = 0; j <= i; j++) {
            if (!isfinite(logits[j])) continue;
            const double wgt = exp(logits[j] - maxlog);
            Z += wgt;
            const double *vj = v + j * dh;
            for (size_t t = 0; t < dh; t++) out[t] += wgt * vj[t];
        }
        if (Z > 0.0) {
            const double invZ = 1.0 / Z;
            for (size_t t = 0; t < dh; t++) out[t] *= invZ;
        }
    }
    loxo_lag_table_free(&tb);
    free(krow);
    free(logits);
    free(dens);
    free(scratch);
    return 0;
}

int wubu_loxorel_attention_backward(const WuBuLoxoRelCfg *cfg, uint32_t head,
                                    const double *q, const double *k,
                                    const double *v, const double *taus,
                                    size_t T, double beta, const double *dout,
                                    double *dq, double *dk, double *dv)
{
    int rc = wubu_loxorel_validate(cfg);
    if (rc != 0) return rc;
    if (head >= cfg->n_heads) return -2;
    if (!q || !k || !v || !taus || !dout || !dq || !dk || !dv) return -3;
    if (T == 0u) return -4;
    if (!isfinite(beta)) return -5;
    const size_t dh = cfg->d_head;
    const size_t m = dh / 2u;
    const size_t td = T * dh;
    for (size_t i = 0; i < T; i++)
        if (!isfinite(taus[i])) return -6;
    if (!loxo_finite_span(q, td) || !loxo_finite_span(k, td) ||
        !loxo_finite_span(v, td) || !loxo_finite_span(dout, td)) return -7;
    double *krow = (double *)malloc(td * sizeof(double));
    double *logits = (double *)malloc(T * sizeof(double));
    double *oib = (double *)malloc(dh * sizeof(double));
    double *Kvals = (double *)malloc(T * sizeof(double));
    double *dens = (double *)malloc(T * sizeof(double));
    double *scratch = (double *)malloc(4u * m * sizeof(double));
    LoxoLagTable tb;
    memset(&tb, 0, sizeof(tb));
    if (!krow || !logits || !oib || !Kvals || !dens || !scratch ||
        loxo_lag_table_init(&tb, T, m) != 0) {
        free(krow);
        free(logits);
        free(oib);
        free(Kvals);
        free(dens);
        free(scratch);
        loxo_lag_table_free(&tb);
        return -8;
    }
    loxo_lag_table_build(&tb, cfg, head);
    const double eps = cfg->eps_rel;
    const double eps2 = eps * eps;
    for (size_t j = 0; j < T; j++)
        dens[j] = loxo_norm2(k + j * dh, dh) + eps2;
    for (size_t i = 0; i < T; i++) {
        const double *qi = q + i * dh;
        const double *doi = dout + i * dh;
        double maxlog = -INFINITY;
        for (size_t j = 0; j <= i; j++) logits[j] = -INFINITY;
        for (size_t j = 0; j <= i; j++) {
            const double D = taus[i] - taus[j];
            if (D < 0.0) continue;
            const double *decay, *decay2, *cs, *sn;
            loxo_lag_row(&tb, cfg, head, D, scratch, &decay, &decay2, &cs, &sn);
            const double *kj = k + j * dh;
            double *krj = krow + j * dh;
            const double K = loxo_pair_survival_transport(decay, decay2, cs, sn,
                                                          m, kj, dens[j], eps2,
                                                          krj);
            if (!(K > 0.0) || !isfinite(K)) continue;
            const double inv_s = 1.0 / sqrt(K);
            double dot = 0.0;
            for (size_t t = 0; t < dh; t++) {
                krj[t] *= inv_s;
                dot += qi[t] * krj[t];
            }
            const double sc = log(K) + beta * dot;
            if (!isfinite(sc)) continue;
            logits[j] = sc;
            Kvals[j] = K;
            if (sc > maxlog) maxlog = sc;
        }
        if (!isfinite(maxlog)) continue;
        double Z = 0.0;
        for (size_t t = 0; t < dh; t++) oib[t] = 0.0;
        for (size_t j = 0; j <= i; j++) {
            if (!isfinite(logits[j])) continue;
            const double wgt = exp(logits[j] - maxlog);
            logits[j] = wgt;
            Z += wgt;
            const double *vj = v + j * dh;
            for (size_t t = 0; t < dh; t++) oib[t] += wgt * vj[t];
        }
        if (!(Z > 0.0)) continue;
        const double invZ = 1.0 / Z;
        for (size_t t = 0; t < dh; t++) oib[t] *= invZ;
        double do_dot = 0.0;
        for (size_t t = 0; t < dh; t++) do_dot += doi[t] * oib[t];
        for (size_t j = 0; j <= i; j++) {
            if (!isfinite(logits[j]) || !(logits[j] > 0.0)) continue;
            const double D = taus[i] - taus[j];
            if (D < 0.0) continue;
            const double *kj = k + j * dh;
            const double *vj = v + j * dh;
            const double *krj = krow + j * dh;
            const double K = Kvals[j];
            if (!(K > 0.0) || !isfinite(K)) continue;
            const double pj = logits[j] * invZ;
            double dv_dot = 0.0;
            for (size_t t = 0; t < dh; t++) dv_dot += doi[t] * vj[t];
            const double dlogit = pj * (dv_dot - do_dot);
            double *dqi = dq + i * dh;
            double *dkj = dk + j * dh;
            double *dvj = dv + j * dh;
            for (size_t t = 0; t < dh; t++) {
                dqi[t] += beta * dlogit * krj[t];
                dvj[t] += pj * doi[t];
            }
            const double inv_s = 1.0 / sqrt(K);
            const double *decay, *decay2, *cs, *sn;
            loxo_lag_row(&tb, cfg, head, D, scratch, &decay, &decay2, &cs, &sn);
            double dot_dkeps_keps = 0.0;
            for (size_t r = 0; r < m; r++) {
                const double d = decay[r];
                const double c = cs[r];
                const double s = sn[r];
                const double dk0 = beta * dlogit * qi[2u * r];
                const double dk1 = beta * dlogit * qi[2u * r + 1u];
                dot_dkeps_keps += dk0 * krj[2u * r] + dk1 * krj[2u * r + 1u];
                const double gt0 = d * (dk0 * c - dk1 * s);
                const double gt1 = d * (dk0 * s + dk1 * c);
                dkj[2u * r]      += inv_s * gt0;
                dkj[2u * r + 1u] += inv_s * gt1;
            }
            const double dlogK = dlogit - 0.5 * dot_dkeps_keps;
            const double dK = dlogK / K;
            const double den = dens[j];
            if (den > 0.0 && isfinite(dK)) {
                const double coef = dK * 2.0 / den;
                for (size_t r = 0; r < m; r++) {
                    const double fac = coef * (decay2[r] - K);
                    dkj[2u * r]      += fac * kj[2u * r];
                    dkj[2u * r + 1u] += fac * kj[2u * r + 1u];
                }
            }
        }
    }
    loxo_lag_table_free(&tb);
    free(krow);
    free(logits);
    free(oib);
    free(Kvals);
    free(dens);
    free(scratch);
    return 0;
}

static int loxo_gather_head(const float *x, size_t T, size_t H, size_t DH,
                            size_t h, double *out)
{
    if (!x || !out || T == 0u || H == 0u || DH == 0u || h >= H) return -1;
    for (size_t t = 0; t < T; t++) {
        const float *src = x + t * H * DH + h * DH;
        double *dst = out + t * DH;
        for (size_t j = 0; j < DH; j++) dst[j] = (double)src[j];
    }
    return 0;
}

int wubu_loxorel_sequence_forward(const WuBuLoxoRelCfg *cfg, double beta,
                                  const float *x, size_t T, size_t pos_offset,
                                  float *out)
{
    int rc = wubu_loxorel_validate(cfg);
    if (rc != 0) return rc;
    if (!x || !out) return -2;
    if (T == 0u || T > SIZE_MAX / (size_t)cfg->n_heads / cfg->d_head) return -3;
    if (!isfinite(beta)) return -4;
    const size_t H = cfg->n_heads;
    const size_t DH = cfg->d_head;
    const size_t td = T * DH;
    double *xb = (double *)malloc(td * sizeof(double));
    double *ob = (double *)malloc(td * sizeof(double));
    double *taus = (double *)malloc(T * sizeof(double));
    if (!xb || !ob || !taus) {
        free(xb);
        free(ob);
        free(taus);
        return -5;
    }
    for (size_t t = 0; t < T; t++) taus[t] = (double)(pos_offset + t);
    for (size_t h = 0; h < H; h++) {
        if (loxo_gather_head(x, T, H, DH, h, xb) != 0) {
            free(xb); free(ob); free(taus);
            return -6;
        }
        int arc = wubu_loxorel_attention_forward(cfg, (uint32_t)h, xb, xb, xb,
                                                 taus, T, beta, ob);
        if (arc != 0) {
            free(xb); free(ob); free(taus);
            return arc;
        }
        for (size_t t = 0; t < T; t++) {
            float *dst = out + t * H * DH + h * DH;
            const double *src = ob + t * DH;
            for (size_t j = 0; j < DH; j++) dst[j] = (float)src[j];
        }
    }
    free(xb);
    free(ob);
    free(taus);
    return 0;
}

int wubu_loxorel_sequence_backward(const WuBuLoxoRelCfg *cfg, double beta,
                                   const float *x, size_t T, size_t pos_offset,
                                   const float *dy, float *dx)
{
    int rc = wubu_loxorel_validate(cfg);
    if (rc != 0) return rc;
    if (!x || !dy || !dx) return -2;
    if (T == 0u || T > SIZE_MAX / (size_t)cfg->n_heads / cfg->d_head) return -3;
    if (!isfinite(beta)) return -4;
    const size_t H = cfg->n_heads;
    const size_t DH = cfg->d_head;
    const size_t td = T * DH;
    double *xb = (double *)malloc(td * sizeof(double));
    double *dyb = (double *)malloc(td * sizeof(double));
    double *dq = (double *)malloc(td * sizeof(double));
    double *dk = (double *)malloc(td * sizeof(double));
    double *dv = (double *)malloc(td * sizeof(double));
    double *taus = (double *)malloc(T * sizeof(double));
    if (!xb || !dyb || !dq || !dk || !dv || !taus) {
        free(xb); free(dyb); free(dq); free(dk); free(dv); free(taus);
        return -5;
    }
    for (size_t t = 0; t < T; t++) taus[t] = (double)(pos_offset + t);
    for (size_t h = 0; h < H; h++) {
        if (loxo_gather_head(x, T, H, DH, h, xb) != 0 ||
            loxo_gather_head(dy, T, H, DH, h, dyb) != 0) {
            free(xb); free(dyb); free(dq); free(dk); free(dv); free(taus);
            return -6;
        }
        memset(dq, 0, td * sizeof(double));
        memset(dk, 0, td * sizeof(double));
        memset(dv, 0, td * sizeof(double));
        int arc = wubu_loxorel_attention_backward(cfg, (uint32_t)h, xb, xb, xb,
                                                  taus, T, beta, dyb, dq, dk, dv);
        if (arc != 0) {
            free(xb); free(dyb); free(dq); free(dk); free(dv); free(taus);
            return arc;
        }
        for (size_t t = 0; t < T; t++) {
            float *dst = dx + t * H * DH + h * DH;
            for (size_t j = 0; j < DH; j++) {
                const size_t k = t * DH + j;
                dst[j] += (float)(dq[k] + dk[k] + dv[k]);
            }
        }
    }
    free(xb);
    free(dyb);
    free(dq);
    free(dk);
    free(dv);
    free(taus);
    return 0;
}

int wubu_loxorel_step_forward(const WuBuLoxoRelCfg *cfg, double beta,
                              const float *hist, size_t count,
                              size_t n_heads, size_t d_head, float *out)
{
    int rc = wubu_loxorel_validate(cfg);
    if (rc != 0) return rc;
    if (!hist || !out || count == 0u || n_heads == 0u || d_head == 0u) return -2;
    if (n_heads != (size_t)cfg->n_heads || d_head != (size_t)cfg->d_head) return -3;
    if (!isfinite(beta)) return -4;
    const size_t td = count * d_head;
    double *xb = (double *)malloc(td * sizeof(double));
    double *ob = (double *)malloc(td * sizeof(double));
    double *taus = (double *)malloc(count * sizeof(double));
    if (!xb || !ob || !taus) {
        free(xb); free(ob); free(taus);
        return -5;
    }
    for (size_t t = 0; t < count; t++) taus[t] = (double)t;
    for (size_t h = 0; h < n_heads; h++) {
        if (loxo_gather_head(hist, count, n_heads, d_head, h, xb) != 0) {
            free(xb); free(ob); free(taus);
            return -6;
        }
        int arc = wubu_loxorel_attention_last_row_forward(cfg, (uint32_t)h,
                                                          xb, xb, xb,
                                                          taus, count, beta,
                                                          ob);
        if (arc != 0) {
            free(xb); free(ob); free(taus);
            return arc;
        }
        for (size_t j = 0; j < d_head; j++) out[h * d_head + j] = (float)ob[j];
    }
    free(xb);
    free(ob);
    free(taus);
    return 0;
}
