/*
 * wubu_curv_moe.c -- HELM-MiCE-style mixture of Poincare curvature experts.
 *
 * See include/wubu_curv_moe.h for the contract. Every quantity that could be
 * a manifold constant or hyperparameter is read from WuBuCurvMoECfg; the
 * caller (WuBuModel) derives them from WuBuConfig.
 */
#include "wubu_curv_moe.h"
#include "wubu_ball_moe.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------- calibration capture ---------- */

#define MOE_CAP_MAX_LAYERS 64u
#define MOE_CAP_MAX_EXPERTS 16u

static float *g_moe_cap_buf = NULL;
static size_t g_moe_cap_rows_per = 0u;
static uint32_t g_moe_cap_dim = 0u;
static uint32_t g_moe_cap_layers = 0u;
static uint32_t g_moe_cap_experts = 0u;
static size_t g_moe_cap_n[MOE_CAP_MAX_LAYERS][MOE_CAP_MAX_EXPERTS];
static uint32_t g_moe_cap_layer = UINT32_MAX;
static int g_moe_cap_on = 0;

void wubu_moe_capture_begin(float *buf, size_t rows_per, uint32_t dim,
                            uint32_t layers, uint32_t experts)
{
    g_moe_cap_buf = buf;
    g_moe_cap_rows_per = rows_per;
    g_moe_cap_dim = dim;
    g_moe_cap_layers = layers;
    g_moe_cap_experts = experts;
    memset(g_moe_cap_n, 0, sizeof(g_moe_cap_n));
    g_moe_cap_layer = UINT32_MAX;
    g_moe_cap_on = (buf != NULL && rows_per > 0u && dim > 0u &&
                    layers <= MOE_CAP_MAX_LAYERS && experts <= MOE_CAP_MAX_EXPERTS);
}

void wubu_moe_capture_end(void)
{
    g_moe_cap_on = 0;
    g_moe_cap_buf = NULL;
}

void wubu_moe_capture_set_layer(uint32_t layer)
{
    g_moe_cap_layer = layer;
}

size_t wubu_moe_capture_rows(uint32_t layer, uint32_t expert)
{
    if (layer >= MOE_CAP_MAX_LAYERS || expert >= MOE_CAP_MAX_EXPERTS) return 0u;
    return g_moe_cap_n[layer][expert];
}

const float *wubu_moe_capture_data(uint32_t layer, uint32_t expert)
{
    if (layer >= MOE_CAP_MAX_LAYERS || expert >= MOE_CAP_MAX_EXPERTS ||
        !g_moe_cap_buf || layer >= g_moe_cap_layers || expert >= g_moe_cap_experts)
        return NULL;
    return g_moe_cap_buf + ((size_t)layer * g_moe_cap_experts + expert) *
                             g_moe_cap_rows_per * g_moe_cap_dim;
}

/* ---------- small numeric helpers ---------- */

static double cm_softplus(double x)
{
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

static double cm_sigmoid(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

static double cm_dot(const double *a, const double *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static double cm_norm2(const double *a, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * a[i];
    return s;
}

static double cm_silu(double x)
{
    return x * cm_sigmoid(x);
}

static double cm_dsilu(double x)
{
    double sg = cm_sigmoid(x);
    return sg * (1.0 + x * (1.0 - sg));
}

/* RMS normalization without gain: y = u / sqrt(mean(u^2) + eps) */
static void cm_rmsnorm_fwd(const double *u, double *y, size_t d, double eps)
{
    double ms = cm_norm2(u, d) / (double)(d > 0 ? d : 1);
    double inv = 1.0 / sqrt(ms + eps);
    for (size_t i = 0; i < d; i++) y[i] = u[i] * inv;
}

/* ---------- curvature helpers ---------- */

double wubu_curv_moe_expert_curvature(double curv_raw, double curv_floor)
{
    double c = cm_softplus(curv_raw) + curv_floor;
    double lo = (curv_floor > 1e-12) ? (curv_floor * 1e-3) : 1e-8;
    if (!isfinite(c) || c < lo) c = lo;
    if (c > 1.0 - 1e-6) c = 1.0 - 1e-6;
    return c;
}

/* d/dc [acosh(A)/sqrt(c)], A = 1 + 2 c a / (b e), a=||x-y||^2,
 * b = 1 - c||x||^2, e = 1 - c||y||^2. */
static double cm_dist_dc(double c, const double *x, const double *y, size_t d)
{
    double xx = cm_norm2(x, d);
    double yy = cm_norm2(y, d);
    double a = 0.0;
    for (size_t i = 0; i < d; i++) {
        double diff = x[i] - y[i];
        a += diff * diff;
    }
    if (a < 1e-24) return 0.0;
    double b = 1.0 - c * xx;
    double e = 1.0 - c * yy;
    if (b < 1e-15 || e < 1e-15) return 0.0;
    double A = 1.0 + 2.0 * c * a / (b * e);
    if (A < 1.0) A = 1.0;
    double dA = 2.0 * a / (b * e)
              + 2.0 * c * a * (xx * e + b * yy) / (b * b * e * e);
    double sh = sqrt(A * A - 1.0);
    if (sh < 1e-15) return 0.0;
    double ac = acosh(A);
    return dA / (sh * sqrt(c)) - ac / (2.0 * c * sqrt(c));
}

/* d/dc of log0_c(x) contracted with du:  log0_c(x) = k(c) x,
 * k = atanh(r)/r, r = sqrt(c) ||x||. */
static double cm_log0_dc_dot(double c, const double *x, const double *du, size_t d)
{
    double n2 = cm_norm2(x, d);
    double r = sqrt(c * n2);
    if (r >= 1.0 - 1e-12) r = 1.0 - 1e-12;
    double dkdc;
    if (r < 1e-5) {
        dkdc = r * r / (3.0 * c);
    } else {
        double dkdr = (r / (1.0 - r * r) - atanh(r)) / (r * r);
        dkdc = dkdr * r / (2.0 * c);
    }
    return dkdc * cm_dot(du, x, d);
}

/* d/dc of exp0_c(t) contracted with dz:  exp0_c(t) = s(c) t, s=tanh(R)/R,
 * R = sqrt(c) ||t||. */
static double cm_exp0_dc_dot(double c, const double *t, const double *dz, size_t d)
{
    double n2 = cm_norm2(t, d);
    double R = sqrt(c * n2);
    double dsdc;
    if (R < 1e-5) {
        dsdc = -R * R / (3.0 * c);
    } else {
        double th = tanh(R);
        double dsdr = (R * (1.0 - th * th) - th) / (R * R);
        dsdc = dsdr * R / (2.0 * c);
    }
    return dsdc * cm_dot(dz, t, d);
}

/* ---------- config ---------- */

void wubu_curv_moe_cfg_default(WuBuCurvMoECfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_experts = 4u;
    cfg->top_k = 1u;
    cfg->dim = 0u;
    cfg->hidden = 0u;
    cfg->euclid = 0u;
    cfg->layer_curv = 1.0;
    cfg->curv_floor = 1e-3;
    cfg->ball_limit = 0.999;
    cfg->temperature = 1.0;
    cfg->balance = 0.0;
    cfg->eps = 1e-6;
    cfg->bias = NULL;
    cfg->bias_rate = 0.0;
    cfg->bias_clamp = 2.0;
    cfg->update_bias = 0;
}

uint64_t wubu_curv_moe_param_count(uint32_t n_experts, uint32_t dim, uint32_t hidden)
{
    if (n_experts == 0u || dim == 0u || hidden == 0u) return 0u;
    return (uint64_t)n_experts * ((uint64_t)hidden * dim * 2u
                                + (uint64_t)dim * hidden
                                + (uint64_t)dim + 1u);
}

/* ---------- cache ---------- */

struct WuBuCurvMoECache {
    size_t   T;
    uint32_t E, k, D, Fe, euclid;
    double  *hp;      /* [T*D] compacted hidden token point */
    double  *xnorm;   /* [T*D] copy of x_mlp (Euclidean-router control) */
    double  *hscale;  /* [T] compaction scale applied to the input */
    double  *logits;  /* [T*E] raw router logits */
    double  *pall;    /* [T*E] full softmax over experts (aux loss) */
    uint32_t *sel;    /* [T*k] selected expert ids */
    double  *wg;      /* [T*k] gate weights over selected experts */
    double  *ce;      /* [T*k] expert curvature for selected experts */
    double  *u;       /* [T*k*D] expert tangent input (MiCE) */
    double  *un;      /* [T*k*D] rms-normalized MLP input */
    double  *a;       /* [T*k*Fe] gate pre-activation */
    double  *b;       /* [T*k*Fe] up pre-activation */
    double  *hact;    /* [T*k*Fe] SiLU gate product */
    double  *tang;    /* [T*k*D] expert MLP output (tangent) */
    double  *zpre;    /* [T*k*D] exp0 result (MiCE) or MLP output */
    double  *z;       /* [T*k*D] retracted to layer curvature */
    uint64_t *loads;  /* [E] routed token counts */
    double   aux;     /* auxiliary load-balance loss value */
};

void wubu_curv_moe_cache_free(WuBuCurvMoECache *c)
{
    if (!c) return;
    free(c->hp); free(c->xnorm); free(c->hscale); free(c->logits); free(c->pall);
    free(c->sel); free(c->wg); free(c->ce); free(c->u); free(c->un);
    free(c->a); free(c->b); free(c->hact); free(c->tang); free(c->zpre);
    free(c->z); free(c->loads);
    free(c);
}

double wubu_curv_moe_aux_loss(const WuBuCurvMoECache *cache)
{
    return cache ? cache->aux : 0.0;
}

size_t wubu_curv_moe_loads(const WuBuCurvMoECache *cache, uint64_t *loads, size_t n)
{
    if (!cache || !loads) return 0u;
    size_t m = (n < (size_t)cache->E) ? n : (size_t)cache->E;
    for (size_t i = 0; i < m; i++) loads[i] = cache->loads[i];
    return m;
}

uint64_t wubu_curv_moe_dropped(const WuBuCurvMoECache *cache)
{
    (void)cache;
    /* Dropless top-k: every token is always assigned exactly top_k experts. */
    return 0u;
}

uint64_t wubu_curv_moe_assignments(const WuBuCurvMoECache *cache)
{
    if (!cache) return 0u;
    return (uint64_t)cache->T * (uint64_t)cache->k;
}

size_t wubu_curv_moe_selection(const WuBuCurvMoECache *cache, uint32_t *out, size_t n)
{
    if (!cache || !out) return 0u;
    size_t m = (size_t)cache->T * (size_t)cache->k;
    if (n < m) m = n;
    for (size_t i = 0; i < m; i++) out[i] = cache->sel[i];
    return m;
}

/* ---------- forward ---------- */

static int cm_alloc_cache(const WuBuCurvMoECfg *cfg, size_t T, WuBuCurvMoECache **out)
{
    WuBuCurvMoECache *c = (WuBuCurvMoECache *)calloc(1u, sizeof(*c));
    if (!c) return -1;
    c->T = T;
    c->E = cfg->n_experts;
    c->k = cfg->top_k;
    c->D = cfg->dim;
    c->Fe = cfg->hidden;
    c->euclid = cfg->euclid ? 1u : 0u;
    const size_t TD = T * (size_t)c->D;
    const size_t TE = T * (size_t)c->E;
    const size_t TK = T * (size_t)c->k;
    const size_t TKD = TK * (size_t)c->D;
    const size_t TKF = TK * (size_t)c->Fe;
    c->hp     = (double *)calloc(TD ? TD : 1u, sizeof(double));
    c->xnorm  = (double *)calloc(TD ? TD : 1u, sizeof(double));
    c->hscale = (double *)calloc(T ? T : 1u, sizeof(double));
    c->logits = (double *)calloc(TE ? TE : 1u, sizeof(double));
    c->pall   = (double *)calloc(TE ? TE : 1u, sizeof(double));
    c->sel    = (uint32_t *)calloc(TK ? TK : 1u, sizeof(uint32_t));
    c->wg     = (double *)calloc(TK ? TK : 1u, sizeof(double));
    c->ce     = (double *)calloc(TK ? TK : 1u, sizeof(double));
    c->u      = (double *)calloc(TKD ? TKD : 1u, sizeof(double));
    c->un     = (double *)calloc(TKD ? TKD : 1u, sizeof(double));
    c->a      = (double *)calloc(TKF ? TKF : 1u, sizeof(double));
    c->b      = (double *)calloc(TKF ? TKF : 1u, sizeof(double));
    c->hact   = (double *)calloc(TKF ? TKF : 1u, sizeof(double));
    c->tang   = (double *)calloc(TKD ? TKD : 1u, sizeof(double));
    c->zpre   = (double *)calloc(TKD ? TKD : 1u, sizeof(double));
    c->z      = (double *)calloc(TKD ? TKD : 1u, sizeof(double));
    c->loads  = (uint64_t *)calloc(c->E ? c->E : 1u, sizeof(uint64_t));
    if (!c->hp || !c->xnorm || !c->hscale || !c->logits || !c->pall || !c->sel || !c->wg ||
        !c->ce || !c->u || !c->un || !c->a || !c->b || !c->hact || !c->tang ||
        !c->zpre || !c->z || !c->loads) {
        wubu_curv_moe_cache_free(c);
        return -1;
    }
    *out = c;
    return 0;
}

int wubu_curv_moe_forward(const WuBuCurvMoECfg *cfg, const WuBuCurvMoEParams *params,
                          const float *h, const float *x_mlp, size_t T,
                          float *out, WuBuCurvMoECache **out_cache)
{
    if (!cfg || !params || !h || !out) return -1;
    const uint32_t E = cfg->n_experts, k = cfg->top_k, D = cfg->dim, Fe = cfg->hidden;
    if (E == 0u || D == 0u || Fe == 0u || k == 0u || k > E) return -1;
    if (!params->w_gate || !params->w_up || !params->w_down || !params->proto ||
        !params->curv_raw) return -1;
    if (cfg->layer_curv <= 0.0 || !(cfg->temperature > 0.0)) return -1;
    if (cfg->euclid == 0u && !x_mlp) return -1;
    if (out_cache) *out_cache = NULL;

    WuBuCurvMoECache *c = NULL;
    if (cm_alloc_cache(cfg, T, &c) != 0) return -1;

    const double c_l = cfg->layer_curv;
    const double temp = cfg->temperature;
    const double eps = (cfg->eps > 0.0) ? cfg->eps : 1e-6;
    const double blim = (cfg->ball_limit > 0.0) ? cfg->ball_limit : 0.999;
    double *scratch = (double *)malloc((size_t)(2u * D + E + Fe) * sizeof(double));
    if (!scratch) { wubu_curv_moe_cache_free(c); return -1; }
    double *hbuf = scratch;
    double *pebuf = scratch + D;
    double *ebuf = pebuf + D;
    double *fbuf = ebuf + E;
    double *cap_y = NULL, *cap_u = NULL, *cap_un = NULL;
    const bool cap_on = (g_moe_cap_on && g_moe_cap_buf &&
                         g_moe_cap_layer < g_moe_cap_layers &&
                         g_moe_cap_dim == (uint32_t)D &&
                         g_moe_cap_experts >= E);
    if (cap_on) {
        cap_y = (double *)malloc((size_t)D * sizeof(double));
        cap_u = (double *)malloc((size_t)D * sizeof(double));
        cap_un = (double *)malloc((size_t)D * sizeof(double));
    }

    for (size_t t = 0; t < T; t++) {
        const float *hf = h + t * (size_t)D;
        for (uint32_t i = 0; i < D; i++) hbuf[i] = (double)hf[i];
        if (x_mlp) {
            const float *xf = x_mlp + t * (size_t)D;
            for (uint32_t i = 0; i < D; i++) c->xnorm[t * (size_t)D + i] = (double)xf[i];
        }

        /* 1. geometric point: compact into the layer ball */
        double n2 = cm_norm2(hbuf, D);
        double scale = 1.0;
        if (n2 > 0.0 && c_l * n2 > blim) {
            scale = sqrt(blim / (c_l * n2));
        }
        c->hscale[t] = scale;
        double *hp = c->hp + t * (size_t)D;
        for (uint32_t i = 0; i < D; i++) hp[i] = hbuf[i] * scale;

        if (cap_on && cap_y && cap_u && cap_un) {
            for (uint32_t e = 0; e < E; e++) {
                if (g_moe_cap_n[g_moe_cap_layer][e] >= g_moe_cap_rows_per) continue;
                if (c->euclid) {
                    const float *xf = x_mlp + t * (size_t)D;
                    for (uint32_t i = 0; i < D; i++) cap_u[i] = (double)xf[i];
                } else {
                    const double ce = wubu_curv_moe_expert_curvature(
                        (double)params->curv_raw[e], cfg->curv_floor);
                    const double ys = sqrt(c_l / ce);
                    for (uint32_t i = 0; i < D; i++) cap_y[i] = hp[i] * ys;
                    if (wubu_ball_moe_log_zero(ce, cap_y, cap_u, D) != 0) continue;
                }
                cm_rmsnorm_fwd(cap_u, cap_un, D, eps);
                size_t nr = g_moe_cap_n[g_moe_cap_layer][e];
                float *dst = g_moe_cap_buf +
                    (((size_t)g_moe_cap_layer * g_moe_cap_experts + e) *
                     g_moe_cap_rows_per + nr) * g_moe_cap_dim;
                for (uint32_t i = 0; i < D; i++) dst[i] = (float)cap_un[i];
                g_moe_cap_n[g_moe_cap_layer][e] = nr + 1u;
            }
        }

        /* 2. router logits from the token's current geometry */
        double row_max = -1e30;
        for (uint32_t e = 0; e < E; e++) {
            const float *pef = params->proto + (size_t)e * D;
            for (uint32_t i = 0; i < D; i++) pebuf[i] = (double)pef[i];
            const double *pe = pebuf;
            double logit;
            if (c->euclid) {
                const float *xf = x_mlp + t * (size_t)D;
                double s = 0.0;
                for (uint32_t i = 0; i < D; i++) s += (double)xf[i] * pe[i];
                logit = s / (sqrt((double)D) * temp);
            } else {
                double ce = wubu_curv_moe_expert_curvature((double)params->curv_raw[e],
                                                           cfg->curv_floor);
                double ys = sqrt(c_l / ce);
                double ye[64];
                double *yep = ye;
                double *dyn = NULL;
                if (D > 64u) {
                    dyn = (double *)malloc((size_t)D * sizeof(double));
                    yep = dyn;
                }
                if (!yep) { free(scratch); wubu_curv_moe_cache_free(c); return -1; }
                for (uint32_t i = 0; i < D; i++) yep[i] = hp[i] * ys;
                double dist = wubu_ball_moe_dist(ce, yep, pe, D);
                free(dyn);
                if (!isfinite(dist)) dist = 0.0;
                logit = -(dist * dist) / temp;
            }
            if (!isfinite(logit)) logit = -1e30;
            c->logits[t * (size_t)E + e] = logit;
            if (logit > row_max) row_max = logit;
        }

        /* 3. full softmax (aux-loss probabilities) and top-k selection */
        double zsum = 0.0;
        for (uint32_t e = 0; e < E; e++) {
            double v = exp(c->logits[t * (size_t)E + e] - row_max);
            c->pall[t * (size_t)E + e] = v;
            zsum += v;
        }
        if (zsum > 0.0) {
            for (uint32_t e = 0; e < E; e++) c->pall[t * (size_t)E + e] /= zsum;
        }

        /* deterministic top-k selection by raw logit, tie-break lower index */
        uint32_t chosen[64];
        uint32_t *cp = chosen;
        uint8_t *used = (uint8_t *)calloc(E, 1u);
        if (E > 64u) cp = (uint32_t *)malloc((size_t)k * sizeof(uint32_t));
        if (!used || !cp) {
            free(used); if (cp != chosen) free(cp);
            free(scratch);
    free(cap_y); free(cap_u); free(cap_un); wubu_curv_moe_cache_free(c); return -1;
        }
        for (uint32_t j = 0; j < k; j++) {
            uint32_t best = 0u;
            double bestv = -1e300;
            for (uint32_t e = 0; e < E; e++) {
                if (used[e]) continue;
                double v = c->logits[t * (size_t)E + e]
                         + (cfg->bias ? cfg->bias[e] : 0.0);
                if (v > bestv) { bestv = v; best = e; }
            }
            used[best] = 1u;
            cp[j] = best;
            c->sel[t * (size_t)k + j] = best;
            c->loads[best] += 1u;
        }
        free(used);
        /* softmax gate weights over the selected set */
        double smax = -1e300;
        for (uint32_t j = 0; j < k; j++) {
            double v = c->logits[t * (size_t)E + cp[j]];
            if (v > smax) smax = v;
        }
        double wsum = 0.0;
        for (uint32_t j = 0; j < k; j++) {
            double w = exp(c->logits[t * (size_t)E + cp[j]] - smax);
            c->wg[t * (size_t)k + j] = w;
            wsum += w;
        }
        for (uint32_t j = 0; j < k; j++) c->wg[t * (size_t)k + j] /= wsum;

        /* 4. run the top-k experts */
        float *of = out + t * (size_t)D;
        for (uint32_t i = 0; i < D; i++) of[i] = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            const uint32_t e = cp[j];
            const size_t slot = t * (size_t)k + j;
            const double ce = wubu_curv_moe_expert_curvature((double)params->curv_raw[e],
                                                             cfg->curv_floor);
            c->ce[slot] = ce;
            double *u  = c->u + slot * (size_t)D;
            double *un = c->un + slot * (size_t)D;
            if (c->euclid) {
                const float *xf = x_mlp + t * (size_t)D;
                for (uint32_t i = 0; i < D; i++) u[i] = (double)xf[i];
                cm_rmsnorm_fwd(u, un, D, eps);
            } else {
                double ys = sqrt(c_l / ce);
                double ye[64];
                double *yep = ye;
                if (D > 64u) yep = (double *)malloc((size_t)D * sizeof(double));
                if (!yep) {
                    if (cp != chosen) free(cp);
                    free(scratch);
    free(cap_y); free(cap_u); free(cap_un); wubu_curv_moe_cache_free(c); return -1;
                }
                for (uint32_t i = 0; i < D; i++) yep[i] = hp[i] * ys;
                int rc = wubu_ball_moe_log_zero(ce, yep, u, D);
                if (yep != ye) free(yep);
                if (rc != 0) {
                    if (cp != chosen) free(cp);
                    free(scratch);
    free(cap_y); free(cap_u); free(cap_un); wubu_curv_moe_cache_free(c); return -1;
                }
                cm_rmsnorm_fwd(u, un, D, eps);
            }
            const float *wg_e = params->w_gate + (size_t)e * Fe * D;
            const float *wu_e = params->w_up   + (size_t)e * Fe * D;
            const float *wd_e = params->w_down + (size_t)e * D * Fe;
            double *a  = c->a + slot * (size_t)Fe;
            double *b  = c->b + slot * (size_t)Fe;
            double *hh = c->hact + slot * (size_t)Fe;
            for (uint32_t i = 0; i < Fe; i++) {
                double sa = 0.0, sb = 0.0;
                const float *row_g = wg_e + (size_t)i * D;
                const float *row_u = wu_e + (size_t)i * D;
                for (uint32_t p = 0; p < D; p++) {
                    sa += (double)row_g[p] * un[p];
                    sb += (double)row_u[p] * un[p];
                }
                a[i] = sa;
                b[i] = sb;
                hh[i] = cm_silu(sa) * sb;
            }
            double *tang = c->tang + slot * (size_t)D;
            for (uint32_t i = 0; i < D; i++) {
                double s = 0.0;
                const float *row_d = wd_e + (size_t)i * Fe;
                for (uint32_t p = 0; p < Fe; p++) s += (double)row_d[p] * hh[p];
                tang[i] = s;
            }
            double *zpre = c->zpre + slot * (size_t)D;
            double *z = c->z + slot * (size_t)D;
            if (c->euclid) {
                for (uint32_t i = 0; i < D; i++) { zpre[i] = tang[i]; z[i] = tang[i]; }
            } else {
                int rc = wubu_ball_moe_exp_zero(ce, tang, zpre, D);
                if (rc != 0) {
                    if (cp != chosen) free(cp);
                    free(scratch);
    free(cap_y); free(cap_u); free(cap_un); wubu_curv_moe_cache_free(c); return -1;
                }
                double sc = sqrt(ce / c_l);
                for (uint32_t i = 0; i < D; i++) z[i] = zpre[i] * sc;
            }
            double g = c->wg[slot];
            for (uint32_t i = 0; i < D; i++) of[i] += (float)(g * z[i]);
        }
        if (cp != chosen) free(cp);
        (void)fbuf;
    }
    free(scratch);
    free(cap_y); free(cap_u); free(cap_un);

    /* Auxiliary-loss-free selection-bias update (sign rule toward uniform). */
    if (cfg->bias && cfg->bias_rate > 0.0 && cfg->update_bias && T > 0u) {
        const double target = (double)T * (double)k / (double)E;
        double clampv = (cfg->bias_clamp > 0.0) ? cfg->bias_clamp : 2.0;
        for (uint32_t e = 0; e < E; e++) {
            double err = ((double)c->loads[e] - target) / (target > 0.0 ? target : 1.0);
            if (err > 1.0) err = 1.0;
            if (err < -1.0) err = -1.0;
            cfg->bias[e] -= cfg->bias_rate * err;
            if (cfg->bias[e] > clampv) cfg->bias[e] = clampv;
            if (cfg->bias[e] < -clampv) cfg->bias[e] = -clampv;
        }
    }

    /* auxiliary load-balance loss: alpha * E * sum_e f_e * P_e */
    double aux = 0.0;
    if (cfg->balance > 0.0 && T > 0u) {
        const double denom = (double)T * (double)k;
        double pbar[256];
        double *pb = pbar;
        if (E > 256u) pb = (double *)malloc((size_t)E * sizeof(double));
        if (pb) {
            for (uint32_t e = 0; e < E; e++) {
                double pe = 0.0;
                for (size_t t = 0; t < T; t++) pe += c->pall[t * (size_t)E + e];
                pb[e] = pe / (double)T;
            }
            double sum = 0.0;
            for (uint32_t e = 0; e < E; e++) {
                double f = (double)c->loads[e] / denom;
                sum += f * pb[e];
            }
            aux = cfg->balance * (double)E * sum;
            if (pb != pbar) free(pb);
        }
    }
    c->aux = aux;
    if (out_cache) *out_cache = c;
    else wubu_curv_moe_cache_free(c);
    return 0;
}

/* ---------- backward ---------- */

int wubu_curv_moe_backward(const WuBuCurvMoECfg *cfg, const WuBuCurvMoEParams *params,
                           const WuBuCurvMoECache *c,
                           const float *d_out, float *d_h, float *d_x_mlp)
{
    if (!cfg || !params || !c || !d_out) return -1;
    const uint32_t E = c->E, k = c->k, D = c->D, Fe = c->Fe;
    const size_t T = c->T;
    const double c_l = cfg->layer_curv;
    const double temp = cfg->temperature;
    const double eps = (cfg->eps > 0.0) ? cfg->eps : 1e-6;
    if (c_l <= 0.0 || !(temp > 0.0)) return -1;

    size_t maxd = (size_t)D;
    double *dhp = (double *)calloc((size_t)T * maxd, sizeof(double));
    double *dlogit = (double *)calloc((size_t)T * (size_t)E, sizeof(double));
    double *dwork = (double *)calloc(8u * (size_t)D + 4u * (size_t)Fe + (size_t)E, sizeof(double));
    if (!dhp || !dlogit || !dwork) {
        free(dhp); free(dlogit); free(dwork);
        return -1;
    }
    double *dbuf = dwork;                 /* D: scratch for a token point */
    double *dye = dbuf + D;               /* D: expert-projected point */
    double *dgy = dye + D;                /* D: dist grad wrt prototype */
    double *dgx = dgy + D;                /* D: dist grad wrt point */
    double *dtang = dgx + D;              /* D: dL/dtangent */
    double *dun = dtang + D;              /* D: dL/d normalized input */
    double *du = dun + D;                 /* D: dL/d tangent input (scratch) */
    double *pebuf = du + D;               /* D: double copy of a prototype */
    double *dhact = pebuf + D;            /* Fe */
    double *da = dhact + Fe;              /* Fe */
    double *db = da + Fe;                 /* Fe */
    double *dsilu_buf = db + Fe;          /* Fe */

    for (size_t t = 0; t < T; t++) {
        const float *dof = d_out + t * (size_t)D;
        const double *hp = c->hp + t * (size_t)D;
        double *dhp_t = dhp + t * (size_t)D;

        /* gate weight softmax backward */
        double dw[64];
        double *dwp = dw;
        if (k > 64u) dwp = (double *)malloc((size_t)k * sizeof(double));
        if (!dwp) { free(dhp); free(dlogit); free(dwork); return -1; }
        double sum_wdw = 0.0;
        for (uint32_t j = 0; j < k; j++) {
            const double *z = c->z + (t * (size_t)k + j) * (size_t)D;
            double s = 0.0;
            for (uint32_t i = 0; i < D; i++) s += z[i] * (double)dof[i];
            dwp[j] = s;
            sum_wdw += c->wg[t * (size_t)k + j] * s;
        }
        /* aux load-balance gradient on all logits */
        double f[256], pbar_scalar = 0.0;
        double *fp = f;
        if (E > 256u) fp = (double *)malloc((size_t)E * sizeof(double));
        if (!fp) { if (dwp != dw) free(dwp); free(dhp); free(dlogit); free(dwork); return -1; }
        if (cfg->balance > 0.0 && T > 0u) {
            const double denom = (double)T * (double)k;
            for (uint32_t e = 0; e < E; e++) {
                fp[e] = (double)c->loads[e] / denom;
                pbar_scalar += fp[e] * c->pall[t * (size_t)E + e];
            }
            const double coef = cfg->balance * (double)E / (double)T;
            for (uint32_t e = 0; e < E; e++) {
                double p = c->pall[t * (size_t)E + e];
                dlogit[t * (size_t)E + e] += coef * p * (fp[e] - pbar_scalar);
            }
        }
        if (fp != f) free(fp);
        for (uint32_t j = 0; j < k; j++) {
            double w = c->wg[t * (size_t)k + j];
            const uint32_t e = c->sel[t * (size_t)k + j];
            dlogit[t * (size_t)E + e] += w * (dwp[j] - sum_wdw);
        }
        if (dwp != dw) free(dwp);

        /* router gradients */
        const double rscale = 1.0 / (sqrt((double)D) * temp);
        for (uint32_t e = 0; e < E; e++) {
            const double dle = dlogit[t * (size_t)E + e];
            if (dle == 0.0) continue;
            const float *pef = params->proto + (size_t)e * D;
            for (uint32_t i = 0; i < D; i++) pebuf[i] = (double)pef[i];
            const double *pe = pebuf;
            if (c->euclid) {
                const double *xn = c->xnorm + t * (size_t)D;
                if (params->g_proto)
                    for (uint32_t i = 0; i < D; i++)
                        params->g_proto[(size_t)e * D + i] += dle * rscale * xn[i];
                if (d_x_mlp)
                    for (uint32_t i = 0; i < D; i++)
                        d_x_mlp[t * (size_t)D + i] += (float)(dle * rscale * pe[i]);
                continue;
            }
            const double ce = wubu_curv_moe_expert_curvature((double)params->curv_raw[e],
                                                             cfg->curv_floor);
            const double ys = sqrt(c_l / ce);
            for (uint32_t i = 0; i < D; i++) dye[i] = hp[i] * ys;
            double dist = wubu_ball_moe_dist_grad_y(ce, dye, pe, dgy, D);
            if (!isfinite(dist)) continue;
            (void)wubu_ball_moe_dist_grad_x(ce, dye, pe, dgx, D);
            const double dd = -2.0 * dist * dle / temp;
            if (params->g_proto)
                for (uint32_t i = 0; i < D; i++)
                    params->g_proto[(size_t)e * D + i] += dd * dgy[i];
            for (uint32_t i = 0; i < D; i++) dhp_t[i] += dd * dgx[i] * ys;
            double dce = dd * cm_dist_dc(ce, dye, pe, D);
            double gp = 0.0;
            for (uint32_t i = 0; i < D; i++) gp += dd * dgx[i] * hp[i];
            dce += gp * (-0.5 * sqrt(c_l) / (ce * sqrt(ce)));
            if (params->g_curv_raw)
                params->g_curv_raw[e] += dce * cm_sigmoid((double)params->curv_raw[e]);
        }
        (void)dbuf;

        /* expert gradients for the selected slots */
        for (uint32_t j = 0; j < k; j++) {
            const size_t slot = t * (size_t)k + j;
            const uint32_t e = c->sel[slot];
            const double ce = c->ce[slot];
            const double w = c->wg[slot];
            double *dz = dtang; /* reuse scratch: dL/dz */
            for (uint32_t i = 0; i < D; i++) dz[i] = w * (double)dof[i];
            const float *wg_e = params->w_gate + (size_t)e * Fe * D;
            const float *wu_e = params->w_up   + (size_t)e * Fe * D;
            const float *wd_e = params->w_down + (size_t)e * D * Fe;
            double *zpre = c->zpre + slot * (size_t)D;
            double *tang = c->tang + slot * (size_t)D;
            double dce = 0.0;
            if (!c->euclid) {
                const double sc = sqrt(ce / c_l);
                double *dzpre = du; /* scratch D */
                for (uint32_t i = 0; i < D; i++) dzpre[i] = dz[i] * sc;
                /* dz * zpre * dsc/dce, dsc/dce = -0.5 sqrt(c_l) ce^{-3/2} */
                double gz = 0.0;
                for (uint32_t i = 0; i < D; i++) gz += dz[i] * zpre[i];
                dce += gz / (2.0 * sqrt(ce * c_l));
                if (wubu_ball_moe_exp_zero_backward(ce, tang, dzpre, dtang, D) != 0) {
                    free(dhp); free(dlogit); free(dwork); return -1;
                }
                dce += cm_exp0_dc_dot(ce, tang, dzpre, D);
            } else {
                for (uint32_t i = 0; i < D; i++) dtang[i] = dz[i];
            }
            /* MLP backward */
            for (uint32_t i = 0; i < Fe; i++) dhact[i] = 0.0;
            for (uint32_t out_i = 0; out_i < D; out_i++) {
                const double g = dtang[out_i];
                const float *row_d = wd_e + (size_t)out_i * Fe;
                if (params->g_w_down)
                    for (uint32_t i = 0; i < Fe; i++)
                        params->g_w_down[((size_t)e * D + out_i) * Fe + i] += g * c->hact[slot * Fe + i];
                for (uint32_t i = 0; i < Fe; i++) dhact[i] += g * (double)row_d[i];
            }
            const double *av = c->a + slot * (size_t)Fe;
            const double *bv = c->b + slot * (size_t)Fe;
            const double *un = c->un + slot * (size_t)D;
            const double *uv = c->u + slot * (size_t)D;
            for (uint32_t i = 0; i < Fe; i++) {
                double dv = cm_dsilu(av[i]);
                dsilu_buf[i] = dv;
                da[i] = dhact[i] * bv[i] * dv;
                db[i] = dhact[i] * cm_silu(av[i]);
            }
            for (uint32_t i = 0; i < Fe; i++) {
                const double gai = da[i], gbi = db[i];
                if (params->g_w_gate) {
                    double *gg = params->g_w_gate + ((size_t)e * Fe + i) * D;
                    for (uint32_t p = 0; p < D; p++) gg[p] += gai * un[p];
                }
                if (params->g_w_up) {
                    double *gu = params->g_w_up + ((size_t)e * Fe + i) * D;
                    for (uint32_t p = 0; p < D; p++) gu[p] += gbi * un[p];
                }
            }
            for (uint32_t p = 0; p < D; p++) dun[p] = 0.0;
            for (uint32_t i = 0; i < Fe; i++) {
                const float *row_g = wg_e + (size_t)i * D;
                const float *row_u = wu_e + (size_t)i * D;
                for (uint32_t p = 0; p < D; p++)
                    dun[p] += da[i] * (double)row_g[p] + db[i] * (double)row_u[p];
            }
            /* rmsnorm backward: un = u / sqrt(mean(u^2) + eps) */
            {
                double dot = 0.0;
                for (uint32_t i = 0; i < D; i++) dot += dun[i] * un[i];
                dot /= (double)D;
                double inv = 1.0 / sqrt(cm_norm2(uv, D) / (double)D + eps);
                for (uint32_t i = 0; i < D; i++) du[i] = inv * (dun[i] - un[i] * dot);
            }
            if (!c->euclid) {
                const double ys = sqrt(c_l / ce);
                for (uint32_t i = 0; i < D; i++) dye[i] = hp[i] * ys;
                if (wubu_ball_moe_log_zero_backward(ce, dye, du, dgy, D) != 0) {
                    free(dhp); free(dlogit); free(dwork); return -1;
                }
                for (uint32_t i = 0; i < D; i++) dhp_t[i] += dgy[i] * ys;
                double gp = 0.0;
                for (uint32_t i = 0; i < D; i++) gp += dgy[i] * hp[i];
                dce += gp * (-0.5 * sqrt(c_l) / (ce * sqrt(ce)));
                dce += cm_log0_dc_dot(ce, dye, du, D);
                if (params->g_curv_raw)
                    params->g_curv_raw[e] += dce * cm_sigmoid((double)params->curv_raw[e]);
            } else {
                if (d_x_mlp) {
                    for (uint32_t i = 0; i < D; i++)
                        d_x_mlp[t * (size_t)D + i] += (float)du[i];
                }
            }
        }
    }

    /* compaction backward: hp = scale * h */
    for (size_t t = 0; t < T; t++) {
        double s = c->hscale[t];
        if (s != 1.0) {
            const double *hp = c->hp + t * (size_t)D;
            double *g = dhp + t * (size_t)D;
            double n2 = cm_norm2(hp, D);
            double dot = cm_dot(hp, g, D);
            double coef = (n2 > 1e-30) ? (dot / n2) : 0.0;
            for (uint32_t i = 0; i < D; i++) g[i] = s * (g[i] - hp[i] * coef);
        }
    }
    if (d_h) {
        for (size_t t = 0; t < T; t++) {
            for (uint32_t i = 0; i < D; i++)
                d_h[t * (size_t)D + i] += (float)dhp[t * (size_t)D + i];
        }
    }
    free(dhp); free(dlogit); free(dwork);
    return 0;
}
