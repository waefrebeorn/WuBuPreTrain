/*
 * wubu_st_nest.c -- dual-nested spatio-temporal WuBu nest (WuBu-S + WuBu-T).
 *
 * Level transition (WuBu Nesting):
 *   u  -> p = exp_0^c(scale * u)                      (adaptive geometry)
 *   B_k = exp_0^c(bnd_k),  e_k = log_0^c(p (-)_c B_k) (relative vectors)
 *   w_k = softmax_k(-spread * d_c(p, B_k))            (level spread)
 *   m = u + sum_k w_k e_k + desc                      (level descriptor)
 *   out = m + F m                                     (intra-level tangent flow)
 *   u_next = T~ (R out)                               (SO(n) rotation + map)
 *
 * WuBu-S runs the cascade per frame to produce s_t; WuBu-T runs its own
 * cascade over {s_t} with a causal exponential context (spread-controlled
 * memory horizon) to produce ctx_t and a next-frame latent prediction.
 *
 * The exact Poincare primitives and their analytic backwards come from
 * wubu_space.h; the level transition's own backward is analytic as well.
 * `cfg.euclidean = 1` swaps every hyperbolic op for its Euclidean counterpart
 * with an identical parameter block (matched-parameter control).
 */
#include "wubu_st_nest.h"
#include "wubu_nest_rot.h"
#include "wubu_space.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ST_MAXD 64u
#define ST_EPS 1e-6

/* ------------------------------------------------------------------------- */
/* small numeric helpers                                                      */
/* ------------------------------------------------------------------------- */

static double st_softplus(double x)
{
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

static double st_sigmoid(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

static double st_clamp(double x, double lo, double hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static uint64_t st_splitmix(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double st_randn(uint64_t *s)
{
    double u1 = ((double)(st_splitmix(s) >> 11) + 0.5) / 9007199254740992.0;
    double u2 = ((double)(st_splitmix(s) >> 11) + 0.5) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* ------------------------------------------------------------------------- */
/* parameter layout                                                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    double logc;   /* softplus -> curvature c (adaptive geometry)            */
    double logs;   /* exp -> scale s (adaptive geometry)                     */
    double spread; /* softplus -> spread sigma (>0)                          */
    double desc[ST_MAXD];
    double flow[ST_MAXD * ST_MAXD];
    double rot[8u * ST_MAXD];  /* upper bound of wubu_nest_rot_param_count   */
    double map[ST_MAXD * ST_MAXD];
    double bnd[WUBU_ST_MAX_BOUNDS * ST_MAXD];
    double alpha;  /* sigmoid -> causal context mixing rate                  */
} STLevel;

static size_t st_rot_params(uint32_t n)
{
    return wubu_nest_rot_param_count((int)n);
}

static size_t st_level_len(uint32_t n, uint32_t n_next, uint32_t K)
{
    return 3u + (size_t)n + (size_t)n * (size_t)n + st_rot_params(n) +
           (size_t)n_next * (size_t)n + (size_t)K * (size_t)n + 1u;
}

static const float *st_level_base(const WuBuSTNest *st, int temporal,
                                  uint32_t i)
{
    const size_t off = temporal ? st->t_lvl_off[i] : st->s_lvl_off[i];
    return st->params + off;
}

static void st_level_read(const WuBuSTNest *st, int temporal, uint32_t i,
                          uint32_t n, uint32_t n_next, uint32_t K, STLevel *lv)
{
    const float *base = st_level_base(st, temporal, i);
    size_t o = 0u;
    lv->logc = (double)base[o++];
    lv->logs = (double)base[o++];
    lv->spread = (double)base[o++];
    for (uint32_t d = 0u; d < n; d++) lv->desc[d] = (double)base[o + d];
    o += n;
    for (uint32_t d = 0u; d < (size_t)n * n; d++) lv->flow[d] = (double)base[o + d];
    o += (size_t)n * n;
    const size_t rp = st_rot_params(n);
    for (size_t d = 0u; d < rp; d++) lv->rot[d] = (double)base[o + d];
    o += rp;
    for (size_t d = 0u; d < (size_t)n_next * n; d++) lv->map[d] = (double)base[o + d];
    o += (size_t)n_next * n;
    for (size_t d = 0u; d < (size_t)K * n; d++) lv->bnd[d] = (double)base[o + d];
    o += (size_t)K * n;
    lv->alpha = (double)base[o];
}

/* Offsets inside the level's float block, mirrored from st_level_read. */
typedef struct {
    size_t logc, logs, spread, desc, flow, rot, map, bnd, alpha;
} STLevelOff;

static void st_level_offsets(uint32_t n, uint32_t n_next, uint32_t K,
                             STLevelOff *of)
{
    size_t o = 0u;
    of->logc = o++;
    of->logs = o++;
    of->spread = o++;
    of->desc = o; o += n;
    of->flow = o; o += (size_t)n * n;
    of->rot = o; o += st_rot_params(n);
    of->map = o; o += (size_t)n_next * n;
    of->bnd = o; o += (size_t)K * n;
    of->alpha = o++;
}

static size_t st_plan_levels(uint32_t n_levels,
                             const uint32_t *dims, uint32_t K,
                             size_t *off, size_t *len)
{
    size_t total = 0u;
    for (uint32_t i = 0u; i < n_levels; i++) {
        const uint32_t n = dims[i];
        const uint32_t n_next = (i + 1u < n_levels) ? dims[i + 1u] : 0u;
        off[i] = total;
        len[i] = st_level_len(n, n_next, K);
        total += len[i];
    }
    return total;
}

static size_t st_plan_total(const WuBuSTNestCfg *cfg, size_t *s_off,
                            size_t *s_len, size_t *t_off, size_t *t_len)
{
    size_t total = 0u;
    total += (size_t)cfg->dims_s[0] * cfg->d_in;   /* s in projection */
    total += (size_t)cfg->d_s * cfg->dims_s[cfg->n_levels_s - 1u];
    total += cfg->d_s;                             /* s out bias */
    total += (size_t)cfg->dims_t[0] * cfg->d_s;    /* t in projection */
    total += (size_t)cfg->d_frame * cfg->dims_t[cfg->n_levels_t - 1u];
    total += cfg->d_frame;                         /* t out bias */
    total += st_plan_levels(cfg->n_levels_s, cfg->dims_s,
                            cfg->n_bound_s, s_off, s_len);
    total += st_plan_levels(cfg->n_levels_t, cfg->dims_t,
                            cfg->n_bound_t, t_off, t_len);
    return total;
}

/* ------------------------------------------------------------------------- */
/* configuration                                                              */
/* ------------------------------------------------------------------------- */

void wubu_st_nest_cfg_default(WuBuSTNestCfg *cfg, uint32_t d_in,
                              uint32_t d_frame)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_in = d_in ? d_in : 12u;
    cfg->d_frame = d_frame ? d_frame : cfg->d_in;
    cfg->d_s = 8u;
    cfg->n_levels_s = 3u;
    cfg->n_levels_t = 2u;
    for (uint32_t i = 0u; i < cfg->n_levels_s; i++)
        cfg->dims_s[i] = (cfg->d_s > i) ? (cfg->d_s - i) : 1u;
    cfg->dims_s[0] = 4u;
    cfg->dims_s[1] = 3u;
    cfg->dims_s[2] = 2u;
    for (uint32_t i = 0u; i < cfg->n_levels_t; i++)
        cfg->dims_t[i] = (i + 1u < cfg->n_levels_t) ? 4u : 3u;
    cfg->n_bound_s = 2u;
    cfg->n_bound_t = 2u;
    cfg->curvature_init = 1.0f;
    cfg->spread_init = 0.0f;
    cfg->seed = 1u;
    cfg->euclidean = 0;
    cfg->rotate = 1;
}

int wubu_st_nest_cfg_valid(const WuBuSTNestCfg *cfg)
{
    if (!cfg) return 0;
    if (cfg->d_in == 0u || cfg->d_frame == 0u || cfg->d_s == 0u) return 0;
    if (cfg->n_levels_s == 0u || cfg->n_levels_s > WUBU_ST_MAX_LEVELS) return 0;
    if (cfg->n_levels_t == 0u || cfg->n_levels_t > WUBU_ST_MAX_LEVELS) return 0;
    if (cfg->n_bound_s == 0u || cfg->n_bound_s > WUBU_ST_MAX_BOUNDS) return 0;
    if (cfg->n_bound_t == 0u || cfg->n_bound_t > WUBU_ST_MAX_BOUNDS) return 0;
    if (!(cfg->curvature_init > 0.0f) || !isfinite(cfg->curvature_init)) return 0;
    if (!isfinite(cfg->spread_init)) return 0;
    for (uint32_t i = 0u; i < cfg->n_levels_s; i++)
        if (cfg->dims_s[i] == 0u || cfg->dims_s[i] > ST_MAXD) return 0;
    for (uint32_t i = 0u; i < cfg->n_levels_t; i++)
        if (cfg->dims_t[i] == 0u || cfg->dims_t[i] > ST_MAXD) return 0;
    return 1;
}

size_t wubu_st_nest_param_count(const WuBuSTNestCfg *cfg)
{
    if (!wubu_st_nest_cfg_valid(cfg)) return 0u;
    size_t s_off[WUBU_ST_MAX_LEVELS], s_len[WUBU_ST_MAX_LEVELS];
    size_t t_off[WUBU_ST_MAX_LEVELS], t_len[WUBU_ST_MAX_LEVELS];
    return st_plan_total(cfg, s_off, s_len, t_off, t_len);
}

void wubu_st_nest_euclidean_control(const WuBuSTNestCfg *cfg,
                                    WuBuSTNestCfg *out)
{
    if (!cfg || !out) return;
    *out = *cfg;
    out->euclidean = 1;
}

void wubu_st_nest_free(WuBuSTNest *st)
{
    if (!st) return;
    free(st->params);
    memset(st, 0, sizeof(*st));
}

int wubu_st_nest_init(WuBuSTNest *st, const WuBuSTNestCfg *cfg)
{
    if (!st || !wubu_st_nest_cfg_valid(cfg)) return -1;
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;
    st->n_params = st_plan_total(cfg, st->s_lvl_off, st->s_lvl_len,
                                 st->t_lvl_off, st->t_lvl_len);
    if (st->n_params == 0u) return -1;
    st->params = (float *)calloc(st->n_params, sizeof(float));
    if (!st->params) return -1;

    size_t o = 0u;
    st->off_s_in = o;    o += (size_t)cfg->dims_s[0] * cfg->d_in;
    st->off_s_out = o;   o += (size_t)cfg->d_s * cfg->dims_s[cfg->n_levels_s - 1u];
    st->off_s_out_b = o; o += cfg->d_s;
    st->off_t_in = o;    o += (size_t)cfg->dims_t[0] * cfg->d_s;
    st->off_t_out = o;   o += (size_t)cfg->d_frame * cfg->dims_t[cfg->n_levels_t - 1u];
    st->off_t_out_b = o; o += cfg->d_frame;

    uint64_t rng = cfg->seed ? cfg->seed : 1u;
    const double xavier_s = 1.0 / sqrt((double)cfg->d_in);
    for (size_t i = 0u; i < (size_t)cfg->dims_s[0] * cfg->d_in; i++)
        st->params[st->off_s_in + i] = (float)(xavier_s * st_randn(&rng));
    const double xavier_s_out = 1.0 / sqrt((double)cfg->dims_s[cfg->n_levels_s - 1u]);
    for (size_t i = 0u; i < (size_t)cfg->d_s * cfg->dims_s[cfg->n_levels_s - 1u]; i++)
        st->params[st->off_s_out + i] = (float)(xavier_s_out * st_randn(&rng));
    const double xavier_t_in = 1.0 / sqrt((double)cfg->d_s);
    for (size_t i = 0u; i < (size_t)cfg->dims_t[0] * cfg->d_s; i++)
        st->params[st->off_t_in + i] = (float)(xavier_t_in * st_randn(&rng));
    const double xavier_t_out = 1.0 / sqrt((double)cfg->dims_t[cfg->n_levels_t - 1u]);
    for (size_t i = 0u; i < (size_t)cfg->d_frame * cfg->dims_t[cfg->n_levels_t - 1u]; i++)
        st->params[st->off_t_out + i] = (float)(xavier_t_out * st_randn(&rng));

    const double logc0 = log(exp((double)cfg->curvature_init) - 1.0);
    for (int temporal = 0; temporal < 2; temporal++) {
        const uint32_t nl = temporal ? cfg->n_levels_t : cfg->n_levels_s;
        const uint32_t *dims = temporal ? cfg->dims_t : cfg->dims_s;
        const uint32_t K = temporal ? cfg->n_bound_t : cfg->n_bound_s;
        for (uint32_t i = 0u; i < nl; i++) {
            const uint32_t n = dims[i];
            const uint32_t n_next = (i + 1u < nl) ? dims[i + 1u] : 0u;
            float *base = st->params + (temporal ? st->t_lvl_off[i] : st->s_lvl_off[i]);
            STLevelOff of;
            st_level_offsets(n, n_next, K, &of);
            base[of.logc] = (float)logc0;
            base[of.logs] = 0.0f;
            base[of.spread] = cfg->spread_init;
            for (uint32_t d = 0u; d < n; d++) base[of.desc + d] = 0.0f;
            for (uint32_t d = 0u; d < (size_t)n * n; d++) base[of.flow + d] = 0.0f;
            wubu_nest_rot_init((int)n, base + of.rot);
            const double xavier = 1.0 / sqrt((double)n);
            for (size_t d = 0u; d < (size_t)n_next * n; d++)
                base[of.map + d] = (float)(xavier * st_randn(&rng));
            for (size_t d = 0u; d < (size_t)K * n; d++)
                base[of.bnd + d] = (float)(0.25 * st_randn(&rng));
            base[of.alpha] = 0.0f;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* level transition: forward + exact backward                                 */
/* ------------------------------------------------------------------------- */

/* Per-row local state kept for the backward pass. */
typedef struct {
    uint32_t n;
    double u[ST_MAXD];
    double su[ST_MAXD];
    double p[ST_MAXD];
    double bndx[ST_MAXD];
    double B[WUBU_ST_MAX_BOUNDS * ST_MAXD];
    double diff[WUBU_ST_MAX_BOUNDS * ST_MAXD];
    double e[WUBU_ST_MAX_BOUNDS * ST_MAXD];
    double d[WUBU_ST_MAX_BOUNDS];
    double w[WUBU_ST_MAX_BOUNDS];
    double m[ST_MAXD];
    double out[ST_MAXD];
} STRow;

static void st_level_row_fwd(const WuBuSTNestCfg *cfg, const STLevel *lv,
                             uint32_t n, uint32_t K, const double *u,
                             STRow *row, double *out)
{
    const int euclid = cfg->euclidean;
    const double c = euclid ? 0.0 : st_softplus(lv->logc) + ST_EPS;
    const double scale = exp(st_clamp(lv->logs, -8.0, 8.0));
    const double sigma = st_softplus(lv->spread) + ST_EPS;
    row->n = n;
    for (uint32_t i = 0u; i < n; i++) {
        row->u[i] = u[i];
        row->su[i] = scale * u[i];
        row->p[i] = 0.0;
    }
    if (!euclid) {
        double su[ST_MAXD] = { 0.0 };
        for (uint32_t i = 0u; i < n; i++) su[i] = row->su[i];
        wubu_exp_map_zero(c, su, row->p, n);
    } else {
        for (uint32_t i = 0u; i < n; i++) row->p[i] = row->su[i];
    }
    for (uint32_t k = 0u; k < K; k++) {
        double *bk = row->B + (size_t)k * n;
        const double *bsrc = lv->bnd + (size_t)k * n;
        if (!euclid) wubu_exp_map_zero(c, bsrc, bk, n);
        else for (uint32_t i = 0u; i < n; i++) bk[i] = bsrc[i];
        double *dk = row->diff + (size_t)k * n;
        double *ek = row->e + (size_t)k * n;
        if (!euclid) {
            double negb[ST_MAXD];
            for (uint32_t i = 0u; i < n; i++) negb[i] = -bk[i];
            wubu_mobius_add(c, row->p, negb, dk, n);
            wubu_log_map_zero(c, dk, ek, n);
            row->d[k] = wubu_poincare_dist(c, row->p, bk, n);
        } else {
            double n2 = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                dk[i] = row->p[i] - bk[i];
                ek[i] = dk[i];
                n2 += dk[i] * dk[i];
            }
            row->d[k] = sqrt(n2);
        }
    }
    double zmax = -1e300;
    for (uint32_t k = 0u; k < K; k++) {
        double z = -sigma * row->d[k];
        if (z > zmax) zmax = z;
    }
    double zsum = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        row->w[k] = exp(-sigma * row->d[k] - zmax);
        zsum += row->w[k];
    }
    for (uint32_t k = 0u; k < K; k++) row->w[k] /= zsum;
    for (uint32_t i = 0u; i < n; i++) {
        double agg = 0.0;
        for (uint32_t k = 0u; k < K; k++)
            agg += row->w[k] * row->e[(size_t)k * n + i];
        row->m[i] = u[i] + agg + lv->desc[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        double f = 0.0;
        for (uint32_t j = 0u; j < n; j++) f += lv->flow[(size_t)i * n + j] * row->m[j];
        row->out[i] = row->m[i] + f;
        out[i] = row->out[i];
    }
}

/* Backprop through one row of the level transition. dg points at the level's
 * double gradient accumulator block (same layout as the float block). */
static void st_level_row_bwd(const WuBuSTNestCfg *cfg, const STLevel *lv,
                             const STRow *row, uint32_t n, uint32_t K,
                             const double *dout, double *du_out, double *dg,
                             const double *gof)
{
    const int euclid = cfg->euclidean;
    const double c = euclid ? 0.0 : st_softplus(lv->logc) + ST_EPS;
    const double scale = exp(st_clamp(lv->logs, -8.0, 8.0));
    const double sigma = st_softplus(lv->spread) + ST_EPS;
    const size_t oh = (size_t)gof[0], ol = (size_t)gof[1], osp = (size_t)gof[2];
    const size_t odesc = (size_t)gof[3];
    const size_t oflow = (size_t)gof[4];
    const size_t obnd = (size_t)gof[7];

    double dagg[ST_MAXD], dp[ST_MAXD];
    for (uint32_t i = 0u; i < n; i++) {
        double acc = dout[i];
        for (uint32_t j = 0u; j < n; j++)
            acc += lv->flow[(size_t)j * n + i] * dout[j];
        dagg[i] = acc;
        dp[i] = 0.0;
        du_out[i] += acc;
        dg[odesc + i] += acc;
    }
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++)
            dg[oflow + (size_t)i * n + j] += dout[i] * row->m[j];

    double de[WUBU_ST_MAX_BOUNDS * ST_MAXD];
    double dw[WUBU_ST_MAX_BOUNDS], dd[WUBU_ST_MAX_BOUNDS];
    double dws = 0.0, dzs = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            de[(size_t)k * n + i] = row->w[k] * dagg[i];
            acc += dagg[i] * row->e[(size_t)k * n + i];
        }
        dw[k] = acc;
        dws += row->w[k] * acc;
    }
    for (uint32_t k = 0u; k < K; k++) {
        double dz = row->w[k] * (dw[k] - dws);
        dzs += dz * row->d[k];
        dd[k] = -sigma * dz;
    }
    dg[osp] += -dzs * st_sigmoid(lv->spread);

    double dctot = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        const double *bk = row->B + (size_t)k * n;
        const double *dk = row->diff + (size_t)k * n;
        const double *ek = row->e + (size_t)k * n;
        const double *de_k = de + (size_t)k * n;
        double dB[ST_MAXD], dnegB[ST_MAXD], dbnd[ST_MAXD];
        for (uint32_t i = 0u; i < n; i++) { dB[i] = 0.0; dbnd[i] = 0.0; }
        if (!euclid) {
            double gp[ST_MAXD], gB[ST_MAXD], dc = 0.0;
            for (uint32_t i = 0u; i < n; i++) { gp[i] = 0.0; gB[i] = 0.0; }
            (void)wubu_poincare_dist_bwd(c, row->p, bk, dd[k], gp, gB, &dc, n);
            dctot += dc;
            for (uint32_t i = 0u; i < n; i++) { dp[i] += gp[i]; dB[i] += gB[i]; }
            double ddiff[ST_MAXD], dc2 = 0.0, dpu2[ST_MAXD], dc3 = 0.0;
            wubu_log_map_zero_bwd(c, dk, de_k, ddiff, &dc2, n);
            dctot += dc2;
            for (uint32_t i = 0u; i < n; i++) dnegB[i] = -bk[i];
            wubu_mobius_add_bwd(c, row->p, dnegB, ddiff, dpu2, dB, &dc3, n);
            dctot += dc3;
            for (uint32_t i = 0u; i < n; i++) dp[i] += dpu2[i];
            /* dB already accumulated the mobius gradient for (-B_k). */
            for (uint32_t i = 0u; i < n; i++) dB[i] = -dB[i];
            for (uint32_t i = 0u; i < n; i++) dB[i] += gB[i];
        } else {
            const double inv = (row->d[k] > 1e-12) ? 1.0 / row->d[k] : 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                dp[i] += de_k[i] + dd[k] * ek[i] * inv;
                dB[i] += -(de_k[i] + dd[k] * ek[i] * inv);
            }
        }
        if (!euclid) {
            double dc4 = 0.0;
            wubu_exp_map_zero_bwd(c, lv->bnd + (size_t)k * n, dB, dbnd, &dc4, n);
            dctot += dc4;
        } else {
            for (uint32_t i = 0u; i < n; i++) dbnd[i] = dB[i];
        }
        for (uint32_t i = 0u; i < n; i++) dg[obnd + (size_t)k * n + i] += dbnd[i];
    }

    double dscale = 0.0;
    if (!euclid) {
        double dc5 = 0.0;
        double dsu_loc[ST_MAXD];
        wubu_exp_map_zero_bwd(c, row->su, dp, dsu_loc, &dc5, n);
        dctot += dc5;
        for (uint32_t i = 0u; i < n; i++) {
            du_out[i] += scale * dsu_loc[i];
            dscale += dsu_loc[i] * row->u[i];
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            du_out[i] += scale * dp[i];
            dscale += dp[i] * row->u[i];
        }
    }
    dg[ol] += dscale * scale;
    if (!euclid) dg[oh] += dctot * st_sigmoid(lv->logc);
}

/* ------------------------------------------------------------------------- */
/* stack cache                                                                */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t T;
    uint32_t dims_s[WUBU_ST_MAX_LEVELS], dims_t[WUBU_ST_MAX_LEVELS];
    STLevel lv_s[WUBU_ST_MAX_LEVELS], lv_t[WUBU_ST_MAX_LEVELS];
    /* spatial */
    double *s_in;      /* [T * dims_s[0]] */
    double *s_u[WUBU_ST_MAX_LEVELS];   /* per-level inputs  [T * n] */
    double *s_v[WUBU_ST_MAX_LEVELS];   /* per-level outputs [T * n] */
    double *s_feat;    /* [T * d_s] */
    /* temporal */
    double *t_in;      /* [T * dims_t[0]] */
    double *t_u[WUBU_ST_MAX_LEVELS];
    double *t_v[WUBU_ST_MAX_LEVELS];
    double *ctx_lv[WUBU_ST_MAX_LEVELS];
    double *ctx;       /* [T * d_s] */
    double *pred;      /* [T * d_frame] */
} STCache;

static void st_cache_free(STCache *c)
{
    if (!c) return;
    free(c->s_in);
    for (uint32_t i = 0u; i < WUBU_ST_MAX_LEVELS; i++) {
        free(c->s_u[i]);
        free(c->s_v[i]);
        free(c->t_u[i]);
        free(c->t_v[i]);
        free(c->ctx_lv[i]);
    }
    free(c->s_feat);
    free(c->t_in);
    free(c->ctx);
    free(c->pred);
    memset(c, 0, sizeof(*c));
}

static double *st_alloc(size_t n)
{
    double *p = (double *)calloc(n ? n : 1u, sizeof(double));
    return p;
}

static void st_apply_rot(const WuBuSTNestCfg *cfg, uint32_t n,
                         const double *rot_raw, const double *x, double *y)
{
    float xf[ST_MAXD], yf[ST_MAXD], rf[8u * ST_MAXD];
    const size_t rp = st_rot_params(n);
    for (size_t i = 0u; i < rp; i++) rf[i] = (float)rot_raw[i];
    for (uint32_t i = 0u; i < n; i++) xf[i] = (float)x[i];
    (void)wubu_nest_rot_forward((int)n, rf, xf, yf, cfg->rotate ? 0 : 1);
    for (uint32_t i = 0u; i < n; i++) y[i] = (double)yf[i];
}

static void st_rot_bwd(const WuBuSTNestCfg *cfg, uint32_t n,
                       const double *rot_raw, const double *x,
                       const double *dy, double *dx, double *grot)
{
    float xf[ST_MAXD], dyf[ST_MAXD], dxf[ST_MAXD], rf[8u * ST_MAXD];
    const size_t rp = st_rot_params(n);
    for (size_t i = 0u; i < rp; i++) rf[i] = (float)rot_raw[i];
    for (uint32_t i = 0u; i < n; i++) { xf[i] = (float)x[i]; dyf[i] = (float)dy[i]; }
    (void)wubu_nest_rot_backward((int)n, rf, xf, dyf, dxf, NULL,
                                 cfg->rotate ? 0 : 1);
    for (uint32_t i = 0u; i < n; i++) dx[i] = (double)dxf[i];
    if (grot) {
        float gf[8u * ST_MAXD];
        for (size_t i = 0u; i < rp; i++) gf[i] = 0.0f;
        (void)wubu_nest_rot_backward((int)n, rf, xf, dyf, dxf, gf,
                                     cfg->rotate ? 0 : 1);
        for (size_t i = 0u; i < rp; i++) grot[i] += (double)gf[i];
    }
}

static void st_matvec_f(const float *W, const double *x, double *y,
                        uint32_t rows, uint32_t cols)
{
    for (uint32_t i = 0u; i < rows; i++) {
        double acc = 0.0;
        for (uint32_t j = 0u; j < cols; j++) acc += (double)W[(size_t)i * cols + j] * x[j];
        y[i] = acc;
    }
}

static void st_matvec(const double *W, const double *x, double *y,
                      uint32_t rows, uint32_t cols)
{
    for (uint32_t i = 0u; i < rows; i++) {
        double acc = 0.0;
        for (uint32_t j = 0u; j < cols; j++) acc += W[(size_t)i * cols + j] * x[j];
        y[i] = acc;
    }
}

/* Forward over frames and fill the cache. */
static int st_cache_forward(const WuBuSTNest *st, const float *frames,
                            uint32_t T, STCache *c, float *s_out,
                            float *ctx_out, float *pred_out)
{
    const WuBuSTNestCfg *cfg = &st->cfg;
    memset(c, 0, sizeof(*c));
    c->T = T;
    const uint32_t LS = cfg->n_levels_s, LT = cfg->n_levels_t;
    for (uint32_t i = 0u; i < LS; i++) {
        c->dims_s[i] = cfg->dims_s[i];
        st_level_read(st, 0, i, cfg->dims_s[i],
                      (i + 1u < LS) ? cfg->dims_s[i + 1u] : 0u,
                      cfg->n_bound_s, &c->lv_s[i]);
        c->s_u[i] = st_alloc((size_t)T * cfg->dims_s[i]);
        c->s_v[i] = st_alloc((size_t)T * cfg->dims_s[i]);
        if (!c->s_u[i] || !c->s_v[i]) return -1;
    }
    for (uint32_t j = 0u; j < LT; j++) {
        c->dims_t[j] = cfg->dims_t[j];
        st_level_read(st, 1, j, cfg->dims_t[j],
                      (j + 1u < LT) ? cfg->dims_t[j + 1u] : 0u,
                      cfg->n_bound_t, &c->lv_t[j]);
        c->t_u[j] = st_alloc((size_t)T * cfg->dims_t[j]);
        c->t_v[j] = st_alloc((size_t)T * cfg->dims_t[j]);
        c->ctx_lv[j] = st_alloc((size_t)T * cfg->dims_t[j]);
        if (!c->t_u[j] || !c->t_v[j] || !c->ctx_lv[j]) return -1;
    }
    c->s_in = st_alloc((size_t)T * cfg->dims_s[0]);
    c->s_feat = st_alloc((size_t)T * cfg->d_s);
    c->t_in = st_alloc((size_t)T * cfg->dims_t[0]);
    c->ctx = st_alloc((size_t)T * cfg->d_s);
    c->pred = st_alloc((size_t)T * cfg->d_frame);
    if (!c->s_in || !c->s_feat || !c->t_in || !c->ctx || !c->pred) return -1;

    /* WuBu-S: per-frame projective cascade. */
    for (uint32_t t = 0u; t < T; t++) {
        double x[ST_MAXD];
        for (uint32_t i = 0u; i < cfg->d_in; i++) x[i] = (double)frames[(size_t)t * cfg->d_in + i];
        st_matvec_f(st->params + st->off_s_in, x, c->s_in + (size_t)t * cfg->dims_s[0],
                  cfg->dims_s[0], cfg->d_in);
    }
    for (uint32_t i = 0u; i < LS; i++) {
        const uint32_t n = cfg->dims_s[i];
        const uint32_t n_next = (i + 1u < LS) ? cfg->dims_s[i + 1u] : 0u;
        for (uint32_t t = 0u; t < T; t++) {
            double u[ST_MAXD], o[ST_MAXD];
            const double *uin = (i == 0u) ? (c->s_in + (size_t)t * n)
                                          : (c->s_u[i] + (size_t)t * n);
            for (uint32_t d = 0u; d < n; d++) u[d] = uin[d];
            STRow row;
            st_level_row_fwd(cfg, &c->lv_s[i], n, cfg->n_bound_s, u, &row, o);
            for (uint32_t d = 0u; d < n; d++) c->s_v[i][(size_t)t * n + d] = o[d];
            if (i + 1u < LS) {
                double r[ST_MAXD], m[ST_MAXD];
                st_apply_rot(cfg, n, c->lv_s[i].rot, o, r);
                st_matvec(c->lv_s[i].map, r, m, n_next, n);
                for (uint32_t d = 0u; d < n_next; d++)
                    c->s_u[i + 1u][(size_t)t * n_next + d] = m[d];
            }
        }
    }
    for (uint32_t t = 0u; t < T; t++) {
        const uint32_t nl = cfg->dims_s[LS - 1u];
        const double *v = c->s_v[LS - 1u] + (size_t)t * nl;
        double s[ST_MAXD];
        st_matvec_f(st->params + st->off_s_out, v, s, cfg->d_s, nl);
        for (uint32_t d = 0u; d < cfg->d_s; d++) {
            double val = s[d] + (double)st->params[st->off_s_out_b + d];
            c->s_feat[(size_t)t * cfg->d_s + d] = val;
            if (s_out) s_out[(size_t)t * cfg->d_s + d] = (float)val;
        }
    }

    /* WuBu-T: temporal cascade with causal context mixing per level. */
    for (uint32_t t = 0u; t < T; t++) {
        double s[ST_MAXD];
        for (uint32_t i = 0u; i < cfg->d_s; i++)
            s[i] = c->s_feat[(size_t)t * cfg->d_s + i];
        st_matvec_f(st->params + st->off_t_in, s, c->t_in + (size_t)t * cfg->dims_t[0],
                  cfg->dims_t[0], cfg->d_s);
    }
    for (uint32_t j = 0u; j < LT; j++) {
        const uint32_t n = cfg->dims_t[j];
        const uint32_t n_next = (j + 1u < LT) ? cfg->dims_t[j + 1u] : 0u;
        const double a = st_sigmoid(c->lv_t[j].alpha);
        double prev[ST_MAXD];
        for (uint32_t d = 0u; d < n; d++) prev[d] = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            double u[ST_MAXD], o[ST_MAXD];
            const double *uin = (j == 0u) ? (c->t_in + (size_t)t * n)
                                          : (c->t_u[j] + (size_t)t * n);
            for (uint32_t d = 0u; d < n; d++) u[d] = uin[d];
            STRow row;
            st_level_row_fwd(cfg, &c->lv_t[j], n, cfg->n_bound_t, u, &row, o);
            for (uint32_t d = 0u; d < n; d++) c->t_v[j][(size_t)t * n + d] = o[d];
            double cxt[ST_MAXD];
            for (uint32_t d = 0u; d < n; d++) {
                cxt[d] = (1.0 - a) * prev[d] + a * o[d];
                prev[d] = cxt[d];
                c->ctx_lv[j][(size_t)t * n + d] = cxt[d];
            }
            if (j + 1u < LT) {
                double r[ST_MAXD], m[ST_MAXD];
                st_apply_rot(cfg, n, c->lv_t[j].rot, cxt, r);
                st_matvec(c->lv_t[j].map, r, m, n_next, n);
                for (uint32_t d = 0u; d < n_next; d++)
                    c->t_u[j + 1u][(size_t)t * n_next + d] = m[d];
            }
        }
    }
    {
        const uint32_t nl = cfg->dims_t[LT - 1u];
        for (uint32_t t = 0u; t < T; t++) {
            const double *v = c->ctx_lv[LT - 1u] + (size_t)t * nl;
            double pv[ST_MAXD];
            st_matvec_f(st->params + st->off_t_out, v, pv, cfg->d_frame, nl);
            for (uint32_t d = 0u; d < cfg->d_frame; d++) {
                double val = pv[d] + (double)st->params[st->off_t_out_b + d];
                c->pred[(size_t)t * cfg->d_frame + d] = val;
                if (pred_out) pred_out[(size_t)t * cfg->d_frame + d] = (float)val;
            }
            for (uint32_t d = 0u; d < cfg->d_s; d++) {
                const double val = (d < nl) ? v[d] : 0.0;
                c->ctx[(size_t)t * cfg->d_s + d] = val;
                if (ctx_out) ctx_out[(size_t)t * cfg->d_s + d] = (float)val;
            }
        }
    }
    return 0;
}

int wubu_st_nest_forward(const WuBuSTNest *st, const float *frames, uint32_t T,
                         float *s_out, float *ctx_out, float *pred_out)
{
    if (!st || !st->params || !frames || T == 0u) return -1;
    if (!wubu_st_nest_cfg_valid(&st->cfg)) return -1;
    STCache c;
    int rc = st_cache_forward(st, frames, T, &c, s_out, ctx_out, pred_out);
    st_cache_free(&c);
    return rc;
}

int wubu_st_nest_backward(const WuBuSTNest *st, const float *frames, uint32_t T,
                          const float *d_pred, const float *d_ctx,
                          const float *d_s, float *grad_params,
                          float *grad_frames)
{
    if (!st || !st->params || !frames || T == 0u || !grad_params) return -1;
    const WuBuSTNestCfg *cfg = &st->cfg;
    STCache c;
    if (st_cache_forward(st, frames, T, &c, NULL, NULL, NULL) != 0) return -1;
    const uint32_t LS = cfg->n_levels_s, LT = cfg->n_levels_t;
    double *g = st_alloc(st->n_params);
    double *dc[WUBU_ST_MAX_LEVELS];
    double *dsfeat = st_alloc((size_t)T * cfg->d_s);
    int rc = -1;
    for (uint32_t i = 0u; i < WUBU_ST_MAX_LEVELS; i++) dc[i] = NULL;
    if (!g || !dsfeat) goto done;
    for (uint32_t j = 0u; j < LT; j++) {
        dc[j] = st_alloc((size_t)T * cfg->dims_t[j]);
        if (!dc[j]) goto done;
    }

    /* ---- prediction head ---- */
    {
        const uint32_t nl = cfg->dims_t[LT - 1u];
        for (uint32_t t = 0u; t < T; t++) {
            const double *v = c.ctx_lv[LT - 1u] + (size_t)t * nl;
            double dp[ST_MAXD];
            for (uint32_t d = 0u; d < cfg->d_frame; d++)
                dp[d] = d_pred ? (double)d_pred[(size_t)t * cfg->d_frame + d] : 0.0;
            for (uint32_t d = 0u; d < cfg->d_frame; d++)
                g[st->off_t_out_b + d] += dp[d];
            for (uint32_t i = 0u; i < cfg->d_frame; i++)
                for (uint32_t j = 0u; j < nl; j++)
                    g[st->off_t_out + (size_t)i * nl + j] += dp[i] * v[j];
            for (uint32_t j = 0u; j < nl; j++) {
                double acc = 0.0;
                for (uint32_t i = 0u; i < cfg->d_frame; i++)
                    acc += (double)st->params[st->off_t_out + (size_t)i * nl + j] * dp[i];
                dc[LT - 1u][(size_t)t * nl + j] += acc;
            }
            if (d_ctx) {
                for (uint32_t j = 0u; j < cfg->d_s && j < nl; j++)
                    dc[LT - 1u][(size_t)t * nl + j] +=
                        (double)d_ctx[(size_t)t * cfg->d_s + j];
            }
        }
    }

    /* ---- reverse temporal levels ---- */
    for (int jj = (int)LT - 1; jj >= 0; jj--) {
        const uint32_t j = (uint32_t)jj;
        const uint32_t n = cfg->dims_t[j];
        const double a = st_sigmoid(c.lv_t[j].alpha);
        double *dV = st_alloc((size_t)T * n);
        if (!dV) goto done;
        double Gnext[ST_MAXD];
        for (uint32_t d = 0u; d < n; d++) Gnext[d] = 0.0;
        double da = 0.0;
        for (int tt = (int)T - 1; tt >= 0; tt--) {
            const uint32_t t = (uint32_t)tt;
            double Gt[ST_MAXD];
            for (uint32_t d = 0u; d < n; d++) {
                Gt[d] = dc[j][(size_t)t * n + d] + (1.0 - a) * Gnext[d];
                dV[(size_t)t * n + d] = a * Gt[d];
                const double prev = (t == 0u) ? 0.0
                                  : c.ctx_lv[j][(size_t)(t - 1u) * n + d];
                da += Gt[d] * (c.t_v[j][(size_t)t * n + d] - prev);
                Gnext[d] = Gt[d];
            }
        }
        {
            const size_t alen = st_level_len(n,
                (j + 1u < LT) ? cfg->dims_t[j + 1u] : 0u, cfg->n_bound_t);
            g[st->t_lvl_off[j] + alen - 1u] += da * a * (1.0 - a);
        }
        STLevelOff of;
        st_level_offsets(n, (j + 1u < LT) ? cfg->dims_t[j + 1u] : 0u,
                         cfg->n_bound_t, &of);
        const double gof[9] = { (double)of.logc, (double)of.logs,
                                (double)of.spread, (double)of.desc,
                                (double)of.flow, (double)of.rot,
                                (double)of.map, (double)of.bnd,
                                (double)of.alpha };
        for (uint32_t t = 0u; t < T; t++) {
            double u[ST_MAXD], o[ST_MAXD], du[ST_MAXD];
            const double *uin = (j == 0u) ? (c.t_in + (size_t)t * n)
                                          : (c.t_u[j] + (size_t)t * n);
            for (uint32_t d = 0u; d < n; d++) { u[d] = uin[d]; du[d] = 0.0; }
            STRow row;
            st_level_row_fwd(cfg, &c.lv_t[j], n, cfg->n_bound_t, u, &row, o);
            st_level_row_bwd(cfg, &c.lv_t[j], &row, n, cfg->n_bound_t,
                             dV + (size_t)t * n, du, g + st->t_lvl_off[j], gof);
            if (j == 0u) {
                for (uint32_t i = 0u; i < n; i++) {
                    for (uint32_t k = 0u; k < cfg->d_s; k++)
                        g[st->off_t_in + (size_t)i * cfg->d_s + k] +=
                            du[i] * c.s_feat[(size_t)t * cfg->d_s + k];
                    for (uint32_t k = 0u; k < cfg->d_s; k++)
                        dsfeat[(size_t)t * cfg->d_s + k] +=
                            (double)st->params[st->off_t_in + (size_t)i * cfg->d_s + k] *
                            du[i];
                }
            } else {
                const uint32_t np = cfg->dims_t[j - 1u];
                STLevelOff ofp;
                st_level_offsets(np, n, cfg->n_bound_t, &ofp);
                const double *ctxp = c.ctx_lv[j - 1u] + (size_t)t * np;
                STLevel *lprev = &c.lv_t[j - 1u];
                double r[ST_MAXD], dr[ST_MAXD], dxp[ST_MAXD], grot[8u * ST_MAXD];
                st_apply_rot(cfg, np, lprev->rot, ctxp, r);
                for (uint32_t a = 0u; a < n; a++)
                    for (uint32_t q = 0u; q < np; q++)
                        g[st->t_lvl_off[j - 1u] + ofp.map + (size_t)a * np + q] +=
                            du[a] * r[q];
                for (uint32_t q = 0u; q < np; q++) {
                    double acc = 0.0;
                    for (uint32_t a = 0u; a < n; a++)
                        acc += lprev->map[(size_t)a * np + q] * du[a];
                    dr[q] = acc;
                }
                const size_t rp = st_rot_params(np);
                for (size_t z = 0u; z < rp; z++) grot[z] = 0.0;
                st_rot_bwd(cfg, np, lprev->rot, ctxp, dr, dxp, grot);
                for (uint32_t q = 0u; q < np; q++)
                    dc[j - 1u][(size_t)t * np + q] += dxp[q];
                for (size_t z = 0u; z < rp; z++)
                    g[st->t_lvl_off[j - 1u] + ofp.rot + z] += grot[z];
            }
        }
        free(dV);
        dV = NULL;
        (void)of;
    }

    /* ---- s_out is s_feat: caller gradient ---- */
    if (d_s) {
        for (uint32_t t = 0u; t < T; t++)
            for (uint32_t d = 0u; d < cfg->d_s; d++)
                dsfeat[(size_t)t * cfg->d_s + d] += (double)d_s[(size_t)t * cfg->d_s + d];
    }

    /* ---- reverse spatial levels ---- */
    {
        const uint32_t nl = cfg->dims_s[LS - 1u];
        double *dV = st_alloc((size_t)T * nl);
        if (!dV) goto done;
        for (uint32_t t = 0u; t < T; t++) {
            const double *v = c.s_v[LS - 1u] + (size_t)t * nl;
            for (uint32_t d = 0u; d < cfg->d_s; d++)
                g[st->off_s_out_b + d] += dsfeat[(size_t)t * cfg->d_s + d];
            for (uint32_t i = 0u; i < cfg->d_s; i++)
                for (uint32_t j = 0u; j < nl; j++)
                    g[st->off_s_out + (size_t)i * nl + j] +=
                        dsfeat[(size_t)t * cfg->d_s + i] * v[j];
            for (uint32_t j = 0u; j < nl; j++) {
                double acc = 0.0;
                for (uint32_t i = 0u; i < cfg->d_s; i++)
                    acc += (double)st->params[st->off_s_out + (size_t)i * nl + j] *
                           dsfeat[(size_t)t * cfg->d_s + i];
                dV[(size_t)t * nl + j] = acc;
            }
        }
        for (int ii = (int)LS - 1; ii >= 0; ii--) {
            const uint32_t i = (uint32_t)ii;
            const uint32_t n = cfg->dims_s[i];
            double *dVl = dV;
            double *du_all = st_alloc((size_t)T * n);
            if (!du_all) goto done;
            STLevelOff of;
            st_level_offsets(n, (i + 1u < LS) ? cfg->dims_s[i + 1u] : 0u,
                             cfg->n_bound_s, &of);
            const double gof[9] = { (double)of.logc, (double)of.logs,
                                    (double)of.spread, (double)of.desc,
                                    (double)of.flow, (double)of.rot,
                                    (double)of.map, (double)of.bnd,
                                    (double)of.alpha };
            for (uint32_t t = 0u; t < T; t++) {
                double u[ST_MAXD], o[ST_MAXD], du[ST_MAXD];
                const double *uin = (i == 0u) ? (c.s_in + (size_t)t * n)
                                              : (c.s_u[i] + (size_t)t * n);
                for (uint32_t d = 0u; d < n; d++) { u[d] = uin[d]; du[d] = 0.0; }
                STRow row;
                st_level_row_fwd(cfg, &c.lv_s[i], n, cfg->n_bound_s, u, &row, o);
                st_level_row_bwd(cfg, &c.lv_s[i], &row, n, cfg->n_bound_s,
                                 dVl + (size_t)t * n, du,
                                 g + st->s_lvl_off[i], gof);
                for (uint32_t d = 0u; d < n; d++)
                    du_all[(size_t)t * n + d] = du[d];
            }
            if (i == 0u) {
                for (uint32_t t = 0u; t < T; t++) {
                    const float *f = frames + (size_t)t * cfg->d_in;
                    for (uint32_t r = 0u; r < n; r++) {
                        const double dur = du_all[(size_t)t * n + r];
                        for (uint32_t k = 0u; k < cfg->d_in; k++)
                            g[st->off_s_in + (size_t)r * cfg->d_in + k] +=
                                dur * (double)f[k];
                        if (grad_frames) {
                            for (uint32_t k = 0u; k < cfg->d_in; k++)
                                grad_frames[(size_t)t * cfg->d_in + k] +=
                                    (float)((double)st->params[st->off_s_in +
                                             (size_t)r * cfg->d_in + k] * dur);
                        }
                    }
                }
            } else {
                const uint32_t np = cfg->dims_s[i - 1u];
                STLevelOff ofp;
                st_level_offsets(np, n, cfg->n_bound_s, &ofp);
                double *du_prev = st_alloc((size_t)T * np);
                if (!du_prev) { free(du_all); goto done; }
                STLevel *lprev = &c.lv_s[i - 1u];
                for (uint32_t t = 0u; t < T; t++) {
                    const double *ctxp = c.s_v[i - 1u] + (size_t)t * np;
                    const double *du = du_all + (size_t)t * n;
                    double r[ST_MAXD], dr[ST_MAXD], dxp[ST_MAXD], grot[8u * ST_MAXD];
                    st_apply_rot(cfg, np, lprev->rot, ctxp, r);
                    for (uint32_t a = 0u; a < n; a++)
                        for (uint32_t q = 0u; q < np; q++)
                            g[st->s_lvl_off[i - 1u] + ofp.map + (size_t)a * np + q] +=
                                du[a] * r[q];
                    for (uint32_t q = 0u; q < np; q++) {
                        double acc = 0.0;
                        for (uint32_t a = 0u; a < n; a++)
                            acc += lprev->map[(size_t)a * np + q] * du[a];
                        dr[q] = acc;
                    }
                    const size_t rp = st_rot_params(np);
                    for (size_t z = 0u; z < rp; z++) grot[z] = 0.0;
                    st_rot_bwd(cfg, np, lprev->rot, ctxp, dr, dxp, grot);
                    for (uint32_t q = 0u; q < np; q++)
                        du_prev[(size_t)t * np + q] = dxp[q];
                    for (size_t z = 0u; z < rp; z++)
                        g[st->s_lvl_off[i - 1u] + ofp.rot + z] += grot[z];
                }
                free(dV);
                dV = du_prev;
            }
            free(du_all);
        }
        free(dV);
    }

    for (size_t i = 0u; i < st->n_params; i++) grad_params[i] += (float)g[i];
    rc = 0;
done:
    for (uint32_t i = 0u; i < WUBU_ST_MAX_LEVELS; i++) free(dc[i]);
    free(g);
    free(dsfeat);
    st_cache_free(&c);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* serialization                                                              */
/* ------------------------------------------------------------------------- */

size_t wubu_st_nest_serialize(const WuBuSTNest *st, uint8_t *buf, size_t cap)
{
    if (!st || !st->params || !buf) return 0u;
    const size_t head = 8u + 4u * 32u + 4u * 5u + sizeof(size_t);
    const size_t need = head + st->n_params * sizeof(float);
    if (cap < need) return 0u;
    size_t o = 0u;
    memcpy(buf + o, "WBSTNEST", 8u); o += 8u;
    const WuBuSTNestCfg *c = &st->cfg;
    uint32_t hdr[32];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = c->d_in; hdr[1] = c->d_frame; hdr[2] = c->d_s;
    hdr[3] = c->n_levels_s; hdr[4] = c->n_levels_t;
    hdr[5] = c->n_bound_s; hdr[6] = c->n_bound_t;
    hdr[7] = (uint32_t)c->euclidean; hdr[8] = (uint32_t)c->rotate;
    for (uint32_t i = 0u; i < WUBU_ST_MAX_LEVELS; i++) {
        hdr[16u + i] = c->dims_s[i];
        hdr[24u + i] = c->dims_t[i];
    }
    memcpy(buf + o, hdr, sizeof(hdr)); o += sizeof(hdr);
    float fh[5] = { c->curvature_init, c->spread_init, 0, 0, 0 };
    memcpy(buf + o, fh, sizeof(fh)); o += sizeof(fh);
    memcpy(buf + o, &st->n_params, sizeof(size_t)); o += sizeof(size_t);
    memcpy(buf + o, st->params, st->n_params * sizeof(float));
    o += st->n_params * sizeof(float);
    return o;
}

int wubu_st_nest_deserialize(WuBuSTNest *st, const uint8_t *buf, size_t len)
{
    if (!st || !buf || len < 8u + 4u * 32u + 4u * 5u + sizeof(size_t)) return -1;
    if (memcmp(buf, "WBSTNEST", 8u) != 0) return -1;
    size_t o = 8u;
    uint32_t hdr[32];
    memcpy(hdr, buf + o, sizeof(hdr)); o += sizeof(hdr);
    float fh[5];
    memcpy(fh, buf + o, sizeof(fh)); o += sizeof(fh);
    size_t n_params = 0u;
    memcpy(&n_params, buf + o, sizeof(size_t)); o += sizeof(size_t);
    WuBuSTNestCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_in = hdr[0]; cfg.d_frame = hdr[1]; cfg.d_s = hdr[2];
    cfg.n_levels_s = hdr[3]; cfg.n_levels_t = hdr[4];
    cfg.n_bound_s = hdr[5]; cfg.n_bound_t = hdr[6];
    cfg.euclidean = (int)hdr[7]; cfg.rotate = (int)hdr[8];
    for (uint32_t i = 0u; i < WUBU_ST_MAX_LEVELS; i++) {
        cfg.dims_s[i] = hdr[16u + i];
        cfg.dims_t[i] = hdr[24u + i];
    }
    cfg.curvature_init = fh[0]; cfg.spread_init = fh[1];
    if (!wubu_st_nest_cfg_valid(&cfg)) return -1;
    if (wubu_st_nest_param_count(&cfg) != n_params) return -1;
    if (len < o + n_params * sizeof(float)) return -1;
    if (wubu_st_nest_init(st, &cfg) != 0) return -1;
    memcpy(st->params, buf + o, n_params * sizeof(float));
    return 0;
}

/* ------------------------------------------------------------------------- */
/* G6 metrics                                                                 */
/* ------------------------------------------------------------------------- */

double wubu_st_nest_latent_bpc(const float *pred, const float *target, size_t n)
{
    if (!pred || !target || n == 0u) return -1.0;
    double mse = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)pred[i] - (double)target[i];
        mse += d * d;
    }
    mse /= (double)n;
    if (mse < 1e-12) mse = 1e-12;
    /* Gaussian NLL in bits per latent byte (8 bits/byte, as the live model
     * reports BPC for byte-level latents). */
    return 0.5 * log2(2.0 * 3.141592653589793 * 2.718281828459045 * mse) / 8.0;
}

double wubu_st_nest_next_frame_mse(const float *pred, const float *frames,
                                   uint32_t T, uint32_t d_frame)
{
    if (!pred || !frames || T < 2u || d_frame == 0u) return -1.0;
    double acc = 0.0;
    size_t cnt = 0u;
    for (uint32_t t = 0u; t + 1u < T; t++) {
        for (uint32_t d = 0u; d < d_frame; d++) {
            double dd = (double)pred[(size_t)t * d_frame + d] -
                        (double)frames[(size_t)(t + 1u) * d_frame + d];
            acc += dd * dd;
            cnt++;
        }
    }
    return cnt ? acc / (double)cnt : -1.0;
}

double wubu_st_nest_next_frame_top1(const float *pred, const float *frames,
                                    uint32_t T, uint32_t d_frame)
{
    if (!pred || !frames || T < 2u || d_frame == 0u) return -1.0;
    size_t hit = 0u, tot = 0u;
    for (uint32_t t = 0u; t + 1u < T; t++) {
        size_t best = 0u;
        double bestd = 1e300;
        for (uint32_t k = 0u; k < T; k++) {
            double acc = 0.0;
            for (uint32_t d = 0u; d < d_frame; d++) {
                double dd = (double)pred[(size_t)t * d_frame + d] -
                            (double)frames[(size_t)k * d_frame + d];
                acc += dd * dd;
            }
            if (acc < bestd) { bestd = acc; best = k; }
        }
        if (best == t + 1u) hit++;
        tot++;
    }
    return tot ? (double)hit / (double)tot : -1.0;
}

void wubu_st_nest_efficiency(const WuBuSTNest *st, WuBuSTNestEfficiency *out)
{
    if (!st || !out) return;
    memset(out, 0, sizeof(*out));
    out->d_in = st->cfg.d_in;
    out->d_frame = st->cfg.d_frame;
    out->d_s = st->cfg.d_s;
    out->n_levels_s = st->cfg.n_levels_s;
    out->n_levels_t = st->cfg.n_levels_t;
    out->n_bound_s = st->cfg.n_bound_s;
    out->n_bound_t = st->cfg.n_bound_t;
    for (uint32_t i = 0u; i < st->cfg.n_levels_s; i++) out->dims_s += st->cfg.dims_s[i];
    for (uint32_t i = 0u; i < st->cfg.n_levels_t; i++) out->dims_t += st->cfg.dims_t[i];
}
