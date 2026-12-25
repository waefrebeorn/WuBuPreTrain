/*
 * wubu_ball_moe.c -- W2500 Hyperbolic Mixture-of-Experts (Ball-MoE).
 *
 * Pure C11 (libc + libm only), zero versioned symbols, zero compiled-in
 * manifold constants. Every algorithmic parameter is read from
 * WuBuBallMoECfg / WuBuBallMoE at runtime.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_ball_moe.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double kWuBuMoEPi = 3.14159265358979323846264338327950288;
static const double kWuBuMoESqrtHalf = 0.70710678118654752440084436210484904;
static const double kWuBuMoEInvSqrtTwoPi = 0.39894228040143267793994605993438187;

/* ------------------------------------------------------------------ */
/* Small vector / PRNG helpers                                        */
/* ------------------------------------------------------------------ */

static double vec_dot(const double *a, const double *b, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) {
        s += a[i] * b[i];
    }
    return s;
}

static double vec_norm2(const double *a, size_t d)
{
    return vec_dot(a, a, d);
}

static uint64_t rng_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_uniform(uint64_t *state)
{
    uint64_t r = rng_next(state) >> 11;
    return ((double)r + 0.5) / 9007199254740992.0;
}

static double rng_gauss(uint64_t *state)
{
    double u1 = rng_uniform(state);
    double u2 = rng_uniform(state);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * kWuBuMoEPi * u2);
}

/* ------------------------------------------------------------------ */
/* Poincare-ball geometry                                             */
/* ------------------------------------------------------------------ */

int wubu_ball_moe_exp_zero(double c, const double *v, double *out, size_t d)
{
    if (v == NULL || out == NULL || d == 0u || !(c > 0.0) || !isfinite(c)) {
        return -1;
    }
    double nv = sqrt(vec_norm2(v, d));
    double r = sqrt(c) * nv;
    double s;
    if (r < 1e-6) {
        double r2 = r * r;
        s = 1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0;
    } else {
        s = tanh(r) / r;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] = s * v[j];
    }
    return 0;
}

int wubu_ball_moe_log_zero(double c, const double *x, double *out, size_t d)
{
    if (x == NULL || out == NULL || d == 0u || !(c > 0.0) || !isfinite(c)) {
        return -1;
    }
    double nx = sqrt(vec_norm2(x, d));
    double r = sqrt(c) * nx;
    double rmax = 1.0 - 1e-12;
    double s;
    if (r >= rmax) {
        r = rmax;
        s = atanh(r) / r;
        double scale = (nx > 0.0) ? (r / (sqrt(c) * nx)) : 0.0;
        for (size_t j = 0; j < d; j++) {
            out[j] = s * x[j] * scale;
        }
        return 0;
    }
    if (r < 1e-6) {
        double r2 = r * r;
        s = 1.0 + r2 / 3.0 + r2 * r2 / 5.0;
    } else {
        s = atanh(r) / r;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] = s * x[j];
    }
    return 0;
}

int wubu_ball_moe_exp_zero_backward(double c, const double *y,
                                    const double *dz, double *dy, size_t d)
{
    if (y == NULL || dz == NULL || dy == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c)) {
        return -1;
    }
    double ny = sqrt(vec_norm2(y, d));
    double r = sqrt(c) * ny;
    double sc;
    double sp_over_r;
    if (r < 1e-5) {
        double r2 = r * r;
        sc = 1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0;
        sp_over_r = -2.0 / 3.0 + 8.0 * r2 / 15.0;
    } else {
        double th = tanh(r);
        sc = th / r;
        double sp = (r * (1.0 - th * th) - th) / (r * r);
        sp_over_r = sp / r;
    }
    double g_dot_y = vec_dot(dz, y, d);
    double coeff = c * sp_over_r * g_dot_y;
    for (size_t j = 0; j < d; j++) {
        dy[j] = sc * dz[j] + coeff * y[j];
    }
    return 0;
}

int wubu_ball_moe_log_zero_backward(double c, const double *x,
                                    const double *du, double *dx, size_t d)
{
    if (x == NULL || du == NULL || dx == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c)) {
        return -1;
    }
    double nx = sqrt(vec_norm2(x, d));
    double r = sqrt(c) * nx;
    double rmax = 1.0 - 1e-12;
    double sc;
    double sp_over_r;
    if (r >= rmax) {
        r = rmax;
    }
    if (r < 1e-5) {
        double r2 = r * r;
        sc = 1.0 + r2 / 3.0 + r2 * r2 / 5.0;
        sp_over_r = 2.0 / 3.0 + 4.0 * r2 / 5.0;
    } else {
        double at = atanh(r);
        sc = at / r;
        double sp = (r / (1.0 - r * r) - at) / (r * r);
        sp_over_r = sp / r;
    }
    double u_dot_x = vec_dot(du, x, d);
    double coeff = c * sp_over_r * u_dot_x;
    for (size_t j = 0; j < d; j++) {
        dx[j] = sc * du[j] + coeff * x[j];
    }
    return 0;
}

double wubu_ball_moe_dist(double c, const double *x, const double *y, size_t d)
{
    if (x == NULL || y == NULL || d == 0u || !(c > 0.0) || !isfinite(c)) {
        return NAN;
    }
    double s = 0.0;
    for (size_t j = 0; j < d; j++) {
        double diff = x[j] - y[j];
        s += diff * diff;
    }
    double dx = 1.0 - c * vec_norm2(x, d);
    double dy = 1.0 - c * vec_norm2(y, d);
    if (dx <= 1e-15 || dy <= 1e-15) {
        return NAN;
    }
    double A = 1.0 + 2.0 * c * s / (dx * dy);
    if (A < 1.0) {
        A = 1.0;
    }
    return acosh(A) / sqrt(c);
}

double wubu_ball_moe_dist_grad_y(double c, const double *x, const double *y,
                                 double *gy, size_t d)
{
    if (x == NULL || y == NULL || gy == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c)) {
        return NAN;
    }
    double s = 0.0;
    for (size_t j = 0; j < d; j++) {
        double diff = x[j] - y[j];
        s += diff * diff;
    }
    double dx = 1.0 - c * vec_norm2(x, d);
    double dyv = 1.0 - c * vec_norm2(y, d);
    if (dx <= 1e-15 || dyv <= 1e-15) {
        return NAN;
    }
    double A = 1.0 + 2.0 * c * s / (dx * dyv);
    double dist;
    if (s < 1e-24) {
        for (size_t j = 0; j < d; j++) {
            gy[j] = 0.0;
        }
        dist = 0.0;
    } else {
        double sh = sqrt(A * A - 1.0);
        double coeff = 4.0 * sqrt(c) / (dx * dyv * dyv * sh);
        for (size_t j = 0; j < d; j++) {
            gy[j] = coeff * ((y[j] - x[j]) * dyv + c * y[j] * s);
        }
        dist = acosh(A) / sqrt(c);
    }
    return dist;
}

double wubu_ball_moe_dist_grad_x(double c, const double *x, const double *y,
                                 double *gx, size_t d)
{
    if (x == NULL || y == NULL || gx == NULL || d == 0u ||
        !(c > 0.0) || !isfinite(c)) {
        return NAN;
    }
    double s = 0.0;
    for (size_t j = 0; j < d; j++) {
        double diff = x[j] - y[j];
        s += diff * diff;
    }
    double dxv = 1.0 - c * vec_norm2(x, d);
    double dyv = 1.0 - c * vec_norm2(y, d);
    if (dxv <= 1e-15 || dyv <= 1e-15) {
        return NAN;
    }
    double A = 1.0 + 2.0 * c * s / (dxv * dyv);
    double dist;
    if (s < 1e-24) {
        for (size_t j = 0; j < d; j++) {
            gx[j] = 0.0;
        }
        dist = 0.0;
    } else {
        double sh = sqrt(A * A - 1.0);
        double coeff = 4.0 * sqrt(c) / (dxv * dxv * dyv * sh);
        for (size_t j = 0; j < d; j++) {
            gx[j] = coeff * ((x[j] - y[j]) * dxv + c * x[j] * s);
        }
        dist = acosh(A) / sqrt(c);
    }
    return dist;
}

int wubu_ball_moe_einstein_midpoint(double c, const double *points,
                                    const double *weights, uint32_t n,
                                    double *out, size_t d)
{
    if (points == NULL || weights == NULL || out == NULL || n == 0u ||
        d == 0u || !(c > 0.0) || !isfinite(c)) {
        return -1;
    }
    double wsum = 0.0;
    for (size_t j = 0; j < d; j++) {
        out[j] = 0.0;
    }
    for (uint32_t i = 0; i < n; i++) {
        const double *z = points + (size_t)i * d;
        double nz2 = vec_norm2(z, d);
        double denom = 1.0 - c * nz2;
        if (denom <= 1e-15) {
            return -1;
        }
        double wi = weights[i] / denom;
        double q = 1.0 + c * nz2;
        wsum += wi;
        for (size_t j = 0; j < d; j++) {
            out[j] += wi * (2.0 * z[j] / q);
        }
    }
    if (!(wsum > 0.0)) {
        return -1;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] /= wsum;
    }
    double nmu2 = vec_norm2(out, d);
    double t = 1.0 - c * nmu2;
    if (t < 0.0) {
        t = 0.0;
    }
    double denom = 1.0 + sqrt(t);
    if (!(denom > 0.0)) {
        return -1;
    }
    for (size_t j = 0; j < d; j++) {
        out[j] /= denom;
    }
    return 0;
}

int wubu_ball_moe_einstein_midpoint_backward(double c, const double *points,
                                             const double *weights, uint32_t n,
                                             const double *dout,
                                             double *dpoints, double *dweights,
                                             size_t d)
{
    if (points == NULL || weights == NULL || dout == NULL || n == 0u ||
        d == 0u || !(c > 0.0) || !isfinite(c)) {
        return -1;
    }
    double wsum = 0.0;
    double *mu = (double *)calloc(d, sizeof(double));
    if (mu == NULL) {
        return -1;
    }
    double *dmu = (double *)calloc(d, sizeof(double));
    if (dmu == NULL) {
        free(mu);
        return -1;
    }
    for (uint32_t i = 0; i < n; i++) {
        const double *z = points + (size_t)i * d;
        double nz2 = vec_norm2(z, d);
        double denom = 1.0 - c * nz2;
        if (denom <= 1e-15) {
            free(mu);
            free(dmu);
            return -1;
        }
        double wi = weights[i] / denom;
        double q = 1.0 + c * nz2;
        wsum += wi;
        for (size_t j = 0; j < d; j++) {
            mu[j] += wi * (2.0 * z[j] / q);
        }
    }
    if (!(wsum > 0.0)) {
        free(mu);
        free(dmu);
        return -1;
    }
    for (size_t j = 0; j < d; j++) {
        mu[j] /= wsum;
    }
    double nmu2 = vec_norm2(mu, d);
    double t = 1.0 - c * nmu2;
    if (t < 1e-15) {
        t = 1e-15;
    }
    double sqt = sqrt(t);
    double denom = 1.0 + sqt;
    double dmu_dot_mu = vec_dot(dout, mu, d);
    double coef = c * dmu_dot_mu / (denom * denom * sqt);
    for (size_t j = 0; j < d; j++) {
        dmu[j] = dout[j] / denom + coef * mu[j];
    }
    if (dpoints != NULL) {
        for (size_t i = 0; i < (size_t)n * d; i++) {
            dpoints[i] = 0.0;
        }
    }
    if (dweights != NULL) {
        for (uint32_t i = 0; i < n; i++) {
            dweights[i] = 0.0;
        }
    }
    double dmu_dot_mu_div_s = vec_dot(dmu, mu, d) / wsum;
    for (uint32_t i = 0; i < n; i++) {
        const double *z = points + (size_t)i * d;
        double nz2 = vec_norm2(z, d);
        double q = 1.0 + c * nz2;
        double gamma = 1.0 / (1.0 - c * nz2);
        double wi = weights[i] * gamma;
        double *dpi = (dpoints != NULL) ? (dpoints + (size_t)i * d) : NULL;
        double dk_dot_z = 0.0;
        for (size_t j = 0; j < d; j++) {
            double dki = wi * dmu[j] / wsum;
            dk_dot_z += dki * z[j];
            if (dpi != NULL) {
                dpi[j] += 2.0 * dki / q;
            }
        }
        double dw = vec_dot(dmu, z, d) * (2.0 / q) / wsum - dmu_dot_mu_div_s;
        if (dweights != NULL) {
            dweights[i] = gamma * dw;
        }
        if (dpi != NULL) {
            double coef_z = -4.0 * c * dk_dot_z / (q * q);
            double coef_g = dw * weights[i] * 2.0 * c / ((1.0 - c * nz2) * (1.0 - c * nz2));
            for (size_t j = 0; j < d; j++) {
                dpi[j] += coef_z * z[j] + coef_g * z[j];
            }
        }
    }
    free(mu);
    free(dmu);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Parameter sets                                                     */
/* ------------------------------------------------------------------ */

static void paramset_free(WuBuBallMoEParams *p)
{
    free(p->prototypes);
    free(p->router_w);
    free(p->router_b);
    free(p->router_bias);
    free(p->router_bias_vel);
    free(p->w1);
    free(p->b1);
    free(p->w2);
    free(p->b2);
    free(p->shared_w1);
    free(p->shared_b1);
    free(p->shared_w2);
    free(p->shared_b2);
    free(p->d_prototypes);
    free(p->d_router_w);
    free(p->d_router_b);
    free(p->d_w1);
    free(p->d_b1);
    free(p->d_w2);
    free(p->d_b2);
    free(p->d_shared_w1);
    free(p->d_shared_b1);
    free(p->d_shared_w2);
    free(p->d_shared_b2);
    free(p->frozen);
    free(p->loads);
    free(p->expert_tokens);
    memset(p, 0, sizeof(*p));
}

static double *alloc_doubles(size_t count)
{
    return (double *)calloc(count ? count : 1u, sizeof(double));
}

static int paramset_alloc(WuBuBallMoEParams *p, uint32_t n_exp, uint32_t n_shared,
                          uint32_t dim, uint32_t hidden)
{
    memset(p, 0, sizeof(*p));
    size_t ne = (size_t)n_exp;
    size_t ns = (size_t)n_shared;
    size_t dd = (size_t)dim;
    size_t hh = (size_t)hidden;

    p->prototypes = alloc_doubles(ne * dd);
    p->router_w = alloc_doubles(ne * dd);
    p->router_b = alloc_doubles(ne);
    p->router_bias = alloc_doubles(ne);
    p->router_bias_vel = alloc_doubles(ne);
    p->w1 = alloc_doubles(ne * hh * dd);
    p->b1 = alloc_doubles(ne * hh);
    p->w2 = alloc_doubles(ne * dd * hh);
    p->b2 = alloc_doubles(ne * dd);
    p->shared_w1 = alloc_doubles(ns * hh * dd);
    p->shared_b1 = alloc_doubles(ns * hh);
    p->shared_w2 = alloc_doubles(ns * dd * hh);
    p->shared_b2 = alloc_doubles(ns * dd);
    p->d_prototypes = alloc_doubles(ne * dd);
    p->d_router_w = alloc_doubles(ne * dd);
    p->d_router_b = alloc_doubles(ne);
    p->d_w1 = alloc_doubles(ne * hh * dd);
    p->d_b1 = alloc_doubles(ne * hh);
    p->d_w2 = alloc_doubles(ne * dd * hh);
    p->d_b2 = alloc_doubles(ne * dd);
    p->d_shared_w1 = alloc_doubles(ns * hh * dd);
    p->d_shared_b1 = alloc_doubles(ns * hh);
    p->d_shared_w2 = alloc_doubles(ns * dd * hh);
    p->d_shared_b2 = alloc_doubles(ns * dd);
    p->frozen = (uint8_t *)calloc(ne ? ne : 1u, sizeof(uint8_t));
    p->loads = (uint64_t *)calloc(ne ? ne : 1u, sizeof(uint64_t));
    p->expert_tokens = (uint64_t *)calloc(ne ? ne : 1u, sizeof(uint64_t));

    if (p->prototypes == NULL || p->router_w == NULL || p->router_b == NULL ||
        p->router_bias == NULL || p->router_bias_vel == NULL ||
        p->w1 == NULL || p->b1 == NULL ||
        p->w2 == NULL || p->b2 == NULL || p->shared_w1 == NULL ||
        p->shared_b1 == NULL || p->shared_w2 == NULL || p->shared_b2 == NULL ||
        p->d_prototypes == NULL || p->d_router_w == NULL || p->d_router_b == NULL ||
        p->d_w1 == NULL || p->d_b1 == NULL || p->d_w2 == NULL ||
        p->d_b2 == NULL || p->d_shared_w1 == NULL || p->d_shared_b1 == NULL ||
        p->d_shared_w2 == NULL || p->d_shared_b2 == NULL ||
        p->frozen == NULL || p->loads == NULL || p->expert_tokens == NULL) {
        paramset_free(p);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Defaults, init, free                                               */
/* ------------------------------------------------------------------ */

void wubu_ball_moe_cfg_default(WuBuBallMoECfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_experts = 8u;
    cfg->n_shared = 1u;
    cfg->dim = 16u;
    cfg->hidden = 32u;
    cfg->top_k = 2u;
    cfg->routing_mode = (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE;
    cfg->curvature = 0.5;
    cfg->temperature = 1.0;
    cfg->z_loss_weight = 0.01;
    cfg->z_loss_clip = 0.0;
    cfg->bias_rate = 0.01;
    cfg->bias_momentum = 0.5;
    cfg->bias_clamp = 10.0;
    cfg->bias_headroom = 0.0;
    cfg->capacity_factor = 1.25;
    cfg->shared_weight = 1.0;
    cfg->router_init_scale = 0.05;
    cfg->expert_init_scale = 0.1;
    cfg->prototype_init_radius = 0.25;
    cfg->split_noise = 0.01;
    cfg->eps = 1e-9;
    cfg->seed = 1234u;
}

static int cfg_validate(const WuBuBallMoECfg *cfg)
{
    if (cfg == NULL) {
        return -1;
    }
    if (cfg->n_experts == 0u || cfg->dim == 0u || cfg->hidden == 0u ||
        cfg->top_k == 0u) {
        return -1;
    }
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) {
        return -1;
    }
    if (!(cfg->temperature > 0.0) || !isfinite(cfg->temperature)) {
        return -1;
    }
    if (!(cfg->capacity_factor > 0.0) || !isfinite(cfg->capacity_factor)) {
        return -1;
    }
    if (!(cfg->eps > 0.0) || !isfinite(cfg->eps)) {
        return -1;
    }
    if (cfg->prototype_init_radius < 0.0 ||
        sqrt(cfg->curvature) * cfg->prototype_init_radius >= 0.999) {
        return -1;
    }
    if (cfg->bias_rate < 0.0 || cfg->bias_clamp < 0.0 ||
        cfg->bias_momentum < 0.0 || cfg->bias_momentum >= 1.0 ||
        cfg->z_loss_weight < 0.0 || cfg->shared_weight < 0.0) {
        return -1;
    }
    return 0;
}

static void init_params(WuBuBallMoE *m)
{
    const WuBuBallMoECfg *cfg = &m->cfg;
    uint64_t state = cfg->seed ? cfg->seed : 1u;
    size_t ne = (size_t)m->n_experts;
    size_t ns = (size_t)m->n_shared;
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;

    for (size_t e = 0; e < ne; e++) {
        double *proto = m->p.prototypes + e * dd;
        double n2 = 0.0;
        for (size_t j = 0; j < dd; j++) {
            proto[j] = rng_gauss(&state);
            n2 += proto[j] * proto[j];
        }
        double n = sqrt(n2);
        if (n < cfg->eps) {
            proto[0] = 1.0;
            n = 1.0;
        }
        for (size_t j = 0; j < dd; j++) {
            proto[j] *= cfg->prototype_init_radius / n;
        }
        double *rw = m->p.router_w + e * dd;
        for (size_t j = 0; j < dd; j++) {
            rw[j] = cfg->router_init_scale * rng_gauss(&state);
        }
        m->p.router_b[e] = 0.0;
        m->p.router_bias[e] = 0.0;
        m->p.router_bias_vel[e] = 0.0;
        double *w1 = m->p.w1 + e * hh * dd;
        for (size_t i = 0; i < hh * dd; i++) {
            w1[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)dd);
        }
        for (size_t i = 0; i < hh; i++) {
            m->p.b1[e * hh + i] = 0.0;
        }
        double *w2 = m->p.w2 + e * dd * hh;
        for (size_t i = 0; i < dd * hh; i++) {
            w2[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)hh);
        }
        for (size_t i = 0; i < dd; i++) {
            m->p.b2[e * dd + i] = 0.0;
        }
        m->p.frozen[e] = 0u;
    }
    for (size_t s = 0; s < ns; s++) {
        double *w1 = m->p.shared_w1 + s * hh * dd;
        for (size_t i = 0; i < hh * dd; i++) {
            w1[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)dd);
        }
        for (size_t i = 0; i < hh; i++) {
            m->p.shared_b1[s * hh + i] = 0.0;
        }
        double *w2 = m->p.shared_w2 + s * dd * hh;
        for (size_t i = 0; i < dd * hh; i++) {
            w2[i] = cfg->expert_init_scale * rng_gauss(&state) / sqrt((double)hh);
        }
        for (size_t i = 0; i < dd; i++) {
            m->p.shared_b2[s * dd + i] = 0.0;
        }
    }
}

int wubu_ball_moe_init(WuBuBallMoE *m, const WuBuBallMoECfg *cfg)
{
    if (m == NULL || cfg_validate(cfg) != 0) {
        return -1;
    }
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->n_experts = cfg->n_experts;
    m->n_shared = cfg->n_shared;
    m->dim = cfg->dim;
    m->hidden = cfg->hidden;
    m->top_k = (cfg->top_k > cfg->n_experts) ? cfg->n_experts : cfg->top_k;
    m->temperature = cfg->temperature;
    m->d_temperature = 0.0;

    if (paramset_alloc(&m->p, m->n_experts, m->n_shared, m->dim, m->hidden) != 0) {
        return -1;
    }
    init_params(m);
    memset(&m->stats, 0, sizeof(m->stats));
    return 0;
}

void wubu_ball_moe_free(WuBuBallMoE *m)
{
    if (m == NULL) {
        return;
    }
    paramset_free(&m->p);
    memset(m, 0, sizeof(*m));
}

static void zero_doubles(double *p, size_t n)
{
    if (p != NULL) {
        memset(p, 0, n * sizeof(double));
    }
}

void wubu_ball_moe_zero_grad(WuBuBallMoE *m)
{
    if (m == NULL) {
        return;
    }
    size_t ne = (size_t)m->n_experts;
    size_t ns = (size_t)m->n_shared;
    size_t dd = (size_t)m->dim;
    size_t hh = (size_t)m->hidden;
    zero_doubles(m->p.d_prototypes, ne * dd);
    zero_doubles(m->p.d_router_w, ne * dd);
    zero_doubles(m->p.d_router_b, ne);
    zero_doubles(m->p.d_w1, ne * hh * dd);
    zero_doubles(m->p.d_b1, ne * hh);
    zero_doubles(m->p.d_w2, ne * dd * hh);
    zero_doubles(m->p.d_b2, ne * dd);
    zero_doubles(m->p.d_shared_w1, ns * hh * dd);
    zero_doubles(m->p.d_shared_b1, ns * hh);
    zero_doubles(m->p.d_shared_w2, ns * dd * hh);
    zero_doubles(m->p.d_shared_b2, ns * dd);
    m->d_temperature = 0.0;
}

void wubu_ball_moe_reset_loads(WuBuBallMoE *m)
{
    if (m == NULL) {
        return;
    }
    memset(m->p.loads, 0, (size_t)m->n_experts * sizeof(uint64_t));
    memset(m->p.expert_tokens, 0, (size_t)m->n_experts * sizeof(uint64_t));
    memset(&m->stats, 0, sizeof(m->stats));
}

uint64_t wubu_ball_moe_param_count(const WuBuBallMoE *m)
{
    if (m == NULL) {
        return 0u;
    }
    uint64_t ne = m->n_experts;
    uint64_t ns = m->n_shared;
    uint64_t dd = m->dim;
    uint64_t hh = m->hidden;
    return ne * dd + ne * dd + 2u * ne +
           ne * hh * dd + ne * hh + ne * dd * hh + ne * dd +
           ns * hh * dd + ns * hh + ns * dd * hh + ns * dd;
}

/* ------------------------------------------------------------------ */
/* Expert MLP forward / backward                                      */
/* ------------------------------------------------------------------ */

static double gelu_forward(double x)
{
    return 0.5 * x * (1.0 + erf(x * kWuBuMoESqrtHalf));
}

static double gelu_backward(double x)
{
    double t = x * kWuBuMoESqrtHalf;
    return 0.5 * (1.0 + erf(t)) + x * exp(-t * t) * kWuBuMoEInvSqrtTwoPi;
}

static void expert_forward(const double *w1, const double *b1,
                           const double *w2, const double *b2,
                           uint32_t hidden, uint32_t dim, const double *u,
                           double *preact, double *h, double *y, double *z,
                           double c)
{
    for (uint32_t a = 0; a < hidden; a++) {
        double s = b1[a];
        const double *row = w1 + (size_t)a * dim;
        for (uint32_t j = 0; j < dim; j++) {
            s += row[j] * u[j];
        }
        preact[a] = s;
        h[a] = gelu_forward(s);
    }
    for (uint32_t k = 0; k < dim; k++) {
        double s = b2[k];
        const double *row = w2 + (size_t)k * hidden;
        for (uint32_t a = 0; a < hidden; a++) {
            s += row[a] * h[a];
        }
        y[k] = s;
    }
    wubu_ball_moe_exp_zero(c, y, z, dim);
}

static void expert_backward(uint32_t hidden, uint32_t dim,
                            const double *w1, const double *w2,
                            const double *u, const double *preact, const double *h,
                            const double *y, const double *dz, double c, bool frozen,
                            double *dw1, double *db1, double *dw2, double *db2,
                            double *du)
{
    double *dy = (double *)calloc(dim, sizeof(double));
    if (dy == NULL) {
        return;
    }
    wubu_ball_moe_exp_zero_backward(c, y, dz, dy, dim);
    for (uint32_t k = 0; k < dim; k++) {
        double g = dy[k];
        if (!frozen) {
            db2[k] += g;
            double *row2 = dw2 + (size_t)k * hidden;
            for (uint32_t a = 0; a < hidden; a++) {
                row2[a] += g * h[a];
            }
        }
        const double *row2w = w2 + (size_t)k * hidden;
        for (uint32_t a = 0; a < hidden; a++) {
            double dh = g * row2w[a];
            double dp = dh * gelu_backward(preact[a]);
            if (!frozen) {
                db1[a] += dp;
                double *row1 = dw1 + (size_t)a * dim;
                for (uint32_t j = 0; j < dim; j++) {
                    row1[j] += dp * u[j];
                }
            }
            const double *row1w = w1 + (size_t)a * dim;
            for (uint32_t j = 0; j < dim; j++) {
                du[j] += dp * row1w[j];
            }
        }
    }
    free(dy);
}

/* ------------------------------------------------------------------ */
/* Cache                                                              */
/* ------------------------------------------------------------------ */

struct WuBuBallMoECache {
    size_t   T;
    uint32_t n_experts;
    uint32_t n_shared;
    uint32_t dim;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t routing_mode;
    double   c;
    double   temperature;
    double   z_weight;
    double   z_clip;

    double  *x_in;          /* [T * dim] caller input snapshot */
    double  *u;             /* [T * dim] */
    double  *raw_logits;    /* [T * n_experts] */
    uint8_t *sel;           /* [T * n_experts] */
    double  *gate;          /* [T * n_experts] */
    size_t  *comp_offset;   /* [T + 1] */
    size_t   n_comp;
    int32_t *comp_expert;   /* [n_comp] >=0 routed, -1 shared */
    int32_t *comp_shared;   /* [n_comp] shared index when expert<0 */
    double  *comp_weight;   /* [n_comp] */
    double  *comp_z;        /* [n_comp * dim] */
    double  *comp_y;        /* [n_comp * dim] */
    double  *comp_preact;   /* [n_comp * hidden] */
    double  *comp_h;        /* [n_comp * hidden] */
    double  *z_t;           /* [T] */
    uint8_t *z_active;      /* [T] */
};

void wubu_ball_moe_forward_cache_free(WuBuBallMoECache *cache)
{
    if (cache == NULL) {
        return;
    }
    free(cache->x_in);
    free(cache->u);
    free(cache->raw_logits);
    free(cache->sel);
    free(cache->gate);
    free(cache->comp_offset);
    free(cache->comp_expert);
    free(cache->comp_shared);
    free(cache->comp_weight);
    free(cache->comp_z);
    free(cache->comp_y);
    free(cache->comp_preact);
    free(cache->comp_h);
    free(cache->z_t);
    free(cache->z_active);
    free(cache);
}

uint64_t wubu_ball_moe_cache_routed_count(const WuBuBallMoECache *cache)
{
    if (cache == NULL) {
        return 0u;
    }
    uint64_t n = 0u;
    for (size_t t = 0; t < cache->T; t++) {
        for (uint32_t e = 0; e < cache->n_experts; e++) {
            n += cache->sel[t * cache->n_experts + e] ? 1u : 0u;
        }
    }
    return n;
}

/* ------------------------------------------------------------------ */
/* Routing helpers                                                    */
/* ------------------------------------------------------------------ */

static void select_topk_scores(const double *scores, uint32_t n, uint32_t k,
                               uint32_t *out_idx)
{
    uint8_t *used = (uint8_t *)calloc(n ? n : 1u, sizeof(uint8_t));
    if (used == NULL) {
        for (uint32_t s = 0; s < k; s++) {
            out_idx[s] = 0u;
        }
        return;
    }
    for (uint32_t s = 0; s < k; s++) {
        uint32_t best = 0u;
        int found = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (used[i]) {
                continue;
            }
            if (!found || scores[i] > scores[best]) {
                best = i;
                found = 1;
            }
        }
        out_idx[s] = best;
        used[best] = 1u;
    }
    free(used);
}

double wubu_ball_moe_load_cv(const uint64_t *loads, size_t n)
{
    if (loads == NULL || n == 0u) {
        return 0.0;
    }
    double mean = 0.0;
    for (size_t i = 0; i < n; i++) {
        mean += (double)loads[i];
    }
    mean /= (double)n;
    if (!(mean > 0.0)) {
        return 0.0;
    }
    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)loads[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    return sqrt(var) / mean;
}

double wubu_ball_moe_maxvio(const uint64_t *loads, size_t n)
{
    if (loads == NULL || n == 0u) {
        return 0.0;
    }
    double mean = 0.0;
    uint64_t maxv = 0u;
    for (size_t i = 0; i < n; i++) {
        mean += (double)loads[i];
        if (loads[i] > maxv) {
            maxv = loads[i];
        }
    }
    mean /= (double)n;
    if (!(mean > 0.0)) {
        return 0.0;
    }
    return (double)maxv / mean;
}

static double logsumexp(const double *v, uint32_t n)
{
    double mx = v[0];
    for (uint32_t i = 1; i < n; i++) {
        if (v[i] > mx) {
            mx = v[i];
        }
    }
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        s += exp(v[i] - mx);
    }
    return mx + log(s);
}

/* ------------------------------------------------------------------ */
/* Forward                                                            */
/* ------------------------------------------------------------------ */

static int cache_alloc(WuBuBallMoECache *cache, size_t T)
{
    size_t ne = (size_t)cache->n_experts;
    size_t dd = (size_t)cache->dim;
    size_t hh = (size_t)cache->hidden;
    cache->x_in = alloc_doubles(T * dd);
    cache->u = alloc_doubles(T * dd);
    cache->raw_logits = alloc_doubles(T * ne);
    size_t nsel = T * ne;
    cache->sel = (uint8_t *)calloc(nsel ? nsel : 1u, sizeof(uint8_t));
    cache->gate = alloc_doubles(T * ne);
    cache->comp_offset = (size_t *)calloc(T + 1u, sizeof(size_t));
    cache->z_t = alloc_doubles(T);
    cache->z_active = (uint8_t *)calloc(T ? T : 1u, sizeof(uint8_t));
    if (cache->x_in == NULL || cache->u == NULL ||
        cache->raw_logits == NULL || cache->sel == NULL ||
        cache->gate == NULL || cache->comp_offset == NULL ||
        cache->z_t == NULL || cache->z_active == NULL) {
        return -1;
    }
    (void)hh;
    return 0;
}

int wubu_ball_moe_forward(WuBuBallMoE *m, const double *x, size_t T,
                          double *out, WuBuBallMoECache **out_cache)
{
    if (m == NULL || x == NULL || out == NULL || T == 0u) {
        return -1;
    }
    if (m->p.prototypes == NULL || m->n_experts == 0u) {
        return -1;
    }

    const uint32_t ne = m->n_experts;
    const uint32_t ns = m->n_shared;
    const uint32_t dd = m->dim;
    const uint32_t hh = m->hidden;
    const uint32_t tk = m->top_k;
    const double c = m->cfg.curvature;
    const double temp = m->temperature;
    uint64_t *loads = m->p.loads;
    memset(loads, 0, (size_t)ne * sizeof(uint64_t));
    memset(&m->stats, 0, sizeof(m->stats));

    WuBuBallMoECache *cache = (WuBuBallMoECache *)calloc(1u, sizeof(*cache));
    if (cache == NULL) {
        return -1;
    }
    cache->T = T;
    cache->n_experts = ne;
    cache->n_shared = ns;
    cache->dim = dd;
    cache->hidden = hh;
    cache->top_k = tk;
    cache->routing_mode = m->cfg.routing_mode;
    cache->c = c;
    cache->temperature = temp;
    cache->z_weight = m->cfg.z_loss_weight;
    cache->z_clip = m->cfg.z_loss_clip;
    if (cache_alloc(cache, T) != 0) {
        wubu_ball_moe_forward_cache_free(cache);
        return -1;
    }

    memcpy(cache->x_in, x, T * dd * sizeof(double));
    double *sel_scores = (double *)calloc((size_t)ne, sizeof(double));
    uint32_t *top_idx = (uint32_t *)calloc((size_t)tk, sizeof(uint32_t));
    double *tmp_gate = (double *)calloc((size_t)ne, sizeof(double));
    if (sel_scores == NULL || top_idx == NULL || tmp_gate == NULL) {
        free(sel_scores);
        free(top_idx);
        free(tmp_gate);
        wubu_ball_moe_forward_cache_free(cache);
        return -1;
    }

    double geo_sum = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double *xt = x + t * dd;
        double *ut = cache->u + t * dd;
        if (wubu_ball_moe_log_zero(c, xt, ut, dd) != 0) {
            free(sel_scores);
            free(top_idx);
            free(tmp_gate);
            wubu_ball_moe_forward_cache_free(cache);
            return -1;
        }
        double nearest = NAN;
        for (uint32_t e = 0; e < ne; e++) {
            const double *proto = m->p.prototypes + (size_t)e * dd;
            const double *rw = m->p.router_w + (size_t)e * dd;
            double dist = wubu_ball_moe_dist(c, xt, proto, dd);
            if (!isfinite(dist)) {
                free(sel_scores);
                free(top_idx);
                free(tmp_gate);
                wubu_ball_moe_forward_cache_free(cache);
                return -1;
            }
            if (e == 0u || dist < nearest) {
                nearest = dist;
            }
            double raw = -dist / temp + vec_dot(rw, ut, dd) + m->p.router_b[e];
            cache->raw_logits[t * ne + e] = raw;
            sel_scores[e] = raw + m->p.router_bias[e];
        }
        geo_sum += nearest;

        uint32_t selected_n = 0u;
        uint32_t chosen[64];
        uint32_t *chosen_ptr = chosen;
        uint32_t *chosen_dyn = NULL;
        if (tk > 64u) {
            chosen_dyn = (uint32_t *)calloc(tk, sizeof(uint32_t));
            if (chosen_dyn == NULL) {
                free(sel_scores);
                free(top_idx);
                free(tmp_gate);
                wubu_ball_moe_forward_cache_free(cache);
                return -1;
            }
            chosen_ptr = chosen_dyn;
        }

        if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_EXPERT_CHOICE) {
            /* handled in the expert-choice pass below */
        } else {
            select_topk_scores(sel_scores, ne, tk, top_idx);
            uint32_t cap = 1u;
            if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE) {
                double capf = m->cfg.capacity_factor * (double)T * (double)tk / (double)ne;
                cap = (uint32_t)ceil(capf);
                if (cap < 1u) {
                    cap = 1u;
                }
            }
            int overflow = 0;
            uint32_t dropped = 0u;
            for (uint32_t s = 0; s < tk; s++) {
                uint32_t e = top_idx[s];
                if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE &&
                    loads[e] >= (uint64_t)cap) {
                    overflow = 1;
                    dropped++;
                    continue;
                }
                chosen_ptr[selected_n++] = e;
            }
            if (overflow) {
                m->stats.overflow_tokens++;
                m->stats.dropped_tokens += dropped;
            }
            if (selected_n == 0u && ns == 0u &&
                cache->routing_mode == (uint32_t)WUBU_BALL_MOE_TOKEN_CHOICE) {
                /* Strict capacity enforcement: a token whose selected experts
                 * are all full is genuinely dropped (no routed expert). */
            } else if (selected_n == 0u && ns == 0u) {
                chosen_ptr[selected_n++] = top_idx[0];
                m->stats.fallback_tokens++;
            }
            /* Gates: softmax over the raw logits of accepted experts. */
            double mx = -INFINITY;
            for (uint32_t s = 0; s < selected_n; s++) {
                double r = cache->raw_logits[t * ne + chosen_ptr[s]];
                if (r > mx) {
                    mx = r;
                }
            }
            double sum = 0.0;
            for (uint32_t s = 0; s < selected_n; s++) {
                double ex = exp(cache->raw_logits[t * ne + chosen_ptr[s]] - mx);
                tmp_gate[s] = ex;
                sum += ex;
            }
            for (uint32_t s = 0; s < selected_n; s++) {
                uint32_t e = chosen_ptr[s];
                double g = (sum > 0.0) ? (tmp_gate[s] / sum) : (1.0 / (double)selected_n);
                cache->sel[t * ne + e] = 1u;
                cache->gate[t * ne + e] = g;
                loads[e]++;
                m->stats.total_assignments++;
            }
        }
        free(chosen_dyn);
    }

    if (cache->routing_mode == (uint32_t)WUBU_BALL_MOE_EXPERT_CHOICE) {
        double capf = m->cfg.capacity_factor * (double)T * (double)tk / (double)ne;
        uint32_t cap = (uint32_t)ceil(capf);
        if (cap < 1u) {
            cap = 1u;
        }
        if (cap > (uint32_t)T) {
            cap = (uint32_t)T;
        }
        uint8_t *taken = (uint8_t *)calloc(T, sizeof(uint8_t));
        if (taken == NULL) {
            free(sel_scores);
            free(top_idx);
            free(tmp_gate);
            wubu_ball_moe_forward_cache_free(cache);
            return -1;
        }
        for (uint32_t e = 0; e < ne; e++) {
            for (uint32_t slot = 0; slot < cap; slot++) {
                size_t best = 0u;
                int found = 0;
                for (size_t t = 0; t < T; t++) {
                    if (taken[t]) {
                        continue;
                    }
                    double sc = cache->raw_logits[t * ne + e] + m->p.router_bias[e];
                    double best_sc = found ? (cache->raw_logits[best * ne + e] + m->p.router_bias[e]) : 0.0;
                    if (!found || sc > best_sc) {
                        best = t;
                        found = 1;
                    }
                }
                if (!found) {
                    break;
                }
                taken[best] = 1u;
                cache->sel[best * ne + e] = 1u;
                loads[e]++;
                m->stats.total_assignments++;
            }
        }
        free(taken);
        /* Per-token gate weights over experts that chose this token. */
        for (size_t t = 0; t < T; t++) {
            uint32_t cnt = 0u;
            double mx = -INFINITY;
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    cnt++;
                    double r = cache->raw_logits[t * ne + e];
                    if (r > mx) {
                        mx = r;
                    }
                }
            }
            if (cnt == 0u) {
                if (ns == 0u) {
                    uint32_t best = 0u;
                    double best_sc = -INFINITY;
                    for (uint32_t e = 0; e < ne; e++) {
                        double sc = cache->raw_logits[t * ne + e] + m->p.router_bias[e];
                        if (sc > best_sc) {
                            best_sc = sc;
                            best = e;
                        }
                    }
                    cache->sel[t * ne + best] = 1u;
                    cache->gate[t * ne + best] = 1.0;
                    loads[best]++;
                    m->stats.total_assignments++;
                    m->stats.fallback_tokens++;
                } else {
                    m->stats.overflow_tokens++;
                }
                continue;
            }
            double sum = 0.0;
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    double ex = exp(cache->raw_logits[t * ne + e] - mx);
                    tmp_gate[e] = ex;
                    sum += ex;
                }
            }
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    cache->gate[t * ne + e] = tmp_gate[e] / sum;
                }
            }
        }
    }

    /* Prefix-sum component counts and fill all components. */
    for (size_t t = 0; t < T; t++) {
        size_t cnt = ns;
        for (uint32_t e = 0; e < ne; e++) {
            cnt += cache->sel[t * ne + e] ? 1u : 0u;
        }
        cache->comp_offset[t + 1] = cache->comp_offset[t] + cnt;
    }
    cache->n_comp = cache->comp_offset[T];
    size_t ncomp_total = cache->n_comp;
    if (ncomp_total > 0u) {
        cache->comp_expert = (int32_t *)calloc(ncomp_total, sizeof(int32_t));
        cache->comp_shared = (int32_t *)calloc(ncomp_total, sizeof(int32_t));
        cache->comp_weight = alloc_doubles(ncomp_total);
        cache->comp_z = alloc_doubles(ncomp_total * dd);
        cache->comp_y = alloc_doubles(ncomp_total * dd);
        cache->comp_preact = alloc_doubles(ncomp_total * hh);
        cache->comp_h = alloc_doubles(ncomp_total * hh);
        if (cache->comp_expert == NULL || cache->comp_shared == NULL ||
            cache->comp_weight == NULL || cache->comp_z == NULL ||
            cache->comp_y == NULL || cache->comp_preact == NULL ||
            cache->comp_h == NULL) {
            free(sel_scores);
            free(top_idx);
            free(tmp_gate);
            wubu_ball_moe_forward_cache_free(cache);
            return -1;
        }
    }

    double gate_ent_sum = 0.0;
    uint64_t gate_ent_n = 0u;
    for (size_t t = 0; t < T; t++) {
        size_t c0 = cache->comp_offset[t];
        size_t j = 0u;
        const double *ut = cache->u + t * dd;
        for (uint32_t e = 0; e < ne; e++) {
            if (!cache->sel[t * ne + e]) {
                continue;
            }
            size_t ci = c0 + j;
            cache->comp_expert[ci] = (int32_t)e;
            cache->comp_shared[ci] = -1;
            cache->comp_weight[ci] = cache->gate[t * ne + e];
            const double *w1 = m->p.w1 + (size_t)e * hh * dd;
            const double *b1 = m->p.b1 + (size_t)e * hh;
            const double *w2 = m->p.w2 + (size_t)e * dd * hh;
            const double *b2 = m->p.b2 + (size_t)e * dd;
            expert_forward(w1, b1, w2, b2, hh, dd, ut,
                           cache->comp_preact + ci * hh,
                           cache->comp_h + ci * hh,
                           cache->comp_y + ci * dd,
                           cache->comp_z + ci * dd, c);
            j++;
        }
        for (uint32_t s = 0; s < ns; s++) {
            size_t ci = c0 + j;
            cache->comp_expert[ci] = -1;
            cache->comp_shared[ci] = (int32_t)s;
            cache->comp_weight[ci] = m->cfg.shared_weight;
            const double *w1 = m->p.shared_w1 + (size_t)s * hh * dd;
            const double *b1 = m->p.shared_b1 + (size_t)s * hh;
            const double *w2 = m->p.shared_w2 + (size_t)s * dd * hh;
            const double *b2 = m->p.shared_b2 + (size_t)s * dd;
            expert_forward(w1, b1, w2, b2, hh, dd, ut,
                           cache->comp_preact + ci * hh,
                           cache->comp_h + ci * hh,
                           cache->comp_y + ci * dd,
                           cache->comp_z + ci * dd, c);
            j++;
        }
        size_t ncomp = cache->comp_offset[t + 1] - c0;
        if (ncomp == 0u) {
            memset(out + t * dd, 0, (size_t)dd * sizeof(double));
            continue;
        }
        if (wubu_ball_moe_einstein_midpoint(c, cache->comp_z + c0 * dd,
                                            cache->comp_weight + c0,
                                            (uint32_t)ncomp, out + t * dd, dd) != 0) {
            free(sel_scores);
            free(top_idx);
            free(tmp_gate);
            wubu_ball_moe_forward_cache_free(cache);
            return -1;
        }

        uint32_t routed_sel = 0u;
        for (uint32_t e = 0; e < ne; e++) {
            routed_sel += cache->sel[t * ne + e] ? 1u : 0u;
        }
        if (routed_sel >= 2u) {
            double h = 0.0;
            for (uint32_t e = 0; e < ne; e++) {
                if (cache->sel[t * ne + e]) {
                    double g = cache->gate[t * ne + e];
                    if (g > 0.0) {
                        h -= g * log(g);
                    }
                }
            }
            gate_ent_sum += h / log((double)routed_sel);
            gate_ent_n++;
        }
    }

    /* Router telemetry and z-loss. */
    double z_sum = 0.0;
    double ent_sum = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double *rl = cache->raw_logits + t * ne;
        double zt = logsumexp(rl, ne);
        cache->z_t[t] = zt;
        cache->z_active[t] = 1u;
        if (cache->z_clip > 0.0 && zt > cache->z_clip) {
            zt = cache->z_clip;
            cache->z_active[t] = 0u;
        }
        z_sum += zt * zt;
        double mx = rl[0];
        for (uint32_t e = 1; e < ne; e++) {
            if (rl[e] > mx) {
                mx = rl[e];
            }
        }
        double Z = 0.0;
        for (uint32_t e = 0; e < ne; e++) {
            Z += exp(rl[e] - mx);
        }
        double H = 0.0;
        for (uint32_t e = 0; e < ne; e++) {
            double p = exp(rl[e] - mx) / Z;
            if (p > 0.0) {
                H -= p * log(p);
            }
        }
        ent_sum += H;
    }
    double mean_ent = ent_sum / (double)T;
    m->stats.z_loss = m->cfg.z_loss_weight * z_sum / (double)T;
    m->z_loss = m->stats.z_loss;
    m->stats.tokens = (uint64_t)T;
    m->stats.router_entropy_raw = mean_ent;
    m->stats.effective_experts = exp(mean_ent);
    m->stats.router_entropy = (ne > 1u) ? (mean_ent / log((double)ne)) : 0.0;
    m->stats.gate_entropy = (gate_ent_n > 0u) ? (gate_ent_sum / (double)gate_ent_n) : 0.0;
    m->stats.load_cv = wubu_ball_moe_load_cv(loads, ne);
    m->stats.maxvio = wubu_ball_moe_maxvio(loads, ne);
    m->stats.mean_geodesic_distance = geo_sum / (double)T;
    uint64_t dead = 0u;
    for (uint32_t e = 0; e < ne; e++) {
        if (loads[e] == 0u) {
            dead++;
        }
        m->p.expert_tokens[e] += loads[e];
    }
    m->stats.dead_expert_frac = (double)dead / (double)ne;
    m->stats.active_experts = (uint64_t)ne - dead;

    free(sel_scores);
    free(top_idx);
    free(tmp_gate);
    if (out_cache != NULL) {
        *out_cache = cache;
    } else {
        wubu_ball_moe_forward_cache_free(cache);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Backward                                                           */
/* ------------------------------------------------------------------ */

int wubu_ball_moe_backward(WuBuBallMoE *m, const WuBuBallMoECache *cache,
                           const double *d_out, double *dx)
{
    if (m == NULL || cache == NULL || d_out == NULL || dx == NULL) {
        return -1;
    }
    if (cache->n_experts != m->n_experts || cache->n_shared != m->n_shared ||
        cache->dim != m->dim || cache->hidden != m->hidden) {
        return -1;
    }
    const size_t T = cache->T;
    const uint32_t ne = cache->n_experts;
    const uint32_t ns = cache->n_shared;
    const uint32_t dd = cache->dim;
    const uint32_t hh = cache->hidden;
    const double c = cache->c;
    const double temp = cache->temperature;

    memset(dx, 0, T * dd * sizeof(double));

    double *du = alloc_doubles(T * dd);
    double *tmp_dx = alloc_doubles(dd);
    double *dpoints = alloc_doubles((size_t)(ne + ns) * dd);
    double *dweights = alloc_doubles(ne + ns);
    double *dgate = alloc_doubles(ne);
    double *rgrad = alloc_doubles(ne);
    double *p_all = alloc_doubles(ne);
    double *proto_gy = alloc_doubles(dd);
    double *proto_gx = alloc_doubles(dd);
    if (du == NULL || tmp_dx == NULL || dpoints == NULL || dweights == NULL ||
        dgate == NULL || rgrad == NULL || p_all == NULL ||
        proto_gy == NULL || proto_gx == NULL) {
        free(du);
        free(tmp_dx);
        free(dpoints);
        free(dweights);
        free(dgate);
        free(rgrad);
        free(p_all);
        free(proto_gy);
        free(proto_gx);
        return -1;
    }

    for (size_t t = 0; t < T; t++) {
        const double *xt = cache->x_in + t * dd;
        size_t c0 = cache->comp_offset[t];
        size_t c1 = cache->comp_offset[t + 1];
        uint32_t ncomp = (uint32_t)(c1 - c0);
        if (ncomp == 0u) {
            continue;
        }
        if (wubu_ball_moe_einstein_midpoint_backward(
                c, cache->comp_z + c0 * dd, cache->comp_weight + c0,
                ncomp, d_out + t * dd, dpoints, dweights, dd) != 0) {
            free(du);
            free(tmp_dx);
            free(dpoints);
            free(dweights);
            free(dgate);
            free(rgrad);
            free(p_all);
            free(proto_gy);
            free(proto_gx);
            return -1;
        }
        memset(dgate, 0, (size_t)ne * sizeof(double));
        double *du_t = du + t * dd;

        for (uint32_t j = 0; j < ncomp; j++) {
            size_t ci = c0 + j;
            int32_t e = cache->comp_expert[ci];
            int32_t s = cache->comp_shared[ci];
            if (e >= 0) {
                uint32_t eu = (uint32_t)e;
                dgate[eu] += dweights[j];
                bool frozen = m->p.frozen[eu] != 0u;
                const double *w1 = m->p.w1 + (size_t)eu * hh * dd;
                const double *w2 = m->p.w2 + (size_t)eu * dd * hh;
                double *dw1 = m->p.d_w1 + (size_t)eu * hh * dd;
                double *db1 = m->p.d_b1 + (size_t)eu * hh;
                double *dw2 = m->p.d_w2 + (size_t)eu * dd * hh;
                double *db2 = m->p.d_b2 + (size_t)eu * dd;
                expert_backward(hh, dd, w1, w2, cache->u + t * dd,
                                cache->comp_preact + ci * hh,
                                cache->comp_h + ci * hh,
                                cache->comp_y + ci * dd,
                                dpoints + j * dd, c, frozen,
                                dw1, db1, dw2, db2, du_t);
            } else if (s >= 0) {
                uint32_t su = (uint32_t)s;
                const double *w1 = m->p.shared_w1 + (size_t)su * hh * dd;
                const double *w2 = m->p.shared_w2 + (size_t)su * dd * hh;
                double *dw1 = m->p.d_shared_w1 + (size_t)su * hh * dd;
                double *db1 = m->p.d_shared_b1 + (size_t)su * hh;
                double *dw2 = m->p.d_shared_w2 + (size_t)su * dd * hh;
                double *db2 = m->p.d_shared_b2 + (size_t)su * dd;
                expert_backward(hh, dd, w1, w2, cache->u + t * dd,
                                cache->comp_preact + ci * hh,
                                cache->comp_h + ci * hh,
                                cache->comp_y + ci * dd,
                                dpoints + j * dd, c, false,
                                dw1, db1, dw2, db2, du_t);
            }
        }

        /* Router gate softmax backward. */
        double g_dot_dg = 0.0;
        for (uint32_t e = 0; e < ne; e++) {
            if (cache->sel[t * ne + e]) {
                g_dot_dg += cache->gate[t * ne + e] * dgate[e];
            }
        }
        for (uint32_t e = 0; e < ne; e++) {
            if (cache->sel[t * ne + e]) {
                double g = cache->gate[t * ne + e];
                rgrad[e] = g * (dgate[e] - g_dot_dg);
            } else {
                rgrad[e] = 0.0;
            }
        }

        /* Router z-loss backward over all experts. */
        if (cache->z_active[t] && cache->z_weight > 0.0) {
            const double *rl = cache->raw_logits + t * ne;
            double Z = 0.0;
            for (uint32_t e = 0; e < ne; e++) {
                Z += exp(rl[e] - cache->z_t[t]);
            }
            double zt = cache->z_t[t];
            double coef = 2.0 * cache->z_weight * zt / (double)T;
            for (uint32_t e = 0; e < ne; e++) {
                p_all[e] = exp(rl[e] - zt) / Z;
                rgrad[e] += coef * p_all[e];
            }
        }

        const double *ut = cache->u + t * dd;
        for (uint32_t e = 0; e < ne; e++) {
            double rg = rgrad[e];
            const double *proto = m->p.prototypes + (size_t)e * dd;
            const double *rw = m->p.router_w + (size_t)e * dd;
            double *dproto = m->p.d_prototypes + (size_t)e * dd;
            double *drw = m->p.d_router_w + (size_t)e * dd;

            double dist = 0.0;
            if (rg != 0.0) {
                dist = wubu_ball_moe_dist(c, xt, proto, dd);
                m->d_temperature += rg * dist / (temp * temp);
                for (uint32_t j = 0; j < dd; j++) {
                    drw[j] += rg * ut[j];
                    du_t[j] += rg * rw[j];
                }
                m->p.d_router_b[e] += rg;
                wubu_ball_moe_dist_grad_y(c, xt, proto, proto_gy, dd);
                double coef = -rg / temp;
                for (uint32_t j = 0; j < dd; j++) {
                    dproto[j] += coef * proto_gy[j];
                }
                wubu_ball_moe_dist_grad_x(c, xt, proto, proto_gx, dd);
                for (uint32_t j = 0; j < dd; j++) {
                    dx[t * dd + j] += coef * proto_gx[j];
                }
            }
        }

        /* Input gradient through the log0 tangent map. */
        wubu_ball_moe_log_zero_backward(c, xt, du_t, tmp_dx, dd);
        for (uint32_t j = 0; j < dd; j++) {
            dx[t * dd + j] += tmp_dx[j];
        }
    }

    free(du);
    free(tmp_dx);
    free(dpoints);
    free(dweights);
    free(dgate);
    free(rgrad);
    free(p_all);
    free(proto_gy);
    free(proto_gx);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Loss helper (matches backward exactly)                             */
/* ------------------------------------------------------------------ */

double wubu_ball_moe_loss(WuBuBallMoE *m, const double *x, const double *target,
                          size_t T)
{
    if (m == NULL || x == NULL || target == NULL || T == 0u) {
        return NAN;
    }
    size_t dd = m->dim;
    double *out = alloc_doubles(T * dd);
    if (out == NULL) {
        return NAN;
    }
    WuBuBallMoECache *cache = NULL;
    if (wubu_ball_moe_forward(m, x, T, out, &cache) != 0) {
        free(out);
        return NAN;
    }
    double mse = 0.0;
    for (size_t i = 0; i < T * dd; i++) {
        double diff = out[i] - target[i];
        mse += diff * diff;
    }
    mse *= 0.5 / ((double)T * (double)dd);
    double total = mse + m->stats.z_loss;
    wubu_ball_moe_forward_cache_free(cache);
    free(out);
    return total;
}

/* ------------------------------------------------------------------ */
/* Load balancing / telemetry                                         */
/* ------------------------------------------------------------------ */

int wubu_ball_moe_update_router_bias(WuBuBallMoE *m)
{
    if (m == NULL || m->n_experts == 0u) {
        return -1;
    }
    if (!(m->cfg.bias_rate > 0.0)) {
        return 0;
    }
    uint64_t total = m->stats.total_assignments;
    double target = (double)total / (double)m->n_experts;
    double denom = (target > 0.0) ? target : 1.0;
    double momentum = m->cfg.bias_momentum;
    for (uint32_t e = 0; e < m->n_experts; e++) {
        /* Proportional step: full-rate correction when an expert is empty or
         * carries twice its share, shrinking smoothly to zero as load
         * approaches the mean, so it no longer limit-cycles around a fixed
         * step. The velocity accumulator adds a momentum/integral term that
         * carries the bias through transient load excursions and damps
         * chatter once the allocation steadies. */
        double rel = (target - (double)m->p.loads[e]) / denom;
        if (rel > 1.0) {
            rel = 1.0;
        } else if (rel < -1.0) {
            rel = -1.0;
        }
        double vel = momentum * m->p.router_bias_vel[e] +
                     (1.0 - momentum) * rel;
        if (vel > 1.0) {
            vel = 1.0;
        } else if (vel < -1.0) {
            vel = -1.0;
        }
        m->p.router_bias_vel[e] = vel;
        m->p.router_bias[e] += m->cfg.bias_rate * vel;
        if (m->p.router_bias[e] > m->cfg.bias_clamp) {
            m->p.router_bias[e] = m->cfg.bias_clamp;
        }
        if (m->p.router_bias[e] < -m->cfg.bias_clamp) {
            m->p.router_bias[e] = -m->cfg.bias_clamp;
        }
    }
    return 0;
}

const WuBuBallMoEStats *wubu_ball_moe_stats(const WuBuBallMoE *m)
{
    if (m == NULL) {
        return NULL;
    }
    return &m->stats;
}

/* ------------------------------------------------------------------ */
/* Live expert lifecycle: split / merge / graft / freeze              */
/* ------------------------------------------------------------------ */

static void copy_routed_expert(const WuBuBallMoEParams *src, size_t src_idx,
                               WuBuBallMoEParams *dst, size_t dst_idx,
                               uint32_t dim, uint32_t hidden)
{
    size_t dd = (size_t)dim;
    size_t hh = (size_t)hidden;
    memcpy(dst->prototypes + dst_idx * dd, src->prototypes + src_idx * dd,
           dd * sizeof(double));
    memcpy(dst->router_w + dst_idx * dd, src->router_w + src_idx * dd,
           dd * sizeof(double));
    dst->router_b[dst_idx] = src->router_b[src_idx];
    dst->router_bias[dst_idx] = src->router_bias[src_idx];
    dst->router_bias_vel[dst_idx] = src->router_bias_vel[src_idx];
    memcpy(dst->w1 + dst_idx * hh * dd, src->w1 + src_idx * hh * dd,
           hh * dd * sizeof(double));
    memcpy(dst->b1 + dst_idx * hh, src->b1 + src_idx * hh,
           hh * sizeof(double));
    memcpy(dst->w2 + dst_idx * dd * hh, src->w2 + src_idx * dd * hh,
           dd * hh * sizeof(double));
    memcpy(dst->b2 + dst_idx * dd, src->b2 + src_idx * dd,
           dd * sizeof(double));
    dst->frozen[dst_idx] = src->frozen[src_idx];
}

int wubu_ball_moe_split_expert(WuBuBallMoE *m, uint32_t src, uint64_t seed,
                               int32_t *out_new_index)
{
    if (m == NULL || src >= m->n_experts) {
        return -1;
    }
    uint32_t new_n = m->n_experts + 1u;
    WuBuBallMoEParams np;
    if (paramset_alloc(&np, new_n, m->n_shared, m->dim, m->hidden) != 0) {
        return -1;
    }
    for (uint32_t e = 0; e < m->n_experts; e++) {
        copy_routed_expert(&m->p, e, &np, e, m->dim, m->hidden);
        np.loads[e] = m->p.loads[e];
        np.expert_tokens[e] = m->p.expert_tokens[e];
    }
    copy_routed_expert(&m->p, src, &np, m->n_experts, m->dim, m->hidden);

    uint64_t state = seed ? seed : (m->cfg.seed ^ 0xA5A5A5A5A5A5A5A5ULL);
    size_t dd = m->dim;
    size_t hh = m->hidden;
    double noise = m->cfg.split_noise;
    double *new_w1 = np.w1 + (size_t)m->n_experts * hh * dd;
    double *new_w2 = np.w2 + (size_t)m->n_experts * dd * hh;
    for (size_t i = 0; i < hh * dd; i++) {
        new_w1[i] += noise * rng_gauss(&state);
    }
    for (size_t i = 0; i < dd * hh; i++) {
        new_w2[i] += noise * rng_gauss(&state);
    }
    /* Dormant bias keeps the new expert out of the top-k until it earns load. */
    double min_bias = m->p.router_bias[0];
    for (uint32_t e = 1; e < m->n_experts; e++) {
        if (m->p.router_bias[e] < min_bias) {
            min_bias = m->p.router_bias[e];
        }
    }
    np.router_bias[m->n_experts] = min_bias - m->cfg.bias_headroom;
    np.loads[m->n_experts] = 0u;
    np.expert_tokens[m->n_experts] = 0u;

    /* Copy shared experts. */
    size_t ns = m->n_shared;
    memcpy(np.shared_w1, m->p.shared_w1, ns * hh * dd * sizeof(double));
    memcpy(np.shared_b1, m->p.shared_b1, ns * hh * sizeof(double));
    memcpy(np.shared_w2, m->p.shared_w2, ns * dd * hh * sizeof(double));
    memcpy(np.shared_b2, m->p.shared_b2, ns * dd * sizeof(double));

    paramset_free(&m->p);
    m->p = np;
    m->n_experts = new_n;
    if (out_new_index != NULL) {
        *out_new_index = (int32_t)(new_n - 1u);
    }
    return 0;
}

static void weighted_mix_doubles(double *dst, const double *a, const double *b,
                                 size_t n, double wa, double wb)
{
    for (size_t i = 0; i < n; i++) {
        dst[i] = wa * a[i] + wb * b[i];
    }
}

int wubu_ball_moe_merge_experts(WuBuBallMoE *m, uint32_t keep, uint32_t absorb)
{
    if (m == NULL || keep >= m->n_experts || absorb >= m->n_experts ||
        keep == absorb) {
        return -1;
    }
    double la = (double)m->p.loads[keep];
    double lb = (double)m->p.loads[absorb];
    double wa = (la + lb > 0.0) ? (la / (la + lb)) : 0.5;
    double wb = 1.0 - wa;

    size_t dd = m->dim;
    size_t hh = m->hidden;
    /* Load-weighted average of expert parameters into the keep slot. */
    weighted_mix_doubles(m->p.w1 + (size_t)keep * hh * dd,
                         m->p.w1 + (size_t)keep * hh * dd,
                         m->p.w1 + (size_t)absorb * hh * dd, hh * dd, wa, wb);
    weighted_mix_doubles(m->p.b1 + (size_t)keep * hh,
                         m->p.b1 + (size_t)keep * hh,
                         m->p.b1 + (size_t)absorb * hh, hh, wa, wb);
    weighted_mix_doubles(m->p.w2 + (size_t)keep * dd * hh,
                         m->p.w2 + (size_t)keep * dd * hh,
                         m->p.w2 + (size_t)absorb * dd * hh, dd * hh, wa, wb);
    weighted_mix_doubles(m->p.b2 + (size_t)keep * dd,
                         m->p.b2 + (size_t)keep * dd,
                         m->p.b2 + (size_t)absorb * dd, dd, wa, wb);
    weighted_mix_doubles(m->p.router_w + (size_t)keep * dd,
                         m->p.router_w + (size_t)keep * dd,
                         m->p.router_w + (size_t)absorb * dd, dd, wa, wb);
    m->p.router_b[keep] = wa * m->p.router_b[keep] + wb * m->p.router_b[absorb];
    m->p.router_bias[keep] = wa * m->p.router_bias[keep] + wb * m->p.router_bias[absorb];
    m->p.router_bias_vel[keep] = 0.0;
    /* Merge Poincare prototypes via exact Einstein midpoint. */
    {
        double points[2 * 1024];
        double protos[2 * 1024];
        if (dd <= 1024u) {
            memcpy(points, m->p.prototypes + (size_t)keep * dd, dd * sizeof(double));
            memcpy(points + dd, m->p.prototypes + (size_t)absorb * dd, dd * sizeof(double));
            double wtmp[2] = {wa, wb};
            if (wubu_ball_moe_einstein_midpoint(m->cfg.curvature, points, wtmp,
                                                2u, protos, dd) == 0) {
                memcpy(m->p.prototypes + (size_t)keep * dd, protos, dd * sizeof(double));
            }
        } else {
            double *pts = alloc_doubles(2u * dd);
            double *outp = alloc_doubles(dd);
            if (pts != NULL && outp != NULL) {
                memcpy(pts, m->p.prototypes + (size_t)keep * dd, dd * sizeof(double));
                memcpy(pts + dd, m->p.prototypes + (size_t)absorb * dd, dd * sizeof(double));
                double wtmp[2] = {wa, wb};
                if (wubu_ball_moe_einstein_midpoint(m->cfg.curvature, pts, wtmp,
                                                    2u, outp, dd) == 0) {
                    memcpy(m->p.prototypes + (size_t)keep * dd, outp, dd * sizeof(double));
                }
            }
            free(pts);
            free(outp);
        }
    }
    if (m->p.frozen[keep] || m->p.frozen[absorb]) {
        m->p.frozen[keep] = 1u;
    }
    m->p.loads[keep] = m->p.loads[keep] + m->p.loads[absorb];
    m->p.expert_tokens[keep] += m->p.expert_tokens[absorb];

    /* Compact all per-expert blocks, removing the absorbed index. */
    uint32_t old_n = m->n_experts;
    uint32_t new_n = old_n - 1u;
    WuBuBallMoEParams np;
    if (paramset_alloc(&np, new_n, m->n_shared, m->dim, m->hidden) != 0) {
        return -1;
    }
    uint32_t dst_i = 0u;
    for (uint32_t e = 0; e < old_n; e++) {
        if (e == absorb) {
            continue;
        }
        copy_routed_expert(&m->p, e, &np, dst_i, m->dim, m->hidden);
        np.loads[dst_i] = m->p.loads[e];
        np.expert_tokens[dst_i] = m->p.expert_tokens[e];
        dst_i++;
    }
    size_t ns = m->n_shared;
    memcpy(np.shared_w1, m->p.shared_w1, ns * hh * dd * sizeof(double));
    memcpy(np.shared_b1, m->p.shared_b1, ns * hh * sizeof(double));
    memcpy(np.shared_w2, m->p.shared_w2, ns * dd * hh * sizeof(double));
    memcpy(np.shared_b2, m->p.shared_b2, ns * dd * sizeof(double));

    paramset_free(&m->p);
    m->p = np;
    m->n_experts = new_n;
    if (m->top_k > m->n_experts) {
        m->top_k = m->n_experts;
    }
    return 0;
}

int wubu_ball_moe_graft_expert(WuBuBallMoE *m, uint32_t dst,
                               const double *w1, const double *b1,
                               const double *w2, const double *b2,
                               const double *prototype)
{
    if (m == NULL || dst >= m->n_experts || w1 == NULL || b1 == NULL ||
        w2 == NULL || b2 == NULL || prototype == NULL) {
        return -1;
    }
    size_t dd = m->dim;
    size_t hh = m->hidden;
    memcpy(m->p.w1 + (size_t)dst * hh * dd, w1, hh * dd * sizeof(double));
    memcpy(m->p.b1 + (size_t)dst * hh, b1, hh * sizeof(double));
    memcpy(m->p.w2 + (size_t)dst * dd * hh, w2, dd * hh * sizeof(double));
    memcpy(m->p.b2 + (size_t)dst * dd, b2, dd * sizeof(double));
    memcpy(m->p.prototypes + (size_t)dst * dd, prototype, dd * sizeof(double));
    m->p.loads[dst] = 0u;
    m->p.expert_tokens[dst] = 0u;
    m->p.router_bias_vel[dst] = 0.0;
    return 0;
}

void wubu_ball_moe_set_frozen(WuBuBallMoE *m, uint32_t idx, bool frozen)
{
    if (m == NULL || idx >= m->n_experts) {
        return;
    }
    m->p.frozen[idx] = frozen ? 1u : 0u;
}

/* ------------------------------------------------------------------ */
/* Throughput / load-balance benchmark                                */
/* ------------------------------------------------------------------ */

int wubu_ball_moe_benchmark(WuBuBallMoE *m, const double *x, size_t T,
                            size_t repeats, WuBuBallMoEBenchResult *out)
{
    if (m == NULL || x == NULL || out == NULL || T == 0u || repeats == 0u) {
        return -1;
    }
    double *y = alloc_doubles(T * m->dim);
    if (y == NULL) {
        return -1;
    }
    struct timespec t0;
    struct timespec t1;
    if (timespec_get(&t0, TIME_UTC) != TIME_UTC) {
        free(y);
        return -1;
    }
    double sink = 0.0;
    for (size_t r = 0; r < repeats; r++) {
        if (wubu_ball_moe_forward(m, x, T, y, NULL) != 0) {
            free(y);
            return -1;
        }
        sink += y[0];
    }
    if (timespec_get(&t1, TIME_UTC) != TIME_UTC) {
        free(y);
        return -1;
    }
    double sec = (double)(t1.tv_sec - t0.tv_sec) +
                 (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    if (sec < 1e-9) {
        sec = 1e-9;
    }
    if (sink == 12345.0) {
        /* keep the forward observable without introducing user-visible output */
        out->tokens_per_sec = 0.0;
    }
    out->seconds = sec;
    out->tokens = T;
    out->repeats = repeats;
    out->tokens_per_sec = ((double)T * (double)repeats) / sec;
    out->load_cv = m->stats.load_cv;
    out->maxvio = m->stats.maxvio;
    free(y);
    return 0;
}
