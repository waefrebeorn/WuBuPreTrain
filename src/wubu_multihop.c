#include "wubu_multihop.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct WuBuMultihopCache {
    size_t T, D;
    uint32_t hops, edge_window;
    double tau, geo_scale, ball_limit;
    float *x;
    float *clamp;
};

static int mh_valid(const WuBuMultihopCfg *cfg, const float *x, size_t T, size_t D)
{
    (void)T;
    return cfg && x && D > 0u && cfg->edge_window > 0u &&
           isfinite(cfg->tau) && cfg->tau > 0.0 &&
           isfinite(cfg->geo_scale) && cfg->geo_scale >= 0.0 &&
           isfinite(cfg->ball_limit) && cfg->ball_limit >= 0.0;
}

static double mh_hop_distance(size_t t, size_t j, uint32_t edge_window)
{
    size_t d = (t > j) ? (t - j) : (j - t);
    if (d == 0u) return 0.0;
    return (double)((d + (size_t)edge_window - 1u) / (size_t)edge_window);
}

static void mh_row_softmax(const WuBuMultihopCfg *cfg,
                           const float *x, size_t t, size_t j0, size_t n,
                           size_t D, double *p, double *score)
{
    double mx = -INFINITY;
    for (size_t k = 0; k < n; k++) {
        size_t j = j0 + k;
        double diff2 = 0.0;
        for (size_t d = 0; d < D; d++) {
            double td = (double)x[t * D + d] - (double)x[j * D + d];
            diff2 += td * td;
        }
        double hop = mh_hop_distance(t, j, cfg->edge_window);
        score[k] = -hop / cfg->tau - cfg->geo_scale * diff2;
        if (score[k] > mx) mx = score[k];
    }
    double sum = 0.0;
    for (size_t k = 0; k < n; k++) {
        double e = exp(score[k] - mx);
        p[k] = isfinite(e) ? e : 0.0;
        sum += p[k];
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (size_t k = 0; k < n; k++) p[k] = 0.0;
        p[t - j0] = 1.0;
        return;
    }
    for (size_t k = 0; k < n; k++) p[k] /= sum;
}

int wubu_multihop_forward(const WuBuMultihopCfg *cfg,
                          const float *x, size_t T, size_t D,
                          float *out, WuBuMultihopCache **out_cache,
                          double *out_self_mass,
                          double *out_neighbor_mass)
{
    if (!mh_valid(cfg, x, T, D) || !out || T == 0u) return -1;
    if (cfg->hops == 0u) {
        memcpy(out, x, T * D * sizeof(float));
        if (out_self_mass) *out_self_mass = 1.0;
        if (out_neighbor_mass) *out_neighbor_mass = 0.0;
        if (out_cache) *out_cache = NULL;
        return 0;
    }
    for (size_t i = 0; i < T * D; i++) {
        if (!isfinite(x[i])) return -2;
    }

    WuBuMultihopCache *cache = NULL;
    if (out_cache) {
        cache = (WuBuMultihopCache *)calloc(1u, sizeof(*cache));
        if (!cache) return -3;
        cache->T = T;
        cache->D = D;
        cache->hops = cfg->hops;
        cache->edge_window = cfg->edge_window;
        cache->tau = cfg->tau;
        cache->geo_scale = cfg->geo_scale;
        cache->ball_limit = cfg->ball_limit;
        cache->x = (float *)malloc(T * D * sizeof(float));
        cache->clamp = (float *)malloc(T * sizeof(float));
        if (!cache->x || !cache->clamp) {
            free(cache->x);
            free(cache->clamp);
            free(cache);
            return -3;
        }
        memcpy(cache->x, x, T * D * sizeof(float));
        for (size_t t = 0; t < T; t++) cache->clamp[t] = 1.0f;
    }

    size_t max_nb64 = (size_t)cfg->hops * (size_t)cfg->edge_window + 1u;
    if (max_nb64 > T) max_nb64 = T;
    if (max_nb64 == 0u) return -1;
    double *p = (double *)malloc(max_nb64 * sizeof(double));
    double *score = (double *)malloc(max_nb64 * sizeof(double));
    if (!p || !score) {
        free(p);
        free(score);
        if (cache) wubu_multihop_cache_free(cache);
        return -3;
    }

    double self_sum = 0.0;
    double neighbor_sum = 0.0;
    for (size_t t = 0; t < T; t++) {
        size_t reach = (size_t)cfg->hops * (size_t)cfg->edge_window;
        size_t j0 = (t > reach) ? (t - reach) : 0u;
        size_t n = t - j0 + 1u;
        mh_row_softmax(cfg, x, t, j0, n, D, p, score);
        double self_p = 0.0;
        for (size_t k = 0; k < n; k++) {
            if (j0 + k == t) self_p = p[k];
        }
        self_sum += self_p;
        neighbor_sum += 1.0 - self_p;
        double *y = (double *)calloc(D, sizeof(double));
        if (!y) {
            free(p);
            free(score);
            if (cache) wubu_multihop_cache_free(cache);
            return -3;
        }
        for (size_t k = 0; k < n; k++) {
            const float *xj = x + (j0 + k) * D;
            for (size_t d = 0; d < D; d++) y[d] += p[k] * (double)xj[d];
        }
        if (cfg->ball_limit > 0.0) {
            double r2 = 0.0;
            for (size_t d = 0; d < D; d++) r2 += y[d] * y[d];
            double r = sqrt(r2);
            if (r > cfg->ball_limit) {
                double s = (0.999 * cfg->ball_limit) / r;
                for (size_t d = 0; d < D; d++) y[d] *= s;
                if (cache) cache->clamp[t] = (float)s;
            }
        }
        for (size_t d = 0; d < D; d++) {
            if (!isfinite(y[d])) {
                free(y);
                free(p);
                free(score);
                if (cache) wubu_multihop_cache_free(cache);
                return -2;
            }
            out[t * D + d] = (float)y[d];
        }
        free(y);
    }
    free(p);
    free(score);
    if (out_self_mass) *out_self_mass = T ? self_sum / (double)T : 0.0;
    if (out_neighbor_mass) *out_neighbor_mass = T ? neighbor_sum / (double)T : 0.0;
    if (out_cache) *out_cache = cache;
    else if (cache) wubu_multihop_cache_free(cache);
    return 0;
}

/* Single-position causal step over a caller-owned window of recent positions.
 * `window` holds the newest position last (window[(n-1)*D + d] is the current
 * token); the graph weights reproduce the batched forward for that position. */
int wubu_multihop_step_forward(const WuBuMultihopCfg *cfg,
                               const float *window, size_t n, size_t D,
                               float *out)
{
    if (!cfg || !window || !out || D == 0u || n == 0u ||
        cfg->edge_window == 0u || !isfinite(cfg->tau) || cfg->tau <= 0.0 ||
        !isfinite(cfg->geo_scale) || cfg->geo_scale < 0.0 ||
        !isfinite(cfg->ball_limit) || cfg->ball_limit < 0.0)
        return -1;
    const float *x_now = window + (n - 1u) * D;
    if (cfg->hops == 0u) {
        memcpy(out, x_now, D * sizeof(float));
        return 0;
    }
    for (size_t i = 0; i < n * D; i++)
        if (!isfinite(window[i])) return -2;

    double *p = (double *)malloc(n * sizeof(double));
    double *score = (double *)malloc(n * sizeof(double));
    if (!p || !score) { free(p); free(score); return -3; }
    double mx = -INFINITY;
    for (size_t k = 0; k < n; k++) {
        const float *xj = window + k * D;
        double diff2 = 0.0;
        for (size_t d = 0; d < D; d++) {
            double td = (double)x_now[d] - (double)xj[d];
            diff2 += td * td;
        }
        size_t dist = (n - 1u) - k;
        double hop = dist ? (double)((dist + (size_t)cfg->edge_window - 1u) /
                                     (size_t)cfg->edge_window) : 0.0;
        score[k] = -hop / cfg->tau - cfg->geo_scale * diff2;
        if (score[k] > mx) mx = score[k];
    }
    double sum = 0.0;
    for (size_t k = 0; k < n; k++) {
        double e = exp(score[k] - mx);
        p[k] = isfinite(e) ? e : 0.0;
        sum += p[k];
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (size_t k = 0; k < n; k++) p[k] = 0.0;
        p[n - 1u] = 1.0;
        sum = 1.0;
    }
    for (size_t k = 0; k < n; k++) p[k] /= sum;

    double *y = (double *)calloc(D, sizeof(double));
    if (!y) { free(p); free(score); return -3; }
    for (size_t k = 0; k < n; k++) {
        const float *xj = window + k * D;
        for (size_t d = 0; d < D; d++) y[d] += p[k] * (double)xj[d];
    }
    if (cfg->ball_limit > 0.0) {
        double r2 = 0.0;
        for (size_t d = 0; d < D; d++) r2 += y[d] * y[d];
        double r = sqrt(r2);
        if (r > cfg->ball_limit) {
            double s = (0.999 * cfg->ball_limit) / r;
            for (size_t d = 0; d < D; d++) y[d] *= s;
        }
    }
    for (size_t d = 0; d < D; d++) {
        if (!isfinite(y[d])) { free(y); free(p); free(score); return -2; }
        out[d] = (float)y[d];
    }
    free(y); free(p); free(score);
    return 0;
}

void wubu_multihop_backward(const WuBuMultihopCfg *cfg,
                            const WuBuMultihopCache *cache,
                            const float *d_out, size_t T,
                            float *dx_acc)
{
    if (!mh_valid(cfg, cache ? cache->x : NULL, T, cache ? cache->D : 0u) ||
        !cache || !d_out || !dx_acc || cache->T != T) return;
    size_t D = cache->D;
    size_t max_nb = (size_t)cfg->hops * (size_t)cfg->edge_window + 1u;
    if (max_nb > T) max_nb = T;
    double *p = (double *)malloc(max_nb * sizeof(double));
    double *score = (double *)malloc(max_nb * sizeof(double));
    double *dot = (double *)malloc(max_nb * sizeof(double));
    double *dy = (double *)malloc(D * sizeof(double));
    if (!p || !score || !dot || !dy) {
        free(p); free(score); free(dot); free(dy);
        return;
    }
    const float *x = cache->x;
    for (size_t t = 0; t < T; t++) {
        size_t reach = (size_t)cfg->hops * (size_t)cfg->edge_window;
        size_t j0 = (t > reach) ? (t - reach) : 0u;
        size_t n = t - j0 + 1u;
        mh_row_softmax(cfg, x, t, j0, n, D, p, score);
        for (size_t d = 0; d < D; d++) dy[d] = 0.0;
        for (size_t k = 0; k < n; k++) {
            const float *xj = x + (j0 + k) * D;
            for (size_t d = 0; d < D; d++)
                dy[d] += p[k] * (double)xj[d];
        }
        double scale = cache->clamp ? (double)cache->clamp[t] : 1.0;
        if (!(scale > 0.0) || !isfinite(scale)) scale = 1.0;
        if (cache->ball_limit > 0.0 && scale < 1.0) {
            double r2 = 0.0;
            for (size_t d = 0; d < D; d++) r2 += dy[d] * dy[d];
            double r = sqrt(r2);
            if (r > 0.0) {
                double udot = 0.0;
                for (size_t d = 0; d < D; d++)
                    udot += (dy[d] / r) * (double)d_out[t * D + d];
                for (size_t d = 0; d < D; d++)
                    dy[d] = scale * ((double)d_out[t * D + d] -
                                     (dy[d] / r) * udot);
            } else {
                for (size_t d = 0; d < D; d++)
                    dy[d] = (double)d_out[t * D + d];
            }
        } else {
            for (size_t d = 0; d < D; d++)
                dy[d] = (double)d_out[t * D + d];
        }
        for (size_t k = 0; k < n; k++) {
            const float *xj = x + (j0 + k) * D;
            double s = 0.0;
            for (size_t d = 0; d < D; d++) s += dy[d] * (double)xj[d];
            dot[k] = s;
        }
        double expected = 0.0;
        for (size_t k = 0; k < n; k++) expected += p[k] * dot[k];
        for (size_t k = 0; k < n; k++) {
            size_t j = j0 + k;
            double ds = p[k] * (dot[k] - expected);
            const float *xj = x + j * D;
            for (size_t d = 0; d < D; d++)
                dx_acc[j * D + d] += (float)(p[k] * dy[d]);
            if (j == t || cfg->geo_scale == 0.0) continue;
            for (size_t d = 0; d < D; d++) {
                double delta = (double)x[t * D + d] - (double)xj[d];
                double g = 2.0 * cfg->geo_scale * delta * ds;
                dx_acc[t * D + d] += (float)(-g);
                dx_acc[j * D + d] += (float)g;
            }
        }
    }
    free(p); free(score); free(dot); free(dy);
}

void wubu_multihop_cache_free(WuBuMultihopCache *cache)
{
    if (!cache) return;
    free(cache->x);
    free(cache->clamp);
    free(cache);
}
