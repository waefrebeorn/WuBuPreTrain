/*
 * wubu_multihop.h -- Causal windowed-graph multi-hop attention message passing.
 *
 * The graph connects context positions whose index distance is at most
 * edge_window.  For an output position t, the shortest path to source j is
 * ceil((t-j)/edge_window) hops.  Neighbours within cfg->hops receive a softmax
 * weight from -hop/tau - geo_scale*||x_t-x_j||^2, followed by a convex message
 * aggregation.  A small tau therefore makes the 1-hop block self-dominant,
 * while hops >= 2 propagates values beyond the direct neighbourhood.
 */
#ifndef WUBU_MULTIHOP_H
#define WUBU_MULTIHOP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t hops;         /* 0 = disabled, >0 = maximum graph hops */
    uint32_t edge_window;  /* >0 position span of one graph edge */
    double   tau;          /* hop softmax temperature (>0) */
    double   geo_scale;    /* weight on squared hidden distance (>=0) */
    double   ball_limit;   /* >0 smooth-contract output radius (0 = off) */
} WuBuMultihopCfg;

typedef struct WuBuMultihopCache WuBuMultihopCache;

int  wubu_multihop_forward(const WuBuMultihopCfg *cfg,
                           const float *x, size_t T, size_t D,
                           float *out, WuBuMultihopCache **out_cache,
                           double *out_self_mass,
                           double *out_neighbor_mass);
int  wubu_multihop_step_forward(const WuBuMultihopCfg *cfg,
                                const float *window, size_t n, size_t D,
                                float *out);
void wubu_multihop_backward(const WuBuMultihopCfg *cfg,
                            const WuBuMultihopCache *cache,
                            const float *d_out, size_t T,
                            float *dx_acc);
void wubu_multihop_cache_free(WuBuMultihopCache *cache);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_MULTIHOP_H */
