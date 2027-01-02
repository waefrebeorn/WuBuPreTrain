/*
 * wubu_curv_moe.h -- HELM-MiCE-style mixture of Poincare curvature experts.
 *
 * Self-contained C11 sparse-experts block (libc + libm only) wired into the
 * live sequence FFN path behind WuBuConfig.curv_moe_experts. Every expert owns
 * a learned Poincare-ball curvature (config floor + softplus(raw)), the router
 * score is computed from the token's current geometry (geodesic distance in
 * the expert's own curvature space), routing is top-k with an auxiliary
 * load-balancing loss and no token dropping, and the experts operate in their
 * curvature space via the exp/log-at-origin maps.
 *
 * WuBuConfig.curv_moe_euclid=1 turns the same block into an Euclidean-MoE
 * control with identical parameter shapes: linear dot-product router on the
 * normalized token and identity-geometry experts.
 *
 * The block is differentiable end to end: analytic backward for expert
 * weights, prototypes, expert curvature, hidden-state input and the normalized
 * MLP input. tests/test_curv_moe.c checks every gradient by central finite
 * differences.
 */
#ifndef WUBU_CURV_MOE_H
#define WUBU_CURV_MOE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t n_experts;    /* E, routed experts per layer */
    uint32_t top_k;        /* k, active experts per token (1..E) */
    uint32_t dim;          /* D, hidden width */
    uint32_t hidden;       /* Fe, per-expert FFN width */
    uint32_t euclid;       /* 1 = Euclidean-MoE control, 0 = Poincare MiCE */
    double   layer_curv;   /* curvature of the token manifold c_l > 0 */
    double   curv_floor;   /* lower bound added to softplus(curv_raw) */
    double   ball_limit;   /* compaction threshold for c_l * ||h||^2 */
    double   temperature;  /* router temperature (> 0) */
    double   balance;      /* auxiliary load-balance weight (0 disables) */
    double   eps;          /* numerical stabilizer */
    /* Auxiliary-loss-free selection bias state (DeepSeekV3 style). When
     * bias != NULL the selection logit is logit + bias[e]; when update_bias
     * is set the bias is nudged after each forward so expert load tracks the
     * uniform target T*k/E. bias is caller-owned and persists across steps. */
    double  *bias;         /* [E] or NULL */
    double   bias_rate;    /* per-forward bias step (>0 enables) */
    double   bias_clamp;   /* symmetric clip for the bias (>0) */
    int      update_bias;  /* 1 during training, 0 during evaluation */
} WuBuCurvMoECfg;

typedef struct {
    const float *w_gate;    /* [E * hidden * dim], row-major [e][hidden][dim] */
    const float *w_up;      /* [E * hidden * dim] */
    const float *w_down;    /* [E * dim * hidden], row-major [e][dim][hidden] */
    const float *proto;     /* [E * dim] expert centroid / router prototype */
    const float *curv_raw;  /* [E] raw logit for each expert curvature */
    double      *g_w_gate;  /* gradient accumulators, same shapes as above */
    double      *g_w_up;
    double      *g_w_down;
    double      *g_proto;
    double      *g_curv_raw;
} WuBuCurvMoEParams;

typedef struct WuBuCurvMoECache WuBuCurvMoECache;

void   wubu_curv_moe_cfg_default(WuBuCurvMoECfg *cfg);
double wubu_curv_moe_expert_curvature(double curv_raw, double curv_floor);
uint64_t wubu_curv_moe_param_count(uint32_t n_experts, uint32_t dim, uint32_t hidden);

/* Forward/backward over T tokens. h is the token point on the current layer
 * manifold (hidden residual), x_mlp the normalized MLP input (xn2). The MiCE
 * arm routes and runs experts from h only; the Euclidean control uses x_mlp.
 * out must hold T*dim floats. Gradients accumulate (+=) into params and into
 * d_h / d_x_mlp when non-NULL. */
int    wubu_curv_moe_forward(const WuBuCurvMoECfg *cfg, const WuBuCurvMoEParams *params,
                             const float *h, const float *x_mlp, size_t T,
                             float *out, WuBuCurvMoECache **out_cache);
int    wubu_curv_moe_backward(const WuBuCurvMoECfg *cfg, const WuBuCurvMoEParams *params,
                              const WuBuCurvMoECache *cache,
                              const float *d_out, float *d_h, float *d_x_mlp);
double wubu_curv_moe_aux_loss(const WuBuCurvMoECache *cache);
size_t wubu_curv_moe_loads(const WuBuCurvMoECache *cache, uint64_t *loads, size_t n);
uint64_t wubu_curv_moe_dropped(const WuBuCurvMoECache *cache);
uint64_t wubu_curv_moe_assignments(const WuBuCurvMoECache *cache);
size_t   wubu_curv_moe_selection(const WuBuCurvMoECache *cache, uint32_t *out, size_t n);
void   wubu_curv_moe_cache_free(WuBuCurvMoECache *cache);

/* Optional calibration capture of the per-expert normalized tangent inputs
 * (un) used by the MiCE forward.  Each (layer, expert) holds up to
 * rows_per records of dim floats in [layer][expert][row][dim] layout. */
void   wubu_moe_capture_begin(float *buf, size_t rows_per, uint32_t dim,
                              uint32_t layers, uint32_t experts);
void   wubu_moe_capture_end(void);
void   wubu_moe_capture_set_layer(uint32_t layer);
size_t wubu_moe_capture_rows(uint32_t layer, uint32_t expert);
const float *wubu_moe_capture_data(uint32_t layer, uint32_t expert);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_CURV_MOE_H */
