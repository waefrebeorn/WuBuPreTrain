/*
 * wubu_ball_moe_ffn.h -- live sequence-FFN adapter for the Ball-MoE engine.
 *
 * The Ball-MoE engine (src/wubu_ball_moe.c) owns the geometry (Poincare
 * geodesic prototype routing, Einstein-midpoint combination, aux-loss-free
 * router-bias updates) in double precision with its own parameter buffers.
 * This adapter keeps the live WuBu model's float32 parameter block and the
 * engine in sync for one layer: a per-call local engine view is built from
 * the layer's float parameter slice, the forward/backward (including the
 * selection-only bias state) run through the engine, and gradients are
 * accumulated into the model's double gradient block.
 *
 * The Euclidean-router matched control (cfg.euclid=1) uses the identical
 * parameter layout (same number of floats) and replaces the geodesic
 * prototype score with a squared-Euclidean score and the Einstein midpoint
 * with a weighted linear mean.
 */
#ifndef WUBU_BALL_MOE_FFN_H
#define WUBU_BALL_MOE_FFN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t dim;             /* token / model width D */
    uint32_t n_experts;       /* E routed experts per layer */
    uint32_t n_shared;        /* always-on shared experts per layer (0 allowed) */
    uint32_t top_k;           /* routed experts per token (clamped to E) */
    uint32_t hidden;          /* per-expert MLP hidden width F */
    uint32_t euclid;          /* 1 = Euclidean-router matched control */
    double   curvature;       /* layer manifold curvature c > 0 */
    double   temperature;     /* router temperature (> 0) */
    double   z_loss_weight;   /* router z-loss weight (0 disables) */
    double   bias_rate;       /* aux-loss-free bias step (> 0 enables update) */
    double   bias_momentum;   /* bias momentum in [0,1) */
    double   bias_clamp;      /* symmetric bias clamp */
    double   shared_weight;   /* Einstein-midpoint weight of each shared expert */
    double   eps;             /* numerical stabilizer */
    double   router_init_scale;
    double   expert_init_scale;
    double   prototype_init_radius;
    uint64_t seed;
} WuBuBallMoEFfnCfg;

/* Float32 parameter layout inside one layer block. */
typedef struct {
    size_t proto;      /* [E * D] */
    size_t router_w;   /* [E * D] */
    size_t router_b;   /* [E] */
    size_t bias;       /* [E] dynamic selection-only bias (no gradient) */
    size_t w1;         /* [E * H * D] */
    size_t b1;         /* [E * H] */
    size_t w2;         /* [E * D * H] */
    size_t b2;         /* [E * D] */
    size_t sh_w1;      /* [S * H * D] */
    size_t sh_b1;      /* [S * H] */
    size_t sh_w2;      /* [S * D * H] */
    size_t sh_b2;      /* [S * D] */
    size_t total;      /* total float32 elements in the layer block */
} WuBuBallMoEFfnLayout;

void wubu_ball_moe_ffn_layout(const WuBuBallMoEFfnCfg *cfg,
                              WuBuBallMoEFfnLayout *out);

/* Deterministically initialize one float32 layer block from cfg. */
int wubu_ball_moe_ffn_init(float *block, const WuBuBallMoEFfnCfg *cfg,
                           uint64_t seed);

/* Forward over T tokens (x, out row-major [T * dim]).  When cfg->bias_rate > 0
 * the selection-only bias in `block` is nudged after the forward pass from
 * this batch's routed loads (atomically, so hive workers may share a block). */
int wubu_ball_moe_ffn_forward(const WuBuBallMoEFfnCfg *cfg, float *block,
                              const float *x, size_t T, float *out,
                              uint64_t *loads_out /* optional [E] */);

/* Backward: recompute the deterministic forward cache, accumulate parameter
 * gradients (+=) into the double `grad_block` (same layout as `block`), and
 * return the input gradient in `dx` [T * dim].  The bias slots of grad_block
 * are never touched. */
int wubu_ball_moe_ffn_backward(const WuBuBallMoEFfnCfg *cfg, const float *block,
                               const float *x, const float *dout, size_t T,
                               float *dx, double *grad_block);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_BALL_MOE_FFN_H */
