/*
 * wubu_ball_moe.h -- W2500 Hyperbolic Mixture-of-Experts (Ball-MoE).
 *
 * Self-contained C11 implementation (libc + libm only). Every manifold,
 * routing, capacity, learning and load-balancing tunable lives in a
 * caller-owned WuBuBallMoECfg struct; the default-config helper only seeds
 * those fields and every field can be overridden.
 *
 * W2500 Ball-MoE upgrades covered (all exercised by tests/test_ball_moe.c):
 *   BM-01 configurable Poincare curvature (no compiled-in manifold constant)
 *   BM-02 exact Poincare geodesic distance (acosh form)
 *   BM-03 analytic geodesic distance gradients (prototype and token)
 *   BM-04 Poincare prototype top-k expert router
 *   BM-05 tangent-space log-projection linear router residual
 *   BM-06 learnable router temperature with gradient
 *   BM-07 deterministic top-k selection with index tie-break
 *   BM-08 top-k softmax gating with selection-only bias
 *   BM-09 router z-loss (stable log-sum-exp + configurable clip)
 *   BM-10 router entropy / collapse telemetry
 *   BM-11 aux-loss-free dynamic router-bias load balancing
 *   BM-12 dynamic bias clamp + headroom
 *   BM-13 load-balance coefficient of variation
 *   BM-14 max-over-average expert load (maxvio)
 *   BM-15 per-expert load counters and reset
 *   BM-16 expert capacity factor with token-choice truncation
 *   BM-17 dropless token-choice routing with overflow accounting
 *   BM-18 expert-choice routing (top-cap tokens per expert)
 *   BM-19 always-on shared-ball expert
 *   BM-20 multiple shared experts with configurable weight
 *   BM-21 fine-grained routed ball experts
 *   BM-22 hyperbolic expert MLP (log0 -> tangent GELU -> exp0)
 *   BM-23 exact Einstein-midpoint output combination
 *   BM-24 analytic Einstein-midpoint backward (points + weights)
 *   BM-25 exact exp0/log0 forward + backward (small-radius series)
 *   BM-26 analytic expert backward (weights, bias, tangent input)
 *   BM-27 analytic router backward (prototype, linear, bias, temperature)
 *   BM-28 analytic shared-expert backward
 *   BM-29 analytic input gradient (log0 + geodesic distance paths)
 *   BM-30 central finite-difference gradient verification
 *   BM-31 live expert splitting without forgetting
 *   BM-32 live expert merging (load-weighted parameters + midpoint prototype)
 *   BM-33 live expert grafting without disturbing peers
 *   BM-34 per-expert freeze mask
 *   BM-35 throughput + load-balance benchmark
 */
#ifndef WUBU_BALL_MOE_H
#define WUBU_BALL_MOE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_elastic_loop.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_BALL_MOE_MAX_NEST_DEPTH 8u

typedef enum {
    WUBU_BALL_MOE_TOKEN_CHOICE  = 0,
    WUBU_BALL_MOE_DROPLESS      = 1,
    WUBU_BALL_MOE_EXPERT_CHOICE = 2
} WuBuBallMoERoutingMode;

typedef struct {
    uint32_t n_experts;            /* routed experts */
    uint32_t n_shared;             /* always-on shared experts (0 allowed) */
    uint32_t dim;                  /* ball / token dimension */
    uint32_t hidden;               /* expert MLP hidden dimension */
    uint32_t top_k;                /* routed experts per token (clamped to n_experts) */
    uint32_t routing_mode;         /* WuBuBallMoERoutingMode */
    uint32_t euclid;               /* 1 = Euclidean-router matched control, 0 = Poincare */
    double   curvature;            /* c > 0, caller supplied */
    double   temperature;          /* initial learnable router temperature */
    double   z_loss_weight;        /* router z-loss weight (0 disables) */
    double   z_loss_clip;          /* >0 clips the z-loss target (0 = no clip) */
    double   bias_rate;            /* dynamic bias step per update */
    double   bias_momentum;        /* momentum on normalized load error in [0,1) */
    double   bias_clamp;           /* symmetric clamp for dynamic bias */
    double   bias_headroom;        /* dormant headroom for freshly split experts */
    double   capacity_factor;      /* capacity = ceil(factor * T * top_k / n_experts) */
    double   shared_weight;        /* Einstein-midpoint weight of each shared expert */
    double   router_init_scale;    /* initial router linear scale */
    double   expert_init_scale;    /* initial expert weight scale */
    double   prototype_init_radius;/* initial Poincare-ball prototype radius */
    double   split_noise;          /* perturbation applied to a split copy */
    double   eps;                  /* numerical stabilizer */
    uint64_t seed;                 /* deterministic initialization seed */

    /* Elastic Latent Recurrence (arXiv:2610.12582) */
    uint32_t elr_max_loops;        /* mixed-depth loop budget K (1..max) */
    uint32_t nest_depth;           /* recursive WuBu-in-WuBu child shells */
    uint32_t nest_loops;           /* elastic loop budget per child shell */
    double   elr_one_loop_frac;    /* rotating k=1 microbatch fraction [0,1] */
    double   elr_loop_blend;       /* geodesic blend per replay loop [0,1] */
    double   nest_curvature_scale; /* c_child = c_parent * scale each level */
    double   nest_mix;             /* parent/child geodesic mix [0,1] */
} WuBuBallMoECfg;

typedef struct {
    double   z_loss;               /* weighted and token-mean z-loss */
    double   router_entropy;       /* normalized full-router entropy in [0,1] */
    double   router_entropy_raw;   /* raw full-router entropy (nats) */
    double   effective_experts;    /* exp(router_entropy_raw) */
    double   gate_entropy;         /* mean normalized top-k gate entropy */
    double   load_cv;              /* coefficient of variation of expert loads */
    double   maxvio;               /* max expert load / mean expert load */
    double   dead_expert_frac;     /* fraction of experts with zero load */
    double   mean_geodesic_distance; /* mean ||log0(x) - route path|| proxy */
    uint64_t overflow_tokens;      /* tokens that overflowed capacity */
    uint64_t dropped_tokens;       /* routed assignments dropped by capacity */
    uint64_t fallback_tokens;      /* tokens with no routed expert */
    uint64_t tokens;               /* tokens in the last forward */
    uint64_t total_assignments;    /* routed assignments in the last forward */
    uint64_t active_experts;       /* experts with non-zero load */
} WuBuBallMoEStats;

typedef struct {
    double   *prototypes;          /* [n_experts * dim] Poincare points */
    double   *router_w;            /* [n_experts * dim] tangent router residual */
    double   *router_b;            /* [n_experts] */
    double   *router_bias;         /* [n_experts] selection-only dynamic bias */
    double   *router_bias_vel;     /* [n_experts] momentum-smoothed bias velocity */

    double   *w1;                  /* [n_experts * hidden * dim] */
    double   *b1;                  /* [n_experts * hidden] */
    double   *w2;                  /* [n_experts * dim * hidden] */
    double   *b2;                  /* [n_experts * dim] */

    double   *shared_w1;           /* [n_shared * hidden * dim] */
    double   *shared_b1;           /* [n_shared * hidden] */
    double   *shared_w2;           /* [n_shared * dim * hidden] */
    double   *shared_b2;           /* [n_shared * dim] */

    double   *d_prototypes;        /* gradient accumulators, same shapes */
    double   *d_router_w;
    double   *d_router_b;
    double   *d_w1;
    double   *d_b1;
    double   *d_w2;
    double   *d_b2;
    double   *d_shared_w1;
    double   *d_shared_b1;
    double   *d_shared_w2;
    double   *d_shared_b2;

    uint8_t  *frozen;              /* [n_experts] 1 = parameter-frozen */
    uint64_t *loads;               /* [n_experts] last-forward routed loads */
    uint64_t *expert_tokens;       /* [n_experts] cumulative routed tokens */
} WuBuBallMoEParams;

typedef struct {
    WuBuBallMoECfg    cfg;
    uint32_t          n_experts;   /* live routed-expert count (split/merge) */
    uint32_t          n_shared;
    uint32_t          dim;
    uint32_t          hidden;
    uint32_t          top_k;
    WuBuBallMoEParams p;
    double            temperature; /* learnable router temperature */
    double            z_loss;      /* z-loss of the last forward */
    double            d_temperature;
    WuBuBallMoEStats  stats;
} WuBuBallMoE;

typedef struct WuBuBallMoECache WuBuBallMoECache;

typedef struct {
    uint32_t loops;                /* loop steps executed at the parent shell */
    uint32_t replayed_loops;       /* loop steps reusing loop-1 routes */
    uint32_t nest_depth;           /* recursive child shells evaluated */
    uint64_t route_assignments;    /* routed assignments captured on loop 1 */
    uint64_t replayed_assignments; /* routed assignments replayed on later loops */
    double   route_reuse_ratio;    /* replayed / total loop assignments */
    double   aux_loss_scale;       /* loop-1 load-balance aux-loss multiplier */
    double   mean_loop_delta;      /* mean geodesic change per replay step */
    double   max_child_bn2;        /* max c_child*||y||^2 across child shells */
} WuBuBallMoELoopStats;

typedef struct {
    double   tokens_per_sec;
    double   seconds;
    double   load_cv;
    double   maxvio;
    size_t   tokens;
    size_t   repeats;
} WuBuBallMoEBenchResult;

/* ---- Poincare-ball geometry (all curvature configurable) ---- */
int    wubu_ball_moe_exp_zero(double c, const double *v, double *out, size_t d);
int    wubu_ball_moe_log_zero(double c, const double *x, double *out, size_t d);
int    wubu_ball_moe_exp_zero_backward(double c, const double *y,
                                       const double *dz, double *dy, size_t d);
int    wubu_ball_moe_log_zero_backward(double c, const double *x,
                                       const double *du, double *dx, size_t d);
double wubu_ball_moe_dist(double c, const double *x, const double *y, size_t d);
double wubu_ball_moe_dist_grad_y(double c, const double *x, const double *y,
                                 double *gy, size_t d);
double wubu_ball_moe_dist_grad_x(double c, const double *x, const double *y,
                                 double *gx, size_t d);
int    wubu_ball_moe_einstein_midpoint(double c, const double *points,
                                       const double *weights, uint32_t n,
                                       double *out, size_t d);
int    wubu_ball_moe_einstein_midpoint_backward(double c, const double *points,
                                                const double *weights, uint32_t n,
                                                const double *dout,
                                                double *dpoints, double *dweights,
                                                size_t d);

/* ---- Model lifecycle ---- */
void     wubu_ball_moe_cfg_default(WuBuBallMoECfg *cfg);
int      wubu_ball_moe_init(WuBuBallMoE *m, const WuBuBallMoECfg *cfg);
void     wubu_ball_moe_free(WuBuBallMoE *m);
uint64_t wubu_ball_moe_param_count(const WuBuBallMoE *m);
void     wubu_ball_moe_zero_grad(WuBuBallMoE *m);
void     wubu_ball_moe_reset_loads(WuBuBallMoE *m);

/* ---- Forward / backward / loss ---- */
int    wubu_ball_moe_forward(WuBuBallMoE *m, const double *x, size_t T,
                             double *out, WuBuBallMoECache **out_cache);
int    wubu_ball_moe_forward_loops(WuBuBallMoE *m, const double *x, size_t T,
                                   uint32_t n_loops, double *out,
                                   WuBuBallMoECache **out_cache,
                                   WuBuBallMoELoopStats *stats);
int    wubu_ball_moe_forward_nested(WuBuBallMoE *m, const double *x, size_t T,
                                    uint32_t n_loops, uint32_t nest_depth,
                                    double *out, WuBuBallMoELoopStats *stats);
uint32_t wubu_ball_moe_microbatch_loops(const WuBuBallMoE *m, uint64_t step,
                                        uint32_t microbatch, uint32_t rank,
                                        uint32_t world);
void   wubu_ball_moe_forward_cache_free(WuBuBallMoECache *cache);
int    wubu_ball_moe_backward(WuBuBallMoE *m, const WuBuBallMoECache *cache,
                              const double *d_out, double *dx);
double wubu_ball_moe_loss(WuBuBallMoE *m, const double *x, const double *target,
                          size_t T);
uint64_t wubu_ball_moe_cache_routed_count(const WuBuBallMoECache *cache);

/* ---- Load balancing / telemetry ---- */
double wubu_ball_moe_load_cv(const uint64_t *loads, size_t n);
double wubu_ball_moe_maxvio(const uint64_t *loads, size_t n);
int    wubu_ball_moe_update_router_bias(WuBuBallMoE *m);
const WuBuBallMoEStats *wubu_ball_moe_stats(const WuBuBallMoE *m);

/* ---- Live expert lifecycle ---- */
int  wubu_ball_moe_split_expert(WuBuBallMoE *m, uint32_t src, uint64_t seed,
                                int32_t *out_new_index);
int  wubu_ball_moe_merge_experts(WuBuBallMoE *m, uint32_t keep, uint32_t absorb);
int  wubu_ball_moe_graft_expert(WuBuBallMoE *m, uint32_t dst,
                                const double *w1, const double *b1,
                                const double *w2, const double *b2,
                                const double *prototype);
void wubu_ball_moe_set_frozen(WuBuBallMoE *m, uint32_t idx, bool frozen);

/* ---- Throughput / load-balance benchmark ---- */
int  wubu_ball_moe_benchmark(WuBuBallMoE *m, const double *x, size_t T,
                             size_t repeats, WuBuBallMoEBenchResult *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_BALL_MOE_H */