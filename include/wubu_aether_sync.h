/*
 * wubu_aether_sync.h -- Multi-pool AetherHub synchronization with DiLoCo-style
 * outer momentum and geodesic (Plato's Key) manifold absorption.
 *
 * Inner pools run a configurable number of local steps on their own replicas
 * and push a tangent-space pseudo-gradient delta.  The outer step performs
 * Nesterov momentum in the tangent space of the shared Poincare ball and
 * absorbs the aggregated consensus through the geodesic exponential map (plus
 * an Einstein-midpoint consensus term), never through Euclidean averaging.
 *
 * Every curvature, radius, step size, momentum, staleness decay, pool weight,
 * pool speed, cluster threshold and communication budget lives in a
 * caller-supplied configuration struct or tensor.  Nothing here hardcodes a
 * manifold constant or optimizer hyperparameter.
 *
 * Checkpoint-level donor absorption delegates to the progressive grafting
 * engine in wubu_plato_absorb.h (wubu_absorb_graft_init/step and
 * wubu_absorb_dist), and runtime checkpoint alignment delegates to
 * wubu_absorb_runtime_hook.
 */
#ifndef WUBU_AETHER_SYNC_H
#define WUBU_AETHER_SYNC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_plato_absorb.h"
#include "wubu_riemann_opt.h"

typedef struct {
    size_t   n_pools;           /* heterogeneous worker pools                  */
    uint32_t dim;               /* parameter dimension                         */
    size_t   inner_steps;       /* H local steps between outer sync rounds     */
    size_t   n_tokens_per_step; /* tokens consumed per local step              */
    double   curvature;         /* shared Poincare-ball curvature (> 0)        */
    double   max_bn2;           /* interior bound: c * ||x||^2 <= max_bn2      */
    double   inner_lr;          /* local Riemannian step size (> 0)            */
    double   outer_lr;          /* outer geodesic step scale (> 0)             */
    double   momentum;          /* Nesterov momentum in [0, 1)                  */
    double   staleness_decay;   /* per-round effective-weight decay (>= 0)     */
    double   consensus_blend;   /* Einstein-midpoint blend in [0, 1]           */
    double   max_tangent_norm;  /* Riemannian tangent clip at each local step  */
    double   local_noise;       /* per-pool data noise scale (heterogeneity)   */
    double   speed_spread;      /* max compute-speed spread (>= 1)             */
    double   donor_lr;          /* geodesic graft step size for donor merge    */
    double   donor_forget_tol;  /* graft anchor-loss tolerance (>= 0)          */
    size_t   donor_steps;       /* graft steps per donor checkpoint            */
    double   eps;               /* numerical stability floor (> 0)             */
    double   bpc_scale;         /* held-out loss -> bits-per-char scale (> 0)  */
    size_t   value_bytes;       /* serialized bytes per parameter value        */
    uint32_t runtime_rows;      /* runtime hook rows (0 => checkpoint auto)    */
    uint32_t runtime_dim;       /* runtime hook dim (0 => checkpoint auto)     */
    bool     runtime_write_back;/* graft aligned runtime rows back to ckpt     */
    uint64_t seed;              /* deterministic initialization seed           */
} WuBuAetherSyncCfg;

typedef struct {
    size_t   id;
    double   weight;        /* config-driven contribution weight            */
    double   speed_scale;   /* relative compute speed (> 0)                 */
    double   staleness;     /* rounds since this pool contributed           */
    bool     online;        /* false => dropped pool, excluded outer step   */
    bool     fresh;         /* true => pseudo-gradient produced this round  */
    uint64_t local_steps;   /* cumulative local steps executed              */
    double  *local;         /* [dim] local Poincare-ball replica            */
    double  *pseudo_grad;   /* [dim] tangent delta at shared checkpoint     */
    double   delta_norm;    /* geodesic distance(shared, local)             */
} WuBuAetherPool;

typedef struct {
    uint32_t          dim;
    double            curvature;
    double           *shared;      /* [dim] shared Poincare-ball checkpoint  */
    double           *velocity;    /* [dim] tangent Nesterov velocity        */
    double           *grad_buf;    /* [dim] scratch: local Euclidean grad    */
    double           *tangent_buf; /* [dim] scratch: Riemannian tangent grad */
    double           *step_buf;    /* [dim] scratch: exp-map direction       */
    double           *next_buf;    /* [dim] scratch: candidate checkpoint    */
    WuBuAetherPool   *pools;       /* [n_pools]                              */
    size_t            n_pools;
    double            max_speed;
    uint64_t          round;
    size_t            stalled_rounds;
    size_t            accepted_updates;
    size_t            dropped_events;
    double            max_bn2_seen;
    bool              initialized;
} WuBuAetherSyncState;

typedef struct {
    size_t active_pools;
    size_t dropped_pools;
    double effective_weight_sum;
    double mean_geodesic_delta;
    double momentum_norm;
    double update_norm;
    double max_bn2;
    bool   advanced;
} WuBuAetherRoundReport;

typedef struct {
    size_t donors;
    size_t accepted_steps;
    size_t rejected_steps;
    double mean_donor_distance_before;
    double mean_donor_distance_after;
    double shared_shift;
    double max_bn2;
    bool   finite;
} WuBuAetherAbsorbReport;

/* Local objective gradient callback: writes Euclidean gradient into grad_out.
 * Returns 0 on success, non-zero on failure. */
typedef int (*WuBuAetherLocalGradFn)(const double *w, size_t dim,
                                     void *ctx, double *grad_out);

/* Allocate a fresh sync state.  pool_weights / pool_speeds are optional
 * [n_pools] tensors; when NULL every pool gets unit weight and unit speed. */
int  wubu_aether_sync_init(WuBuAetherSyncState *st,
                           const double *shared,
                           const WuBuAetherSyncCfg *cfg,
                           const double *pool_weights,
                           const double *pool_speeds);
void wubu_aether_sync_free(WuBuAetherSyncState *st);

/* Mark a pool online/offline.  Going offline excludes it from the next outer
 * step without stalling; coming online resets the replica to the shared
 * checkpoint so the pool re-enters cleanly. */
int  wubu_aether_sync_set_pool_online(WuBuAetherSyncState *st,
                                      size_t pool_idx, bool online);
int  wubu_aether_sync_resume_pool(WuBuAetherSyncState *st, size_t pool_idx);

/* Run H local Riemannian steps on one pool and record its tangent
 * pseudo-gradient delta relative to the shared checkpoint. */
int  wubu_aether_sync_run_local(WuBuAetherSyncState *st,
                                const WuBuAetherSyncCfg *cfg,
                                size_t pool_idx,
                                WuBuAetherLocalGradFn fn,
                                void *ctx);

/* Outer step: effective-weight aggregation, Nesterov momentum, Einstein
 * midpoint consensus and geodesic absorption into the shared checkpoint.
 * Every online replica is then broadcast back to the shared checkpoint
 * (DiLoCo/SNOO fast-weight sync), so the next round's pseudo-gradient measures
 * only that round's local trajectory rather than accumulated prior drift. */
int  wubu_aether_sync_outer_step(WuBuAetherSyncState *st,
                                 const WuBuAetherSyncCfg *cfg,
                                 WuBuAetherRoundReport *report);

/* Bytes communicated per token for DiLoCo one-shot push+broadcast vs per-step
 * synchronous exchange across the active pools. */
int  wubu_aether_sync_comms(const WuBuAetherSyncCfg *cfg, size_t active_pools,
                            double *diloco_bytes_per_token,
                            double *sync_bytes_per_token);

/* Absorb donor checkpoints into a shared Poincare-ball vector through the
 * progressive geodesic grafting engine in wubu_plato_absorb.h. */
int  wubu_aether_absorb_donors(double *shared, uint32_t dim,
                               const double *donors, size_t n_donors,
                               const WuBuAetherSyncCfg *cfg,
                               WuBuAetherAbsorbReport *report);

/* Runtime checkpoint-level wrapper around wubu_absorb_runtime_hook. */
int  wubu_aether_sync_runtime_absorb(const char *student_ckpt,
                                     const char *teacher_ckpt,
                                     const char *out_ckpt,
                                     const WuBuAetherSyncCfg *cfg,
                                     WuBuAbsorbRuntimeReport *report);

/* c * ||x||^2 and finiteness helpers used by callers and gates. */
double wubu_aether_sync_bn2(const double *x, uint32_t dim, double curvature);
bool   wubu_aether_sync_vec_finite(const double *x, size_t dim);

#endif /* WUBU_AETHER_SYNC_H */