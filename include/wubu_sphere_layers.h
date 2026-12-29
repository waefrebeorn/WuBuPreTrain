/*
 * wubu_sphere_layers.h -- WuBu nested sphere layers.
 *
 * Each WuBu nesting shell is a layer in a stack, advanced by a basic
 * animation-logic update (phase, radial spring, Mobius displacement).
 *
 * Equivariant interacting-particle swarm dynamics on the Poincare ball follow
 * the diastasis-based swarm of arXiv:2612.09932: pairwise
 *   D_nu(x, y) = 2 nu log cosh d_c(x, y)
 * is invariant under the Mobius automorphism group, so the discrete update
 *   x_i <- exp_{x_i}(eta * sum_j grad_i D_nu)
 * commutes with Mobius isometries (displacements are equivariant).
 *
 * Exact Poincare <-> hyperboloid <-> proper-velocity isometries
 * (arXiv:2609.28248) transfer a representation learned in one model without
 * retraining, and the origin tangent map transfers Euclidean particle-ball
 * physics to the ball.
 *
 * Per-layer async learning mirrors the bounded one-step delayed gradient
 * pipeline (PipeDream-2BW, arXiv:2606.30634, commit ecdfc19): layer updates
 * use the previous step's gradient while the next forward pass is computed,
 * so layers overlap without a barrier.  The delayed merge applies the
 * optimizer-agnostic Error Feedback correction of arXiv:2606.30634 eq. (1):
 * a persistent stale-gradient error buffer accumulates the residual
 * u_{t-1} - u_{t-2} and adds it to the delayed update, giving
 * x_{t+1} = x_t - 2 u_{t-1} + u_{t-2}.
 * wubu_sphere_stack_init_from_chain()
 * runs the nesting chain at WUBU_MAX_SHELLS shells (one shell == one layer)
 * and wubu_sphere_stack_{async,sync}_merge() learn the per-layer shell radii
 * from observed layer statistics inside the same ball closure.
 *
 * Every intermediate is kept inside the closure c * ||x||^2 < 1 and the
 * configured squared-norm ceiling (default 0.80).
 */
#ifndef WUBU_SPHERE_LAYERS_H
#define WUBU_SPHERE_LAYERS_H

#include <stddef.h>
#include <stdint.h>

#include "wubu_ball_linsep.h"
#include "wubu_space.h"

#define WUBU_SPHERE_MAX_LAYERS    8u
#define WUBU_SPHERE_MAX_DIM       64u
#define WUBU_SPHERE_MAX_PARTICLES 64u
#define WUBU_SPHERE_DEFAULT_MAX_BN2 0.80

typedef struct {
    uint32_t n_layers;
    uint32_t dim;
    double   c;                 /* Poincare curvature (> 0) */
    double   max_bn2;           /* squared-norm closure ceiling, <= 0.80 */
    double   shell_r2[WUBU_SPHERE_MAX_LAYERS];   /* target shell squared radii */
    double   anim_gain;         /* animation spring gain */
    double   anim_damping;      /* animation velocity damping */
    double   anim_step;         /* animation Euler step */
    double   anim_speed;        /* per-layer phase angular rate */
    double   shell_beta;        /* shell activation sharpness */
    double   encode_gain;       /* per-layer rotation gain for encoding */
    double   async_lr;          /* one-step delayed per-layer learning rate */
    double   async_ef;          /* Error Feedback coefficient for delayed merge */
} WuBuSphereStackCfg;

typedef struct {
    WuBuSphereStackCfg cfg;
    double pos[WUBU_SPHERE_MAX_LAYERS][WUBU_SPHERE_MAX_DIM];
    double vel[WUBU_SPHERE_MAX_LAYERS][WUBU_SPHERE_MAX_DIM];
    double phase[WUBU_SPHERE_MAX_LAYERS];
    double est_r2[WUBU_SPHERE_MAX_LAYERS];
    double grad_pending[WUBU_SPHERE_MAX_LAYERS];
    double grad_delay[WUBU_SPHERE_MAX_LAYERS];
    double grad_applied[WUBU_SPHERE_MAX_LAYERS]; /* last applied merge gradient */
    double grad_error[WUBU_SPHERE_MAX_LAYERS];   /* EF stale-gradient error buffer */
    double obs_r2[WUBU_SPHERE_MAX_LAYERS];   /* observed per-layer squared radius */
    double learn_r2[WUBU_SPHERE_MAX_LAYERS]; /* merged learned shell squared radius */
    uint64_t layer_steps[WUBU_SPHERE_MAX_LAYERS];
    uint64_t step_count;
    double max_bn2;
} WuBuSphereStack;

/* Per-layer report from one sphere-stack merge step. */
typedef struct {
    uint32_t n_layers;
    double   layer_loss[WUBU_SPHERE_MAX_LAYERS];
    double   total_loss;
    double   max_bn2;
} WuBuSphereStepReport;

/* Nested-shell recognizer/prototype router.  Queries are encoded by the
 * sphere stack and classified with the Poincare-ball linear-separability
 * feature/argmin path (packed class hyperplanes). */
typedef struct {
    const WuBuSphereStack *stack;
    WuBuBallLinsep         bl;
    uint32_t               registered;
    uint32_t               n_classes;
    uint64_t               classifications;
    uint64_t               routes;
    double                 max_bn2;
} WuBuSphereRecognizer;

typedef struct {
    uint32_t dim;
    double   c;                 /* Poincare curvature (> 0) */
    double   nu;                /* diastasis exponent (> 0) */
    double   step;              /* swarm Euler step */
    double   attraction;        /* attractive diastasis coupling */
    double   repulsion;         /* repulsive diastasis coupling */
    double   origin_prior;      /* origin regularizer (breaks equivariance if > 0) */
    double   max_bn2;           /* squared-norm closure ceiling */
    double   max_force;         /* tangent force norm cap */
} WuBuSphereSwarmCfg;

typedef struct {
    WuBuSphereSwarmCfg cfg;
    uint32_t n_particles;
    double *pos;                /* [n_particles * dim] points in B_c^dim */
    double *vel;                /* [n_particles * dim] tangent velocities */
    double  max_bn2;
    uint64_t steps;
} WuBuSphereSwarm;

typedef struct {
    uint32_t n_particles;
    uint32_t dim;
    double   step;
    double   spring;
    double   damping;
    double  *pos;
    double  *vel;
} WuBuSphereEuclid;

/* Stack of nesting shells (one shell == one layer). */
void wubu_sphere_stack_default_cfg(WuBuSphereStackCfg *cfg, uint32_t dim,
                                   uint32_t n_layers, const double *shell_r2);
int  wubu_sphere_stack_init(WuBuSphereStack *stack,
                            const WuBuSphereStackCfg *cfg, uint64_t seed);
int  wubu_sphere_stack_animate_layer(WuBuSphereStack *stack, uint32_t layer);
int  wubu_sphere_stack_encode(const WuBuSphereStack *stack, const double *x,
                              double *out, double *activations);
int  wubu_sphere_stack_async_step(WuBuSphereStack *stack, double *out_loss);
int  wubu_sphere_stack_sync_step(WuBuSphereStack *stack, double *out_loss);

/* Build the sphere stack from a WuBuNestingChain shell chain (one shell per
 * layer, WUBU_MAX_SHELLS is supported) and learn per-layer shell radii from
 * observed layer statistics with a one-step delayed merge. */
int  wubu_sphere_stack_init_from_chain(WuBuSphereStack *stack,
                                       const WuBuNestingChain *chain,
                                       uint32_t dim, double max_bn2,
                                       uint64_t seed);
int  wubu_sphere_stack_observe(WuBuSphereStack *stack, const double *layer_r2);
int  wubu_sphere_stack_async_merge(WuBuSphereStack *stack,
                                   WuBuSphereStepReport *report);
int  wubu_sphere_stack_sync_merge(WuBuSphereStack *stack,
                                  WuBuSphereStepReport *report);

/* Nested-shell classification and hierarchical prototype routing. */
int  wubu_sphere_recognizer_init(WuBuSphereRecognizer *rec,
                                 const WuBuSphereStack *stack,
                                 uint32_t n_classes, uint32_t n_features,
                                 const char *seed);
void wubu_sphere_recognizer_free(WuBuSphereRecognizer *rec);
int  wubu_sphere_recognizer_register(WuBuSphereRecognizer *rec,
                                     const double *points, const int *labels,
                                     uint32_t n_samples, double ridge);
int  wubu_sphere_recognizer_classify(WuBuSphereRecognizer *rec,
                                     const double *x, double *feat_out,
                                     double *scores_out);
int  wubu_sphere_recognizer_route(WuBuSphereRecognizer *rec, const double *x,
                                  double *feat_out, double *scores_out);

/* Equivariant interacting-particle swarm on the Poincare ball. */
void wubu_sphere_swarm_default_cfg(WuBuSphereSwarmCfg *cfg, uint32_t dim,
                                   double c);
int  wubu_sphere_swarm_init(WuBuSphereSwarm *swarm,
                            const WuBuSphereSwarmCfg *cfg,
                            uint32_t n_particles,
                            const double *initial_positions);
void wubu_sphere_swarm_free(WuBuSphereSwarm *swarm);
int  wubu_sphere_swarm_step(WuBuSphereSwarm *swarm);
int  wubu_sphere_mobius_isometry(double c, const double *a,
                                 const double *rot, const double *x,
                                 uint32_t dim, double *out);

/* Exact model isometries and Euclidean -> ball representation transfer. */
int    wubu_sphere_poincare_to_hyperboloid(double c, const double *x,
                                           uint32_t dim, double *y);
int    wubu_sphere_hyperboloid_to_poincare(double c, const double *y,
                                           uint32_t dim, double *x);
int    wubu_sphere_poincare_to_proper_velocity(double c, const double *x,
                                               uint32_t dim, double *u);
int    wubu_sphere_proper_velocity_to_poincare(double c, const double *u,
                                               uint32_t dim, double *x);
double wubu_sphere_hyperboloid_distance(double c, const double *y1,
                                        const double *y2, uint32_t dim);
int    wubu_sphere_euclid_to_poincare(double c, const double *z,
                                      uint32_t dim, double *x);
int    wubu_sphere_euclid_step(WuBuSphereEuclid *e);

#endif /* WUBU_SPHERE_LAYERS_H */
