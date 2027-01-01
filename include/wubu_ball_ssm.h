/*
 * wubu_ball_ssm.h -- Self-contained hyperbolic state-space and hybrid
 * recurrent-attention primitives for WuBu.
 *
 * The module is tensor/config driven: geometry parameters, selective gates,
 * contraction/decay ranges, attention mixing, and rotary context scaling all
 * come from WuBuBallSsmCfg or caller-owned tensors. It contains no global
 * hyperparameters or mutable state.
 */
#ifndef WUBU_BALL_SSM_H
#define WUBU_BALL_SSM_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t dim;
    uint32_t chunk_size;          /* 0 means one full-sequence scan */
    double curvature;             /* active Poincare compression scale */
    double curvature_min;         /* phase-zero annealed curvature */
    double curvature_max;         /* phase-one annealed curvature */
    double max_norm_ratio;        /* interior radius bound in (0, 1) */
    double eps;                   /* numerical floor */
    double contraction_min;       /* selective contraction floor */
    double contraction_max;       /* selective contraction ceiling */
    double decay_min;             /* selective decay floor */
    double decay_max;             /* selective decay ceiling */
    double state_clip;            /* tangent state norm ceiling */
    double output_gain;           /* scalar output scale */
    double tangent_scale;         /* tangent-to-ball output scale */
    double param_init_scale;      /* deterministic random parameter scale */
    double param_init_bias;       /* deterministic random bias center */
    double delta_rate;            /* default DeltaNet interpolation rate */
    double householder_gate;      /* default Householder reflection gate */
    uint32_t attention_window;    /* causal local attention horizon */
    double attention_mix;         /* 0 = SSM, 1 = local attention */
    double attention_temperature; /* local attention softmax temperature */
    double attention_sink;        /* additive logit for zero-value sink */
    double rope_base;             /* base rotary period */
    double ntk_scale;             /* NTK-aware frequency scale */
    double yarn_extrapolation;    /* YaRN blend in [0, 1] */
    double yarn_beta_fast;        /* short-wavelength ramp edge */
    double yarn_beta_slow;        /* long-wavelength ramp edge */
    double train_context;         /* calibrated training context */
    double max_context;           /* target extended context */
} WuBuBallSsmCfg;

typedef struct {
    const double *contraction_w;  /* [dim] */
    const double *contraction_b;  /* [dim] */
    const double *decay_w;        /* [dim] */
    const double *decay_b;        /* [dim] */
    const double *gate_w;         /* [dim] */
    const double *gate_b;         /* [dim] */
    const double *in_w;           /* [dim] */
    const double *in_b;           /* [dim] */
} WuBuBallSsmParams;

typedef struct {
    double *contraction_w;
    double *contraction_b;
    double *decay_w;
    double *decay_b;
    double *gate_w;
    double *gate_b;
    double *in_w;
    double *in_b;
} WuBuBallSsmParamSet;

typedef struct {
    double *contraction_w;
    double *contraction_b;
    double *decay_w;
    double *decay_b;
    double *gate_w;
    double *gate_b;
    double *in_w;
    double *in_b;
} WuBuBallSsmGrad;

typedef struct {
    uint32_t dim;
    double  *tangent;             /* [dim], recurrent tangent state */
    double   norm;                /* last tangent norm */
    size_t   steps;
    uint64_t position;
} WuBuBallSsmState;

typedef struct {
    double elapsed_seconds;
    double tokens_per_second;
    size_t state_bytes;
    size_t tokens;
} WuBuBallSsmBenchReport;

/* Nested multi-ball recurrence: K Poincare balls with learned radii
 * (curvatures c_k) sharing one tangent recurrence, combined by softmax gating
 * over the per-ball outputs.  balls == 1 is the existing single ball. */
#define WUBU_BALL_SSM_MAX_NESTED 8u

typedef struct {
    uint32_t balls;             /* K, 1..WUBU_BALL_SSM_MAX_NESTED */
    const double *curvature;    /* [K] learned ball curvatures c_k > 0 */
    const double *gate_logits;  /* [K] softmax gating logits over balls */
} WuBuBallSsmNested;

void wubu_ball_ssm_default_cfg(WuBuBallSsmCfg *cfg, uint32_t dim);
int  wubu_ball_ssm_cfg_validate(const WuBuBallSsmCfg *cfg);

int  wubu_ball_ssm_params_init(const WuBuBallSsmCfg *cfg,
                               WuBuBallSsmParamSet *set, uint64_t seed);
void wubu_ball_ssm_params_free(WuBuBallSsmParamSet *set);
WuBuBallSsmParams wubu_ball_ssm_params_view(const WuBuBallSsmParamSet *set);

double wubu_ball_ssm_curvature_phase(const WuBuBallSsmCfg *cfg, double phase);
int wubu_ball_ssm_exp0(const WuBuBallSsmCfg *cfg,
                       const double *tangent, double *ball);
int wubu_ball_ssm_log0(const WuBuBallSsmCfg *cfg,
                       const double *ball, double *tangent);
int wubu_ball_ssm_clamp(const WuBuBallSsmCfg *cfg, double *ball);
double wubu_ball_ssm_distance(const WuBuBallSsmCfg *cfg,
                              const double *left, const double *right);
int wubu_ball_ssm_mobius_add(const WuBuBallSsmCfg *cfg,
                             const double *left, const double *right,
                             double *out);
double wubu_ball_ssm_clip_tangent(const WuBuBallSsmCfg *cfg, double *tangent);

int wubu_ball_ssm_affine_coefficients(const WuBuBallSsmCfg *cfg,
                                      const WuBuBallSsmParams *params,
                                      const double *x,
                                      double *a, double *u,
                                      double *contraction, double *decay,
                                      double *gate);

int  wubu_ball_ssm_state_init(WuBuBallSsmState *state,
                              const WuBuBallSsmCfg *cfg);
void wubu_ball_ssm_state_reset(WuBuBallSsmState *state,
                               const WuBuBallSsmCfg *cfg);
void wubu_ball_ssm_state_free(WuBuBallSsmState *state);
size_t wubu_ball_ssm_state_bytes(const WuBuBallSsmCfg *cfg);

int wubu_ball_ssm_step(const WuBuBallSsmCfg *cfg,
                       const WuBuBallSsmParams *params,
                       WuBuBallSsmState *state,
                       const double *x, double *out_ball);
int wubu_ball_ssm_forward_recurrent(const WuBuBallSsmCfg *cfg,
                                    const WuBuBallSsmParams *params,
                                    const double *x, size_t tokens,
                                    WuBuBallSsmState *state,
                                    double *out);
int wubu_ball_ssm_parallel_scan(const WuBuBallSsmCfg *cfg,
                                const double *a, const double *u,
                                size_t tokens, const double *initial_tangent,
                                double *sequence_tangent,
                                double *final_tangent);
int wubu_ball_ssm_forward_parallel(const WuBuBallSsmCfg *cfg,
                                   const WuBuBallSsmParams *params,
                                   const double *x, size_t tokens,
                                   const double *initial_tangent,
                                   double *out,
                                   double *final_tangent);

int wubu_ball_ssm_backward(const WuBuBallSsmCfg *cfg,
                           const WuBuBallSsmParams *params,
                           const double *x, size_t tokens,
                           const double *initial_tangent,
                           const double *target, double *grad_x,
                           double *grad_initial_tangent, double *loss_out);

/* Full reverse-mode pass that additionally accumulates gradients for the
 * contraction/decay/gate/input affine tensors.  grad_params may be NULL to
 * reproduce wubu_ball_ssm_backward exactly.  Each gradient array is
 * accumulated (not overwritten) and is length cfg->dim. */
int wubu_ball_ssm_backward_full(const WuBuBallSsmCfg *cfg,
                                const WuBuBallSsmParams *params,
                                const double *x, size_t tokens,
                                const double *initial_tangent,
                                const double *target, double *grad_x,
                                double *grad_initial_tangent, double *loss_out,
                                WuBuBallSsmGrad *grad_params);
int wubu_ball_ssm_central_fd_grad(const WuBuBallSsmCfg *cfg,
                                  const WuBuBallSsmParams *params,
                                  const double *x, size_t tokens,
                                  const double *initial_tangent,
                                  const double *target, double fd_eps,
                                  double *grad_x, double *loss_out);

int wubu_ball_ssm_deltanet_step(const WuBuBallSsmCfg *cfg,
                                double *ball_state,
                                const double *ball_target, double beta);
int wubu_ball_ssm_householder_reflect(const WuBuBallSsmCfg *cfg,
                                      const double *normal_tangent,
                                      const double *in_tangent,
                                      double gate, double *out_tangent);
int wubu_ball_ssm_householder_state(const WuBuBallSsmCfg *cfg,
                                    double *state, size_t rows, size_t cols,
                                    const double *normal_tangent, double gate);

double wubu_ball_ssm_rope_frequency(const WuBuBallSsmCfg *cfg,
                                    uint32_t pair, uint32_t pairs);
int wubu_ball_ssm_gyrorope_tangent(const WuBuBallSsmCfg *cfg,
                                   const double *in_tangent, uint64_t position,
                                   double *out_tangent);
int wubu_ball_ssm_gyrorope_ball(const WuBuBallSsmCfg *cfg,
                                const double *in_ball, uint64_t position,
                                double *out_ball);

int wubu_ball_ssm_local_attention(const WuBuBallSsmCfg *cfg,
                                  const double *x, size_t tokens,
                                  double *out);
int wubu_ball_ssm_hybrid_forward(const WuBuBallSsmCfg *cfg,
                                 const WuBuBallSsmParams *params,
                                 const double *x, size_t tokens,
                                 WuBuBallSsmState *state, double *out);

int wubu_ball_ssm_stream_benchmark(const WuBuBallSsmCfg *cfg,
                                   const WuBuBallSsmParams *params,
                                   const double *x, size_t tokens,
                                   size_t repeats,
                                   WuBuBallSsmBenchReport *report);

/* Golden nesting chain: c_k = base * phi^(k - (K-1)/2) for K > 1 and
 * c_0 = base for K == 1 (bit-identical single-ball default).  scale_k is the
 * paired Poincare scale 1/sqrt(c_k) so the invariant c_k * s_k^2 == 1 holds
 * for every ball.  Returns 0 when the invariant is asserted, -1 otherwise. */
int wubu_ball_ssm_golden_chain(double base_curvature, uint32_t balls,
                               double *curvature, double *scale);

/* Validate the paired golden invariant c_k * s_k^2 == 1 (|err| <= 1e-12) for
 * K curvatures and scales.  Returns 0 when every pair holds, -1 otherwise.
 * wubu_ball_ssm_golden_chain asserts its constructed chain through this. */
int wubu_ball_ssm_golden_invariant_check(const double *curvature,
                                         const double *scale, uint32_t balls);

/* Nested K-ball forward: recurrence in the tangent chart followed by a
 * per-ball exponential map at curvature c_k (with that ball's boundary clamp)
 * and a softmax-weighted mixture of the K ball outputs. */
int wubu_ball_ssm_nested_forward(const WuBuBallSsmCfg *cfg,
                                 const WuBuBallSsmParams *params,
                                 const WuBuBallSsmNested *nested,
                                 const double *x, size_t tokens,
                                 double *out);

/* Single-token nested K-ball step: identical per-token math to
 * wubu_ball_ssm_nested_forward, carrying the tangent recurrence in *state. */
int wubu_ball_ssm_nested_step(const WuBuBallSsmCfg *cfg,
                              const WuBuBallSsmParams *params,
                              const WuBuBallSsmNested *nested,
                              WuBuBallSsmState *state,
                              const double *x, double *out);

/* Analytic reverse-mode pass for the nested recurrence.  Accumulates into
 * grad_curvature[K] and grad_gate_logits[K] when non-NULL and into
 * grad_params when non-NULL, mirroring wubu_ball_ssm_backward_full. */
int wubu_ball_ssm_nested_backward_full(const WuBuBallSsmCfg *cfg,
                                       const WuBuBallSsmParams *params,
                                       const WuBuBallSsmNested *nested,
                                       const double *x, size_t tokens,
                                       const double *target, double *grad_x,
                                       double *grad_curvature,
                                       double *grad_gate_logits,
                                       double *loss_out,
                                       WuBuBallSsmGrad *grad_params);

#endif /* WUBU_BALL_SSM_H */
