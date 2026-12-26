/*
 * wubu_elastic_loop.h -- Elastic Latent Recurrence + Last-Loop KV Cache +
 * Rank-H Householder Gated DeltaProduct (GDP) SLERM + relu2 FFN.
 *
 * Lifts Dory2.0's looped recurrent-core architecture onto WuBu's Poincare
 * ball:
 *   - 3-stage Prelude / Recurrent-Core / Coda loop topology
 *   - loop-step conditioning + low-rank tangent loop adapter
 *   - Mobius input-injection mixing
 *   - last-loop KV cache (KV stored only on the final loop)
 *   - rank-H Householder GDP recurrence with exact analytical backward
 *   - squared-ReLU (relu2) FFN with exact backward
 */
#ifndef WUBU_ELASTIC_LOOP_H
#define WUBU_ELASTIC_LOOP_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define WUBU_ELASTIC_MAX_LOOPS 8u
#define WUBU_ELASTIC_MAX_GDP_RANK 4u

typedef enum {
    WUBU_KV_CACHE_FULL = 0,
    WUBU_KV_CACHE_LAST = 1
} WuBuKvCacheMode;

typedef enum {
    WUBU_ELASTIC_FFN_SWIGLU = 0,
    WUBU_ELASTIC_FFN_RELU2  = 1
} WuBuElasticFfnAct;

typedef struct {
    uint32_t n_input_layers;     /* prelude stage */
    uint32_t n_recurrent_layers; /* recurrent core (looped) */
    uint32_t n_output_layers;    /* coda stage */
    uint32_t n_loops;            /* elastic test-time compute depth (1..N) */
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t n_heads;
    uint32_t kv_heads;
    uint32_t kv_head_dim;
    uint32_t adapter_rank;       /* low-rank tangent loop adapter */
    uint32_t gdp_rank;           /* Householder rank H (1..4) */
    uint32_t ffn_act;            /* WuBuElasticFfnAct */
    double   curvature;
    double   max_norm_ratio;
    double   layer_scale;
} WuBuElasticLoopCfg;

typedef struct {
    uint32_t n_loops;
    size_t   kv_full_elems;
    size_t   kv_last_elems;
    double   kv_reduction;
    double   max_bn2;
    double   final_radius;
    double   adapter_norm;
} WuBuElasticLoopStats;

typedef struct WuBuElasticLoop WuBuElasticLoop;

void wubu_elastic_loop_default_cfg(WuBuElasticLoopCfg *cfg);
WuBuElasticLoop *wubu_elastic_loop_new(const WuBuElasticLoopCfg *cfg, uint64_t seed);
void wubu_elastic_loop_free(WuBuElasticLoop *el);

/* Poincare ball exp_0 / log_0 (curvature c). */
int wubu_elastic_exp0(const float *v, uint32_t dim, double c,
                      double max_norm_ratio, float *x);
int wubu_elastic_log0(const float *x, uint32_t dim, double c, float *v);

/* Mobius input-injection mixing:
 *   out = exp_0(alpha * log_0(h_k) + beta * log_0(h_0)). */
int wubu_elastic_mobius_mix(const float *h_k, const float *h_0,
                            float alpha, float beta, uint32_t dim,
                            double c, double max_norm_ratio, float *out);

/* Loop mixing schedule: alpha_k = 1/(k+2), beta_k = 1 - alpha_k. */
int wubu_elastic_loop_schedule(uint32_t max_loops, float *alpha_out, float *beta_out);

/* Rank-H Householder Gated DeltaProduct step (double precision for exact
 * analytical-vs-finite-difference gradient verification).
 *   S_next = alpha * S_prev * prod_h (I - beta_h k_h k_h^T) + v k_{H-1}^T
 *   o      = S_next q
 * Forward and analytical backward. */
int wubu_gdp_step_forward(const double *S_prev, const double *k, const double *beta,
                          const double *v, double alpha, const double *q,
                          uint32_t d, uint32_t H, double *S_next, double *o);
int wubu_gdp_step_backward(const double *S_prev, const double *k, const double *beta,
                           const double *v, double alpha, const double *q,
                           const double *dO, const double *dS_next,
                           uint32_t d, uint32_t H,
                           double *dS_prev, double *dk, double *dbeta,
                           double *dv, double *dalpha, double *dq);

/* Squared-ReLU FFN: y = W2 * relu(W1 x + b1)^2 + b2 with exact backward. */
void wubu_relu2_ffn_forward(const double *x, const double *w1, const double *b1,
                            const double *w2, const double *b2,
                            size_t d_in, size_t d_ff, double *y);
void wubu_relu2_ffn_backward(const double *x, const double *w1, const double *b1,
                             const double *w2, const double *b2, const double *dy,
                             size_t d_in, size_t d_ff,
                             double *dx, double *dw1, double *db1,
                             double *dw2, double *db2);

/* Elastic loop forward over a token sequence. `out` is the final ball state
 * [T * d_model]. `kv_mode` selects the full-loop or last-loop KV cache. */
int wubu_elastic_loop_forward(WuBuElasticLoop *el,
                              const float *x, uint32_t T,
                              uint32_t n_loops,
                              WuBuKvCacheMode kv_mode,
                              float *out,
                              WuBuElasticLoopStats *stats);

/* Test/training hook: overwrite loop-k conditioning + tangent adapter with a
 * constant value (used to verify loop=1 exactness). */
int wubu_elastic_loop_inject_fill(WuBuElasticLoop *el, uint32_t loop, float value);

#endif /* WUBU_ELASTIC_LOOP_H */