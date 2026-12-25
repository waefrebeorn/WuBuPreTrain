/*
 * wubu_ball_attn.h -- Modular Atomic Poincare Ball Attention (WuBu).
 *
 * Self-contained causal sliding-window attention block on a product of Poincare
 * balls B_{c_attn}^{d_h}. Supports:
 *   - bounded smooth learnable curvature c_attn via sigmoid reparameterization
 *   - learnable per-head inverse temperature beta_h = exp(log_beta_h)
 *   - smooth SO(d_h)-equivariant tangent lift (u -> w = u/sqrt(1+tau||u||^2) -> exp_0)
 *   - exact Klein-Poincare Einstein midpoint aggregation
 *   - causal window W + atomic nested summary ball (rho = nest_decay)
 *   - exact analytical backward (including BPTT through k_nest/v_nest)
 *   - clean Euclidean sliding-window scaled dot-product baseline
 *   - O(W) recurrent ring-buffer state matching the sequence forward
 */
#ifndef WUBU_BALL_ATTN_H
#define WUBU_BALL_ATTN_H

#include <stddef.h>
#include <stdint.h>

#ifndef WUBU_BALL_ATTN_MAX_HEADS
#define WUBU_BALL_ATTN_MAX_HEADS 64u
#endif

typedef struct {
    uint32_t attn_window;   /* 0 = off, >0 = causal window W */
    uint32_t n_heads;
    uint32_t d_head;
    uint32_t d_model;
    double   c_min;
    double   c_max;
    double   tangent_beta;
    double   nest_decay;
    int      euclidean_mode;   /* 0 = Poincare ball attention, 1 = matched Euclidean */
    int      qk_norm;          /* 0 = off, 1 = per-head RMS QK-Norm before lift/score */
    double   score_softcap;    /* 0 = off, >0 = cap * tanh(score / cap) before softmax */
    const float *qk_scale;     /* optional [n_heads] learnable QK-Norm scale (NULL -> 1.0) */
    double  *d_qk_scale;       /* optional [n_heads] gradient accum for qk_scale in backward */
    int      attn_diff;        /* 0 = off, 1 = Differential Transformer paired-head subtraction (W2500-0334) */
    const float *diff_lambda;  /* optional [n_heads/2] learnable raw lambda logits (sigmoid) */
    double  *d_diff_lambda;    /* optional [n_heads/2] gradient accum for diff_lambda in backward */
    uint32_t kv_groups;        /* 0 or n_heads = MHA; 1..n_heads-1 (dividing n_heads) = GQA (W2500-0256) */
    int      hyp_evict;        /* 0 = fixed rho; 1 = hyperbolic-distance KV eviction score (W2500-1452) */
    double   mix_scale;        /* <=0 means 1.0; >0 scales attn output (W2500-1355) */
    double  *d_mix_scale;      /* optional scalar gradient accum for mix_scale in backward */
} WuBuBallAttnCfg;

/* Per-schedule-slot O(W) recurrent state (ring buffer + nested summary ball). */
typedef struct {
    float   *k_ring;     /* [W * D] */
    float   *v_ring;     /* [W * D] */
    float   *k_nest;     /* [D] */
    float   *v_nest;     /* [D] */
    uint32_t count;      /* tokens processed into this slot */
    uint32_t nest_count; /* number of evictions folded into the nested ball */
} WuBuBallAttnSlotState;

typedef struct WuBuBallAttnCache WuBuBallAttnCache;

double wubu_ball_attn_curvature(double c_min, double c_max, double alpha_c);
double wubu_ball_attn_curvature_deriv(double c_min, double c_max, double alpha_c);

int  wubu_ball_attn_slot_init(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg);
void wubu_ball_attn_slot_reset(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg);
void wubu_ball_attn_slot_free(WuBuBallAttnSlotState *st);

int  wubu_ball_attn_forward(const WuBuBallAttnCfg *cfg,
                            const float *x, const float *ln_w,
                            const float *w_q, const float *w_k,
                            const float *w_v, const float *w_o,
                            const float *alpha_c, const float *log_beta,
                            size_t T, float *out, double *out_max_bn2,
                            WuBuBallAttnCache **out_cache);

void wubu_ball_attn_backward(const WuBuBallAttnCfg *cfg,
                             const WuBuBallAttnCache *cache,
                             const float *d_out, size_t T,
                             float *dx_acc,
                             const float *w_q, const float *w_k,
                             const float *w_v, const float *w_o,
                             double *d_ln_w,
                             double *d_w_q, double *d_w_k,
                             double *d_w_v, double *d_w_o,
                             double *d_alpha_c, double *d_log_beta);

void wubu_ball_attn_cache_free(WuBuBallAttnCache *cache);

int  wubu_ball_attn_step(const WuBuBallAttnCfg *cfg,
                         WuBuBallAttnSlotState *st,
                         const float *x, const float *ln_w,
                         const float *w_q, const float *w_k,
                         const float *w_v, const float *w_o,
                         const float *alpha_c, const float *log_beta,
                         float *out, double *out_max_bn2);

/* Span-aware masked Poincare Ball Attention forward (OMNI-022 / OMNI-034 / OMNI-007).
 * attn_mask is an optional [T * T] binary matrix (1 = query q may attend to key k,
 * 0 = blocked). When attn_mask is NULL, falls back to full causal masking (k <= q). */
int  wubu_ball_attn_forward_masked(const WuBuBallAttnCfg *cfg,
                                   const float *x, const float *ln_w,
                                   const float *w_q, const float *w_k,
                                   const float *w_v, const float *w_o,
                                   const float *alpha_c, const float *log_beta,
                                   const uint8_t *attn_mask,
                                   size_t T, float *out, double *out_max_bn2);

#endif /* WUBU_BALL_ATTN_H */
