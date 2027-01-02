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

#include "wubu_multihop.h"
#include "wubu_hyp_kv.h"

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
    /* Attention entropy collapse guard (WuBuMath attnentropy/attnfrobenius
     * invariants). Entropy H = -sum p_i log p_i: uniform = log N, one-hot = 0.
     * The floor hinges only rows whose H drops below it; 0/0 disables. */
    double   attn_entropy_floor;  /* per-head entropy floor (nats); <=0 = off */
    double   attn_entropy_weight; /* hinge penalty coefficient; <=0 = off */
    uint32_t hop_hops;         /* 0 = disabled, >0 = causal windowed-graph hops */
    uint32_t hop_edge_window;  /* positions spanned by one graph edge (>0 when hops>0) */
    double   hop_tau;          /* hop softmax temperature (>0) */
    double   hop_geo_scale;    /* squared-distance weight (>=0) */
    double   hop_ball_limit;   /* >0 contracts the message output inside the ball */
    int      agg_gyromid;      /* 0 = tangent-space log_0 value aggregation, 1 = exact weighted gyromidpoint */
    int      linear_attn;      /* 1 = causal ELU+1 linear attention core (replaces windowed softmax) */
    int      hyp_kv_cache;     /* 1 = full-history Poincare KV cache over all retained tokens */
    double   hyp_kv_tau;       /* >0 = fixed score temperature; <=0 = learned per-head 1/beta */
    uint32_t hyp_kv_cap;       /* retained tokens per head (0 = attn_window) */
    /* Fused 2x2 complex-block query projection residual (NULL = off).  The
     * structured weight has D*D/2 floats in wubu_complex_block layout. */
    const float *complex_q;
    double      *d_complex_q;
} WuBuBallAttnCfg;

/* Per-head attention entropy + Frobenius uniformity telemetry.
 *   entropy         mean over (t,h) query rows of H (nats)
 *   frob_uniformity mean over rows of sum_i (p_i - 1/N)^2  (0 at uniform)
 *   collapse_rows   rows in which at least one head fell below the floor
 *   per_head_*      same means split by head */
typedef struct {
    double entropy;
    double frob_uniformity;
    double hinge_sum;
    double hinge_mean;
    size_t rows;
    size_t collapse_rows;
    uint32_t n_heads;
    double per_head_entropy[WUBU_BALL_ATTN_MAX_HEADS];
    double per_head_frob[WUBU_BALL_ATTN_MAX_HEADS];
} WuBuBallAttnEntropy;

/* Single-row entropy and Frobenius uniformity from a probability vector. */
void wubu_ball_attn_row_entropy(const double *p, int nslots,
                                double *out_entropy,
                                double *out_frob_uniformity);

/* Per-schedule-slot O(W) recurrent state (ring buffer + nested summary ball). */
typedef struct {
    float   *k_ring;     /* [W * D] */
    float   *v_ring;     /* [W * D] */
    float   *k_nest;     /* [D] */
    float   *v_nest;     /* [D] */
    float   *lin_kv;     /* [H * DH * DH] ELU+1 linear-attention state */
    float   *lin_z;      /* [H * DH] ELU+1 linear-attention normalizer state */
    uint32_t count;      /* tokens processed into this slot */
    uint32_t nest_count; /* number of evictions folded into the nested ball */
    WuBuHypKvCache *hyp_kv; /* full-history on-ball KV cache (NULL = off) */
} WuBuBallAttnSlotState;

typedef struct WuBuBallAttnCache WuBuBallAttnCache;

/* Telemetry collected by the last forward pass on this cache. */
int  wubu_ball_attn_entropy_stats(const WuBuBallAttnCache *cache,
                                  WuBuBallAttnEntropy *out);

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

int  wubu_ball_attn_slot_compact(WuBuBallAttnSlotState *st,
                                 const WuBuBallAttnCfg *cfg);
int  wubu_ball_attn_slot_reset_schedule(WuBuBallAttnSlotState *st,
                                        const WuBuBallAttnCfg *cfg,
                                        uint32_t step_index,
                                        uint32_t reset_period);
int  wubu_ball_attn_curvature_schedule(const WuBuBallAttnCfg *cfg,
                                       const float *alpha_c,
                                       const float *alpha_c_heads,
                                       size_t n_heads, uint32_t step_index,
                                       uint32_t reset_period, double *c_out);
int  wubu_ball_attn_step_scheduled(const WuBuBallAttnCfg *cfg,
                                   WuBuBallAttnSlotState *st,
                                   const float *alpha_c_heads,
                                   uint32_t step_index, uint32_t reset_period,
                                   const float *x, const float *ln_w,
                                   const float *w_q, const float *w_k,
                                   const float *w_v, const float *w_o,
                                   const float *log_beta,
                                   float *out, double *out_max_bn2);
int  wubu_ball_attn_forward_heads(const WuBuBallAttnCfg *cfg,
                                  const float *alpha_c_heads,
                                  const float *x, const float *ln_w,
                                  const float *w_q, const float *w_k,
                                  const float *w_v, const float *w_o,
                                  const float *log_beta,
                                  size_t T, float *out, double *out_max_bn2,
                                  WuBuBallAttnCache **out_cache);

/* =====================================================================
 * Multi-Head Latent Attention (MLA) with compressed KV cache.
 *
 * DeepSeek-style low-rank joint KV compression:
 *   c_KV_t = ball_closure(W_DKV x_t)               (latent on tangent/ball)
 *   k_t    = W_UK c_KV_t,  v_t = W_UV c_KV_t       (expanded on the fly)
 *   k_R_t  = RoPE(W_KR x_t)                        (shared decoupled key)
 * The recurrent cache stores only c_KV (mla_rank) + k_R (rope_dim) per token
 * instead of full per-head K and V (2 * d_model), giving a compression ratio
 *   ratio = 2 * d_model / (mla_rank + rope_dim).
 * The forward/backward below operate in double precision so finite-difference
 * gradient checks are exact to well below 1e-5 relative error.
 * ===================================================================== */
typedef struct {
    uint32_t n_heads;
    uint32_t d_head;
    uint32_t d_model;
    uint32_t mla_rank;     /* latent KV width R > 0 */
    uint32_t rope_dim;     /* decoupled RoPE key width (even, <= d_head) */
    uint32_t window;       /* 0 = full causal; >0 = causal sliding window */
    int      causal;       /* 1 = causal, 0 = bidirectional */
    double   tangent_beta; /* smooth tangent->ball closure tau */
    double   rope_base;    /* RoPE base frequency */
} WuBuMlaAttnCfg;

typedef struct {
    double  *latent_ring;  /* [window * R] compressed c_KV cache */
    double  *krope_ring;   /* [window * rope_dim] decoupled RoPE key cache */
    uint32_t count;
} WuBuMlaSlotState;

size_t wubu_mla_attn_kv_cache_elems(const WuBuMlaAttnCfg *cfg);
double wubu_mla_attn_kv_compression_ratio(const WuBuMlaAttnCfg *cfg);
size_t wubu_mla_attn_cache_kv_elems(const WuBuBallAttnCache *cache);
void   wubu_mla_attn_cache_set_norm(WuBuBallAttnCache *cache, const float *raw_x,
                                    const float *xn, const float *rrms,
                                    size_t T, size_t D);
const float *wubu_mla_attn_cache_raw_x(const WuBuBallAttnCache *cache);
const float *wubu_mla_attn_cache_rrms(const WuBuBallAttnCache *cache);

int  wubu_mla_attn_forward(const WuBuMlaAttnCfg *cfg,
                           const double *x,      /* [T*D] normalized input */
                           const double *w_dkv,  /* [R*D] */
                           const double *w_uk,   /* [D*R] */
                           const double *w_uv,   /* [D*R] */
                           const double *w_kr,   /* [rope_dim*D] */
                           const double *w_q,    /* [D*D] */
                           const double *w_o,    /* [D*D] */
                           const double *log_beta, /* [H] or NULL */
                           size_t T,
                           double *out,          /* [T*D] */
                           WuBuBallAttnCache **out_cache);

void wubu_mla_attn_backward(const WuBuMlaAttnCfg *cfg,
                            const WuBuBallAttnCache *cache,
                            const double *w_dkv, const double *w_uk,
                            const double *w_uv, const double *w_kr,
                            const double *w_q, const double *w_o,
                            const double *d_out, size_t T,
                            double *dx_acc,      /* [T*D] accumulated */
                            double *d_w_dkv, double *d_w_uk,
                            double *d_w_uv, double *d_w_kr,
                            double *d_w_q, double *d_w_o,
                            double *d_log_beta);

int  wubu_mla_attn_slot_init(WuBuMlaSlotState *st, const WuBuMlaAttnCfg *cfg);
void wubu_mla_attn_slot_reset(WuBuMlaSlotState *st);
void wubu_mla_attn_slot_free(WuBuMlaSlotState *st);
int  wubu_mla_attn_step(const WuBuMlaAttnCfg *cfg, WuBuMlaSlotState *st,
                        const double *x,
                        const double *w_dkv, const double *w_uk,
                        const double *w_uv, const double *w_kr,
                        const double *w_q, const double *w_o,
                        const double *log_beta, uint32_t pos,
                        double *out);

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
int  wubu_ball_attn_forward_masked_cached(const WuBuBallAttnCfg *cfg,
                                          const float *x, const float *ln_w,
                                          const float *w_q, const float *w_k,
                                          const float *w_v, const float *w_o,
                                          const float *alpha_c,
                                          const float *log_beta,
                                          const uint8_t *attn_mask,
                                          size_t T, float *out,
                                          double *out_max_bn2,
                                          WuBuBallAttnCache **out_cache);
void wubu_ball_attn_backward_masked(const WuBuBallAttnCfg *cfg,
                                    const WuBuBallAttnCache *cache,
                                    const uint8_t *attn_mask,
                                    const float *d_out, size_t T,
                                    float *dx_acc,
                                    const float *w_q, const float *w_k,
                                    const float *w_v, const float *w_o,
                                    double *d_ln_w,
                                    double *d_w_q, double *d_w_k,
                                    double *d_w_v, double *d_w_o,
                                    double *d_alpha_c, double *d_log_beta);
int  wubu_ball_attn_self_test(void);

#endif /* WUBU_BALL_ATTN_H */
