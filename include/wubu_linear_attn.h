/*
 * wubu_linear_attn.h -- Causal ELU+1 (Hypformer-style) linear attention.
 *
 * Wired from WuBuMath/src/nn/wubu_hyp_linear_attn.c (ELU+1 kernel feature
 * map) into the live WuBu layer path. O(T * D * d_head) forward and backward.
 *
 * Kernel: phi(x) = elu(x) + 1 = (x > 0) ? x + 1 : exp(x), phi'(x) likewise.
 * For each head h and query position t (causal, s <= t):
 *   KV_t = sum_{s<=t} phi(k_s) outer v_s        (d_head x d_head)
 *   Z_t  = sum_{s<=t} phi(k_s)                  (d_head)
 *   y_t  = (KV_t^T phi(q_t)) / (phi(q_t) . Z_t + eps)
 */
#ifndef WUBU_LINEAR_ATTN_H
#define WUBU_LINEAR_ATTN_H

#include <stddef.h>

typedef struct {
    size_t T;   /* tokens in the sequence */
    size_t D;   /* d_model */
    size_t H;   /* heads */
    size_t DH;  /* d_head (DH * H == D) */
    float  eps; /* normalizer epsilon (> 0) */
} WuBuLinearAttnShape;

/* Forward over already projected q, k, v ([T*D]); y [T*D] and den [T*H]. */
int wubu_linear_attn_fwd(const WuBuLinearAttnShape *sh,
                         const float *q, const float *k, const float *v,
                         float *y, float *den);

/* Analytic backward: dq, dk, dv [T*D] given dy [T*D] and forward state. */
int wubu_linear_attn_bwd(const WuBuLinearAttnShape *sh,
                         const float *q, const float *k, const float *v,
                         const float *y, const float *den, const float *dy,
                         float *dq, float *dk, float *dv);

/* Recurrent single-token state for the live decode path. */
typedef struct {
    size_t D, H, DH;
    float *kv; /* [H * DH * DH] */
    float *z;  /* [H * DH] */
} WuBuLinearAttnState;

int  wubu_linear_attn_state_init(WuBuLinearAttnState *st,
                                 size_t D, size_t H, size_t DH);
void wubu_linear_attn_state_reset(WuBuLinearAttnState *st);
void wubu_linear_attn_state_free(WuBuLinearAttnState *st);

/* One-token step: q, k, v [D] -> y [D], updating the recurrent state. */
int  wubu_linear_attn_step(const WuBuLinearAttnShape *sh,
                           WuBuLinearAttnState *st,
                           const float *q, const float *k, const float *v,
                           float *y);

#endif /* WUBU_LINEAR_ATTN_H */
