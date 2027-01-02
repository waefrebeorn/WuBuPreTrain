/*
 * wubu_hyp_kv.h -- Full-history Poincare-ball KV cache for single-token decode.
 *
 * Stores per-head keys/values on the Poincare ball B_c at the model's trained
 * curvature c, scores with  softmax(-d_c(q,k)/tau)  and aggregates the values
 * with the exact weighted gyromidpoint (Klein/Poincare Einstein midpoint).
 * Storage is either f32 or binary16; with store_f16=1 the retained bytes per
 * token equal the Euclidean F16 KV control exactly.
 */
#ifndef WUBU_HYP_KV_H
#define WUBU_HYP_KV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t n_heads;
    uint32_t d_head;
    uint32_t cap_tokens;   /* retained tokens per head (>0) */
    int      store_f16;    /* 1 = binary16 on-ball storage, 0 = f32 */
} WuBuHypKvConfig;

typedef struct {
    WuBuHypKvConfig cfg;
    uint8_t  *k_store;     /* [n_heads * cap_tokens * d_head] encoded keys */
    uint8_t  *v_store;     /* [n_heads * cap_tokens * d_head] encoded values */
    uint32_t *head_len;    /* [n_heads] retained entries per head */
    uint32_t *head_pos;    /* [n_heads] next ring write slot per head */
    double    curvature;   /* metadata: curvature the cache was written at */
    double    tau;         /* metadata: score temperature */
    uint32_t  store_f16;
} WuBuHypKvCache;

size_t wubu_hyp_kv_bytes_per_token(const WuBuHypKvConfig *cfg);
int    wubu_hyp_kv_init(WuBuHypKvCache *cache, const WuBuHypKvConfig *cfg);
void   wubu_hyp_kv_free(WuBuHypKvCache *cache);
void   wubu_hyp_kv_reset(WuBuHypKvCache *cache);

int    wubu_hyp_kv_push(WuBuHypKvCache *cache, uint32_t head,
                        const double *k_on_ball, const double *v_on_ball);
double wubu_hyp_kv_distance(double c, const double *a, const double *b,
                            uint32_t d);
int    wubu_hyp_kv_gyromidpoint(double c, const double *const *pts,
                                const double *weights, uint32_t n,
                                uint32_t d, double *out);
int    wubu_hyp_kv_attend(const WuBuHypKvCache *cache, uint32_t head,
                          double c, double tau, const double *q,
                          double *out, double *out_max_bn2);
/* Dense single-token decode over [n_slots, n_heads, d_head] key/value arrays
 * (row i, head h at ((i*n_heads + h) * d_head)).  Mirrors the CUDA decode
 * kernel and gives the exact CPU oracle for the device parity gate. */
int    wubu_hyp_kv_attend_dense(const float *q, const float *k, const float *v,
                                size_t n_slots, size_t n_heads, size_t d_head,
                                double c, double tau, double *out,
                                double *out_max_bn2);
/* Copy one head's retained entries out of the ring in oldest-to-newest order
 * as f32 [len, d_head] rows.  Returns the retained entry count in *out_len
 * (clamped to max_slots). */
int    wubu_hyp_kv_gather(const WuBuHypKvCache *cache, uint32_t head,
                          float *k_out, float *v_out, uint32_t max_slots,
                          uint32_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_HYP_KV_H */