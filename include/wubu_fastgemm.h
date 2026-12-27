/*
 * wubu_fastgemm.h -- Hardware-aware fused BitBall GEMM and block-tiled
 * Flash-Hyperbolic attention for WuBu.
 *
 * The fused GEMM consumes the packed ternary representation of a
 * WuBuBitBallMatrix directly (no float32 weight expansion), quantizes the
 * activations to the configured integer width (int4/int8) per BitBall group,
 * and folds the per-group weight/activation scales per the integer-exact
 * microscaling rule:
 *
 *   C[m][n] = sum_g ( sum_{k in g} trit[n][k] * qact[m][k] )
 *                  * wscale[n][g] * ascale[m][g]
 *
 * Every tile size (block_k, block_n), activation width, clamp bound and scale
 * step lives in WuBuFastGemmCfg; no curvature, block size or hyperparameter is
 * baked into the module.
 *
 * Runtime ISA dispatch selects scalar C11, AVX2+FMA, AVX-512F, or AVX-512
 * VNNI from a runtime capability probe. Forcing an ISA the CPU cannot execute
 * fails closed (returns -1) and leaves the active path unchanged.
 *
 * The attention path projects Q/K to the tangent space at the origin with
 * wubu_klog_map_zero_f32, scores pairs with the dispatched hyperbolic Mobius
 * distance primitives, runs an online-max-rescaled softmax over key blocks, and
 * maps the value accumulation back to the ball with wubu_kexp_map_zero_f32.
 */
#ifndef WUBU_FASTGEMM_H
#define WUBU_FASTGEMM_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_bitball.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Runtime ISA selection                                                     */
/* ------------------------------------------------------------------------- */

typedef enum {
    WUBU_FASTGEMM_ISA_AUTO        = 0, /* best ISA available at run time */
    WUBU_FASTGEMM_ISA_SCALAR      = 1, /* portable C11 integer path */
    WUBU_FASTGEMM_ISA_AVX2        = 2, /* AVX2 + FMA */
    WUBU_FASTGEMM_ISA_AVX512      = 3, /* AVX-512F */
    WUBU_FASTGEMM_ISA_AVX512_VNNI = 4  /* AVX-512 VNNI integer dot product */
} WuBuFastGemmIsa;

/* Best ISA the detection probe can actually execute on this CPU. */
WuBuFastGemmIsa wubu_fastgemm_detect_isa(void);
/* ISA that will be used by the next dispatch (forced or detected). */
WuBuFastGemmIsa wubu_fastgemm_active_isa(void);
/* Currently forced ISA (AUTO when not forced). */
WuBuFastGemmIsa wubu_fastgemm_forced_isa(void);
const char     *wubu_fastgemm_isa_name(WuBuFastGemmIsa isa);

/* Force a path. Returns 0 on success; -1 (fail closed) when the requested ISA
 * is not compiled in or not executable on this CPU. A failed force leaves the
 * active path unchanged. AUTO restores runtime detection. */
int  wubu_fastgemm_force_isa(WuBuFastGemmIsa isa);
void wubu_fastgemm_reset_isa(void);

/* Test hook: restrict the set of ISAs considered available (bitmask of
 * 1u << WuBuFastGemmIsa). Pass zero to restore full hardware detection. */
void     wubu_fastgemm_test_isa_mask(uint32_t mask);
uint32_t wubu_fastgemm_isa_mask(void);

/* ------------------------------------------------------------------------- */
/* Fused BitBall GEMM                                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
    size_t   block_k;       /* K tile depth; 0 selects the configured default */
    size_t   block_n;       /* N tile width; 0 selects the configured default */
    uint32_t act_bits;      /* activation quantizer width: 4 or 8 */
    float    clamp_min;     /* lower clamp bound for activations */
    float    clamp_max;     /* upper clamp bound for activations */
    float    scale_min;     /* weight scale floor */
    float    scale_max;     /* weight scale ceiling */
    float    scale_step;    /* weight scale grid step; 0 disables snapping */
    float    act_scale_min; /* activation scale floor */
    float    act_scale_max; /* activation scale ceiling */
    float    act_scale_step;/* activation scale grid step; 0 disables snapping */
} WuBuFastGemmCfg;

/* Deterministic default configuration (all values overridable). */
void wubu_fastgemm_default_cfg(WuBuFastGemmCfg *cfg);
/* Validate cfg + weight matrix. Returns 0 on success, -1 on mismatch. */
int  wubu_fastgemm_cfg_validate(const WuBuFastGemmCfg *cfg,
                                const WuBuBitBallMatrix *weights);

/* C[M x N] = A[M x K] * W^T, where W is a BitBall matrix with rows=N, cols=K.
 * A is row-major M x K (float32), C is row-major M x N (float32). Returns 0 on
 * success, -1 on invalid shape/pointer/cfg. */
int wubu_fastgemm_bitball(const float *A, size_t M,
                          const WuBuBitBallMatrix *W,
                          float *C, const WuBuFastGemmCfg *cfg);

/* Explicit-ISA variant used for deterministic parity checks. Returns -1 when
 * the requested ISA is unavailable. */
int wubu_fastgemm_bitball_isa(WuBuFastGemmIsa isa,
                              const float *A, size_t M,
                              const WuBuBitBallMatrix *W,
                              float *C, const WuBuFastGemmCfg *cfg);

/* Weight-traffic counter probe: bytes of packed weights + scales read by the
 * most recent fused GEMM call. */
void   wubu_fastgemm_traffic_reset(void);
size_t wubu_fastgemm_traffic_bytes(void);

/* ------------------------------------------------------------------------- */
/* Block-tiled Flash-Hyperbolic attention                                    */
/* ------------------------------------------------------------------------- */

typedef struct {
    float  curvature;   /* Poincare curvature c > 0 */
    size_t q_block;     /* query rows per tile */
    size_t k_block;     /* key columns per tile */
    float  temperature; /* hyperbolic distance logit scale */
    float  eps;         /* numeric floor for the atanh argument */
} WuBuFastHyperAttnCfg;

/* out[i] = exp_0^c( sum_j softmax_j(-temperature * d_c(qt_i, kt_j)^2) * V[j] ),
 * with qt_* / kt_* in the tangent space at the origin. Returns 0 on success,
 * -1 on invalid shape/pointer/cfg. */
int wubu_fast_hyper_attn(const float *Q, const float *K, const float *V,
                         size_t seq_len, size_t dim,
                         const WuBuFastHyperAttnCfg *cfg, float *out);

/* Dense reference implementing the identical score/softmax/map definition. */
int wubu_fast_hyper_attn_ref(const float *Q, const float *K, const float *V,
                             size_t seq_len, size_t dim,
                             const WuBuFastHyperAttnCfg *cfg, float *out);

/* Block-tiled (flash) attention logits, seq_len x seq_len row-major. */
int wubu_fast_hyper_scores(const float *Q, const float *K, size_t seq_len,
                           size_t dim, const WuBuFastHyperAttnCfg *cfg,
                           float *scores);

/* Dense reference attention logits, seq_len x seq_len row-major. */
int wubu_fast_hyper_scores_ref(const float *Q, const float *K, size_t seq_len,
                               size_t dim, const WuBuFastHyperAttnCfg *cfg,
                               float *scores);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_FASTGEMM_H */
