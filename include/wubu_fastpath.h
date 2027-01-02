/*
 * wubu_fastpath.h -- Runtime-dispatched fused control-path kernels for WuBu.
 *
 * Composes the existing WuBu kernels (include/wubu_kernels.h) and the BitBall
 * packed weight format (include/wubu_bitball.h). Quantization and GEMM live in
 * the existing modules: this layer only fuses control-flow operations and
 * selects the ISA at run time.
 *
 * Runtime dispatch:
 *   WUBU_FASTPATH_SCALAR  portable C11 reference (bit-parity fallback)
 *   WUBU_FASTPATH_AVX2    AVX2 + FMA
 *   WUBU_FASTPATH_AVX512  AVX-512F + FMA
 *
 * ISA detection is CPUID + XGETBV based. Forcing an ISA that the running CPU
 * cannot execute fails closed (returns -1); it never silently falls back.
 *
 * Every tile size, clamp bound, scale step, block size and ISA choice is
 * caller-supplied through WuBuFastPathCfg. Pure C11, no version-coded names.
 */
#ifndef WUBU_FASTPATH_H
#define WUBU_FASTPATH_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_bitball.h"
#include "wubu_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WUBU_FASTPATH_SCALAR = 0, /* Portable scalar reference. */
    WUBU_FASTPATH_AVX2   = 1, /* AVX2 + FMA path. */
    WUBU_FASTPATH_AVX512 = 2, /* AVX-512F + FMA path. */
    WUBU_FASTPATH_AUTO   = 3  /* Detect the best supported path at run time. */
} WuBuFastPathIsa;

typedef struct {
    WuBuFastPathIsa isa;      /* requested path; AUTO resolves via runtime probe */
    uint32_t tile_rows;       /* rows per fused RMSNorm tile */
    uint32_t tile_cols;       /* columns per fused micro-tile */
    uint32_t block_size;      /* online-softmax running-max block width */
    uint32_t act_bits;        /* BitBall activation bits: 4 or 8 */
    uint32_t act_shell_size;  /* BitBall activation absmax shell width */
    float    eps;             /* RMSNorm epsilon */
    float    clamp_min;       /* fused residual-add clamp lower bound */
    float    clamp_max;       /* fused residual-add clamp upper bound */
    float    scale_step;      /* row-scale quantization step (0 = exact) */
} WuBuFastPathCfg;

/* Fill cfg with shape-aware defaults; every field stays caller-overridable. */
void wubu_fastpath_cfg_default(WuBuFastPathCfg *cfg, size_t cols);
int  wubu_fastpath_cfg_validate(const WuBuFastPathCfg *cfg);

/* Runtime capability detection and dispatch control. */
WuBuFastPathIsa wubu_fastpath_detect_isa(void);
int             wubu_fastpath_isa_supported(WuBuFastPathIsa isa);
int             wubu_fastpath_set_forced_isa(WuBuFastPathIsa isa);
WuBuFastPathIsa wubu_fastpath_forced_isa(void);
WuBuFastPathIsa wubu_fastpath_active_isa(void);
const char     *wubu_fastpath_isa_name(WuBuFastPathIsa isa);
int             wubu_fastpath_resolve_isa(const WuBuFastPathCfg *cfg,
                                          WuBuFastPathIsa *out);

/* Fused residual-add + RMSNorm + scale.
 *   z[r,c]   = clamp(residual[r,c] + x[r,c], clamp_min, clamp_max)
 *   rrms[r]  = 1 / sqrt(mean_c(z[r,c]^2) + eps)
 *   out[r,c] = z[r,c] * rrms[r] * weight[c] * scale
 * rrms_out may be NULL. Returns 0 on success, -1 on invalid input. */
int wubu_fastpath_add_rmsnorm_scale_f32(const WuBuFastPathCfg *cfg,
                                        const float *residual, const float *x,
                                        const float *weight, float scale,
                                        float *out, float *rrms_out,
                                        size_t rows, size_t cols);

/* Fused RMSNorm + scale (no residual add).
 *   rrms[r]  = 1 / sqrt(mean_c(x[r,c]^2) + eps)
 *   out[r,c] = x[r,c] * rrms[r] * weight[c] * scale
 * rrms_out may be NULL. Returns 0 on success, -1 on invalid input. */
int wubu_fastpath_rmsnorm_scale_f32(const WuBuFastPathCfg *cfg,
                                    const float *x, const float *weight,
                                    float scale, float *out, float *rrms_out,
                                    size_t rows, size_t cols);

/* RMSNorm backward matching wubu_fastpath_rmsnorm_scale_f32 (scale = 1).
 * dw accumulates into the caller buffer. Returns 0 on success. */
int wubu_fastpath_rmsnorm_bwd_f32(const WuBuFastPathCfg *cfg,
                                  const float *x, const float *weight,
                                  const float *rrms, const float *dy,
                                  float *dx, double *dw,
                                  size_t rows, size_t cols);

/* Hyperbolic (conformal-gated) RMSNorm forward/backward. Same math as the
 * scalar hyper-RMSNorm used when fastpath is off; dispatched by ISA here. */
int wubu_fastpath_hyp_rmsnorm_fwd_f32(const WuBuFastPathCfg *cfg,
                                      const float *x, const float *weight,
                                      float *out, float *rrms_out,
                                      size_t rows, size_t cols,
                                      double c, double qmax);
int wubu_fastpath_hyp_rmsnorm_bwd_f32(const WuBuFastPathCfg *cfg,
                                      const float *x, const float *weight,
                                      const float *rrms, const float *dy,
                                      float *dx, double *dw,
                                      size_t rows, size_t cols,
                                      double c, double qmax,
                                      double *dc_acc);

/* Scaled L2 norm of a float vector (max-scaled for overflow safety).
 * Used by the EuclidParam ball map hot path. */
double wubu_fastpath_l2norm_f32(const float *x, size_t n);
/* out[i] = (float)(scale * (double)x[i]). */
void wubu_fastpath_scale_f32(float *out, const float *x, double scale, size_t n);
/* dst[i] = (float)(alpha * (double)a[i] + beta * (double)b[i]). */
void wubu_fastpath_axpby_f32(float *dst, const float *a, const float *b,
                             double alpha, double beta, size_t n);
/* Nonzero iff every element of x is finite (NaN/Inf fail closed). */
int wubu_fastpath_all_finite_f32(const float *x, size_t n);

/* Double-precision vector reductions / linear ops for the manifold hot path,
 * dispatched by the same runtime ISA selector. */
double wubu_fastpath_dot_f64(const double *a, const double *b, size_t n);
double wubu_fastpath_dot_f32_f64(const float *a, const double *b, size_t n);
double wubu_fastpath_norm2_f64(const double *a, size_t n);
void wubu_fastpath_scale_f64(double *out, const double *x, double s, size_t n);
void wubu_fastpath_axpby_f64(double *dst, const double *a, const double *b,
                             double alpha, double beta, size_t n);
void wubu_fastpath_softmax_f64(const double *x, double *out, size_t n,
                               double *out_lse);
void wubu_fastpath_silu_mul_f64(double *out, const double *a, const double *b,
                                size_t n);

/* Online (single pass, running max) row softmax.
 * Writes out[i] = exp(x[i] - m) / sum_j exp(x[j] - m), out may alias x.
 * When out_lse is non-NULL it receives log-sum-exp. All exp/log work is done
 * inline (no libm scalar exp/log calls on the hot path). */
int wubu_fastpath_online_softmax_f32(const WuBuFastPathCfg *cfg,
                                     const float *x, float *out, size_t n,
                                     double *out_lse);

/* Fused geodesic distance logits (double precision hyperbolic readout).
 *   p_t = exp_map_0(sqrt(c) * xf_t / sqrt(D)), e_v = exp_map_0(sqrt(c) * emb_v)
 *   logits[t,v] = -d^2(p_t, e_v) / tau   (d^2 clamped to max_d2)
 * Lifting and the pairwise distance reduction dispatch on cfg->isa; the
 * scalar path is the portable C11 reference. Returns 0 on success. */
int wubu_fastpath_geo_logits_f32(const WuBuFastPathCfg *cfg,
                                 const float *xf, const float *emb,
                                 size_t T, size_t V, size_t D,
                                 double c, double tau, double max_d2,
                                 float *logits);

/* BitBall int4/int8 fused GEMM: consumes the packed WuBuBitBallMatrix weights
 * directly (no fp32 weight expansion) and dispatches the activation width via
 * cfg->act_bits (4 or 8). y[r] = sum_c dequant(W)[r,c] * quant_act(x)[c]. */
int wubu_fastpath_bitball_gemv_f32(const WuBuFastPathCfg *cfg,
                                   const WuBuBitBallMatrix *matrix,
                                   const float *x, float *y);
int wubu_fastpath_bitball_gemm_f32(const WuBuFastPathCfg *cfg,
                                   const WuBuBitBallMatrix *matrix,
                                   const float *x_batch, uint32_t batch,
                                   float *y_batch);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_FASTPATH_H */
