/*
 * wubu_kernels.h -- WuBu Wave 8C SIMD, quantization, tiled GEMM & Mobius kernels.
 *
 * Pure C11. Zero version-coded symbols. Every curvature, epsilon, tile shape,
 * activation and dispatch choice is caller-supplied. The only compile-time
 * constants are the block-format element counts mandated by Q8_0/Q4_K/FP16.
 *
 * Runtime dispatch:
 *   The entry points select AVX-512F, AVX2+FMA(+F16C), or scalar kernels at
 *   run time from CPUID + XGETBV state. No build flag is required for dispatch.
 *   `wubu_kernel_set_forced_isa()` is provided for differential testing and
 *   benchmarking (forcing an unsupported ISA falls back to the next best path).
 *
 * Kernel map (exact W2500 items):
 *   W2500-2500  CPUID/XGETBV capability detection + active ISA reporting
 *   W2500-2501  Forceable runtime dispatch with safe fallback
 *   W2500-2502  Dispatched f32 dot product
 *   W2500-2503  Dispatched f32 axpy
 *   W2500-2504  Dispatched f32 squared norm
 *   W2500-2505  Fused three-way dot reduction (uu, vv, uv)
 *   W2500-2506  Dispatched Mobius addition
 *   W2500-2507  Fused Mobius addition + squared norm
 *   W2500-2508  Dispatched exp_map_zero
 *   W2500-2509  Dispatched log_map_zero
 *   W2500-2510  Dispatched Thomas-gyration parallel transport
 *   W2500-2511  Fused Mobius add + exp_map_zero
 *   W2500-2512  Fused Mobius add + log_map_zero
 *   W2500-2513  Fused log_map_zero + parallel transport
 *   W2500-2514  Fused exp_map_zero + parallel transport
 *   W2500-2515  Fused Mobius add + parallel transport pipeline
 *   W2500-2516  Analytical Mobius-add backward (du, dv, dc)
 *   W2500-2517  Analytical exp_map_zero backward (dv, dc)
 *   W2500-2518  Analytical log_map_zero backward (dy, dc)
 *   W2500-2519  Q8_0 block quantize / dequantize
 *   W2500-2520  Q8_0 SIMD dot product
 *   W2500-2521  Q8_0 SIMD matvec
 *   W2500-2522  Q8_0 hyperbolic Mobius matvec
 *   W2500-2523  Q4_K super-block quantize / dequantize
 *   W2500-2524  Q4_K SIMD dot product
 *   W2500-2525  Q4_K SIMD matvec
 *   W2500-2526  Q4_K hyperbolic Mobius matvec
 *   W2500-2527  FP16 block quantize / dequantize (F16C fast path)
 *   W2500-2528  FP16 SIMD dot product
 *   W2500-2529  FP16 SIMD matvec + hyperbolic Mobius matvec
 *   W2500-2530  L1/L2 cache-blocked tiled GEMM + fused bias
 *   W2500-2531  Fused RMSNorm + SwiGLU / GeGLU
 *   W2500-2532  Fast rational tanh approximation
 *   W2500-2533  Fast rational atanh approximation
 *   W2500-2534  Fast rational acosh approximation
 *   W2500-2535  Fused SIMD exp-sum + numerically-stable row softmax
 */
#ifndef WUBU_KERNELS_H
#define WUBU_KERNELS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* W2500-2500 / W2500-2501: runtime SIMD capability + dispatch control       */
/* ------------------------------------------------------------------------- */

typedef enum {
    WUBU_KERNEL_ISA_AUTO    = 0, /* Pick the best supported ISA at run time. */
    WUBU_KERNEL_ISA_SCALAR  = 1, /* Portable C11 reference path. */
    WUBU_KERNEL_ISA_AVX2    = 2, /* AVX2 + FMA (F16C where relevant). */
    WUBU_KERNEL_ISA_AVX512F = 3  /* AVX-512F (+ FMA). */
} WuBuKernelIsa;

typedef struct {
    bool avx2;
    bool fma;
    bool f16c;
    bool avx512f;
    bool avx512_vnni;
    bool os_avx;
    bool os_avx512;
} WuBuKernelCaps;

/* CPUID + XGETBV feature probe (W2500-2500). */
WuBuKernelCaps wubu_kernel_detect_caps(void);

/* Force a kernel family for differential tests/benchmarks; AUTO restores the
 * best runtime path. A forced ISA that the CPU cannot execute falls back. */
void           wubu_kernel_set_forced_isa(WuBuKernelIsa isa); /* W2500-2501 */
WuBuKernelIsa  wubu_kernel_forced_isa(void);                  /* W2500-2501 */
WuBuKernelIsa  wubu_kernel_active_isa(void);                  /* W2500-2501 */
const char    *wubu_kernel_isa_name(WuBuKernelIsa isa);       /* W2500-2500 */

/* ------------------------------------------------------------------------- */
/* W2500-2502 .. W2500-2505: dispatched float32 primitives                   */
/* ------------------------------------------------------------------------- */

float  wubu_kdot_f32(const float *a, const float *b, size_t n);        /* W2500-2502 */
void   wubu_kaxpy_f32(float alpha, const float *x, float *y, size_t n);/* W2500-2503 */
float  wubu_knorm2_f32(const float *x, size_t n);                      /* W2500-2504 */

/* Fused reductions over one pass: *uu = <u,u>, *vv = <v,v>, *uv = <u,v>.
 * Any output pointer may be NULL. (W2500-2505) */
void   wubu_kdot3_f32(const float *u, const float *v, size_t n,
                      float *uu, float *vv, float *uv);

/* Fused attention-score normalization: one sweep computes *out_dot = <a,b>,
 * updates y <- y + alpha*x in place (finite-clamped) and accumulates
 * *out_norm2 = ||y||^2. Either output pointer may be NULL. */
void   wubu_kdot_axpy_norm_f32(float alpha, const float *a, const float *b,
                               const float *x, float *y, size_t n,
                               float *out_dot, float *out_norm2);

/* ------------------------------------------------------------------------- */
/* W2500-2506 .. W2500-2518: hyperbolic Mobius / exp / log / transport       */
/* ------------------------------------------------------------------------- */

/* Poincare-ball Mobius addition: out = u (+)_c v. (W2500-2506) */
void   wubu_kmobius_add_f32(float c, const float *u, const float *v,
                            float *out, size_t d);

/* Fused Mobius addition returning ||out||^2 in the same pass. (W2500-2507) */
float  wubu_kmobius_add_norm2_f32(float c, const float *u, const float *v,
                                  float *out, size_t d);

/* Single-pass fused Mobius add + norm2 + exp_0: derives the conformal
 * coefficients and ||u (+)_c v||^2 in registers, then writes
 * out = exp_0^c(u (+)_c v) and returns the final (ball-clamped) squared norm. */
float  wubu_kmobius_add_norm2_exp_f32(float c, const float *u, const float *v,
                                      float *out, size_t d);

/* Exponential map at the origin: out = exp_0^c(v). (W2500-2508) */
void   wubu_kexp_map_zero_f32(float c, const float *v, float *out, size_t d);

/* Logarithmic map at the origin: out = log_0^c(y). (W2500-2509) */
void   wubu_klog_map_zero_f32(float c, const float *y, float *out, size_t d);

/* Parallel transport P_{x->y}(v) = (lambda_x / lambda_y) gyr[y, -x] v. (W2500-2510) */
void   wubu_kparallel_transport_f32(float c, const float *x, const float *y,
                                    const float *v, float *out, size_t d);

/* Fused chains (no intermediate global-memory traffic). */
void   wubu_kmobius_add_exp_f32(float c, const float *u, const float *v,
                                float *out, size_t d);                 /* W2500-2511 */
void   wubu_kmobius_add_log_f32(float c, const float *u, const float *v,
                                float *out, size_t d);                 /* W2500-2512 */
void   wubu_klog_transport_f32(float c, const float *x, const float *y,
                               const float *p, float *out, size_t d);  /* W2500-2513 */
void   wubu_kexp_transport_f32(float c, const float *x, const float *y,
                               const float *v, float *out, size_t d);  /* W2500-2514 */
void   wubu_khyperbolic_pipeline_f32(float c, const float *x, const float *y,
                                     const float *u, const float *v,
                                     float *out, size_t d);            /* W2500-2515 */

/* Analytical backward kernels. dc may be NULL. */
void   wubu_kmobius_add_bwd_f32(float c, const float *u, const float *v,
                                const float *dy, float *du, float *dv,
                                float *dc, size_t d);                  /* W2500-2516 */
void   wubu_kexp_map_zero_bwd_f32(float c, const float *v, const float *dy,
                                  float *dv, float *dc, size_t d);     /* W2500-2517 */
void   wubu_klog_map_zero_bwd_f32(float c, const float *y, const float *dy,
                                  float *dy_out, float *dc, size_t d); /* W2500-2518 */

/* ------------------------------------------------------------------------- */
/* W2500-2519 .. W2500-2529: block-quantized dot / matvec / Mobius matvec    */
/* ------------------------------------------------------------------------- */

typedef enum {
    WUBU_QK32  = 32,  /* Q8_0 / FP16 block length. */
    WUBU_QK_K  = 256  /* Q4_K super-block length (8 x 32). */
} WuBuKernelBlockSize;

/* Q8_0: one fp16 scale per 32 int8 weights (34 bytes). */
typedef struct {
    uint16_t d;
    int8_t   qs[WUBU_QK32];
} WuBuBlockQ8_0;

/* Q8_0 block pre-packed for VNNI width-4 dot products: the 32 signed weights
 * are stored as 8 width-4 words, alongside their signed sum (for the
 * unsigned-activation offset correction) and the fp16 block scale. */
typedef struct {
    int32_t  q[8];
    int32_t  wsum;
    uint16_t d;
} WuBuBlockQ8Vnni4;

/* Q4_K: fp16 d/dmin + 12 packed 6-bit scales/mins + 128 packed nibbles (156 bytes). */
typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[WUBU_QK_K / 2];
} WuBuBlockQ4_K;

/* FP16: 32 IEEE-754 binary16 weights (64 bytes). */
typedef struct {
    uint16_t v[WUBU_QK32];
} WuBuBlockFP16;

/* Quantization routines require n to be a multiple of the block length and
 * return 0 on success, -1 on a length/pointer mismatch. */
int wubu_kquantize_q8_0(const float *src, WuBuBlockQ8_0 *dst, size_t n);       /* W2500-2519 */
int wubu_kdequantize_q8_0(const WuBuBlockQ8_0 *src, float *dst, size_t n);     /* W2500-2519 */
int wubu_kquantize_q4_k(const float *src, WuBuBlockQ4_K *dst, size_t n);       /* W2500-2523 */
int wubu_kdequantize_q4_k(const WuBuBlockQ4_K *src, float *dst, size_t n);     /* W2500-2523 */
int wubu_kquantize_fp16(const float *src, WuBuBlockFP16 *dst, size_t n);       /* W2500-2527 */
int wubu_kdequantize_fp16(const WuBuBlockFP16 *src, float *dst, size_t n);     /* W2500-2527 */

/* Block dot products: sum_i dequant(W)[i] * x[i]. n is element count. */
float wubu_kdot_q8_0(const WuBuBlockQ8_0 *W, const float *x, size_t n);        /* W2500-2520 */
float wubu_kdot_q4_k(const WuBuBlockQ4_K *W, const float *x, size_t n);        /* W2500-2524 */
float wubu_kdot_fp16(const WuBuBlockFP16 *W, const float *x, size_t n);        /* W2500-2528 */

/* Quantized matvecs: y[r] = (accumulate ? y[r] : 0) + dot(row_r, x).
 * cols must be a multiple of the block length. Returns 0 on success, -1 on
 * invalid shape/pointer. */
int wubu_kmatvec_q8_0(const WuBuBlockQ8_0 *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate);             /* W2500-2521 */
int wubu_kmatvec_q4_k(const WuBuBlockQ4_K *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate);             /* W2500-2525 */
int wubu_kmatvec_fp16(const WuBuBlockFP16 *W, const float *x, float *y,
                      size_t rows, size_t cols, bool accumulate);             /* W2500-2529 */

/* VNNI4 pre-packed Q8_0: pack once, then run the integer-accumulator dot
 * kernel (VPDPBUSD on AVX-512 VNNI, exact i16 widening on AVX2, scalar i32
 * fallback). n is the element count and must be a multiple of WUBU_QK32. */
int   wubu_kpack_q8_0_vnni4(const WuBuBlockQ8_0 *src, WuBuBlockQ8Vnni4 *dst,
                            size_t n);
float wubu_kdot_q8_0_vnni4(const WuBuBlockQ8Vnni4 *W, const float *x, size_t n);
int   wubu_kmatvec_q8_0_vnni4(const WuBuBlockQ8Vnni4 *W, const float *x,
                              float *y, size_t rows, size_t cols,
                              bool accumulate);

/* Dispatched float32 Mobius matvec reference used to validate quantized paths. */
void wubu_kmobius_matvec_f32(float c, const float *M, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps);

/* Quantized hyperbolic Mobius matvec: computes z = W x with the block format,
 * then maps z through the Poincare Mobius matrix exponential:
 *   out = (1/sqrt(c)) * tanh(atanh(min(sqrt(c)||x||, 1-eps)) * ||z||/||x||) * z/||z||
 * (equivalent to tanh(alpha)/(sqrt(c)||z||) * z). Returns 0 or -1. */
int wubu_kmobius_matvec_q8_0(float c, const WuBuBlockQ8_0 *W, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps); /* W2500-2522 */
int wubu_kmobius_matvec_q4_k(float c, const WuBuBlockQ4_K *W, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps); /* W2500-2526 */
int wubu_kmobius_matvec_fp16(float c, const WuBuBlockFP16 *W, const float *x,
                             float *out, size_t out_d, size_t in_d, float eps); /* W2500-2529 */

/* ------------------------------------------------------------------------- */
/* W2500-2530: cache-blocked tiled GEMM                                      */
/* ------------------------------------------------------------------------- */

typedef struct {
    size_t mc; /* rows of C held resident in L1/L2 */
    size_t nc; /* columns of C held resident */
    size_t kc; /* reduction depth per packed B panel */
    bool   pack_b; /* gather each kc x nc B panel into contiguous scratch */
} WuBuKGemmCfg;

/* Derive a tile shape from explicit L1/L2 byte budgets (no hidden defaults).
 * Returns 0 on success, -1 on invalid budgets. */
int  wubu_kgemm_tile_shape(size_t M, size_t N, size_t K,
                           size_t l1_bytes, size_t l2_bytes,
                           WuBuKGemmCfg *out);

/* C = (accumulate ? C : 0) + op(A) * op(B), cache-blocked with SIMD AXPY. */
int  wubu_kcached_gemm_f32(size_t M, size_t N, size_t K,
                           const float *A, bool trans_a,
                           const float *B, bool trans_b,
                           float *C, bool accumulate,
                           const WuBuKGemmCfg *cfg);                        /* W2500-2530 */

/* C = (accumulate ? C : 0) + op(A) * op(B) for float32 matrices.
 * A is M x K unless trans_a (K x M); B is K x N unless trans_b (N x K).
 * Returns 0 on success, -1 on invalid shape/pointer. */
int  wubu_kmatmul_f32(size_t M, size_t N, size_t K,
                      const float *A, bool trans_a,
                      const float *B, bool trans_b,
                      float *C, bool accumulate);

/* int8 GEMM micro-kernel: C[M][N] = (accumulate ? C : 0) + A(M x K, unsigned
 * u8, row-major lda) * BT(N x K, signed s8, row-major ldb)^T. Selects an
 * AVX-512 VNNI VPDPBUSD micro-kernel, an AVX2 exact widening kernel, or the
 * scalar int32 reference at runtime. Returns 0 or -1 on invalid shape. */
int  wubu_kint8_gemm_f32(size_t M, size_t N, size_t K,
                         const uint8_t *A, size_t lda,
                         const int8_t *BT, size_t ldb,
                         int32_t *C, bool accumulate);

/* Same tiled GEMM with fused bias addition (applied once after accumulation). */
int  wubu_kgemm_bias_f32(size_t M, size_t N, size_t K,
                         const float *A, bool trans_a,
                         const float *B, bool trans_b,
                         const float *bias,
                         float *C, bool accumulate,
                         const WuBuKGemmCfg *cfg);                          /* W2500-2530 */

/* Register-blocked packed GEMM: packs B into NR-wide micro-panels in a
 * bounded thread-local buffer, then runs a full-M register-blocked
 * AVX-512F (12x32) / AVX2+FMA (6x16) micro-kernel. */
int  wubu_kfast_gemm_f32(size_t M, size_t N, size_t K,
                         const float *A, bool trans_a,
                         const float *B, bool trans_b,
                         float *C, bool accumulate);

/* ------------------------------------------------------------------------- */
/* W2500-2531: fused RMSNorm + SwiGLU / GeGLU                                */
/* ------------------------------------------------------------------------- */

void wubu_krmsnorm_f32(const float *x, const float *weight, float *out,
                       size_t n, float eps);

/* RMSNorm that also returns 1/sqrt(mean(x^2)+eps) for backward reuse. */
float wubu_krmsnorm_f32_rrms(const float *x, const float *weight, float *out,
                             size_t n, float eps);

/* Fused SIMD row max (W2500-2535): returns max_i x[i]. */
float wubu_kmax_f32(const float *x, size_t n);

/* Fused SIMD exp + reduction (W2500-2535): out[i] = exp(x[i]) and returns
 * sum_i exp(x[i]) in double precision. The caller is responsible for
 * max-shifting x first for numerical stability. */
double wubu_kexp_sum_f32(const float *x, float *out, size_t n);

/* Fused SIMD max-shift + exp + reduction (W2500-2535): computes
 * max_i x[i] (when out_max is non-NULL), writes out[i] = exp(x[i] - max) and
 * returns sum_i exp(x[i] - max) in double precision. This is the exact
 * fused softmax warm-up stage used by the model hot path. */
double wubu_kfused_exp_sum_f32(const float *x, float *out, size_t n,
                               float *out_max);

/* Scalar transcendental instrumentation for the D18 hot-path gate. Every
 * scalar libm exp/log executed on a wired hot path (or scalar ISA fallback)
 * is counted; the model forward resets and reads this counter. */
void     wubu_kernel_scalar_transcendental_reset(void);
void     wubu_kernel_scalar_transcendental_note(void);
uint64_t wubu_kernel_scalar_transcendental_count(void);

/* Fused SIMD row softmax (W2500-2535): numerically-stable
 * out[i] = exp(x[i] - max_j x[j]) / sum_j exp(x[j] - max_j x[j]).
 * out may alias x. Returns log-sum-exp in double precision. */
double wubu_kfused_softmax_f32(const float *x, float *out, size_t n);

/* Dispatched sigmoid: out = 1 / (1 + exp(-x)). */
void wubu_ksigmoid_f32(const float *x, float *out, size_t n);
void wubu_kswiglu_f32(const float *gate, const float *up, float *out, size_t n);
void wubu_kswiglu_bwd_f32(const float *gate, const float *up, const float *dm,
                          float *dgate, float *dup, size_t n);
void wubu_kgeglu_f32(const float *gate, const float *up, float *out, size_t n);
void wubu_kfused_rmsnorm_swiglu_f32(const float *x, const float *weight,
                                    const float *gate, const float *up,
                                    float *out, size_t n, float eps);       /* W2500-2531 */
/* Fused RMSNorm-SwiGLU forward that returns the saved reciprocal RMS for the
 * backward pass, avoiding a second reduction over x. */
float wubu_kfused_rmsnorm_swiglu_f32_rrms(const float *x, const float *weight,
                                          const float *gate, const float *up,
                                          float *out, size_t n, float eps);
void wubu_kfused_rmsnorm_swiglu_bwd_f32(const float *x, const float *weight,
                                        const float *gate, const float *up,
                                        const float *dm, float rrms,
                                        float *dgate, float *dup,
                                        float *dx, float *dweight, size_t n);
void wubu_kfused_rmsnorm_geglu_f32(const float *x, const float *weight,
                                   const float *gate, const float *up,
                                   float *out, size_t n, float eps);        /* W2500-2531 */

/* ------------------------------------------------------------------------- */
/* W2500-2532 .. W2500-2534: fast rational approximations                     */
/* ------------------------------------------------------------------------- */

float wubu_kfast_exp_f32(float x);
float wubu_kfast_tanh_f32(float x);        /* W2500-2532 */
float wubu_kfast_atanh_f32(float x);       /* W2500-2533 */
float wubu_kfast_acosh_f32(float x);       /* W2500-2534 */

void  wubu_kfast_tanh_vec_f32(const float *x, float *out, size_t n);  /* W2500-2532 */
void  wubu_kfast_atanh_vec_f32(const float *x, float *out, size_t n); /* W2500-2533 */
void  wubu_kfast_acosh_vec_f32(const float *x, float *out, size_t n); /* W2500-2534 */

#ifdef __cplusplus
}
#endif

#endif /* WUBU_KERNELS_H */
