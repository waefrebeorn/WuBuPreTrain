/*
 * wubu_tiling.h -- Level 1: WuBuTiling (Memory/Cache-Level Nesting + Checkpointing).
 *
 * Aligned with waefrebeorn/WuBuTiling:
 *   - Tile-grid traversal order (Row-Major vs Quadtree Z-Order / Morton) as a first-class knob.
 *   - Tile walk OUTSIDE, k-slice loop INSIDE so C_tile stays cache-resident.
 *   - max_scratch_bytes bounds the allocated A/B panel scratch; the C tile is
 *     bounded separately by a cache-derived cap and is not charged as scratch.
 *   - Strict working-set byte budget enforcement via WuBuNamedBudget.
 *   - Memory-budgeted micro-batching / activation checkpointing sizing helper.
 */
#ifndef WUBU_TILING_H
#define WUBU_TILING_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "wubu_plato_key.h"

typedef enum {
    WUBU_TILE_ROW_MAJOR = 0,
    WUBU_TILE_Z_ORDER   = 1
} WuBuTileOrder;

typedef struct {
    size_t           max_scratch_bytes;
    WuBuTileOrder    order;
    bool             use_register_f16;
    size_t           force_mt;
    size_t           force_nt;
    size_t           force_kt;
    WuBuNamedBudget *budget;            /* Optional hard budget tracker */
} WuBuTileConfig;

typedef struct {
    size_t   mt, nt, kt;
    size_t   scratch_bytes_used;
    size_t   untiled_working_bytes;
    uint64_t tiles_visited;
} WuBuTileStats;

void wubu_tile_choose_shape(size_t M, size_t N, size_t K,
                            const WuBuTileConfig *cfg,
                            size_t *out_mt, size_t *out_nt, size_t *out_kt,
                            size_t *out_scratch_bytes);

/* Choose micro-batch size B_micro <= B_total so that
 * (B_micro * activation_bytes_per_sample + tile_scratch_budget) <= total_working_budget. */
size_t wubu_tile_choose_microbatch(size_t B_total,
                                   size_t act_bytes_per_sample,
                                   size_t tile_scratch_budget,
                                   size_t total_working_budget);

int wubu_tiled_gemm(size_t M, size_t N, size_t K,
                    const float *A, bool trans_a,
                    const float *B, bool trans_b,
                    float *C, bool accumulate,
                    const WuBuTileConfig *cfg,
                    WuBuTileStats *stats_out);

void wubu_ref_gemm(size_t M, size_t N, size_t K,
                   const float *A, bool trans_a,
                   const float *B, bool trans_b,
                   float *C, bool accumulate);

typedef struct {
    size_t         M, N, K;
    const float   *B;
    bool           trans_a;
    bool           trans_b;
    bool           accumulate;
    WuBuTileConfig cfg;
    WuBuTileStats  last_stats;
} WuBuTilingCtx;

WuBuNestLevel wubu_tiling_nest_level(WuBuTilingCtx *ctx);


/* Runtime CPUID + xgetbv OS-state SIMD capability detection (W2500-1575, W2500-1581). */
typedef struct {
    bool has_avx2;
    bool has_fma;
    bool has_f16c;
    bool has_avx512f;
    bool has_avx512_vnni;
    bool xcr0_avx;
    bool xcr0_avx512;
} WuBuSimdCaps;

WuBuSimdCaps wubu_simd_detect(void);
const char  *wubu_simd_active_kernel(void);

/* 64B-aligned allocator helpers for SIMD-friendly buffers (W2500-1622). */
void *wubu_aligned_alloc(size_t alignment, size_t size);
void  wubu_aligned_free(void *ptr);

/* Wave 4B 8-row unrolled AVX2/AVX-512F FMA GEMV for decode/matvec (W2500-1501, W2500-0463):
 * y[r] = (accumulate ? y[r] : 0) + sum_k W[r*cols + k] * x[k]. */
void wubu_gemv_f32_simd(const float *W, const float *x, float *y,
                        size_t rows, size_t cols, bool accumulate);

/* Runtime __builtin_cpu_supports AVX-512F check combined with OS XCR0 (W2500-1574). */
bool wubu_simd_runtime_avx512f(void);


/* Wave 5B CPU SIMD C11 speed kernels (W2500-1502, 1503, 1504, 1508, 1509, 1513, 1516, 1518) */
float wubu_dot_dual_acc_f32(const float *a, const float *b, size_t n);
void  wubu_gemv_12row_f32(const float *W, const float *x, float *y,
                          size_t rows, size_t cols, bool accumulate);
void  wubu_gemv_16row_f32(const float *W, const float *x, float *y,
                          size_t rows, size_t cols, bool accumulate);
void  wubu_gemv_masked_tail_f32(const float *W, const float *x, float *y,
                                size_t rows, size_t cols, bool accumulate);
void  wubu_gemv_kblocked_f32(const float *W, const float *x, float *y,
                             size_t rows, size_t cols, size_t k_block, bool accumulate);
int   wubu_tiled_gemm_bias(size_t M, size_t N, size_t K,
                           const float *A, bool trans_a,
                           const float *B, bool trans_b,
                           const float *bias,
                           float *C, bool accumulate,
                           const WuBuTileConfig *cfg,
                           WuBuTileStats *stats_out);

/* Wave 6B CPU SIMD C11 speed kernels (W2500-1515, 1517, 1522, 1523, 1528, 1529, 1538, 1541, 1542, 1543, 1546) */
void   wubu_gemv_2row_f32(const float *W, const float *x, float *y,
                          size_t rows, size_t cols, bool accumulate);
void   wubu_gemv_2x_f32(const float *W, const float *x0, const float *x1,
                        float *y0, float *y1, size_t rows, size_t cols, bool accumulate);
float  wubu_conformal_readout_f32(float c, const float *h, float *y, size_t d);
void   wubu_conformal_readout_bwd_f32(float c, const float *h, const float *dy,
                                      float *dx, size_t d);
void   wubu_ssm_tanh_step_f32(float a, const float *prev, const float *u,
                              float *out, size_t n);
size_t wubu_argmax_f32(const float *x, size_t n);
size_t wubu_top_p_count_f32(const float *probs, size_t n, float p, float *scratch);
void   wubu_emb_gather_f32(const float *emb, size_t dim, const uint8_t *tokens,
                           size_t T, float *out);
void   wubu_emb_scatter_acc_f32(const float *dout, size_t dim, const uint8_t *tokens,
                                size_t T, float *demb, float scale);
void   wubu_gemv_lm_head_f32(const float *W, const float *x, float *y,
                             size_t vocab, size_t d);
void   wubu_row_copy_f32(const float *src, float *dst, size_t n);
void   wubu_residual_add_f32(float *dst, const float *src, size_t n);
void   wubu_scale_add_f32(float *dst, const float *src, float alpha, size_t n);
void   wubu_mobius_scale_f32_simd(float c, const float *u, float alpha, float *out, size_t d);

#endif /* WUBU_TILING_H */
