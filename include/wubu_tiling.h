/*
 * wubu_tiling.h -- Level 1: WuBuTiling (Memory/Cache-Level Nesting).
 *
 * Aligned with waefrebeorn/WuBuTiling:
 *   - Treats tile-grid traversal order (Row-Major vs Quadtree Z-Order / Morton)
 *     as a first-class parameter alongside tile shape (mt, nt, kt).
 *   - Strictly bounds peak scratch working-set RAM to max_scratch_bytes so
 *     arbitrarily wide/deep spaces can be pretrained on any memory budget.
 *   - Supports optional WuBuRegister (4x f16 in uint64_t) packing inside K-tiles.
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
    size_t        max_scratch_bytes; /* Hard cap on tile working-set buffer */
    WuBuTileOrder order;             /* Row-major or quadtree Z-order walk */
    bool          use_register_f16;  /* Pack tile inner K-strips into 4x f16 regs */
    size_t        force_mt;          /* Optional override (0 = auto from budget) */
    size_t        force_nt;
    size_t        force_kt;
} WuBuTileConfig;

typedef struct {
    size_t mt, nt, kt;               /* Chosen tile dimensions */
    size_t scratch_bytes_used;       /* Peak scratch RAM actually allocated/used */
    size_t untiled_working_bytes;    /* (M*K + K*N + M*N) * sizeof(float) */
    uint64_t tiles_visited;          /* Number of (ti, tj, tk) tiles executed */
} WuBuTileStats;

/* Compute tile dimensions (mt, nt, kt) that strictly satisfy scratch <= max_scratch_bytes. */
void wubu_tile_choose_shape(size_t M, size_t N, size_t K,
                            const WuBuTileConfig *cfg,
                            size_t *out_mt, size_t *out_nt, size_t *out_kt,
                            size_t *out_scratch_bytes);

/*
 * Bounded-memory tiled GEMM:
 *   C[M x N] = (accumulate ? C : 0) + op(A) * op(B)
 * where:
 *   op(A) is M x K  (if trans_a == false: A is [M x K], else A is [K x M])
 *   op(B) is K x N  (if trans_b == false: B is [K x N], else B is [N x K])
 *
 * Returns 0 on success, non-zero on error.
 */
int wubu_tiled_gemm(size_t M, size_t N, size_t K,
                    const float *A, bool trans_a,
                    const float *B, bool trans_b,
                    float *C, bool accumulate,
                    const WuBuTileConfig *cfg,
                    WuBuTileStats *stats_out);

/* Untiled reference GEMM for exactness verification. */
void wubu_ref_gemm(size_t M, size_t N, size_t K,
                   const float *A, bool trans_a,
                   const float *B, bool trans_b,
                   float *C, bool accumulate);

/* Plato's Key Level-1 context for tiled GEMM execution. */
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

#endif /* WUBU_TILING_H */
