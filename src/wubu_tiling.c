#include "wubu_tiling.h"
#include "wubu_register.h"
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

static size_t tile_bytes_for(size_t mt, size_t nt, size_t kt, bool use_reg_f16)
{
    size_t a_bytes = mt * kt * sizeof(float);
    size_t b_bytes = kt * nt * sizeof(float);
    size_t c_bytes = mt * nt * sizeof(float);
    size_t reg_bytes = 0;
    if (use_reg_f16) {
        size_t k_regs = (kt + 3u) / 4u;
        reg_bytes = (mt * k_regs + nt * k_regs) * sizeof(uint64_t);
    }
    return a_bytes + b_bytes + c_bytes + reg_bytes;
}

void wubu_tile_choose_shape(size_t M, size_t N, size_t K,
                            const WuBuTileConfig *cfg,
                            size_t *out_mt, size_t *out_nt, size_t *out_kt,
                            size_t *out_scratch_bytes)
{
    size_t budget = (cfg && cfg->max_scratch_bytes > 0) ? cfg->max_scratch_bytes : (48u * 1024u);
    bool use_reg  = cfg ? cfg->use_register_f16 : false;

    size_t mt = (cfg && cfg->force_mt > 0) ? cfg->force_mt : M;
    size_t nt = (cfg && cfg->force_nt > 0) ? cfg->force_nt : N;
    size_t kt = (cfg && cfg->force_kt > 0) ? cfg->force_kt : K;
    if (mt > M) mt = M;
    if (nt > N) nt = N;
    if (kt > K) kt = K;
    if (mt == 0) mt = 1;
    if (nt == 0) nt = 1;
    if (kt == 0) kt = 1;

    while (tile_bytes_for(mt, nt, kt, use_reg) > budget && (mt > 1 || nt > 1 || kt > 1)) {
        if (kt >= mt && kt >= nt && kt > 1)      kt = (kt + 1u) / 2u;
        else if (mt >= nt && mt > 1)             mt = (mt + 1u) / 2u;
        else if (nt > 1)                         nt = (nt + 1u) / 2u;
        else break;
    }

    if (out_mt) *out_mt = mt;
    if (out_nt) *out_nt = nt;
    if (out_kt) *out_kt = kt;
    if (out_scratch_bytes) *out_scratch_bytes = tile_bytes_for(mt, nt, kt, use_reg);
}

size_t wubu_tile_choose_microbatch(size_t B_total,
                                   size_t act_bytes_per_sample,
                                   size_t tile_scratch_budget,
                                   size_t total_working_budget)
{
    if (B_total == 0) return 0;
    if (act_bytes_per_sample == 0) return B_total;
    if (total_working_budget <= tile_scratch_budget) return 1;
    size_t avail = total_working_budget - tile_scratch_budget;
    size_t mb = avail / act_bytes_per_sample;
    if (mb < 1) mb = 1;
    if (mb > B_total) mb = B_total;
    return mb;
}

/* Fast register-blocked GEMM kernel: C[bm x bn] += A[bm x bk] * B[bk x bn] (B row-major by k!) */
static void tile_kernel_f32(size_t bm, size_t bn, size_t bk,
                            const float *A, const float *B, float *C)
{
#if defined(__AVX2__) && defined(__FMA__)
    size_t i = 0;
    for (; i + 3u < bm; i += 4u) {
        size_t j = 0;
        for (; j + 7u < bn; j += 8u) {
            __m256 c0 = _mm256_loadu_ps(&C[(i + 0u) * bn + j]);
            __m256 c1 = _mm256_loadu_ps(&C[(i + 1u) * bn + j]);
            __m256 c2 = _mm256_loadu_ps(&C[(i + 2u) * bn + j]);
            __m256 c3 = _mm256_loadu_ps(&C[(i + 3u) * bn + j]);
            for (size_t k = 0; k < bk; k++) {
                __m256 bv = _mm256_loadu_ps(&B[k * bn + j]);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 0u) * bk + k]), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 1u) * bk + k]), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 2u) * bk + k]), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 3u) * bk + k]), bv, c3);
            }
            _mm256_storeu_ps(&C[(i + 0u) * bn + j], c0);
            _mm256_storeu_ps(&C[(i + 1u) * bn + j], c1);
            _mm256_storeu_ps(&C[(i + 2u) * bn + j], c2);
            _mm256_storeu_ps(&C[(i + 3u) * bn + j], c3);
        }
        for (; j < bn; j++) {
            float s0 = C[(i + 0u) * bn + j], s1 = C[(i + 1u) * bn + j];
            float s2 = C[(i + 2u) * bn + j], s3 = C[(i + 3u) * bn + j];
            for (size_t k = 0; k < bk; k++) {
                float bkj = B[k * bn + j];
                s0 += A[(i + 0u) * bk + k] * bkj;
                s1 += A[(i + 1u) * bk + k] * bkj;
                s2 += A[(i + 2u) * bk + k] * bkj;
                s3 += A[(i + 3u) * bk + k] * bkj;
            }
            C[(i + 0u) * bn + j] = s0; C[(i + 1u) * bn + j] = s1;
            C[(i + 2u) * bn + j] = s2; C[(i + 3u) * bn + j] = s3;
        }
    }
    for (; i < bm; i++) {
        size_t j = 0;
        for (; j + 7u < bn; j += 8u) {
            __m256 c0 = _mm256_loadu_ps(&C[i * bn + j]);
            for (size_t k = 0; k < bk; k++) {
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[i * bk + k]), _mm256_loadu_ps(&B[k * bn + j]), c0);
            }
            _mm256_storeu_ps(&C[i * bn + j], c0);
        }
        for (; j < bn; j++) {
            float s = C[i * bn + j];
            for (size_t k = 0; k < bk; k++) s += A[i * bk + k] * B[k * bn + j];
            C[i * bn + j] = s;
        }
    }
#else
    /* Portable 4x4 register-blocked C11 microkernel (i-k-j for contiguous B & C streams) */
    for (size_t i = 0; i < bm; i++) {
        const float *arow = &A[i * bk];
        float *crow = &C[i * bn];
        for (size_t k = 0; k < bk; k++) {
            float aik = arow[k];
            const float *brow = &B[k * bn];
            size_t j = 0;
            for (; j + 3u < bn; j += 4u) {
                crow[j + 0u] += aik * brow[j + 0u];
                crow[j + 1u] += aik * brow[j + 1u];
                crow[j + 2u] += aik * brow[j + 2u];
                crow[j + 3u] += aik * brow[j + 3u];
            }
            for (; j < bn; j++) crow[j] += aik * brow[j];
        }
    }
#endif
}

typedef struct {
    size_t M, N, K;
    size_t mt, nt, kt;
    const float *A;
    const float *B;
    float *C;
    bool trans_a;
    bool trans_b;
    bool use_reg_f16;
    float *A_tile;
    float *B_tile;
    float *C_tile;
    uint64_t *A_regs;
    uint64_t *B_regs;
    uint64_t tiles_visited;
} TileExecState;

static void execute_one_grid_cell(TileExecState *st, size_t ti, size_t tj)
{
    size_t i0 = ti * st->mt;
    size_t j0 = tj * st->nt;
    size_t bm = (i0 + st->mt <= st->M) ? st->mt : (st->M - i0);
    size_t bn = (j0 + st->nt <= st->N) ? st->nt : (st->N - j0);

    for (size_t i = 0; i < bm; i++) {
        memcpy(&st->C_tile[i * bn], &st->C[(i0 + i) * st->N + j0], bn * sizeof(float));
    }

    for (size_t k0 = 0; k0 < st->K; k0 += st->kt) {
        size_t bk = (k0 + st->kt <= st->K) ? st->kt : (st->K - k0);

        for (size_t i = 0; i < bm; i++) {
            if (!st->trans_a) {
                memcpy(&st->A_tile[i * bk], &st->A[(i0 + i) * st->K + k0], bk * sizeof(float));
            } else {
                for (size_t k = 0; k < bk; k++) st->A_tile[i * bk + k] = st->A[(k0 + k) * st->M + (i0 + i)];
            }
        }

        if (st->use_reg_f16) {
            for (size_t j = 0; j < bn; j++) {
                for (size_t k = 0; k < bk; k++) {
                    st->B_tile[j * bk + k] = st->trans_b
                        ? st->B[(j0 + j) * st->K + (k0 + k)]
                        : st->B[(k0 + k) * st->N + (j0 + j)];
                }
            }
            size_t k_regs = (bk + 3u) / 4u;
            for (size_t i = 0; i < bm; i++) wubu_reg_pack_array_f16(&st->A_tile[i * bk], bk, &st->A_regs[i * k_regs]);
            for (size_t j = 0; j < bn; j++) wubu_reg_pack_array_f16(&st->B_tile[j * bk], bk, &st->B_regs[j * k_regs]);
            for (size_t i = 0; i < bm; i++) {
                for (size_t j = 0; j < bn; j++) {
                    st->C_tile[i * bn + j] += wubu_reg_dot_f16(&st->A_regs[i * k_regs], &st->B_regs[j * k_regs], bk);
                }
            }
        } else {
            /* Pack B_tile in row-major [bk x bn] for contiguous AVX2/FMA broadcast-FMA */
            if (!st->trans_b) {
                for (size_t k = 0; k < bk; k++) {
                    memcpy(&st->B_tile[k * bn], &st->B[(k0 + k) * st->N + j0], bn * sizeof(float));
                }
            } else {
                for (size_t k = 0; k < bk; k++) {
                    for (size_t j = 0; j < bn; j++) {
                        st->B_tile[k * bn + j] = st->B[(j0 + j) * st->K + (k0 + k)];
                    }
                }
            }
            tile_kernel_f32(bm, bn, bk, st->A_tile, st->B_tile, st->C_tile);
        }
        st->tiles_visited++;
    }

    for (size_t i = 0; i < bm; i++) {
        memcpy(&st->C[(i0 + i) * st->N + j0], &st->C_tile[i * bn], bn * sizeof(float));
    }
}

static void walk_z_order(TileExecState *st, size_t r0, size_t nr, size_t c0, size_t nc)
{
    if (nr == 0 || nc == 0) return;
    if (nr == 1 && nc == 1) { execute_one_grid_cell(st, r0, c0); return; }
    size_t nr0 = (nr > 1) ? (nr / 2u) : nr, nr1 = nr - nr0;
    size_t nc0 = (nc > 1) ? (nc / 2u) : nc, nc1 = nc - nc0;
    if (nr > 1 && nc > 1) {
        walk_z_order(st, r0,       nr0, c0,       nc0);
        walk_z_order(st, r0,       nr0, c0 + nc0, nc1);
        walk_z_order(st, r0 + nr0, nr1, c0,       nc0);
        walk_z_order(st, r0 + nr0, nr1, c0 + nc0, nc1);
    } else if (nr > 1) {
        walk_z_order(st, r0, nr0, c0, nc); walk_z_order(st, r0 + nr0, nr1, c0, nc);
    } else {
        walk_z_order(st, r0, nr, c0, nc0); walk_z_order(st, r0, nr, c0 + nc0, nc1);
    }
}

int wubu_tiled_gemm(size_t M, size_t N, size_t K,
                    const float *A, bool trans_a,
                    const float *B, bool trans_b,
                    float *C, bool accumulate,
                    const WuBuTileConfig *cfg,
                    WuBuTileStats *stats_out)
{
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return -1;
    if (!accumulate) memset(C, 0, M * N * sizeof(float));

    size_t mt = 0, nt = 0, kt = 0, scratch_bytes = 0;
    wubu_tile_choose_shape(M, N, K, cfg, &mt, &nt, &kt, &scratch_bytes);
    bool use_reg = cfg ? cfg->use_register_f16 : false;
    WuBuTileOrder order = cfg ? cfg->order : WUBU_TILE_Z_ORDER;
    WuBuNamedBudget *bud = cfg ? cfg->budget : NULL;

    wubu_budget_charge(bud, scratch_bytes);

    static _Thread_local _Alignas(64) unsigned char tls_scratch[131072];
    size_t a_sz = ((mt * kt * sizeof(float) + 63u) & ~(size_t)63u);
    size_t b_sz = ((kt * nt * sizeof(float) + 63u) & ~(size_t)63u);
    size_t c_sz = ((mt * nt * sizeof(float) + 63u) & ~(size_t)63u);
    size_t k_regs = (kt + 3u) / 4u;
    size_t ar_sz = use_reg ? ((mt * k_regs * sizeof(uint64_t) + 63u) & ~(size_t)63u) : 0u;
    size_t br_sz = use_reg ? ((nt * k_regs * sizeof(uint64_t) + 63u) & ~(size_t)63u) : 0u;
    size_t total_sz = a_sz + b_sz + c_sz + ar_sz + br_sz;

    unsigned char *heap_buf = NULL;
    unsigned char *base_buf = tls_scratch;
    if (total_sz > sizeof(tls_scratch)) {
        heap_buf = (unsigned char *)malloc(total_sz);
        if (!heap_buf) {
            wubu_budget_release(bud, scratch_bytes);
            return -2;
        }
        base_buf = heap_buf;
    }
    float *A_tile    = (float *)(base_buf);
    float *B_tile    = (float *)(base_buf + a_sz);
    float *C_tile    = (float *)(base_buf + a_sz + b_sz);
    uint64_t *A_regs = use_reg ? (uint64_t *)(base_buf + a_sz + b_sz + c_sz) : NULL;
    uint64_t *B_regs = use_reg ? (uint64_t *)(base_buf + a_sz + b_sz + c_sz + ar_sz) : NULL;

    TileExecState st = { M, N, K, mt, nt, kt, A, B, C, trans_a, trans_b, use_reg,
                         A_tile, B_tile, C_tile, A_regs, B_regs, 0 };

    size_t grid_r = (M + mt - 1u) / mt;
    size_t grid_c = (N + nt - 1u) / nt;

    if (order == WUBU_TILE_Z_ORDER) walk_z_order(&st, 0, grid_r, 0, grid_c);
    else {
        for (size_t ti = 0; ti < grid_r; ti++)
            for (size_t tj = 0; tj < grid_c; tj++)
                execute_one_grid_cell(&st, ti, tj);
    }

    if (stats_out) {
        stats_out->mt = mt; stats_out->nt = nt; stats_out->kt = kt;
        stats_out->scratch_bytes_used = scratch_bytes;
        stats_out->untiled_working_bytes = (M * K + K * N + M * N) * sizeof(float);
        stats_out->tiles_visited = st.tiles_visited;
    }

    free(heap_buf);
    wubu_budget_release(bud, scratch_bytes);
    return 0;
}

void wubu_ref_gemm(size_t M, size_t N, size_t K,
                   const float *A, bool trans_a,
                   const float *B, bool trans_b,
                   float *C, bool accumulate)
{
    if (!accumulate) memset(C, 0, M * N * sizeof(float));
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; k++) {
                float a = trans_a ? A[k * M + i] : A[i * K + k];
                float b = trans_b ? B[j * K + k] : B[k * N + j];
                sum += a * b;
            }
            C[i * N + j] += sum;
        }
    }
}

typedef struct { const float *A_ptr; float *C_tmp; } TileInnerHandle;

static int tile_pack_fn(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap)
{
    WuBuTilingCtx *tctx = (WuBuTilingCtx *)ctx;
    if (!tctx || !outer_in || !inner_buf || inner_cap < sizeof(TileInnerHandle)) return -1;
    TileInnerHandle h = { (const float *)outer_in, (float *)calloc(tctx->M * tctx->N, sizeof(float)) };
    if (!h.C_tmp) return -2;
    memcpy(inner_buf, &h, sizeof(h));
    return 0;
}

static int tile_step_fn(void *ctx, void *inner_buf)
{
    WuBuTilingCtx *tctx = (WuBuTilingCtx *)ctx;
    TileInnerHandle h; memcpy(&h, inner_buf, sizeof(h));
    return wubu_tiled_gemm(tctx->M, tctx->N, tctx->K, h.A_ptr, tctx->trans_a,
                           tctx->B, tctx->trans_b, h.C_tmp, false, &tctx->cfg, &tctx->last_stats);
}

static int tile_unpack_fn(void *ctx, const void *inner_buf, void *outer_out)
{
    WuBuTilingCtx *tctx = (WuBuTilingCtx *)ctx;
    TileInnerHandle h; memcpy(&h, inner_buf, sizeof(h));
    float *out = (float *)outer_out;
    size_t total = tctx->M * tctx->N;
    if (tctx->accumulate) for (size_t i = 0; i < total; i++) out[i] += h.C_tmp[i];
    else memcpy(out, h.C_tmp, total * sizeof(float));
    free(h.C_tmp);
    return 0;
}

WuBuNestLevel wubu_tiling_nest_level(WuBuTilingCtx *ctx)
{
    size_t mt = 1, nt = 1, kt = 1, scratch = 0;
    if (ctx) wubu_tile_choose_shape(ctx->M, ctx->N, ctx->K, &ctx->cfg, &mt, &nt, &kt, &scratch);
    WuBuNestLevel lvl; memset(&lvl, 0, sizeof(lvl));
    lvl.name = "WuBuTiling (AVX2/FMA + Quadtree Z-Order Budgeted GEMM)";
    lvl.scale = WUBU_SCALE_TILING;
    lvl.inv = wubu_invariant_make(1, ctx ? ctx->cfg.max_scratch_bytes : 49152u, scratch,
                                  ctx ? (ctx->M * ctx->N) : 1u, mt * nt);
    lvl.ctx = ctx; lvl.pack = tile_pack_fn; lvl.step = tile_step_fn; lvl.unpack = tile_unpack_fn;
    return lvl;
}
