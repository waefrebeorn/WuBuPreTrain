#include "wubu_tiling.h"
#include "wubu_register.h"
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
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

/* Cache-blocked transpose: dst[rows_dst x cols_dst] = src^T where src has stride ld_src.
 * Writes dst[r * cols_dst + c] = src[c * ld_src + r] for r in [0, rows_dst), c in [0, cols_dst). */
static void transpose_block_f32(const float *src, size_t ld_src,
                                float *dst, size_t rows_dst, size_t cols_dst)
{
    const size_t BLK = 8u;
    size_t c0 = 0;
#if defined(__AVX2__)
    for (; c0 + 7u < cols_dst; c0 += 8u) {
        size_t r0 = 0;
        for (; r0 + 7u < rows_dst; r0 += 8u) {
            __m256 row0 = _mm256_loadu_ps(src + (c0 + 0u) * ld_src + r0);
            __m256 row1 = _mm256_loadu_ps(src + (c0 + 1u) * ld_src + r0);
            __m256 row2 = _mm256_loadu_ps(src + (c0 + 2u) * ld_src + r0);
            __m256 row3 = _mm256_loadu_ps(src + (c0 + 3u) * ld_src + r0);
            __m256 row4 = _mm256_loadu_ps(src + (c0 + 4u) * ld_src + r0);
            __m256 row5 = _mm256_loadu_ps(src + (c0 + 5u) * ld_src + r0);
            __m256 row6 = _mm256_loadu_ps(src + (c0 + 6u) * ld_src + r0);
            __m256 row7 = _mm256_loadu_ps(src + (c0 + 7u) * ld_src + r0);

            __m256 t0 = _mm256_unpacklo_ps(row0, row1);
            __m256 t1 = _mm256_unpackhi_ps(row0, row1);
            __m256 t2 = _mm256_unpacklo_ps(row2, row3);
            __m256 t3 = _mm256_unpackhi_ps(row2, row3);
            __m256 t4 = _mm256_unpacklo_ps(row4, row5);
            __m256 t5 = _mm256_unpackhi_ps(row4, row5);
            __m256 t6 = _mm256_unpacklo_ps(row6, row7);
            __m256 t7 = _mm256_unpackhi_ps(row6, row7);

            __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

            _mm256_storeu_ps(dst + (r0 + 0u) * cols_dst + c0, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(dst + (r0 + 1u) * cols_dst + c0, _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(dst + (r0 + 2u) * cols_dst + c0, _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(dst + (r0 + 3u) * cols_dst + c0, _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(dst + (r0 + 4u) * cols_dst + c0, _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(dst + (r0 + 5u) * cols_dst + c0, _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(dst + (r0 + 6u) * cols_dst + c0, _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(dst + (r0 + 7u) * cols_dst + c0, _mm256_permute2f128_ps(s3, s7, 0x31));
        }
        for (size_t c = c0; c < c0 + 8u; c++) {
            const float *srow = src + c * ld_src;
            for (size_t r = r0; r < rows_dst; r++) dst[r * cols_dst + c] = srow[r];
        }
    }
#endif
    for (; c0 < cols_dst; c0 += BLK) {
        size_t c_end = (c0 + BLK < cols_dst) ? (c0 + BLK) : cols_dst;
        for (size_t r0 = 0; r0 < rows_dst; r0 += BLK) {
            size_t r_end = (r0 + BLK < rows_dst) ? (r0 + BLK) : rows_dst;
            for (size_t c = c0; c < c_end; c++) {
                const float *srow = src + c * ld_src;
                for (size_t r = r0; r < r_end; r++) {
                    dst[r * cols_dst + c] = srow[r];
                }
            }
        }
    }
}

/* Register-blocked strided GEMM microkernel:
 * C[bm x bn] (stride ldc) += A[bm x bk] (stride lda) * B[bk x bn] (stride ldb).
 * Uses AVX-512F 8x32 (16 ZMM accumulators) when available, else AVX2+FMA 4x8, else portable C11. */
static void tile_kernel_f32_strided(size_t bm, size_t bn, size_t bk,
                                    const float *A, size_t lda,
                                    const float *B, size_t ldb,
                                    float *C, size_t ldc)
{
#if defined(__AVX512F__)
    size_t i = 0;
    for (; i + 7u < bm; i += 8u) {
        const float *a0 = A + (i + 0u) * lda;
        const float *a1 = A + (i + 1u) * lda;
        const float *a2 = A + (i + 2u) * lda;
        const float *a3 = A + (i + 3u) * lda;
        const float *a4 = A + (i + 4u) * lda;
        const float *a5 = A + (i + 5u) * lda;
        const float *a6 = A + (i + 6u) * lda;
        const float *a7 = A + (i + 7u) * lda;
        size_t j = 0;
        for (; j + 31u < bn; j += 32u) {
            __m512 c00 = _mm512_loadu_ps(&C[(i + 0u) * ldc + j]);
            __m512 c01 = _mm512_loadu_ps(&C[(i + 0u) * ldc + j + 16u]);
            __m512 c10 = _mm512_loadu_ps(&C[(i + 1u) * ldc + j]);
            __m512 c11 = _mm512_loadu_ps(&C[(i + 1u) * ldc + j + 16u]);
            __m512 c20 = _mm512_loadu_ps(&C[(i + 2u) * ldc + j]);
            __m512 c21 = _mm512_loadu_ps(&C[(i + 2u) * ldc + j + 16u]);
            __m512 c30 = _mm512_loadu_ps(&C[(i + 3u) * ldc + j]);
            __m512 c31 = _mm512_loadu_ps(&C[(i + 3u) * ldc + j + 16u]);
            __m512 c40 = _mm512_loadu_ps(&C[(i + 4u) * ldc + j]);
            __m512 c41 = _mm512_loadu_ps(&C[(i + 4u) * ldc + j + 16u]);
            __m512 c50 = _mm512_loadu_ps(&C[(i + 5u) * ldc + j]);
            __m512 c51 = _mm512_loadu_ps(&C[(i + 5u) * ldc + j + 16u]);
            __m512 c60 = _mm512_loadu_ps(&C[(i + 6u) * ldc + j]);
            __m512 c61 = _mm512_loadu_ps(&C[(i + 6u) * ldc + j + 16u]);
            __m512 c70 = _mm512_loadu_ps(&C[(i + 7u) * ldc + j]);
            __m512 c71 = _mm512_loadu_ps(&C[(i + 7u) * ldc + j + 16u]);
            for (size_t k = 0; k < bk; k++) {
                const float *brow = B + k * ldb + j;
                __m512 bv0 = _mm512_loadu_ps(brow);
                __m512 bv1 = _mm512_loadu_ps(brow + 16u);
                __m512 av;
                av = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(av, bv0, c00); c01 = _mm512_fmadd_ps(av, bv1, c01);
                av = _mm512_set1_ps(a1[k]); c10 = _mm512_fmadd_ps(av, bv0, c10); c11 = _mm512_fmadd_ps(av, bv1, c11);
                av = _mm512_set1_ps(a2[k]); c20 = _mm512_fmadd_ps(av, bv0, c20); c21 = _mm512_fmadd_ps(av, bv1, c21);
                av = _mm512_set1_ps(a3[k]); c30 = _mm512_fmadd_ps(av, bv0, c30); c31 = _mm512_fmadd_ps(av, bv1, c31);
                av = _mm512_set1_ps(a4[k]); c40 = _mm512_fmadd_ps(av, bv0, c40); c41 = _mm512_fmadd_ps(av, bv1, c41);
                av = _mm512_set1_ps(a5[k]); c50 = _mm512_fmadd_ps(av, bv0, c50); c51 = _mm512_fmadd_ps(av, bv1, c51);
                av = _mm512_set1_ps(a6[k]); c60 = _mm512_fmadd_ps(av, bv0, c60); c61 = _mm512_fmadd_ps(av, bv1, c61);
                av = _mm512_set1_ps(a7[k]); c70 = _mm512_fmadd_ps(av, bv0, c70); c71 = _mm512_fmadd_ps(av, bv1, c71);
            }
            _mm512_storeu_ps(&C[(i + 0u) * ldc + j], c00); _mm512_storeu_ps(&C[(i + 0u) * ldc + j + 16u], c01);
            _mm512_storeu_ps(&C[(i + 1u) * ldc + j], c10); _mm512_storeu_ps(&C[(i + 1u) * ldc + j + 16u], c11);
            _mm512_storeu_ps(&C[(i + 2u) * ldc + j], c20); _mm512_storeu_ps(&C[(i + 2u) * ldc + j + 16u], c21);
            _mm512_storeu_ps(&C[(i + 3u) * ldc + j], c30); _mm512_storeu_ps(&C[(i + 3u) * ldc + j + 16u], c31);
            _mm512_storeu_ps(&C[(i + 4u) * ldc + j], c40); _mm512_storeu_ps(&C[(i + 4u) * ldc + j + 16u], c41);
            _mm512_storeu_ps(&C[(i + 5u) * ldc + j], c50); _mm512_storeu_ps(&C[(i + 5u) * ldc + j + 16u], c51);
            _mm512_storeu_ps(&C[(i + 6u) * ldc + j], c60); _mm512_storeu_ps(&C[(i + 6u) * ldc + j + 16u], c61);
            _mm512_storeu_ps(&C[(i + 7u) * ldc + j], c70); _mm512_storeu_ps(&C[(i + 7u) * ldc + j + 16u], c71);
        }
        for (; j + 15u < bn; j += 16u) {
            __m512 c0 = _mm512_loadu_ps(&C[(i + 0u) * ldc + j]);
            __m512 c1 = _mm512_loadu_ps(&C[(i + 1u) * ldc + j]);
            __m512 c2 = _mm512_loadu_ps(&C[(i + 2u) * ldc + j]);
            __m512 c3 = _mm512_loadu_ps(&C[(i + 3u) * ldc + j]);
            __m512 c4 = _mm512_loadu_ps(&C[(i + 4u) * ldc + j]);
            __m512 c5 = _mm512_loadu_ps(&C[(i + 5u) * ldc + j]);
            __m512 c6 = _mm512_loadu_ps(&C[(i + 6u) * ldc + j]);
            __m512 c7 = _mm512_loadu_ps(&C[(i + 7u) * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                __m512 bv = _mm512_loadu_ps(B + k * ldb + j);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), bv, c3);
                c4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[k]), bv, c4);
                c5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[k]), bv, c5);
                c6 = _mm512_fmadd_ps(_mm512_set1_ps(a6[k]), bv, c6);
                c7 = _mm512_fmadd_ps(_mm512_set1_ps(a7[k]), bv, c7);
            }
            _mm512_storeu_ps(&C[(i + 0u) * ldc + j], c0);
            _mm512_storeu_ps(&C[(i + 1u) * ldc + j], c1);
            _mm512_storeu_ps(&C[(i + 2u) * ldc + j], c2);
            _mm512_storeu_ps(&C[(i + 3u) * ldc + j], c3);
            _mm512_storeu_ps(&C[(i + 4u) * ldc + j], c4);
            _mm512_storeu_ps(&C[(i + 5u) * ldc + j], c5);
            _mm512_storeu_ps(&C[(i + 6u) * ldc + j], c6);
            _mm512_storeu_ps(&C[(i + 7u) * ldc + j], c7);
        }
        if (j < bn) {
            __mmask16 mask = (__mmask16)((1u << (bn - j)) - 1u);
            __m512 c0 = _mm512_maskz_loadu_ps(mask, &C[(i + 0u) * ldc + j]);
            __m512 c1 = _mm512_maskz_loadu_ps(mask, &C[(i + 1u) * ldc + j]);
            __m512 c2 = _mm512_maskz_loadu_ps(mask, &C[(i + 2u) * ldc + j]);
            __m512 c3 = _mm512_maskz_loadu_ps(mask, &C[(i + 3u) * ldc + j]);
            __m512 c4 = _mm512_maskz_loadu_ps(mask, &C[(i + 4u) * ldc + j]);
            __m512 c5 = _mm512_maskz_loadu_ps(mask, &C[(i + 5u) * ldc + j]);
            __m512 c6 = _mm512_maskz_loadu_ps(mask, &C[(i + 6u) * ldc + j]);
            __m512 c7 = _mm512_maskz_loadu_ps(mask, &C[(i + 7u) * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), bv, c3);
                c4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[k]), bv, c4);
                c5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[k]), bv, c5);
                c6 = _mm512_fmadd_ps(_mm512_set1_ps(a6[k]), bv, c6);
                c7 = _mm512_fmadd_ps(_mm512_set1_ps(a7[k]), bv, c7);
            }
            _mm512_mask_storeu_ps(&C[(i + 0u) * ldc + j], mask, c0);
            _mm512_mask_storeu_ps(&C[(i + 1u) * ldc + j], mask, c1);
            _mm512_mask_storeu_ps(&C[(i + 2u) * ldc + j], mask, c2);
            _mm512_mask_storeu_ps(&C[(i + 3u) * ldc + j], mask, c3);
            _mm512_mask_storeu_ps(&C[(i + 4u) * ldc + j], mask, c4);
            _mm512_mask_storeu_ps(&C[(i + 5u) * ldc + j], mask, c5);
            _mm512_mask_storeu_ps(&C[(i + 6u) * ldc + j], mask, c6);
            _mm512_mask_storeu_ps(&C[(i + 7u) * ldc + j], mask, c7);
        }
    }
    for (; i < bm; i++) {
        const float *ai = A + i * lda;
        size_t j = 0;
        for (; j + 15u < bn; j += 16u) {
            __m512 c0 = _mm512_loadu_ps(&C[i * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(ai[k]), _mm512_loadu_ps(B + k * ldb + j), c0);
            }
            _mm512_storeu_ps(&C[i * ldc + j], c0);
        }
        if (j < bn) {
            __mmask16 mask = (__mmask16)((1u << (bn - j)) - 1u);
            __m512 c0 = _mm512_maskz_loadu_ps(mask, &C[i * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(ai[k]), _mm512_maskz_loadu_ps(mask, B + k * ldb + j), c0);
            }
            _mm512_mask_storeu_ps(&C[i * ldc + j], mask, c0);
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    size_t i = 0;
    for (; i + 3u < bm; i += 4u) {
        size_t j = 0;
        for (; j + 7u < bn; j += 8u) {
            __m256 c0 = _mm256_loadu_ps(&C[(i + 0u) * ldc + j]);
            __m256 c1 = _mm256_loadu_ps(&C[(i + 1u) * ldc + j]);
            __m256 c2 = _mm256_loadu_ps(&C[(i + 2u) * ldc + j]);
            __m256 c3 = _mm256_loadu_ps(&C[(i + 3u) * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                __m256 bv = _mm256_loadu_ps(&B[k * ldb + j]);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 0u) * lda + k]), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 1u) * lda + k]), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 2u) * lda + k]), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[(i + 3u) * lda + k]), bv, c3);
            }
            _mm256_storeu_ps(&C[(i + 0u) * ldc + j], c0);
            _mm256_storeu_ps(&C[(i + 1u) * ldc + j], c1);
            _mm256_storeu_ps(&C[(i + 2u) * ldc + j], c2);
            _mm256_storeu_ps(&C[(i + 3u) * ldc + j], c3);
        }
        for (; j < bn; j++) {
            float s0 = C[(i + 0u) * ldc + j], s1 = C[(i + 1u) * ldc + j];
            float s2 = C[(i + 2u) * ldc + j], s3 = C[(i + 3u) * ldc + j];
            for (size_t k = 0; k < bk; k++) {
                float bkj = B[k * ldb + j];
                s0 += A[(i + 0u) * lda + k] * bkj;
                s1 += A[(i + 1u) * lda + k] * bkj;
                s2 += A[(i + 2u) * lda + k] * bkj;
                s3 += A[(i + 3u) * lda + k] * bkj;
            }
            C[(i + 0u) * ldc + j] = s0; C[(i + 1u) * ldc + j] = s1;
            C[(i + 2u) * ldc + j] = s2; C[(i + 3u) * ldc + j] = s3;
        }
    }
    for (; i < bm; i++) {
        size_t j = 0;
        for (; j + 7u < bn; j += 8u) {
            __m256 c0 = _mm256_loadu_ps(&C[i * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&A[i * lda + k]), _mm256_loadu_ps(&B[k * ldb + j]), c0);
            }
            _mm256_storeu_ps(&C[i * ldc + j], c0);
        }
        for (; j < bn; j++) {
            float s = C[i * ldc + j];
            for (size_t k = 0; k < bk; k++) s += A[i * lda + k] * B[k * ldb + j];
            C[i * ldc + j] = s;
        }
    }
#else
    for (size_t i = 0; i < bm; i++) {
        const float *arow = &A[i * lda];
        float *crow = &C[i * ldc];
        for (size_t k = 0; k < bk; k++) {
            float aik = arow[k];
            const float *brow = &B[k * ldb];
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

    if (!st->use_reg_f16) {
        float *C_ptr = &st->C[i0 * st->N + j0];
        for (size_t k0 = 0; k0 < st->K; k0 += st->kt) {
            size_t bk = (k0 + st->kt <= st->K) ? st->kt : (st->K - k0);
            const float *A_ptr;
            size_t lda;
            if (!st->trans_a) {
                A_ptr = &st->A[i0 * st->K + k0];
                lda   = st->K;
            } else {
                transpose_block_f32(&st->A[k0 * st->M + i0], st->M, st->A_tile, bm, bk);
                A_ptr = st->A_tile;
                lda   = bk;
            }
            const float *B_ptr;
            size_t ldb;
            if (!st->trans_b) {
                B_ptr = &st->B[k0 * st->N + j0];
                ldb   = st->N;
            } else {
                transpose_block_f32(&st->B[j0 * st->K + k0], st->K, st->B_tile, bk, bn);
                B_ptr = st->B_tile;
                ldb   = bn;
            }
            tile_kernel_f32_strided(bm, bn, bk, A_ptr, lda, B_ptr, ldb, C_ptr, st->N);
            st->tiles_visited++;
        }
        return;
    }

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
    size_t c_sz = use_reg ? ((mt * nt * sizeof(float) + 63u) & ~(size_t)63u) : 0u;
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
    float *C_tile    = use_reg ? (float *)(base_buf + a_sz + b_sz) : NULL;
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
    lvl.name = "WuBuTiling (AVX-512F/AVX2 + Quadtree Z-Order Budgeted GEMM)";
    lvl.scale = WUBU_SCALE_TILING;
    lvl.inv = wubu_invariant_make(1, ctx ? ctx->cfg.max_scratch_bytes : 49152u, scratch,
                                  ctx ? (ctx->M * ctx->N) : 1u, mt * nt);
    lvl.ctx = ctx; lvl.pack = tile_pack_fn; lvl.step = tile_step_fn; lvl.unpack = tile_unpack_fn;
    return lvl;
}
