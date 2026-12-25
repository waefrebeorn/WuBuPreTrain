#include "wubu_tiling.h"
#include "wubu_register.h"
#include "wubu_space.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif


#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <cpuid.h>
#endif

WuBuSimdCaps wubu_simd_detect(void)
{
    WuBuSimdCaps caps;
    memset(&caps, 0, sizeof(caps));
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool has_fma_hw  = (ecx & (1u << 12)) != 0u;
        bool has_f16c_hw = (ecx & (1u << 29)) != 0u;
        if (osxsave) {
            uint32_t xcr0_lo = 0, xcr0_hi = 0;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            (void)xcr0_hi;
            caps.xcr0_avx    = (xcr0_lo & 0x06u) == 0x06u;
            caps.xcr0_avx512 = (xcr0_lo & 0xE6u) == 0xE6u;
        }
        unsigned int max_leaf = __get_cpuid_max(0, NULL);
        if (max_leaf >= 7u) {
            unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
            __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
            if (caps.xcr0_avx) {
                caps.has_avx2 = (ebx7 & (1u << 5)) != 0u;
                caps.has_fma  = has_fma_hw;
                caps.has_f16c = has_f16c_hw;
            }
            if (caps.xcr0_avx512) {
                caps.has_avx512f     = (ebx7 & (1u << 16)) != 0u;
                caps.has_avx512_vnni = (ecx7 & (1u << 11)) != 0u;
            }
        }
    }
#endif
    return caps;
}

const char *wubu_simd_active_kernel(void)
{
#if defined(__AVX512F__)
    return "avx512f_12x32_fma";
#elif defined(__AVX2__) && defined(__FMA__)
    return "avx2_4x16_fma";
#else
    return "scalar_c11";
#endif
}

void *wubu_aligned_alloc(size_t alignment, size_t size)
{
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if ((alignment & (alignment - 1u)) != 0u) alignment = 64u;
    if (size == 0u) size = alignment;
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
    return ptr;
}

void wubu_aligned_free(void *ptr)
{
    free(ptr);
}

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

    /* Derive kt analytically from 48 KiB L1d budget when not forced (W2500-1609, W2500-1610). */
    if (!cfg || cfg->force_kt == 0) {
        size_t denom = mt + nt;
        if (denom > 0u) {
            size_t kt_l1 = (budget / sizeof(float)) / denom;
            if (kt_l1 >= 16u) kt_l1 &= ~(size_t)7u;
            if (kt_l1 > 0u && kt_l1 < kt) kt = kt_l1;
        }
    }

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

/* Register-blocked strided GEMM microkernel (W2500-1559, W2500-1505, W2500-1510, W2500-1512, W2500-1553):
 * C[bm x bn] (stride ldc) += A[bm x bk] (stride lda) * B[bk x bn] (stride ldb).
 * Uses AVX-512F 12x32 (24 ZMM accumulators, 4x k-unrolled, B-panel prefetch),
 * AVX2+FMA 4x16 (8 YMM accumulators, 4x k-unrolled, B-panel prefetch), else portable C11. */
bool wubu_simd_runtime_avx512f(void)
{
#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
    WuBuSimdCaps caps = wubu_simd_detect();
    return __builtin_cpu_supports("avx512f") && caps.xcr0_avx512;
#else
    return false;
#endif
}

/* Wave 4B: 8-row unrolled AVX-512F / AVX2+FMA GEMV (W2500-1501, W2500-0463). */
void wubu_gemv_f32_simd(const float *W, const float *x, float *y,
                        size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u) return;
    size_t r = 0;
#if defined(__AVX512F__)
    for (; r + 7u < rows; r += 8u) {
        const float *w0 = W + (r + 0u) * cols;
        const float *w1 = W + (r + 1u) * cols;
        const float *w2 = W + (r + 2u) * cols;
        const float *w3 = W + (r + 3u) * cols;
        const float *w4 = W + (r + 4u) * cols;
        const float *w5 = W + (r + 5u) * cols;
        const float *w6 = W + (r + 6u) * cols;
        const float *w7 = W + (r + 7u) * cols;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
        __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
        size_t k = 0;
        for (; k + 15u < cols; k += 16u) {
            __m512 vx = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + k), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + k), vx, a3);
            a4 = _mm512_fmadd_ps(_mm512_loadu_ps(w4 + k), vx, a4);
            a5 = _mm512_fmadd_ps(_mm512_loadu_ps(w5 + k), vx, a5);
            a6 = _mm512_fmadd_ps(_mm512_loadu_ps(w6 + k), vx, a6);
            a7 = _mm512_fmadd_ps(_mm512_loadu_ps(w7 + k), vx, a7);
        }
        float s[8] = {
            _mm512_reduce_add_ps(a0), _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2), _mm512_reduce_add_ps(a3),
            _mm512_reduce_add_ps(a4), _mm512_reduce_add_ps(a5),
            _mm512_reduce_add_ps(a6), _mm512_reduce_add_ps(a7)
        };
        for (; k < cols; k++) {
            float xk = x[k];
            s[0] += w0[k] * xk; s[1] += w1[k] * xk;
            s[2] += w2[k] * xk; s[3] += w3[k] * xk;
            s[4] += w4[k] * xk; s[5] += w5[k] * xk;
            s[6] += w6[k] * xk; s[7] += w7[k] * xk;
        }
        for (size_t u = 0; u < 8u; u++) y[r + u] = accumulate ? (y[r + u] + s[u]) : s[u];
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; r + 7u < rows; r += 8u) {
        const float *w0 = W + (r + 0u) * cols;
        const float *w1 = W + (r + 1u) * cols;
        const float *w2 = W + (r + 2u) * cols;
        const float *w3 = W + (r + 3u) * cols;
        const float *w4 = W + (r + 4u) * cols;
        const float *w5 = W + (r + 5u) * cols;
        const float *w6 = W + (r + 6u) * cols;
        const float *w7 = W + (r + 7u) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
        size_t k = 0;
        for (; k + 7u < cols; k += 8u) {
            __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(w4 + k), vx, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(w5 + k), vx, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(w6 + k), vx, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(w7 + k), vx, a7);
        }
        __m256 accs[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
        float s[8];
        for (int u = 0; u < 8; u++) {
            __m128 lo = _mm256_castps256_ps128(accs[u]);
            __m128 hi = _mm256_extractf128_ps(accs[u], 1);
            __m128 t4 = _mm_add_ps(lo, hi);
            __m128 t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));
            __m128 t1 = _mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1));
            s[u] = _mm_cvtss_f32(t1);
        }
        for (; k < cols; k++) {
            float xk = x[k];
            s[0] += w0[k] * xk; s[1] += w1[k] * xk;
            s[2] += w2[k] * xk; s[3] += w3[k] * xk;
            s[4] += w4[k] * xk; s[5] += w5[k] * xk;
            s[6] += w6[k] * xk; s[7] += w7[k] * xk;
        }
        for (size_t u = 0; u < 8u; u++) y[r + u] = accumulate ? (y[r + u] + s[u]) : s[u];
    }
#endif
    for (; r < rows; r++) {
        const float *wr = W + r * cols;
        float s = 0.0f;
        for (size_t k = 0; k < cols; k++) s += wr[k] * x[k];
        y[r] = accumulate ? (y[r] + s) : s;
    }
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

#if defined(__AVX512F__)
/* Wave 4B: AVX-512F 8x16 register-blocked microkernel for medium-M tiles (W2500-1556). */
static inline void microkernel_8x16_avx512(size_t bk,
                                           const float *A, size_t lda,
                                           const float *B, size_t ldb,
                                           float *C, size_t ldc)
{
    __m512 c0 = _mm512_loadu_ps(&C[0u * ldc]);
    __m512 c1 = _mm512_loadu_ps(&C[1u * ldc]);
    __m512 c2 = _mm512_loadu_ps(&C[2u * ldc]);
    __m512 c3 = _mm512_loadu_ps(&C[3u * ldc]);
    __m512 c4 = _mm512_loadu_ps(&C[4u * ldc]);
    __m512 c5 = _mm512_loadu_ps(&C[5u * ldc]);
    __m512 c6 = _mm512_loadu_ps(&C[6u * ldc]);
    __m512 c7 = _mm512_loadu_ps(&C[7u * ldc]);
    for (size_t k = 0; k < bk; k++) {
        __m512 b0 = _mm512_loadu_ps(&B[k * ldb]);
        c0 = _mm512_fmadd_ps(_mm512_set1_ps(A[0u * lda + k]), b0, c0);
        c1 = _mm512_fmadd_ps(_mm512_set1_ps(A[1u * lda + k]), b0, c1);
        c2 = _mm512_fmadd_ps(_mm512_set1_ps(A[2u * lda + k]), b0, c2);
        c3 = _mm512_fmadd_ps(_mm512_set1_ps(A[3u * lda + k]), b0, c3);
        c4 = _mm512_fmadd_ps(_mm512_set1_ps(A[4u * lda + k]), b0, c4);
        c5 = _mm512_fmadd_ps(_mm512_set1_ps(A[5u * lda + k]), b0, c5);
        c6 = _mm512_fmadd_ps(_mm512_set1_ps(A[6u * lda + k]), b0, c6);
        c7 = _mm512_fmadd_ps(_mm512_set1_ps(A[7u * lda + k]), b0, c7);
    }
    _mm512_storeu_ps(&C[0u * ldc], c0);
    _mm512_storeu_ps(&C[1u * ldc], c1);
    _mm512_storeu_ps(&C[2u * ldc], c2);
    _mm512_storeu_ps(&C[3u * ldc], c3);
    _mm512_storeu_ps(&C[4u * ldc], c4);
    _mm512_storeu_ps(&C[5u * ldc], c5);
    _mm512_storeu_ps(&C[6u * ldc], c6);
    _mm512_storeu_ps(&C[7u * ldc], c7);
}
#endif

static void tile_kernel_f32_strided(size_t bm, size_t bn, size_t bk,
                                    const float *restrict A, size_t lda,
                                    const float *restrict B, size_t ldb,
                                    float *restrict C, size_t ldc)
{
#if defined(__AVX512F__)
    size_t i = 0;
    /* 12x32 AVX-512F microkernel: 24 ZMM accumulators + 2 B vectors + broadcasts = 32 ZMMs */
    for (; i + 11u < bm; i += 12u) {
        const float *restrict a0  = A + (i +  0u) * lda;
        const float *restrict a1  = A + (i +  1u) * lda;
        const float *restrict a2  = A + (i +  2u) * lda;
        const float *restrict a3  = A + (i +  3u) * lda;
        const float *restrict a4  = A + (i +  4u) * lda;
        const float *restrict a5  = A + (i +  5u) * lda;
        const float *restrict a6  = A + (i +  6u) * lda;
        const float *restrict a7  = A + (i +  7u) * lda;
        const float *restrict a8  = A + (i +  8u) * lda;
        const float *restrict a9  = A + (i +  9u) * lda;
        const float *restrict a10 = A + (i + 10u) * lda;
        const float *restrict a11 = A + (i + 11u) * lda;
        size_t j = 0;
        for (; j + 31u < bn; j += 32u) {
            __m512 c00  = _mm512_loadu_ps(&C[(i +  0u) * ldc + j]);
            __m512 c01  = _mm512_loadu_ps(&C[(i +  0u) * ldc + j + 16u]);
            __m512 c10  = _mm512_loadu_ps(&C[(i +  1u) * ldc + j]);
            __m512 c11  = _mm512_loadu_ps(&C[(i +  1u) * ldc + j + 16u]);
            __m512 c20  = _mm512_loadu_ps(&C[(i +  2u) * ldc + j]);
            __m512 c21  = _mm512_loadu_ps(&C[(i +  2u) * ldc + j + 16u]);
            __m512 c30  = _mm512_loadu_ps(&C[(i +  3u) * ldc + j]);
            __m512 c31  = _mm512_loadu_ps(&C[(i +  3u) * ldc + j + 16u]);
            __m512 c40  = _mm512_loadu_ps(&C[(i +  4u) * ldc + j]);
            __m512 c41  = _mm512_loadu_ps(&C[(i +  4u) * ldc + j + 16u]);
            __m512 c50  = _mm512_loadu_ps(&C[(i +  5u) * ldc + j]);
            __m512 c51  = _mm512_loadu_ps(&C[(i +  5u) * ldc + j + 16u]);
            __m512 c60  = _mm512_loadu_ps(&C[(i +  6u) * ldc + j]);
            __m512 c61  = _mm512_loadu_ps(&C[(i +  6u) * ldc + j + 16u]);
            __m512 c70  = _mm512_loadu_ps(&C[(i +  7u) * ldc + j]);
            __m512 c71  = _mm512_loadu_ps(&C[(i +  7u) * ldc + j + 16u]);
            __m512 c80  = _mm512_loadu_ps(&C[(i +  8u) * ldc + j]);
            __m512 c81  = _mm512_loadu_ps(&C[(i +  8u) * ldc + j + 16u]);
            __m512 c90  = _mm512_loadu_ps(&C[(i +  9u) * ldc + j]);
            __m512 c91  = _mm512_loadu_ps(&C[(i +  9u) * ldc + j + 16u]);
            __m512 c100 = _mm512_loadu_ps(&C[(i + 10u) * ldc + j]);
            __m512 c101 = _mm512_loadu_ps(&C[(i + 10u) * ldc + j + 16u]);
            __m512 c110 = _mm512_loadu_ps(&C[(i + 11u) * ldc + j]);
            __m512 c111 = _mm512_loadu_ps(&C[(i + 11u) * ldc + j + 16u]);

            #define WUBU_ZMM_12X32_STEP(KK) do { \
                const float *brow_ = B + (KK) * ldb + j; \
                __m512 bv0_ = _mm512_loadu_ps(brow_); \
                __m512 bv1_ = _mm512_loadu_ps(brow_ + 16u); \
                __m512 av_; \
                av_ = _mm512_set1_ps(a0[(KK)]);  c00  = _mm512_fmadd_ps(av_, bv0_, c00);  c01  = _mm512_fmadd_ps(av_, bv1_, c01); \
                av_ = _mm512_set1_ps(a1[(KK)]);  c10  = _mm512_fmadd_ps(av_, bv0_, c10);  c11  = _mm512_fmadd_ps(av_, bv1_, c11); \
                av_ = _mm512_set1_ps(a2[(KK)]);  c20  = _mm512_fmadd_ps(av_, bv0_, c20);  c21  = _mm512_fmadd_ps(av_, bv1_, c21); \
                av_ = _mm512_set1_ps(a3[(KK)]);  c30  = _mm512_fmadd_ps(av_, bv0_, c30);  c31  = _mm512_fmadd_ps(av_, bv1_, c31); \
                av_ = _mm512_set1_ps(a4[(KK)]);  c40  = _mm512_fmadd_ps(av_, bv0_, c40);  c41  = _mm512_fmadd_ps(av_, bv1_, c41); \
                av_ = _mm512_set1_ps(a5[(KK)]);  c50  = _mm512_fmadd_ps(av_, bv0_, c50);  c51  = _mm512_fmadd_ps(av_, bv1_, c51); \
                av_ = _mm512_set1_ps(a6[(KK)]);  c60  = _mm512_fmadd_ps(av_, bv0_, c60);  c61  = _mm512_fmadd_ps(av_, bv1_, c61); \
                av_ = _mm512_set1_ps(a7[(KK)]);  c70  = _mm512_fmadd_ps(av_, bv0_, c70);  c71  = _mm512_fmadd_ps(av_, bv1_, c71); \
                av_ = _mm512_set1_ps(a8[(KK)]);  c80  = _mm512_fmadd_ps(av_, bv0_, c80);  c81  = _mm512_fmadd_ps(av_, bv1_, c81); \
                av_ = _mm512_set1_ps(a9[(KK)]);  c90  = _mm512_fmadd_ps(av_, bv0_, c90);  c91  = _mm512_fmadd_ps(av_, bv1_, c91); \
                av_ = _mm512_set1_ps(a10[(KK)]); c100 = _mm512_fmadd_ps(av_, bv0_, c100); c101 = _mm512_fmadd_ps(av_, bv1_, c101); \
                av_ = _mm512_set1_ps(a11[(KK)]); c110 = _mm512_fmadd_ps(av_, bv0_, c110); c111 = _mm512_fmadd_ps(av_, bv1_, c111); \
            } while (0)

            size_t k = 0;
            for (; k + 3u < bk; k += 4u) {
                if (k + 8u < bk) {
                    _mm_prefetch((const char *)(B + (k + 8u) * ldb + j), _MM_HINT_T0);
                    _mm_prefetch((const char *)(B + (k + 8u) * ldb + j + 16u), _MM_HINT_T0);
                }
                WUBU_ZMM_12X32_STEP(k);
                WUBU_ZMM_12X32_STEP(k + 1u);
                WUBU_ZMM_12X32_STEP(k + 2u);
                WUBU_ZMM_12X32_STEP(k + 3u);
            }
            for (; k < bk; k++) {
                WUBU_ZMM_12X32_STEP(k);
            }
            #undef WUBU_ZMM_12X32_STEP

            _mm512_storeu_ps(&C[(i +  0u) * ldc + j], c00);  _mm512_storeu_ps(&C[(i +  0u) * ldc + j + 16u], c01);
            _mm512_storeu_ps(&C[(i +  1u) * ldc + j], c10);  _mm512_storeu_ps(&C[(i +  1u) * ldc + j + 16u], c11);
            _mm512_storeu_ps(&C[(i +  2u) * ldc + j], c20);  _mm512_storeu_ps(&C[(i +  2u) * ldc + j + 16u], c21);
            _mm512_storeu_ps(&C[(i +  3u) * ldc + j], c30);  _mm512_storeu_ps(&C[(i +  3u) * ldc + j + 16u], c31);
            _mm512_storeu_ps(&C[(i +  4u) * ldc + j], c40);  _mm512_storeu_ps(&C[(i +  4u) * ldc + j + 16u], c41);
            _mm512_storeu_ps(&C[(i +  5u) * ldc + j], c50);  _mm512_storeu_ps(&C[(i +  5u) * ldc + j + 16u], c51);
            _mm512_storeu_ps(&C[(i +  6u) * ldc + j], c60);  _mm512_storeu_ps(&C[(i +  6u) * ldc + j + 16u], c61);
            _mm512_storeu_ps(&C[(i +  7u) * ldc + j], c70);  _mm512_storeu_ps(&C[(i +  7u) * ldc + j + 16u], c71);
            _mm512_storeu_ps(&C[(i +  8u) * ldc + j], c80);  _mm512_storeu_ps(&C[(i +  8u) * ldc + j + 16u], c81);
            _mm512_storeu_ps(&C[(i +  9u) * ldc + j], c90);  _mm512_storeu_ps(&C[(i +  9u) * ldc + j + 16u], c91);
            _mm512_storeu_ps(&C[(i + 10u) * ldc + j], c100); _mm512_storeu_ps(&C[(i + 10u) * ldc + j + 16u], c101);
            _mm512_storeu_ps(&C[(i + 11u) * ldc + j], c110); _mm512_storeu_ps(&C[(i + 11u) * ldc + j + 16u], c111);
        }
        for (; j < bn; j += 16u) {
            size_t rem = bn - j;
            __mmask16 mask = (rem >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            __m512 c0  = _mm512_maskz_loadu_ps(mask, &C[(i +  0u) * ldc + j]);
            __m512 c1  = _mm512_maskz_loadu_ps(mask, &C[(i +  1u) * ldc + j]);
            __m512 c2  = _mm512_maskz_loadu_ps(mask, &C[(i +  2u) * ldc + j]);
            __m512 c3  = _mm512_maskz_loadu_ps(mask, &C[(i +  3u) * ldc + j]);
            __m512 c4  = _mm512_maskz_loadu_ps(mask, &C[(i +  4u) * ldc + j]);
            __m512 c5  = _mm512_maskz_loadu_ps(mask, &C[(i +  5u) * ldc + j]);
            __m512 c6  = _mm512_maskz_loadu_ps(mask, &C[(i +  6u) * ldc + j]);
            __m512 c7  = _mm512_maskz_loadu_ps(mask, &C[(i +  7u) * ldc + j]);
            __m512 c8  = _mm512_maskz_loadu_ps(mask, &C[(i +  8u) * ldc + j]);
            __m512 c9  = _mm512_maskz_loadu_ps(mask, &C[(i +  9u) * ldc + j]);
            __m512 c10 = _mm512_maskz_loadu_ps(mask, &C[(i + 10u) * ldc + j]);
            __m512 c11 = _mm512_maskz_loadu_ps(mask, &C[(i + 11u) * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                c0  = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]),  bv, c0);
                c1  = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]),  bv, c1);
                c2  = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]),  bv, c2);
                c3  = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]),  bv, c3);
                c4  = _mm512_fmadd_ps(_mm512_set1_ps(a4[k]),  bv, c4);
                c5  = _mm512_fmadd_ps(_mm512_set1_ps(a5[k]),  bv, c5);
                c6  = _mm512_fmadd_ps(_mm512_set1_ps(a6[k]),  bv, c6);
                c7  = _mm512_fmadd_ps(_mm512_set1_ps(a7[k]),  bv, c7);
                c8  = _mm512_fmadd_ps(_mm512_set1_ps(a8[k]),  bv, c8);
                c9  = _mm512_fmadd_ps(_mm512_set1_ps(a9[k]),  bv, c9);
                c10 = _mm512_fmadd_ps(_mm512_set1_ps(a10[k]), bv, c10);
                c11 = _mm512_fmadd_ps(_mm512_set1_ps(a11[k]), bv, c11);
            }
            _mm512_mask_storeu_ps(&C[(i +  0u) * ldc + j], mask, c0);
            _mm512_mask_storeu_ps(&C[(i +  1u) * ldc + j], mask, c1);
            _mm512_mask_storeu_ps(&C[(i +  2u) * ldc + j], mask, c2);
            _mm512_mask_storeu_ps(&C[(i +  3u) * ldc + j], mask, c3);
            _mm512_mask_storeu_ps(&C[(i +  4u) * ldc + j], mask, c4);
            _mm512_mask_storeu_ps(&C[(i +  5u) * ldc + j], mask, c5);
            _mm512_mask_storeu_ps(&C[(i +  6u) * ldc + j], mask, c6);
            _mm512_mask_storeu_ps(&C[(i +  7u) * ldc + j], mask, c7);
            _mm512_mask_storeu_ps(&C[(i +  8u) * ldc + j], mask, c8);
            _mm512_mask_storeu_ps(&C[(i +  9u) * ldc + j], mask, c9);
            _mm512_mask_storeu_ps(&C[(i + 10u) * ldc + j], mask, c10);
            _mm512_mask_storeu_ps(&C[(i + 11u) * ldc + j], mask, c11);
        }
    }
    /* Remaining rows in 4-row AVX-512F strips */
#if defined(__AVX512F__)
    for (; i + 7u < bm; i += 8u) {
        size_t j = 0;
        for (; j + 15u < bn; j += 16u) {
            microkernel_8x16_avx512(bk, &A[i * lda], lda, &B[j], ldb, &C[i * ldc + j], ldc);
        }
        for (; j < bn; j++) {
            for (size_t u = 0; u < 8u; u++) {
                float s = C[(i + u) * ldc + j];
                for (size_t k = 0; k < bk; k++) s += A[(i + u) * lda + k] * B[k * ldb + j];
                C[(i + u) * ldc + j] = s;
            }
        }
    }
#endif
    for (; i + 3u < bm; i += 4u) {
        const float *restrict a0 = A + (i + 0u) * lda;
        const float *restrict a1 = A + (i + 1u) * lda;
        const float *restrict a2 = A + (i + 2u) * lda;
        const float *restrict a3 = A + (i + 3u) * lda;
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
            for (size_t k = 0; k < bk; k++) {
                const float *brow = B + k * ldb + j;
                __m512 bv0 = _mm512_loadu_ps(brow);
                __m512 bv1 = _mm512_loadu_ps(brow + 16u);
                __m512 av;
                av = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(av, bv0, c00); c01 = _mm512_fmadd_ps(av, bv1, c01);
                av = _mm512_set1_ps(a1[k]); c10 = _mm512_fmadd_ps(av, bv0, c10); c11 = _mm512_fmadd_ps(av, bv1, c11);
                av = _mm512_set1_ps(a2[k]); c20 = _mm512_fmadd_ps(av, bv0, c20); c21 = _mm512_fmadd_ps(av, bv1, c21);
                av = _mm512_set1_ps(a3[k]); c30 = _mm512_fmadd_ps(av, bv0, c30); c31 = _mm512_fmadd_ps(av, bv1, c31);
            }
            _mm512_storeu_ps(&C[(i + 0u) * ldc + j], c00); _mm512_storeu_ps(&C[(i + 0u) * ldc + j + 16u], c01);
            _mm512_storeu_ps(&C[(i + 1u) * ldc + j], c10); _mm512_storeu_ps(&C[(i + 1u) * ldc + j + 16u], c11);
            _mm512_storeu_ps(&C[(i + 2u) * ldc + j], c20); _mm512_storeu_ps(&C[(i + 2u) * ldc + j + 16u], c21);
            _mm512_storeu_ps(&C[(i + 3u) * ldc + j], c30); _mm512_storeu_ps(&C[(i + 3u) * ldc + j + 16u], c31);
        }
        for (; j < bn; j += 16u) {
            size_t rem = bn - j;
            __mmask16 mask = (rem >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            __m512 c0 = _mm512_maskz_loadu_ps(mask, &C[(i + 0u) * ldc + j]);
            __m512 c1 = _mm512_maskz_loadu_ps(mask, &C[(i + 1u) * ldc + j]);
            __m512 c2 = _mm512_maskz_loadu_ps(mask, &C[(i + 2u) * ldc + j]);
            __m512 c3 = _mm512_maskz_loadu_ps(mask, &C[(i + 3u) * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), bv, c3);
            }
            _mm512_mask_storeu_ps(&C[(i + 0u) * ldc + j], mask, c0);
            _mm512_mask_storeu_ps(&C[(i + 1u) * ldc + j], mask, c1);
            _mm512_mask_storeu_ps(&C[(i + 2u) * ldc + j], mask, c2);
            _mm512_mask_storeu_ps(&C[(i + 3u) * ldc + j], mask, c3);
        }
    }
    for (; i < bm; i++) {
        const float *restrict ai = A + i * lda;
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
        const float *restrict a0 = A + (i + 0u) * lda;
        const float *restrict a1 = A + (i + 1u) * lda;
        const float *restrict a2 = A + (i + 2u) * lda;
        const float *restrict a3 = A + (i + 3u) * lda;
        size_t j = 0;
        /* 4x16 AVX2+FMA microkernel (8 YMM accumulators, 4x k-unrolled, B-panel prefetch) */
        for (; j + 15u < bn; j += 16u) {
            __m256 c00 = _mm256_loadu_ps(&C[(i + 0u) * ldc + j]);
            __m256 c01 = _mm256_loadu_ps(&C[(i + 0u) * ldc + j + 8u]);
            __m256 c10 = _mm256_loadu_ps(&C[(i + 1u) * ldc + j]);
            __m256 c11 = _mm256_loadu_ps(&C[(i + 1u) * ldc + j + 8u]);
            __m256 c20 = _mm256_loadu_ps(&C[(i + 2u) * ldc + j]);
            __m256 c21 = _mm256_loadu_ps(&C[(i + 2u) * ldc + j + 8u]);
            __m256 c30 = _mm256_loadu_ps(&C[(i + 3u) * ldc + j]);
            __m256 c31 = _mm256_loadu_ps(&C[(i + 3u) * ldc + j + 8u]);
            #define WUBU_YMM_4X16_STEP(KK) do { \
                const float *brow_ = B + (KK) * ldb + j; \
                __m256 bv0_ = _mm256_loadu_ps(brow_); \
                __m256 bv1_ = _mm256_loadu_ps(brow_ + 8u); \
                __m256 av_; \
                av_ = _mm256_broadcast_ss(&a0[(KK)]); c00 = _mm256_fmadd_ps(av_, bv0_, c00); c01 = _mm256_fmadd_ps(av_, bv1_, c01); \
                av_ = _mm256_broadcast_ss(&a1[(KK)]); c10 = _mm256_fmadd_ps(av_, bv0_, c10); c11 = _mm256_fmadd_ps(av_, bv1_, c11); \
                av_ = _mm256_broadcast_ss(&a2[(KK)]); c20 = _mm256_fmadd_ps(av_, bv0_, c20); c21 = _mm256_fmadd_ps(av_, bv1_, c21); \
                av_ = _mm256_broadcast_ss(&a3[(KK)]); c30 = _mm256_fmadd_ps(av_, bv0_, c30); c31 = _mm256_fmadd_ps(av_, bv1_, c31); \
            } while (0)
            size_t k = 0;
            for (; k + 3u < bk; k += 4u) {
                if (k + 8u < bk) _mm_prefetch((const char *)(B + (k + 8u) * ldb + j), _MM_HINT_T0);
                WUBU_YMM_4X16_STEP(k);
                WUBU_YMM_4X16_STEP(k + 1u);
                WUBU_YMM_4X16_STEP(k + 2u);
                WUBU_YMM_4X16_STEP(k + 3u);
            }
            for (; k < bk; k++) { WUBU_YMM_4X16_STEP(k); }
            #undef WUBU_YMM_4X16_STEP
            _mm256_storeu_ps(&C[(i + 0u) * ldc + j], c00); _mm256_storeu_ps(&C[(i + 0u) * ldc + j + 8u], c01);
            _mm256_storeu_ps(&C[(i + 1u) * ldc + j], c10); _mm256_storeu_ps(&C[(i + 1u) * ldc + j + 8u], c11);
            _mm256_storeu_ps(&C[(i + 2u) * ldc + j], c20); _mm256_storeu_ps(&C[(i + 2u) * ldc + j + 8u], c21);
            _mm256_storeu_ps(&C[(i + 3u) * ldc + j], c30); _mm256_storeu_ps(&C[(i + 3u) * ldc + j + 8u], c31);
        }
        for (; j + 7u < bn; j += 8u) {
            __m256 c0 = _mm256_loadu_ps(&C[(i + 0u) * ldc + j]);
            __m256 c1 = _mm256_loadu_ps(&C[(i + 1u) * ldc + j]);
            __m256 c2 = _mm256_loadu_ps(&C[(i + 2u) * ldc + j]);
            __m256 c3 = _mm256_loadu_ps(&C[(i + 3u) * ldc + j]);
            for (size_t k = 0; k < bk; k++) {
                __m256 bv = _mm256_loadu_ps(&B[k * ldb + j]);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a0[k]), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a1[k]), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a2[k]), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a3[k]), bv, c3);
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
                s0 += a0[k] * bkj; s1 += a1[k] * bkj;
                s2 += a2[k] * bkj; s3 += a3[k] * bkj;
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
        const float *restrict arow = &A[i * lda];
        float *restrict crow = &C[i * ldc];
        for (size_t k = 0; k < bk; k++) {
            float aik = arow[k];
            const float *restrict brow = &B[k * ldb];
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

/* ============================================================================
 * Wave 5B: CPU SIMD C11 Speed Kernels (W2500-1502..1518)
 * ========================================================================== */

#if defined(__AVX2__)
/* W2500-1516: Fast permute + shuffle horizontal sum for __m256 */
static inline float wubu_hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

/* W2500-1513: Dual accumulator trees to break FMA dependency chains */
float wubu_dot_dual_acc_f32(const float *a, const float *b, size_t n)
{
    if (!a || !b || n == 0u) return 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t k = 0u;
    for (; k + 16u <= n; k += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),      _mm256_loadu_ps(b + k),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8u), _mm256_loadu_ps(b + k + 8u), acc1);
    }
    for (; k + 8u <= n; k += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    float sum = wubu_hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; k < n; k++) sum += a[k] * b[k];
    return sum;
#else
    float s0 = 0.0f, s1 = 0.0f;
    size_t k = 0u;
    for (; k + 2u <= n; k += 2u) {
        s0 += a[k] * b[k];
        s1 += a[k + 1u] * b[k + 1u];
    }
    float sum = s0 + s1;
    if (k < n) sum += a[k] * b[k];
    return sum;
#endif
}

/* W2500-1504: Masked AVX2 loads for cols tail in matvec_f32 (with zero-init elision W2500-1509) */
void wubu_gemv_masked_tail_f32(const float *W, const float *x, float *y,
                                size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u) return;
#if defined(__AVX2__) && defined(__FMA__)
    size_t tail = cols & 7u;
    int32_t m_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < tail; i++) m_arr[i] = -1;
    __m256i mask = _mm256_loadu_si256((const __m256i *)m_arr);
    size_t full = cols - tail;

    for (size_t r = 0; r < rows; r++) {
        const float *wr = W + r * cols;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t k = 0u;
        for (; k + 16u <= full; k += 16u) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k),      _mm256_loadu_ps(x + k),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8u), _mm256_loadu_ps(x + k + 8u), acc1);
        }
        for (; k < full; k += 8u) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), acc0);
        }
        if (tail > 0u) {
            __m256 wv = _mm256_maskload_ps(wr + full, mask);
            __m256 xv = _mm256_maskload_ps(x  + full, mask);
            acc0 = _mm256_fmadd_ps(wv, xv, acc0);
        }
        float val = wubu_hsum256_ps(_mm256_add_ps(acc0, acc1));
        y[r] = accumulate ? (y[r] + val) : val;
    }
#else
    for (size_t r = 0; r < rows; r++) {
        float val = wubu_dot_dual_acc_f32(W + r * cols, x, cols);
        y[r] = accumulate ? (y[r] + val) : val;
    }
#endif
}

/* W2500-1502: 12-row AVX2 FMA matvec kernel for d_model=128 */
void wubu_gemv_12row_f32(const float *W, const float *x, float *y,
                         size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u) return;
    size_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    for (; r + 12u <= rows; r += 12u) {
        __m256 a[12];
        for (int i = 0; i < 12; i++) a[i] = _mm256_setzero_ps();
        size_t k = 0u;
        for (; k + 8u <= cols; k += 8u) {
            __m256 xv = _mm256_loadu_ps(x + k);
            for (int i = 0; i < 12; i++) {
                a[i] = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + (size_t)i) * cols + k), xv, a[i]);
            }
        }
        for (int i = 0; i < 12; i++) {
            float sum = wubu_hsum256_ps(a[i]);
            const float *wr = W + (r + (size_t)i) * cols;
            for (size_t tk = k; tk < cols; tk++) sum += wr[tk] * x[tk];
            y[r + (size_t)i] = accumulate ? (y[r + (size_t)i] + sum) : sum;
        }
    }
#endif
    if (r < rows) {
        wubu_gemv_masked_tail_f32(W + r * cols, x, y + r, rows - r, cols, accumulate);
    }
}

/* W2500-1503: 16-row AVX2 matvec kernel for lm_head V=256 */
void wubu_gemv_16row_f32(const float *W, const float *x, float *y,
                         size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u) return;
    size_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    for (; r + 16u <= rows; r += 16u) {
        /* Two 8-row passes over L1-resident x block keep all 16 YMM regs busy without spilling */
        for (size_t half = 0u; half < 16u; half += 8u) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            const float *w0 = W + (r + half + 0u) * cols;
            const float *w1 = W + (r + half + 1u) * cols;
            const float *w2 = W + (r + half + 2u) * cols;
            const float *w3 = W + (r + half + 3u) * cols;
            const float *w4 = W + (r + half + 4u) * cols;
            const float *w5 = W + (r + half + 5u) * cols;
            const float *w6 = W + (r + half + 6u) * cols;
            const float *w7 = W + (r + half + 7u) * cols;
            size_t k = 0u;
            for (; k + 8u <= cols; k += 8u) {
                __m256 xv = _mm256_loadu_ps(x + k);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), xv, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(w4 + k), xv, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(w5 + k), xv, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(w6 + k), xv, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(w7 + k), xv, a7);
            }
            float sums[8] = {
                wubu_hsum256_ps(a0), wubu_hsum256_ps(a1),
                wubu_hsum256_ps(a2), wubu_hsum256_ps(a3),
                wubu_hsum256_ps(a4), wubu_hsum256_ps(a5),
                wubu_hsum256_ps(a6), wubu_hsum256_ps(a7)
            };
            const float *ws[8] = { w0, w1, w2, w3, w4, w5, w6, w7 };
            for (int i = 0; i < 8; i++) {
                for (size_t tk = k; tk < cols; tk++) sums[i] += ws[i][tk] * x[tk];
                size_t ri = r + half + (size_t)i;
                y[ri] = accumulate ? (y[ri] + sums[i]) : sums[i];
            }
        }
    }
#endif
    if (r < rows) {
        wubu_gemv_masked_tail_f32(W + r * cols, x, y + r, rows - r, cols, accumulate);
    }
}

/* W2500-1518: K-blocked inner loop in matvec_f32 for L1 residency */
void wubu_gemv_kblocked_f32(const float *W, const float *x, float *y,
                            size_t rows, size_t cols, size_t k_block, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u) return;
    size_t kb = (k_block >= 16u) ? k_block : 128u;
    if (!accumulate) memset(y, 0, rows * sizeof(float));
    for (size_t k0 = 0u; k0 < cols; k0 += kb) {
        size_t klen = (k0 + kb <= cols) ? kb : (cols - k0);
        for (size_t r = 0u; r < rows; r++) {
            y[r] += wubu_dot_dual_acc_f32(W + r * cols + k0, x + k0, klen);
        }
    }
}

/* W2500-1508 & W2500-1509: Fused bias epilogue + accumulate-aware zero-init elision */
int wubu_tiled_gemm_bias(size_t M, size_t N, size_t K,
                         const float *A, bool trans_a,
                         const float *B, bool trans_b,
                         const float *bias,
                         float *C, bool accumulate,
                         const WuBuTileConfig *cfg,
                         WuBuTileStats *stats_out)
{
    int rc = wubu_tiled_gemm(M, N, K, A, trans_a, B, trans_b, C, accumulate, cfg, stats_out);
    if (rc != 0) return rc;
    if (bias) {
        for (size_t i = 0; i < M; i++) {
            float *ci = C + i * N;
            for (size_t j = 0; j < N; j++) ci[j] += bias[j];
        }
    }
    return 0;
}

/* ============================================================================
 * Wave 6B: CPU SIMD C11 Speed Kernels (W2500-1515, 1517, 1522, 1523, 1528,
 *          1529, 1538, 1539, 1541, 1542, 1543, 1546)
 * ========================================================================== */

/* W2500-1515: 2-row 8-wide AVX2 matvec specialization for D=64 tiny preset */
void wubu_gemv_2row_f32(const float *W, const float *x, float *y,
                        size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x || !y || rows == 0u || cols == 0u) return;
    size_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    for (; r + 2u <= rows; r += 2u) {
        const float *w0 = W + (r + 0u) * cols;
        const float *w1 = W + (r + 1u) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        size_t k = 0u;
        for (; k + 8u <= cols; k += 8u) {
            __m256 xv = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
        }
        float s0 = wubu_hsum256_ps(a0);
        float s1 = wubu_hsum256_ps(a1);
        for (; k < cols; k++) {
            float xk = x[k];
            s0 += w0[k] * xk;
            s1 += w1[k] * xk;
        }
        y[r + 0u] = accumulate ? (y[r + 0u] + s0) : s0;
        y[r + 1u] = accumulate ? (y[r + 1u] + s1) : s1;
    }
#endif
    for (; r < rows; r++) {
        const float *wr = W + r * cols;
        float s = 0.0f;
        for (size_t k = 0; k < cols; k++) s += wr[k] * x[k];
        y[r] = accumulate ? (y[r] + s) : s;
    }
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1517: interleave two x-vectors in one matvec pass for shared weight loads */
void wubu_gemv_2x_f32(const float *W, const float *x0, const float *x1,
                      float *y0, float *y1, size_t rows, size_t cols, bool accumulate)
{
    if (!W || !x0 || !x1 || !y0 || !y1 || rows == 0u || cols == 0u) return;
    size_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    for (; r + 2u <= rows; r += 2u) {
        const float *w0 = W + (r + 0u) * cols;
        const float *w1 = W + (r + 1u) * cols;
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        size_t k = 0u;
        for (; k + 8u <= cols; k += 8u) {
            __m256 vx0 = _mm256_loadu_ps(x0 + k);
            __m256 vx1 = _mm256_loadu_ps(x1 + k);
            __m256 vw0 = _mm256_loadu_ps(w0 + k);
            __m256 vw1 = _mm256_loadu_ps(w1 + k);
            a00 = _mm256_fmadd_ps(vw0, vx0, a00);
            a01 = _mm256_fmadd_ps(vw0, vx1, a01);
            a10 = _mm256_fmadd_ps(vw1, vx0, a10);
            a11 = _mm256_fmadd_ps(vw1, vx1, a11);
        }
        float s00 = wubu_hsum256_ps(a00), s01 = wubu_hsum256_ps(a01);
        float s10 = wubu_hsum256_ps(a10), s11 = wubu_hsum256_ps(a11);
        for (; k < cols; k++) {
            s00 += w0[k] * x0[k]; s01 += w0[k] * x1[k];
            s10 += w1[k] * x0[k]; s11 += w1[k] * x1[k];
        }
        y0[r + 0u] = accumulate ? (y0[r + 0u] + s00) : s00;
        y1[r + 0u] = accumulate ? (y1[r + 0u] + s01) : s01;
        y0[r + 1u] = accumulate ? (y0[r + 1u] + s10) : s10;
        y1[r + 1u] = accumulate ? (y1[r + 1u] + s11) : s11;
    }
#endif
    for (; r < rows; r++) {
        const float *wr = W + r * cols;
        float s0 = 0.0f, s1 = 0.0f;
        for (size_t k = 0; k < cols; k++) {
            float wk = wr[k];
            s0 += wk * x0[k];
            s1 += wk * x1[k];
        }
        y0[r] = accumulate ? (y0[r] + s0) : s0;
        y1[r] = accumulate ? (y1[r] + s1) : s1;
    }
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1522: AVX2 conformal radial readout y = (1 + c||h||^2) h (+ exact backward) */
float wubu_conformal_readout_f32(float c, const float *h, float *y, size_t d)
{
    if (!h || !y || d == 0u) return 0.0f;
    float n2 = wubu_dot_dual_acc_f32(h, h, d);
    float scale = 1.0f + c * n2;
    size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8u <= d; i += 8u) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(vs, _mm256_loadu_ps(h + i)));
    }
#endif
    for (; i < d; i++) y[i] = scale * h[i];
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
    return n2;
}

void wubu_conformal_readout_bwd_f32(float c, const float *h, const float *dy,
                                    float *dx, size_t d)
{
    if (!h || !dy || !dx || d == 0u) return;
    float hdotdy = wubu_dot_dual_acc_f32(h, dy, d);
    float n2 = wubu_dot_dual_acc_f32(h, h, d);
    float scale = 1.0f + c * n2;
    float radial = 2.0f * c * hdotdy;
    size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vs = _mm256_set1_ps(scale);
    __m256 vr = _mm256_set1_ps(radial);
    for (; i + 8u <= d; i += 8u) {
        __m256 vdy = _mm256_loadu_ps(dy + i);
        __m256 vh  = _mm256_loadu_ps(h + i);
        _mm256_storeu_ps(dx + i, _mm256_fmadd_ps(vr, vh, _mm256_mul_ps(vs, vdy)));
    }
#endif
    for (; i < d; i++) dx[i] = scale * dy[i] + radial * h[i];
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1523: AVX2 Euclidean SSM tanh recurrence out = tanh(a*prev + (1-a)*u) */
void wubu_ssm_tanh_step_f32(float a, const float *prev, const float *u,
                            float *out, size_t n)
{
    if (!prev || !u || !out || n == 0u) return;
    float zbuf[512];
    size_t base = 0u;
    while (base < n) {
        size_t len = (n - base < sizeof(zbuf) / sizeof(zbuf[0]))
                   ? (n - base) : (sizeof(zbuf) / sizeof(zbuf[0]));
        size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 va = _mm256_set1_ps(a);
        __m256 vb = _mm256_set1_ps(1.0f - a);
        for (; i + 8u <= len; i += 8u) {
            __m256 z = _mm256_fmadd_ps(va, _mm256_loadu_ps(prev + base + i),
                                       _mm256_mul_ps(vb, _mm256_loadu_ps(u + base + i)));
            _mm256_storeu_ps(zbuf + i, z);
        }
#endif
        for (; i < len; i++) zbuf[i] = a * prev[base + i] + (1.0f - a) * u[base + i];
        wubu_fast_tanh_f32_simd(zbuf, out + base, len);
        base += len;
    }
}

/* W2500-1528: AVX2 argmax scan + top-p prefix-count scan */
size_t wubu_argmax_f32(const float *x, size_t n)
{
    if (!x || n == 0u) return 0u;
    size_t best = 0u;
    float bestv = x[0];
    size_t i = 1u;
#if defined(__AVX2__)
    for (; i + 8u <= n; i += 8u) {
        float buf[8];
        _mm256_storeu_ps(buf, _mm256_loadu_ps(x + i));
        for (int k = 0; k < 8; k++) {
            if (buf[k] > bestv) { bestv = buf[k]; best = i + (size_t)k; }
        }
    }
#endif
    for (; i < n; i++) {
        if (x[i] > bestv) { bestv = x[i]; best = i; }
    }
    return best;
}

size_t wubu_top_p_count_f32(const float *probs, size_t n, float p, float *scratch)
{
    if (!probs || !scratch || n == 0u) return 0u;
    for (size_t i = 0; i < n; i++) scratch[i] = probs[i];
    /* insertion sort descending (n is small: vocab <= 320) */
    for (size_t i = 1; i < n; i++) {
        float key = scratch[i];
        size_t j = i;
        while (j > 0u && scratch[j - 1u] < key) {
            scratch[j] = scratch[j - 1u];
            j--;
        }
        scratch[j] = key;
    }
    float total = 0.0f;
    for (size_t i = 0; i < n; i++) total += scratch[i];
    if (total <= 0.0f || p >= 1.0f) return n;
    float target = p * total;
    float acc = 0.0f;
    size_t count = 0u;
    for (; count < n; count++) {
        acc += scratch[count];
        if (acc >= target) { count++; break; }
    }
    return count > n ? n : count;
}

/* W2500-1529: AVX2 embedding gather (row copies) and gradient scatter-accumulate */
void wubu_emb_gather_f32(const float *emb, size_t dim, const uint8_t *tokens,
                         size_t T, float *out)
{
    if (!emb || !tokens || !out || dim == 0u) return;
    for (size_t t = 0; t < T; t++) {
        wubu_row_copy_f32(emb + (size_t)tokens[t] * dim, out + t * dim, dim);
    }
}

void wubu_emb_scatter_acc_f32(const float *dout, size_t dim, const uint8_t *tokens,
                              size_t T, float *demb, float scale)
{
    if (!dout || !tokens || !demb || dim == 0u) return;
    for (size_t t = 0; t < T; t++) {
        float *dst = demb + (size_t)tokens[t] * dim;
        const float *src = dout + t * dim;
        size_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 vs = _mm256_set1_ps(scale);
        for (; j + 8u <= dim; j += 8u) {
            __m256 d = _mm256_loadu_ps(dst + j);
            __m256 s = _mm256_loadu_ps(src + j);
            _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(vs, s, d));
        }
#endif
        for (; j < dim; j++) dst[j] += scale * src[j];
    }
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1538: AVX2 4-row lm_head matvec specialized for V=256 */
void wubu_gemv_lm_head_f32(const float *W, const float *x, float *y,
                           size_t vocab, size_t d)
{
    if (!W || !x || !y || vocab == 0u || d == 0u) return;
    size_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    for (; r + 4u <= vocab; r += 4u) {
        const float *w0 = W + (r + 0u) * d;
        const float *w1 = W + (r + 1u) * d;
        const float *w2 = W + (r + 2u) * d;
        const float *w3 = W + (r + 3u) * d;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        size_t k = 0u;
        for (; k + 8u <= d; k += 8u) {
            __m256 xv = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), xv, a3);
        }
        float s0 = wubu_hsum256_ps(a0), s1 = wubu_hsum256_ps(a1);
        float s2 = wubu_hsum256_ps(a2), s3 = wubu_hsum256_ps(a3);
        for (; k < d; k++) {
            float xk = x[k];
            s0 += w0[k] * xk; s1 += w1[k] * xk;
            s2 += w2[k] * xk; s3 += w3[k] * xk;
        }
        y[r + 0u] = s0; y[r + 1u] = s1; y[r + 2u] = s2; y[r + 3u] = s3;
    }
#endif
    for (; r < vocab; r++) {
        const float *wr = W + r * d;
        float s = 0.0f;
        for (size_t k = 0; k < d; k++) s += wr[k] * x[k];
        y[r] = s;
    }
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1541: aligned/vectorized row copy for embedding gather */
void wubu_row_copy_f32(const float *src, float *dst, size_t n)
{
    if (!src || !dst || n == 0u) return;
    size_t i = 0u;
#if defined(__AVX2__)
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_loadu_ps(src + i));
    }
#endif
    for (; i < n; i++) dst[i] = src[i];
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1542: AVX2 residual add dst[i] += src[i] */
void wubu_residual_add_f32(float *dst, const float *src, size_t n)
{
    if (!dst || !src || n == 0u) return;
    size_t i = 0u;
#if defined(__AVX2__)
    for (; i + 8u <= n; i += 8u) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1543: AVX2 loop-injection scale-add dst[i] += alpha * src[i] */
void wubu_scale_add_f32(float *dst, const float *src, float alpha, size_t n)
{
    if (!dst || !src || n == 0u) return;
    size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= n; i += 8u) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, s, d));
    }
#endif
    for (; i < n; i++) dst[i] += alpha * src[i];
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}

/* W2500-1546: AVX2 Möbius scalar multiplication in the recurrence (DH lanes) */
void wubu_mobius_scale_f32_simd(float c, const float *u, float alpha, float *out, size_t d)
{
    if (!u || !out || d == 0u) return;
    float n2 = wubu_dot_dual_acc_f32(u, u, d);
    float n = sqrtf(n2);
    if (n < 1e-12f) {
        size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 va = _mm256_set1_ps(alpha);
        for (; i + 8u <= d; i += 8u) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(va, _mm256_loadu_ps(u + i)));
        }
#endif
        for (; i < d; i++) out[i] = alpha * u[i];
#if defined(__AVX2__)
        _mm256_zeroupper();
#endif
        return;
    }
    float sc = sqrtf(c);
    float factor;
    if (sc < 1e-7f) {
        factor = alpha;
    } else {
        float arg = sc * n;
        if (arg >= 1.0f - 1e-7f) arg = 1.0f - 1e-7f;
        factor = (tanhf(alpha * atanhf(arg)) / sc) / n;
    }
    size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vf = _mm256_set1_ps(factor);
    for (; i + 8u <= d; i += 8u) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(vf, _mm256_loadu_ps(u + i)));
    }
#endif
    for (; i < d; i++) out[i] = factor * u[i];
#if defined(__AVX2__)
    _mm256_zeroupper();
#endif
}
